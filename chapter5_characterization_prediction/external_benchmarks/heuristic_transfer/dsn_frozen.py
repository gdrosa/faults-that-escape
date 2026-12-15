#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pipeline to classify commit ↔ issue pairs using only local heuristics
(NO external ML models).

Authentication:
  - Export GitHub tokens as an environment variable (comma-separated):
      export GITHUB_TOKENS="ghp_xxx,ghp_yyy"

Usage:
    python classify_issues.py -f bugfix_results_augmented.csv

Notes:
- SHA → repo discovery is serial to reduce secondary rate-limits.
- Processing is parallel (1 worker per token).
- Conditional requests (ETag/Last-Modified) to save rate limit.
- Pagination via Link header.
- Respect Retry-After / X-RateLimit-Reset with backoff + jitter.
- Avoid fragile manual URL parsing when possible.
"""

import argparse
import concurrent.futures as cf
import datetime as dt
import glob
import json
import math
import os
import re
import sys
import time
from itertools import cycle
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

from multiprocessing import Manager

from tqdm import tqdm
import traceback
import random
from urllib.parse import urlencode

# --- TOKEN SETUP (from env) ---
GITHUB_TOKENS = [
    t.strip()
    for t in os.getenv("GITHUB_TOKENS", "").split(",")
    if t.strip()
]

ALLOW_SEARCH = 1

# Concurrency: SHA discovery is serial to avoid secondary rate-limits
DISCOVERY_MAX_WORKERS = 1  # 👈 serial (best practice: avoid concurrency for search)
# Workers for processing: adjustable, but 1 token/worker.
DEFAULT_NUM_WORKERS = max(1, min(4, len(GITHUB_TOKENS) or 1))

# --- KEYWORD LISTS (UNCHANGED) ---
feature_request_keywords = [
    'we should consider', 'proposal for', 'suggestion to', 'plan to improve', 'needs to be added',
    'feature request', 'feature-request', 'propose to', 'i suggest', 'it would be great if',
    'cleanup', 'refactor', 'work in progress', 'wip', 'todo', 'proposal'
]
bug_report_keywords = [
    'issue description', 'steps to reproduce', 'expected behavior', 'actual behavior', 'reproduce',
    'environment', 'using', 'my setup', 'running on', 'configuration',
    'operating system', 'java version', '复现', 'bug', '复現'
]
internal_test_indicators = [
    r'\bdevelop\b', r'\bdev\b', r'\bmaster\b', r'\bmain\b', r'\bhead\b', r'\btrunk\b', 'ci link',
    'continuous integration', 'test failure', 'internaltest', 'assertionerror', r'\bjunit\b',
    r'\bassertj\b', r'\bassertequals\b', r'\bassertthat\b', r'\b(\.\/)?(gradlew|mvn)\b',
    r'\b--tests\b', r'\b-Dtest=', r'\b(jenkins|travis|circleci|github\.com\/.*\/actions\/runs)\b'
]
github_template_phrases = [
    r'\[x\]\s*i have searched the',
    r'###\s*Ⅰ\.\s*issue description',
    r'###\s*before creating the bug report'
]

# --- HTTP / GITHUB ---
GITHUB_API = "https://api.github.com"
ACCEPT_JSON = "application/vnd.github+json"
ACCEPT_TEXTMATCH = "application/vnd.github+json, application/vnd.github.text-match+json"
ACCEPT_SEARCH_COMMITS = "application/vnd.github.cloak-preview+json"
ACCEPT_PULLS_FOR_COMMIT = "application/vnd.github.groot-preview+json"
HTTP_TIMEOUT = 20
# Backoff (with jitter) following best practices for secondary limits
RETRY_BACKOFF = [3, 8, 20, 60]  # seconds base; jitter ±30%


# --- Conditional Request Cache (ETag / Last-Modified) ---
class HTTPCache:
    """
    Minimal cache for ETag/Last-Modified + JSON payload.
    Key: canonical URL + sorted query string.
    """
    def __init__(self, backing):
        self._store = backing  # manager.dict for processes

    @staticmethod
    def _key(url: str, params: Optional[dict]) -> str:
        if not params:
            return url
        qs = urlencode(sorted((k, str(v)) for k, v in params.items()))
        return f"{url}?{qs}"

    def get_headers(self, url: str, params: Optional[dict]) -> dict:
        key = self._key(url, params)
        ent = self._store.get(key)
        h = {}
        if ent:
            if ent.get("etag"):
                h["If-None-Match"] = ent["etag"]
            elif ent.get("last_modified"):
                h["If-Modified-Since"] = ent["last_modified"]
        return h

    def update(self, url: str, params: Optional[dict], response: requests.Response, json_payload):
        key = self._key(url, params)
        etag = response.headers.get("ETag")
        lm = response.headers.get("Last-Modified")
        self._store[key] = {
            "etag": etag,
            "last_modified": lm,
            "json": json_payload,
            "fetched_at": int(time.time()),
        }

    def get_cached_json(self, url: str, params: Optional[dict]):
        key = self._key(url, params)
        ent = self._store.get(key)
        return ent.get("json") if ent else None


# Token rotator (1 token per request; 1 per worker in processing)
class TokenRotator:
    def __init__(self, tokens: List[str]):
        if not tokens:
            raise RuntimeError(
                "No valid GitHub token found. Export GITHUB_TOKENS='ghp_xxx,ghp_yyy,...'"
            )
        self._cycle = cycle(tokens)

    def headers(self, accept: Optional[str] = None) -> Dict[str, str]:
        tok = next(self._cycle)
        return {
            "Authorization": f"token {tok}",
            "Accept": accept or ACCEPT_JSON,
            "User-Agent": "faultpred-issue-miner/1.1",
        }


# --- STREAMING I/O HELPERS ---

def _final_path(base_name: str) -> str:
    return f"{base_name}_classified.csv"


def _part_classified_path(base_name: str) -> str:
    return f"{base_name}_classified.part.csv"


def _part_discovery_path(base_name: str) -> str:
    return f"{base_name}_repo_discovery.part.csv"


def _write_csv_append(path: str, df: pd.DataFrame):
    if df is None or df.empty:
        return
    header = not os.path.exists(path)
    df.to_csv(path, index=False, encoding="utf-8-sig", mode="a", header=header)


def load_stream_classified_partial(base_name: str) -> Optional[pd.DataFrame]:
    path = _part_classified_path(base_name)
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path, encoding="utf-8")
    except Exception as e:
        print(f"  -> Unable to read classification partial '{path}': {e}")
        return None


def load_stream_discovery_partial(base_name: str) -> Optional[pd.DataFrame]:
    path = _part_discovery_path(base_name)
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path, encoding="utf-8")
    except Exception as e:
        print(f"  -> Unable to read discovery partial '{path}': {e}")
        return None


# --- URL Utils ---

def _valid_repo(repo_full: Optional[str]) -> bool:
    s = (repo_full or "").strip()
    return bool(s) and ("/" in s) and (s.lower() not in {"nan", "none", "null"})


def sanitize_repo_fields(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure columns exist and do not become literal "nan"
    if "repo_full" not in df.columns:
        df["repo_full"] = ""
    if "Url" not in df.columns:
        df["Url"] = ""

    def _clean_repo(v):
        if not isinstance(v, str):
            return ""
        v2 = v.strip()
        return v2 if _valid_repo(v2) else ""

    def _clean_url(v):
        if not isinstance(v, str):
            return ""
        v2 = v.strip()
        return "" if v2.lower() in {"nan", "none", "null"} else v2

    df["repo_full"] = df["repo_full"].apply(_clean_repo)
    df["Url"] = df["Url"].apply(_clean_url)
    return df


def _repo_full_from_url(url: Optional[str]) -> Optional[str]:
    if not isinstance(url, str):
        return None
    m = re.search(r'github\.com/([^/]+)/([^/]+)', url)
    if not m:
        return None
    return f"{m.group(1)}/{m.group(2).replace('.git','')}"


def to_repo_full_name(repo: Optional[str], repo_url: Optional[str]) -> Optional[str]:
    if repo_url and "github.com" in repo_url:
        m = re.search(r"github\.com/([^/]+)/([^/]+)", repo_url)
        if m:
            return f"{m.group(1)}/{m.group(2).replace('.git','')}"
    if repo:
        if "/" in repo:
            owner, name = repo.split("/", 1)
            if owner and name:
                return f"{owner}/{name}"
    return None


def repo_url_from_fullname(fullname: str) -> str:
    return f"https://github.com/{fullname}"


# --- HTTP helpers with best practices ---
def _sleep_with_jitter(base_sec: int):
    jitter = base_sec * 0.3
    time.sleep(max(1, int(base_sec + random.uniform(-jitter, jitter))))


def gh_get_json(
    url: str,
    rot: TokenRotator,
    params=None,
    accept=None,
    retries: int = 3,
    http_cache: Optional[HTTPCache] = None,
    rename_map=None,
):
    """
    GET with:
      - follow redirects
      - respect rate limits (Retry-After / X-RateLimit-Reset)
      - conditional requests with ETag/Last-Modified (304 -> cache hit that does NOT consume primary rate limit)
    Returns: (json_payload, response_headers)
    """
    attempt = 0
    while True:
        try:
            headers = rot.headers(accept)
            if http_cache:
                headers.update(http_cache.get_headers(url, params))

            r = requests.get(
                url, headers=headers, params=params, timeout=HTTP_TIMEOUT, allow_redirects=True
            )

            # Handle permanent redirects (renamed repos): update shared mapping
            if r.history and rename_map is not None:
                for h in r.history:
                    if h.status_code == 301 and h.headers.get("Location"):
                        m_old = re.search(r'/repos/([^/]+/[^/]+)', h.url)
                        m_new = re.search(r'/repos/([^/]+/[^/]+)', r.url)
                        if m_old and m_new:
                            rename_map[m_old.group(1)] = m_new.group(1)

            if r.status_code == 304 and http_cache:
                cached = http_cache.get_cached_json(url, params)
                if cached is not None:
                    return cached, r.headers
                r.status_code = 200

            if r.status_code == 404:
                return None, r.headers

            if r.status_code in (403, 429):
                retry_after = r.headers.get("Retry-After")
                reset = r.headers.get("X-RateLimit-Reset")
                remaining = r.headers.get("X-RateLimit-Remaining")
                if remaining == "0" and reset:
                    try:
                        wait = max(1, int(float(reset)) - int(time.time()))
                    except Exception:
                        wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
                elif retry_after:
                    wait = max(1, int(float(retry_after)))
                else:
                    wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
                print(f"   ↳ {r.status_code} limit on {url}. Sleeping {wait}s ...")
                _sleep_with_jitter(wait)
                attempt += 1
                if attempt > retries:
                    r.raise_for_status()
                continue

            r.raise_for_status()
            payload = r.json() if r.content else None
            if http_cache and r.status_code == 200:
                http_cache.update(url, params, r, payload)
            return payload, r.headers

        except requests.exceptions.HTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status == 422:
                # Show GitHub's message so we know WHY the query is invalid.
                try:
                    err = e.response.json()
                except Exception:
                    err = {"message": e.response.text[:400] if e.response and e.response.text else "no body"}
                print(f"   ↳ 422 Validation Failed on {url} params={params} -> {err}")
                # Don't retry 422; just bubble up for the caller to decide.
                raise


# --- DISCOVERY / SEARCH (serial) ---
def discover_repo_by_sha(sha: str, rot: TokenRotator, http_cache: HTTPCache, rename_map=None) -> Optional[str]:
    if not sha or not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
        return None
    url = f"{GITHUB_API}/search/commits"
    try:
        data, _ = gh_get_json(
            url,
            rot,
            params={"q": sha},
            accept=ACCEPT_SEARCH_COMMITS,
            http_cache=http_cache,
            rename_map=rename_map,
        )
        items = (data or {}).get("items", [])
        if not items:
            return None
        for it in items:
            repo = it.get("repository", {})
            if not repo.get("fork") and repo.get("full_name"):
                return repo["full_name"]
        return items[0].get("repository", {}).get("full_name")
    except Exception:
        return None


# --- PARSING CLOSING KEYWORDS (unchanged) ---
_GENERIC_ISSUE_REF = re.compile(r"(?<!\w)#(?P<num>\d+)\b")
_CLOSING_RE = re.compile(
    r"(?is)\b(close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+"
    r"(?:(?:(?P<own>[\w\.-]+)/(?P<rep>[\w\.-]+))?#(?P<num>\d+)|https?://github\.com/(?P<own2>[\w\.-]+)/(?P<rep2>[\w\.-]+)/issues/(?P<num2>\d+))"
)


def extract_issue_refs(text: str, default_repo_full: Optional[str]) -> List[Tuple[str, int]]:
    refs = []
    if not text:
        return refs

    # closing keywords
    for m in _CLOSING_RE.finditer(text):
        owner = m.group("own") or m.group("own2")
        repo = m.group("rep") or m.group("rep2")
        num = int(m.group("num") or m.group("num2"))
        if owner and repo:
            refs.append((f"{owner}/{repo}", num))
        elif default_repo_full:
            refs.append((default_repo_full, num))

    # generic "#1234"
    for m in _GENERIC_ISSUE_REF.finditer(text):
        n = int(m.group("num"))
        if default_repo_full:
            refs.append((default_repo_full, n))

    # dedup
    out, seen = [], set()
    for k in refs:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


# --- GITHUB QUERIES (use gh_get_json + conditional cache) ---
def _paginate_search(url, rot, params, accept, http_cache, rename_map):
    out, page_url, page_params = [], url, dict(params or {})
    while True:
        try:
            data, headers = gh_get_json(
                page_url,
                rot,
                params=page_params,
                accept=accept,
                http_cache=http_cache,
                rename_map=rename_map,
            )
        except requests.exceptions.HTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if "/search/" in page_url and status == 422:
                print(f"   ↳ Search 422 on {page_url} with params={page_params} — skipping.")
                return out
            raise

        items = (data or {}).get("items", [])
        out.extend(items)

        link = (headers.get("link") or headers.get("Link") or "")
        next_url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                s = part[part.find("<") + 1 : part.find(">")]
                next_url = s
                break
        if next_url:
            page_url, page_params = next_url, None
            continue
        break
    return out


def search_issues_by_sha(
    repo_full: Optional[str],
    sha: str,
    rot: TokenRotator,
    http_cache: HTTPCache,
    max_pages: int = 2,
    rename_map=None,
) -> List[str]:
    if not sha or not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
        return []
    if not _valid_repo(repo_full):
        return []

    base = f"{GITHUB_API}/search/issues"

    urls = []

    def _push(items_):
        for it in (items_ or []):
            u = str(it.get("html_url") or "").replace("/pull/", "/issues/")
            if u and u not in urls:
                urls.append(u)

    # 7–12 characters is a good range for search; quote it
    short_len = 12 if len(sha) >= 12 else 7
    short_sha = sha[:short_len]
    quoted = f"\"{short_sha}\""  # quoting helps avoid odd parsing

    queries = [
        f"repo:{repo_full} {quoted} in:title,body is:issue",
        # only if nothing found, try PRs (still /search/issues, but they are PRs)
        f"repo:{repo_full} {quoted} in:title,body is:pr",
    ]

    for q in queries:
        # keep it safe wrt max length
        if len(q) > 240:
            continue
        try:
            items = _paginate_search(
                base,
                rot,
                {"q": q, "per_page": 100},
                ACCEPT_TEXTMATCH,
                http_cache,
                rename_map,
            )
            _push(items)
            if urls:
                break
        except requests.exceptions.HTTPError:
            # we already log 422 higher up; just move on
            continue

    return urls


def pulls_for_commit(
    repo_full: Optional[str],
    sha: str,
    rot: TokenRotator,
    http_cache: HTTPCache,
    max_items: int = 10,
    rename_map=None,
) -> List[int]:
    if not repo_full or not sha:
        return []
    repo_key = (rename_map.get(repo_full, repo_full) if rename_map is not None else repo_full)
    url = f"{GITHUB_API}/repos/{repo_key}/commits/{sha}/pulls"
    try:
        data, _ = gh_get_json(
            url,
            rot,
            accept=ACCEPT_PULLS_FOR_COMMIT,
            params={"per_page": max_items},
            http_cache=http_cache,
            rename_map=rename_map,
        )
        return [p.get("number") for p in (data or []) if p.get("number")]
    except Exception:
        return []


def pr_body(
    repo_full: str,
    pr_number: int,
    rot: TokenRotator,
    http_cache: HTTPCache,
    rename_map=None,
) -> str:
    try:
        repo_key = (rename_map.get(repo_full, repo_full) if rename_map is not None else repo_full)
        url = f"{GITHUB_API}/repos/{repo_key}/pulls/{pr_number}"
        data, _ = gh_get_json(url, rot, http_cache=http_cache, rename_map=rename_map)
        if data is None:
            return ""
        return data.get("body") or ""
    except Exception:
        return ""


def get_commit_date(
    repo_full: Optional[str],
    sha: str,
    rot: TokenRotator,
    http_cache: HTTPCache,
    rename_map=None,
) -> Optional[pd.Timestamp]:
    """
    Returns the commit date (author date preferred, otherwise committer date) as UTC Timestamp.
    """
    if not repo_full or not sha:
        return None
    repo_key = (rename_map.get(repo_full, repo_full) if rename_map is not None else repo_full)
    url = f"{GITHUB_API}/repos/{repo_key}/commits/{sha}"
    try:
        data, _ = gh_get_json(url, rot, http_cache=http_cache, rename_map=rename_map)
        if not data:
            return None
        c = (data.get("commit") or {})
        date_str = ((c.get("author") or {}).get("date")) or ((c.get("committer") or {}).get("date"))
        return pd.to_datetime(date_str, utc=True) if date_str else None
    except Exception:
        return None


def get_issue_details_from_api(
    issue_url: str,
    details_cache,
    rot: TokenRotator,
    http_cache: HTTPCache,
    rename_map=None,
) -> Dict[str, Optional[str]]:
    """
    Fetch issue details (author, association, body, created_at, labels, milestone info)
    and cache the result. Returns a dict with lowercase, comma-joined labels.
    """
    empty = {
        'author': None,
        'author_assoc': None,
        'full_body': None,
        'created_at': None,
        'labels': '',
        'milestone_state': None,
        'milestone_title': None,
        'milestone_due_on': None,
    }
    if not isinstance(issue_url, str) or 'github.com' not in issue_url:
        return empty
    if issue_url in details_cache:
        return details_cache[issue_url]

    m = re.search(r'github\.com/([^/]+)/([^/]+)/issues/(\d+)', issue_url)
    if not m:
        details_cache[issue_url] = empty
        return empty

    owner, repo, issue_number = m.groups()
    repo_key = (
        rename_map.get(f"{owner}/{repo}", f"{owner}/{repo}") if rename_map is not None else f"{owner}/{repo}"
    )
    api_url = f'{GITHUB_API}/repos/{repo_key}/issues/{issue_number}'

    try:
        data, _ = gh_get_json(api_url, rot, accept=ACCEPT_JSON, http_cache=http_cache, rename_map=rename_map)
        if not data:
            result = empty
        else:
            author = (data.get('user') or {}).get('login')
            author_assoc = (data.get('author_association') or None)  # OWNER, MEMBER, CONTRIBUTOR, FIRST_TIME_CONTRIBUTOR, NONE
            full_body = (data.get('body') or '')
            created_at = data.get('created_at')
            labels = [lb.get('name') for lb in (data.get('labels') or []) if lb.get('name')]

            ms = data.get('milestone') or {}
            milestone_state = ms.get('state')  # 'open' | 'closed' | None
            milestone_title = ms.get('title')
            milestone_due_on = ms.get('due_on')  # ISO8601 or None

            result = {
                'author': author,
                'author_assoc': author_assoc,
                'full_body': full_body,
                'created_at': created_at,
                'labels': ','.join((l or '').lower() for l in labels),
                'milestone_state': (milestone_state or '').lower() or None,
                'milestone_title': milestone_title or None,
                'milestone_due_on': milestone_due_on or None,
            }
        details_cache[issue_url] = result
        return result
    except requests.exceptions.RequestException as e:
        print(f"  -> API error for {api_url} (PID {os.getpid()}): {e}")
        details_cache[issue_url] = empty
        return empty


def get_contributors_from_remote_repo(
    repo_url: str,
    contributors_cache,
    rot: TokenRotator,
    http_cache: HTTPCache,
    rename_map=None,
) -> Set[str]:
    m = re.search(r'github\.com/([^/]+)/([^/]+)', str(repo_url))
    if not m:
        return set()

    owner, repo = m.groups()
    repo_key_raw = f"{owner}/{repo.replace('.git','')}"
    repo_key = rename_map.get(repo_key_raw, repo_key_raw) if rename_map is not None else repo_key_raw
    if repo_key in contributors_cache:
        return set(contributors_cache[repo_key])

    api_url = f'{GITHUB_API}/repos/{repo_key}/contributors'
    contributor_logins: Set[str] = set()
    page_url = api_url
    params = {'per_page': 100}

    while True:
        try:
            data, headers = gh_get_json(
                page_url,
                rot,
                params=params,
                accept=ACCEPT_JSON,
                http_cache=http_cache,
                rename_map=rename_map,
            )
            users = data or []
            if not users:
                break
            page_logins = {
                u.get('login') for u in users
                if (u.get('type') == 'User') and u.get('login') and '[bot]' not in u.get('login', '')
            }
            contributor_logins.update(page_logins)

            link = headers.get('link') or headers.get('Link')
            if link and 'rel="next"' in link:
                next_url = None
                for part in link.split(','):
                    if 'rel="next"' in part:
                        s = part[part.find('<') + 1 : part.find('>')]
                        next_url = s
                        break
                if next_url:
                    page_url = next_url
                    params = None
                    continue
            break
        except requests.exceptions.RequestException as e:
            print(f"  -> API error for contributors of {repo_key} (PID {os.getpid()}): {e}")
            break

    contributors_cache[repo_key] = list(contributor_logins)
    return contributor_logins


def get_first_release_date(
    repo_url: str,
    release_cache,
    rot: TokenRotator,
    http_cache: HTTPCache,
    rename_map=None,
) -> Optional[pd.Timestamp]:
    m = re.search(r'github\.com/([^/]+)/([^/]+)', str(repo_url))
    if not m:
        return None

    owner, repo = m.groups()
    repo_key_raw = f"{owner}/{repo.replace('.git', '')}"
    repo_key = rename_map.get(repo_key_raw, repo_key_raw) if rename_map is not None else repo_key_raw

    cached = release_cache.get(repo_key)
    if cached is not None:
        return cached

    base_url = f"{GITHUB_API}/repos/{repo_key}/releases"
    first_release_date: Optional[pd.Timestamp] = None

    try:
        data, headers = gh_get_json(
            base_url,
            rot,
            params={'per_page': 1, 'page': 1},
            accept=ACCEPT_JSON,
            http_cache=http_cache,
            rename_map=rename_map,
        )
        link = headers.get('link') or headers.get('Link')
        target_url = base_url
        target_params = {'per_page': 100}

        if link and 'rel="last"' in link:
            for part in link.split(','):
                if 'rel="last"' in part:
                    u = part[part.find('<') + 1 : part.find('>')]
                    target_url = u
                    target_params = None
                    break

        releases, _ = gh_get_json(
            target_url,
            rot,
            params=target_params,
            accept=ACCEPT_JSON,
            http_cache=http_cache,
            rename_map=rename_map,
        )
        releases = releases or []
        for rel in reversed(releases):
            if not rel.get('prerelease', False) and rel.get('created_at'):
                first_release_date = pd.to_datetime(rel['created_at'], utc=True)
                break

    except requests.exceptions.RequestException:
        release_cache[repo_key] = None
        return None

    release_cache[repo_key] = first_release_date
    return first_release_date


# --- HEURISTIC ---
def classify_bug(row, shared_caches, rot: TokenRotator, http_cache: HTTPCache) -> Tuple[str, str]:
    """
    Strict output: only 'pre-release' or 'post-release'.

    Heuristic (general-purpose):
      1) Keep existing early signals (labels/text/milestones) but NEVER return non-bug/feature here.
      2) If still undecided, FALLBACK #1: issue author
            - external reporter (non-contributor & assoc NONE/FIRST_TIMER/…) -> post-release
            - core/contributor -> pre-release
      3) If still undecided, FALLBACK #2: commit date vs first stable release
            - commit < first_release -> pre-release
            - else (>= or only commit known) -> post-release
      4) Final safety default -> pre-release
    """
    import re
    import pandas as pd

    repo_url = row.get('Url')
    repo_full = str(row.get('repo_full') or '')
    commit_sha = str(row.get('commit') or '')
    issue_full_body = str(row.get('issue_full_body', '') or '')
    issue_labels = str(row.get('issue_labels', '') or '').lower()
    issue_author = row.get('issue_author', None)
    author_assoc = str(row.get('issue_author_assoc') or '').upper()  # OWNER|MEMBER|CONTRIBUTOR|FIRST_TIME_CONTRIBUTOR|NONE|...
    issue_created_at = row.get('issue_created_at')
    ms_state = (str(row.get('issue_milestone_state') or '').lower() or None)  # 'open'|'closed'|None
    ms_title = str(row.get('issue_milestone_title') or '')
    ms_due_on = row.get('issue_milestone_due_on')  # pd.Timestamp or NaT

    text = issue_full_body.lower()

    # --- Label/text patterns (kept) ---
    nonbug_label_patterns = [
        r'\bquestion\b', r'\bsupport\b', r'\busage\b', r'\bhow[\s-]?to\b',
        r'\bdocumentation\b', r'\bdocs?\b', r'\bdiscussion\b'
    ]
    bug_label_patterns = [
        r'\bbug\b', r'\btype[:/\s-]?bug\b', r'\bkind[:/\s-]?bug\b',
        r'\bdefect\b', r'\bbugfix\b', r'\bp[:/\s-]?bug\b', r'\bcategory[:/\s-]?bug\b'
    ]
    feature_label_patterns = [r'\benhancement\b', r'\bfeature(-request)?\b', r'\bproposal\b', r'\bidea\b']
    regression_label_pattern = r'\bregression(s)?\b'
    affects_stable_pattern = r'affects(?:-version[s]?)?[:/]\s*(?![-\w]*snapshot)'
    version_pattern = r'(\b(v|ver|version|build|release|版本)\s*#?[\d\.]+\b)|(\b[\d\.]+\s*(v|ver|version|build|release|版本)\b)'
    prerelease_qualifiers = r'\b(snapshot|nightly|canary|alpha|beta|rc|preview|insider)\b'

    # --- Early concrete signals (keep & return) ---
    if pd.notna(repo_url) and pd.notna(issue_created_at):
        frd = get_first_release_date(
            repo_url,
            shared_caches['release'],
            rot,
            http_cache,
            rename_map=shared_caches.get('rename_map'),
        )
        if frd is not None and issue_created_at < frd:
            return ('pre-release', "Issue created before the first stable release")

    if re.search(affects_stable_pattern, issue_labels):
        return ('post-release', "Detected 'affects' label for stable version")

    if re.search(version_pattern, text) and not re.search(r'\b(snapshot|develop)\b', text):
        return ('post-release', "Detected stable numeric version in issue text")

    if re.search(regression_label_pattern, issue_labels):
        return ('post-release', "Detected 'regression' label")

    # --- Contributors set (per repo) ---
    contributors_set: Set[str] = set()
    if pd.notna(repo_url):
        m = re.search(r'github\.com/([^/]+)/([^/]+)', str(repo_url))
        if m:
            repo_key = f"{m.group(1)}/{m.group(2).replace('.git', '')}"
            if repo_key in shared_caches['contributors']:
                contributors_set = set(shared_caches['contributors'][repo_key])
            else:
                contributors_set = get_contributors_from_remote_repo(
                    repo_url,
                    shared_caches['contributors'],
                    rot,
                    http_cache,
                    rename_map=shared_caches.get('rename_map'),
                )

    is_contributor = (issue_author in contributors_set) if issue_author else False

    # Non-contributor + 'bug' label (or synonyms) is strong post-release
    has_bug_label = any(re.search(p, issue_labels) for p in bug_label_patterns)
    if has_bug_label and not is_contributor and issue_author is not None:
        return ('post-release', "Non-contributor author with bug/defect label")

    # --- Soft scoring (kept), but we only map to pre/post at the end ---
    post_score = 0.0
    pre_score = 0.0

    if ms_state == 'closed':
        post_score += 2.0
    elif ms_state == 'open':
        if isinstance(ms_due_on, pd.Timestamp) and pd.notna(ms_due_on) and pd.notna(issue_created_at):
            if ms_due_on >= issue_created_at:
                pre_score += 1.0
    if ms_title and re.search(prerelease_qualifiers, ms_title.lower()):
        pre_score += 1.0

    # internal test indicators
    if any(re.search(pattern, text) for pattern in internal_test_indicators):
        pre_score += 2.0
    if re.search(prerelease_qualifiers, text) or re.search(prerelease_qualifiers, issue_labels):
        pre_score += 1.0

    # bug-report-like templates lean slightly post
    if any(re.search(phrase, text) for phrase in github_template_phrases):
        post_score += 1.0
    bug_report_keywords_local = [
        'issue description', 'steps to reproduce', 'expected behavior', 'actual behavior',
        'reproduce', 'environment', 'using', 'my setup', 'running on', 'configuration',
        'operating system', 'java version', '复现', 'bug', '复現'
    ]
    if any(k in text for k in bug_report_keywords_local):
        post_score += 1.0

    # We ignore pure 'feature'/'non-bug' label outcomes here; the heuristic is for bug issues.

    # --- Decision by scores (post vs pre) ---
    if post_score > pre_score:
        return ('post-release', f"Score post={post_score:.1f} > pre={pre_score:.1f}")
    if pre_score > post_score:
        return ('pre-release', f"Score pre={pre_score:.1f} > post={post_score:.1f}")

    # ================== FALLBACKS ==================

    # Fallback #1: issue author
    external_assoc = author_assoc in {'', 'NONE', 'FIRST_TIME_CONTRIBUTOR', 'FIRST_TIMER'}
    if issue_author is not None:
        if not is_contributor and external_assoc:
            return ('post-release', "Author fallback: external reporter")
        else:
            return ('pre-release', "Author fallback: core member/contributor")

    # Fallback #2: commit date vs first stable release
    rf = repo_full or to_repo_full_name(None, repo_url)
    cd = get_commit_date(rf, commit_sha, rot, http_cache, rename_map=shared_caches.get('rename_map')) if rf else None
    frd = get_first_release_date(
        repo_url,
        shared_caches['release'],
        rot,
        http_cache,
        rename_map=shared_caches.get('rename_map'),
    ) if repo_url else None

    if cd is not None and frd is not None:
        if cd < frd:
            return ('pre-release', "Fallback by date: commit < first release")
        else:
            return ('post-release', "Fallback by date: commit ≥ first release")
    if cd is not None and frd is None:
        # If we know the commit date but not the first release, be conservative and treat as pre-release.
        return ('pre-release', "Fallback by date: unknown first release → assume pre-release")

    # Final default
    return ('pre-release', "Final default: pre-release")


# --- PROCESSING ---
def build_issue_urls_for_row(row, rot: TokenRotator, http_cache: HTTPCache, rename_map) -> List[str]:
    repo_full = str(row.get("repo_full") or "").strip()
    repo_field = str(row.get("repo", "")).strip() or None
    repo_url_field = str(row.get("repo_url", "")).strip() or None
    commit_sha = str(row.get("commit", "")).strip()
    msg = str(row.get("msg", "") or "")

    if not _valid_repo(repo_full):
        repo_full = to_repo_full_name(repo_field, repo_url_field) or ""

    urls: List[str] = []

    # 1) Direct refs in commit message (cheap)
    for (owner_repo, num) in extract_issue_refs(msg, repo_full):
        urls.append(f"https://github.com/{owner_repo}/issues/{num}")

    # 2) PR body (cheap-ish, but much lighter than Search)
    if repo_full and not urls:
        pr_numbers = pulls_for_commit(repo_full, commit_sha, rot, http_cache, max_items=10, rename_map=rename_map)
        for pr_num in pr_numbers:
            body = pr_body(repo_full, pr_num, rot, http_cache, rename_map=rename_map)
            for (owner_repo, num) in extract_issue_refs(body, repo_full):
                urls.append(f"https://github.com/{owner_repo}/issues/{num}")

    # 3) Fallback: Search (heavy) — only if enabled
    if not urls and ALLOW_SEARCH:
        urls.extend(search_issues_by_sha(repo_full, commit_sha, rot, http_cache, rename_map=rename_map))

    # dedup + normalize
    dedup, seen = [], set()
    for u in urls:
        u = u.replace("/pull/", "/issues/")
        if u not in seen:
            seen.add(u)
            dedup.append(u)
    return dedup


def expand_rows_with_issues(df: pd.DataFrame, rot: TokenRotator, http_cache: HTTPCache, rename_map) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        repo_full = str(row.get("repo_full") or "").strip()
        repo_url_norm = str(row.get("Url") or "").strip()

        issue_urls = build_issue_urls_for_row(row, rot, http_cache, rename_map)

        base = row.to_dict()
        if not repo_url_norm and repo_full:
            repo_url_norm = repo_url_from_fullname(repo_full)
        base["Url"] = repo_url_norm

        # A single row per commit: take at most the first issue found
        rec = dict(base)
        rec["linked_issue_url"] = issue_urls[0] if issue_urls else ""
        records.append(rec)

    cols = list(df.columns) + ["Url", "linked_issue_url"]
    return pd.DataFrame.from_records(records) if records else pd.DataFrame(columns=cols)


def process_chunk(chunk_data):
    try:
        chunk_df, github_token, shared_caches, base_name = chunk_data
        pid = os.getpid()
        print(f"  -> Worker PID:{pid} started with token ...{github_token[-4:]} for {len(chunk_df)} commit rows.")

        rot = TokenRotator([github_token])
        http_cache = HTTPCache(shared_caches['http'])
        rename_map = shared_caches.get('rename_map')

        expanded = expand_rows_with_issues(chunk_df, rot, http_cache, rename_map)
        if expanded.empty:
            print(f"  -> Worker PID:{pid}: no rows after expansion.")
            return None

        part_path = _part_classified_path(base_name)
        lock = shared_caches.get('csv_lock')
        STREAM_BATCH = 200

        total_rows = len(expanded)
        for start in range(0, total_rows, STREAM_BATCH):
            end = min(start + STREAM_BATCH, total_rows)
            batch = expanded.iloc[start:end].copy()

            details_series = batch['linked_issue_url'].apply(
                lambda url: get_issue_details_from_api(
                    url, shared_caches['details'], rot, http_cache, rename_map=rename_map
                )
                if isinstance(url, str) and url else {
                    'author': None, 'author_assoc': None, 'full_body': '',
                    'created_at': None, 'labels': '',
                    'milestone_state': None, 'milestone_title': None, 'milestone_due_on': None
                }
            )

            batch['issue_author'] = details_series.apply(lambda d: d.get('author'))
            batch['issue_author_assoc'] = details_series.apply(lambda d: d.get('author_assoc'))
            batch['issue_full_body'] = details_series.apply(lambda d: d.get('full_body'))
            batch['issue_created_at'] = pd.to_datetime(
                details_series.apply(lambda d: d.get('created_at')),
                errors='coerce',
                utc=True,
            )
            batch['issue_labels'] = details_series.apply(lambda d: d.get('labels', '') or '')
            batch['issue_milestone_state'] = details_series.apply(lambda d: d.get('milestone_state'))
            batch['issue_milestone_title'] = details_series.apply(lambda d: (d.get('milestone_title') or ''))
            batch['issue_milestone_due_on'] = pd.to_datetime(
                details_series.apply(lambda d: d.get('milestone_due_on')),
                errors='coerce',
                utc=True,
            )

            classification_results = batch.apply(
                lambda row: classify_bug(row, shared_caches, rot, http_cache),
                axis=1,
            )

            batch[['classification', 'classification_reason']] = pd.DataFrame(
                classification_results.tolist(),
                index=batch.index,
            )

            # Fallback for commits with no issue: commit date vs first stable release
            mask_no_issue = batch['linked_issue_url'] == ""
            if mask_no_issue.any():
                for idx in batch.index[mask_no_issue]:
                    repo_full_i = str(batch.at[idx, 'repo_full'] or '')
                    repo_url_i = str(batch.at[idx, 'Url'] or '')
                    sha_i = str(batch.at[idx, 'commit'] or '')
                    cd = get_commit_date(
                        repo_full_i,
                        sha_i,
                        rot,
                        http_cache,
                        rename_map=rename_map,
                    )
                    frd = (
                        get_first_release_date(
                            repo_url_i,
                            shared_caches['release'],
                            rot,
                            http_cache,
                            rename_map=rename_map,
                        )
                        if repo_url_i
                        else None
                    )
                    if (cd is not None) and ((frd is None) or (cd < frd)):
                        batch.at[idx, 'classification'] = 'pre-release'
                        batch.at[idx, 'classification_reason'] = 'Fallback: commit before first release'
                    else:
                        batch.at[idx, 'classification'] = 'unknown'
                        batch.at[idx, 'classification_reason'] = 'No issue found; commit ≥ first release or date unknown'

            if lock is not None:
                with lock:
                    _write_csv_append(part_path, batch)
            else:
                _write_csv_append(part_path, batch)

            print(
                f"    · PID:{pid} wrote batch {start}-{end-1} ({end-start} rows) → {os.path.basename(part_path)}"
            )

        print(f"  -> Worker PID:{pid} completed streaming. Total rows written: {total_rows}")
        return None

    except Exception as e:
        print(f"  -> Worker {os.getpid()} fatal error: {e}")
        traceback.print_exc()
        return None


# --- DEDUP / LOADING ---
def load_existing_output(base_name: str) -> Optional[pd.DataFrame]:
    output_filename = f"{base_name}_classified.csv"
    if not os.path.exists(output_filename):
        return None
    try:
        df = pd.read_csv(output_filename, encoding="utf-8")
        if "repo_full" not in df.columns:
            df["repo_full"] = df.get("repo_full", pd.NA)
        mask_missing = df["repo_full"].isna() | (df["repo_full"] == "")
        if mask_missing.any():
            df.loc[mask_missing, "repo_full"] = df.loc[mask_missing, "Url"].apply(_repo_full_from_url)
        return df
    except Exception as e:
        print(f"  -> Unable to read existing output: {e}. It will be regenerated.")
        return None


def dedup_final(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("repo_full", "commit", "linked_issue_url"):
        if col not in df.columns:
            df[col] = ""
    return df.drop_duplicates(subset=["repo_full", "commit", "linked_issue_url"])


def resolve_repo_full_for_all_rows(df: pd.DataFrame, base_name: str, shared_caches) -> pd.DataFrame:
    """
    - Uses discovery partial if present (commit -> repo_full/Url)
    - Periodically saves resolutions to <base>_repo_discovery.part.csv
    - Discovery is serial (best practice)
    """
    rot = TokenRotator(GITHUB_TOKENS)
    with Manager() as _dummy:
        http_cache = HTTPCache(_dummy.dict())

    sha2repo = shared_caches.get('sha2repo')
    rename_map = shared_caches.get('rename_map')

    # Prefill from discovery partial
    discovery_partial = load_stream_discovery_partial(base_name)
    prefilled: Dict[str, Tuple[str, Optional[str]]] = {}
    if discovery_partial is not None and not discovery_partial.empty:
        for _, r in discovery_partial.iterrows():
            c = str(r.get("commit") or "").strip()
            rf = str(r.get("repo_full") or "").strip()
            u = str(r.get("Url") or "") or None
            if c and rf:
                prefilled[c] = (rf, u)

    SAVE_EVERY = 50
    pending_rows = []  # accumulate rows to be appended periodically

    def _resolve_one(row):
        # 1) prefer already known values
        sha = str(row.get("commit") or "").strip()
        if sha in prefilled:
            rf, u = prefilled[sha]
            if rf == "!!UNRESOLVED!!":
                return "", None
            return rf, (u or (repo_url_from_fullname(rf) if rf else None))

        # 2) derive from repo/repo_url in input
        repo_full = to_repo_full_name(str(row.get("repo") or ""), str(row.get("repo_url") or ""))
        if repo_full:
            url = repo_url_from_fullname(repo_full)
            return repo_full, url

        # 3) shared cache
        if sha and sha in sha2repo:
            rf = sha2repo[sha]
            return rf, (repo_url_from_fullname(rf) if rf else None)

        # 4) discovery via search commits
        rf2 = discover_repo_by_sha(sha, rot, http_cache, rename_map=rename_map) or ""
        if sha:
            sha2repo[sha] = rf2
        url2 = repo_url_from_fullname(rf2) if rf2 else None

        # Accumulate for periodic saving
        pending_rows.append({
            "commit": sha,
            "repo_full": rf2 if rf2 else "!!UNRESOLVED!!",
            "Url": url2 if url2 else ""
        })
        if len(pending_rows) >= SAVE_EVERY:
            _write_csv_append(_part_discovery_path(base_name), pd.DataFrame(pending_rows))
            pending_rows.clear()

        return rf2, url2

    repo_fulls, urls = [], []
    for _, r in df.iterrows():
        rf, u = _resolve_one(r)
        repo_fulls.append(rf)
        urls.append(u)

    # final flush
    if pending_rows:
        _write_csv_append(_part_discovery_path(base_name), pd.DataFrame(pending_rows))
    out = df.copy()
    out["repo_full"] = repo_fulls
    out["Url"] = urls
    return out


def partition_by_repo(df: pd.DataFrame, num_bins: int) -> List[pd.DataFrame]:
    key_col = "repo_full"
    df2 = df.copy()
    df2[key_col] = df2[key_col].fillna("").replace("", "__unknown__")
    grouped = list(df2.groupby(df2[key_col]))
    grouped.sort(key=lambda kv: len(kv[1]), reverse=True)
    bins = [[] for _ in range(num_bins)]
    sizes = [0] * num_bins
    for key, gdf in grouped:
        if key == "__unknown__":
            i = sizes[:max(1, min(2, num_bins))].index(min(sizes[:max(1, min(2, num_bins))]))
        else:
            i = sizes.index(min(sizes))
        bins[i].append(gdf)
        sizes[i] += len(gdf)
    return [pd.concat(parts, ignore_index=True) for parts in bins if parts]


def read_any_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path, encoding="utf-8", on_bad_lines='warn')
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=0)
    elif ext in (".jsonl", ".json"):
        df = pd.read_json(path, lines=True)
    else:
        raise ValueError(f"Unsupported format: {ext}")

    # Normalize common column aliases (CSV-friendly)
    rename_map = {}

    # commit_* -> commit  (add case-insensitive support incl. 'Commit_sha')
    if "commit" not in df.columns:
        for c in df.columns:
            if str(c).strip().lower() in {"commit_sha", "sha", "hash"}:
                rename_map[c] = "commit"
                break
        if "Commit_sha" in df.columns:  # explicit common variant
            rename_map["Commit_sha"] = "commit"

    # map repo/url variants -> repo_url (include 'Url'/'url')
    if ("repo" not in df.columns) and ("repo_url" not in df.columns):
        for c in df.columns:
            if str(c).strip().lower() in {"github_url", "repository_url", "repo_html_url", "url"}:
                rename_map[c] = "repo_url"
                break
        if "Url" in df.columns:
            rename_map["Url"] = "repo_url"

    if rename_map:
        df = df.rename(columns=rename_map)

    if "commit" not in df.columns:
        raise ValueError("Column 'commit' is missing after load.")
    if "repo" not in df.columns and "repo_url" not in df.columns:
        raise ValueError("Need either 'repo' or 'repo_url' (map 'Url' → 'repo_url').")

    # Keep original 'Url' mirror if later logic expects it
    if "Url" not in df.columns:
        df["Url"] = df.get("repo_url", "")

    return df


# --- MAIN ---
def main():
    parser = argparse.ArgumentParser(
        description="Search issues linked to commits and classify them heuristically as pre/post-release."
    )
    parser.add_argument(
        "-f",
        "--file",
        type=str,
        help="Path to a CSV/XLSX file to analyze.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of workers for processing (default: auto, 1 token per worker).",
    )
    parser.add_argument(
        "--reanalyze-unknown",
        action="store_true",
        help="Reprocess pairs already present but classified as unknown",
    )
    parser.add_argument(
        "--skip-discovery",
        action="store_true",
        help="Skip resolve_repo_full_for_all_rows; use existing repo_full/Url fields",
    )
    args = parser.parse_args()

    if not GITHUB_TOKENS:
        print("No valid GitHub token (env GITHUB_TOKENS). Cannot proceed.")
        sys.exit(1)

    files: List[str]
    if args.file:
        if os.path.exists(args.file):
            files = [args.file]
        else:
            print(f"File '{args.file}' not found.")
            sys.exit(1)
    else:
        files = glob.glob("*.csv") + glob.glob("*.xlsx")

    if not files:
        print("No CSV/XLSX file found in the current folder.")
        sys.exit(0)

    NUM_WORKERS = max(1, min(args.concurrency, len(GITHUB_TOKENS)))
    print(f"Found {len(files)} file(s) to analyze with {NUM_WORKERS} worker(s) (SHA discovery is serial).")
    print("-" * 50)

    total_pre = total_post = total_feature = total_non_bug = total_unknown = 0

    # Shared caches and structures across processes
    with Manager() as manager, cf.ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        shared_caches = {
            'contributors': manager.dict(),
            'details': manager.dict(),
            'release': manager.dict(),
            'http': manager.dict(),
            'sha2repo': manager.dict(),
            'rename_map': manager.dict(),
            # Lock for CSV header race
            'csv_lock': manager.Lock(),
        }

        for path in files:
            base_name, _ = os.path.splitext(os.path.basename(path))
            if base_name.endswith("_classified"):
                print(f"Skipping already processed file: '{os.path.basename(path)}'")
                continue

            print(f"Analyzing: '{os.path.basename(path)}'")
            try:
                df = read_any_table(path)

                if not ("repo" in df.columns or "repo_url" in df.columns):
                    print("  -> File must contain 'commit' and ('repo' or 'repo_url'). Skipping file.")
                    print("-" * 50)
                    continue

                df.dropna(subset=['commit'], inplace=True)
                if df.empty:
                    print("  -> No rows with a valid commit value. Skipping file.")
                    continue

                # Resolve repos once (serial, with conditional cache) — uses shared cache
                if not args.skip_discovery:
                    df = resolve_repo_full_for_all_rows(df, base_name, shared_caches)

                df = sanitize_repo_fields(df)

                # Load any existing full output and partial
                existing_df = load_existing_output(base_name)
                if existing_df is not None:
                    existing_df = sanitize_repo_fields(existing_df)

                partial_cls_df = load_stream_classified_partial(base_name)
                if existing_df is not None and partial_cls_df is not None:
                    existing_df = dedup_final(pd.concat([existing_df, partial_cls_df], ignore_index=True))
                elif existing_df is None and partial_cls_df is not None:
                    existing_df = dedup_final(partial_cls_df)

                # Backfill repo_full/Url in the new input from existing output by commit
                if existing_df is not None and not existing_df.empty:
                    # commit -> repo_full
                    commit2repo = (
                        existing_df
                        .dropna(subset=["commit"])
                        .drop_duplicates(subset=["commit"], keep="last")
                        .set_index("commit")["repo_full"]
                        .to_dict()
                    )
                    # commit -> Url
                    commit2url = (
                        existing_df
                        .dropna(subset=["commit"])
                        .drop_duplicates(subset=["commit"], keep="last")
                        .set_index("commit")["Url"]
                        .to_dict()
                    )

                    df["repo_full"] = df["repo_full"].astype(str)
                    df.loc[(df["repo_full"] == "") | (df["repo_full"].isna()), "repo_full"] = (
                        df["commit"].map(commit2repo).fillna("")
                    )

                    if "Url" not in df.columns:
                        df["Url"] = ""
                    df["Url"] = df["Url"].astype(str)
                    df.loc[(df["Url"] == "") | (df["Url"].isna()), "Url"] = (
                        df["commit"].map(commit2url).fillna("")
                    )

                processed_pairs = set()
                unknown_pairs = set()

                if existing_df is not None and not existing_df.empty:
                    # pairs already with DEFINITIVE outcome (different from unknown)
                    non_unknown = existing_df[existing_df["classification"] != "unknown"]
                    if not non_unknown.empty:
                        processed_pairs = set(
                            map(
                                tuple,
                                non_unknown[["repo_full", "commit"]].dropna().drop_duplicates().values,
                            )
                        )
                    # unknown pairs (candidates to reprocess)
                    unk = existing_df[existing_df["classification"] == "unknown"]
                    if not unk.empty:
                        unknown_pairs = set(
                            map(
                                tuple,
                                unk[["repo_full", "commit"]].dropna().drop_duplicates().values,
                            )
                        )

                # collect commits explicitly marked unresolved in discovery partial
                discovery_partial = load_stream_discovery_partial(base_name)
                unresolved_shas = set()
                if discovery_partial is not None and not discovery_partial.empty:
                    unresolved_shas = {
                        str(r.get("commit")).strip()
                        for _, r in discovery_partial.iterrows()
                        if str(r.get("repo_full")) == "!!UNRESOLVED!!"
                    }

                def _pair(row):
                    return (str(row.get("repo_full") or ""), str(row.get("commit") or ""))

                # skip only non-unknown already definitive;
                # if --reanalyze-unknown is set, include already-known unknown pairs
                mask_new = ~df.apply(lambda r: _pair(r) in processed_pairs, axis=1)
                if args.reanalyze_unknown:
                    mask_new |= df.apply(lambda r: _pair(r) in unknown_pairs, axis=1)

                # always exclude unresolved discovery
                mask_new &= ~df["commit"].astype(str).str.strip().isin(unresolved_shas)

                df_new = df[mask_new].copy()
                df_new = sanitize_repo_fields(df_new)

                df_new["repo_full"] = df_new["repo_full"].astype(str)
                mask_rf = df_new["repo_full"].isna() | (df_new["repo_full"].str.strip() == "")
                if mask_rf.any():
                    df_new.loc[mask_rf, "repo_full"] = df_new.loc[mask_rf].apply(
                        lambda r: to_repo_full_name(
                            str(r.get("repo") or ""),
                            str(r.get("repo_url") or ""),
                        )
                        or "",
                        axis=1,
                    )

                # Url (normalize from repo_full if missing)
                df_new["Url"] = df_new["Url"].astype(str)
                mask_url = df_new["Url"].isna() | (df_new["Url"].str.strip() == "")
                if mask_url.any():
                    df_new.loc[mask_url, "Url"] = df_new.loc[mask_url, "repo_full"].apply(
                        lambda rf: repo_url_from_fullname(rf) if rf else ""
                    )

                uniq = df_new["repo_full"].replace("", pd.NA).dropna().nunique()
                print(f"unique repos after prefill = {uniq}")

                num_chunks = min(NUM_WORKERS, max(1, uniq))
                chunks = partition_by_repo(df_new, num_chunks)

                token_cycle = cycle(GITHUB_TOKENS)
                tasks = []
                for ch in chunks:
                    if ch.empty:
                        continue
                    token = next(token_cycle)
                    tasks.append((ch, token, shared_caches, base_name))

                if not tasks:
                    print("  -> No tasks to execute for this file.")
                    continue

                print(
                    f"  -> Starting processing of {len(df_new)} rows on {len(tasks)} workers (partition by repo)..."
                )
                for _ in tqdm(
                    executor.map(process_chunk, tasks),
                    total=len(tasks),
                    desc="  Processing chunks",
                ):
                    pass

                # Reload classification partial and consolidate with history
                partial_cls_df = load_stream_classified_partial(base_name)
                pieces = []
                if existing_df is not None and not existing_df.empty:
                    pieces.append(existing_df)
                if partial_cls_df is not None and not partial_cls_df.empty:
                    pieces.append(partial_cls_df)

                final_df = (pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame())

                # Output JSONL: same rows/fields as input + extra fields
                out_df = df.merge(
                    final_df[['commit', 'classification', 'classification_reason']],
                    on='commit',
                    how='left',
                )
                out_df['classification'] = out_df['classification'].fillna('unknown')
                out_df['classification_reason'] = out_df['classification_reason'].fillna(
                    'No issue found or unable to determine'
                )

                jsonl_path = f"{base_name}_classified.jsonl"
                out_df.to_json(jsonl_path, orient='records', lines=True, force_ascii=False)
                print(f"  -> Saved '{jsonl_path}'")

                # Cleanup: classification partial can be removed after successful run
                try:
                    if partial_cls_df is not None:
                        os.remove(_part_classified_path(base_name))
                except OSError:
                    pass

                counts = (
                    out_df['classification'].value_counts(dropna=False).to_dict()
                    if not out_df.empty
                    else {}
                )

                pre = int(counts.get('pre-release', 0))
                post = int(counts.get('post-release', 0))
                feature = int(counts.get('feature-request', 0))
                non_bug = int(counts.get('non-bug', 0))
                unknown = int(counts.get('unknown', 0))

                total_pre += pre
                total_post += post
                total_feature += feature
                total_non_bug += non_bug
                total_unknown += unknown

                print(f"  - Pre-Release: {pre}")
                print(f"  - Post-Release: {post}")
                print(f"  - Feature Request: {feature}")
                print(f"  - Non-Bug: {non_bug}")
                print(f"  - Unknown: {unknown}")

            except Exception as e:
                print(f"  -> Fatal error while processing {path}: {e}")
                traceback.print_exc()
            finally:
                print("-" * 50)

    print("\n--- 📊 TOTAL SUMMARY ---")
    print(f"Total Pre-Release: {total_pre}")
    print(f"Total Post-Release: {total_post}")
    print(f"Total Feature Request: {total_feature}")
    print(f"Total Non-Bug: {total_non_bug}")
    print(f"Total Unknown: {total_unknown}")
    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
