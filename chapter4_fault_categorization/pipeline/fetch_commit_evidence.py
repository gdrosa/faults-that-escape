#!/usr/bin/env python3
"""Recover the real commit message and linked issues for each fixing commit.

The packaged python corpus carries a curated one-line `descriptions.bug` that is
byte-identical to `commit_message`, and no issue text at all, so those records
can never be labelled from evidence.  Records are per fixed function, so this
groups them by (repo, fixing commit) and fetches each fault once.

    export GITHUB_TOKENS="ghp_xxx,ghp_yyy"      # same variable as extract_issue_and_classify.py
    ./fetch_commit_evidence.py --limit 20       # smoke test
    ./fetch_commit_evidence.py                  # full run, resumable

Output is one JSON object per fixing commit; merge it into the corpus separately.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from itertools import cycle
from pathlib import Path
from typing import Any, Iterator

API = "https://api.github.com"
REPO_RE = re.compile(r"github\.com[:/]+([^/\s]+)/([^/\s#?]+?)(?:\.git)?/?$", re.IGNORECASE)
SHA_RE = re.compile(r"[0-9a-f]{7,40}", re.IGNORECASE)
# "fixes #12", "closes org/repo#12" -- the wording GitHub itself honours.
CLOSING_RE = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\b[\s:]+"
    r"(?:(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+))?#(?P<num>\d+)",
    re.IGNORECASE,
)
BARE_REF_RE = re.compile(r"(?:^|[\s(\[])#(?P<num>\d+)\b")
GH_REF_RE = re.compile(r"\bGH-(?P<num>\d+)\b")  # cpython's spelling of a GitHub issue
URL_REF_RE = re.compile(r"github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+)/(?:issues|pull)/(?P<num>\d+)")


def tokens() -> list[str]:
    raw = os.getenv("GITHUB_TOKENS") or os.getenv("GITHUB_TOKEN") or ""
    found = [t.strip() for t in raw.split(",") if t.strip()]
    if not found:
        try:  # gh stores a usable token once the user has logged in
            out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                found = [out.stdout.strip()]
        except (OSError, subprocess.SubprocessError):
            pass
    return found


class Client:
    """Minimal GitHub client: token rotation, disk cache, rate-limit backoff.

    Safe to share across worker threads: the counters and the token cycle are
    guarded, and cache files are published with an atomic rename.
    """

    def __init__(self, toks: list[str], cache_dir: Path, timeout: int = 30):
        self.cycle = cycle(toks) if toks else None
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.requests = 0
        self.cache_hits = 0
        self.lock = threading.Lock()

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / (hashlib.sha256(url.encode()).hexdigest() + ".json")

    def _store(self, path: Path, payload: dict) -> None:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)

    def get(self, url: str, accept: str = "application/vnd.github+json") -> Any:
        """Return the parsed body, or None for 404/410.  Commit data is immutable,
        so a cached answer is reused forever."""
        path = self._cache_path(url)
        if path.is_file():
            with self.lock:
                self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["body"]

        attempt = 0
        throttled = 0
        # Being throttled is not a failure, so it must not consume the retry
        # budget: an exhausted window can outlast several waits in a row.
        while attempt < 6 and throttled < 12:
            with self.lock:
                self.requests += 1
                token = next(self.cycle) if self.cycle else None
            req = urllib.request.Request(url, headers={
                "Accept": accept,
                "User-Agent": "residual-taxonomy-labeling",
                "X-GitHub-Api-Version": "2022-11-28",
                **({"Authorization": f"Bearer {token}"} if token else {}),
            })
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8") or "null")
                self._store(path, {"url": url, "body": body})
                return body
            except urllib.error.HTTPError as exc:
                # GitHub occasionally answers an issue lookup with a malformed
                # redirect whose Location header and JSON ``url`` are both
                # empty (for example mitogen-hq/mitogen#202).  urllib follows
                # the empty target back to the same URL until it raises a
                # redirect-loop error.  There is no target we can recover, so
                # cache this exactly like an unavailable issue; ordinary
                # repository-transfer redirects still follow normally.
                if exc.code in (301, 302, 307, 308) and not (
                    exc.headers.get("Location") or ""
                ).strip():
                    self._store(path, {"url": url, "body": None})
                    return None
                if exc.code in (404, 410, 451):
                    self._store(path, {"url": url, "body": None})
                    return None
                if exc.code in (403, 429):
                    throttled += 1
                    time.sleep(self._retry_after(exc))
                    continue
                if exc.code >= 500:
                    attempt += 1
                    time.sleep(2 ** attempt)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                attempt += 1
                time.sleep(2 ** attempt)
        raise RuntimeError(f"giving up on {url}")

    @staticmethod
    def _retry_after(exc: urllib.error.HTTPError) -> float:
        """Seconds to wait after a 403/429.

        Never returns a token wait.  A reset timestamp that has already passed
        used to collapse this to one second, which burned the retry budget in a
        few seconds and dropped the commit; GitHub also asks for at least a
        minute on secondary limits, which carry no reset header at all.
        """
        floor = 60.0
        retry_after = exc.headers.get("Retry-After")
        if retry_after and retry_after.isdigit():
            wait = max(float(retry_after), floor)
        else:
            reset = exc.headers.get("X-RateLimit-Reset")
            remaining = exc.headers.get("X-RateLimit-Remaining")
            if remaining == "0" and reset and reset.isdigit():
                wait = max(int(reset) - time.time() + 5, floor)
            else:
                wait = floor
        wait = min(wait, 3600.0)
        print(f"  throttled, sleeping {int(wait)}s", file=sys.stderr, flush=True)
        return wait


def open_corpus(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


OWNER_REPO_RE = re.compile(r"^[\w.-]+/[\w.-]+$")


def repo_of(rec: dict) -> str | None:
    prior = rec.get("prior_annotations") if isinstance(rec.get("prior_annotations"), dict) else {}
    refs = rec.get("refs") if isinstance(rec.get("refs"), dict) else {}
    for value in (prior.get("source_url"), refs.get("repo_url"), refs.get("url")):
        if isinstance(value, str):
            m = REPO_RE.search(value.strip())
            if m:
                return f"{m.group(1)}/{m.group(2)}"
    # Every stratum but python/residual leaves those fields empty, and carries the
    # slug in `project` instead ("exiv2/exiv2").  A bare name ("mbedtls") is not
    # guessable, so it stays unresolved rather than becoming a wrong repo.
    project = (rec.get("project") or "").strip()
    return project if OWNER_REPO_RE.match(project) else None


def issue_refs(text: str, repo: str) -> list[tuple[str, int, str]]:
    """Issue numbers this text links, as (repo, number, how_it_was_found).

    Provenance matters: django tracks on Trac and old cpython on bpo, so a bare
    "#33223" there is a ticket in another tracker, and GitHub will happily serve
    an unrelated pull request under that number.  The merge step decides which
    provenance it trusts; this only records what was seen.
    """
    out: list[tuple[str, int, str]] = []
    for m in URL_REF_RE.finditer(text or ""):
        out.append((f"{m.group('owner')}/{m.group('repo')}", int(m.group("num")), "url"))
    for m in CLOSING_RE.finditer(text or ""):
        owner, name = m.group("owner"), m.group("repo")
        out.append((f"{owner}/{name}" if owner and name else repo, int(m.group("num")), "closing_keyword"))
    for m in GH_REF_RE.finditer(text or ""):
        out.append((repo, int(m.group("num")), "gh_prefix"))
    for m in BARE_REF_RE.finditer(text or ""):
        out.append((repo, int(m.group("num")), "bare"))
    seen, unique = set(), []
    for ref_repo, number, how in out:
        if (ref_repo, number) not in seen:  # keep the most explicit provenance
            seen.add((ref_repo, number))
            unique.append((ref_repo, number, how))
    return unique


def groups(corpus: Path, language: set[str] | None, residuality: set[str] | None,
           only_missing_issue: bool) -> dict[tuple[str, str], dict]:
    """One entry per (repo, fixing commit); records sharing a commit collapse."""
    found: dict[tuple[str, str], dict] = {}
    with open_corpus(corpus) as fh:
        for line in fh:
            rec = json.loads(line)
            if language and rec.get("language") not in language:
                continue
            if residuality and rec.get("residuality") not in residuality:
                continue
            if only_missing_issue and ((rec.get("issue") or {}).get("body") or "").strip():
                continue
            repo, sha = repo_of(rec), (rec.get("fixing_commit") or "").strip()
            if not repo or not SHA_RE.fullmatch(sha):
                continue
            entry = found.setdefault((repo, sha), {
                "repo": repo, "fixing_commit": sha,
                "project": rec.get("project"), "language": rec.get("language"),
                "residuality": rec.get("residuality"), "record_ids": [],
            })
            entry["record_ids"].append(rec.get("record_id"))
    return found


def canonical_repo(repo: str, client: Client) -> str:
    """The repository that owns this project's issue tracker.

    Many slugs in the corpus name a personal fork or mirror rather than the
    project: antirez/redis, bagder/curl, Centrinix/openstack-glance.  A fork
    shares its parent's object store, so every commit resolves under it and the
    fetch looks healthy -- but it carries its own tracker, usually disabled, so
    every /issues/{n} lookup 404s and the bug reports vanish without an error.
    `source` is the root of the fork chain; `full_name` also absorbs renames.
    One lookup per repo, cached on disk.
    """
    data = client.get(f"{API}/repos/{repo}")
    if not data:
        return repo
    if data.get("fork"):  # a fork's issues live upstream
        target = (data.get("source") or data.get("parent") or {}).get("full_name")
    else:  # a transferred or renamed repo reports where it went
        target = data.get("full_name")
    # Only a genuinely different project is worth moving to.  The corpus
    # lowercased its slugs, so full_name differs for ~100 repos on case alone;
    # the API is case-insensitive, so rewriting those would invalidate their
    # cached responses and refetch byte-identical data.
    if target and target.casefold() != repo.casefold():
        return target
    return repo


# binutils, gdb and gcc shared one CVS-era tree, and the GitHub mirror of
# binutils-gdb does not carry the old commits -- 389 of them, 5,299 records,
# resolve in gcc's mirror and nowhere else.  Mirrors have issues disabled, so
# this recovers commit messages only.
COMMIT_FALLBACKS = {"bminor/binutils-gdb": "gcc-mirror/gcc"}


def fetch(entry: dict, client: Client, max_issues: int) -> dict:
    repo, sha = entry["repo"], entry["fixing_commit"]
    out = dict(entry, commit_message=None, issues=[], pull_requests=[], error=None)

    commit = client.get(f"{API}/repos/{repo}/commits/{urllib.parse.quote(sha)}")
    if commit is None and repo in COMMIT_FALLBACKS:
        repo = COMMIT_FALLBACKS[repo]
        commit = client.get(f"{API}/repos/{repo}/commits/{urllib.parse.quote(sha)}")
        if commit is not None:
            out["commit_repo"] = repo  # out["repo"] stays the corpus's, the merge keys on it
    if commit is None:
        out["error"] = "commit not found"
        if repo != entry["repo"]:
            out["fallback_tried"] = repo  # so a later pass does not re-queue it forever
        return out
    out["commit_message"] = ((commit.get("commit") or {}).get("message") or "").strip()
    # Kept so the merge can apply extract_evidence.link_suspect(): an issue
    # opened after the fix landed is evidence about some other bug.
    committer = (commit.get("commit") or {}).get("committer") or {}
    author = (commit.get("commit") or {}).get("author") or {}
    out["commit_date"] = committer.get("date") or author.get("date") or ""

    canon = canonical_repo(repo, client)
    if canon != repo:
        out["canonical_repo"] = canon

    # A squashed/merged commit usually links its issue from the PR, not the message.
    refs = [(r, n, how, False) for r, n, how in issue_refs(out["commit_message"], canon)]
    for pr in client.get(f"{API}/repos/{repo}/commits/{urllib.parse.quote(sha)}/pulls") or []:
        number = pr.get("number")
        if number is None:
            continue
        body = pr.get("body") or ""
        out["pull_requests"].append({"number": number, "title": pr.get("title") or "", "body": body})
        known = {(r, n) for r, n, _, _ in refs}
        for ref_repo, number, how in issue_refs(f"{pr.get('title') or ''}\n{body}", canon):
            if (ref_repo, number) not in known:
                refs.append((ref_repo, number, how, True))

    # An explicit github.com/<old-name>/issues/N URL is stale for the same reason.
    refs = [(canon if r == repo else r, n, how, from_pr) for r, n, how, from_pr in refs]
    pr_numbers = {pr["number"] for pr in out["pull_requests"]}
    for ref_repo, number, how, from_pr in refs[:max_issues]:
        if ref_repo == repo and number in pr_numbers:
            continue  # already captured as the pull request itself
        issue = client.get(f"{API}/repos/{ref_repo}/issues/{number}")
        if not issue:
            continue
        out["issues"].append({
            "repo": ref_repo,
            "number": number,
            "ref_source": how,
            "from_pull_request": from_pr,
            "title": issue.get("title") or "",
            "body": issue.get("body") or "",
            "labels": [l.get("name") for l in issue.get("labels") or [] if isinstance(l, dict)],
            "state": issue.get("state"),
            "created_at": issue.get("created_at") or "",
            "is_pull_request": bool(issue.get("pull_request")),
        })
    return out


PERMANENT_ERRORS = {"commit not found"}


def done_keys(path: Path) -> set[tuple[str, str]]:
    """Commits that need no refetch.

    A transient failure -- throttling, a dropped connection -- is deliberately
    not final, so those keys come back on the next run instead of being
    remembered as complete with no evidence in them.
    """
    if not path.is_file():
        return set()
    done = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            error = rec.get("error")
            if not error or error in PERMANENT_ERRORS:
                done.add((rec["repo"], rec["fixing_commit"]))
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=Path("data_dist/evidence.jsonl.gz"))
    ap.add_argument("--output", type=Path, default=Path("data/commit_evidence.jsonl"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/.github_cache"))
    ap.add_argument("--language", default="python", help="comma-separated, or 'all'")
    ap.add_argument("--residuality", default="residual", help="comma-separated, or 'all'")
    ap.add_argument("--all-records", action="store_true",
                    help="include records that already have issue text")
    ap.add_argument("--workers", type=int, default=3, help="concurrent fetches")
    ap.add_argument("--max-issues", type=int, default=5, help="issue lookups per commit")
    ap.add_argument("--limit", type=int, help="stop after N commits (smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="report the plan, make no requests")
    args = ap.parse_args()

    def strata(value: str) -> set[str] | None:
        return None if value.strip() in ("", "all") else {v.strip() for v in value.split(",")}

    plan = groups(args.corpus, strata(args.language), strata(args.residuality), not args.all_records)
    records = sum(len(e["record_ids"]) for e in plan.values())
    print(f"{records} records -> {len(plan)} distinct fixing commits", file=sys.stderr)

    already = done_keys(args.output)
    # Widest commits first: a record is one fixed function, so a handful of large
    # commits carry most of the corpus and an interrupted run still covers it.
    todo = [e for k, e in sorted(plan.items()) if k not in already]
    todo.sort(key=lambda e: -len(e["record_ids"]))
    if already:
        print(f"resuming: {len(already)} already fetched, {len(todo)} to go", file=sys.stderr)
    if args.limit:
        todo = todo[: args.limit]
    if args.dry_run:
        for entry in todo[:10]:
            print(f"  {entry['repo']}@{entry['fixing_commit'][:10]}  {len(entry['record_ids'])} records")
        print(f"dry run: would fetch {len(todo)} commits (~{len(todo) * 3} requests)", file=sys.stderr)
        return 0

    toks = tokens()
    if not toks:
        print("WARNING: no token found (GITHUB_TOKENS / GITHUB_TOKEN / gh auth token). "
              "Unauthenticated GitHub allows 60 requests/hour.", file=sys.stderr)
    client = Client(toks, args.cache_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = errors = with_issue = 0
    # Only this thread writes, so the output needs no lock; order is not
    # meaningful because every line carries its own (repo, commit) key.
    with args.output.open("a", encoding="utf-8") as out, \
            cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(fetch, e, client, args.max_issues): e for e in todo}
        for i, future in enumerate(cf.as_completed(pending), 1):
            entry = pending[future]
            try:
                result = future.result()
            except Exception as exc:  # network death should not lose finished work
                print(f"  {entry['repo']}@{entry['fixing_commit'][:10]}: {exc}", file=sys.stderr)
                result = dict(entry, commit_message=None, issues=[], pull_requests=[], error=str(exc))
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            errors += bool(result["error"])
            with_issue += bool(result["issues"])
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} commits | {with_issue} with issues | {errors} errors "
                      f"| {client.requests} requests, {client.cache_hits} cached",
                      file=sys.stderr, flush=True)

    print(json.dumps({
        "commits_written": written, "with_issues": with_issue, "errors": errors,
        "http_requests": client.requests, "cache_hits": client.cache_hits,
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
