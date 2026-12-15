#!/usr/bin/env python3
"""Build row-safe GitHub issue-lifecycle metrics for the population ledger.

The default ``inventory`` command is strictly offline. It first builds an
immutable, provenance-rich link layer from the ledger, original source columns,
and taxonomy commit evidence. It then deduplicates resolved links by canonical
issue URL, indexes existing response envelopes by their embedded request URL,
and reports exactly which evidence is reusable or still missing. ``extract`` is
also offline unless ``--online`` and a finite ``--network-request-limit`` are
supplied together.

No source file is associated with a result by submission/completion position:
workers return keyed issue records, issue results are unique on ``issue_key``,
and function rows receive results only through a validated many-to-one merge on
that key while preserving ``row_id`` order.
"""

from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures as cf
import dataclasses
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import threading
import time
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd
import requests
import yaml


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_CONTRACT = EXPERIMENT / "config/paper_metric_union.yaml"
DEFAULT_SEMANTICS = EXPERIMENT / "config/issue_lifecycle_semantics.yaml"
DEFAULT_LINK_CONFIG = EXPERIMENT / "config/issue_link_sources.yaml"
DEFAULT_CACHE = EXPERIMENT / "cache/github_api"
DEFAULT_LEGACY_CACHE = ROOT / "residual-taxonomy-labeling/data/.github_cache"
DEFAULT_REPOSITORIES = EXPERIMENT / "cache/repositories"
DEFAULT_HISTORY_CACHE = EXPERIMENT / "cache/issue_author_history"
DEFAULT_COMMIT_EVIDENCE = ROOT / "residual-taxonomy-labeling/data/commit_evidence.jsonl"
DEFAULT_EVIDENCE_CORPUS = ROOT / "residual-taxonomy-labeling/data_dist/evidence.jsonl.gz"
DEFAULT_LINK_CANDIDATES = EXPERIMENT / "data/interim/issue_link_candidates.parquet"
DEFAULT_LINKAGE = EXPERIMENT / "data/interim/issue_link_enriched.parquet"
DEFAULT_LINK_CONFLICTS = EXPERIMENT / "results/coverage/issue_link_conflicts.csv"
DEFAULT_LINK_UNMATCHED = EXPERIMENT / "results/coverage/issue_link_unmatched_evidence.csv"
DEFAULT_LINK_SUMMARY = EXPERIMENT / "results/coverage/issue_link_enrichment_summary.json"
DEFAULT_LINK_MANIFEST = EXPERIMENT / "manifests/05_issue_link_enrichment.json"
DEFAULT_REQUEST_PLAN = EXPERIMENT / "results/coverage/issue_lifecycle_request_plan.csv"
DEFAULT_REQUEST_PLAN_SUMMARY = (
    EXPERIMENT / "results/coverage/issue_lifecycle_request_plan_summary.json"
)
DEFAULT_COMPLETION_AUDIT = (
    EXPERIMENT / "results/coverage/issue_lifecycle_completion.csv"
)
DEFAULT_COMPLETION_SUMMARY = (
    EXPERIMENT / "results/coverage/issue_lifecycle_completion_summary.json"
)

API = "https://api.github.com"
USER_AGENT = "full-population-issue-lifecycle/1.1.1"
EXTRACTOR_ID = "custom-github-issue-lifecycle"
EXTRACTOR_VERSION = "1.1.1"
PAGE_SIZE = 100
MAX_PAGES = 10_000
PERMANENT_HTTP_STATUSES = frozenset({404, 410, 451})
BOT_SUFFIX_RE = re.compile(r"\[bot\]$", re.IGNORECASE)
NOREPLY_RE = re.compile(
    r"^(?:\d+\+)?(?P<login>[^@]+)@users\.noreply\.github\.com$", re.IGNORECASE
)


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.casefold() in {"nan", "none", "null", "<na>"} else text


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


@dataclasses.dataclass(frozen=True)
class IssueRef:
    owner: str
    repository: str
    number: int

    @property
    def issue_key(self) -> str:
        return f"github:{self.owner}/{self.repository}#{self.number}"

    @property
    def canonical_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.repository}/issues/{self.number}"

    @property
    def api_url(self) -> str:
        return f"{API}/repos/{self.owner}/{self.repository}/issues/{self.number}"


def parse_issue_url(value: Any) -> tuple[IssueRef | None, str]:
    """Return a normalized GitHub issue reference and an explicit parse status."""
    text = clean(value)
    if not text:
        return None, "missing_issue_url"
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        return None, "invalid_issue_url"
    host = (parsed.hostname or "").casefold()
    parts = [urllib.parse.unquote(item) for item in parsed.path.split("/") if item]
    owner = repository = kind = number_text = ""
    if host in {"github.com", "www.github.com"} and len(parts) == 4:
        owner, repository, kind, number_text = parts
        if kind.casefold() not in {"issues", "pull"}:
            return None, "invalid_issue_url"
    elif host == "api.github.com" and len(parts) == 5 and parts[0].casefold() == "repos":
        _, owner, repository, kind, number_text = parts
        if kind.casefold() != "issues":
            return None, "invalid_issue_url"
    else:
        return None, "invalid_issue_url"
    repository = re.sub(r"\.git$", "", repository, flags=re.IGNORECASE)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner or ""):
        return None, "invalid_issue_url"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", repository or ""):
        return None, "invalid_issue_url"
    if not number_text.isdigit() or int(number_text) <= 0:
        return None, "invalid_issue_url"
    return IssueRef(owner.casefold(), repository.casefold(), int(number_text)), "ok"


def normalize_api_url(value: str) -> str:
    parsed = urllib.parse.urlsplit(value.strip())
    scheme = (parsed.scheme or "https").casefold()
    host = (parsed.hostname or "").casefold()
    path_parts = [urllib.parse.unquote(item) for item in parsed.path.split("/") if item]
    if host == "api.github.com" and len(path_parts) >= 3 and path_parts[0].casefold() == "repos":
        path_parts[1] = path_parts[1].casefold()
        path_parts[2] = re.sub(r"\.git$", "", path_parts[2], flags=re.IGNORECASE).casefold()
    path = "/" + "/".join(urllib.parse.quote(item, safe="._-~") for item in path_parts)
    query = urllib.parse.urlencode(sorted(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)))
    return urllib.parse.urlunsplit((scheme, host, path, query, ""))


def url_with_page(base_url: str, page: int, per_page: int = PAGE_SIZE) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    query = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
    query.update({"page": str(page), "per_page": str(per_page)})
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(sorted(query.items())), "")
    )


def validate_contract(path: Path) -> None:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = {item.get("id") for item in payload.get("metrics", []) if isinstance(item, dict)}
    required = {
        "issue_time_to_close_days", "issue_users_to_close", "issue_avg_developer_experience"
    }
    missing = required - ids
    if missing:
        raise ValueError(f"metric contract lacks issue fields: {sorted(missing)}")


def load_ledger(path: Path) -> pd.DataFrame:
    columns = [
        "row_id", "source_corpus", "source_row_number", "language",
        "population_role", "cohort_role", "residuality",
        "included_in_extractable_universe", "repo_slug", "repo_url",
        "project", "fixing_commit_sha", "path", "function_name", "issue_url",
    ]
    frame = pd.read_parquet(path, columns=columns)
    if frame["row_id"].isna().any() or frame["row_id"].astype(str).str.strip().eq("").any():
        raise ValueError("source ledger contains a missing row_id")
    if not frame["row_id"].is_unique:
        raise ValueError("source ledger row_id is not unique")
    return frame


def build_issue_linkage(ledger: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row_id, issue_url in ledger[["row_id", "issue_url"]].itertuples(index=False, name=None):
        ref, status = parse_issue_url(issue_url)
        rows.append(
            {
                "row_id": str(row_id),
                "source_issue_url": clean(issue_url),
                "issue_link_status": status,
                "issue_key": ref.issue_key if ref else None,
                "issue_url_canonical": ref.canonical_url if ref else None,
            }
        )
    linkage = pd.DataFrame(rows)
    if linkage["row_id"].tolist() != ledger["row_id"].astype(str).tolist():
        raise AssertionError("linkage construction changed source row order")
    return linkage


def normalize_repo_slug(value: Any) -> str:
    text = clean(value)
    if not text:
        return ""
    ssh = re.match(r"^(?:git@)?github\.com[:/](?P<owner>[^/]+)/(?P<repo>[^/#?]+)", text, re.I)
    if ssh:
        owner, repository = ssh.group("owner"), ssh.group("repo")
    else:
        try:
            parsed = urllib.parse.urlsplit(text if "://" in text else f"https://github.com/{text}")
        except ValueError:
            return ""
        if (parsed.hostname or "").casefold() not in {"github.com", "www.github.com"}:
            return ""
        parts = [urllib.parse.unquote(part) for part in parsed.path.split("/") if part]
        if len(parts) < 2:
            return ""
        owner, repository = parts[0], parts[1]
    repository = re.sub(r"\.git$", "", repository, flags=re.IGNORECASE)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner or ""):
        return ""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", repository or ""):
        return ""
    return f"{owner}/{repository}".casefold()


def normalize_project(value: Any) -> str:
    return unicodedata.normalize("NFKC", clean(value)).casefold()


def normalize_source_path(value: Any) -> str:
    result = clean(value).replace("\\", "/")
    while result.startswith("./"):
        result = result[2:]
    return result


def normalize_function_exact(value: Any) -> str:
    result = unicodedata.normalize("NFKC", clean(value)).strip().rstrip(":")
    result = re.sub(r"^(?:async\s+)?def\s+", "", result)
    result = re.sub(r"^class\s+", "", result)
    return re.sub(r"\s+", "", result)


def normalize_function_symbol(value: Any) -> str:
    result = normalize_function_exact(value)
    result = result.split("(", 1)[0]
    return re.split(r"\.|::", result)[-1]


def positive_integer(value: Any) -> int | None:
    text = clean(value)
    if not text:
        return None
    try:
        number = int(float(text))
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 and float(text) == number else None


LINK_CANDIDATE_COLUMNS = (
    "candidate_assertion_id", "row_id", "candidate_source_kind", "candidate_source_locator",
    "candidate_match_basis", "candidate_match_key_sha256", "raw_issue_url",
    "candidate_parse_status", "candidate_issue_key", "candidate_issue_url_canonical",
    "candidate_object_type", "candidate_resolution_eligible", "candidate_provenance_json",
)


def issue_candidate(
    *, row_id: str, source_kind: str, source_locator: str, raw_url: Any,
    match_basis: str, match_key: Mapping[str, Any], resolution_eligible: bool,
    object_type: str = "issue", provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    raw = clean(raw_url)
    ref, parse_status = parse_issue_url(raw)
    if object_type == "issue":
        try:
            path_parts = [part.casefold() for part in urllib.parse.urlsplit(raw).path.split("/") if part]
        except ValueError:
            path_parts = []
        if len(path_parts) >= 2 and path_parts[-2] == "pull":
            object_type = "pull_request"
    eligible = bool(resolution_eligible and ref is not None and object_type != "pull_request")
    identity = canonical_json(
        {
            "row_id": row_id, "source_kind": source_kind, "source_locator": source_locator,
            "raw_url": raw, "issue_key": ref.issue_key if ref else None,
        }
    )
    return {
        "candidate_assertion_id": sha256_bytes(identity.encode("utf-8"))[:32],
        "row_id": row_id,
        "candidate_source_kind": source_kind,
        "candidate_source_locator": source_locator,
        "candidate_match_basis": match_basis,
        "candidate_match_key_sha256": sha256_bytes(canonical_json(match_key).encode("utf-8")),
        "raw_issue_url": raw,
        "candidate_parse_status": parse_status,
        "candidate_issue_key": ref.issue_key if ref else None,
        "candidate_issue_url_canonical": ref.canonical_url if ref else None,
        "candidate_object_type": object_type,
        "candidate_resolution_eligible": eligible,
        "candidate_provenance_json": canonical_json(dict(provenance or {})),
    }


def _structured_issue_url(value: Any) -> tuple[str, str]:
    text = clean(value)
    if not text:
        return "", "empty"
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError, TypeError):
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return "", "malformed"
    if not isinstance(parsed, Mapping):
        return "", "not_mapping"
    url = clean(parsed.get("issue_url") or parsed.get("html_url") or parsed.get("url"))
    return (url, "ok") if url else ("", "missing_url")


def ledger_issue_candidates(ledger: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in ledger.to_dict(orient="records"):
        raw = clean(record.get("issue_url"))
        if not raw:
            continue
        match_key = {
            "source_corpus": clean(record.get("source_corpus")),
            "source_row_number": int(record["source_row_number"]),
        }
        rows.append(
            issue_candidate(
                row_id=str(record["row_id"]), source_kind="ledger_issue_url",
                source_locator=(
                    f"source_record_ledger:{record['source_corpus']}:{int(record['source_row_number'])}"
                ),
                raw_url=raw, match_basis="stable_row_id", match_key=match_key,
                resolution_eligible=True,
                provenance={"ledger_column": "issue_url", **match_key},
            )
        )
    return rows


def native_issue_candidates(
    ledger: pd.DataFrame, config: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Path]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    source_paths: dict[str, Path] = {}
    native = config.get("native_sources") or {}
    fields = config.get("native_candidate_fields") or {}
    direct_column = clean(fields.get("direct_url")) or "linked_issue_url"
    blob_column = clean(fields.get("structured_blob")) or "issue_info"
    components = fields.get("final_components") or {}
    owner_column = clean(components.get("owner")) or "linked_issue_owner_final"
    repository_column = clean(components.get("repository")) or "linked_issue_repo_final"
    final_number_column = clean(components.get("number")) or "linked_issue_number_final"
    weak_number_column = clean(fields.get("weak_number")) or "linked_issue_number"
    repo_column = clean(fields.get("repository_url")) or "repo_url"
    provenance_columns = [clean(item) for item in fields.get("provenance_columns") or [] if clean(item)]

    row_lookup: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for record in ledger.to_dict(orient="records"):
        row_lookup[(clean(record.get("source_corpus")), int(record["source_row_number"]))].append(record)

    wanted_columns = {
        direct_column, blob_column, owner_column, repository_column,
        final_number_column, weak_number_column, repo_column, *provenance_columns,
    }
    for source_corpus, specification in sorted(native.items()):
        if not any(key[0] == source_corpus for key in row_lookup):
            continue
        source_path = Path(clean((specification or {}).get("path")))
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        source_paths[source_corpus] = source_path.resolve()
        if not source_path.is_file():
            errors.append({"source_corpus": source_corpus, "error": f"missing source: {source_path}"})
            continue
        header = list(pd.read_csv(source_path, nrows=0).columns)
        usecols = sorted(wanted_columns.intersection(header))
        if not usecols:
            continue
        source_frame = pd.read_csv(source_path, usecols=usecols, low_memory=False)
        for zero_index, source_row in enumerate(source_frame.to_dict(orient="records")):
            ordinal = zero_index + 1
            ledger_rows = row_lookup.get((source_corpus, ordinal), [])
            if not ledger_rows:
                continue
            provenance = {
                "source_corpus": source_corpus,
                "source_path": rel(source_path),
                "source_row_number": ordinal,
                "fields": {column: clean(source_row.get(column)) or None for column in provenance_columns},
            }
            assertions: list[tuple[str, str, bool, dict[str, Any]]] = []
            direct = clean(source_row.get(direct_column))
            if direct:
                assertions.append(("native_direct_url", direct, True, {"column": direct_column}))
            structured_url, structured_status = _structured_issue_url(source_row.get(blob_column))
            if structured_url:
                assertions.append(
                    ("native_structured_url", structured_url, True,
                     {"column": blob_column, "structured_parse_status": structured_status})
                )
            elif clean(source_row.get(blob_column)) and structured_status not in {"missing_url", "empty"}:
                errors.append(
                    {
                        "source_corpus": source_corpus,
                        "source_row_number": str(ordinal),
                        "error": f"{blob_column}:{structured_status}",
                    }
                )
            owner = clean(source_row.get(owner_column))
            repository = clean(source_row.get(repository_column))
            number = positive_integer(source_row.get(final_number_column))
            if owner and repository and number:
                assertions.append(
                    (
                        "native_final_components",
                        f"https://github.com/{owner}/{repository}/issues/{number}", True,
                        {"columns": [owner_column, repository_column, final_number_column]},
                    )
                )
            weak_number = positive_integer(source_row.get(weak_number_column))
            source_slug = normalize_repo_slug(source_row.get(repo_column))
            if weak_number and source_slug:
                assertions.append(
                    (
                        "native_weak_number", f"https://github.com/{source_slug}/issues/{weak_number}",
                        False, {"columns": [weak_number_column, repo_column], "weak_inference": True},
                    )
                )
            for ledger_row in ledger_rows:
                match_key = {"source_corpus": source_corpus, "source_row_number": ordinal}
                for source_kind, raw_url, eligible, detail in assertions:
                    rows.append(
                        issue_candidate(
                            row_id=str(ledger_row["row_id"]), source_kind=source_kind,
                            source_locator=f"{rel(source_path)}:{ordinal}:{source_kind}",
                            raw_url=raw_url, match_basis="source_corpus_and_source_row_number",
                            match_key=match_key, resolution_eligible=eligible,
                            provenance={**provenance, **detail},
                        )
                    )
    return rows, errors, source_paths


def _evidence_repo_aliases(evidence: Mapping[str, Any], commit: Mapping[str, Any]) -> set[str]:
    prior = evidence.get("prior_annotations") if isinstance(evidence.get("prior_annotations"), Mapping) else {}
    refs = evidence.get("refs") if isinstance(evidence.get("refs"), Mapping) else {}
    values = [
        commit.get("repo"), commit.get("canonical_repo"), commit.get("commit_repo"),
        prior.get("source_url"), refs.get("repo_url"), refs.get("url"),
    ]
    return {slug for value in values for slug in [normalize_repo_slug(value)] if slug}


def _ledger_match_rows(
    evidence: Mapping[str, Any], commit: Mapping[str, Any],
    ledger_index: Mapping[tuple[str, str], list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], str, str]:
    language = clean(commit.get("language") or evidence.get("language")).casefold()
    sha = clean(commit.get("fixing_commit")).casefold()
    if not sha or sha != clean(evidence.get("fixing_commit")).casefold():
        return [], "evidence_fixing_commit_mismatch", ""
    base = list(ledger_index.get((language, sha), []))
    if not base:
        return [], "no_ledger_language_commit", ""
    evidence_slugs = _evidence_repo_aliases(evidence, commit)
    repository_matches = [
        row for row in base
        if evidence_slugs.intersection(row["_repo_aliases"])
    ]
    repository_basis = "normalized_repository"
    if not repository_matches:
        evidence_project = normalize_project(evidence.get("project") or commit.get("project"))
        project_matches = [
            row for row in base
            if evidence_project
            and row["_project_norm"] == evidence_project
            and (not evidence_slugs or not row["_repo_aliases"])
        ]
        distinct_repositories = {tuple(sorted(row["_repo_aliases"])) for row in project_matches}
        if project_matches and len(distinct_repositories) == 1:
            repository_matches = project_matches
            repository_basis = "normalized_project_fallback"
        elif project_matches:
            return [], "ambiguous_project_fallback", ""
        else:
            return [], "repository_mismatch", ""
    evidence_path = normalize_source_path(evidence.get("path"))
    path_matches = [
        row for row in repository_matches
        if not evidence_path or row["_path_norm"] == evidence_path
    ]
    if not path_matches:
        return [], "path_mismatch", repository_basis
    evidence_function = normalize_function_exact(evidence.get("function_name"))
    exact_matches = [
        row for row in path_matches
        if not evidence_function or row["_function_exact"] == evidence_function
    ]
    if exact_matches:
        return exact_matches, "matched_exact_natural_key", repository_basis
    evidence_symbol = normalize_function_symbol(evidence.get("function_name"))
    relaxed = [
        row for row in path_matches
        if evidence_symbol and row["_function_symbol"] == evidence_symbol
    ]
    distinct_keys = {row["_natural_key"] for row in relaxed}
    if relaxed and len(distinct_keys) == 1:
        return relaxed, "matched_relaxed_unique_symbol", repository_basis
    if relaxed:
        return [], "ambiguous_relaxed_function", repository_basis
    return [], "function_mismatch", repository_basis


def taxonomy_issue_candidates(
    ledger: pd.DataFrame, commit_evidence: Path, evidence_corpus: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    referenced_ids: set[str] = set()
    with commit_evidence.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            issues = record.get("issues") or []
            if not issues:
                continue
            compact_issues = []
            for issue_index, issue in enumerate(issues):
                if not isinstance(issue, Mapping):
                    continue
                compact_issues.append(
                    {
                        "issue_index": issue_index,
                        "repo": clean(issue.get("repo")),
                        "number": positive_integer(issue.get("number")),
                        "ref_source": clean(issue.get("ref_source")),
                        "from_pull_request": bool(issue.get("from_pull_request")),
                        "state": clean(issue.get("state")),
                        "created_at": clean(issue.get("created_at")),
                        "is_pull_request": bool(issue.get("is_pull_request")),
                        "title_sha256": sha256_bytes(clean(issue.get("title")).encode("utf-8")),
                        "body_sha256": sha256_bytes(clean(issue.get("body")).encode("utf-8")),
                    }
                )
            if not compact_issues:
                continue
            record_ids = [clean(value) for value in record.get("record_ids") or [] if clean(value)]
            referenced_ids.update(record_ids)
            groups.append(
                {
                    "line_number": line_number,
                    "repo": clean(record.get("repo")),
                    "canonical_repo": clean(record.get("canonical_repo")),
                    "commit_repo": clean(record.get("commit_repo")),
                    "project": clean(record.get("project")),
                    "language": clean(record.get("language")).casefold(),
                    "residuality": clean(record.get("residuality")),
                    "fixing_commit": clean(record.get("fixing_commit")).casefold(),
                    "record_ids": record_ids,
                    "issues": compact_issues,
                }
            )

    evidence_by_id: dict[str, dict[str, Any]] = {}
    opener = gzip.open if evidence_corpus.suffix == ".gz" else open
    with opener(evidence_corpus, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            record_id = clean(record.get("record_id"))
            if record_id not in referenced_ids:
                continue
            prior = record.get("prior_annotations") if isinstance(record.get("prior_annotations"), Mapping) else {}
            refs = record.get("refs") if isinstance(record.get("refs"), Mapping) else {}
            evidence_by_id[record_id] = {
                "record_id": record_id,
                "language": clean(record.get("language")).casefold(),
                "residuality": clean(record.get("residuality")),
                "project": clean(record.get("project")),
                "fixing_commit": clean(record.get("fixing_commit")).casefold(),
                "path": clean(record.get("path")),
                "function_name": clean(record.get("function_name")),
                "issue_link_quality": clean(record.get("issue_link")),
                "prior_annotations": {"source_url": clean(prior.get("source_url"))},
                "refs": {"repo_url": clean(refs.get("repo_url")), "url": clean(refs.get("url"))},
            }

    ledger_index: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for row in ledger.to_dict(orient="records"):
        sha = clean(row.get("fixing_commit_sha")).casefold()
        if not sha:
            continue
        aliases = {
            slug for value in (row.get("repo_slug"), row.get("repo_url"))
            for slug in [normalize_repo_slug(value)] if slug
        }
        enriched = {
            **row,
            "_repo_aliases": aliases,
            "_project_norm": normalize_project(row.get("project")),
            "_path_norm": normalize_source_path(row.get("path")),
            "_function_exact": normalize_function_exact(row.get("function_name")),
            "_function_symbol": normalize_function_symbol(row.get("function_name")),
        }
        enriched["_natural_key"] = canonical_json(
            [
                clean(row.get("language")).casefold(), sorted(aliases), sha,
                enriched["_path_norm"], enriched["_function_exact"],
            ]
        )
        ledger_index[(clean(row.get("language")).casefold(), sha)].append(enriched)

    candidates: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    match_counts: collections.Counter[str] = collections.Counter()
    for group in groups:
        for record_id in group["record_ids"]:
            evidence = evidence_by_id.get(record_id)
            if evidence is None:
                match_status, matched, repository_basis = "missing_taxonomy_record", [], ""
            else:
                matched, match_status, repository_basis = _ledger_match_rows(
                    evidence, group, ledger_index
                )
            match_counts[match_status] += 1
            if not matched:
                unmatched.append(
                    {
                        "commit_evidence_line": group["line_number"],
                        "record_id": record_id,
                        "language": group["language"],
                        "repo": group["repo"],
                        "project": (evidence or {}).get("project", group["project"]),
                        "fixing_commit": group["fixing_commit"],
                        "path": (evidence or {}).get("path", ""),
                        "function_name": (evidence or {}).get("function_name", ""),
                        "candidate_issue_keys_json": canonical_json(
                            sorted(
                                f"github:{normalize_repo_slug(issue['repo'])}#{issue['number']}"
                                for issue in group["issues"]
                                if normalize_repo_slug(issue["repo"]) and issue["number"]
                            )
                        ),
                        "match_status": match_status,
                    }
                )
                continue
            for ledger_row in matched:
                match_key = {
                    "language": group["language"],
                    "repository_aliases": sorted(_evidence_repo_aliases(evidence, group)),
                    "project": normalize_project(evidence.get("project")),
                    "fixing_commit": group["fixing_commit"],
                    "path": normalize_source_path(evidence.get("path")) or None,
                    "function": normalize_function_exact(evidence.get("function_name")) or None,
                    "record_id": record_id,
                }
                for issue in group["issues"]:
                    issue_slug = normalize_repo_slug(issue["repo"])
                    raw_url = (
                        f"https://github.com/{issue_slug}/issues/{issue['number']}"
                        if issue_slug and issue["number"] else ""
                    )
                    object_type = "pull_request" if issue["is_pull_request"] else "issue"
                    candidates.append(
                        issue_candidate(
                            row_id=str(ledger_row["row_id"]),
                            source_kind="taxonomy_commit_evidence",
                            source_locator=(
                                f"{rel(commit_evidence)}:{group['line_number']}:"
                                f"{record_id}:issue[{issue['issue_index']}]"
                            ),
                            raw_url=raw_url,
                            match_basis=f"{match_status}+{repository_basis}",
                            match_key=match_key,
                            resolution_eligible=not issue["is_pull_request"],
                            object_type=object_type,
                            provenance={
                                "commit_evidence_line": group["line_number"],
                                "taxonomy_record_id": record_id,
                                "taxonomy_issue_link_quality": evidence.get("issue_link_quality"),
                                "ref_source": issue["ref_source"],
                                "from_pull_request": issue["from_pull_request"],
                                "is_pull_request": issue["is_pull_request"],
                                "state": issue["state"] or None,
                                "created_at": issue["created_at"] or None,
                                "title_sha256": issue["title_sha256"],
                                "body_sha256": issue["body_sha256"],
                            },
                        )
                    )
    taxonomy_stats = {
        "commit_evidence_groups_with_issue_candidates": len(groups),
        "referenced_taxonomy_record_ids": len(referenced_ids),
        "taxonomy_records_loaded": len(evidence_by_id),
        "candidate_assertions": len(candidates),
        "natural_key_match_counts": dict(sorted(match_counts.items())),
    }
    return candidates, unmatched, taxonomy_stats


def resolve_candidate_links(ledger: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    by_row = {
        str(row_id): group.copy()
        for row_id, group in candidates.groupby("row_id", sort=False)
    } if not candidates.empty else {}
    output: list[dict[str, Any]] = []
    for record in ledger.to_dict(orient="records"):
        row_id = str(record["row_id"])
        group = by_row.get(row_id)
        if group is None:
            valid_keys: list[str] = []
            eligible_keys: list[str] = []
            assertion_ids: list[str] = []
            source_kinds: list[str] = []
            parse_counts: dict[str, int] = {}
            assertion_count = 0
        else:
            valid_keys = sorted(set(group["candidate_issue_key"].dropna().astype(str)))
            eligible_keys = sorted(
                set(
                    group.loc[
                        group["candidate_resolution_eligible"].fillna(False).astype(bool),
                        "candidate_issue_key",
                    ].dropna().astype(str)
                )
            )
            assertion_ids = sorted(set(group["candidate_assertion_id"].astype(str)))
            source_kinds = sorted(set(group["candidate_source_kind"].astype(str)))
            parse_counts = {
                str(key): int(value)
                for key, value in group["candidate_parse_status"].value_counts(dropna=False).items()
            }
            assertion_count = len(group)
        if len(eligible_keys) == 1:
            status, link_status, issue_key = "resolved_unique", "ok", eligible_keys[0]
            ref_text = issue_key.removeprefix("github:")
            slug, number_text = ref_text.rsplit("#", 1)
            ref = IssueRef(*slug.split("/", 1), int(number_text))
            canonical_url = ref.canonical_url
        elif len(eligible_keys) > 1:
            status, link_status = "conflict_multiple_eligible_issues", "conflicting_issue_links"
            issue_key = canonical_url = None
        elif valid_keys:
            status, link_status = "ineligible_candidate_only", "ineligible_issue_candidates"
            issue_key = canonical_url = None
        elif assertion_count:
            status, link_status = "invalid_candidate_only", "invalid_issue_url"
            issue_key = canonical_url = None
        else:
            status, link_status = "no_candidate", "missing_issue_url"
            issue_key = canonical_url = None
        output.append(
            {
                "row_id": row_id,
                "source_issue_url": clean(record.get("issue_url")),
                "issue_link_status": link_status,
                "issue_link_enrichment_status": status,
                "issue_key": issue_key,
                "issue_url_canonical": canonical_url,
                "issue_candidate_assertion_count": assertion_count,
                "issue_candidate_valid_key_count": len(valid_keys),
                "issue_candidate_eligible_key_count": len(eligible_keys),
                "issue_candidate_keys_json": canonical_json(valid_keys),
                "issue_candidate_eligible_keys_json": canonical_json(eligible_keys),
                "issue_candidate_assertion_ids_json": canonical_json(assertion_ids),
                "issue_candidate_source_kinds_json": canonical_json(source_kinds),
                "issue_candidate_parse_status_counts_json": canonical_json(parse_counts),
            }
        )
    linkage = pd.DataFrame(output)
    if linkage["row_id"].tolist() != ledger["row_id"].astype(str).tolist():
        raise AssertionError("issue-link enrichment changed ledger row order")
    if not linkage["row_id"].is_unique:
        raise AssertionError("issue-link enrichment duplicated row_id")
    return linkage


def _json_set(values: Iterable[Any]) -> str:
    return canonical_json(sorted({clean(value) for value in values if clean(value)}))


def build_issue_requests(ledger: pd.DataFrame, linkage: pd.DataFrame) -> pd.DataFrame:
    joined = ledger.copy()
    for column in linkage.columns:
        if column != "row_id":
            joined[column] = linkage[column].to_numpy()
    valid = joined[joined["issue_link_status"].eq("ok")]
    requests_rows: list[dict[str, Any]] = []
    for issue_key, group in valid.groupby("issue_key", sort=True, dropna=False):
        ref, status = parse_issue_url(group["issue_url_canonical"].iloc[0])
        if status != "ok" or ref is None:
            raise AssertionError(f"canonical URL failed to reparse for {issue_key}")
        requests_rows.append(
            {
                "issue_key": issue_key,
                "issue_url_canonical": ref.canonical_url,
                "issue_api_url": ref.api_url,
                "issue_owner": ref.owner,
                "issue_repository": ref.repository,
                "issue_number": ref.number,
                "source_row_count": int(len(group)),
                "languages_json": _json_set(group["language"]),
                "residualities_json": _json_set(group["residuality"]),
                "population_roles_json": _json_set(group["population_role"]),
                "cohort_roles_json": _json_set(group["cohort_role"]),
                "repo_slugs_json": _json_set(group["repo_slug"]),
                "fixing_commit_count": int(group["fixing_commit_sha"].map(clean).replace("", pd.NA).nunique()),
            }
        )
    requests_frame = pd.DataFrame(requests_rows)
    if not requests_frame.empty and not requests_frame["issue_key"].is_unique:
        raise AssertionError("issue request table is not unique on issue_key")
    return requests_frame


def _embedded_url(payload: Mapping[str, Any]) -> str:
    for value in (payload.get("url"), payload.get("request_url")):
        if isinstance(value, str) and value.strip():
            return value.strip()
    request = payload.get("request")
    if isinstance(request, Mapping) and isinstance(request.get("url"), str):
        return request["url"].strip()
    # Compatibility only: some caches retain the resource URL solely in body.
    body = payload.get("body")
    if isinstance(body, Mapping) and isinstance(body.get("url"), str):
        return body["url"].strip()
    return ""


@dataclasses.dataclass(frozen=True)
class CacheRecord:
    root_rank: int
    root: Path
    path: Path
    embedded_url: str
    normalized_url: str
    file_sha256: str
    body_sha256: str
    body_type: str
    http_status: int | None
    headers: Mapping[str, str]
    retrieved_at_utc: str
    legacy_envelope: bool

    def load_body(self) -> Any:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if "body" in payload:
            return payload["body"]
        response = payload.get("response")
        return response.get("body") if isinstance(response, Mapping) else None


@dataclasses.dataclass
class FetchResult:
    status: str
    request_url: str
    body: Any = None
    headers: dict[str, str] = dataclasses.field(default_factory=dict)
    final_url: str = ""
    retrieved_at_utc: str = ""
    source_path: str = ""
    body_sha256: str = ""
    provenance_status: str = ""
    http_status: int | None = None


class CacheIndex:
    """Read-only URL index for existing cache roots.

    Filenames are deliberately ignored. Each file is parsed once and indexed by
    its embedded request URL. Bodies are loaded lazily only for matched URLs.
    """

    def __init__(self, roots: Sequence[Path]):
        self.roots = tuple(path.resolve() for path in roots)
        self.by_url: dict[str, list[CacheRecord]] = collections.defaultdict(list)
        self.parse_errors: list[dict[str, str]] = []
        self.files_seen = 0
        self.envelopes_indexed = 0
        self.endpoint_counts: collections.Counter[str] = collections.Counter()
        self.body_type_counts: collections.Counter[str] = collections.Counter()
        self._fingerprint_items: list[str] = []
        self._lock = threading.Lock()
        for rank, root in enumerate(self.roots):
            self._scan_root(rank, root)

    @staticmethod
    def _endpoint(url: str) -> str:
        path = urllib.parse.urlsplit(url).path
        if re.search(r"/issues/\d+/comments$", path):
            return "issue_comments"
        if re.search(r"/issues/\d+/timeline$", path):
            return "issue_timeline"
        if re.search(r"/issues/\d+$", path):
            return "issue"
        if re.search(r"/commits/[^/]+/pulls$", path):
            return "commit_pulls"
        if re.search(r"/commits/[^/]+$", path):
            return "commit"
        if re.fullmatch(r"/repos/[^/]+/[^/]+", path):
            return "repository"
        return "other"

    def _scan_root(self, rank: int, root: Path) -> None:
        if not root.is_dir():
            return
        for path in sorted(root.rglob("*.json")):
            self.files_seen += 1
            try:
                raw = path.read_bytes()
                payload = json.loads(raw)
                if not isinstance(payload, Mapping):
                    raise ValueError("top-level JSON is not an object")
                embedded = _embedded_url(payload)
                if not embedded:
                    raise ValueError("no embedded request URL")
                normalized = normalize_api_url(embedded)
                body = payload.get("body")
                if "body" not in payload and isinstance(payload.get("response"), Mapping):
                    body = payload["response"].get("body")
                body_raw = canonical_json(body).encode("utf-8")
                headers = payload.get("headers") or (
                    payload.get("response", {}).get("headers")
                    if isinstance(payload.get("response"), Mapping) else {}
                )
                headers = {
                    str(key).casefold(): str(value) for key, value in dict(headers or {}).items()
                }
                status_value = payload.get("http_status")
                if status_value is None and isinstance(payload.get("response"), Mapping):
                    status_value = payload["response"].get("status")
                status = int(status_value) if status_value is not None else None
                retrieved = clean(payload.get("retrieved_at_utc") or payload.get("retrieved_at"))
                legacy = set(payload) == {"url", "body"}
                record = CacheRecord(
                    root_rank=rank,
                    root=root,
                    path=path.resolve(),
                    embedded_url=embedded,
                    normalized_url=normalized,
                    file_sha256=sha256_bytes(raw),
                    body_sha256=sha256_bytes(body_raw),
                    body_type=type(body).__name__,
                    http_status=status,
                    headers=headers,
                    retrieved_at_utc=retrieved,
                    legacy_envelope=legacy,
                )
                self.by_url[normalized].append(record)
                self.envelopes_indexed += 1
                self.endpoint_counts[self._endpoint(normalized)] += 1
                self.body_type_counts[record.body_type] += 1
                self._fingerprint_items.append(
                    f"{normalized}\x1f{record.body_sha256}\x1f{record.http_status}\x1f{rel(path)}"
                )
            except Exception as exc:
                self.parse_errors.append({"path": rel(path), "error": f"{type(exc).__name__}: {exc}"})

    @property
    def fingerprint(self) -> str:
        value = "\n".join(sorted(self._fingerprint_items)).encode("utf-8")
        return sha256_bytes(value)

    @property
    def conflicting_urls(self) -> int:
        """Count conflicts in the highest-priority cache root for each URL.

        A current response is allowed to differ from a lower-priority legacy
        response: that is a temporal refresh, not an ambiguous snapshot.  Two
        different bodies in the same selected root remain a hard conflict.
        """
        return sum(
            len({
                record.body_sha256 for record in records
                if record.root_rank == min(item.root_rank for item in records)
            }) > 1
            for records in self.by_url.values()
        )

    @property
    def cross_root_changed_urls(self) -> int:
        return sum(
            len({record.body_sha256 for record in records}) > 1
            and len({record.root_rank for record in records}) > 1
            for records in self.by_url.values()
        )

    def lookup(self, url: str, fallbacks: Sequence[str] = ()) -> FetchResult:
        requested = normalize_api_url(url)
        candidates: list[CacheRecord] = []
        matched_url = requested
        for candidate_url in (url, *fallbacks):
            normalized = normalize_api_url(candidate_url)
            if self.by_url.get(normalized):
                candidates = self.by_url[normalized]
                matched_url = normalized
                break
        if not candidates:
            return FetchResult(status="cache_miss", request_url=requested)
        selected_rank = min(record.root_rank for record in candidates)
        candidates = [record for record in candidates if record.root_rank == selected_rank]
        hashes = {record.body_sha256 for record in candidates}
        if len(hashes) > 1:
            return FetchResult(status="cache_conflict", request_url=requested)
        record = sorted(candidates, key=lambda item: (item.root_rank, str(item.path)))[0]
        body = record.load_body()
        if body is None:
            status = "cached_unavailable"
        else:
            status = "cache_hit"
        provenance = "complete"
        gaps = []
        if record.legacy_envelope:
            gaps.append("legacy_envelope")
        if not record.retrieved_at_utc:
            gaps.append("retrieval_timestamp_missing")
        if record.http_status is None:
            gaps.append("http_status_missing")
        if not record.headers:
            gaps.append("response_headers_missing")
        if gaps:
            provenance = "+".join(gaps)
        return FetchResult(
            status=status,
            request_url=requested,
            body=body,
            headers=dict(record.headers),
            final_url=matched_url,
            retrieved_at_utc=record.retrieved_at_utc,
            source_path=rel(record.path),
            body_sha256=record.body_sha256,
            provenance_status=provenance,
            http_status=record.http_status,
        )

    def add_file(self, root: Path, path: Path) -> None:
        """Index a response written to the *new* cache during an online run."""
        with self._lock:
            rank = self.roots.index(root.resolve()) if root.resolve() in self.roots else 0
            before = self.files_seen
            self._scan_single(rank, root.resolve(), path.resolve())
            if self.files_seen == before:
                raise AssertionError("new cache response was not indexed")

    def _scan_single(self, rank: int, root: Path, path: Path) -> None:
        # Same parser as _scan_root, scoped to one newly published file.
        self.files_seen += 1
        try:
            raw = path.read_bytes()
            payload = json.loads(raw)
            embedded = _embedded_url(payload)
            normalized = normalize_api_url(embedded)
            body = payload.get("body")
            body_hash = sha256_bytes(canonical_json(body).encode("utf-8"))
            headers = {str(k).casefold(): str(v) for k, v in (payload.get("headers") or {}).items()}
            record = CacheRecord(
                rank, root, path, embedded, normalized, sha256_bytes(raw), body_hash,
                type(body).__name__, int(payload["http_status"]), headers,
                clean(payload.get("retrieved_at_utc")), False,
            )
            self.by_url[normalized].append(record)
            self.envelopes_indexed += 1
            self.endpoint_counts[self._endpoint(normalized)] += 1
            self.body_type_counts[record.body_type] += 1
            self._fingerprint_items.append(
                f"{normalized}\x1f{record.body_sha256}\x1f{record.http_status}\x1f{rel(path)}"
            )
        except Exception as exc:
            self.parse_errors.append({"path": rel(path), "error": f"{type(exc).__name__}: {exc}"})


class RequestBudget:
    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0
        self.lock = threading.Lock()

    def acquire(self) -> bool:
        with self.lock:
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


class GitHubClient:
    """Cache-first GitHub client with opt-in, bounded online access."""

    def __init__(
        self,
        cache_index: CacheIndex,
        write_cache: Path,
        *,
        online: bool = False,
        network_limit: int = 0,
        token: str = "",
        tokens: Sequence[str] = (),
        timeout: float = 30.0,
        session: Any = None,
    ):
        self.cache_index = cache_index
        self.write_cache = write_cache.resolve()
        self.online = online
        self.budget = RequestBudget(network_limit if online else 0)
        # Keep credentials only in memory.  GITHUB_TOKENS is a real pool, not
        # a misleading alias for its first entry: requests are distributed
        # round-robin and an exhausted/revoked credential is retired without
        # stopping credentials that still have capacity.
        self.tokens = list(dict.fromkeys(
            value.strip() for value in ([token] if token else []) + list(tokens)
            if value and value.strip()
        ))
        self.token_lock = threading.Lock()
        self.next_token_index = 0
        self.disabled_token_indices: set[int] = set()
        self.timeout = timeout
        self.session = session or requests.Session()
        self.write_lock = threading.Lock()
        self.halt_reason = ""
        self.last_rate_headers: dict[str, str] = {}
        self.rate_headers_by_token: dict[str, dict[str, str]] = {}

    def _next_token(self) -> tuple[int | None, str]:
        """Return one live token without ever serializing its value."""
        if not self.tokens:
            return None, ""
        with self.token_lock:
            for offset in range(len(self.tokens)):
                index = (self.next_token_index + offset) % len(self.tokens)
                if index not in self.disabled_token_indices:
                    self.next_token_index = (index + 1) % len(self.tokens)
                    return index, self.tokens[index]
        return None, ""

    def _disable_token(self, index: int | None) -> bool:
        """Retire one credential; return whether another credential is live."""
        if index is None:
            self.halt_reason = "network_halted_rate_limit"
            return False
        with self.token_lock:
            self.disabled_token_indices.add(index)
            available = len(self.disabled_token_indices) < len(self.tokens)
            if not available:
                self.halt_reason = "network_halted_all_tokens"
            return available

    def get(
        self, url: str, *, accept: str = "application/vnd.github+json",
        cache_fallbacks: Sequence[str] = (),
        require_complete_provenance: bool = False,
    ) -> FetchResult:
        cached = self.cache_index.lookup(url, cache_fallbacks)
        refresh_cached = (
            self.online
            and require_complete_provenance
            and cached.status != "cache_miss"
            and cached.provenance_status != "complete"
        )
        if cached.status != "cache_miss" and not refresh_cached:
            return cached
        requested = normalize_api_url(url)
        if not self.online:
            return cached
        if self.halt_reason:
            return FetchResult(status=self.halt_reason, request_url=requested)
        while True:
            token_index, selected_token = self._next_token()
            if self.tokens and token_index is None:
                return FetchResult(status=self.halt_reason, request_url=requested)
            if not self.budget.acquire():
                return FetchResult(status="network_budget_exhausted", request_url=requested)
            headers = {
                "Accept": accept,
                "User-Agent": USER_AGENT,
                "X-GitHub-Api-Version": "2022-11-28",
            }
            if selected_token:
                headers["Authorization"] = f"Bearer {selected_token}"
            try:
                response = self.session.get(requested, headers=headers, timeout=self.timeout)
            except (requests.RequestException, TimeoutError) as exc:
                return FetchResult(
                    status="network_error", request_url=requested,
                    provenance_status=f"{type(exc).__name__}: {exc}",
                )
            selected_headers = {
                key.casefold(): value for key, value in response.headers.items()
                if key.casefold() in {
                    "link", "etag", "last-modified", "x-ratelimit-limit",
                    "x-ratelimit-remaining", "x-ratelimit-reset", "retry-after",
                }
            }
            rate_headers = {
                key: value for key, value in selected_headers.items()
                if key.startswith("x-ratelimit-") or key == "retry-after"
            }
            with self.token_lock:
                self.last_rate_headers = rate_headers
                pool_key = f"token-{token_index + 1:02d}" if token_index is not None else "anonymous"
                self.rate_headers_by_token[pool_key] = rate_headers
            # A bad or exhausted credential must not strand the rest of an
            # explicitly supplied pool.  Each retry consumes the global hard
            # request budget, so the advertised cap remains an actual HTTP cap.
            if response.status_code in {401, 403, 429}:
                if self._disable_token(token_index):
                    continue
                return FetchResult(
                    status="rate_limited" if response.status_code in {403, 429} else "unauthorized",
                    request_url=requested, headers=selected_headers,
                    final_url=normalize_api_url(getattr(response, "url", requested) or requested),
                    retrieved_at_utc=utcnow(), http_status=response.status_code,
                )
            break
        final_url = normalize_api_url(getattr(response, "url", requested) or requested)
        retrieved = utcnow()
        if response.status_code in {404, 410, 451}:
            body = None
            status = "cached_unavailable"
        elif response.status_code == 200:
            try:
                body = response.json()
            except (ValueError, json.JSONDecodeError) as exc:
                return FetchResult(
                    status="invalid_json", request_url=requested, http_status=response.status_code,
                    provenance_status=f"{type(exc).__name__}: {exc}",
                )
            status = "network_hit"
        else:
            return FetchResult(
                status="http_error", request_url=requested, headers=selected_headers,
                final_url=final_url, retrieved_at_utc=retrieved,
                provenance_status=f"HTTP {response.status_code}", http_status=response.status_code,
            )
        body_hash = sha256_bytes(canonical_json(body).encode("utf-8"))
        envelope = {
            "schema_version": 1,
            "url": requested,
            "response_url": final_url,
            "http_status": int(response.status_code),
            "headers": selected_headers,
            "retrieved_at_utc": retrieved,
            "body_sha256": body_hash,
            "body": body,
        }
        path = self.write_cache / f"{sha256_bytes(requested.encode('utf-8'))}.json"
        with self.write_lock:
            if not path.exists():
                atomic_text(path, json.dumps(envelope, ensure_ascii=False, sort_keys=True) + "\n")
            self.cache_index.add_file(self.write_cache, path)
        if selected_headers.get("x-ratelimit-remaining") == "0":
            self._disable_token(token_index)
        return FetchResult(
            status=status, request_url=requested, body=body, headers=selected_headers,
            final_url=final_url, retrieved_at_utc=retrieved, source_path=rel(path),
            body_sha256=body_hash, provenance_status="complete",
            http_status=int(response.status_code),
        )


def _next_link(header: str) -> str:
    for part in (header or "").split(","):
        match = re.match(r"\s*<([^>]+)>\s*;\s*rel=\"?([^\";]+)\"?", part.strip())
        if match and match.group(2).strip() == "next":
            return match.group(1).strip()
    return ""


@dataclasses.dataclass
class PaginatedResult:
    status: str
    items: list[dict[str, Any]]
    pages: int
    sources: list[dict[str, Any]]
    detail: str = ""


def fetch_paginated(
    client: GitHubClient,
    base_url: str,
    *,
    accept: str = "application/vnd.github+json",
    page_size: int = PAGE_SIZE,
    max_pages: int = MAX_PAGES,
) -> PaginatedResult:
    """Retrieve every REST page or return no partial metric-ready result."""
    items: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    next_url = url_with_page(base_url, 1, page_size)
    seen_urls: set[str] = set()
    page = 1
    while page <= max_pages:
        normalized = normalize_api_url(next_url)
        if normalized in seen_urls:
            return PaginatedResult("pagination_cycle", items, page - 1, sources, normalized)
        seen_urls.add(normalized)
        fallbacks: list[str] = []
        if page == 1:
            fallbacks.append(base_url)
        else:
            parsed = urllib.parse.urlsplit(base_url)
            fallbacks.extend(
                [
                    urllib.parse.urlunsplit(
                        (parsed.scheme, parsed.netloc, parsed.path, f"page={page}", "")
                    ),
                    url_with_page(base_url, page, 30),
                ]
            )
        result = client.get(
            next_url, accept=accept, cache_fallbacks=fallbacks,
            require_complete_provenance=True,
        )
        sources.append(
            {
                "page": page, "status": result.status, "request_url": result.request_url,
                "source_path": result.source_path, "body_sha256": result.body_sha256,
                "retrieved_at_utc": result.retrieved_at_utc,
                "provenance_status": result.provenance_status,
                "http_status": result.http_status,
            }
        )
        if (
            result.status == "cached_unavailable"
            and result.http_status in PERMANENT_HTTP_STATUSES
            and result.provenance_status == "complete"
        ):
            return PaginatedResult(
                f"terminal_http_{result.http_status}", items, page - 1, sources,
                f"page {page} permanently unavailable",
            )
        if result.status not in {"cache_hit", "network_hit"}:
            return PaginatedResult(
                f"incomplete_{result.status}", items, page - 1, sources,
                f"page {page} unavailable",
            )
        if not isinstance(result.body, list):
            return PaginatedResult("invalid_page_body", items, page - 1, sources, f"page {page}")
        if not all(isinstance(item, Mapping) for item in result.body):
            return PaginatedResult("invalid_page_item", items, page - 1, sources, f"page {page}")
        items.extend(dict(item) for item in result.body)
        link_next = _next_link(result.headers.get("link", ""))
        if link_next:
            next_url = link_next
            page += 1
            continue
        # A legacy bare URL used GitHub's default page size (30), not our 100.
        actual_query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(result.final_url).query))
        actual_size = int(actual_query.get("per_page", 30))
        if len(result.body) < actual_size:
            return PaginatedResult("ok", items, page, sources)
        page += 1
        next_url = url_with_page(base_url, page, page_size)
    return PaginatedResult("page_limit_exceeded", items, max_pages, sources)


@dataclasses.dataclass
class IssueSnapshot:
    issue_key: str
    main: FetchResult
    issue: dict[str, Any] | None
    comments: PaginatedResult
    timeline: PaginatedResult
    canonical_body_url: str = ""

    @property
    def status(self) -> str:
        if self.main.status not in {"cache_hit", "network_hit"}:
            return self.main.status
        if self.issue is None:
            return "invalid_issue_body"
        if not self.issue.get("closed_at"):
            return "issue_open"
        endpoint_statuses = {self.comments.status, self.timeline.status}
        if any(status.startswith("terminal_http_") for status in endpoint_statuses):
            return "terminal_participant_endpoint_unavailable"
        if self.comments.status != "ok" or self.timeline.status != "ok":
            return "incomplete_participant_evidence"
        return "ok"


def empty_pages(status: str) -> PaginatedResult:
    return PaginatedResult(status=status, items=[], pages=0, sources=[])


def fetch_issue_snapshot(ref: IssueRef, client: GitHubClient) -> IssueSnapshot:
    # Main issue bodies inherited from the released cache are usable evidence,
    # but their envelopes have no HTTP status, retrieval time, or headers.  An
    # explicitly online completion run refreshes them; an offline run keeps the
    # gap visible and makes no request.
    main = client.get(ref.api_url, require_complete_provenance=True)
    if main.status not in {"cache_hit", "network_hit"}:
        return IssueSnapshot(ref.issue_key, main, None, empty_pages("not_requested"), empty_pages("not_requested"))
    if not isinstance(main.body, Mapping):
        return IssueSnapshot(ref.issue_key, main, None, empty_pages("not_requested"), empty_pages("not_requested"))
    issue = dict(main.body)
    body_ref, _ = parse_issue_url(issue.get("html_url") or issue.get("url"))
    body_url = body_ref.canonical_url if body_ref else ""
    if not issue.get("closed_at"):
        return IssueSnapshot(
            ref.issue_key, main, issue, empty_pages("not_applicable_open"),
            empty_pages("not_applicable_open"), body_url,
        )
    comments_url = clean(issue.get("comments_url")) or f"{ref.api_url}/comments"
    body_api_url = clean(issue.get("url"))
    body_api_ref, body_api_status = parse_issue_url(body_api_url)
    canonical_api_url = body_api_ref.api_url if body_api_status == "ok" and body_api_ref else ref.api_url
    # Transferred issues return the new canonical repository in body.url.  The
    # old /timeline endpoint can return 404 even though the canonical endpoint
    # is retrievable, so pagination must follow the body identity.
    timeline_url = f"{canonical_api_url}/timeline"
    comments = fetch_paginated(client, comments_url)
    timeline = fetch_paginated(client, timeline_url)
    return IssueSnapshot(ref.issue_key, main, issue, comments, timeline, body_url)


def parse_timestamp(value: Any) -> dt.datetime:
    text = clean(value)
    if not text:
        raise ValueError("timestamp missing")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp is timezone-naive")
    return parsed.astimezone(dt.timezone.utc)


def iso_utc(value: dt.datetime) -> str:
    return value.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _user_info(value: Any) -> tuple[str, bool, str]:
    if not isinstance(value, Mapping):
        return "", False, "missing_user_object"
    login = clean(value.get("login"))
    is_bot = clean(value.get("type")).casefold() == "bot" or bool(BOT_SUFFIX_RE.search(login))
    return login, is_bot, "ok" if login else "missing_login"


def _event_timestamp(event: Mapping[str, Any]) -> dt.datetime:
    return parse_timestamp(event.get("created_at") or event.get("submitted_at"))


def participant_evidence(
    issue: Mapping[str, Any], comments: Sequence[Mapping[str, Any]],
    timeline: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Return non-bot participants, role evidence, exclusions, and completeness gaps."""
    closure = parse_timestamp(issue.get("closed_at"))
    created = parse_timestamp(issue.get("created_at"))
    participants: dict[str, str] = {}
    evidence: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    gaps: list[str] = []

    def add(user: Any, role: str, occurred: dt.datetime, source: str) -> None:
        login, is_bot, status = _user_info(user)
        if occurred > closure:
            return
        if status != "ok":
            gaps.append(f"{source}:{role}:{status}")
            return
        record = {
            "login": login, "role": role, "occurred_at_utc": iso_utc(occurred), "source": source
        }
        if is_bot:
            excluded.append({**record, "reason": "bot"})
            return
        key = unicodedata.normalize("NFKC", login).casefold()
        participants.setdefault(key, login)
        evidence.append(record)

    add(issue.get("user"), "author", created, "issue")

    assigned_before_close: set[str] = set()
    closed_event_actor: Any = None
    for event in timeline:
        event_name = clean(event.get("event")).casefold()
        if event_name not in {"assigned", "closed", "cross-referenced", "connected"}:
            continue
        try:
            occurred = _event_timestamp(event)
        except ValueError as exc:
            gaps.append(f"timeline:{event_name}:invalid_timestamp:{exc}")
            continue
        if occurred > closure:
            continue
        if event_name == "assigned":
            login, is_bot, status = _user_info(event.get("assignee"))
            if status != "ok":
                gaps.append(f"timeline:assigned:{status}")
            elif not is_bot:
                assigned_before_close.add(unicodedata.normalize("NFKC", login).casefold())
            add(event.get("assignee"), "assignee", occurred, "timeline")
        elif event_name == "closed":
            closed_event_actor = event.get("actor")
        else:
            add(event.get("actor"), f"{event_name}_actor", occurred, "timeline")

    static_assignees: dict[str, Mapping[str, Any]] = {}
    for assignee in issue.get("assignees") or []:
        login, is_bot, _ = _user_info(assignee)
        if login and not is_bot:
            static_assignees[unicodedata.normalize("NFKC", login).casefold()] = assignee
    singular = issue.get("assignee")
    login, is_bot, _ = _user_info(singular)
    if login and not is_bot:
        static_assignees[unicodedata.normalize("NFKC", login).casefold()] = singular
    for key, assignee in static_assignees.items():
        if key not in assigned_before_close:
            gaps.append(f"issue:assignee_snapshot:assignment_time_unresolved:{assignee.get('login')}")

    for comment in comments:
        try:
            occurred = parse_timestamp(comment.get("created_at"))
        except ValueError as exc:
            gaps.append(f"comments:commenter:invalid_timestamp:{exc}")
            continue
        add(comment.get("user"), "commenter", occurred, "comments")

    closer = issue.get("closed_by") or closed_event_actor
    add(closer, "closer", closure, "issue_or_timeline")
    return (
        [participants[key] for key in sorted(participants)],
        sorted(evidence, key=lambda item: (item["occurred_at_utc"], item["login"].casefold(), item["role"])),
        sorted(excluded, key=lambda item: (item["occurred_at_utc"], item["login"].casefold())),
        sorted(set(gaps)),
    )


def base_metric_record(snapshot: IssueSnapshot) -> dict[str, Any]:
    snapshot_manifest = canonical_json(snapshot_provenance(snapshot))
    record: dict[str, Any] = {
        "issue_key": snapshot.issue_key,
        "issue_snapshot_manifest": sha256_bytes(snapshot_manifest.encode("utf-8")),
        "issue_snapshot_status": snapshot.status,
        "issue_main_status": snapshot.main.status,
        "issue_main_http_status": snapshot.main.http_status,
        "issue_cache_provenance_status": snapshot.main.provenance_status or None,
        "issue_cache_source_path": snapshot.main.source_path or None,
        "issue_cache_body_sha256": snapshot.main.body_sha256 or None,
        "issue_retrieved_at_utc": snapshot.main.retrieved_at_utc or None,
        "issue_response_url": snapshot.main.final_url or None,
        "issue_body_canonical_url": snapshot.canonical_body_url or None,
        "issue_comments_status": snapshot.comments.status,
        "issue_comments_pages": snapshot.comments.pages,
        "issue_timeline_status": snapshot.timeline.status,
        "issue_timeline_pages": snapshot.timeline.pages,
        "issue_created_at_utc": None,
        "issue_closed_at_utc": None,
        "issue_time_to_close_seconds": None,
        "issue_time_to_close_days_exact": None,
        "issue_time_to_close_days": None,
        "issue_time_to_close_status": snapshot.main.status,
        "issue_users_to_close": None,
        "issue_users_to_close_status": snapshot.status,
        "issue_participant_logins_json": None,
        "issue_participant_evidence_json": None,
        "issue_excluded_bots_json": None,
        "issue_participant_gaps_json": None,
        "issue_avg_developer_experience": None,
        "issue_avg_developer_experience_status": "participant_metric_unavailable",
        "issue_developer_experience_evidence_json": None,
    }
    issue = snapshot.issue
    if issue is None:
        if snapshot.main.status in {"cache_hit", "network_hit"}:
            record["issue_time_to_close_status"] = "invalid_issue_body"
            record["issue_users_to_close_status"] = "invalid_issue_body"
        return record
    try:
        created = parse_timestamp(issue.get("created_at"))
        record["issue_created_at_utc"] = iso_utc(created)
    except ValueError:
        record["issue_time_to_close_status"] = "invalid_timestamp"
        record["issue_users_to_close_status"] = "invalid_timestamp"
        return record
    if not issue.get("closed_at"):
        record["issue_time_to_close_status"] = "issue_open"
        record["issue_users_to_close_status"] = "issue_open"
        record["issue_avg_developer_experience_status"] = "issue_open"
        return record
    try:
        closed = parse_timestamp(issue.get("closed_at"))
        record["issue_closed_at_utc"] = iso_utc(closed)
    except ValueError:
        record["issue_time_to_close_status"] = "invalid_timestamp"
        record["issue_users_to_close_status"] = "invalid_timestamp"
        return record
    seconds_float = (closed - created).total_seconds()
    if seconds_float < 0 or not seconds_float.is_integer():
        record["issue_time_to_close_status"] = "invalid_timestamp"
    else:
        seconds = int(seconds_float)
        record["issue_time_to_close_seconds"] = seconds
        record["issue_time_to_close_days_exact"] = seconds / 86_400
        record["issue_time_to_close_days"] = math.floor(seconds / 86_400)
        record["issue_time_to_close_status"] = (
            "ok" if snapshot.main.provenance_status in {"", "complete"}
            else "ok_legacy_cache_provenance_incomplete"
        )

    if snapshot.comments.status != "ok" or snapshot.timeline.status != "ok":
        terminal_endpoint = any(
            status.startswith("terminal_http_")
            for status in (snapshot.comments.status, snapshot.timeline.status)
        )
        record["issue_users_to_close_status"] = (
            "terminal_participant_endpoint_unavailable"
            if terminal_endpoint else "incomplete_participant_evidence"
        )
        record["issue_participant_gaps_json"] = canonical_json(
            [
                f"comments:{snapshot.comments.status}",
                f"timeline:{snapshot.timeline.status}",
            ]
        )
        return record
    try:
        logins, evidence, excluded, gaps = participant_evidence(
            issue, snapshot.comments.items, snapshot.timeline.items
        )
    except ValueError:
        record["issue_users_to_close_status"] = "invalid_timestamp"
        return record
    record["issue_participant_logins_json"] = canonical_json(logins)
    record["issue_participant_evidence_json"] = canonical_json(evidence)
    record["issue_excluded_bots_json"] = canonical_json(excluded)
    record["issue_participant_gaps_json"] = canonical_json(gaps)
    if gaps:
        record["issue_users_to_close_status"] = "incomplete_participant_evidence"
        return record
    record["issue_users_to_close"] = len(logins)
    record["issue_users_to_close_status"] = "ok"
    record["issue_avg_developer_experience_status"] = "not_computed"
    return record


def _norm(value: str) -> str:
    return unicodedata.normalize("NFKC", value or "").strip().casefold()


def _login_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _norm(value))


@dataclasses.dataclass
class Mailmap:
    by_email: dict[str, tuple[str, str]]
    by_name_email: dict[tuple[str, str], tuple[str, str]]
    warnings: list[str]

    @classmethod
    def parse(cls, text: str | None) -> "Mailmap":
        by_email: dict[str, tuple[str, str]] = {}
        by_name_email: dict[tuple[str, str], tuple[str, str]] = {}
        warnings: list[str] = []
        email_re = re.compile(r"<([^<>]+)>")
        for line_number, raw in enumerate((text or "").splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            matches = list(email_re.finditer(line))
            if not matches:
                warnings.append(f"line {line_number}: no email")
                continue
            canonical_email = matches[0].group(1).strip()
            canonical_name = line[:matches[0].start()].strip()
            mapped = (canonical_name, canonical_email)
            if len(matches) >= 2:
                alias_email = matches[-1].group(1).strip()
                between = line[matches[0].end():matches[-1].start()].strip()
                by_email[_norm(alias_email)] = mapped
                if between:
                    by_name_email[(_norm(between), _norm(alias_email))] = mapped
            else:
                by_email[_norm(canonical_email)] = mapped
        return cls(by_email, by_name_email, warnings)

    def canonicalize(self, name: str, email: str) -> tuple[str, str, str]:
        mapped = self.by_name_email.get((_norm(name), _norm(email))) or self.by_email.get(_norm(email))
        canonical_name, canonical_email = mapped if mapped else (name, email)
        canonical_name = unicodedata.normalize("NFKC", canonical_name).strip()
        canonical_email = _norm(canonical_email)
        identity = f"email:{canonical_email}" if canonical_email else f"name:{_norm(canonical_name)}"
        return identity, canonical_name, canonical_email


@dataclasses.dataclass(frozen=True)
class AuthorCommit:
    sha: str
    author_name: str
    author_email: str
    committer_timestamp: int


class RepositoryHistoryFailure(RuntimeError):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclasses.dataclass
class IdentityIndex:
    commits: pd.DataFrame
    aliases: dict[str, list[tuple[str, str, int]]]


class RepositoryHistory:
    """Read-only, hash-bound Git author history for issue experience."""

    CACHE_SCHEMA_VERSION = 1

    def __init__(self, path: Path, cache_root: Path = DEFAULT_HISTORY_CACHE):
        self.path = path.resolve()
        self.cache_root = cache_root.resolve()
        self._commits: list[AuthorCommit] | None = None
        self._commit_frame: pd.DataFrame | None = None
        self._commits_failure: RepositoryHistoryFailure | None = None
        self._mailmap_cache: dict[str, tuple[Mailmap | None, str]] = {}
        self._identity_indexes: dict[str, IdentityIndex] = {}
        self.cache_event = "not_loaded"
        if ".partial." in self.path.name:
            raise ValueError("partial repository materialization")
        self._git("rev-parse", "--git-dir")
        self.shallow = self._git("rev-parse", "--is-shallow-repository").strip() == "true"
        refs = self._git("for-each-ref", "--format=%(refname) %(objectname)")
        self.refs_sha256 = sha256_bytes(refs.encode("utf-8"))
        key = sha256_bytes(rel(self.path).encode("utf-8"))[:20]
        self.cache_dir = self.cache_root / f"{self.path.name}-{key}"
        self.cache_table = self.cache_dir / "author_commits.parquet"
        self.cache_manifest = self.cache_dir / "manifest.json"
        # Repository access is read-only for the entire extraction.  Computing
        # this once avoids re-walking loose-object directories at every issue
        # closure cutoff while retaining invalidation between runs.
        self.object_state_sha256 = self._object_state_fingerprint()

    def _git(self, *args: str, timeout: int = 1800) -> str:
        environment = os.environ.copy()
        environment.update(
            {
                "LC_ALL": "C.UTF-8", "LANG": "C.UTF-8", "GIT_OPTIONAL_LOCKS": "0",
                "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1",
            }
        )
        result = subprocess.run(
            ["git", "-C", str(self.path), *args], stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False, timeout=timeout, env=environment,
        )
        if result.returncode != 0:
            error = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git {' '.join(args[:4])}: {error[:500]}")
        return result.stdout.decode("utf-8", errors="replace")

    @property
    def commits(self) -> list[AuthorCommit]:
        if self._commits is None:
            self._commits = [
                AuthorCommit(row.sha, row.author_name, row.author_email, int(row.committer_timestamp))
                for row in self.commit_frame.itertuples(index=False)
            ]
        return self._commits

    @staticmethod
    def _failure_from_exception(exc: Exception) -> RepositoryHistoryFailure:
        detail = f"{type(exc).__name__}: {exc}"
        folded = detail.casefold()
        status = (
            "partial_promisor_history"
            if any(term in folded for term in ("promisor", "could not fetch", "missing object"))
            else "repository_history_failed"
        )
        return RepositoryHistoryFailure(status, detail[:1000])

    def _read_persistent_history(self) -> pd.DataFrame | None:
        if not self.cache_manifest.is_file() or not self.cache_table.is_file():
            return None
        try:
            manifest = json.loads(self.cache_manifest.read_text(encoding="utf-8"))
            if (
                manifest.get("schema_version") != self.CACHE_SCHEMA_VERSION
                or manifest.get("repository_refs_sha256") != self.refs_sha256
                or manifest.get("repository_path") != rel(self.path)
                or manifest.get("author_commits_sha256") != sha256_file(self.cache_table)
            ):
                return None
            frame = pd.read_parquet(self.cache_table)
            expected = ["sha", "author_name", "author_email", "committer_timestamp"]
            if list(frame.columns) != expected:
                return None
            if len(frame) != int(manifest.get("rows", -1)) or not frame["sha"].is_unique:
                return None
            self.cache_event = "persistent_hit"
            return frame
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None

    def _write_persistent_history(self, frame: pd.DataFrame) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_parquet(frame, self.cache_table)
        manifest = {
            "schema_version": self.CACHE_SCHEMA_VERSION,
            "created_at_utc": utcnow(),
            "repository_path": rel(self.path),
            "repository_refs_sha256": self.refs_sha256,
            "rows": len(frame),
            "author_commits_path": rel(self.cache_table),
            "author_commits_sha256": sha256_file(self.cache_table),
            "source": "git log --all; local objects only; GIT_NO_LAZY_FETCH=1",
            "understand_used": False,
        }
        atomic_text(self.cache_manifest, json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    @property
    def commit_frame(self) -> pd.DataFrame:
        if self._commits_failure is not None:
            raise self._commits_failure
        if self._commit_frame is not None:
            return self._commit_frame
        cached = self._read_persistent_history()
        if cached is not None:
            self._commit_frame = cached
            return cached
        try:
            output = self._git("log", "--all", "--format=%H%x1f%an%x1f%ae%x1f%ct%x1e")
            commits: dict[str, tuple[str, str, str, int]] = {}
            for raw in output.split("\x1e"):
                raw = raw.strip("\r\n")
                if not raw:
                    continue
                fields = raw.split("\x1f")
                if len(fields) != 4 or not fields[3].strip().isdigit():
                    raise RuntimeError("cannot parse Git author history")
                sha = fields[0].strip()
                commits[sha] = (sha, fields[1], fields[2], int(fields[3].strip()))
            frame = pd.DataFrame(
                sorted(commits.values()),
                columns=["sha", "author_name", "author_email", "committer_timestamp"],
            )
            frame["committer_timestamp"] = pd.array(frame["committer_timestamp"], dtype="int64")
            self._write_persistent_history(frame)
            self.cache_event = "persistent_written"
            self._commit_frame = frame
            return frame
        except Exception as exc:
            failure = self._failure_from_exception(exc)
            self._commits_failure = failure
            self.cache_event = f"failure_memoized:{failure.status}"
            raise failure

    def _object_state_fingerprint(self) -> str:
        items: list[str] = []
        object_root = self.path / "objects"
        if object_root.is_dir():
            for pattern in ("pack/*.idx", "pack/*.pack", "[0-9a-f][0-9a-f]/*"):
                for path in sorted(object_root.glob(pattern)):
                    stat_result = path.stat()
                    items.append(
                        f"{path.relative_to(self.path)}:{stat_result.st_size}:{stat_result.st_mtime_ns}"
                    )
        return sha256_bytes("\n".join(items).encode("utf-8"))

    def _mailmap_at(self, revision: str) -> tuple[Mailmap | None, str]:
        if revision in self._mailmap_cache:
            return self._mailmap_cache[revision]
        state = self.object_state_sha256
        mailmap_cache = self.cache_dir / "mailmaps" / f"{revision}.json"
        if mailmap_cache.is_file():
            try:
                payload = json.loads(mailmap_cache.read_text(encoding="utf-8"))
                if (
                    payload.get("repository_object_state_sha256") == state
                    and payload.get("repository_refs_sha256") == self.refs_sha256
                ):
                    status = clean(payload.get("status"))
                    text = payload.get("text")
                    result = (Mailmap.parse(text), status) if status == "ok" else (None, status)
                    self._mailmap_cache[revision] = result
                    return result
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        listing = self._git("ls-tree", "-z", revision, "--", ".mailmap")
        if not listing:
            result = (Mailmap.parse(None), "ok")
            text: str | None = ""
        else:
            try:
                text = self._git("cat-file", "-p", f"{revision}:.mailmap")
                result = (Mailmap.parse(text), "ok")
            except RuntimeError:
                text = None
                result = (None, "mailmap_blob_unavailable")
        atomic_text(
            mailmap_cache,
            json.dumps(
                {
                    "schema_version": 1,
                    "repository_refs_sha256": self.refs_sha256,
                    "repository_object_state_sha256": state,
                    "revision": revision,
                    "status": result[1],
                    "text": text,
                },
                ensure_ascii=False, sort_keys=True,
            ) + "\n",
        )
        self._mailmap_cache[revision] = result
        return result

    @staticmethod
    def _alias_keys(name: str, email: str) -> set[str]:
        keys = {_login_key(name), _login_key((email or "").split("@", 1)[0])}
        match = NOREPLY_RE.match(_norm(email))
        if match:
            keys.add(_login_key(match.group("login")))
        return {key for key in keys if key}

    def participant_experience(
        self, participants: Sequence[str], closure: dt.datetime
    ) -> tuple[float | None, str, dict[str, Any]]:
        if self.shallow:
            return None, "partial_shallow_history", {}
        cutoff = int(closure.timestamp())
        frame = self.commit_frame
        eligible = frame[frame["committer_timestamp"].le(cutoff)]
        if eligible.empty:
            return None, "no_preclosure_repository_history", {}
        cutoff_revision = str(
            eligible.sort_values(["committer_timestamp", "sha"], kind="stable").iloc[-1]["sha"]
        )
        mailmap, mailmap_status = self._mailmap_at(cutoff_revision)
        if mailmap_status != "ok" or mailmap is None:
            return None, mailmap_status, {"cutoff_revision_for_mailmap": cutoff_revision}
        if mailmap.warnings:
            return None, "mailmap_parse_incomplete", {"warnings": mailmap.warnings}
        mailmap_digest = sha256_bytes(
            canonical_json(
                {
                    "by_email": mailmap.by_email,
                    "by_name_email": {
                        f"{name}\x1f{email}": value
                        for (name, email), value in mailmap.by_name_email.items()
                    },
                }
            ).encode("utf-8")
        )
        index = self._identity_indexes.get(mailmap_digest)
        if index is None:
            authors = frame.groupby(
                ["author_name", "author_email"], dropna=False, sort=False
            )["committer_timestamp"].min().reset_index(name="first_seen")
            author_rows: list[dict[str, Any]] = []
            alias_index: dict[str, list[tuple[str, str, int]]] = collections.defaultdict(list)
            for author in authors.itertuples(index=False):
                name = str(author.author_name)
                email = str(author.author_email)
                first_seen = int(author.first_seen)
                identity, canonical_name, canonical_email = mailmap.canonicalize(name, email)
                author_rows.append(
                    {"author_name": name, "author_email": email, "identity": identity}
                )
                keys = self._alias_keys(name, email)
                keys.update(self._alias_keys(canonical_name, canonical_email))
                evidence = f"{name} <{email}> -> {identity}"
                for key in keys:
                    alias_index[key].append((identity, evidence, first_seen))
            author_map = pd.DataFrame(author_rows)
            indexed = frame.merge(
                author_map, how="left", on=["author_name", "author_email"],
                sort=False, validate="many_to_one",
            )[["sha", "committer_timestamp", "identity"]]
            if indexed["identity"].isna().any():
                raise RepositoryHistoryFailure(
                    "repository_history_failed", "author-to-identity index is incomplete"
                )
            index = IdentityIndex(indexed, dict(alias_index))
            self._identity_indexes[mailmap_digest] = index
        aliases = index.aliases
        commits_by_identity = index.commits[index.commits["committer_timestamp"].le(cutoff)].groupby(
            "identity", sort=False
        )["sha"].nunique()
        counts: dict[str, int] = {}
        canonical_counts: dict[str, int] = {}
        mappings: dict[str, Any] = {}
        unresolved: list[str] = []
        ambiguous: dict[str, list[str]] = {}
        for login in participants:
            key = _login_key(login)
            entries = [entry for entry in aliases.get(key, []) if entry[2] <= cutoff]
            identities = {entry[0] for entry in entries}
            if not identities:
                unresolved.append(login)
                continue
            if len(identities) != 1:
                ambiguous[login] = sorted(identities)
                continue
            identity = next(iter(identities))
            commit_count = int(commits_by_identity.get(identity, 0))
            counts[login] = commit_count
            canonical_counts[identity] = commit_count
            mappings[login] = {
                "canonical_identity": identity,
                "matching_alias_evidence": sorted({entry[1] for entry in entries}),
                "unique_preclosure_commits": commit_count,
            }
        evidence = {
            "cutoff_utc": iso_utc(closure),
            "cutoff_revision_for_mailmap": cutoff_revision,
            "eligible_repository_commits": int(len(eligible)),
            "canonical_participant_count": len(canonical_counts),
            "participant_mappings": mappings,
            "unresolved_participants": sorted(unresolved),
            "ambiguous_participants": ambiguous,
            "repository_refs_sha256": self.refs_sha256,
            "repository_history_cache_contract": "persistent_hash_bound",
            "repository_history_cache_manifest": rel(self.cache_manifest),
        }
        if unresolved:
            return None, "participant_identity_unresolved", evidence
        if ambiguous:
            return None, "participant_identity_ambiguous", evidence
        if not participants:
            return None, "no_identifiable_participants", evidence
        return sum(canonical_counts.values()) / len(canonical_counts), "ok", evidence


class RepositoryResolver:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.by_slug: dict[str, list[Path]] = collections.defaultdict(list)
        self._probe_status: dict[Path, str] = {}
        if not self.root.is_dir():
            return
        for path in self.root.iterdir():
            if not path.is_dir() or ".partial." in path.name:
                continue
            name = path.name[:-4] if path.name.endswith(".git") else path.name
            if "__" not in name:
                continue
            owner, repository = name.split("__", 1)
            self.by_slug[f"{owner}/{repository}".casefold()].append(path.resolve())

    def resolve(self, ref: IssueRef, repo_slugs_json: str) -> tuple[Path | None, str]:
        # The canonical issue repository is authoritative after a transfer.
        # Ledger slugs are fallbacks only; mixing an exact current match with an
        # old source-repository alias manufactured hundreds of false ambiguities.
        direct = sorted(set(self.by_slug.get(f"{ref.owner}/{ref.repository}", [])))
        if len(direct) > 1:
            return None, "ambiguous_repository"
        candidates = list(direct)
        try:
            ledger_slugs = json.loads(repo_slugs_json or "[]")
        except json.JSONDecodeError:
            ledger_slugs = []
        if not candidates:
            for slug in ledger_slugs:
                candidates.extend(self.by_slug.get(clean(slug).casefold(), []))
        unique = sorted(set(candidates))
        if not unique:
            return None, "missing_repository"
        if len(unique) > 1:
            return None, "ambiguous_repository"
        path = unique[0]
        if path not in self._probe_status:
            try:
                probe = subprocess.run(
                    ["git", "-C", str(path), "rev-parse", "--git-dir"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=20,
                    env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
                )
                self._probe_status[path] = "ok" if probe.returncode == 0 else "invalid_repository"
            except (OSError, subprocess.SubprocessError):
                self._probe_status[path] = "invalid_repository"
        if self._probe_status[path] != "ok":
            return None, "invalid_repository"
        return path, "ok"


def add_developer_experience(
    metric: dict[str, Any], repository: RepositoryHistory | None, repository_status: str
) -> dict[str, Any]:
    if metric["issue_users_to_close_status"] != "ok":
        metric["issue_avg_developer_experience_status"] = "participant_metric_unavailable"
        return metric
    if repository is None:
        metric["issue_avg_developer_experience_status"] = repository_status
        return metric
    participants = json.loads(metric["issue_participant_logins_json"] or "[]")
    closure = parse_timestamp(metric["issue_closed_at_utc"])
    try:
        value, status, evidence = repository.participant_experience(participants, closure)
    except Exception as exc:
        status = exc.status if isinstance(exc, RepositoryHistoryFailure) else "repository_history_failed"
        value, evidence = None, {
            "error": f"{type(exc).__name__}: {exc}"
        }
    metric["issue_avg_developer_experience"] = value
    metric["issue_avg_developer_experience_status"] = status
    metric["issue_developer_experience_evidence_json"] = canonical_json(evidence)
    return metric


def keyed_collect(
    requests_frame: pd.DataFrame,
    worker: Callable[[dict[str, Any]], Any],
    workers: int,
) -> dict[str, Any]:
    """Collect out-of-order work by immutable issue key, never by completion index."""
    records = requests_frame.to_dict(orient="records")
    if workers <= 1:
        return {record["issue_key"]: worker(record) for record in records}
    results: dict[str, Any] = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_key = {pool.submit(worker, record): record["issue_key"] for record in records}
        for future in cf.as_completed(future_to_key):
            key = future_to_key[future]
            if key in results:
                raise AssertionError(f"duplicate completed issue key: {key}")
            results[key] = future.result()
    if set(results) != set(requests_frame["issue_key"]):
        raise AssertionError("completed issue keys differ from submitted issue keys")
    return results


def stable_row_merge(
    ledger: pd.DataFrame, linkage: pd.DataFrame, issue_metrics: pd.DataFrame
) -> pd.DataFrame:
    """Join issue results to rows while preserving immutable row_id and order."""
    if not issue_metrics.empty and not issue_metrics["issue_key"].is_unique:
        raise ValueError("issue metric table is not unique on issue_key")
    base = linkage.copy()
    original_ids = base["row_id"].tolist()
    merged = base.merge(issue_metrics, how="left", on="issue_key", sort=False, validate="many_to_one")
    if merged["row_id"].tolist() != original_ids:
        raise AssertionError("issue merge changed ledger row order")
    if len(merged) != len(ledger) or merged["row_id"].nunique() != len(ledger):
        raise AssertionError("issue merge changed row cardinality")
    status_columns = [
        "issue_snapshot_status", "issue_time_to_close_status",
        "issue_users_to_close_status", "issue_avg_developer_experience_status",
    ]
    for index, status in merged["issue_link_status"].items():
        if status != "ok":
            for column in status_columns:
                if column in merged.columns:
                    merged.at[index, column] = status
    valid_missing = merged["issue_link_status"].eq("ok") & merged["issue_snapshot_status"].isna()
    for column in status_columns:
        if column in merged.columns:
            merged.loc[valid_missing, column] = "missing_issue_result"
    # Numeric columns are intentionally untouched: pandas serializes None/NA as
    # missing, and no failure status is converted into a zero.
    return merged


def metric_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Use nullable numeric dtypes without turning missing evidence into zero."""
    result = frame.copy()
    for column in (
        "issue_number", "issue_source_row_count", "issue_time_to_close_seconds",
        "issue_time_to_close_days", "issue_users_to_close", "issue_main_http_status",
    ):
        if column in result.columns:
            result[column] = pd.array(result[column], dtype="Int64")
    for column in ("issue_time_to_close_days_exact", "issue_avg_developer_experience"):
        if column in result.columns:
            result[column] = pd.array(result[column], dtype="Float64")
    return result


def ref_from_request(record: Mapping[str, Any]) -> IssueRef:
    return IssueRef(
        clean(record["issue_owner"]), clean(record["issue_repository"]), int(record["issue_number"])
    )


def snapshot_provenance(snapshot: IssueSnapshot) -> dict[str, Any]:
    """Compact response provenance; raw issue/comment text stays in the cache."""
    return {
        "issue_key": snapshot.issue_key,
        "canonical_body_url": snapshot.canonical_body_url or None,
        "main": {
            "status": snapshot.main.status,
            "request_url": snapshot.main.request_url,
            "final_url": snapshot.main.final_url or None,
            "http_status": snapshot.main.http_status,
            "source_path": snapshot.main.source_path or None,
            "body_sha256": snapshot.main.body_sha256 or None,
            "retrieved_at_utc": snapshot.main.retrieved_at_utc or None,
            "provenance_status": snapshot.main.provenance_status or None,
        },
        "comments": {
            "status": snapshot.comments.status,
            "pages": snapshot.comments.pages,
            "item_count": len(snapshot.comments.items),
            "sources": snapshot.comments.sources,
            "detail": snapshot.comments.detail or None,
        },
        "timeline": {
            "status": snapshot.timeline.status,
            "pages": snapshot.timeline.pages,
            "item_count": len(snapshot.timeline.items),
            "sources": snapshot.timeline.sources,
            "detail": snapshot.timeline.detail or None,
        },
    }


def issue_completion_record(
    snapshot: IssueSnapshot, metric: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the strict endpoint/metric completion state for one issue.

    Permanent 404/410/451 responses are terminal evidence.  They do not make a
    numeric value available, but they do prevent an impossible resource from
    remaining forever in the request queue.  Every other incomplete endpoint
    remains retryable and therefore keeps the stage incomplete.
    """
    main_terminal = (
        snapshot.main.status == "cached_unavailable"
        and snapshot.main.http_status in PERMANENT_HTTP_STATUSES
        and snapshot.main.provenance_status == "complete"
    )
    main_complete = (
        snapshot.main.status in {"cache_hit", "network_hit"}
        and snapshot.main.http_status == 200
        and snapshot.main.provenance_status == "complete"
        and isinstance(snapshot.issue, Mapping)
    )
    closed = bool(snapshot.issue and snapshot.issue.get("closed_at"))
    open_issue = bool(snapshot.issue is not None and not closed)

    def endpoint_state(result: PaginatedResult) -> tuple[bool, bool, bool]:
        complete = result.status == "ok"
        terminal = result.status.startswith("terminal_http_")
        not_applicable = result.status == "not_applicable_open"
        return complete, terminal, not_applicable

    comments_complete, comments_terminal, comments_na = endpoint_state(snapshot.comments)
    timeline_complete, timeline_terminal, timeline_na = endpoint_state(snapshot.timeline)
    endpoint_terminal = comments_terminal or timeline_terminal
    pagination_complete = comments_complete and timeline_complete
    endpoint_gate = (
        main_terminal
        or (main_complete and open_issue and comments_na and timeline_na)
        or (main_complete and closed and (pagination_complete or endpoint_terminal))
    )

    metric_specs = (
        ("issue_time_to_close_days", "issue_time_to_close_status"),
        ("issue_users_to_close", "issue_users_to_close_status"),
        ("issue_avg_developer_experience", "issue_avg_developer_experience_status"),
    )
    metric_statuses_present = all(clean(metric.get(status)) for _, status in metric_specs)
    ok_values_present = all(
        clean(metric.get(status)) != "ok" or not pd.isna(metric.get(value))
        for value, status in metric_specs
    )
    metric_row_complete = metric_statuses_present and ok_values_present
    complete = bool(endpoint_gate and metric_row_complete)
    retry_reasons: list[str] = []
    if not main_complete and not main_terminal:
        retry_reasons.append(f"main:{snapshot.main.status}:{snapshot.main.provenance_status}")
    if main_complete and closed and not pagination_complete and not endpoint_terminal:
        retry_reasons.extend(
            f"{kind}:{result.status}"
            for kind, result in (("comments", snapshot.comments), ("timeline", snapshot.timeline))
            if result.status != "ok"
        )
    if not metric_row_complete:
        retry_reasons.append("metric_status_or_ok_value_missing")
    if main_terminal:
        completion_class = "permanent_main_unavailable"
    elif main_complete and open_issue:
        completion_class = "open_issue"
    elif main_complete and closed and pagination_complete:
        completion_class = "closed_endpoints_complete"
    elif main_complete and closed and endpoint_terminal:
        completion_class = "closed_endpoint_permanently_unavailable"
    else:
        completion_class = "retryable_incomplete"
    return {
        "issue_key": snapshot.issue_key,
        "issue_completion_class": completion_class,
        "issue_completion_complete": complete,
        "issue_main_provenance_complete": main_complete,
        "issue_main_permanent_terminal": main_terminal,
        "issue_closed": closed,
        "issue_open": open_issue,
        "issue_comments_pagination_complete": comments_complete,
        "issue_comments_permanent_terminal": comments_terminal,
        "issue_timeline_pagination_complete": timeline_complete,
        "issue_timeline_permanent_terminal": timeline_terminal,
        "issue_endpoint_gate_complete": endpoint_gate,
        "issue_metric_row_complete": metric_row_complete,
        "issue_network_request_remaining": bool(retry_reasons),
        "issue_completion_retry_reasons_json": canonical_json(sorted(retry_reasons)),
    }


def completion_summary(
    issue_completion: pd.DataFrame, row_metrics: pd.DataFrame
) -> dict[str, Any]:
    status_columns = [
        "issue_snapshot_status", "issue_time_to_close_status",
        "issue_users_to_close_status", "issue_avg_developer_experience_status",
    ]
    row_status_complete = all(
        column in row_metrics and row_metrics[column].map(clean).ne("").all()
        for column in status_columns
    )
    issue_complete = bool(
        not issue_completion.empty
        and issue_completion["issue_completion_complete"].all()
        and not issue_completion["issue_network_request_remaining"].any()
    )
    dense_rows = bool(
        len(row_metrics) > 0
        and row_metrics["row_id"].is_unique
        and row_status_complete
    )
    return {
        "stage": "07_issue_lifecycle_completion_gate",
        "created_at_utc": utcnow(),
        "complete": bool(issue_complete and dense_rows),
        "issue_gate_complete": issue_complete,
        "dense_row_gate_complete": dense_rows,
        "canonical_issue_count": len(issue_completion),
        "issue_complete_count": int(issue_completion["issue_completion_complete"].sum()),
        "issue_incomplete_count": int((~issue_completion["issue_completion_complete"]).sum()),
        "network_request_remaining_count": int(
            issue_completion["issue_network_request_remaining"].sum()
        ),
        "completion_class_counts": {
            str(key): int(value) for key, value in issue_completion[
                "issue_completion_class"
            ].value_counts(dropna=False).items()
        },
        "row_output_rows": len(row_metrics),
        "row_id_unique": bool(row_metrics["row_id"].is_unique),
        "row_metric_statuses_complete": row_status_complete,
        "numeric_missing_values_zero_filled": False,
        "permanent_http_terminal_statuses": sorted(PERMANENT_HTTP_STATUSES),
    }


def credential_serialization_audit(
    tokens: Sequence[str], paths: Sequence[Path]
) -> dict[str, Any]:
    """Verify exact in-memory credential values are absent from artifacts.

    Values and their digests are intentionally not returned.  The audit is an
    exact byte comparison over only produced artifacts/cache envelopes, never
    over the external credential source files.
    """
    needles = [value.encode("utf-8") for value in tokens if value]
    if not needles:
        return {
            "files_scanned": 0,
            "bytes_scanned": 0,
            "artifact_files_containing_credential_value": 0,
            "credential_values_absent": True,
            "credential_values_or_digests_reported": False,
            "audit_not_applicable_no_credentials_in_memory": True,
        }
    files_scanned = 0
    bytes_scanned = 0
    match_count = 0
    for path in paths:
        if not path.is_file():
            continue
        files_scanned += 1
        raw = path.read_bytes()
        bytes_scanned += len(raw)
        if needles and any(needle in raw for needle in needles):
            match_count += 1
    return {
        "files_scanned": files_scanned,
        "bytes_scanned": bytes_scanned,
        "artifact_files_containing_credential_value": match_count,
        "credential_values_absent": match_count == 0,
        "credential_values_or_digests_reported": False,
    }


def token_source_presence() -> dict[str, bool]:
    token_file = clean(os.environ.get("GITHUB_TOKENS_FILE"))
    return {
        "GITHUB_TOKEN": bool(clean(os.environ.get("GITHUB_TOKEN"))),
        "GITHUB_TOKENS": bool(clean(os.environ.get("GITHUB_TOKENS"))),
        "GITHUB_TOKENS_FILE": bool(token_file and Path(token_file).is_file()),
    }


def tokens_from_environment() -> tuple[list[str], dict[str, bool]]:
    sources = token_source_presence()
    values: list[str] = []
    single = clean(os.environ.get("GITHUB_TOKEN"))
    if single:
        values.append(single)
    values.extend(
        item.strip() for item in os.environ.get("GITHUB_TOKENS", "").split(",")
        if item.strip()
    )
    token_file = clean(os.environ.get("GITHUB_TOKENS_FILE"))
    if token_file and Path(token_file).is_file():
        for line in Path(token_file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                values.append(line.strip())
    return list(dict.fromkeys(values)), sources


def token_from_environment() -> tuple[str, dict[str, bool]]:
    """Compatibility helper for callers that require one credential."""
    values, sources = tokens_from_environment()
    return (values[0] if values else ""), sources


def cache_summary(index: CacheIndex) -> dict[str, Any]:
    return {
        "roots": [rel(path) for path in index.roots],
        "files_seen": index.files_seen,
        "envelopes_indexed": index.envelopes_indexed,
        "unique_embedded_urls": len(index.by_url),
        "endpoint_counts": dict(sorted(index.endpoint_counts.items())),
        "body_type_counts": dict(sorted(index.body_type_counts.items())),
        "parse_error_count": len(index.parse_errors),
        "conflicting_url_count": index.conflicting_urls,
        "active_priority_conflicting_url_count": index.conflicting_urls,
        "cross_root_changed_url_count": index.cross_root_changed_urls,
        "content_fingerprint_sha256": index.fingerprint,
    }


def enrich_links_pipeline(
    args: argparse.Namespace, ledger: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    ledger = load_ledger(args.ledger) if ledger is None else ledger
    link_config = yaml.safe_load(args.link_config.read_text(encoding="utf-8"))
    if int(link_config.get("schema_version", 0)) != 1:
        raise ValueError("unsupported issue-link source schema")
    candidate_rows = ledger_issue_candidates(ledger)
    native_rows, native_errors, native_paths = native_issue_candidates(ledger, link_config)
    taxonomy_rows, unmatched_rows, taxonomy_stats = taxonomy_issue_candidates(
        ledger, args.commit_evidence, args.evidence_corpus
    )
    candidate_rows.extend(native_rows)
    candidate_rows.extend(taxonomy_rows)
    candidates = pd.DataFrame(candidate_rows, columns=LINK_CANDIDATE_COLUMNS)
    if not candidates.empty:
        candidates["candidate_resolution_eligible"] = pd.array(
            candidates["candidate_resolution_eligible"], dtype="boolean"
        )
        candidates = candidates.sort_values(
            ["row_id", "candidate_source_kind", "candidate_source_locator"], kind="stable"
        ).reset_index(drop=True)
        if not candidates["candidate_assertion_id"].is_unique:
            duplicates = candidates[
                candidates["candidate_assertion_id"].duplicated(keep=False)
            ][["candidate_assertion_id", "row_id", "candidate_source_locator"]]
            raise AssertionError(f"duplicate issue candidate assertion IDs: {duplicates.head().to_dict('records')}")
    linkage = resolve_candidate_links(ledger, candidates)
    conflicts = linkage[
        linkage["issue_link_enrichment_status"].eq("conflict_multiple_eligible_issues")
    ].copy()
    unmatched = pd.DataFrame(
        unmatched_rows,
        columns=[
            "commit_evidence_line", "record_id", "language", "repo", "project",
            "fixing_commit", "path", "function_name", "candidate_issue_keys_json",
            "match_status",
        ],
    )
    atomic_parquet(candidates, args.link_candidates)
    atomic_parquet(linkage, args.linkage)
    atomic_csv(conflicts, args.link_conflicts)
    atomic_csv(unmatched, args.link_unmatched)

    source_counts = (
        candidates["candidate_source_kind"].value_counts().sort_index().to_dict()
        if not candidates.empty else {}
    )
    status_counts = linkage["issue_link_enrichment_status"].value_counts().sort_index().to_dict()
    statuses_by_language = (
        pd.DataFrame(
            {
                "language": ledger["language"].map(clean).str.casefold(),
                "status": linkage["issue_link_enrichment_status"],
            }
        )
        .groupby(["language", "status"], dropna=False)
        .size()
        .unstack(fill_value=0)
    )
    ledger_native = ledger["issue_url"].map(clean).ne("")
    resolved = linkage["issue_link_status"].eq("ok")
    summary = {
        "stage": "05_issue_link_enrichment",
        "created_at_utc": utcnow(),
        "ledger_rows": len(ledger),
        "ledger_native_issue_url_rows": int(ledger_native.sum()),
        "candidate_assertions": len(candidates),
        "candidate_source_kind_counts": {str(k): int(v) for k, v in source_counts.items()},
        "distinct_valid_candidate_issues": int(candidates["candidate_issue_key"].nunique(dropna=True)),
        "resolution_status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "resolution_status_counts_by_language": {
            str(language): {str(status): int(value) for status, value in row.items()}
            for language, row in statuses_by_language.iterrows()
        },
        "resolved_rows": int(resolved.sum()),
        "newly_resolved_blank_ledger_rows": int((resolved & ~ledger_native).sum()),
        "native_rows_now_conflicting": int(
            (ledger_native & linkage["issue_link_status"].eq("conflicting_issue_links")).sum()
        ),
        "resolved_canonical_issues": int(linkage.loc[resolved, "issue_key"].nunique()),
        "conflict_rows": len(conflicts),
        "taxonomy": {
            **taxonomy_stats,
            "unmatched_status_counts": {
                str(key): int(value)
                for key, value in unmatched["match_status"].value_counts().sort_index().items()
            },
            "unmatched_records": len(unmatched),
        },
        "native_source_parse_errors": len(native_errors),
        "invariants": {
            "ledger_mutated": False,
            "row_id_unique": bool(linkage["row_id"].is_unique),
            "row_count_preserved": len(linkage) == len(ledger),
            "row_order_preserved": linkage["row_id"].tolist() == ledger["row_id"].astype(str).tolist(),
            "conflicts_resolved_arbitrarily": False,
            "exact_fixing_commit_required_for_taxonomy_join": True,
            "numeric_missing_values_zero_filled": False,
        },
    }
    atomic_text(args.link_summary, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    native_inputs = {
        name: {"path": rel(path), "size": path.stat().st_size, "sha256": sha256_file(path)}
        for name, path in sorted(native_paths.items()) if path.is_file()
    }
    manifest = {
        **summary,
        "generated_by": rel(SCRIPT),
        "generated_by_sha256": sha256_file(SCRIPT),
        "inputs": {
            "ledger": {"path": rel(args.ledger), "size": args.ledger.stat().st_size,
                       "sha256": sha256_file(args.ledger)},
            "link_config": {"path": rel(args.link_config), "sha256": sha256_file(args.link_config)},
            "commit_evidence": {"path": rel(args.commit_evidence),
                                "size": args.commit_evidence.stat().st_size,
                                "sha256": sha256_file(args.commit_evidence)},
            "evidence_corpus": {"path": rel(args.evidence_corpus),
                                "size": args.evidence_corpus.stat().st_size,
                                "sha256": sha256_file(args.evidence_corpus)},
            "native_sources": native_inputs,
        },
        "outputs": {
            "candidates": {"path": rel(args.link_candidates), "rows": len(candidates),
                           "sha256": sha256_file(args.link_candidates)},
            "enriched_linkage": {"path": rel(args.linkage), "rows": len(linkage),
                                 "sha256": sha256_file(args.linkage)},
            "conflicts": {"path": rel(args.link_conflicts), "rows": len(conflicts),
                          "sha256": sha256_file(args.link_conflicts)},
            "unmatched_evidence": {"path": rel(args.link_unmatched), "rows": len(unmatched),
                                   "sha256": sha256_file(args.link_unmatched)},
            "summary": {"path": rel(args.link_summary), "sha256": sha256_file(args.link_summary)},
        },
        "native_source_parse_error_sample": native_errors[:50],
    }
    atomic_text(args.link_manifest, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return linkage, candidates, summary


def enrich_links_command(args: argparse.Namespace) -> int:
    _linkage, _candidates, summary = enrich_links_pipeline(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def issue_request_plan_rows(
    request: Mapping[str, Any], ref: IssueRef, snapshot: IssueSnapshot,
) -> list[dict[str, Any]]:
    """Describe exact next endpoint calls without claiming unknown pagination."""
    main_status_map = {
        "cache_hit": "satisfied_cache",
        "cache_miss": "needed_now",
        "cached_unavailable": "terminal_cached_unavailable",
        "cache_conflict": "blocked_cache_conflict",
    }
    rows = [
        {
            "issue_key": request["issue_key"],
            "endpoint_kind": "issue_main",
            "request_url": normalize_api_url(ref.api_url),
            "plan_status": main_status_map.get(
                snapshot.main.status, f"blocked_{snapshot.main.status}"
            ),
            "dependency": "none",
            "current_cache_status": snapshot.main.status,
            "cached_complete_pages": None,
            "pagination_beyond_next_request": "not_applicable",
        }
    ]

    def next_missing_url(result: PaginatedResult, base_url: str) -> str:
        for source in result.sources:
            if source.get("status") not in {"cache_hit", "network_hit"}:
                return normalize_api_url(clean(source.get("request_url")))
        return normalize_api_url(url_with_page(base_url, 1, PAGE_SIZE))

    issue = snapshot.issue or {}
    is_cached_main = snapshot.main.status in {"cache_hit", "network_hit"}
    is_closed = bool(is_cached_main and issue.get("closed_at"))
    comments_base = clean(issue.get("comments_url")) or f"{ref.api_url}/comments"
    endpoint_specs = (
        ("issue_comments", comments_base, snapshot.comments),
        ("issue_timeline", f"{ref.api_url}/timeline", snapshot.timeline),
    )
    for endpoint_kind, base_url, result in endpoint_specs:
        page_one = normalize_api_url(url_with_page(base_url, 1, PAGE_SIZE))
        if snapshot.main.status == "cache_miss":
            plan_status = "conditional_if_main_closed"
            dependency = "retrieve_main_then_test_closed_at"
            request_url = page_one
            pagination = "unknown_until_main_and_page_one"
        elif not is_cached_main:
            plan_status = f"blocked_main_{snapshot.main.status}"
            dependency = "usable_main_issue_body"
            request_url = page_one
            pagination = "unknown"
        elif not is_closed:
            plan_status = "not_applicable_open"
            dependency = "issue_is_open"
            request_url = page_one
            pagination = "not_applicable"
        elif result.status == "ok":
            plan_status = "satisfied_cache"
            dependency = "none"
            request_url = page_one
            pagination = "complete"
        elif result.status.startswith("incomplete_"):
            plan_status = "needed_now"
            dependency = "none"
            request_url = next_missing_url(result, base_url)
            pagination = "unknown_until_next_response"
        else:
            plan_status = f"blocked_{result.status}"
            dependency = "resolve_pagination_error"
            request_url = next_missing_url(result, base_url)
            pagination = "unknown"
        rows.append(
            {
                "issue_key": request["issue_key"],
                "endpoint_kind": endpoint_kind,
                "request_url": request_url,
                "plan_status": plan_status,
                "dependency": dependency,
                "current_cache_status": result.status,
                "cached_complete_pages": result.pages,
                "pagination_beyond_next_request": pagination,
            }
        )
    return rows


def summarize_request_plan(plan: pd.DataFrame) -> dict[str, Any]:
    needed = plan[plan["plan_status"].eq("needed_now")]
    conditional = plan[plan["plan_status"].eq("conditional_if_main_closed")]

    def endpoint_counts(frame: pd.DataFrame) -> dict[str, int]:
        return {
            str(kind): int(group["request_url"].nunique())
            for kind, group in frame.groupby("endpoint_kind", sort=True)
        }

    needed_count = int(needed["request_url"].nunique())
    conditional_count = int(conditional["request_url"].nunique())
    page_one_ceiling = int(
        pd.concat([needed["request_url"], conditional["request_url"]]).nunique()
    )
    conditional_overlap = needed_count + conditional_count - page_one_ceiling
    return {
        "stage": "06_issue_lifecycle_request_plan",
        "created_at_utc": utcnow(),
        "logical_endpoint_rows": len(plan),
        "unique_issue_keys": int(plan["issue_key"].nunique()),
        "plan_status_counts": {
            str(key): int(value)
            for key, value in plan["plan_status"].value_counts().sort_index().items()
        },
        "unique_requests_needed_now_by_endpoint": endpoint_counts(needed),
        "unique_requests_conditional_on_missing_main_being_closed_by_endpoint": endpoint_counts(
            conditional
        ),
        "unique_commit_api_requests": 0,
        "commit_request_reason": (
            "Developer experience reads complete local Git history; the issue stage does not call "
            "the GitHub commit API."
        ),
        "known_immediate_unique_request_count": needed_count,
        "conditional_unique_request_count": conditional_count,
        "conditional_urls_already_present_in_immediate_plan": conditional_overlap,
        "marginal_conditional_unique_request_count": page_one_ceiling - needed_count,
        "unique_request_count_if_every_missing_main_is_closed": page_one_ceiling,
        "additional_pagination_request_count": None,
        "additional_pagination_reason": (
            "Exact later-page counts require page-one Link headers or current response sizes; "
            "they are not inferred or fabricated from legacy envelopes."
        ),
        "bounded_batch_examples_excluding_unknown_later_pages": {
            str(limit): {
                "batches_for_known_immediate_requests": math.ceil(needed_count / limit),
                "batches_if_every_missing_main_is_closed": math.ceil(page_one_ceiling / limit),
            }
            for limit in (1000, 4000)
        },
        "invariants": {
            "request_urls_counted_uniquely": True,
            "conditional_requests_not_counted_as_immediate": True,
            "unknown_pagination_not_zero_filled": True,
            "commit_api_not_used": True,
            "network_requests_made_to_build_plan": 0,
        },
    }


def inventory_command(args: argparse.Namespace) -> int:
    validate_contract(args.contract)
    ledger = load_ledger(args.ledger)
    linkage, _candidates, link_summary = enrich_links_pipeline(args, ledger)
    requests_frame = build_issue_requests(ledger, linkage)
    cache_roots = [args.cache, *args.legacy_cache]
    index = CacheIndex(cache_roots)
    client = GitHubClient(index, args.cache, online=False)
    resolver = RepositoryResolver(args.repo_root)
    token_sources = token_source_presence()
    token_present = any(token_sources.values())
    rows: list[dict[str, Any]] = []
    request_plan_rows: list[dict[str, Any]] = []
    known_immediate_requests = 0
    potential_request_floor = 0
    for request in requests_frame.to_dict(orient="records"):
        ref = ref_from_request(request)
        snapshot = fetch_issue_snapshot(ref, client)
        request_plan_rows.extend(issue_request_plan_rows(request, ref, snapshot))
        metric = base_metric_record(snapshot)
        repo_path, repo_status = resolver.resolve(ref, request["repo_slugs_json"])
        main_missing = snapshot.main.status == "cache_miss"
        known_immediate_requests += int(main_missing)
        if snapshot.main.status in {"cache_hit", "network_hit"} and snapshot.issue is not None:
            if snapshot.issue.get("closed_at"):
                known_immediate_requests += int(snapshot.comments.status != "ok")
                known_immediate_requests += int(snapshot.timeline.status != "ok")
        # Planning floor if every currently missing main issue resolves and each
        # closed issue needs at least one comments and one timeline page.
        if main_missing:
            # One main request plus at least one comments and one timeline page
            # if the issue resolves as closed.
            potential_request_floor += 3
        elif snapshot.main.status == "cached_unavailable":
            pass
        elif snapshot.issue is not None and not snapshot.issue.get("closed_at"):
            pass
        else:
            potential_request_floor += int(snapshot.comments.status != "ok")
            potential_request_floor += int(snapshot.timeline.status != "ok")
        rows.append(
            {
                **request,
                "cache_main_status": snapshot.main.status,
                "cache_main_source_path": snapshot.main.source_path or None,
                "cache_main_body_sha256": snapshot.main.body_sha256 or None,
                "cache_main_provenance_status": snapshot.main.provenance_status or None,
                "cache_comments_status": snapshot.comments.status,
                "cache_comments_pages": snapshot.comments.pages,
                "cache_timeline_status": snapshot.timeline.status,
                "cache_timeline_pages": snapshot.timeline.pages,
                "issue_snapshot_status": snapshot.status,
                "issue_snapshot_manifest": metric["issue_snapshot_manifest"],
                "issue_body_canonical_url": snapshot.canonical_body_url or None,
                "issue_url_resolution_status": (
                    "confirmed" if snapshot.canonical_body_url == ref.canonical_url
                    else "redirected_or_transferred" if snapshot.canonical_body_url
                    else "unresolved_without_main_body"
                ),
                "issue_state": clean((snapshot.issue or {}).get("state")) or None,
                "issue_created_at_utc": metric["issue_created_at_utc"],
                "issue_closed_at_utc": metric["issue_closed_at_utc"],
                "issue_time_to_close_seconds": metric["issue_time_to_close_seconds"],
                "issue_time_to_close_days_exact": metric["issue_time_to_close_days_exact"],
                "issue_time_to_close_days": metric["issue_time_to_close_days"],
                "issue_time_to_close_status": metric["issue_time_to_close_status"],
                "issue_users_to_close": metric["issue_users_to_close"],
                "issue_users_to_close_status": metric["issue_users_to_close_status"],
                "issue_avg_developer_experience": metric["issue_avg_developer_experience"],
                "issue_avg_developer_experience_status": (
                    "not_computed_dry_run"
                    if metric["issue_avg_developer_experience_status"] == "not_computed"
                    else metric["issue_avg_developer_experience_status"]
                ),
                "repository_cache_status": repo_status,
                "repository_cache_path": rel(repo_path) if repo_path else None,
                "main_request_needed": main_missing,
                "comments_request_needed": (
                    True if snapshot.comments.status.startswith("incomplete_cache_miss")
                    else False if snapshot.comments.status in {"ok", "not_applicable_open"}
                    else None
                ),
                "timeline_request_needed": (
                    True if snapshot.timeline.status.startswith("incomplete_cache_miss")
                    else False if snapshot.timeline.status in {"ok", "not_applicable_open"}
                    else None
                ),
            }
        )
    inventory = metric_dtypes(
        pd.DataFrame(rows).sort_values("issue_key", kind="stable").reset_index(drop=True)
    )
    atomic_csv(inventory, args.output)
    request_plan = pd.DataFrame(request_plan_rows).sort_values(
        ["endpoint_kind", "request_url", "issue_key"], kind="stable"
    ).reset_index(drop=True)
    if request_plan.duplicated(["issue_key", "endpoint_kind"]).any():
        raise AssertionError("request plan duplicated an issue endpoint")
    request_plan_summary = summarize_request_plan(request_plan)
    atomic_csv(request_plan, args.request_plan)
    atomic_text(
        args.request_plan_summary,
        json.dumps(request_plan_summary, indent=2, sort_keys=True) + "\n",
    )
    link_counts = linkage["issue_link_status"].value_counts(dropna=False).to_dict()
    main_counts = inventory["cache_main_status"].value_counts(dropna=False).to_dict()
    snapshot_counts = inventory["issue_snapshot_status"].value_counts(dropna=False).to_dict()
    time_counts = inventory["issue_time_to_close_status"].value_counts(dropna=False).to_dict()
    repository_counts = inventory["repository_cache_status"].value_counts(dropna=False).to_dict()
    summary = {
        "stage": "06_issue_lifecycle_dry_run",
        "created_at_utc": utcnow(),
        "mode": "offline_inventory",
        "network_requests_made": client.budget.used,
        "ledger_rows": len(ledger),
        "row_id_unique": bool(ledger["row_id"].is_unique),
        "issue_link_status_counts": {str(k): int(v) for k, v in link_counts.items()},
        "linked_rows": int(linkage["issue_link_status"].eq("ok").sum()),
        "canonical_issue_count": len(requests_frame),
        "duplicate_linked_rows_removed_at_request_level": int(
            linkage["issue_link_status"].eq("ok").sum() - len(requests_frame)
        ),
        "cache": cache_summary(index),
        "cache_main_status_counts": {str(k): int(v) for k, v in main_counts.items()},
        "snapshot_status_counts": {str(k): int(v) for k, v in snapshot_counts.items()},
        "time_to_close_status_counts": {str(k): int(v) for k, v in time_counts.items()},
        "repository_cache_status_counts": {str(k): int(v) for k, v in repository_counts.items()},
        "token_gap": {
            "token_present": token_present,
            "token_source_presence": token_sources,
            "known_immediate_logical_endpoint_rows_missing": known_immediate_requests,
            "known_immediate_unique_request_urls_missing": request_plan_summary[
                "known_immediate_unique_request_count"
            ],
            "logical_endpoint_rows_if_all_missing_main_issues_resolve_closed": (
                potential_request_floor
            ),
            "unique_request_urls_if_all_missing_main_issues_resolve_closed": (
                request_plan_summary["unique_request_count_if_every_missing_main_is_closed"]
            ),
            "additional_pagination_requests": "unknown until page-one Link headers and body sizes are retrieved",
            "note": "No token is needed for this offline inventory; a bounded online run can resume the gaps later.",
        },
        "request_plan": request_plan_summary,
        "issue_link_enrichment": link_summary,
        "invariants": {
            "understand_used": False,
            "legacy_cache_read_only": True,
            "network_disabled": True,
            "network_requests_zero": client.budget.used == 0,
            "deduplicated_by_canonical_issue_url": bool(requests_frame["issue_key"].is_unique),
            "row_join_key": "row_id -> issue_key -> unique issue result",
            "numeric_missing_values_zero_filled": False,
        },
    }
    atomic_text(args.summary, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    manifest = {
        **summary,
        "generated_by": rel(SCRIPT),
        "generated_by_sha256": sha256_file(SCRIPT),
        "inputs": {
            "ledger": {"path": rel(args.ledger), "size": args.ledger.stat().st_size, "sha256": sha256_file(args.ledger)},
            "metric_contract": {"path": rel(args.contract), "sha256": sha256_file(args.contract)},
            "semantics": {"path": rel(args.semantics), "sha256": sha256_file(args.semantics)},
            "enriched_linkage": {"path": rel(args.linkage), "sha256": sha256_file(args.linkage)},
            "link_enrichment_manifest": {"path": rel(args.link_manifest),
                                         "sha256": sha256_file(args.link_manifest)},
        },
        "outputs": {
            "inventory": {"path": rel(args.output), "rows": len(inventory), "sha256": sha256_file(args.output)},
            "summary": {"path": rel(args.summary), "sha256": sha256_file(args.summary)},
            "request_plan": {
                "path": rel(args.request_plan), "rows": len(request_plan),
                "sha256": sha256_file(args.request_plan),
            },
            "request_plan_summary": {
                "path": rel(args.request_plan_summary),
                "sha256": sha256_file(args.request_plan_summary),
            },
        },
        "cache_parse_errors_sample": index.parse_errors[:20],
    }
    atomic_text(args.manifest, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def extract_command(args: argparse.Namespace) -> int:
    validate_contract(args.contract)
    if args.online and args.network_request_limit <= 0:
        raise SystemExit("--online requires a positive --network-request-limit")
    ledger = load_ledger(args.ledger)
    linkage, _candidates, link_summary = enrich_links_pipeline(args, ledger)
    requests_frame = build_issue_requests(ledger, linkage)
    index = CacheIndex([args.cache, *args.legacy_cache])
    tokens, token_sources = tokens_from_environment()
    client = GitHubClient(
        index, args.cache, online=args.online, network_limit=args.network_request_limit,
        tokens=tokens, timeout=args.timeout,
    )

    def snapshot_worker(request: dict[str, Any]) -> IssueSnapshot:
        return fetch_issue_snapshot(ref_from_request(request), client)

    snapshots = keyed_collect(requests_frame, snapshot_worker, args.workers)
    resolver = RepositoryResolver(args.repo_root)
    history_cache: dict[Path, RepositoryHistory] = {}
    history_initialization_failures: dict[Path, str] = {}
    metric_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    completion_rows: list[dict[str, Any]] = []
    for request in requests_frame.to_dict(orient="records"):
        key = request["issue_key"]
        snapshot = snapshots[key]
        metric = base_metric_record(snapshot)
        ref = ref_from_request(request)
        repo_path, repo_status = resolver.resolve(ref, request["repo_slugs_json"])
        repository = None
        if repo_path is not None:
            if repo_path not in history_cache:
                if repo_path in history_initialization_failures:
                    repo_status = history_initialization_failures[repo_path]
                else:
                    try:
                        history_cache[repo_path] = RepositoryHistory(repo_path, args.history_cache)
                    except Exception:
                        history_initialization_failures[repo_path] = "invalid_repository"
                        repo_status = "invalid_repository"
            repository = history_cache.get(repo_path)
        metric = add_developer_experience(metric, repository, repo_status)
        metric.update(
            {
                "issue_url_canonical": request["issue_url_canonical"],
                "issue_owner": request["issue_owner"],
                "issue_repository": request["issue_repository"],
                "issue_number": request["issue_number"],
                "issue_source_row_count": request["source_row_count"],
                "issue_repository_cache_status": repo_status,
                "issue_repository_cache_path": rel(repo_path) if repo_path else None,
                "issue_extractor_id": EXTRACTOR_ID,
                "issue_extractor_version": EXTRACTOR_VERSION,
                "issue_semantics_sha256": sha256_file(args.semantics),
                "issue_metric_status_map": canonical_json(
                    {
                        "issue_time_to_close_days": metric["issue_time_to_close_status"],
                        "issue_users_to_close": metric["issue_users_to_close_status"],
                        "issue_avg_developer_experience": metric["issue_avg_developer_experience_status"],
                    }
                ),
            }
        )
        metric_rows.append(metric)
        completion_rows.append(issue_completion_record(snapshot, metric))
        evidence_rows.append(
            {
                "issue_key": key,
                "snapshot": snapshot_provenance(snapshot),
                "participant_evidence": json.loads(metric["issue_participant_evidence_json"] or "[]"),
                "developer_experience_evidence": json.loads(
                    metric["issue_developer_experience_evidence_json"] or "{}"
                ),
            }
        )
    issue_metrics = metric_dtypes(
        pd.DataFrame(metric_rows).sort_values("issue_key", kind="stable").reset_index(drop=True)
    )
    if not issue_metrics["issue_key"].is_unique:
        raise AssertionError("extract produced duplicate issue keys")
    row_metrics = metric_dtypes(stable_row_merge(ledger, linkage, issue_metrics))
    issue_completion = pd.DataFrame(completion_rows).sort_values(
        "issue_key", kind="stable"
    ).reset_index(drop=True)
    completion = completion_summary(issue_completion, row_metrics)
    atomic_parquet(issue_metrics, args.issue_output)
    atomic_parquet(row_metrics, args.row_output)
    atomic_csv(issue_completion, args.completion_output)
    atomic_text(
        args.completion_summary,
        json.dumps(completion, indent=2, sort_keys=True) + "\n",
    )
    atomic_text(
        args.evidence,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in evidence_rows),
    )
    status_counts = {
        column: {str(k): int(v) for k, v in issue_metrics[column].value_counts(dropna=False).items()}
        for column in (
            "issue_snapshot_status", "issue_time_to_close_status", "issue_users_to_close_status",
            "issue_avg_developer_experience_status",
        )
    }
    expected_token_slots = {
        f"token-{index + 1:02d}" for index in range(len(tokens))
    }
    observed_token_slots = set(client.rate_headers_by_token)
    authorization_headers_absent = all(
        "authorization" not in record.headers
        for records in index.by_url.values() for record in records
        if record.root_rank == 0
    )
    artifact_paths = [
        args.issue_output, args.row_output, args.evidence,
        args.completion_output, args.completion_summary,
        *sorted(args.cache.glob("*.json")),
    ]
    credential_audit = credential_serialization_audit(tokens, artifact_paths)
    rate_remaining = [
        int(headers["x-ratelimit-remaining"])
        for headers in client.rate_headers_by_token.values()
        if clean(headers.get("x-ratelimit-remaining")).isdigit()
    ]
    rate_limits = sorted({
        headers["x-ratelimit-limit"]
        for headers in client.rate_headers_by_token.values()
        if clean(headers.get("x-ratelimit-limit"))
    })
    rate_resets = sorted({
        headers["x-ratelimit-reset"]
        for headers in client.rate_headers_by_token.values()
        if clean(headers.get("x-ratelimit-reset"))
    })
    network_audit = {
        "request_cap_respected": client.budget.used <= args.network_request_limit,
        "expected_token_slots": len(expected_token_slots),
        "observed_token_slots": len(observed_token_slots),
        "token_slot_labels_redacted": all(
            re.fullmatch(r"token-\d{2}|anonymous", key) is not None
            for key in observed_token_slots
        ),
        "all_credentials_observed_when_network_used": (
            not args.online or client.budget.used == 0
            or observed_token_slots == expected_token_slots
        ),
        "authorization_headers_absent_from_cache": authorization_headers_absent,
        "minimum_reported_rate_remaining": min(rate_remaining) if rate_remaining else None,
        "reported_rate_limits": rate_limits,
        "reported_rate_resets": rate_resets,
        "credential_serialization": credential_audit,
    }
    manifest = {
        "stage": "07_issue_lifecycle_extract",
        "complete": completion["complete"],
        "created_at_utc": utcnow(),
        "mode": "bounded_online" if args.online else "offline_cache_only",
        "generated_by": rel(SCRIPT),
        "generated_by_sha256": sha256_file(SCRIPT),
        "inputs": {
            "ledger": {"path": rel(args.ledger), "sha256": sha256_file(args.ledger)},
            "metric_contract": {"path": rel(args.contract), "sha256": sha256_file(args.contract)},
            "semantics": {"path": rel(args.semantics), "sha256": sha256_file(args.semantics)},
            "enriched_linkage": {"path": rel(args.linkage), "sha256": sha256_file(args.linkage)},
            "link_enrichment_manifest": {
                "path": rel(args.link_manifest), "sha256": sha256_file(args.link_manifest)
            },
        },
        "cache": cache_summary(index),
        "issue_link_enrichment": link_summary,
        "token_source_presence": token_sources,
        "network": {
            "enabled": args.online,
            "request_limit": args.network_request_limit,
            "requests_made": client.budget.used,
            "halt_reason": client.halt_reason or None,
            "credential_count": len(tokens),
            "credentials_retired": len(client.disabled_token_indices),
            "last_rate_headers": client.last_rate_headers,
            "rate_headers_by_token": client.rate_headers_by_token,
            "audit": network_audit,
        },
        "counts": {
            "ledger_rows": len(ledger), "canonical_issues": len(issue_metrics),
            "row_output_rows": len(row_metrics), "status_counts": status_counts,
        },
        "outputs": {
            "issue_metrics": {"path": rel(args.issue_output), "sha256": sha256_file(args.issue_output)},
            "row_metrics": {"path": rel(args.row_output), "sha256": sha256_file(args.row_output)},
            "evidence": {"path": rel(args.evidence), "sha256": sha256_file(args.evidence)},
            "completion_audit": {
                "path": rel(args.completion_output), "rows": len(issue_completion),
                "sha256": sha256_file(args.completion_output),
            },
            "completion_summary": {
                "path": rel(args.completion_summary),
                "sha256": sha256_file(args.completion_summary),
            },
        },
        "invariants": {
            "understand_used": False,
            "legacy_cache_read_only": True,
            "issue_key_unique": bool(issue_metrics["issue_key"].is_unique),
            "row_id_unique": bool(row_metrics["row_id"].is_unique),
            "row_order_preserved": row_metrics["row_id"].tolist() == ledger["row_id"].astype(str).tolist(),
            "row_count_preserved": len(row_metrics) == len(ledger),
            "numeric_missing_values_zero_filled": False,
            "completion_gate": completion,
        },
    }
    manifest_without_secrets = canonical_json(manifest)
    manifest_credential_values_absent = not any(
        token and token in manifest_without_secrets for token in tokens
    )
    manifest["invariants"][
        "manifest_credential_values_absent"
    ] = manifest_credential_values_absent
    if not manifest_credential_values_absent or not credential_audit["credential_values_absent"]:
        raise AssertionError("credential value detected in issue-lifecycle artifact")
    atomic_text(args.manifest, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["counts"], indent=2, sort_keys=True))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = result.add_subparsers(dest="command", required=True)

    def common(command: argparse.ArgumentParser) -> None:
        command.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
        command.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
        command.add_argument("--semantics", type=Path, default=DEFAULT_SEMANTICS)
        command.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
        command.add_argument(
            "--legacy-cache", type=Path, action="append", default=[DEFAULT_LEGACY_CACHE],
            help="read-only legacy response cache; repeat for additional roots",
        )
        command.add_argument("--repo-root", type=Path, default=DEFAULT_REPOSITORIES)
        command.add_argument("--history-cache", type=Path, default=DEFAULT_HISTORY_CACHE)

    def link_options(command: argparse.ArgumentParser, *, include_ledger: bool = False) -> None:
        if include_ledger:
            command.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
        command.add_argument("--link-config", type=Path, default=DEFAULT_LINK_CONFIG)
        command.add_argument("--commit-evidence", type=Path, default=DEFAULT_COMMIT_EVIDENCE)
        command.add_argument("--evidence-corpus", type=Path, default=DEFAULT_EVIDENCE_CORPUS)
        command.add_argument("--link-candidates", type=Path, default=DEFAULT_LINK_CANDIDATES)
        command.add_argument("--linkage", type=Path, default=DEFAULT_LINKAGE)
        command.add_argument("--link-conflicts", type=Path, default=DEFAULT_LINK_CONFLICTS)
        command.add_argument("--link-unmatched", type=Path, default=DEFAULT_LINK_UNMATCHED)
        command.add_argument("--link-summary", type=Path, default=DEFAULT_LINK_SUMMARY)
        command.add_argument("--link-manifest", type=Path, default=DEFAULT_LINK_MANIFEST)

    links = subparsers.add_parser(
        "enrich-links", help="build the provenance-rich row-to-issue link layer"
    )
    link_options(links, include_ledger=True)
    links.set_defaults(func=enrich_links_command)

    inventory = subparsers.add_parser("inventory", help="offline cache/coverage inventory")
    common(inventory)
    link_options(inventory)
    inventory.add_argument(
        "--output", type=Path,
        default=EXPERIMENT / "results/coverage/issue_lifecycle_dry_run.csv",
    )
    inventory.add_argument(
        "--summary", type=Path,
        default=EXPERIMENT / "results/coverage/issue_lifecycle_dry_run_summary.json",
    )
    inventory.add_argument(
        "--request-plan", type=Path, default=DEFAULT_REQUEST_PLAN,
    )
    inventory.add_argument(
        "--request-plan-summary", type=Path, default=DEFAULT_REQUEST_PLAN_SUMMARY,
    )
    inventory.add_argument(
        "--manifest", type=Path,
        default=EXPERIMENT / "manifests/06_issue_lifecycle_dry_run.json",
    )
    inventory.set_defaults(func=inventory_command)

    extract = subparsers.add_parser("extract", help="calculate metrics from cache; online is opt-in")
    common(extract)
    link_options(extract)
    extract.add_argument("--workers", type=int, default=4)
    extract.add_argument("--timeout", type=float, default=30.0)
    extract.add_argument("--online", action="store_true")
    extract.add_argument(
        "--network-request-limit", type=int, default=0,
        help="hard process-wide request cap; required and positive with --online",
    )
    extract.add_argument(
        "--issue-output", type=Path,
        default=EXPERIMENT / "data/interim/issue_lifecycle_metrics.parquet",
    )
    extract.add_argument(
        "--row-output", type=Path,
        default=EXPERIMENT / "data/processed/issue_lifecycle_metrics_by_row.parquet",
    )
    extract.add_argument(
        "--evidence", type=Path,
        default=EXPERIMENT / "data/interim/issue_lifecycle_evidence.jsonl",
    )
    extract.add_argument(
        "--manifest", type=Path,
        default=EXPERIMENT / "manifests/07_issue_lifecycle_extract.json",
    )
    extract.add_argument(
        "--completion-output", type=Path, default=DEFAULT_COMPLETION_AUDIT,
    )
    extract.add_argument(
        "--completion-summary", type=Path, default=DEFAULT_COMPLETION_SUMMARY,
    )
    extract.set_defaults(func=extract_command)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if hasattr(args, "workers") and args.workers <= 0:
        raise SystemExit("--workers must be positive")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
