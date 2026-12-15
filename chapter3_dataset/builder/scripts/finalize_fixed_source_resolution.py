#!/usr/bin/env python3
"""Fail-closed finalization for the repository-backed fixed-source ledger.

This utility does not resolve, fetch, or write source blobs and never invokes
Understand.  It validates the append-only event log, compact status, request
key space, and every claimed cache payload before atomically refreshing the
full-population manifest after a targeted resolver supplement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_REQUESTS = EXPERIMENT / "data/interim/fixed_source_file_requests.parquet"
DEFAULT_EVENTS = EXPERIMENT / "data/interim/fixed_source_download_events.jsonl"
DEFAULT_STATUS = EXPERIMENT / "data/interim/fixed_source_download_status.parquet"
DEFAULT_SOURCE_CACHE = EXPERIMENT / "cache/fixed_source_files"
DEFAULT_MANIFEST = EXPERIMENT / "manifests/05_fixed_repository_source_resolution.json"
DEFAULT_SUPPLEMENT = (
    EXPERIMENT / "manifests/05_fixed_repository_source_resolution_targeted_django_retry.json"
)
DEFAULT_VALIDATION = (
    EXPERIMENT / "results/validation/fixed_source_resolution_final_validation.json"
)
DEFAULT_RESOLVER = EXPERIMENT / "scripts/resolve_sources_from_repositories.py"

SUCCESS_STATUSES = {
    "downloaded", "reused_verified_cache", "cached_verified",
    "repository_blob_written", "repository_verified_existing_cache",
    "repository_resolution_error_preserved_cache",
}
STATUS_EVENT_FIELDS = (
    "status", "terminal", "retryable", "bytes", "sha256", "cache_path",
    "resolved_revision", "resolved_path", "path_resolution", "blob_oid",
    "error_code", "error", "prior_status",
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
    return "" if text.lower() in {"nan", "none", "null", "<na>"} else text


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_or_absolute(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(EXPERIMENT))
    except ValueError:
        return str(resolved)


def cache_path(value: Any) -> Path:
    path = Path(clean(value))
    return path if path.is_absolute() else EXPERIMENT / path


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(dict(value), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def normalize_field(field: str, value: Any) -> Any:
    if field in {"terminal", "retryable"}:
        return bool(value)
    if field == "bytes":
        return int(value or 0)
    return clean(value)


def load_events(path: Path) -> tuple[int, dict[str, dict[str, Any]], dict[str, set[tuple[Any, ...]]]]:
    latest: dict[str, dict[str, Any]] = {}
    success_signatures: dict[str, set[tuple[Any, ...]]] = {}
    line_count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_count, line in enumerate(handle, start=1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid event JSON at {path}:{line_count}: {exc}") from exc
            request_id = clean(event.get("source_request_id"))
            if not request_id:
                raise ValueError(f"event {line_count} has no source_request_id")
            latest[request_id] = event
            if clean(event.get("status")) in SUCCESS_STATUSES:
                signature = tuple(normalize_field(field, event.get(field)) for field in STATUS_EVENT_FIELDS)
                success_signatures.setdefault(request_id, set()).add(signature)
    return line_count, latest, success_signatures


def verify_cache(record: Mapping[str, Any]) -> tuple[str, int, str | None]:
    request_id = clean(record.get("source_request_id"))
    path = cache_path(record.get("cache_path"))
    if not path.is_file():
        return request_id, 0, f"cache path is not a file: {path}"
    expected_size = int(record.get("bytes") or 0)
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        return request_id, actual_size, f"size {actual_size} != expected {expected_size}: {path}"
    digest = sha256_file(path)
    expected_digest = clean(record.get("sha256"))
    if not expected_digest or digest != expected_digest:
        return request_id, actual_size, f"sha256 {digest} != expected {expected_digest}: {path}"
    return request_id, actual_size, None


def sorted_counts(values: Iterable[Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        key = clean(value)
        result[key] = result.get(key, 0) + 1
    return dict(sorted(result.items()))


def finalize(args: argparse.Namespace) -> dict[str, Any]:
    requests = pd.read_parquet(args.requests).fillna("")
    status = pd.read_parquet(args.status).fillna("")
    for name, frame in (("requests", requests), ("status", status)):
        if "source_request_id" not in frame:
            raise ValueError(f"{name} lacks source_request_id")
        if frame.source_request_id.astype(str).duplicated().any():
            raise ValueError(f"{name} has duplicate source_request_id values")
    request_ids = set(requests.source_request_id.astype(str))
    status_ids = set(status.source_request_id.astype(str))
    if request_ids != status_ids:
        raise ValueError(
            f"request/status key mismatch: missing={len(request_ids - status_ids)}, "
            f"extra={len(status_ids - request_ids)}"
        )

    event_lines, latest, success_signatures = load_events(args.events)
    event_ids = set(latest)
    if event_ids != request_ids:
        raise ValueError(
            f"request/event key mismatch: missing={len(request_ids - event_ids)}, "
            f"extra={len(event_ids - request_ids)}"
        )

    status_records = status.to_dict(orient="records")
    successes = [record for record in status_records if clean(record.get("status")) in SUCCESS_STATUSES]
    failures = [record for record in status_records if clean(record.get("status")) not in SUCCESS_STATUSES]
    evidence_errors: list[str] = []
    for record in successes:
        request_id = clean(record.get("source_request_id"))
        signature = tuple(normalize_field(field, record.get(field)) for field in STATUS_EVENT_FIELDS)
        if signature not in success_signatures.get(request_id, set()):
            evidence_errors.append(f"success status lacks a byte-identical success event: {request_id}")
    for record in failures:
        request_id = clean(record.get("source_request_id"))
        event = latest[request_id]
        for field in STATUS_EVENT_FIELDS:
            if normalize_field(field, record.get(field)) != normalize_field(field, event.get(field)):
                evidence_errors.append(f"latest failure event differs for {request_id}.{field}")
                break
    if evidence_errors:
        raise ValueError("status/event evidence mismatch: " + "; ".join(evidence_errors[:20]))

    incomplete = [
        clean(record.get("source_request_id")) for record in status_records
        if clean(record.get("status")) not in SUCCESS_STATUSES and not bool(record.get("terminal"))
    ]
    contradictory = [
        clean(record.get("source_request_id")) for record in status_records
        if bool(record.get("terminal")) and bool(record.get("retryable"))
    ]
    if incomplete or contradictory:
        raise ValueError(
            f"nonterminal failures={len(incomplete)}, terminal+retryable={len(contradictory)}"
        )

    with ThreadPoolExecutor(max_workers=args.hash_workers) as executor:
        cache_results = list(executor.map(verify_cache, successes, chunksize=128))
    cache_errors = [error for _request_id, _size, error in cache_results if error]
    if cache_errors:
        raise ValueError("cache validation failed: " + "; ".join(cache_errors[:20]))
    cache_bytes = sum(size for _request_id, size, _error in cache_results)
    cache_paths = [clean(record.get("cache_path")) for record in successes]
    if len(set(cache_paths)) != len(cache_paths):
        raise ValueError("successful requests do not have unique content-addressed cache paths")

    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    supplement = json.loads(args.supplement_manifest.read_text(encoding="utf-8"))
    status_counts = sorted_counts(record.get("status") for record in status_records)
    terminal_complete = len(successes) + sum(bool(record.get("terminal")) for record in failures)
    if terminal_complete != len(status):
        raise ValueError("terminal completion does not cover the full status table")
    now = datetime.now(timezone.utc).isoformat()
    manifest = dict(base)
    manifest.update(
        {
            "created_at_utc": now,
            "generated_by": relative_or_absolute(args.resolver_script),
            "generated_by_sha256": sha256_file(args.resolver_script),
            "inputs": {
                **dict(base.get("inputs", {})),
                "requests": {
                    "path": relative_or_absolute(args.requests), "rows": len(requests),
                    "sha256": sha256_file(args.requests),
                },
            },
            "outputs": {
                "events": {
                    "path": relative_or_absolute(args.events),
                    "rows": event_lines, "unique_source_request_ids": len(event_ids),
                    "sha256": sha256_file(args.events),
                },
                "status": {
                    "path": relative_or_absolute(args.status), "rows": len(status),
                    "sha256": sha256_file(args.status),
                },
                "source_cache": relative_or_absolute(args.source_cache),
            },
            "selected_requests": len(requests),
            "selected_repositories": int(requests.repo_slug.astype(str).nunique()),
            "verified_success_files": len(successes),
            "terminal_complete_requests": terminal_complete,
            "retryable_unresolved_requests": 0,
            "status_counts": status_counts,
            "complete": True,
            "all_sources_retrieved": len(successes) == len(status),
            "targeted_supplements": [
                {
                    "manifest_path": relative_or_absolute(args.supplement_manifest),
                    "manifest_sha256": sha256_file(args.supplement_manifest),
                    "resolver_script_sha256": clean(supplement.get("generated_by_sha256")),
                    "parameters": supplement.get("parameters", {}),
                    "selected_requests": int(supplement.get("selected_requests", 0)),
                    "terminal_complete_requests_after_supplement": int(
                        supplement.get("terminal_complete_requests", 0)
                    ),
                    "status_counts_after_supplement": supplement.get("status_counts", {}),
                }
            ],
            "finalized_by": {
                "path": relative_or_absolute(SCRIPT), "sha256": sha256_file(SCRIPT),
                "method": "read-only fail-closed ledger/cache validation plus atomic manifest replace",
            },
            "invariants": {
                **dict(base.get("invariants", {})),
                "request_status_event_id_sets_equal": True,
                "successful_statuses_have_matching_events": True,
                "failure_statuses_match_latest_events": True,
                "all_non_successes_explicitly_terminal": True,
                "successful_cache_paths_unique": True,
                "all_success_cache_bytes_rehashed": True,
            },
        }
    )
    atomic_json(args.manifest, manifest)

    validation = {
        "schema_version": "1.0.0",
        "created_at_utc": now,
        "complete": True,
        "requests": {"path": relative_or_absolute(args.requests), "rows": len(requests),
                     "unique_ids": len(request_ids), "sha256": sha256_file(args.requests)},
        "events": {"path": relative_or_absolute(args.events), "rows": event_lines,
                   "unique_ids": len(event_ids), "duplicate_attempt_events": event_lines - len(event_ids),
                   "sha256": sha256_file(args.events)},
        "status": {"path": relative_or_absolute(args.status), "rows": len(status),
                   "unique_ids": len(status_ids), "sha256": sha256_file(args.status),
                   "status_counts": status_counts},
        "cache": {"root": relative_or_absolute(args.source_cache),
                  "verified_files": len(successes), "verified_bytes": cache_bytes,
                  "missing_files": 0, "size_mismatches": 0, "sha256_mismatches": 0,
                  "unique_paths": len(set(cache_paths))},
        "completion": {"successful": len(successes), "terminal_failures": len(failures),
                       "retryable_unresolved": 0, "terminal_complete": terminal_complete},
        "canonical_manifest": {"path": relative_or_absolute(args.manifest),
                               "sha256": sha256_file(args.manifest)},
        "resolver_script": {"path": relative_or_absolute(args.resolver_script),
                            "sha256": sha256_file(args.resolver_script)},
        "supplement_manifest": {"path": relative_or_absolute(args.supplement_manifest),
                                "sha256": sha256_file(args.supplement_manifest)},
        "invariants": {
            "request_status_id_sets_equal": True,
            "request_event_id_sets_equal": True,
            "status_event_evidence_equal": True,
            "cache_size_sha256_equal": True,
            "no_retryable_unresolved": True,
            "understand_used": False,
        },
    }
    atomic_json(args.validation_output, validation)
    return validation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--source-cache", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--base-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--supplement-manifest", type=Path, default=DEFAULT_SUPPLEMENT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--validation-output", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--resolver-script", type=Path, default=DEFAULT_RESOLVER)
    parser.add_argument("--hash-workers", type=int, default=8)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.hash_workers < 1:
        raise SystemExit("--hash-workers must be positive")
    validation = finalize(args)
    print(json.dumps(validation["completion"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
