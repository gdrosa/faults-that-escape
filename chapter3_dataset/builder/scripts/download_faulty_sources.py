#!/usr/bin/env python3
"""Resumably cache faulty source files for every deduplicated request.

The downloader uses immutable GitHub commit expressions and stores the raw
bytes under a request-derived key.  Completion events are append-only; the
compact Parquet status is rebuilt deterministically and verifies every cached
file hash.  A previously downloaded source cache may seed this cache, but old
metric values are never consumed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote, urlparse

import pandas as pd
import requests


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
DEFAULT_INPUT = EXPERIMENT / "data/interim/source_file_requests.parquet"
DEFAULT_CACHE = EXPERIMENT / "cache/source_files"
DEFAULT_EVENTS = EXPERIMENT / "data/interim/source_download_events.jsonl"
DEFAULT_STATUS = EXPERIMENT / "data/interim/source_download_status.parquet"
LEGACY_STATUS = ROOT / "material/experiments/residual_characterization_prediction/data/interim/source_download_status.parquet"
LEGACY_EXPERIMENT = ROOT / "material/experiments/residual_characterization_prediction"
THREAD_LOCAL = threading.local()
SUCCESS = {
    "downloaded",
    "reused_verified_cache",
    "cached_verified",
    "repository_blob_written",
    "repository_verified_existing_cache",
    "repository_resolution_error_preserved_cache",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_repo(value: str) -> str:
    parsed = urlparse(str(value))
    parts = [part for part in parsed.path.split("/") if part]
    if parsed.hostname not in {"github.com", "www.github.com"} or len(parts) < 2:
        raise ValueError(f"not a GitHub repository URL: {value}")
    return f"https://github.com/{parts[0].lower()}/{parts[1].removesuffix('.git').lower()}"


def raw_url(repo_url: str, revision: str, source_path: str) -> str:
    parsed = urlparse(repo_url)
    parts = [part for part in parsed.path.split("/") if part]
    owner, repo = parts[0], parts[1].removesuffix(".git")
    encoded_revision = quote(revision, safe="")
    encoded_path = "/".join(quote(part, safe="") for part in source_path.lstrip("/").split("/"))
    return f"https://raw.githubusercontent.com/{owner}/{repo}/{encoded_revision}/{encoded_path}"


def candidate_urls(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    primary = raw_url(record["repo_url"], record["faulty_revision"], record["path"])
    urls = [("github_raw", primary, "raw")]
    if record["repo_slug"].lower() == "bminor/binutils-gdb":
        revision = quote(record["faulty_revision"], safe="")
        path = quote(record["path"].lstrip("/"), safe="/")
        urls.extend(
            [
                ("sourceware_gitweb",
                 f"https://sourceware.org/git/?p=binutils-gdb.git;a=blob_plain;f={path};hb={revision}",
                 "raw"),
                ("gnu_gitiles",
                 f"https://gnu.googlesource.com/binutils-gdb/+/{revision}/{path}?format=TEXT",
                 "base64"),
            ]
        )
    return urls


def session() -> requests.Session:
    if not hasattr(THREAD_LOCAL, "value"):
        value = requests.Session()
        value.headers.update({"User-Agent": "residual-fault-full-population-metrics/1.0"})
        adapter = requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=0)
        value.mount("https://", adapter)
        THREAD_LOCAL.value = value
    return THREAD_LOCAL.value


def cache_path(cache_root: Path, record: dict[str, Any]) -> Path:
    key = record["source_request_id"]
    return cache_root / record["language"] / key[:2] / f"{key}.src"


def event_for_cache(record: dict[str, Any], path: Path, status: str, endpoint: str) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        **record,
        "status": status,
        "http_status": 200,
        "bytes": len(payload),
        "sha256": sha256_bytes(payload),
        "cache_path": str(path.relative_to(EXPERIMENT)),
        "request_url": raw_url(record["repo_url"], record["faulty_revision"], record["path"]),
        "source_endpoint": endpoint,
        "attempts": 0,
        "etag": "",
        "last_modified": "",
        "retrieved_at_utc": utcnow(),
        "error": "",
    }


def download_one(record: dict[str, Any], cache_root: Path, retries: int, timeout: float) -> dict[str, Any]:
    destination = cache_path(cache_root, record)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size:
        return event_for_cache(record, destination, "cached_verified", "authoritative_cache")

    last_error = ""
    last_status = 0
    last_url = ""
    attempts = 0
    for endpoint, url, encoding in candidate_urls(record):
        last_url = url
        for attempt in range(1, retries + 1):
            attempts += 1
            try:
                response = session().get(url, timeout=timeout)
                last_status = int(response.status_code)
                if response.status_code == 200 and response.content:
                    try:
                        payload = base64.b64decode(response.content, validate=True) if encoding == "base64" else response.content
                    except ValueError as exc:
                        last_error = f"invalid base64 response: {exc}"
                        break
                    temporary = destination.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                    temporary.write_bytes(payload)
                    temporary.replace(destination)
                    return {
                        **record,
                        "status": "downloaded", "http_status": 200, "bytes": len(payload),
                        "sha256": sha256_bytes(payload),
                        "cache_path": str(destination.relative_to(EXPERIMENT)),
                        "request_url": url, "source_endpoint": endpoint, "attempts": attempts,
                        "etag": response.headers.get("ETag", ""),
                        "last_modified": response.headers.get("Last-Modified", ""),
                        "retrieved_at_utc": utcnow(), "error": "",
                    }
                last_error = f"HTTP {response.status_code}"
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After", "")
                    try:
                        delay = min(120.0, max(5.0, float(retry_after)))
                    except ValueError:
                        delay = min(120.0, 10.0 * attempt)
                    time.sleep(delay + random.random())
                    continue
                if response.status_code in {400, 401, 403, 404, 410, 422}:
                    break
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(min(10.0, 2 ** (attempt - 1) + random.random()))
    return {
        **record,
        "status": "failed", "http_status": last_status, "bytes": 0, "sha256": "",
        "cache_path": "", "request_url": last_url, "source_endpoint": "",
        "attempts": attempts, "etag": "", "last_modified": "",
        "retrieved_at_utc": utcnow(), "error": last_error,
    }


def load_events(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return latest
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid event JSON at {path}:{line_number}: {exc}") from exc
            key = str(event["source_request_id"])
            if event.get("status") in SUCCESS or key not in latest or latest[key].get("status") not in SUCCESS:
                latest[key] = event
    return latest


def validate_success(event: dict[str, Any]) -> bool:
    if event.get("status") not in SUCCESS or not event.get("cache_path"):
        return False
    path = EXPERIMENT / str(event["cache_path"])
    return path.is_file() and path.stat().st_size == int(event.get("bytes", -1)) and sha256_file(path) == event.get("sha256")


def load_legacy_cache() -> dict[tuple[str, str, str], dict[str, Any]]:
    if not LEGACY_STATUS.is_file():
        return {}
    frame = pd.read_parquet(LEGACY_STATUS).fillna("")
    frame = frame[frame.status.isin(["downloaded", "cached"])]
    lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in frame.to_dict(orient="records"):
        try:
            repo = canonical_repo(row["repo"])
        except ValueError:
            continue
        key = (repo, str(row.get("fixing_commit", "")).lower(), str(row.get("path", "")).lstrip("/"))
        source = LEGACY_EXPERIMENT / str(row.get("cache_path", ""))
        if not source.is_file() or not source.stat().st_size:
            continue
        expected = str(row.get("sha256", ""))
        if expected and sha256_file(source) != expected:
            continue
        lookup.setdefault(key, {**row, "absolute_cache_path": str(source)})
    return lookup


def append_events(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def compact_status(requests: pd.DataFrame, events: dict[str, dict[str, Any]], path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in requests.to_dict(orient="records"):
        event = events.get(record["source_request_id"])
        if event is None:
            rows.append({**record, "status": "pending", "http_status": 0, "bytes": 0,
                         "sha256": "", "cache_path": "", "request_url": "", "source_endpoint": "",
                         "attempts": 0, "etag": "", "last_modified": "", "retrieved_at_utc": "",
                         "error": ""})
        else:
            rows.append(event)
    frame = pd.DataFrame(rows).sort_values("source_request_id", kind="stable")
    temporary = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)
    return frame


def batches(records: list[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    for start in range(0, len(records), size):
        yield records[start : start + size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=2_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-legacy-seed", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    requests_frame = pd.read_parquet(args.input).fillna("")
    requests_frame = requests_frame.drop_duplicates("source_request_id", keep="first")
    if args.limit is not None:
        requests_frame = requests_frame.head(args.limit)
    existing = load_events(args.events)
    invalid_existing = [key for key, event in existing.items() if event.get("status") in SUCCESS and not validate_success(event)]
    for key in invalid_existing:
        existing.pop(key, None)

    legacy = {} if args.no_legacy_seed else load_legacy_cache()
    seeded: list[dict[str, Any]] = []
    for record in requests_frame.to_dict(orient="records"):
        key = record["source_request_id"]
        if key in existing and validate_success(existing[key]):
            continue
        legacy_key = (canonical_repo(record["repo_url"]), str(record["fixing_commit_sha"]).lower(), str(record["path"]).lstrip("/"))
        old = legacy.get(legacy_key)
        if not old:
            continue
        source = Path(old["absolute_cache_path"])
        destination = cache_path(args.cache_dir, record)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(f".{os.getpid()}.tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
        event = event_for_cache(record, destination, "reused_verified_cache", "legacy_raw_github_cache")
        event["legacy_source_sha256"] = old.get("sha256", "")
        seeded.append(event)
        existing[key] = event
    if seeded:
        append_events(args.events, seeded)
        print(f"seeded {len(seeded)} verified raw source files", flush=True)

    pending = []
    for record in requests_frame.to_dict(orient="records"):
        event = existing.get(record["source_request_id"])
        if event and event.get("status") in SUCCESS and validate_success(event):
            continue
        if event and event.get("status") == "failed" and not args.retry_failed:
            continue
        pending.append(record)
    # The request table is grouped by repository for deterministic reporting.
    # Hash-order the work queue so one host/repository is not hit by an entire
    # concurrent batch (large repositories otherwise respond with HTTP 429).
    pending.sort(key=lambda record: record["source_request_id"])

    completed_count = 0
    for batch in batches(pending, args.batch_size):
        completed: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download_one, record, args.cache_dir, args.retries, args.timeout): record
                       for record in batch}
            for future in as_completed(futures):
                record = futures[future]
                try:
                    event = future.result()
                except Exception as exc:
                    event = {**record, "status": "failed", "http_status": 0, "bytes": 0,
                             "sha256": "", "cache_path": "", "request_url": "", "source_endpoint": "",
                             "attempts": 0, "etag": "", "last_modified": "", "retrieved_at_utc": utcnow(),
                             "error": f"{type(exc).__name__}: {exc}"}
                completed.append(event)
        append_events(args.events, completed)
        for event in completed:
            existing[event["source_request_id"]] = event
        completed_count += len(completed)
        counts = pd.Series([event["status"] for event in existing.values()]).value_counts().to_dict()
        compact_status(requests_frame, existing, args.status)
        print(f"[{completed_count}/{len(pending)} new] {counts}", flush=True)

    status = compact_status(requests_frame, existing, args.status)
    verified = 0
    for event in status[status.status.isin(SUCCESS)].to_dict(orient="records"):
        if not validate_success(event):
            raise AssertionError(f"published success fails cache validation: {event['source_request_id']}")
        verified += 1

    manifest = {
        "stage": "03_download_faulty_sources",
        "created_at_utc": utcnow(),
        "generated_by": str(SCRIPT.relative_to(ROOT)),
        "generated_by_sha256": sha256_file(SCRIPT),
        "parameters": {"workers": args.workers, "retries": args.retries, "timeout_seconds": args.timeout,
                       "batch_size": args.batch_size, "limit": args.limit, "retry_failed": args.retry_failed,
                       "legacy_seed_enabled": not args.no_legacy_seed},
        "inputs": {"requests": {"path": str(args.input), "sha256": sha256_file(args.input),
                                  "rows": len(requests_frame)}},
        "outputs": {
            "events": {"path": str(args.events), "sha256": sha256_file(args.events)},
            "status": {"path": str(args.status), "sha256": sha256_file(args.status), "rows": len(status)},
            "cache_root": str(args.cache_dir),
        },
        "status_counts": {str(key): int(value) for key, value in status.status.value_counts().sort_index().items()},
        "verified_success_files": verified,
        "invalid_prior_success_events_discarded": len(invalid_existing),
        "seeded_from_verified_raw_cache": len(seeded),
        "complete": verified == len(status),
    }
    manifest_path = EXPERIMENT / "manifests/03_download_faulty_sources.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
