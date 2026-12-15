#!/usr/bin/env python3
"""Inventory and optionally materialize exact-revision language source blobs.

The targeted project index can prove complete static discovery only when every
language-relevant blob in every requested revision is locally readable.  This
stage enumerates those Git tree blobs, deduplicates missing object IDs per
repository, optionally fetches them from a configured promisor remote in
bounded batches, and emits a machine-verifiable coverage manifest.

Inventory is the default. Network mutation requires ``--fetch-missing`` and a
full population run additionally requires ``--full-pass`` plus the canonical
request table and its repository-partition manifest.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from custom_static_metrics import EXPERIMENT, canonical_language, clean, sha256_bytes, sha256_file
from project_source_index import (
    TREE_CACHE_VERSION,
    group_requests,
    load_repository_status,
    locally_available_tree_blobs,
    resolve_revision,
    tree_cache_path,
    tree_entries,
    read_gzip_json,
    atomic_gzip_json, split_project_request_prerequisites,
    validate_canonical_project_requests, canonical_terminal_status,
)
from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    acquire_repository_access,
    hold_project_pipeline_guards,
)


SCRIPT = Path(__file__).resolve()
PROJECT_ENGINE = SCRIPT.with_name("project_source_index.py")
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
DEFAULT_REPOSITORY_STATUS = EXPERIMENT / "data/interim/repository_materialization_status.parquet"
DEFAULT_CACHE = EXPERIMENT / "cache/project_index"
SHARD_RE = re.compile(r"shard-(\d+)-of-(\d+)\.parquet$")


def atomic_json(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp.parquet", dir=path.parent,
    )
    os.close(fd)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def request_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.resolve().glob("shard-*-of-*.parquet"))
    if not paths:
        raise ValueError(f"no request shards in {directory}")
    parsed = []
    for path in paths:
        match = SHARD_RE.fullmatch(path.name)
        if match:
            parsed.append((int(match.group(1)), int(match.group(2)), path))
    totals = {total for _, total, _ in parsed}
    if len(parsed) != len(paths) or len(totals) != 1:
        raise ValueError("request shard names are invalid or have mixed totals")
    total = next(iter(totals))
    if sorted(index for index, _, _ in parsed) != list(range(total)):
        raise ValueError(f"request shard set is incomplete: {len(parsed)}/{total}")
    return [path.resolve() for _, _, path in sorted(parsed)]


def validate_partition_contract(
    *, canonical_requests: Path, partition_manifest: Path,
    request_dir: Path, source_side: str,
) -> dict[str, Any]:
    errors: list[str] = []
    manifest = json.loads(partition_manifest.read_text(encoding="utf-8"))
    paths = request_paths(request_dir)
    canonical = pd.read_parquet(
        canonical_requests,
        columns=["row_id", "source_side", "extraction_request_id", "repo_slug"],
    ).fillna("")
    if set(canonical.source_side.astype(str).unique()) - {source_side}:
        errors.append("canonical request side mismatch")
    if canonical.duplicated(["row_id", "source_side"]).any():
        errors.append("canonical requests duplicate row_id/source_side")
    if canonical.duplicated(["extraction_request_id", "source_side"]).any():
        errors.append("canonical requests duplicate extraction request/side")
    if manifest.get("engine") != "partition_project_requests" or manifest.get("complete") is not True:
        errors.append("partition manifest is not complete partition_project_requests output")
    if manifest.get("source_side") != source_side:
        errors.append("partition manifest side mismatch")
    if manifest.get("input", {}).get("sha256") != sha256_file(canonical_requests):
        errors.append("partition input hash differs from canonical requests")
    if int(manifest.get("request_rows", -1)) != len(canonical):
        errors.append("partition request row count mismatch")
    expected = {Path(item["path"]).resolve(): item for item in manifest.get("shards", [])}
    if set(expected) != set(paths):
        errors.append("partition shard paths differ from request directory")
    rows = 0
    for path in paths:
        item = expected.get(path, {})
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"partition shard hash mismatch: {path.name}")
        count = len(pd.read_parquet(path, columns=["row_id"]))
        rows += count
        if count != int(item.get("rows", -1)):
            errors.append(f"partition shard row mismatch: {path.name}")
    if rows != len(canonical):
        errors.append("partition rows differ from canonical request rows")
    if int(manifest.get("split_repository_count", -1)) != 0:
        errors.append("partition manifest split repositories")
    return {
        "valid": not errors, "errors": errors,
        "canonical_project_requests": {
            "path": str(canonical_requests), "sha256": sha256_file(canonical_requests),
        },
        "partition_manifest": {
            "path": str(partition_manifest), "sha256": sha256_file(partition_manifest),
        },
        "request_rows": len(canonical), "partition_rows": rows,
        "request_shard_count": len(paths),
    }


def load_tree(
    repo_path: Path, repo_slug: str, requested_revision: str,
    language: str, cache: Path,
) -> tuple[str, str, list[dict[str, str]], bool]:
    resolved, status = resolve_revision(repo_path, requested_revision, False)
    if status != "ok":
        return "", status, [], False
    cache_path = tree_cache_path(cache, repo_slug, resolved, language)
    cache_hit = False
    entries: list[dict[str, str]] = []
    if cache_path.is_file():
        value = read_gzip_json(cache_path)
        if (
            value.get("engine_version") == TREE_CACHE_VERSION
            and value.get("repo_slug") == repo_slug
            and value.get("revision") == resolved
            and value.get("language") == language
        ):
            entries = list(value.get("entries", []))
            cache_hit = True
    if not cache_hit:
        entries, status = tree_entries(repo_path, resolved, language, False)
        if status != "ok":
            return resolved, status, [], False
        atomic_gzip_json(cache_path, {
            "schema_version": 1, "engine_version": TREE_CACHE_VERSION,
            "repo_slug": repo_slug, "revision": resolved,
            "language": language, "entries": entries,
        })
    return resolved, "ok", entries, cache_hit


def inventory_group(
    key: tuple[str, str, str, str], cache: Path,
) -> tuple[dict[str, Any], set[str]]:
    repo_slug, requested_revision, language, repo_path_text = key
    started = time.monotonic()
    resolved, status, entries, tree_cache_hit = load_tree(
        Path(repo_path_text), repo_slug, requested_revision, language, cache,
    )
    if status != "ok":
        return ({
            "repo_slug": repo_slug, "requested_revision": requested_revision,
            "resolved_revision": resolved, "language": language,
            "repo_cache_path": repo_path_text, "inventory_status": status,
            "tree_cache_hit": tree_cache_hit, "source_path_count": 0,
            "unique_source_blob_count": 0, "available_source_blob_count": 0,
            "missing_source_blob_count": 0, "source_coverage_fraction": None,
            "source_coverage_complete": False,
            "tree_digest": None, "wall_seconds": time.monotonic() - started,
        }, set())
    available, diagnostics = locally_available_tree_blobs(Path(repo_path_text), entries)
    all_oids = {str(entry["blob_sha"]) for entry in entries}
    missing = all_oids - available
    return ({
        "repo_slug": repo_slug, "requested_revision": requested_revision,
        "resolved_revision": resolved, "language": language,
        "repo_cache_path": repo_path_text, "inventory_status": "ok",
        "tree_cache_hit": tree_cache_hit, "source_path_count": len(entries),
        "unique_source_blob_count": len(all_oids),
        "available_source_blob_count": len(available),
        "missing_source_blob_count": len(missing),
        # A revision/language group with no source files cannot prove that an
        # entity requested in that language was exhaustively indexed. Keep it
        # explicit instead of treating the vacuous empty set as 100% coverage.
        "source_coverage_fraction": (
            len(available) / len(all_oids) if all_oids else 0.0
        ),
        "source_coverage_complete": bool(all_oids) and not missing,
        "tree_digest": sha256_bytes(
            "\n".join(
                f"{entry['path']}\t{entry['blob_sha']}" for entry in entries
            ).encode("utf-8")
        ),
        "availability_diagnostics_json": json.dumps(diagnostics, sort_keys=True),
        "wall_seconds": time.monotonic() - started,
    }, missing)


def git_prefix(repo_path: Path) -> list[str]:
    return (
        ["git", "--git-dir", str(repo_path)]
        if (repo_path / "HEAD").is_file() and not (repo_path / ".git").is_dir()
        else ["git", "-C", str(repo_path)]
    )


def promisor_remote(repo_path: Path) -> str:
    result = subprocess.run(
        [*git_prefix(repo_path), "config", "--get-regexp", r"^remote\..*\.promisor$"],
        capture_output=True, text=True, check=False,
    )
    for line in result.stdout.splitlines():
        key, _, value = line.partition(" ")
        if value.strip().lower() == "true":
            parts = key.split(".")
            if len(parts) >= 3:
                return parts[1]
    origin = subprocess.run(
        [*git_prefix(repo_path), "config", "--get", "remote.origin.url"],
        capture_output=True, text=True, check=False,
    )
    return "origin" if origin.returncode == 0 and origin.stdout.strip() else ""


def object_store_stats(repo_path: Path) -> dict[str, int]:
    object_dir = (
        repo_path / "objects" if (repo_path / "objects").is_dir()
        else repo_path / ".git" / "objects"
    )
    files = [path for path in object_dir.rglob("*") if path.is_file()]
    return {
        "object_file_count": len(files),
        "object_store_bytes": sum(path.stat().st_size for path in files),
    }


def fetch_oid_batch(
    repo_path: Path, remote: str, object_ids: Sequence[str], timeout: int,
) -> dict[str, Any]:
    command = [
        *git_prefix(repo_path), "-c", "fetch.negotiationAlgorithm=noop",
        "fetch", "--no-tags", "--no-write-fetch-head", "--no-auto-gc",
        "--no-write-commit-graph", "--recurse-submodules=no",
        "--filter=blob:none", "--stdin", remote,
    ]
    environment = os.environ.copy()
    environment.update({
        "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0",
    })
    started = time.monotonic()
    try:
        result = subprocess.run(
            command, input="".join(f"{oid}\n" for oid in object_ids),
            capture_output=True, text=True, env=environment,
            check=False, timeout=timeout,
        )
        return {
            "exit_code": result.returncode,
            "wall_seconds": time.monotonic() - started,
            "requested_oid_count": len(object_ids),
            "stderr_tail": result.stderr[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "exit_code": None, "wall_seconds": time.monotonic() - started,
            "requested_oid_count": len(object_ids),
            "stderr_tail": f"timeout_after_{timeout}s:{exc}",
        }


def fetch_repository(
    repo_slug: str, repo_path_text: str, object_ids: set[str],
    batch_size: int, timeout: int,
) -> dict[str, Any]:
    repo_path = Path(repo_path_text)
    before = object_store_stats(repo_path)
    remote = promisor_remote(repo_path)
    batches: list[dict[str, Any]] = []
    values = sorted(object_ids)
    if not remote:
        batches.append({
            "exit_code": None, "requested_oid_count": len(values),
            "wall_seconds": 0.0, "stderr_tail": "no_configured_remote",
        })
    else:
        for offset in range(0, len(values), batch_size):
            batches.append(fetch_oid_batch(
                repo_path, remote, values[offset:offset + batch_size], timeout,
            ))
            if batches[-1]["exit_code"] != 0:
                break
    after = object_store_stats(repo_path)
    return {
        "repo_slug": repo_slug, "repo_cache_path": repo_path_text,
        "promisor_remote": remote, "unique_missing_oids_requested": len(values),
        "fetch_batch_count": len(batches),
        "successful_fetch_batch_count": sum(item["exit_code"] == 0 for item in batches),
        "failed_fetch_batch_count": sum(item["exit_code"] != 0 for item in batches),
        "fetch_wall_seconds": sum(float(item["wall_seconds"]) for item in batches),
        "object_file_count_before": before["object_file_count"],
        "object_file_count_after": after["object_file_count"],
        "object_store_bytes_before": before["object_store_bytes"],
        "object_store_bytes_after": after["object_store_bytes"],
        "object_store_byte_delta": after["object_store_bytes"] - before["object_store_bytes"],
        "network_bytes_measurement": "not_exposed_by_git_transport",
        "compressed_received_bytes_proxy": max(
            0, after["object_store_bytes"] - before["object_store_bytes"],
        ),
        "fetch_batches_json": json.dumps(batches, sort_keys=True),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    request_group = parser.add_mutually_exclusive_group(required=True)
    request_group.add_argument("--request-dir", type=Path)
    request_group.add_argument("--request-file", type=Path)
    parser.add_argument("--repository-status", type=Path, default=DEFAULT_REPOSITORY_STATUS)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--canonical-project-requests", type=Path)
    parser.add_argument("--partition-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--repo-slug", action="append", default=[])
    parser.add_argument("--max-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--fetch-workers", type=int, default=2)
    parser.add_argument("--fetch-batch-size", type=int, default=256)
    parser.add_argument("--fetch-timeout-seconds", type=int, default=1200)
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument("--full-pass", action="store_true")
    parser.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    parser.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    args = parser.parse_args(argv)
    positive = [args.max_workers, args.fetch_workers, args.fetch_batch_size, args.fetch_timeout_seconds]
    if min(positive) < 1 or (args.max_groups is not None and args.max_groups < 1):
        parser.error("worker, batch, timeout, and optional group limits must be positive")
    if args.repository_lock_timeout_seconds < 0:
        parser.error("--repository-lock-timeout-seconds cannot be negative")
    production_arguments = args.canonical_project_requests is not None or args.partition_manifest is not None
    if production_arguments and (
        args.canonical_project_requests is None or args.partition_manifest is None
    ):
        parser.error("canonical requests and partition manifest must be supplied together")
    if args.full_pass and not production_arguments:
        parser.error("--full-pass requires canonical requests and partition manifest")
    if args.full_pass and args.max_groups is not None:
        parser.error("--full-pass cannot be combined with --max-groups")
    if args.full_pass and args.repo_slug:
        parser.error("--full-pass cannot be combined with --repo-slug")
    if (
        args.full_pass
        and args.repository_access_lock.resolve()
        != DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        parser.error("full source-coverage pass requires the canonical repository lock")
    if args.fetch_missing and not args.full_pass and args.max_groups is None:
        parser.error("bounded fetch probes require --max-groups; population fetch requires --full-pass")

    request_dir = args.request_dir.resolve() if args.request_dir else None
    paths = (
        request_paths(request_dir)
        if request_dir is not None else [args.request_file.resolve()]
    )
    production_validation = None
    if production_arguments:
        if request_dir is None:
            parser.error("production partition validation requires --request-dir")
        production_validation = validate_partition_contract(
            canonical_requests=args.canonical_project_requests.resolve(),
            partition_manifest=args.partition_manifest.resolve(),
            request_dir=request_dir, source_side=args.source_side,
        )
        if not production_validation["valid"]:
            parser.error(
                "production partition validation failed: "
                + "; ".join(production_validation["errors"][:10])
            )
    frames = [pd.read_parquet(path).fillna("") for path in paths]
    request_frame = pd.concat(frames, ignore_index=True)
    if args.repo_slug:
        wanted = {value.strip().lower() for value in args.repo_slug}
        request_frame = request_frame[
            request_frame.repo_slug.astype(str).str.lower().isin(wanted)
        ].copy()
    requests = request_frame.to_dict(orient="records")
    repositories = load_repository_status(args.repository_status.resolve())
    if args.full_pass:
        binding_errors = validate_canonical_project_requests(
            requests, source_side=args.source_side,
        )
        if binding_errors:
            parser.error(
                "canonical project binding validation failed: "
                + json.dumps(binding_errors[:10], sort_keys=True)
            )
    groups, unavailable, terminal = split_project_request_prerequisites(
        requests, repositories, args.source_side,
    )
    selected_keys = sorted(groups)
    if args.max_groups is not None:
        selected_keys = selected_keys[:args.max_groups]
    candidate_run = len(selected_keys) != len(groups) or not args.full_pass
    cache = args.cache_dir.resolve()
    started = time.monotonic()
    initial_records: list[dict[str, Any]] = []
    missing_by_repo: dict[tuple[str, str], set[str]] = defaultdict(set)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        # Consume results incrementally. A large repository can expose tens of
        # thousands of missing blobs at each of thousands of revisions; keeping
        # every per-revision set alive before deduplication would exhaust RAM.
        for key, (record, missing) in zip(
            selected_keys,
            pool.map(lambda item: inventory_group(item, cache), selected_keys),
            strict=True,
        ):
            initial_records.append(record)
            missing_by_repo[(key[0], key[3])].update(missing)

    fetch_records: list[dict[str, Any]] = []
    if args.fetch_missing:
        jobs = [
            (slug, path, values) for (slug, path), values in sorted(missing_by_repo.items())
            if values
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.fetch_workers) as pool:
            futures = [pool.submit(
                fetch_repository, slug, path, values,
                args.fetch_batch_size, args.fetch_timeout_seconds,
            ) for slug, path, values in jobs]
            fetch_records = [future.result() for future in concurrent.futures.as_completed(futures)]
        fetch_records.sort(key=lambda item: item["repo_slug"])
        final_records: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            for record, _ in pool.map(
                lambda key: inventory_group(key, cache), selected_keys,
            ):
                final_records.append(record)
    else:
        final_records = initial_records

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    initial_path = output_dir / "group_source_coverage_initial.parquet"
    final_path = output_dir / "group_source_coverage_final.parquet"
    fetch_path = output_dir / "repository_blob_fetches.parquet"
    atomic_parquet(pd.DataFrame(initial_records), initial_path)
    atomic_parquet(pd.DataFrame(final_records), final_path)
    atomic_parquet(pd.DataFrame(fetch_records), fetch_path)
    initial_missing = sum(int(item["missing_source_blob_count"]) for item in initial_records)
    final_missing = sum(int(item["missing_source_blob_count"]) for item in final_records)
    initial_missing_unique = sum(len(values) for values in missing_by_repo.values())
    final_incomplete = sum(not bool(item["source_coverage_complete"]) for item in final_records)
    inventory_errors = Counter(
        str(item["inventory_status"]) for item in final_records
        if item["inventory_status"] != "ok"
    )
    fetch_failures = sum(int(item["failed_fetch_batch_count"]) for item in fetch_records)
    complete = bool(
        args.full_pass and production_validation and production_validation["valid"]
        and len(selected_keys) == len(groups) and not unavailable
        and not inventory_errors and final_incomplete == 0 and final_missing == 0
        and fetch_failures == 0
    )
    manifest = {
        "schema_version": 1, "engine": "project_source_coverage",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_side": args.source_side, "candidate_run": candidate_run,
        "repo_slug_filter": sorted({value.lower() for value in args.repo_slug}),
        "full_pass": bool(args.full_pass), "complete": complete,
        "source_coverage_complete": final_incomplete == 0 and not inventory_errors,
        "fetch_missing_requested": bool(args.fetch_missing),
        "input_rows": len(requests), "available_revision_groups": len(groups),
        "selected_revision_groups": len(selected_keys),
        "unavailable_prerequisite_rows": len(unavailable),
        "canonical_terminal_prerequisite_rows": len(terminal),
        "canonical_terminal_status_counts": dict(sorted(Counter(
            canonical_terminal_status(row) for row in terminal
        ).items())),
        "initial_missing_source_blob_path_occurrences": initial_missing,
        "initial_missing_unique_blob_oids_across_repositories": initial_missing_unique,
        "final_missing_source_blob_path_occurrences": final_missing,
        "final_incomplete_revision_groups": final_incomplete,
        "inventory_error_counts": dict(sorted(inventory_errors.items())),
        "fetch_failure_count": fetch_failures,
        "fetch_repository_count": len(fetch_records),
        "fetched_object_store_byte_delta": sum(
            int(item["object_store_byte_delta"]) for item in fetch_records
        ),
        "network_bytes_measurement": (
            "Git transport does not expose exact wire bytes; compressed object-store byte delta "
            "is retained as a conservative storage/transfer proxy."
        ),
        "wall_seconds": time.monotonic() - started,
        "repository_access": {
            "lock_path": str(args.repository_access_lock.resolve()),
            "mode": "exclusive" if args.fetch_missing else "shared",
            "timeout_seconds": args.repository_lock_timeout_seconds,
        },
        "production_partition_validation": production_validation,
        "inputs": {
            "request_shards": [
                {"path": str(path), "sha256": sha256_file(path)} for path in paths
            ],
            "repository_status": {
                "path": str(args.repository_status.resolve()),
                "sha256": sha256_file(args.repository_status.resolve()),
            },
        },
        "outputs": {
            "initial_group_coverage": {
                "path": str(initial_path), "sha256": sha256_file(initial_path),
            },
            "final_group_coverage": {
                "path": str(final_path), "sha256": sha256_file(final_path),
            },
            "repository_fetches": {
                "path": str(fetch_path), "sha256": sha256_file(fetch_path),
            },
        },
        "implementation": {str(SCRIPT): sha256_file(SCRIPT)},
        "project_engine": {str(PROJECT_ENGINE): sha256_file(PROJECT_ENGINE)},
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "invariants": {
            "all_language_source_blobs_in_requested_revision_inventoried": True,
            "missing_oids_deduplicated_per_repository": True,
            "fetches_bounded_by_oid_batch_size": args.fetch_batch_size,
            "exact_status_requires_100_percent_source_coverage": True,
            "lower_bound_output_is_not_final_complete": True,
            "canonical_terminal_rows_require_no_repository_source": True,
        },
    }
    atomic_json(manifest, args.manifest.resolve())
    print(json.dumps({
        "manifest": str(args.manifest.resolve()), "complete": complete,
        "selected_revision_groups": len(selected_keys),
        "initial_missing_unique_blob_oids_across_repositories": initial_missing_unique,
        "final_incomplete_revision_groups": final_incomplete,
        "fetch_repository_count": len(fetch_records),
        "fetch_failure_count": fetch_failures,
    }, indent=2, sort_keys=True))
    return 0 if (complete if args.full_pass else not inventory_errors and fetch_failures == 0) else 1


if __name__ == "__main__":
    # Inventory is a repository reader; prefetch mutates shared object stores.
    # main owns argument validation, but the mode must be known before any Git
    # access. A narrow pre-parse keeps the public CLI unchanged.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--fetch-missing", action="store_true")
    probe.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    probe.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    probe.add_argument("--full-pass", action="store_true")
    parsed, _ = probe.parse_known_args()
    with hold_project_pipeline_guards(parsed.full_pass):
        with acquire_repository_access(
            "exclusive" if parsed.fetch_missing else "shared",
            parsed.repository_access_lock,
            timeout_seconds=parsed.repository_lock_timeout_seconds,
        ):
            raise SystemExit(main())
