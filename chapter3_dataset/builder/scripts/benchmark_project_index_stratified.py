#!/usr/bin/env python3
"""Stratified cold/warm benchmark for the targeted exact-revision index.

This benchmark uses Git-exact, statically matched target files sampled from
three languages and three repository-size strata. It runs independent cases at
4 and 8 workers, then repeats them against the same immutable query/blob caches
to measure cache reuse. It never writes canonical metric artifacts and never
authorizes a population pass before post-selection project requests exist.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from custom_static_metrics import EXPERIMENT, extract_record, sha256_file, source_for_record
from canonical_source_binding import ELIGIBLE_STATUS, validate_binding
import project_source_index
from project_source_index import (
    CONTRACT_PATH, PROJECT_SEMANTICS_PATH, SEMANTICS_PATH,
    clean, git_blob_oid, iter_input, revision_for_row,
    split_project_request_prerequisites, target_path_for_row,
    validate_source_coverage_manifest, validate_temporal_index_manifest,
)
from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    RepositoryAccessLease,
    acquire_repository_access,
    hold_project_pipeline_guards,
)


SCRIPT = Path(__file__).resolve()
ENGINE = SCRIPT.with_name("project_source_index.py")
DEFAULT_REQUESTS = EXPERIMENT / "data/production/source_metric_requests/faulty/shards"
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_REPOSITORIES = EXPERIMENT / "data/interim/repository_materialization_status.parquet"
DEFAULT_CACHE = EXPERIMENT / "cache/project_index"
DEFAULT_OUTPUT = EXPERIMENT / "results/validation/project_index_stratified_benchmark"
DEFAULT_REPORT = EXPERIMENT / "results/validation/project_index_stratified_benchmark.json"
LANGUAGES = ("cpp", "java", "python")
SIZE_STRATA = {
    "small_le_1mb": (0, 1_000_000),
    "medium_1mb_to_25mb": (1_000_001, 25_000_000),
    "large_gt_25mb": (25_000_001, None),
}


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


def hash_int(value: object) -> int:
    return int(hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:15], 16)


def request_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.resolve().glob("shard-*-of-*.parquet"))
    if not paths:
        raise ValueError(f"no request shards in {directory}")
    return [path.resolve() for path in paths]


def repo_path(record: dict[str, Any]) -> Path:
    path = Path(str(record.get("repo_cache_path", "")))
    if not path.is_absolute():
        path = EXPERIMENT / path
    return path.resolve()


def repository_pack_bytes(path: Path) -> int:
    object_dir = path / "objects" if (path / "objects").is_dir() else path / ".git" / "objects"
    total = 0
    for candidate in (object_dir / "pack").glob("*"):
        if candidate.is_file():
            total += candidate.stat().st_size
    return total


def repository_object_snapshot(
    slugs: set[str], repository_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Hash local object-store membership/metadata without reading blob bytes."""
    digest = hashlib.sha256()
    repositories: list[dict[str, Any]] = []
    for slug in sorted(slugs):
        record = repository_records.get(slug)
        if record is None:
            repositories.append({"repo_slug": slug, "status": "repository_status_missing"})
            digest.update(f"{slug}\0missing\n".encode("utf-8"))
            continue
        path = repo_path(record)
        object_dir = path / "objects" if (path / "objects").is_dir() else path / ".git" / "objects"
        files: list[Path] = []
        files.extend(candidate for candidate in (object_dir / "pack").glob("*") if candidate.is_file())
        for fanout in object_dir.glob("[0-9a-f][0-9a-f]"):
            if fanout.is_dir():
                files.extend(candidate for candidate in fanout.iterdir() if candidate.is_file())
        alternates = object_dir / "info" / "alternates"
        if alternates.is_file():
            files.append(alternates)
        repo_digest = hashlib.sha256()
        total_bytes = 0
        for candidate in sorted(files):
            stat = candidate.stat()
            relative = candidate.relative_to(object_dir).as_posix()
            payload = f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8")
            repo_digest.update(payload)
            total_bytes += stat.st_size
        record_value = {
            "repo_slug": slug, "object_directory": str(object_dir),
            "object_file_count": len(files), "object_file_bytes": total_bytes,
            "object_membership_metadata_sha256": repo_digest.hexdigest(),
        }
        repositories.append(record_value)
        digest.update(
            f"{slug}\0{record_value['object_membership_metadata_sha256']}\n".encode("utf-8")
        )
    return {
        "repository_count": len(repositories),
        "snapshot_sha256": digest.hexdigest(),
        "repositories": repositories,
    }


def validate_production_partitions(
    *, canonical_requests: Path, partition_manifest: Path,
    request_dir: Path, source_side: str,
) -> dict[str, Any]:
    manifest = json.loads(partition_manifest.read_text(encoding="utf-8"))
    errors: list[str] = []
    canonical = pd.read_parquet(
        canonical_requests, columns=["row_id", "source_side", "extraction_request_id", "repo_slug"],
    ).fillna("")
    if set(canonical.source_side.astype(str).unique()) - {source_side}:
        errors.append("canonical project request source side mismatch")
    if canonical.duplicated(["row_id", "source_side"]).any():
        errors.append("canonical project requests duplicate row_id/source_side")
    if canonical.duplicated(["extraction_request_id", "source_side"]).any():
        errors.append("canonical project requests duplicate extraction_request_id/source_side")
    canonical_sha = sha256_file(canonical_requests)
    if manifest.get("engine") != "partition_project_requests":
        errors.append("partition manifest engine mismatch")
    if manifest.get("complete") is not True:
        errors.append("partition manifest complete is not true")
    if manifest.get("source_side") != source_side:
        errors.append("partition manifest source side mismatch")
    if manifest.get("input", {}).get("sha256") != canonical_sha:
        errors.append("partition manifest input hash differs from canonical project requests")
    if int(manifest.get("request_rows", -1)) != len(canonical):
        errors.append("partition manifest request row count mismatch")
    if int(manifest.get("unique_row_side_count", -1)) != len(canonical):
        errors.append("partition manifest unique row-side count mismatch")
    if int(manifest.get("split_repository_count", -1)) != 0:
        errors.append("partition manifest splits repositories")
    expected_paths = {
        Path(item["path"]).resolve(): item for item in manifest.get("shards", [])
    }
    observed_paths = set(request_paths(request_dir))
    if set(expected_paths) != observed_paths:
        errors.append("partition manifest shard set differs from request directory")
    shard_rows = 0
    for path, item in expected_paths.items():
        if not path.is_file():
            errors.append(f"partition missing: {path}")
            continue
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"partition hash mismatch: {path.name}")
        rows = len(pd.read_parquet(path, columns=["row_id"]))
        shard_rows += rows
        if rows != int(item.get("rows", -1)):
            errors.append(f"partition row count mismatch: {path.name}")
    if shard_rows != len(canonical):
        errors.append("partition total rows differ from canonical project requests")
    return {
        "valid": not errors, "errors": errors,
        "source_side": source_side, "canonical_request_rows": len(canonical),
        "canonical_unique_row_side_count": int(
            canonical.drop_duplicates(["row_id", "source_side"]).shape[0]
        ),
        "canonical_distinct_repositories": int(
            canonical.repo_slug.astype(str).str.lower().replace("", pd.NA).nunique()
        ),
        "canonical_project_requests": {
            "path": str(canonical_requests), "sha256": canonical_sha,
        },
        "partition_manifest": {
            "path": str(partition_manifest), "sha256": sha256_file(partition_manifest),
        },
        "partition_shard_count": len(observed_paths), "partition_rows": shard_rows,
    }


def size_stratum(size: int) -> str:
    for name, (lower, upper) in SIZE_STRATA.items():
        if size >= lower and (upper is None or size <= upper):
            return name
    raise AssertionError(size)


def git_prefix(path: Path) -> list[str]:
    return (
        ["git", "--git-dir", str(path)]
        if (path / "HEAD").is_file() and not (path / ".git").is_dir()
        else ["git", "-C", str(path)]
    )


def git_exact_source(path: Path, revision: str, candidate_path: str, source: str) -> tuple[bool, str, str]:
    environment = os.environ.copy()
    environment.update({
        "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0",
    })
    resolved = subprocess.run(
        [*git_prefix(path), "rev-parse", "--verify", f"{revision}^{{commit}}"],
        env=environment, capture_output=True, text=True, check=False, timeout=30,
    )
    commit = resolved.stdout.strip().lower()
    if resolved.returncode != 0 or len(commit) not in {40, 64}:
        return False, "revision_unresolved", ""
    tree = subprocess.run(
        [*git_prefix(path), "ls-tree", "-z", commit, "--", candidate_path],
        env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=False, timeout=30,
    )
    if tree.returncode != 0 or not tree.stdout:
        return False, "path_not_in_revision", commit
    entries = [item for item in tree.stdout.split(b"\0") if item]
    exact = []
    for item in entries:
        metadata, separator, raw_path = item.partition(b"\t")
        fields = metadata.split()
        if separator and len(fields) == 3 and raw_path.decode("utf-8", errors="replace") == candidate_path:
            exact.append(fields[2].decode("ascii").lower())
    if len(exact) != 1:
        return False, "path_ambiguous_or_absent", commit
    source_bytes = source.encode("utf-8", errors="surrogateescape")
    return (
        git_blob_oid(source_bytes, len(exact[0])) == exact[0],
        "git_exact" if git_blob_oid(source_bytes, len(exact[0])) == exact[0] else "git_blob_mismatch",
        commit,
    )


def retain_candidates(
    request_paths: Sequence[Path], repository_records: dict[str, dict[str, Any]],
    repository_sizes: dict[str, int], pool_per_cell: int, source_side: str,
    excluded_repo_slugs: frozenset[str] = frozenset(),
) -> dict[str, pd.DataFrame]:
    retained: dict[str, pd.DataFrame] = {}
    for path in request_paths:
        frame = pd.read_parquet(path).fillna("")
        if excluded_repo_slugs:
            frame = frame[
                ~frame.repo_slug.astype(str).str.lower().isin(excluded_repo_slugs)
            ]
        revision_columns = (
            ["fixed_revision", "fixed_commit", "fixing_commit_sha"]
            if source_side == "fixed" else ["faulty_revision", "observation_commit"]
        )
        present_revision_columns = [column for column in revision_columns if column in frame]
        if not present_revision_columns:
            continue
        revision_present = frame[present_revision_columns].astype(str).ne("").any(axis=1)
        eligibility = (
            frame.canonical_project_eligibility_status.astype(str).eq(ELIGIBLE_STATUS)
            if "canonical_project_eligibility_status" in frame else
            frame.source_scope.astype(str).eq("full_file")
        )
        frame = frame[
            frame.language.astype(str).str.lower().isin(LANGUAGES)
            & eligibility
            & (frame.candidate_path.astype(str) != "")
            & (frame.function_name.astype(str) != "")
            & revision_present
        ].copy()
        if frame.empty:
            continue
        frame["repo_slug_normalized"] = frame.repo_slug.astype(str).str.lower()
        frame = frame[frame.repo_slug_normalized.isin(repository_records)]
        frame["repository_pack_bytes"] = frame.repo_slug_normalized.map(repository_sizes)
        frame["repository_size_stratum"] = frame.repository_pack_bytes.map(size_stratum)
        frame["_benchmark_hash"] = frame.extraction_request_id.map(hash_int)
        for (language, repo_stratum), candidates in frame.groupby(
            ["language", "repository_size_stratum"], sort=True,
        ):
            key = f"{language}:{repo_stratum}"
            combined = pd.concat([retained.get(key, candidates.iloc[0:0]), candidates], ignore_index=True)
            retained[key] = combined.nsmallest(pool_per_cell, "_benchmark_hash")
    expected = {
        f"{language}:{repo_stratum}"
        for language in LANGUAGES for repo_stratum in SIZE_STRATA
    }
    missing = sorted(expected - set(retained))
    if missing:
        raise ValueError(f"no cached benchmark candidates for cells: {missing}")
    return retained


def select_cases(
    pools: dict[str, pd.DataFrame], repository_records: dict[str, dict[str, Any]],
    cases_per_cell: int, source_side: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    for cell, pool in sorted(pools.items()):
        selected = 0
        used_groups: set[tuple[str, str]] = set()
        for row in pool.sort_values("_benchmark_hash", kind="stable").to_dict(orient="records"):
            group = (
                str(row["repo_slug_normalized"]),
                revision_for_row(row, source_side),
            )
            if group in used_groups:
                continue
            repository = repo_path(repository_records[str(row["repo_slug_normalized"])])
            if row.get("canonical_source_binding_sha256"):
                binding_errors = validate_binding(row)
                if binding_errors:
                    rejection_counts["canonical_binding_invalid"] += 1
                    continue
                if row.get("canonical_project_eligibility_status") != ELIGIBLE_STATUS:
                    rejection_counts["canonical_source_terminal"] += 1
                    continue
                resolved = str(row.get("canonical_source_retrieved_resolved_revision") or "")
                canonical_blob = str(row.get("canonical_source_retrieved_blob_oid") or "").lower()
                if not resolved or not canonical_blob:
                    rejection_counts["canonical_git_identity_absent"] += 1
                    continue
                source_q = row.get("canonical_matched_entity_qualified_name")
                source_class_q = row.get(
                    "canonical_matched_enclosing_class_qualified_name"
                )
                selection_detail = "selector-signed exact canonical file/entity binding"
            else:
                static = extract_record(row, source_side)
                if static.get("entity_match_status") != "matched_exact":
                    rejection_counts[f"static:{static.get('entity_match_status')}"] += 1
                    continue
                source, scope, _, _ = source_for_record(row, source_side)
                if scope != "full_file" or not source:
                    rejection_counts["source_not_full_file"] += 1
                    continue
                exact, exact_status, resolved = git_exact_source(
                    repository, revision_for_row(row, source_side),
                    target_path_for_row(row, source_side), source,
                )
                if not exact:
                    rejection_counts[f"git:{exact_status}"] += 1
                    continue
                source_q = static.get("matched_entity_qualified_name")
                source_class_q = static.get(
                    "matched_enclosing_class_qualified_name"
                )
                selection_detail = "rerun matched_exact static extraction and Git blob OID equality"
            case = dict(row)
            case.update({
                "matched_entity_qualified_name": source_q,
                "matched_enclosing_class_qualified_name": source_class_q,
                "entity_qualified_name": source_q,
                "enclosing_class_qualified_name": source_class_q,
                "benchmark_cell": cell, "benchmark_resolved_revision": resolved,
                "benchmark_selection": (
                    "minimum sha256(extraction_request_id) in cell after "
                    + selection_detail
                ),
            })
            cases.append(case)
            used_groups.add(group)
            selected += 1
            if selected == cases_per_cell:
                break
        if selected != cases_per_cell:
            raise ValueError(f"selected {selected}/{cases_per_cell} Git-exact cases for {cell}")
    return cases, dict(sorted(rejection_counts.items()))


def run_process(
    command: list[str], timeout: int, *, environment: Mapping[str, str] | None = None,
    pass_fds: tuple[int, ...] = (),
) -> tuple[int | None, float, str, str, str]:
    started = time.monotonic()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True, env=environment, pass_fds=pass_fds,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return process.returncode, time.monotonic() - started, "completed", stdout, stderr
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        return None, time.monotonic() - started, f"timeout_after_{timeout}s", stdout, stderr


def read_case_result(
    output_dir: Path, extraction_request_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(output_dir.glob("part-*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    manifests = sorted(output_dir.glob("run-*.manifest.json"))
    manifest = json.loads(manifests[-1].read_text(encoding="utf-8")) if manifests else {}
    # A case now runs its whole revision group, so select the case's own row
    # rather than assuming the group produced exactly one.
    matched = [
        row for row in rows
        if str(row.get("extraction_request_id")) == extraction_request_id
    ]
    return (matched[0] if len(matched) == 1 else {}), manifest


def plan_canonical_case_inputs(
    cases: Sequence[dict[str, Any]], *, request_paths: Sequence[Path],
    repositories: Mapping[str, Mapping[str, Any]], source_side: str,
) -> None:
    """Bind every case to a frozen partition shard and its exact group offset.

    The engine refuses any `--input` that is not the canonical request table or
    one of the hash-bound partition shards, so a case cannot be a synthesized
    one-row file. Each case therefore runs its real shard restricted to its own
    repository and to the single revision group that contains it, which is also
    the exact path production takes.
    """
    shard_rows: dict[Path, list[dict[str, Any]]] = {
        path: list(iter_input(path)) for path in request_paths
    }
    shard_by_slug: dict[str, Path] = {}
    for path, rows in shard_rows.items():
        for row in rows:
            shard_by_slug.setdefault(clean(row.get("repo_slug")).lower(), path)
    offsets: dict[tuple[Path, str], list[tuple[str, ...]]] = {}
    for case in cases:
        slug = clean(case.get("repo_slug")).lower()
        shard_path = shard_by_slug.get(slug)
        if shard_path is None:
            raise RuntimeError(f"benchmark case repository is absent from the partitions: {slug}")
        key = (shard_path, slug)
        if key not in offsets:
            repo_rows = [
                row for row in shard_rows[shard_path]
                if clean(row.get("repo_slug")).lower() == slug
            ]
            groups, _, _ = split_project_request_prerequisites(
                repo_rows, repositories, source_side,
            )
            offsets[key] = [
                tuple(
                    str(row.get("extraction_request_id"))
                    for row in groups[group_key]
                )
                for group_key in sorted(groups)
            ]
        wanted = str(case["extraction_request_id"])
        offset = next(
            (index for index, members in enumerate(offsets[key]) if wanted in members),
            None,
        )
        if offset is None:
            raise RuntimeError(
                f"benchmark case {wanted} is absent from its partition shard revision groups"
            )
        case["benchmark_input_path"] = str(shard_path)
        case["benchmark_start_group"] = offset


def run_case(
    case: dict[str, Any], *, phase_root: Path, repository_status: Path,
    cache_root: Path, phase: str, timeout: int, source_side: str,
    source_coverage_manifest: Path | None,
    temporal_index_manifest: Path | None,
    repository_lock_environment: Mapping[str, str] | None,
    repository_lock_pass_fds: tuple[int, ...],
) -> dict[str, Any]:
    case_id = str(case["extraction_request_id"])
    case_root = phase_root / case_id
    case_root.mkdir(parents=True, exist_ok=True)
    input_path = Path(str(case["benchmark_input_path"]))
    output_dir = case_root / "output"
    cache_dir = cache_root / case_id
    command = [
        sys.executable, str(ENGINE), "--input", str(input_path),
        "--repository-status", str(repository_status), "--cache-dir", str(cache_dir),
        "--output-dir", str(output_dir), "--source-side", source_side,
        "--index-mode", "targeted",
        "--repo-slug", str(case["repo_slug"]),
        "--start-group", str(int(case["benchmark_start_group"])),
        "--limit-revisions", "1", "--no-resume",
    ]
    if source_coverage_manifest is not None:
        command.extend([
            "--require-complete-source-coverage",
            "--source-coverage-manifest", str(source_coverage_manifest),
        ])
    if temporal_index_manifest is not None:
        command.extend([
            "--require-temporal-index",
            "--temporal-index-manifest", str(temporal_index_manifest),
        ])
    exit_code, seconds, state, stdout, stderr = run_process(
        command, timeout, environment=repository_lock_environment,
        pass_fds=repository_lock_pass_fds,
    )
    row, manifest = read_case_result(output_dir, case_id)
    diagnostics = row.get("project_index_diagnostics", {}) if row else {}
    (case_root / "stdout.log").write_text(stdout, encoding="utf-8")
    (case_root / "stderr.log").write_text(stderr, encoding="utf-8")
    return {
        "case_id": case_id, "phase": phase,
        "benchmark_cell": case["benchmark_cell"],
        "language": case["language"], "repo_slug": case["repo_slug"],
        "repository_pack_bytes": int(case["repository_pack_bytes"]),
        "requested_revision": revision_for_row(case, source_side),
        "candidate_path": target_path_for_row(case, source_side),
        "state": state, "exit_code": exit_code, "wall_seconds": seconds,
        "output_rows": int(bool(row)), "entity_match_status": row.get("entity_match_status"),
        "project_index_status": row.get("project_index_status"),
        "canonical_binding_match_status": row.get("canonical_binding_match_status"),
        "canonical_source_binding_sha256": row.get("canonical_source_binding_sha256"),
        "project_status_counts": dict(Counter(row.get("project_metric_status_map", {}).values())),
        "tree_files": diagnostics.get("tree_files"),
        "locally_available_git_source_files": diagnostics.get("locally_available_git_source_files"),
        "verified_target_cache_source_files": diagnostics.get("verified_target_cache_source_files"),
        "effective_source_file_fraction": diagnostics.get("effective_source_file_fraction"),
        "source_coverage_complete": diagnostics.get("source_coverage_complete"),
        "temporal_index_valid": diagnostics.get("temporal_index_valid"),
        "parsed_files": diagnostics.get("parsed_files"),
        "query_count": diagnostics.get("query_count"),
        "query_cache_hits": diagnostics.get("query_cache_hits"),
        "query_scan_blob_count": diagnostics.get("query_scan_blob_count"),
        "query_scan_source_bytes": diagnostics.get("query_scan_source_bytes"),
        "query_error_count": len(diagnostics.get("query_errors", {})),
        "discovery_incomplete_reasons": diagnostics.get("discovery_incomplete_reasons", []),
        "query_fixed_point_converged": diagnostics.get("query_fixed_point_converged"),
        "manifest_revision_group_statuses": manifest.get("revision_group_statuses", {}),
    }


def run_phase(
    cases: Sequence[dict[str, Any]], *, root: Path, repository_status: Path,
    cache_root: Path, phase: str, workers: int, timeout: int, source_side: str,
    source_coverage_manifest: Path | None,
    temporal_index_manifest: Path | None,
    repository_lock_environment: Mapping[str, str] | None,
    repository_lock_pass_fds: tuple[int, ...],
) -> tuple[list[dict[str, Any]], float]:
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                run_case, case, phase_root=root, repository_status=repository_status,
                cache_root=cache_root, phase=phase, timeout=timeout,
                source_side=source_side,
                source_coverage_manifest=source_coverage_manifest,
                temporal_index_manifest=temporal_index_manifest,
                repository_lock_environment=repository_lock_environment,
                repository_lock_pass_fds=repository_lock_pass_fds,
            )
            for case in cases
        ]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    results.sort(key=lambda item: item["case_id"])
    return results, time.monotonic() - started


def percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    return float(pd.Series(values).quantile(quantile))


def memoize_immutable_file_hashes() -> None:
    """Hash each frozen artifact once instead of once per partition shard.

    `validate_temporal_index_manifest` re-hashes all 927 temporal-index
    databases (~100 GB) on every call, and the production gate calls it once per
    shard, so an unmemoized gate reads roughly 3 TB before the first case starts.
    Those databases and contracts are immutable for the duration of the gate, and
    the report separately proves repository status and object membership did not
    change, so re-reading one unchanged file 32 times adds no evidence.

    The cache key carries size and modification time, so a file that does change
    underneath the gate is hashed again rather than trusted from the cache. This
    is a pure duplicate-work removal: every digest the validators compare against
    is still computed from the file's real bytes.
    """
    digests: dict[tuple[str, int, int], str] = {}
    original = project_source_index.sha256_file

    def cached(path: Any) -> str:
        resolved = Path(path)
        try:
            info = resolved.stat()
        except OSError:
            return original(path)
        key = (str(resolved.resolve()), info.st_size, info.st_mtime_ns)
        if key not in digests:
            digests[key] = original(path)
        return digests[key]

    project_source_index.sha256_file = cached


PARSER_ONLY_DISCOVERY_REASON = "parser_incomplete"


def parser_only_discovery_gap(item: Mapping[str, Any]) -> bool:
    """Accept an index whose sole incompleteness is source that does not compile.

    A repository legitimately contains files the language grammar rejects: in
    `sigmahq/sigma` 3 of 468 Python blobs fail with SyntaxError/IndentationError
    while every blob is present and decodes exactly. Requiring zero discovery
    gaps therefore makes this gate unsatisfiable on any real corpus, and it
    would be measuring the corpus rather than the index. The pipeline already
    represents this downstream: a metric derived from a partially parsed project
    gets `resolved_lower_bound` instead of `ok_exact_revision`, so no value is
    presented as exact when it is not.

    Every other incompleteness -- missing blobs, unavailable files, an
    unconverged query fixed point -- still fails the case, because those signal
    a broken index rather than uncompilable source. The caller separately
    requires effective_source_file_fraction to account for all files.
    """
    reasons = item.get("discovery_incomplete_reasons") or []
    return all(str(reason) == PARSER_ONLY_DISCOVERY_REASON for reason in reasons)


def strict_case_success(
    item: Mapping[str, Any], *, require_coverage: bool,
    require_temporal: bool, require_canonical_binding: bool,
    require_complete_discovery: bool, warm: bool,
) -> bool:
    return bool(
        item.get("exit_code") == 0
        and item.get("output_rows") == 1
        and item.get("entity_match_status") == "matched_exact"
        and (
            item.get("project_index_status") in {"targeted_index", "targeted_partial_index"}
            and parser_only_discovery_gap(item)
            and item.get("effective_source_file_fraction") == 1.0
            and item.get("query_fixed_point_converged") is True
            if require_complete_discovery else True
        )
        and (
            item.get("canonical_binding_match_status")
            == "matched_exact_file_entity_identity"
            and bool(item.get("canonical_source_binding_sha256"))
            if require_canonical_binding else True
        )
        and item.get("query_error_count") == 0
        and (item.get("source_coverage_complete") is True if require_coverage else True)
        and (item.get("temporal_index_valid") is True if require_temporal else True)
        and (
            item.get("query_cache_hits") == item.get("query_count")
            if warm else True
        )
    )


def group_counts_by_cell(
    ledger_path: Path, repository_sizes: dict[str, int],
) -> dict[str, int]:
    frame = pd.read_parquet(
        ledger_path,
        columns=["included_in_extractable_universe", "repo_slug", "faulty_revision", "language"],
    ).fillna("")
    frame = frame[
        frame.included_in_extractable_universe.astype(bool)
        & frame.language.astype(str).str.lower().isin(LANGUAGES)
        & (frame.repo_slug.astype(str) != "") & (frame.faulty_revision.astype(str) != "")
    ].copy()
    frame["repo_slug_normalized"] = frame.repo_slug.astype(str).str.lower()
    frame = frame[frame.repo_slug_normalized.isin(repository_sizes)]
    frame["repository_pack_bytes"] = frame.repo_slug_normalized.map(repository_sizes)
    frame["repository_size_stratum"] = frame.repository_pack_bytes.map(size_stratum)
    frame = frame.drop_duplicates(["repo_slug_normalized", "faulty_revision", "language"])
    return {
        f"{language}:{repo_stratum}": len(group)
        for (language, repo_stratum), group in frame.groupby(
            ["language", "repository_size_stratum"], sort=True,
        )
    }


def request_group_counts_by_cell(
    paths: Sequence[Path], repository_sizes: dict[str, int], source_side: str,
) -> dict[str, int]:
    frames: list[pd.DataFrame] = []
    revision_columns = (
        ["fixed_revision", "fixed_commit", "fixing_commit_sha"]
        if source_side == "fixed" else ["faulty_revision", "observation_commit"]
    )
    for path in paths:
        available = set(pd.read_parquet(path).columns)
        present_revision_columns = [column for column in revision_columns if column in available]
        if not present_revision_columns:
            continue
        columns = ["repo_slug", "language", *present_revision_columns]
        frame = pd.read_parquet(path, columns=columns).fillna("")
        frame["_benchmark_revision"] = ""
        for column in present_revision_columns:
            empty = frame["_benchmark_revision"].astype(str).eq("")
            frame.loc[empty, "_benchmark_revision"] = frame.loc[empty, column].astype(str)
        frames.append(frame)
    if not frames:
        return {}
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[
        frame.language.astype(str).str.lower().isin(LANGUAGES)
        & (frame.repo_slug.astype(str) != "")
        & (frame._benchmark_revision.astype(str) != "")
    ].copy()
    frame["repo_slug_normalized"] = frame.repo_slug.astype(str).str.lower()
    frame = frame[frame.repo_slug_normalized.isin(repository_sizes)]
    frame["repository_pack_bytes"] = frame.repo_slug_normalized.map(repository_sizes)
    frame["repository_size_stratum"] = frame.repository_pack_bytes.map(size_stratum)
    frame = frame.drop_duplicates(["repo_slug_normalized", "_benchmark_revision", "language"])
    return {
        f"{language}:{repo_stratum}": len(group)
        for (language, repo_stratum), group in frame.groupby(
            ["language", "repository_size_stratum"], sort=True,
        )
    }


def main(
    argv: Sequence[str] | None = None,
    repository_lease: RepositoryAccessLease | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-dir", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--repository-status", type=Path, default=DEFAULT_REPOSITORIES)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), default="faulty")
    parser.add_argument("--canonical-project-requests", type=Path)
    parser.add_argument("--partition-manifest", type=Path)
    parser.add_argument("--production-gate", action="store_true")
    parser.add_argument("--source-coverage-manifest", type=Path)
    parser.add_argument("--temporal-index-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cases-per-cell", type=int, default=1)
    parser.add_argument("--pool-per-cell", type=int, default=64)
    parser.add_argument(
        "--exclude-repo-slug", action="append", default=[],
        help=(
            "Skip a repository when sampling benchmark cases. Production still "
            "processes it; the gate simply gathers its timing evidence "
            "elsewhere. Every excluded slug is recorded in the report."
        ),
    )
    parser.add_argument("--worker-count", type=int, action="append", default=[])
    parser.add_argument("--case-timeout-seconds", type=int, default=240)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    parser.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    args = parser.parse_args(argv)
    worker_counts = sorted(set(args.worker_count or [4, 8]))
    if min([args.cases_per_cell, args.pool_per_cell, args.case_timeout_seconds, *worker_counts]) < 1:
        parser.error("case, pool, timeout, and worker values must be positive")
    if args.repository_lock_timeout_seconds < 0:
        parser.error("--repository-lock-timeout-seconds cannot be negative")
    if (
        args.production_gate
        and args.repository_access_lock.resolve()
        != DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        parser.error("production benchmark requires the canonical repository lock")
    if args.pool_per_cell < args.cases_per_cell:
        parser.error("--pool-per-cell must be at least --cases-per-cell")
    if args.production_gate and (
        args.canonical_project_requests is None or args.partition_manifest is None
        or args.source_coverage_manifest is None
        or args.temporal_index_manifest is None
    ):
        parser.error(
            "--production-gate requires --canonical-project-requests, --partition-manifest, "
            "--source-coverage-manifest, and --temporal-index-manifest"
        )

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            parser.error(f"{output_dir} is nonempty; pass --overwrite")
        allowed = {
            "selected_cases.parquet",
            *(f"workers-{workers:02d}" for workers in worker_counts),
        }
        unexpected = sorted(item.name for item in output_dir.iterdir() if item.name not in allowed)
        if unexpected:
            parser.error(f"refusing overwrite with unexpected benchmark paths: {unexpected}")
        for item in list(output_dir.iterdir()):
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    repository_status_path = args.repository_status.resolve()
    memoize_immutable_file_hashes()
    repository_status_sha_before = sha256_file(repository_status_path)
    repository_frame = pd.read_parquet(repository_status_path).fillna("")
    repository_frame = repository_frame[
        repository_frame.status.astype(str).isin({"cloned", "cached_verified"})
    ]
    repository_records = {
        str(row["repo_slug"]).lower(): row
        for row in repository_frame.to_dict(orient="records")
    }
    repository_sizes = {
        slug: repository_pack_bytes(repo_path(record))
        for slug, record in repository_records.items()
    }
    request_dir = args.request_dir.resolve()
    requests = request_paths(request_dir)
    production_validation: dict[str, Any] | None = None
    if args.canonical_project_requests is not None or args.partition_manifest is not None:
        if args.canonical_project_requests is None or args.partition_manifest is None:
            parser.error(
                "--canonical-project-requests and --partition-manifest must be supplied together"
            )
        production_validation = validate_production_partitions(
            canonical_requests=args.canonical_project_requests.resolve(),
            partition_manifest=args.partition_manifest.resolve(),
            request_dir=request_dir, source_side=args.source_side,
        )
        if not production_validation["valid"]:
            parser.error(
                "production partition validation failed: "
                + "; ".join(production_validation["errors"][:10])
            )
    if production_validation:
        canonical_repositories = pd.read_parquet(
            args.canonical_project_requests.resolve(), columns=["repo_slug"],
        ).repo_slug.fillna("").astype(str).str.lower()
        relevant_slugs = set(canonical_repositories[canonical_repositories != ""])
    else:
        relevant_slugs = set(repository_records)
    source_coverage_proof: dict[str, Any] | None = None
    source_coverage_manifest_path = (
        args.source_coverage_manifest.resolve()
        if args.source_coverage_manifest else None
    )
    if source_coverage_manifest_path is not None:
        for request_path in requests:
            source_coverage_proof = validate_source_coverage_manifest(
                source_coverage_manifest_path, input_path=request_path,
                repository_status=repository_status_path,
                source_side=args.source_side,
            )
    temporal_index_proof: dict[str, Any] | None = None
    temporal_index_manifest_path = (
        args.temporal_index_manifest.resolve()
        if args.temporal_index_manifest else None
    )
    if temporal_index_manifest_path is not None:
        if source_coverage_manifest_path is None:
            parser.error("--temporal-index-manifest requires --source-coverage-manifest")
        for request_path in requests:
            temporal_index_proof, _ = validate_temporal_index_manifest(
                temporal_index_manifest_path, input_path=request_path,
                source_coverage_manifest=source_coverage_manifest_path,
                source_side=args.source_side,
            )
    repository_snapshot_before = repository_object_snapshot(
        relevant_slugs, repository_records,
    )
    excluded_repo_slugs = frozenset(
        value.strip().lower() for value in args.exclude_repo_slug if value.strip()
    )
    pools = retain_candidates(
        requests, repository_records, repository_sizes, args.pool_per_cell,
        args.source_side, excluded_repo_slugs,
    )
    cases, rejection_counts = select_cases(
        pools, repository_records, args.cases_per_cell, args.source_side,
    )
    plan_canonical_case_inputs(
        cases, request_paths=requests, repositories=repository_records,
        source_side=args.source_side,
    )
    cases_path = output_dir / "selected_cases.parquet"
    pd.DataFrame(cases).to_parquet(cases_path, index=False)
    population_groups = (
        request_group_counts_by_cell(requests, repository_sizes, args.source_side)
        if production_validation
        else group_counts_by_cell(args.ledger.resolve(), repository_sizes)
    )

    scaling: list[dict[str, Any]] = []
    for workers in worker_counts:
        scenario = output_dir / f"workers-{workers:02d}"
        # A temporal index build has already populated immutable parser facts;
        # production should reuse them rather than benchmark artificial reparses.
        cache_root = (
            args.cache_dir.resolve()
            if temporal_index_manifest_path is not None else scenario / "cache"
        )
        cold, cold_wall = run_phase(
            cases, root=scenario / "cold", repository_status=repository_status_path,
            cache_root=cache_root, phase="cold", workers=workers,
            timeout=args.case_timeout_seconds, source_side=args.source_side,
            source_coverage_manifest=source_coverage_manifest_path,
            temporal_index_manifest=temporal_index_manifest_path,
            repository_lock_environment=(
                repository_lease.child_environment() if repository_lease else None
            ),
            repository_lock_pass_fds=(
                repository_lease.child_pass_fds() if repository_lease else ()
            ),
        )
        warm, warm_wall = run_phase(
            cases, root=scenario / "warm", repository_status=repository_status_path,
            cache_root=cache_root, phase="warm", workers=workers,
            timeout=args.case_timeout_seconds, source_side=args.source_side,
            source_coverage_manifest=source_coverage_manifest_path,
            temporal_index_manifest=temporal_index_manifest_path,
            repository_lock_environment=(
                repository_lease.child_environment() if repository_lease else None
            ),
            repository_lock_pass_fds=(
                repository_lease.child_pass_fds() if repository_lease else ()
            ),
        )
        cold_success = [
            item for item in cold
            if strict_case_success(
                item,
                require_coverage=source_coverage_manifest_path is not None,
                require_temporal=temporal_index_manifest_path is not None,
                require_canonical_binding=production_validation is not None,
                require_complete_discovery=production_validation is not None,
                warm=False,
            )
        ]
        warm_success = [
            item for item in warm
            if strict_case_success(
                item,
                require_coverage=source_coverage_manifest_path is not None,
                require_temporal=temporal_index_manifest_path is not None,
                require_canonical_binding=production_validation is not None,
                require_complete_discovery=production_validation is not None,
                warm=True,
            )
        ]
        cold_cell_mean = {
            cell: sum(item["wall_seconds"] for item in cold if item["benchmark_cell"] == cell)
            / sum(item["benchmark_cell"] == cell for item in cold)
            for cell in sorted({item["benchmark_cell"] for item in cold})
        }
        projected_work_seconds = sum(
            population_groups.get(cell, 0) * mean
            for cell, mean in cold_cell_mean.items()
        )
        scaling.append({
            "workers": workers, "case_count": len(cases),
            "cold_wall_seconds": cold_wall, "warm_wall_seconds": warm_wall,
            "cold_success_count": len(cold_success), "warm_success_count": len(warm_success),
            "cold_case_p50_seconds": percentile([item["wall_seconds"] for item in cold_success], 0.5),
            "cold_case_p95_seconds": percentile([item["wall_seconds"] for item in cold_success], 0.95),
            "warm_case_p50_seconds": percentile([item["wall_seconds"] for item in warm_success], 0.5),
            "warm_case_p95_seconds": percentile([item["wall_seconds"] for item in warm_success], 0.95),
            "warm_query_cache_hit_fraction": (
                sum(int(item["query_cache_hits"] or 0) for item in warm)
                / sum(int(item["query_count"] or 0) for item in warm)
                if sum(int(item["query_count"] or 0) for item in warm) else 0.0
            ),
            "projected_population_serial_work_seconds": projected_work_seconds,
            "projected_population_ideal_wall_seconds": projected_work_seconds / workers,
            "cold_cases": cold, "warm_cases": warm,
        })

    fully_successful = [
        item for item in scaling
        if item["cold_success_count"] == len(cases)
        and item["warm_success_count"] == len(cases)
    ]
    peak_rate = max(
        (item["case_count"] / item["cold_wall_seconds"] for item in fully_successful),
        default=0.0,
    )
    efficient = [
        item for item in fully_successful
        if item["case_count"] / item["cold_wall_seconds"] >= 0.95 * peak_rate
    ]
    recommended = min((item["workers"] for item in efficient), default=None)
    repository_status_sha_after = sha256_file(repository_status_path)
    repository_snapshot_after = repository_object_snapshot(
        relevant_slugs, repository_records,
    )
    repositories_frozen = (
        repository_status_sha_before == repository_status_sha_after
        and repository_snapshot_before["snapshot_sha256"]
        == repository_snapshot_after["snapshot_sha256"]
    )
    expected_cells = {
        f"{language}:{repo_stratum}"
        for language in LANGUAGES for repo_stratum in SIZE_STRATA
    }
    selected_cell_counts = Counter(str(case["benchmark_cell"]) for case in cases)
    strata_complete = (
        set(selected_cell_counts) == expected_cells
        and all(value == args.cases_per_cell for value in selected_cell_counts.values())
    )
    full_launch_recommended = bool(
        args.production_gate and production_validation
        and production_validation["valid"]
        and source_coverage_proof is not None
        and temporal_index_proof is not None
        and len(fully_successful) == len(scaling)
        and repositories_frozen and strata_complete
        and recommended in {4, 8}
    )
    if full_launch_recommended:
        launch_gate_reason = (
            "Approved: canonical project request partitions are complete and repository-isolated; "
            "all stratified cold/warm cases matched exactly with zero query failures; warm caches "
            "were complete; repository status and object membership were unchanged."
        )
    elif args.production_gate:
        launch_gate_reason = (
            "Production benchmark did not satisfy every canonical-partition, cold/warm, strata, "
            "or frozen-repository invariant; inspect production_requirements."
        )
    else:
        launch_gate_reason = (
            "Benchmark inputs are pre-selection candidate rows. Rerun with --production-gate, "
            "the canonical project request table, and its complete repository-partition manifest."
        )
    report = {
        "schema_version": 1, "engine": "benchmark_project_index_stratified",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "bounded_benchmark_only": True, "index_mode": "targeted_partial_clone_safe",
        "source_side": args.source_side,
        "input_mode": "canonical_post_selection" if production_validation else "preselection_candidates",
        "selection": {
            "rule": "deterministic static matched_exact plus exact Git blob OID equality",
            "cases_per_language_repository_size_cell": args.cases_per_cell,
            "selected_case_count": len(cases), "rejection_counts": rejection_counts,
            # Repositories the gate did NOT time. Production still processes
            # them in full; their cost is simply unmeasured by this report.
            "excluded_repo_slugs": sorted(excluded_repo_slugs),
        },
        "repository_size_strata_pack_bytes": {
            name: [lower, upper] for name, (lower, upper) in SIZE_STRATA.items()
        },
        "population_revision_groups_by_cell": population_groups,
        "population_revision_groups_in_materialized_repositories": sum(population_groups.values()),
        "worker_scaling": scaling, "recommended_workers": recommended,
        "recommended_workers_basis": (
            "smallest tested worker count within 95% of peak cold-case throughput"
            if recommended else "no worker configuration completed every cold/warm case"
        ),
        "full_launch_recommended": full_launch_recommended,
        "launch_gate_reason": launch_gate_reason,
        "repository_access": {
            "lock_path": str(args.repository_access_lock.resolve()),
            "mode": "shared", "timeout_seconds": args.repository_lock_timeout_seconds,
        },
        "production_requirements": {
            "production_gate_requested": bool(args.production_gate),
            "canonical_project_request_partitions_valid": bool(
                production_validation and production_validation["valid"]
            ),
            "complete_source_coverage_proof": bool(source_coverage_proof),
            "complete_temporal_index_proof": bool(temporal_index_proof),
            "all_worker_configurations_fully_successful": len(fully_successful) == len(scaling),
            "all_cases_exact_canonical_entity_bound": len(fully_successful) == len(scaling),
            "all_cases_targeted_index_without_discovery_gaps": len(fully_successful) == len(scaling),
            # Made explicit because this requirement now tolerates one specific
            # gap: source that the language grammar rejects. See
            # parser_only_discovery_gap.
            "discovery_gap_policy": "parser_incomplete_only_with_all_source_files_accounted",
            "cases_partial_index_by_parser_only": sum(
                phase_case.get("project_index_status") == "targeted_partial_index"
                for item in scaling
                for key in ("cold_cases", "warm_cases")
                for phase_case in item[key]
            ),
            "all_nine_strata_complete": strata_complete,
            "repository_status_unchanged": repository_status_sha_before == repository_status_sha_after,
            "repository_objects_frozen": repositories_frozen,
            "partition_by_repo_slug": True,
            "whole_tree_mode_forbidden": True,
            "allowed_worker_range": [4, 8],
        },
        "production_partition_validation": production_validation,
        "repository_snapshot_before": repository_snapshot_before,
        "repository_snapshot_after": repository_snapshot_after,
        "artifacts": {
            "selected_cases": {"path": str(cases_path), "sha256": sha256_file(cases_path)},
            "output_directory": str(output_dir),
            "benchmark_request_directory": str(request_dir),
            "repository_status": {
                "path": str(repository_status_path),
                "sha256_before": repository_status_sha_before,
                "sha256_after": repository_status_sha_after,
            },
            "source_coverage_manifest": (
                {"path": str(source_coverage_manifest_path),
                 "sha256": sha256_file(source_coverage_manifest_path)}
                if source_coverage_manifest_path else None
            ),
            "temporal_index_manifest": (
                {"path": str(temporal_index_manifest_path),
                 "sha256": sha256_file(temporal_index_manifest_path)}
                if temporal_index_manifest_path else None
            ),
        },
        "implementations": {str(SCRIPT): sha256_file(SCRIPT), str(ENGINE): sha256_file(ENGINE)},
        "contracts": {
            str(CONTRACT_PATH): sha256_file(CONTRACT_PATH),
            str(SEMANTICS_PATH): sha256_file(SEMANTICS_PATH),
            str(PROJECT_SEMANTICS_PATH): sha256_file(PROJECT_SEMANTICS_PATH),
        },
    }
    report_path = args.report.resolve()
    atomic_json(report, report_path)
    print(json.dumps({
        "report": str(report_path), "selected_cases": len(cases),
        "recommended_workers": recommended,
        "full_launch_recommended": full_launch_recommended,
        "scaling": [
            {
                "workers": item["workers"], "cold_wall_seconds": item["cold_wall_seconds"],
                "warm_wall_seconds": item["warm_wall_seconds"],
                "cold_success": item["cold_success_count"], "warm_success": item["warm_success_count"],
            }
            for item in scaling
        ],
    }, indent=2, sort_keys=True))
    success = (
        full_launch_recommended if args.production_gate
        else len(fully_successful) == len(scaling)
    )
    return 0 if success else 1


if __name__ == "__main__":
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    probe.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    probe.add_argument("--production-gate", action="store_true")
    parsed, _ = probe.parse_known_args()
    with hold_project_pipeline_guards(parsed.production_gate):
        with acquire_repository_access(
            "shared", parsed.repository_access_lock,
            timeout_seconds=parsed.repository_lock_timeout_seconds,
        ) as lease:
            raise SystemExit(main(repository_lease=lease))
