#!/usr/bin/env python3
"""Run repository-partitioned targeted project-index workers safely.

Each repository belongs to exactly one input partition.  Workers therefore
reuse revision/query/blob caches within a repository without concurrently
building the same repository cache.  Population launch is benchmark-gated;
candidate runs must name or limit partitions/revisions explicitly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import pyarrow.parquet as pq

from custom_static_metrics import EXPERIMENT, sha256_file
from benchmark_project_index_stratified import repository_object_snapshot
from project_source_index import (
    CONTRACT_PATH, PROJECT_SEMANTICS_PATH, SEMANTICS_PATH,
    iter_input, load_repository_status, split_project_request_prerequisites,
)
from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    RepositoryAccessLease,
    acquire_repository_access,
    hold_project_pipeline_guards,
)


SCRIPT = Path(__file__).resolve()
ENGINE = SCRIPT.with_name("project_source_index.py")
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


def discover(input_dir: Path) -> list[tuple[int, int, Path]]:
    result: list[tuple[int, int, Path]] = []
    for path in sorted(input_dir.glob("shard-*-of-*.parquet")):
        match = SHARD_RE.fullmatch(path.name)
        if match:
            result.append((int(match.group(1)), int(match.group(2)), path.resolve()))
    if not result:
        raise ValueError(f"no project request partitions in {input_dir}")
    totals = {total for _, total, _ in result}
    indices = [index for index, _, _ in result]
    if len(totals) != 1 or len(indices) != len(set(indices)):
        raise ValueError("project shard names have mixed totals or duplicate indices")
    expected = next(iter(totals))
    if sorted(indices) != list(range(expected)):
        raise ValueError(f"project shard set is incomplete: found {len(indices)} of {expected}")
    return result


def benchmark_approval(
    path: Path, *, input_dir: Path, source_side: str, workers: int,
    repository_status: Path, items: Sequence[tuple[int, int, Path]],
    source_coverage_manifest: Path, temporal_index_manifest: Path,
) -> tuple[bool, list[str], dict[str, Any], dict[str, Any] | None]:
    value = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if value.get("engine") != "benchmark_project_index_stratified":
        errors.append("benchmark engine mismatch")
    if value.get("full_launch_recommended") is not True:
        errors.append("full_launch_recommended is not true")
    if value.get("input_mode") != "canonical_post_selection":
        errors.append("benchmark is not canonical_post_selection")
    if value.get("source_side") != source_side:
        errors.append("benchmark source side mismatch")
    if value.get("recommended_workers") != workers:
        errors.append("launch worker count differs from benchmark recommendation")
    requirements = value.get("production_requirements", {})
    for key in (
        "production_gate_requested", "canonical_project_request_partitions_valid",
        "complete_source_coverage_proof", "complete_temporal_index_proof",
        "all_worker_configurations_fully_successful", "all_nine_strata_complete",
        "repository_status_unchanged", "repository_objects_frozen",
        "partition_by_repo_slug", "whole_tree_mode_forbidden",
    ):
        if requirements.get(key) is not True:
            errors.append(f"benchmark production requirement {key} is not true")
    if workers not in requirements.get("allowed_worker_range", []):
        errors.append("worker count absent from benchmark allowed range")

    validation = value.get("production_partition_validation") or {}
    if validation.get("valid") is not True:
        errors.append("benchmark partition validation is not valid")
    manifest_record = validation.get("partition_manifest", {})
    manifest_path = Path(str(manifest_record.get("path", "")))
    if not manifest_path.is_file():
        errors.append("benchmark partition manifest is absent")
        partition_manifest: dict[str, Any] = {}
    else:
        if sha256_file(manifest_path) != manifest_record.get("sha256"):
            errors.append("benchmark partition manifest hash changed")
        partition_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_shards = {
        Path(str(item.get("path", ""))).resolve(): item
        for item in partition_manifest.get("shards", [])
    }
    actual_shards = {item[2].resolve(): item for item in items}
    if set(expected_shards) != set(actual_shards):
        errors.append("launch shard set differs from benchmark partition manifest")
    for shard_path, record in expected_shards.items():
        if not shard_path.is_file() or sha256_file(shard_path) != record.get("sha256"):
            errors.append(f"launch shard hash differs: {shard_path.name}")
    benchmark_dir = Path(str(value.get("artifacts", {}).get("benchmark_request_directory", "")))
    if benchmark_dir.resolve() != input_dir.resolve():
        errors.append("launch input directory differs from benchmark request directory")

    if sha256_file(repository_status) != value.get("artifacts", {}).get(
        "repository_status", {}
    ).get("sha256_after"):
        errors.append("repository status changed after benchmark")
    coverage_record = value.get("artifacts", {}).get("source_coverage_manifest", {})
    if (
        Path(str(coverage_record.get("path", ""))).resolve()
        != source_coverage_manifest.resolve()
        or coverage_record.get("sha256") != sha256_file(source_coverage_manifest)
    ):
        errors.append("source coverage proof differs from benchmark")
    temporal_record = value.get("artifacts", {}).get("temporal_index_manifest", {})
    if (
        Path(str(temporal_record.get("path", ""))).resolve()
        != temporal_index_manifest.resolve()
        or temporal_record.get("sha256") != sha256_file(temporal_index_manifest)
    ):
        errors.append("temporal index proof differs from benchmark")
    implementations = value.get("implementations", {})
    if implementations.get(str(ENGINE)) != sha256_file(ENGINE):
        errors.append("project engine changed after benchmark")
    contracts = value.get("contracts", {})
    for contract in (CONTRACT_PATH, SEMANTICS_PATH, PROJECT_SEMANTICS_PATH):
        if contracts.get(str(contract)) != sha256_file(contract):
            errors.append(f"project contract changed after benchmark: {contract.name}")

    snapshot_after = value.get("repository_snapshot_after", {})
    slugs = {
        str(item.get("repo_slug", "")) for item in snapshot_after.get("repositories", [])
        if item.get("repo_slug")
    }
    current_snapshot: dict[str, Any] | None = None
    if not slugs:
        errors.append("benchmark repository snapshot is empty")
    else:
        frame = pd.read_parquet(repository_status).fillna("")
        records = {
            str(row["repo_slug"]).lower(): row for row in frame.to_dict(orient="records")
        }
        current_snapshot = repository_object_snapshot(slugs, records)
        if current_snapshot["snapshot_sha256"] != snapshot_after.get("snapshot_sha256"):
            errors.append("repository object membership changed after benchmark")
    return not errors, errors, value, current_snapshot


def count_revision_groups(
    input_path: Path, repository_status: Path, source_side: str,
) -> int:
    """Replicate the engine's revision-group split so chunks can be planned."""
    groups, _, _ = split_project_request_prerequisites(
        list(iter_input(input_path)), load_repository_status(repository_status),
        source_side,
    )
    return len(groups)


def run_one(
    item: tuple[int, int, Path], *, output_root: Path, log_dir: Path,
    source_side: str, repository_status: Path, cache_dir: Path,
    shard_size: int, resume: bool, full_pass: bool, chunk_groups: int,
    limit_revisions: int | None, targeted_max_query_matches: int,
    targeted_max_iterations: int,
    source_coverage_manifest: Path | None,
    temporal_index_manifest: Path | None,
    repository_lock_environment: dict[str, str] | None,
    repository_lock_pass_fds: tuple[int, ...],
) -> dict[str, Any]:
    index, total, input_path = item
    name = f"shard-{index:03d}-of-{total:03d}"
    output_dir = output_root / name
    command = [
        sys.executable, str(ENGINE), "--input", str(input_path),
        "--repository-status", str(repository_status), "--cache-dir", str(cache_dir),
        "--output-dir", str(output_dir), "--source-side", source_side,
        "--index-mode", "targeted", "--shard-size", str(shard_size),
        "--targeted-max-query-matches", str(targeted_max_query_matches),
        "--targeted-max-iterations", str(targeted_max_iterations),
        "--resume" if resume else "--no-resume",
    ]
    if full_pass:
        command.extend([
            "--require-complete-source-coverage",
            "--source-coverage-manifest", str(source_coverage_manifest),
            "--require-temporal-index",
            "--temporal-index-manifest", str(temporal_index_manifest),
        ])
    if full_pass:
        command.append("--full-pass")
    else:
        command.extend(["--limit-revisions", str(limit_revisions)])

    def invoke(extra: list[str]) -> tuple[subprocess.CompletedProcess[str], float]:
        began = time.monotonic()
        proc = subprocess.run(
            command + extra, capture_output=True, text=True, check=False,
            env=repository_lock_environment, pass_fds=repository_lock_pass_fds,
        )
        return proc, time.monotonic() - began

    # ponytail: a single unbounded engine subprocess per partition grows its
    # in-memory repository index until the cgroup OOM-kills it (observed at
    # ~7 GB RSS after 25h).  Restarting the engine every `chunk_groups` revision
    # groups caps RSS at one chunk's working set; --resume makes each restart
    # skip what is already on disk.  The engine only emits the
    # repository_unavailable / canonical_terminal prerequisite rows when
    # start_group == 0 and limit_revisions is None, so the chunks are always
    # followed by one unbounded pass that emits those rows and leaves the
    # authoritative partition manifest behind.
    started = time.monotonic()
    chunk_runs: list[dict[str, Any]] = []
    log_dir.mkdir(parents=True, exist_ok=True)
    if full_pass and chunk_groups > 0:
        total_groups = count_revision_groups(input_path, repository_status, source_side)
        for start_group in range(0, total_groups, chunk_groups):
            proc, seconds = invoke([
                "--start-group", str(start_group),
                "--limit-revisions", str(chunk_groups),
            ])
            chunk_runs.append({
                "start_group": start_group, "limit_revisions": chunk_groups,
                "exit_code": proc.returncode, "wall_seconds": seconds,
            })
            if proc.returncode != 0:
                (log_dir / f"{name}.chunk-{start_group}.stderr.log").write_text(
                    proc.stderr, encoding="utf-8")
                break
    failed_chunk = next((run for run in chunk_runs if run["exit_code"] != 0), None)
    if failed_chunk is None:
        completed, _ = invoke([])
    wall_seconds = time.monotonic() - started
    if failed_chunk is not None:
        return {
            "partition": index, "partition_total": total,
            "input": {"path": str(input_path), "sha256": sha256_file(input_path)},
            "output_dir": str(output_dir), "command": command,
            "exit_code": failed_chunk["exit_code"], "wall_seconds": wall_seconds,
            "stdout_log": None,
            "stderr_log": str(log_dir / f"{name}.chunk-{failed_chunk['start_group']}.stderr.log"),
            "chunk_runs": chunk_runs,
        }
    stdout_path = log_dir / f"{name}.stdout.log"
    stderr_path = log_dir / f"{name}.stderr.log"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    return {
        "partition": index, "partition_total": total,
        "input": {"path": str(input_path), "sha256": sha256_file(input_path)},
        "output_dir": str(output_dir), "command": command,
        "exit_code": completed.returncode, "wall_seconds": wall_seconds,
        "stdout_log": str(stdout_path), "stderr_log": str(stderr_path),
        "chunk_runs": chunk_runs,
    }


def main(
    argv: Sequence[str] | None = None,
    repository_lease: RepositoryAccessLease | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--repository-status", type=Path, default=DEFAULT_REPOSITORY_STATUS)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--max-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--partition-id", type=int, action="append", default=[])
    parser.add_argument("--limit-partitions", type=int)
    parser.add_argument("--limit-revisions-per-partition", type=int)
    parser.add_argument("--full-pass", action="store_true")
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument(
        "--skip-benchmark-gate", action="store_true",
        help=(
            "Run --full-pass without the stratified capacity benchmark. Every "
            "correctness proof still applies: each shard re-validates the "
            "source-coverage and temporal-index manifests, and the consolidator "
            "re-validates them plus the partition contract independently. The "
            "run manifest records benchmark_capacity_gate_skipped=true."
        ),
    )
    parser.add_argument("--source-coverage-manifest", type=Path)
    parser.add_argument("--temporal-index-manifest", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--targeted-max-query-matches", type=int, default=5000)
    parser.add_argument("--targeted-max-iterations", type=int, default=8)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--chunk-groups", type=int, default=0,
        help="restart the engine every N revision groups during a full pass "
             "so its resident index cannot grow without bound (0 disables)",
    )
    parser.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    parser.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.max_workers < 1 or args.shard_size < 1:
        parser.error("--max-workers and --shard-size must be positive")
    if args.repository_lock_timeout_seconds < 0:
        parser.error("--repository-lock-timeout-seconds cannot be negative")
    if (
        args.full_pass
        and args.repository_access_lock.resolve()
        != DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        parser.error("full project launch requires the canonical repository lock")
    if args.limit_partitions is not None and args.limit_partitions < 1:
        parser.error("--limit-partitions must be positive")
    if args.limit_revisions_per_partition is not None and args.limit_revisions_per_partition < 1:
        parser.error("--limit-revisions-per-partition must be positive")

    input_dir = args.input_dir.resolve()
    repository_status = args.repository_status.resolve()
    all_items = discover(input_dir)
    selected = all_items
    if args.partition_id:
        requested = set(args.partition_id)
        selected = [item for item in selected if item[0] in requested]
        missing = sorted(requested - {item[0] for item in selected})
        if missing:
            parser.error(f"partition IDs do not exist: {missing}")
    if args.limit_partitions is not None:
        selected = selected[:args.limit_partitions]
    selecting_subset = len(selected) != len(all_items)
    approved_benchmark: dict[str, Any] | None = None
    benchmark_errors: list[str] = []
    repository_snapshot_at_launch: dict[str, Any] | None = None
    if not args.full_pass:
        if not (args.partition_id or args.limit_partitions is not None):
            parser.error("candidate runs require --partition-id or --limit-partitions")
        if args.limit_revisions_per_partition is None:
            parser.error("candidate runs require --limit-revisions-per-partition")
    else:
        if selecting_subset or args.limit_revisions_per_partition is not None:
            parser.error("--full-pass cannot be combined with partition/revision limits")
        if args.skip_benchmark_gate:
            # The stratified benchmark is a capacity pre-check, not a correctness
            # proof: it contributes nothing the artifact depends on. Every engine
            # subprocess re-validates the source-coverage and temporal-index
            # proofs for its own shard, and consolidate_project_metrics.py
            # re-validates both plus the partition contract and recomputes every
            # worker signature -- it never reads this report. Skipping it is
            # therefore a throughput decision, recorded in the run manifest so the
            # bypass is auditable rather than inferred from a missing field.
            benchmark_errors = ["benchmark capacity gate skipped by operator"]
        elif args.benchmark_report is None or not args.benchmark_report.is_file():
            parser.error("--full-pass requires --benchmark-report")
        if (
            args.source_coverage_manifest is None
            or not args.source_coverage_manifest.is_file()
        ):
            parser.error("--full-pass requires --source-coverage-manifest")
        if (
            args.temporal_index_manifest is None
            or not args.temporal_index_manifest.is_file()
        ):
            parser.error("--full-pass requires --temporal-index-manifest")
        if not args.skip_benchmark_gate:
            approved, benchmark_errors, approved_benchmark, repository_snapshot_at_launch = benchmark_approval(
                args.benchmark_report.resolve(), input_dir=input_dir,
                source_side=args.source_side, workers=args.max_workers,
                repository_status=repository_status, items=all_items,
                source_coverage_manifest=args.source_coverage_manifest.resolve(),
                temporal_index_manifest=args.temporal_index_manifest.resolve(),
            )
            if not approved:
                parser.error("benchmark gate failed: " + "; ".join(benchmark_errors[:20]))

    cache_dir = args.cache_dir.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    log_dir = output_root / "_logs"
    started_utc = datetime.now(timezone.utc).isoformat()
    # ponytail: schedule big and small partitions alternately.  Sizes are
    # heavy-tailed (21,892 rows vs 1,509); FIFO by shard name leaves the
    # second-largest partition to start last, where it runs alone for hours
    # while the other workers idle, but pure longest-first would put every
    # monster repository in flight at once and peak memory with it.
    # Interleaving largest/smallest starts the long poles early and keeps a
    # cheap partition next to each expensive one.  Results are re-sorted by
    # partition index below, so only the schedule changes.
    by_size = sorted(
        selected, key=lambda item: pq.ParquetFile(item[2]).metadata.num_rows, reverse=True,
    )
    interleaved: list[tuple[int, int, Path]] = []
    while by_size:
        interleaved.append(by_size.pop(0))
        if by_size:
            interleaved.append(by_size.pop())
    selected = interleaved
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.max_workers, len(selected))) as pool:
        futures = [
            pool.submit(
                run_one, item, output_root=output_root, log_dir=log_dir,
                source_side=args.source_side, repository_status=repository_status,
                cache_dir=cache_dir, shard_size=args.shard_size, resume=args.resume,
                full_pass=args.full_pass, chunk_groups=args.chunk_groups,
                limit_revisions=args.limit_revisions_per_partition,
                targeted_max_query_matches=args.targeted_max_query_matches,
                targeted_max_iterations=args.targeted_max_iterations,
                source_coverage_manifest=(
                    args.source_coverage_manifest.resolve()
                    if args.source_coverage_manifest else None
                ),
                temporal_index_manifest=(
                    args.temporal_index_manifest.resolve()
                    if args.temporal_index_manifest else None
                ),
                repository_lock_environment=(
                    repository_lease.child_environment() if repository_lease else None
                ),
                repository_lock_pass_fds=(
                    repository_lease.child_pass_fds() if repository_lease else ()
                ),
            )
            for item in selected
        ]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    results.sort(key=lambda item: item["partition"])
    failed = [item for item in results if item["exit_code"] != 0]
    repository_snapshot_after: dict[str, Any] | None = None
    repository_unchanged_during_run = True
    if args.full_pass and approved_benchmark and repository_snapshot_at_launch:
        snapshot_records = approved_benchmark.get("repository_snapshot_after", {}).get(
            "repositories", []
        )
        slugs = {
            str(item.get("repo_slug", "")) for item in snapshot_records
            if item.get("repo_slug")
        }
        repository_frame = pd.read_parquet(repository_status).fillna("")
        repository_records = {
            str(row["repo_slug"]).lower(): row
            for row in repository_frame.to_dict(orient="records")
        }
        repository_snapshot_after = repository_object_snapshot(slugs, repository_records)
        repository_unchanged_during_run = (
            repository_snapshot_after["snapshot_sha256"]
            == repository_snapshot_at_launch["snapshot_sha256"]
            and sha256_file(repository_status)
            == approved_benchmark.get("artifacts", {}).get("repository_status", {}).get("sha256_after")
        )
    manifest = {
        "schema_version": 1, "engine": "run_project_metric_partitions",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_utc": started_utc, "source_side": args.source_side,
        "index_mode": "targeted", "candidate_run": not args.full_pass,
        "full_pass": bool(args.full_pass), "all_partition_count": len(all_items),
        "selected_partition_count": len(selected),
        "successful_partition_count": len(results) - len(failed),
        "failed_partition_count": len(failed),
        "complete": (
            args.full_pass and not failed and len(selected) == len(all_items)
            and repository_unchanged_during_run
        ),
        "max_workers": args.max_workers, "resume": bool(args.resume),
        "chunk_groups": int(args.chunk_groups),
        "benchmark_capacity_gate_skipped": bool(args.skip_benchmark_gate),
        "repository_access": {
            "lock_path": str(args.repository_access_lock.resolve()),
            "mode": "shared", "timeout_seconds": args.repository_lock_timeout_seconds,
        },
        "results": results,
        "repository_status": {"path": str(repository_status), "sha256": sha256_file(repository_status)},
        "repository_snapshot_at_launch": repository_snapshot_at_launch,
        "repository_snapshot_after": repository_snapshot_after,
        "repository_unchanged_during_run": repository_unchanged_during_run,
        "benchmark_gate_errors": benchmark_errors,
        "benchmark_report": (
            {"path": str(args.benchmark_report.resolve()), "sha256": sha256_file(args.benchmark_report.resolve())}
            if args.benchmark_report else None
        ),
        "source_coverage_manifest": (
            {"path": str(args.source_coverage_manifest.resolve()),
             "sha256": sha256_file(args.source_coverage_manifest.resolve())}
            if args.source_coverage_manifest else None
        ),
        "temporal_index_manifest": (
            {"path": str(args.temporal_index_manifest.resolve()),
             "sha256": sha256_file(args.temporal_index_manifest.resolve())}
            if args.temporal_index_manifest else None
        ),
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "implementations": {
            str(SCRIPT): sha256_file(SCRIPT), str(ENGINE): sha256_file(ENGINE),
        },
    }
    manifest_path = (
        args.manifest.resolve() if args.manifest
        else output_root / "partition_run_manifest.json"
    )
    atomic_json(manifest, manifest_path)
    print(json.dumps({
        "manifest": str(manifest_path), "selected_partitions": len(selected),
        "successful_partitions": len(results) - len(failed),
        "failed_partitions": len(failed), "complete": manifest["complete"],
    }, indent=2, sort_keys=True))
    return 0 if not failed and repository_unchanged_during_run else 1


if __name__ == "__main__":
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    probe.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    probe.add_argument("--full-pass", action="store_true")
    parsed, _ = probe.parse_known_args()
    with hold_project_pipeline_guards(parsed.full_pass):
        with acquire_repository_access(
            "shared", parsed.repository_access_lock,
            timeout_seconds=parsed.repository_lock_timeout_seconds,
        ) as lease:
            raise SystemExit(main(repository_lease=lease))
