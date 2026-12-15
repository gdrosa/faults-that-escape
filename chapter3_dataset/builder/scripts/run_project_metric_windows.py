#!/usr/bin/env python3
"""Run the faulty project pass as independent revision-group windows.

One engine per partition serialises every repository inside it, so a partition
dominated by a single huge repository sets the wall clock for the whole
production no matter how many partition workers run: shard-025 is 66%
apache/incubator-doris and advances at ~450 rows/h while small partitions
finish at 15,000 rows/h.  Revision groups are computed independently of one
another, so this splits each partition's *remaining* groups into fixed windows
and runs the windows concurrently.

Each window writes to its own sub-directory because the engine picks its next
part-file number when it starts, so two engines sharing an output directory
would overwrite each other.  Windows are merged back into the partition
directory afterwards.  Windows start after the group prefix already proven by
existing manifests; a chunk that was killed before writing its manifest can
still have flushed rows past that prefix, so the merge drops rows whose
request key is already present rather than emitting duplicates.

Concurrency, the repository lease and the pipeline guard are acquired exactly
as run_project_metric_partitions.py does, and the engine itself is unchanged.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    RepositoryAccessLease,
    acquire_repository_access,
    hold_project_pipeline_guards,
)
from run_project_metric_partitions import discover, count_revision_groups

SCRIPT = Path(__file__).resolve()
ENGINE = SCRIPT.with_name("project_source_index.py")


def proven_group_intervals(partition_dir: Path, total_groups: int) -> list[tuple[int, int]]:
    """Half-open group ranges already proven by a manifest, merged.

    Coverage is tracked as intervals rather than a prefix so the window size can
    change between runs: a run with a different --window produces different
    directory names, and matching by name alone would silently recompute work
    that is already on disk.
    """
    spans: list[tuple[int, int]] = []
    manifests = list(partition_dir.glob("run-*.manifest.json"))
    for window_dir in partition_dir.iterdir():
        if window_dir.is_dir() and window_dir.name.startswith("w"):
            manifests.extend(window_dir.glob("run-*.manifest.json"))
    for path in manifests:
        selection = json.loads(path.read_text(encoding="utf-8"))["selection"]
        start = selection["start_group"]
        if selection["limit_revisions"] is None:
            return [(0, total_groups)] if start == 0 else spans
        spans.append((start, min(start + selection["limit_revisions"], total_groups)))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def uncovered_gaps(covered: Sequence[tuple[int, int]], total_groups: int) -> list[tuple[int, int]]:
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for start, end in covered:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < total_groups:
        gaps.append((cursor, total_groups))
    return gaps


def run_window(
    task: dict[str, Any], *, source_side: str, repository_status: Path, cache_dir: Path,
    shard_size: int, source_coverage_manifest: Path, temporal_index_manifest: Path,
    targeted_max_query_matches: int, targeted_max_iterations: int,
    lock_environment: dict[str, str], lock_pass_fds: tuple[int, ...],
) -> dict[str, Any]:
    output_dir = task["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ENGINE), "--input", str(task["input"]),
        "--repository-status", str(repository_status), "--cache-dir", str(cache_dir),
        "--output-dir", str(output_dir), "--source-side", source_side,
        "--index-mode", "targeted", "--shard-size", str(shard_size),
        "--targeted-max-query-matches", str(targeted_max_query_matches),
        "--targeted-max-iterations", str(targeted_max_iterations),
        "--resume", "--full-pass",
        "--require-complete-source-coverage",
        "--source-coverage-manifest", str(source_coverage_manifest),
        "--require-temporal-index",
        "--temporal-index-manifest", str(temporal_index_manifest),
        "--start-group", str(task["start"]), "--limit-revisions", str(task["length"]),
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command, capture_output=True, text=True, check=False,
        env=lock_environment, pass_fds=lock_pass_fds,
    )
    if completed.returncode != 0:
        (output_dir / "engine.stderr.log").write_text(completed.stderr, encoding="utf-8")
    return {
        "partition": task["name"], "start": task["start"], "length": task["length"],
        "exit_code": completed.returncode, "wall_seconds": time.monotonic() - started,
    }


def request_keys(paths: Sequence[Path]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                keys.add((row.get("extraction_request_id"), row.get("source_side")))
    return keys


def merge_windows(partition_dir: Path) -> dict[str, int]:
    """Fold window sub-directories into the partition directory."""
    windows = sorted(d for d in partition_dir.iterdir() if d.is_dir() and d.name.startswith("w"))
    if not windows:
        return {"moved_rows": 0, "dropped_duplicates": 0}
    existing = sorted(partition_dir.glob("part-*.jsonl"))
    seen = request_keys(existing)
    next_part = max([int(p.stem.rsplit("-", 1)[-1]) for p in existing] or [-1]) + 1
    moved = dropped = 0
    for window in windows:
        for part in sorted(window.glob("part-*.jsonl")):
            kept: list[str] = []
            with part.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    key = (row.get("extraction_request_id"), row.get("source_side"))
                    if key in seen:
                        dropped += 1
                        continue
                    seen.add(key)
                    kept.append(line)
            if kept:
                target = partition_dir / f"part-{next_part:06d}.jsonl"
                target.write_text("".join(kept), encoding="utf-8")
                next_part += 1
                moved += len(kept)
        if not list(partition_dir.glob("run-*.manifest.json")):
            for manifest in sorted(window.glob("run-*.manifest.json"))[:1]:
                (partition_dir / manifest.name).write_text(
                    manifest.read_text(encoding="utf-8"), encoding="utf-8")
        for path in sorted(window.iterdir()):
            if path.is_file():
                path.unlink()
        window.rmdir()
    return {"moved_rows": moved, "dropped_duplicates": dropped}


def main(argv: Sequence[str] | None = None, repository_lease: RepositoryAccessLease | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--repository-status", type=Path,
                        default=Path("data/interim/repository_materialization_status.parquet"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/interim/project_index_cache"))
    parser.add_argument("--source-coverage-manifest", type=Path, required=True)
    parser.add_argument("--temporal-index-manifest", type=Path, required=True)
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--targeted-max-query-matches", type=int, default=5000)
    parser.add_argument("--targeted-max-iterations", type=int, default=8)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--limit-windows", type=int, help="smoke-test escape hatch")
    parser.add_argument(
        "--defer-partition", action="append", default=[],
        help="partition index to schedule last (repeatable); the rows are still\n"
             "produced, so completeness is preserved, but everything else\n"
             "finishes first and stopping early stays a live option",
    )
    parser.add_argument("--repository-access-lock", type=Path, default=DEFAULT_REPOSITORY_ACCESS_LOCK)
    parser.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    args = parser.parse_args(argv)

    output_root = args.output_root.resolve()
    partitions = discover(args.input_dir.resolve())
    tasks: list[dict[str, Any]] = []
    plan: list[dict[str, Any]] = []
    for index, total, path in partitions:
        name = f"shard-{index:03d}-of-{total:03d}"
        partition_dir = output_root / name
        groups = count_revision_groups(path, args.repository_status.resolve(), args.source_side)
        covered = proven_group_intervals(partition_dir, groups) if partition_dir.is_dir() else []
        gaps = uncovered_gaps(covered, groups)
        done = groups - sum(end - start for start, end in gaps)
        plan.append({"partition": name, "groups": groups, "proven_groups": done,
                     "gaps": [list(gap) for gap in gaps]})
        for gap_start, gap_end in gaps:
            for start in range(gap_start, gap_end, args.window):
                window_dir = partition_dir / f"w{start:06d}"
                # A window killed before it wrote its manifest leaves parts the
                # engine refuses to resume from ("project shards have no
                # provenance manifest"), which would wedge it forever.  Drop
                # them: unmanifested rows cannot prove which run produced them.
                for orphan in window_dir.glob("part-*.jsonl"):
                    orphan.unlink()
                tasks.append({
                    "name": name, "input": path, "start": start,
                    "length": min(args.window, gap_end - start),
                    "output_dir": window_dir,
                })
    # Round-robin across partitions, biggest first.  Concentrating every worker
    # on one partition measured 1,600 rows/h on gradle with six engines against
    # 1,368 rows/h with a single engine: engines indexing the same repository
    # concurrently contend, while the same six spread over six partitions ran at
    # 6,000-8,000 rows/h.  Taking one window per partition per round keeps the
    # workers on distinct repositories while still starting the longest
    # partitions first, so they never form a tail.
    remaining = {item["partition"]: item["groups"] - item["proven_groups"] for item in plan}
    by_partition: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        by_partition.setdefault(task["name"], []).append(task)
    for queue in by_partition.values():
        queue.sort(key=lambda t: t["start"])
    deferred = {f"{int(value):03d}" for value in args.defer_partition}
    order = sorted(
        by_partition,
        key=lambda name: (name.split("-")[1] in deferred, -remaining[name]),
    )
    front = [name for name in order if name.split("-")[1] not in deferred]
    back = [name for name in order if name.split("-")[1] in deferred]
    tasks = []
    for group in (front, back):
        while any(by_partition[name] for name in group):
            for name in group:
                if by_partition[name]:
                    tasks.append(by_partition[name].pop(0))

    if args.limit_windows is not None:
        tasks = tasks[:args.limit_windows]

    results: list[dict[str, Any]] = []
    if not args.merge_only and tasks:
        assert repository_lease is not None
        environment = repository_lease.child_environment()
        pass_fds = repository_lease.child_pass_fds()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = [
                pool.submit(
                    run_window, task, source_side=args.source_side,
                    repository_status=args.repository_status.resolve(),
                    cache_dir=args.cache_dir.resolve(), shard_size=args.shard_size,
                    source_coverage_manifest=args.source_coverage_manifest.resolve(),
                    temporal_index_manifest=args.temporal_index_manifest.resolve(),
                    targeted_max_query_matches=args.targeted_max_query_matches,
                    targeted_max_iterations=args.targeted_max_iterations,
                    lock_environment=environment, lock_pass_fds=pass_fds,
                )
                for task in tasks
            ]
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())

    failed_windows = [r for r in results if r["exit_code"] != 0]
    merges: dict[str, dict[str, int]] = {}
    if args.merge_only or not failed_windows:
        for index, total, _ in partitions:
            name = f"shard-{index:03d}-of-{total:03d}"
            directory = output_root / name
            if directory.is_dir():
                merges[name] = merge_windows(directory)

    report = {
        "schema_version": 1, "source_side": args.source_side,
        "window": args.window, "max_workers": args.max_workers,
        "plan": plan, "windows_run": len(results),
        "windows_failed": failed_windows,
        "merges": merges,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    failed = len(report["windows_failed"])
    print(f"finestre eseguite={len(results)} fallite={failed} "
          f"righe unite={sum(m['moved_rows'] for m in merges.values())} "
          f"duplicati scartati={sum(m['dropped_duplicates'] for m in merges.values())}")
    return 1 if failed else 0


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--repository-access-lock", type=Path, default=DEFAULT_REPOSITORY_ACCESS_LOCK)
    pre.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    pre.add_argument("--merge-only", action="store_true")
    known, _ = pre.parse_known_args()
    if known.merge_only:
        raise SystemExit(main())
    with hold_project_pipeline_guards(True):
        with acquire_repository_access(
            "shared", known.repository_access_lock,
            timeout_seconds=known.repository_lock_timeout_seconds,
        ) as lease:
            raise SystemExit(main(repository_lease=lease))
