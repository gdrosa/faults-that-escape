#!/usr/bin/env python3
"""Benchmark-gated, deterministic, resumable process-metric production runner."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from consolidate_process_metrics import (
    DEFAULT_ENTITY_MANIFEST,
    DEFAULT_ENTITY_MAP,
    DEFAULT_MANIFEST as DEFAULT_CANONICAL_MANIFEST,
    DEFAULT_OUTPUT as DEFAULT_CANONICAL_OUTPUT,
    EXPECTED_ROWS,
    stable_id_hash,
    validate_entity_map,
)
from process_metrics import (
    DEFAULT_HISTORY_CACHE,
    DEFAULT_LEDGER,
    DEFAULT_METRIC_CONTRACT,
    DEFAULT_REPO_ROOT,
    DEFAULT_SEMANTICS,
    EXTRACTOR_ID,
    EXTRACTOR_VERSION,
    SCRIPT as ENGINE,
    sha256_file,
)
from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    RepositoryAccessLease,
    SCRIPT as REPOSITORY_LOCK_SCRIPT,
    acquire_repository_access,
    hold_noncooperating_writer_guards,
)


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
CONSOLIDATOR = SCRIPT.with_name("consolidate_process_metrics.py")
BENCHMARK_ENGINE = SCRIPT.with_name("benchmark_process_path_batches.py")
DEFAULT_OUTPUT_DIR = EXPERIMENT / "data/interim/process_metrics"
DEFAULT_LOG_DIR = EXPERIMENT / "logs/process_metrics"
DEFAULT_RUN_STATE = EXPERIMENT / "manifests/process_metric_production_run_state.json"
DEFAULT_RUN_MANIFEST = EXPERIMENT / "manifests/process_metric_shard_run.json"
DEFAULT_BENCHMARK = EXPERIMENT / "results/validation/process_metric_path_batch_benchmark.json"
SOURCE_LOCKS = (
    EXPERIMENT / "data/interim/source_resolution.lock",
    EXPERIMENT / "data/interim/fixed_source_resolution.lock",
)


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def assert_lock_idle(path: Path) -> None:
    if not path.exists():
        return
    handle = path.open("r")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"repository source resolver is still active: {path}") from exc
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        handle.close()


def ledger_population(path: Path, expected_rows: int) -> tuple[set[str], str]:
    frame = pd.read_parquet(path, columns=["row_id", "included_in_extractable_universe"])
    frame = frame[frame.included_in_extractable_universe.astype(bool)]
    ids = frame.row_id.astype(str)
    if len(frame) != expected_rows or ids.duplicated().any():
        raise RuntimeError("included ledger is not the expected unique process population")
    return set(ids), sha256_file(path)


def benchmark_approval(
    path: Path, *, ledger_hash: str, entity_hash: str, expected_rows: int,
    max_workers: int | None, shard_count: int = 64,
) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    expected = {
        "schema_version": 2,
        "engine": "benchmark_process_path_batches",
        "full_launch_recommended": True,
        "history_mode": "path-replay",
        "expected_dense_rows": expected_rows,
        "ledger_sha256": ledger_hash,
        "entity_map_sha256": entity_hash,
        "process_script_sha256": sha256_file(ENGINE),
        "semantics_sha256": sha256_file(DEFAULT_SEMANTICS),
        "metric_contract_sha256": sha256_file(DEFAULT_METRIC_CONTRACT),
        "benchmark_script_sha256": sha256_file(BENCHMARK_ENGINE),
        "understand_used": False,
        "released_numeric_metrics_used": False,
        "projected_shards": shard_count,
        "history_cache_initially_empty": True,
        "sample_extraction_manifest_current": True,
    }
    for key, wanted in expected.items():
        if value.get(key) != wanted:
            errors.append(f"benchmark {key} differs: {value.get(key)!r}")
    if max_workers is not None and max_workers not in value.get("allowed_outer_workers", []):
        errors.append("requested outer worker count was not approved by benchmark")
    thresholds = value.get("production_thresholds", {})
    if not thresholds or not all(item.get("passed") is True for item in thresholds.values()):
        errors.append("one or more production benchmark thresholds did not pass")
    if int(value.get("sample_completed", 0)) < 12:
        errors.append("path-batch benchmark has fewer than 12 completed strata")
    if errors:
        raise RuntimeError("benchmark does not approve production:\n- " + "\n- ".join(errors))
    return value


def run_fingerprint(
    *, ledger: Path, ledger_hash: str, entity_map: Path, entity_manifest: Path,
    entity_hash: str, benchmark: Path | None, shard_count: int,
    repository_access_lock: Path,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "extractor_id": EXTRACTOR_ID,
        "extractor_version": EXTRACTOR_VERSION,
        "history_mode": "path-replay",
        "shard_count": shard_count,
        "ledger": {"path": str(ledger), "sha256": ledger_hash},
        "entity_map": {"path": str(entity_map), "sha256": entity_hash},
        "entity_map_manifest": {
            "path": str(entity_manifest), "sha256": sha256_file(entity_manifest),
        },
        "benchmark": (
            {"path": str(benchmark), "sha256": sha256_file(benchmark)} if benchmark else None
        ),
        "repository_access": {
            "path": str(repository_access_lock.resolve()), "mode": "exclusive",
        },
        "implementations": {
            "extractor": sha256_file(ENGINE), "semantics": sha256_file(DEFAULT_SEMANTICS),
            "metric_contract": sha256_file(DEFAULT_METRIC_CONTRACT),
            "launcher": sha256_file(SCRIPT), "consolidator": sha256_file(CONSOLIDATOR),
            "repository_access_lock": sha256_file(REPOSITORY_LOCK_SCRIPT),
        },
    }


def load_or_create_state(path: Path, fingerprint: Mapping[str, Any], restart: bool) -> None:
    if path.is_file() and not restart:
        previous = json.loads(path.read_text(encoding="utf-8"))
        comparable = {key: value for key, value in previous.items() if key != "created_at_utc"}
        if comparable != dict(fingerprint):
            raise RuntimeError(
                "existing process run state has different code/input provenance; "
                "use --restart only after intentionally invalidating old checkpoints"
            )
        return
    atomic_json(path, {
        **fingerprint, "created_at_utc": datetime.now(timezone.utc).isoformat(),
    })


def completed_shard(
    index: int, count: int, output: Path, fingerprint: Mapping[str, Any],
) -> bool:
    parquet = output.with_suffix(".parquet")
    manifest_path = output.with_name(output.stem + ".manifest.json")
    if not parquet.is_file() or not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = {
        "complete": True, "shard_index": index, "shard_count": count,
        "history_mode": "path-replay",
        "script_sha256": fingerprint["implementations"]["extractor"],
        "semantics_sha256": fingerprint["implementations"]["semantics"],
        "metric_contract_sha256": fingerprint["implementations"]["metric_contract"],
        "ledger_sha256": fingerprint["ledger"]["sha256"],
        "entity_map_sha256": fingerprint["entity_map"]["sha256"],
    }
    if any(manifest.get(key) != value for key, value in checks.items()):
        raise RuntimeError(
            f"completed shard {index} has stale provenance; rerun the production command with --restart"
        )
    invariants = manifest.get("invariants", {})
    if (
        invariants.get("understand_used") is not False
        or invariants.get("released_numeric_metrics_used") is not False
    ):
        raise RuntimeError(f"completed shard {index} lacks tool/input exclusion attestations")
    if clean := str(manifest.get("output_parquet_sha256", "")):
        if clean != sha256_file(parquet):
            raise RuntimeError(f"completed shard {index} Parquet hash differs")
    else:
        raise RuntimeError(f"completed shard {index} manifest lacks Parquet hash")
    return True


def run_one(
    index: int, *, count: int, ledger: Path, repo_root: Path, entity_map: Path,
    history_cache: Path, output_dir: Path, log_dir: Path, engine_workers: int,
    checkpoint_every: int, restart: bool, repository_lease: RepositoryAccessLease,
) -> dict[str, Any]:
    stem = f"shard-{index:05d}-of-{count:05d}"
    output = output_dir / f"{stem}.jsonl"
    command = [
        sys.executable, str(ENGINE), "--ledger", str(ledger),
        "--repo-root", str(repo_root), "--entity-map", str(entity_map),
        "--history-mode", "path-replay", "--history-cache-dir", str(history_cache),
        "--repository-access-lock", str(repository_lease.path),
        "--shard-index", str(index), "--shard-count", str(count),
        "--workers", str(engine_workers), "--checkpoint-every", str(checkpoint_every),
        "--output", str(output),
    ]
    if restart:
        command.append("--force")
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path, stderr_path = log_dir / f"{stem}.stdout.log", log_dir / f"{stem}.stderr.log"
    print(json.dumps({"event": "shard_started", "shard": index, "command": command}), flush=True)
    started = time.monotonic()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(
            command, stdout=stdout, stderr=stderr, check=False, text=True,
            env=repository_lease.child_environment(),
            pass_fds=repository_lease.child_pass_fds(),
        )
    result = {
        "shard_index": index, "shard_count": count, "command": command,
        "exit_code": completed.returncode, "wall_seconds": time.monotonic() - started,
        "output": str(output), "stdout_log": str(stdout_path), "stderr_log": str(stderr_path),
    }
    print(json.dumps({"event": "shard_finished", **result}), flush=True)
    return result


def execute_locked(
    args: argparse.Namespace, *, selected: Sequence[int], ledger: Path,
    entity_map: Path, entity_manifest: Path, expected_ids: set[str],
    benchmark: Mapping[str, Any] | None, fingerprint: Mapping[str, Any],
    repository_lease: RepositoryAccessLease,
) -> int:
    output_dir, log_dir = args.output_dir.resolve(), args.log_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pending: list[int] = []
    skipped: list[int] = []
    for index in selected:
        output = output_dir / f"shard-{index:05d}-of-{args.shard_count:05d}.jsonl"
        if not args.restart and completed_shard(index, args.shard_count, output, fingerprint):
            skipped.append(index)
        else:
            pending.append(index)
    started_at = datetime.now(timezone.utc).isoformat()
    results: list[dict[str, Any]] = []
    if pending:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(args.max_workers, len(pending))
        ) as pool:
            futures = [pool.submit(
                run_one, index, count=args.shard_count, ledger=ledger,
                repo_root=args.repo_root.resolve(), entity_map=entity_map,
                history_cache=args.history_cache_dir.resolve(), output_dir=output_dir,
                log_dir=log_dir, engine_workers=args.engine_workers,
                checkpoint_every=args.checkpoint_every, restart=args.restart,
                repository_lease=repository_lease,
            ) for index in pending]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
    results.sort(key=lambda item: item["shard_index"])
    failed = [item for item in results if item["exit_code"] != 0]
    complete = args.full_pass and not failed and len(pending) + len(skipped) == args.shard_count
    run_manifest = {
        "schema_version": 1, "engine": "run_process_metric_shards",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_utc": started_at, "full_pass": bool(args.full_pass),
        "complete": complete, "selected_shards": list(selected),
        "resumed_complete_shards": skipped,
        "executed_shards": results,
        "failed_shards": [item["shard_index"] for item in failed],
        "max_workers": args.max_workers, "engine_workers": args.engine_workers,
        "expected_dense_rows": args.expected_rows,
        "expected_row_ids_sha256": stable_id_hash(expected_ids),
        "run_fingerprint": fingerprint,
        "benchmark_summary": benchmark.get("projection") if benchmark else None,
        "repository_access": {
            "path": str(repository_lease.path), "mode": "exclusive",
            "held_for_all_shards_and_consolidation": True,
        },
    }
    atomic_json(args.run_manifest.resolve(), run_manifest)
    if failed:
        return 1
    if complete and args.consolidate:
        command = [
            sys.executable, str(CONSOLIDATOR), "--ledger", str(ledger),
            "--entity-map", str(entity_map), "--entity-map-manifest", str(entity_manifest),
            "--shard-dir", str(output_dir), "--shard-count", str(args.shard_count),
            "--expected-rows", str(args.expected_rows),
            "--output", str(args.canonical_output.resolve()),
            "--manifest", str(args.canonical_manifest.resolve()),
        ]
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            return completed.returncode
    print(json.dumps({
        "complete": complete, "executed": len(results), "resumed": len(skipped),
        "failed": len(failed), "run_manifest": str(args.run_manifest.resolve()),
    }, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--entity-map", type=Path, default=DEFAULT_ENTITY_MAP)
    parser.add_argument("--entity-map-manifest", type=Path, default=DEFAULT_ENTITY_MANIFEST)
    parser.add_argument("--history-cache-dir", type=Path, default=DEFAULT_HISTORY_CACHE)
    parser.add_argument(
        "--repository-access-lock", type=Path, default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    parser.add_argument(
        "--repository-lock-timeout-seconds", type=float, default=0.0,
        help="seconds to wait for exclusive shared-object-store access; zero fails immediately",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--run-state", type=Path, default=DEFAULT_RUN_STATE)
    parser.add_argument("--run-manifest", type=Path, default=DEFAULT_RUN_MANIFEST)
    parser.add_argument("--benchmark-report", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--shard-count", type=int, default=64)
    parser.add_argument("--shard-index", type=int, action="append", default=[])
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    parser.add_argument(
        "--max-workers", type=int, default=0,
        help="outer shard workers; 0 uses the production benchmark recommendation",
    )
    parser.add_argument("--engine-workers", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--full-pass", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--consolidate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--canonical-output", type=Path, default=DEFAULT_CANONICAL_OUTPUT)
    parser.add_argument("--canonical-manifest", type=Path, default=DEFAULT_CANONICAL_MANIFEST)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        min(args.shard_count, args.engine_workers, args.checkpoint_every) < 1
        or args.max_workers < 0 or args.repository_lock_timeout_seconds < 0
    ):
        raise SystemExit("shard/engine-worker/checkpoint values must be positive; max-workers may be 0")
    if args.full_pass and args.shard_index:
        raise SystemExit("--full-pass cannot select a shard subset")
    if not args.full_pass and not args.shard_index:
        raise SystemExit("candidate runs must select at least one --shard-index")
    selected = list(range(args.shard_count)) if args.full_pass else sorted(set(args.shard_index))
    if any(index < 0 or index >= args.shard_count for index in selected):
        raise SystemExit("selected shard index is outside the shard count")
    if (
        args.full_pass
        and args.repository_access_lock.resolve() != DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        raise RuntimeError("full process pass requires the canonical repository access lock path")
    ledger, entity_map = args.ledger.resolve(), args.entity_map.resolve()
    entity_manifest = args.entity_map_manifest.resolve()
    expected_ids, ledger_hash = ledger_population(ledger, args.expected_rows)
    entity = validate_entity_map(entity_map, entity_manifest, expected_ids)
    benchmark: dict[str, Any] | None = None
    benchmark_path: Path | None = None
    if args.full_pass:
        for lock in SOURCE_LOCKS:
            assert_lock_idle(lock)
        benchmark_path = args.benchmark_report.resolve()
        if not benchmark_path.is_file():
            raise RuntimeError("full process pass requires the canonical path-batch benchmark")
        benchmark = benchmark_approval(
            benchmark_path, ledger_hash=ledger_hash, entity_hash=entity["sha256"],
            expected_rows=args.expected_rows,
            max_workers=(args.max_workers if args.max_workers else None),
            shard_count=args.shard_count,
        )
        if args.max_workers == 0:
            args.max_workers = int(benchmark["recommended_outer_workers"])
            if args.max_workers not in benchmark.get("allowed_outer_workers", []):
                raise RuntimeError("benchmark recommended worker count is not in its allowed set")
    elif args.max_workers == 0:
        args.max_workers = 1
    fingerprint = run_fingerprint(
        ledger=ledger, ledger_hash=ledger_hash, entity_map=entity_map,
        entity_manifest=entity_manifest, entity_hash=entity["sha256"],
        benchmark=benchmark_path, shard_count=args.shard_count,
        repository_access_lock=args.repository_access_lock,
    )
    load_or_create_state(args.run_state.resolve(), fingerprint, args.restart)
    guard = (
        hold_noncooperating_writer_guards(SOURCE_LOCKS)
        if args.full_pass else contextlib.nullcontext()
    )
    with guard:
        with acquire_repository_access(
            "exclusive", args.repository_access_lock,
            timeout_seconds=args.repository_lock_timeout_seconds,
        ) as repository_lease:
            return execute_locked(
                args, selected=selected, ledger=ledger, entity_map=entity_map,
                entity_manifest=entity_manifest, expected_ids=expected_ids,
                benchmark=benchmark, fingerprint=fingerprint,
                repository_lease=repository_lease,
            )


if __name__ == "__main__":
    raise SystemExit(main())
