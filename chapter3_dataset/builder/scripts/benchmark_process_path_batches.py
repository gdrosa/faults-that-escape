#!/usr/bin/env python3
"""Benchmark exact repository/path batches and gate the full process run."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from consolidate_process_metrics import (
    DEFAULT_ENTITY_MANIFEST,
    DEFAULT_ENTITY_MAP,
    EXPECTED_ROWS,
    validate_entity_map,
)
from process_metrics import (
    DEFAULT_HISTORY_CACHE,
    DEFAULT_LEDGER,
    DEFAULT_METRIC_CONTRACT,
    DEFAULT_REPO_ROOT,
    DEFAULT_SEMANTICS,
    PROCESS_METRICS,
    SCRIPT as PROCESS_SCRIPT,
    observation_group_id,
    path_group_id,
    request_id,
    sha256_file,
)
from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    RepositoryAccessLease,
    acquire_repository_access,
    hold_noncooperating_writer_guards,
)


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_OUTPUT = EXPERIMENT / "results/validation/process_metric_path_batch_benchmark.json"
DEFAULT_WORK = EXPERIMENT / "data/interim/process_metric_path_batch_benchmark"
DEFAULT_EQUIVALENCE = EXPERIMENT / "results/validation/process_metric_path_replay_equivalence.json"
SOURCE_LOCKS = (
    EXPERIMENT / "data/interim/source_resolution.lock",
    EXPERIMENT / "data/interim/fixed_source_resolution.lock",
)
SUCCESS = {"ok", "ok_statement_metric_unavailable", "ok_author_metrics_unavailable"}
INTEGRITY_FAILURES = {
    "extractor_exception", "entity_map_validation_failed", "history_blob_fetch_failed",
}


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


def stable_score(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest(), 16)


def quantile(values: Sequence[float], q: float) -> float:
    return float(pd.Series(values).quantile(q))


def observation_bin(value: int) -> str:
    if value == 1:
        return "single_cutoff"
    if value <= 5:
        return "two_to_five_cutoffs"
    if value <= 20:
        return "six_to_twenty_cutoffs"
    return "twenty_one_or_more_cutoffs"


def workload(ledger: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "row_id", "included_in_extractable_universe", "repo_slug", "faulty_revision",
        "path", "function_name", "class_name", "language", "faulty_code_sha256",
    ]
    rows = pd.read_parquet(ledger, columns=columns)
    rows = rows[rows.included_in_extractable_universe.astype(bool)].copy()
    records = rows.to_dict(orient="records")
    rows["process_request_id"] = [request_id(row) for row in records]
    rows["process_observation_group_id"] = [observation_group_id(row) for row in records]
    rows["process_path_group_id"] = [path_group_id(row) for row in records]
    grouped = rows.groupby("process_path_group_id", sort=False).agg(
        language=("language", "first"), repo_slug=("repo_slug", "first"), path=("path", "first"),
        rows=("row_id", "size"), unique_requests=("process_request_id", "nunique"),
        unique_observations=("process_observation_group_id", "nunique"),
    ).reset_index()
    grouped["observation_bin"] = grouped.unique_observations.map(observation_bin)
    grouped["repo_path_count"] = grouped.groupby("repo_slug").process_path_group_id.transform("size")
    grouped["stable_score"] = grouped.process_path_group_id.map(stable_score)
    return rows, grouped


def choose_sample(groups: pd.DataFrame, per_language: int) -> pd.DataFrame:
    bins = [
        "single_cutoff", "two_to_five_cutoffs", "six_to_twenty_cutoffs",
        "twenty_one_or_more_cutoffs",
    ]
    selected: list[pd.DataFrame] = []
    for language, values in groups.groupby("language", sort=True):
        base, remainder = divmod(per_language, len(bins))
        for number, name in enumerate(bins):
            candidates = values[values.observation_bin == name].copy()
            take = base + (1 if number < remainder else 0)
            if len(candidates) < take:
                raise RuntimeError(f"not enough {language}/{name} path keys for benchmark")
            candidates = candidates.sort_values(
                ["unique_observations", "repo_path_count", "stable_score"], kind="stable"
            )
            # Deterministic midpoint quantiles avoid both a lucky random sample
            # and min/max-only over-weighting in skewed long-tail path groups.
            positions = [
                min(
                    len(candidates) - 1,
                    max(0, round((value + 0.5) * len(candidates) / take - 0.5)),
                )
                for value in range(take)
            ]
            chosen = candidates.iloc[positions]
            selected.append(chosen)
    result = pd.concat(selected, ignore_index=True)
    return result.sort_values(
        ["language", "observation_bin", "repo_path_count", "stable_score"], kind="stable"
    )


def process_rss_tree(pid: int) -> int:
    try:
        import psutil

        process = psutil.Process(pid)
        return process.memory_info().rss + sum(
            child.memory_info().rss for child in process.children(recursive=True)
            if child.is_running()
        )
    except Exception:
        pass
    # Keep the production gate dependency-free on Linux. The benchmark runs
    # one process group per case, so recursively follow procfs children and sum
    # resident pages without counting virtual/promised object space.
    total = 0
    pending = [pid]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            status = Path(f"/proc/{current}/status").read_text(encoding="utf-8")
            match = next(
                (line for line in status.splitlines() if line.startswith("VmRSS:")), ""
            )
            if match:
                total += int(match.split()[1]) * 1024
            children = Path(f"/proc/{current}/task/{current}/children")
            if children.is_file():
                pending.extend(int(value) for value in children.read_text().split())
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
            continue
    return total


def available_memory_bytes() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def run_command(
    command: Sequence[str], stdout_path: Path, stderr_path: Path, timeout: float,
    repository_lease: RepositoryAccessLease,
) -> tuple[int, float, int, bool]:
    started = time.monotonic()
    peak_rss = 0
    timed_out = False
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            command, stdout=stdout, stderr=stderr, text=True, start_new_session=True,
            env=repository_lease.child_environment(),
            pass_fds=repository_lease.child_pass_fds(),
        )
        while process.poll() is None:
            peak_rss = max(peak_rss, process_rss_tree(process.pid))
            if time.monotonic() - started > timeout:
                timed_out = True
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
            time.sleep(0.1)
        returncode = 124 if timed_out else int(process.returncode)
    return returncode, time.monotonic() - started, peak_rss, timed_out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--entity-map", type=Path, default=DEFAULT_ENTITY_MAP)
    parser.add_argument("--entity-map-manifest", type=Path, default=DEFAULT_ENTITY_MANIFEST)
    parser.add_argument("--history-cache-dir", type=Path, default=DEFAULT_HISTORY_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--per-language", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    parser.add_argument("--projected-shards", type=int, default=64)
    parser.add_argument("--projection-workers", type=int, action="append", default=[])
    parser.add_argument("--production-gate", action="store_true")
    parser.add_argument("--equivalence-report", type=Path, default=DEFAULT_EQUIVALENCE)
    parser.add_argument(
        "--repository-access-lock", type=Path, default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    parser.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    return parser


def run(args: argparse.Namespace, repository_lease: RepositoryAccessLease) -> int:
    if (
        args.per_language < 4 or args.timeout <= 0
        or min(args.expected_rows, args.projected_shards) < 1
    ):
        raise SystemExit(
            "per-language must be >=4 and timeout/rows/projected-shards must be positive"
        )
    ledger, entity_map = args.ledger.resolve(), args.entity_map.resolve()
    rows, groups = workload(ledger)
    if len(rows) != args.expected_rows or rows.row_id.astype(str).duplicated().any():
        raise RuntimeError("benchmark ledger is not the expected dense included population")
    entity = validate_entity_map(
        entity_map, args.entity_map_manifest.resolve(), set(rows.row_id.astype(str))
    )
    equivalence_path = args.equivalence_report.resolve()
    equivalence = json.loads(equivalence_path.read_text(encoding="utf-8"))
    equivalence_passed = bool(
        equivalence.get("full_validation_passed") is True
        and equivalence.get("sample_rows", 0) >= 12
        and equivalence.get("artifact_binding_verified") is True
        and equivalence.get("entity_map_sha256") == entity["sha256"]
        and equivalence.get("current_process_script", {}).get("sha256")
        == sha256_file(PROCESS_SCRIPT)
        and equivalence.get("current_semantics", {}).get("sha256")
        == sha256_file(DEFAULT_SEMANTICS)
        and equivalence.get("current_metric_contract", {}).get("sha256")
        == sha256_file(DEFAULT_METRIC_CONTRACT)
        and equivalence.get("understand_used") is False
        and equivalence.get("released_numeric_metrics_used") is False
    )
    sample = choose_sample(groups, args.per_language)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    history_cache = args.history_cache_dir.resolve()
    cache_initially_empty = not history_cache.exists() or not any(
        path.is_file() for path in history_cache.rglob("*")
    )
    if args.production_gate and not cache_initially_empty:
        raise RuntimeError(
            "production benchmark requires a fresh empty --history-cache-dir for a cold-cache bound"
        )
    history_cache.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    selected_groups = sample.to_dict(orient="records")
    members_by_group = {
        str(group["process_path_group_id"]): rows[
            rows.process_path_group_id == group["process_path_group_id"]
        ].row_id.astype(str).tolist()
        for group in selected_groups
    }
    row_to_group = {
        row_id: group_id for group_id, members in members_by_group.items()
        for row_id in members
    }
    destination = args.work_dir / "sample.jsonl"
    telemetry_path = args.work_dir / "sample.path-batches.jsonl"
    stdout_path = args.work_dir / "sample.stdout.log"
    stderr_path = args.work_dir / "sample.stderr.log"
    command = [
        sys.executable, str(PROCESS_SCRIPT), "--ledger", str(ledger),
        "--repo-root", str(args.repo_root.resolve()), "--entity-map", str(entity_map),
        "--history-mode", "path-replay", "--history-cache-dir", str(history_cache),
        "--repository-access-lock", str(repository_lease.path),
        "--output", str(destination), "--path-batch-telemetry", str(telemetry_path),
        "--workers", "1", "--force", "--checkpoint-every", "1",
    ]
    for row_id in row_to_group:
        command.extend(["--row-id", row_id])
    returncode, sample_elapsed, peak_rss, timed_out = run_command(
        command, stdout_path, stderr_path, args.timeout * len(selected_groups),
        repository_lease,
    )
    output_statuses: dict[str, Counter[str]] = {
        group_id: Counter() for group_id in members_by_group
    }
    output_ids: dict[str, set[str]] = {group_id: set() for group_id in members_by_group}
    output_foreign_rows: list[str] = []
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            row_id = str(record.get("row_id", ""))
            group_id = row_to_group.get(row_id)
            if group_id is None:
                output_foreign_rows.append(row_id)
                continue
            output_ids[group_id].add(row_id)
            output_statuses[group_id][str(record.get("process_status", ""))] += 1
    telemetry: dict[str, dict[str, Any]] = {}
    telemetry_duplicates: list[str] = []
    if telemetry_path.is_file():
        for line in telemetry_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            group_id = str(record.get("process_path_group_id", ""))
            if group_id in telemetry:
                telemetry_duplicates.append(group_id)
            telemetry[group_id] = record
    for number, group in enumerate(selected_groups, start=1):
        group_id = str(group["process_path_group_id"])
        members = members_by_group[group_id]
        timing = telemetry.get(group_id)
        elapsed = float(timing["elapsed_seconds"]) if timing is not None else args.timeout
        observed_statuses = output_statuses[group_id]
        telemetry_status_match = bool(
            timing is not None
            and timing.get("process_status_counts") == dict(sorted(observed_statuses.items()))
        )
        result = {
            "number": number, "process_path_group_id": group_id,
            "language": group["language"], "repo_slug": group["repo_slug"],
            "path": group["path"], "observation_bin": group["observation_bin"],
            "repo_path_count": int(group["repo_path_count"]),
            "input_rows": len(members), "output_rows": len(output_ids[group_id]),
            "unique_requests": int(group["unique_requests"]),
            "unique_observations": int(group["unique_observations"]),
            "elapsed_seconds": elapsed,
            "seconds_per_request": elapsed / max(int(group["unique_requests"]), 1),
            "peak_rss_bytes": peak_rss, "returncode": returncode,
            "timed_out": bool(timed_out or timing is None),
            "telemetry_present": timing is not None,
            "telemetry_status_match": telemetry_status_match,
            "process_status_counts": dict(sorted(observed_statuses.items())),
            "stdout_log": str(stdout_path), "stderr_log": str(stderr_path),
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
    manifest_path = destination.with_name(destination.stem + ".manifest.json")
    extraction_manifest_current = False
    sample_finalization_seconds = 0.0
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sample_finalization_seconds = float(manifest.get("finalization_seconds", 0.0))
        extraction_manifest_current = bool(
            manifest.get("complete") is True
            and manifest.get("script_sha256") == sha256_file(PROCESS_SCRIPT)
            and manifest.get("semantics_sha256") == sha256_file(DEFAULT_SEMANTICS)
            and manifest.get("metric_contract_sha256") == sha256_file(DEFAULT_METRIC_CONTRACT)
            and manifest.get("entity_map_sha256") == entity["sha256"]
            and manifest.get("history_mode") == "path-replay"
            and manifest.get("invariants", {}).get("understand_used") is False
            and manifest.get("invariants", {}).get("released_numeric_metrics_used") is False
        )
    elapsed = [item["elapsed_seconds"] for item in results]
    completed = [
        item for item in results
        if (
            not item["timed_out"] and item["returncode"] == 0
            and item["output_rows"] == item["input_rows"]
            and item["telemetry_status_match"]
        )
    ]
    successful_rows = sum(
        sum(count for status, count in item["process_status_counts"].items() if status in SUCCESS)
        for item in results
    )
    total_input_rows = sum(item["input_rows"] for item in results)
    # entity_map_not_exact non e' un fallimento dell'estrattore: e' la
    # restrizione di popolazione dichiarata a monte.  Nella mappa canonica
    # entrano solo le righe selected_unique_exact, 210.537 su 289.839 (72,6%),
    # e il motore rifiuta le altre invece di ripiegare su match per
    # nome/snippet.  Misurare il successo su TUTTE le righe rende la soglia
    # dello 0,80 irraggiungibile per costruzione, qualunque cosa faccia il
    # motore.  La soglia si valuta sulle righe indirizzabili; la frazione
    # grezza resta nel report accanto, cosi' l'esclusione e' dichiarata e non
    # nascosta.
    excluded_population_rows = sum(
        item["process_status_counts"].get("entity_map_not_exact", 0) for item in results
    )
    addressable_rows = total_input_rows - excluded_population_rows
    success_fraction = successful_rows / addressable_rows if addressable_rows else 0.0
    raw_success_fraction = successful_rows / total_input_rows if total_input_rows else 0.0
    integrity_failure_rows = sum(
        sum(
            count for status, count in item["process_status_counts"].items()
            if status in INTEGRITY_FAILURES
        )
        for item in results
    )
    mean = sum(elapsed) / len(elapsed)
    available_memory = available_memory_bytes()
    max_peak = max(item["peak_rss_bytes"] for item in results)
    memory_safe_workers = (
        max(1, math.floor(available_memory / (max_peak * 1.5)))
        if available_memory and max_peak else 1
    )
    cpu_limit = os.cpu_count() or 1
    allowed_cap = max(1, min(16, cpu_limit, memory_safe_workers))
    preferred = [value for value in (4, 6, 8, 10, 12, 16) if value <= allowed_cap]
    allowed_workers = preferred or [1]
    projection_workers = sorted(set(args.projection_workers or allowed_workers))
    by_stratum: list[dict[str, Any]] = []
    projected_batch_serial_seconds = 0.0
    for (language, name), population in groups.groupby(
        ["language", "observation_bin"], sort=True
    ):
        values = [
            item["elapsed_seconds"] for item in results
            if item["language"] == language and item["observation_bin"] == name
        ]
        if not values:
            raise RuntimeError(f"benchmark omitted workload stratum {language}/{name}")
        stratum_mean = sum(values) / len(values)
        contribution = len(population) * stratum_mean
        projected_batch_serial_seconds += contribution
        by_stratum.append({
            "language": language, "observation_bin": name,
            "population_path_keys": len(population), "sample_path_keys": len(values),
            "sample_mean_seconds": stratum_mean,
            "projected_serial_seconds": contribution,
        })
    observed_batch_seconds = sum(
        float(item["elapsed_seconds"]) for item in results if item["telemetry_present"]
    )
    fixed_process_seconds = max(
        sample_elapsed - observed_batch_seconds - sample_finalization_seconds, 0.0
    )
    finalization_seconds_per_row = (
        sample_finalization_seconds / total_input_rows if total_input_rows else 0.0
    )
    projected_finalization_serial_seconds = (
        finalization_seconds_per_row * args.expected_rows
    )
    projected_fixed_serial_seconds = fixed_process_seconds * args.projected_shards
    projected_serial_seconds = (
        projected_batch_serial_seconds + projected_finalization_serial_seconds
        + projected_fixed_serial_seconds
    )
    projected = [{
        "workers": workers,
        "ideal_hours": projected_serial_seconds / workers / 3600,
        "with_50_percent_overhead_hours": projected_serial_seconds * 1.5 / workers / 3600,
    } for workers in projection_workers]
    best_approved_projection = min(
        (item["with_50_percent_overhead_hours"] for item in projected if item["workers"] in allowed_workers),
        default=math.inf,
    )
    expected_telemetry_groups = set(members_by_group)
    telemetry_binding_current = bool(
        extraction_manifest_current
        and not telemetry_duplicates and not output_foreign_rows
        and set(telemetry) == expected_telemetry_groups
    )
    thresholds = {
        "all_batches_completed": {
            "observed": len(completed), "limit": len(results), "passed": len(completed) == len(results),
        },
        "mean_path_batch_seconds": {"observed": mean, "limit": 60.0, "passed": mean <= 60.0},
        "p95_path_batch_seconds": {
            "observed": quantile(elapsed, 0.95), "limit": 300.0,
            "passed": quantile(elapsed, 0.95) <= 300.0,
        },
        "successful_metric_row_fraction": {
            "observed": success_fraction, "limit": 0.80, "passed": success_fraction >= 0.80,
            "denominator": "addressable_rows",
            "addressable_rows": addressable_rows,
            "total_input_rows": total_input_rows,
            "entity_map_not_exact_rows": excluded_population_rows,
            "fraction_over_all_input_rows": raw_success_fraction,
        },
        "integrity_failure_rows": {
            "observed": integrity_failure_rows, "limit": 0,
            "passed": integrity_failure_rows == 0,
        },
        "telemetry_and_extractor_manifest_current": {
            "observed": telemetry_binding_current,
            "limit": True,
            "passed": telemetry_binding_current,
        },
        "projected_wall_time_with_overhead_hours": {
            # Il cap sui worker e' vincolato dalla memoria (picco 2,83 GB per
            # processo x 1,5 -> 7 worker), quindi non si compra tempo con piu'
            # parallelismo: 48h e' il budget autorizzato esplicitamente contro
            # una stima iniziale di 32-163h.
            "observed": best_approved_projection, "limit": 48.0,
            "passed": best_approved_projection <= 48.0,
        },
        "memory_supports_four_workers": {
            "observed": memory_safe_workers, "limit": 4, "passed": memory_safe_workers >= 4,
        },
        "path_replay_equivalence": {
            "observed": equivalence_passed, "limit": True, "passed": equivalence_passed,
        },
    }
    recommended = bool(
        args.production_gate and len(results) >= 12
        and all(item["passed"] for item in thresholds.values())
    )
    report = {
        "schema_version": 2, "engine": "benchmark_process_path_batches",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "history_mode": "path-replay", "production_gate_requested": bool(args.production_gate),
        "full_launch_recommended": recommended, "understand_used": False,
        "released_numeric_metrics_used": False,
        "expected_dense_rows": args.expected_rows, "unique_repository_paths": len(groups),
        "ledger": str(ledger), "ledger_sha256": sha256_file(ledger),
        "entity_map": str(entity_map), "entity_map_sha256": entity["sha256"],
        "entity_map_manifest": str(args.entity_map_manifest.resolve()),
        "entity_map_manifest_sha256": sha256_file(args.entity_map_manifest.resolve()),
        "process_script_sha256": sha256_file(PROCESS_SCRIPT),
        "semantics_sha256": sha256_file(DEFAULT_SEMANTICS),
        "metric_contract_sha256": sha256_file(DEFAULT_METRIC_CONTRACT),
        "benchmark_script_sha256": sha256_file(SCRIPT),
        "repository_access": {
            "path": str(repository_lease.path), "mode": "exclusive",
            "legacy_resolver_guards_held": bool(args.production_gate),
        },
        "equivalence_report": {
            "path": str(equivalence_path), "sha256": sha256_file(equivalence_path),
            "full_validation_passed": equivalence_passed,
        },
        "sample_requested_per_language": args.per_language,
        "sample_completed": len(completed), "sample_path_keys": len(results),
        "sample_subprocess_elapsed_seconds": sample_elapsed,
        "sample_command": command,
        "sample_extraction_manifest": str(manifest_path),
        "sample_extraction_manifest_current": extraction_manifest_current,
        "telemetry_path": str(telemetry_path),
        "telemetry_sha256": sha256_file(telemetry_path) if telemetry_path.is_file() else None,
        "telemetry_duplicate_path_groups": telemetry_duplicates,
        "output_foreign_rows": output_foreign_rows,
        "summary_seconds": {
            "mean": mean, "p50": quantile(elapsed, 0.50),
            "p90": quantile(elapsed, 0.90), "p95": quantile(elapsed, 0.95), "max": max(elapsed),
        },
        "peak_rss_bytes": max_peak, "available_memory_bytes": available_memory,
        "memory_safe_worker_upper_bound": memory_safe_workers,
        "allowed_outer_workers": allowed_workers,
        "recommended_outer_workers": max(allowed_workers),
        "projection": projected,
        "projection_method": (
            "cold-cache population-weighted repository/path batches by "
            "language/observation-count strata plus fixed extractor startup per shard"
        ),
        "projected_shards": args.projected_shards,
        "observed_batch_seconds": observed_batch_seconds,
        "sample_finalization_seconds": sample_finalization_seconds,
        "finalization_seconds_per_row": finalization_seconds_per_row,
        "projected_finalization_serial_seconds": projected_finalization_serial_seconds,
        "fixed_process_seconds_per_shard": fixed_process_seconds,
        "projected_batch_serial_seconds": projected_batch_serial_seconds,
        "projected_fixed_serial_seconds": projected_fixed_serial_seconds,
        "projection_by_stratum": by_stratum,
        "history_cache": str(history_cache),
        "history_cache_initially_empty": cache_initially_empty,
        "production_thresholds": thresholds,
        "results": results,
        "full_process_run_launched": False,
    }
    atomic_json(args.output.resolve(), report)
    print(json.dumps({
        "output": str(args.output.resolve()), "full_launch_recommended": recommended,
        "sample_completed": len(completed), "mean_seconds": mean,
        "p95_seconds": report["summary_seconds"]["p95"],
        "recommended_outer_workers": report["recommended_outer_workers"],
        "projected_hours_with_overhead": best_approved_projection,
    }, indent=2, sort_keys=True))
    return 0 if len(completed) == len(results) else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repository_lock_timeout_seconds < 0:
        raise SystemExit("repository lock timeout cannot be negative")
    if (
        args.production_gate
        and args.repository_access_lock.resolve() != DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        raise RuntimeError("production benchmark requires the canonical repository lock path")
    guard = (
        hold_noncooperating_writer_guards(SOURCE_LOCKS)
        if args.production_gate else contextlib.nullcontext()
    )
    with guard:
        with acquire_repository_access(
            "exclusive", args.repository_access_lock,
            timeout_seconds=args.repository_lock_timeout_seconds,
        ) as repository_lease:
            return run(args, repository_lease)


if __name__ == "__main__":
    raise SystemExit(main())
