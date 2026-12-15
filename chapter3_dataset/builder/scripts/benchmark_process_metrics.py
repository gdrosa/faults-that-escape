#!/usr/bin/env python3
"""Run a deterministic stratified process-metric benchmark and project wall time."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_REPOS = EXPERIMENT / "cache/repositories"
DEFAULT_OUTPUT = EXPERIMENT / "results/validation/process_metric_runtime_benchmark.json"
DEFAULT_WORK = EXPERIMENT / "data/interim/process_metric_benchmark"
PROCESS_SCRIPT = SCRIPT.with_name("process_metrics.py")
sys.path.insert(0, str(SCRIPT.parent))

from process_metrics import (  # noqa: E402
    DEFAULT_METRIC_CONTRACT,
    DEFAULT_SEMANTICS,
    EXTRACTOR_ID,
    EXTRACTOR_VERSION,
    observation_group_id,
    request_id,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantile(values: Sequence[float], value: float) -> float | None:
    if not values:
        return None
    return float(pd.Series(values).quantile(value))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def stable_score(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest(), 16)


def choose_sample(frame: pd.DataFrame, per_language: int) -> pd.DataFrame:
    unique = frame.drop_duplicates("process_request_id", keep="first").copy()
    unique["stable_score"] = unique.process_request_id.map(stable_score)
    unique["repo_request_count"] = unique.groupby("repo_slug").process_request_id.transform("size")
    selected: list[pd.DataFrame] = []
    for _language, language in unique.groupby("language", sort=True):
        ranked = language.repo_request_count.rank(method="first", pct=True)
        language = language.assign(repo_size_bin=pd.cut(
            ranked, bins=[0, 1 / 3, 2 / 3, 1], labels=["small", "medium", "large"],
            include_lowest=True,
        ))
        bins = list(language.groupby("repo_size_bin", observed=True, sort=True))
        base, remainder = divmod(per_language, max(len(bins), 1))
        for number, (_name, group) in enumerate(bins):
            take = base + (1 if number < remainder else 0)
            selected.append(group.sort_values("stable_score", kind="stable").head(take))
    result = pd.concat(selected, ignore_index=True)
    return result.sort_values(["language", "repo_size_bin", "stable_score"], kind="stable")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPOS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--per-language", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--projected-workers", type=int, action="append", default=[])
    parser.add_argument("--history-mode", choices=("line", "path-replay"), default="line")
    parser.add_argument(
        "--entity-map", type=Path,
        help="optional raw-byte-attested entity map; canonical production uses one",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.per_language < 1 or args.timeout <= 0:
        raise SystemExit("sample size and timeout must be positive")
    initial_hashes = {
        "process_script": sha256_file(PROCESS_SCRIPT),
        "semantics": sha256_file(DEFAULT_SEMANTICS),
        "metric_contract": sha256_file(DEFAULT_METRIC_CONTRACT),
    }
    columns = [
        "row_id", "included_in_extractable_universe", "repo_slug", "faulty_revision",
        "path", "function_name", "class_name", "language", "faulty_code_sha256",
    ]
    frame = pd.read_parquet(args.ledger, columns=columns)
    frame = frame[frame.included_in_extractable_universe.astype(bool)].copy()
    included_ledger_rows = len(frame)
    exact_entity_rows: int | None = None
    if args.entity_map is not None:
        entity_rows = pd.read_parquet(
            args.entity_map, columns=["row_id", "source_side", "selection_status"]
        )
        entity_rows = entity_rows[entity_rows.source_side.astype(str) == "faulty"].copy()
        if entity_rows.row_id.astype(str).duplicated().any():
            raise RuntimeError("faulty entity map has duplicate row IDs")
        exact_ids = set(entity_rows.loc[
            entity_rows.selection_status.astype(str) == "selected_unique_exact", "row_id"
        ].astype(str))
        frame = frame[frame.row_id.astype(str).isin(exact_ids)].copy()
        exact_entity_rows = len(frame)
        if frame.empty:
            raise RuntimeError("entity map contains no exact faulty rows eligible for benchmark")
    records = frame.to_dict(orient="records")
    frame["process_request_id"] = [request_id(record) for record in records]
    frame["observation_group_id"] = [observation_group_id(record) for record in records]
    sample = choose_sample(frame, args.per_language)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    expected_stems = {
        f"{number:03d}-{row['row_id']}"
        for number, row in enumerate(sample.to_dict(orient="records"), start=1)
    }
    stale = [
        path for path in args.work_dir.glob("[0-9][0-9][0-9]-*.jsonl")
        if not path.name.endswith(".evidence.jsonl") and path.stem not in expected_stems
    ]
    if stale:
        raise RuntimeError(
            "benchmark work directory contains stale case artifacts; choose a fresh "
            f"--work-dir (first stale file: {stale[0]})"
        )
    results: list[dict[str, Any]] = []
    for number, row in enumerate(sample.to_dict(orient="records"), start=1):
        destination = args.work_dir / f"{number:03d}-{row['row_id']}.jsonl"
        command = [
            sys.executable, str(PROCESS_SCRIPT), "--ledger", str(args.ledger),
            "--repo-root", str(args.repo_root), "--row-id", str(row["row_id"]),
            "--output", str(destination), "--force", "--checkpoint-every", "1",
            "--history-mode", args.history_mode,
        ]
        if args.entity_map is not None:
            command.extend(["--entity-map", str(args.entity_map)])
        started = time.monotonic()
        timed_out = False
        try:
            completed = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                check=False, timeout=args.timeout,
            )
            returncode, stdout, stderr = completed.returncode, completed.stdout, completed.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = 124
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        elapsed = time.monotonic() - started
        status = ""
        artifact_provenance_current = False
        manifest_path = destination.with_name(destination.stem + ".manifest.json")
        if destination.is_file():
            lines = destination.read_text(encoding="utf-8").splitlines()
            if lines:
                status = str(json.loads(lines[-1]).get("process_status", ""))
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            artifact_provenance_current = all((
                manifest.get("complete") is True,
                manifest.get("script_sha256") == initial_hashes["process_script"],
                manifest.get("semantics_sha256") == initial_hashes["semantics"],
                manifest.get("metric_contract_sha256") == initial_hashes["metric_contract"],
                manifest.get("history_mode") == args.history_mode,
                manifest.get("entity_map_sha256") == (
                    sha256_file(args.entity_map) if args.entity_map is not None else None
                ),
                manifest.get("output_jsonl_sha256") == sha256_file(destination),
            ))
        result = {
            "number": number, "row_id": row["row_id"],
            "process_request_id": row["process_request_id"], "language": row["language"],
            "repo_slug": row["repo_slug"], "repo_size_bin": str(row["repo_size_bin"]),
            "elapsed_seconds": elapsed, "returncode": returncode,
            "timed_out": timed_out, "process_status": status,
            "artifact_provenance_current": artifact_provenance_current,
            "stdout_tail": stdout[-1000:], "stderr_tail": stderr[-2000:],
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    elapsed_values = [item["elapsed_seconds"] for item in results]
    subprocess_complete = [
        item for item in results
        if not item["timed_out"] and item["returncode"] == 0 and item["process_status"]
        and item["artifact_provenance_current"]
    ]
    status_counts = Counter(item["process_status"] for item in results)
    successful_statuses = {
        "ok", "ok_statement_metric_unavailable", "ok_author_metrics_unavailable",
    }
    successful_metric_rows = sum(
        count for status, count in status_counts.items() if status in successful_statuses
    )
    unique_requests = int(frame.process_request_id.nunique())
    mean = sum(elapsed_values) / len(elapsed_values)
    workers = args.projected_workers or [8, 16, 32, 64]
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "benchmark_kind": "deterministic_language_and_repository_size_stratified",
        "history_mode": args.history_mode,
        "extractor_id": EXTRACTOR_ID,
        "extractor_version": EXTRACTOR_VERSION,
        "ledger": str(args.ledger), "ledger_sha256": sha256_file(args.ledger),
        "process_script_sha256": initial_hashes["process_script"],
        "process_semantics_sha256": initial_hashes["semantics"],
        "metric_contract_sha256": initial_hashes["metric_contract"],
        "entity_map": str(args.entity_map) if args.entity_map else None,
        "entity_map_sha256": (
            sha256_file(args.entity_map) if args.entity_map is not None else None
        ),
        "sample_requested_per_language": args.per_language,
        "sample_completed": len(results),
        "sample_subprocess_completed": len(subprocess_complete),
        "full_benchmark_execution_completed": len(subprocess_complete) == len(results),
        "subprocess_failure_count": len(results) - len(subprocess_complete),
        "process_status_counts": dict(sorted(status_counts.items())),
        "successful_metric_status_rows": successful_metric_rows,
        "successful_metric_status_fraction": successful_metric_rows / len(results),
        "timeout_seconds": args.timeout,
        "included_ledger_rows": included_ledger_rows,
        "exact_entity_rows_eligible": exact_entity_rows,
        "unique_process_requests": unique_requests,
        "summary_seconds": {
            "mean": mean, "p50": quantile(elapsed_values, 0.50),
            "p90": quantile(elapsed_values, 0.90), "p95": quantile(elapsed_values, 0.95),
            "max": max(elapsed_values),
        },
        "by_language": {
            language: {
                "n": len(values),
                "mean": sum(values) / len(values),
                "p50": quantile(values, 0.50), "p95": quantile(values, 0.95),
                "max": max(values),
            }
            for language in sorted({item["language"] for item in results})
            if (values := [item["elapsed_seconds"] for item in results if item["language"] == language])
        },
        "projections_from_sample_mean": [
            {
                "workers": worker,
                "ideal_hours": unique_requests * mean / worker / 3600,
                "ideal_days": unique_requests * mean / worker / 86400,
                "with_50_percent_overhead_hours": unique_requests * mean * 1.5 / worker / 3600,
            }
            for worker in workers
        ],
        "results": results,
        "full_process_run_launched": False,
        "understand_used": False,
        "released_numeric_metrics_used": False,
        "canonical_production_gate": False,
        "implementation_drift_detected": initial_hashes != {
            "process_script": sha256_file(PROCESS_SCRIPT),
            "semantics": sha256_file(DEFAULT_SEMANTICS),
            "metric_contract": sha256_file(DEFAULT_METRIC_CONTRACT),
        },
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "output": str(args.output), "sample": len(results),
        "mean_seconds": mean, "p95_seconds": report["summary_seconds"]["p95"],
    }, sort_keys=True))
    return 0 if (
        len(subprocess_complete) == len(results)
        and report["implementation_drift_detected"] is False
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
