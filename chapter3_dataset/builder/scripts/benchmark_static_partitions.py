#!/usr/bin/env python3
"""Benchmark cached full-file extraction by language and file-size stratum.

The sample is deterministic: the lowest extraction-request hashes are retained
inside each language/size cell.  It records direct per-row latency percentiles
and measures end-to-end isolated partition throughput at several worker counts.
No population output is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from custom_static_metrics import (
    CONTRACT_PATH as PAPER_CONTRACT,
    EXPERIMENT,
    SEMANTICS_PATH,
    extract_record,
    sha256_file,
)


SCRIPT = Path(__file__).resolve()
RUNNER = SCRIPT.with_name("run_static_metric_partitions.py")
STATIC_ENGINE = SCRIPT.with_name("custom_static_metrics.py")
VALIDATOR = SCRIPT.with_name("validate_static_metric_shards.py")
PIPELINE_CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
DEFAULT_REQUESTS = EXPERIMENT / "data/production/source_metric_requests/faulty/shards"
DEFAULT_OUTPUT = EXPERIMENT / "results/validation/static_metric_partition_benchmark"
DEFAULT_REPORT = EXPERIMENT / "results/validation/static_metric_partition_benchmark.json"
LANGUAGES = ("cpp", "java", "python")
STRATA = (
    ("small_le_8k", 0, 8 * 1024),
    ("medium_8k_to_64k", 8 * 1024 + 1, 64 * 1024),
    ("large_gt_64k", 64 * 1024 + 1, None),
)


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


def stratum(size: int) -> str:
    for name, lower, upper in STRATA:
        if size >= lower and (upper is None or size <= upper):
            return name
    raise AssertionError(size)


def resolved_cache_path(value: object) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = EXPERIMENT / path
    return path.resolve()


def side_cache_column(source_side: str) -> str:
    return "fixed_cache_path" if source_side == "fixed" else "cache_path"


def sample_cached_rows(
    paths: Sequence[Path], retained_per_cell: int, source_side: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    retained: dict[tuple[str, str], pd.DataFrame] = {}
    population: Counter[str] = Counter()
    for path in paths:
        frame = pd.read_parquet(path).fillna("")
        cache_column = side_cache_column(source_side)
        if cache_column not in frame.columns:
            raise ValueError(f"prepared request shard lacks {cache_column}: {path}")
        frame = frame[
            frame.language.astype(str).str.lower().isin(LANGUAGES)
            & (frame.source_scope.astype(str) == "full_file")
            & (frame[cache_column].astype(str) != "")
        ].copy()
        if frame.empty:
            continue
        sizes: list[int] = []
        exists: list[bool] = []
        for value in frame[cache_column]:
            cache_path = resolved_cache_path(value)
            try:
                sizes.append(cache_path.stat().st_size)
                exists.append(True)
            except FileNotFoundError:
                sizes.append(-1)
                exists.append(False)
        frame["benchmark_source_size_bytes"] = sizes
        frame = frame.loc[exists].copy()
        frame["benchmark_size_stratum"] = frame.benchmark_source_size_bytes.map(stratum)
        frame["_benchmark_hash"] = frame.extraction_request_id.map(hash_int)
        for (language, size_stratum), candidates in frame.groupby(
            ["language", "benchmark_size_stratum"], sort=True,
        ):
            key = (str(language), str(size_stratum))
            population[f"{key[0]}:{key[1]}"] += len(candidates)
            combined = pd.concat([retained.get(key, candidates.iloc[0:0]), candidates], ignore_index=True)
            retained[key] = combined.nsmallest(retained_per_cell, "_benchmark_hash")
    expected = {(language, name) for language in LANGUAGES for name, _, _ in STRATA}
    missing = sorted(key for key in expected if len(retained.get(key, [])) < retained_per_cell)
    if missing:
        raise ValueError(f"insufficient cached full-file rows in cells: {missing}")
    pool = pd.concat([retained[key] for key in sorted(expected)], ignore_index=True)
    return pool, dict(sorted(population.items()))


def select_per_cell(pool: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    selected: list[pd.DataFrame] = []
    for (language, size_stratum), group in pool.groupby(
        ["language", "benchmark_size_stratum"], sort=True,
    ):
        key = f"{language}:{size_stratum}"
        requested = counts[key]
        if len(group) < requested:
            raise ValueError(f"retained pool has {len(group)} rows for {key}, needs {requested}")
        selected.append(group.nsmallest(requested, "_benchmark_hash"))
    return pd.concat(selected, ignore_index=True).drop(columns=["_benchmark_hash"])


def percentiles(values: pd.Series) -> dict[str, float]:
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "p50": float(values.quantile(0.50)),
        "p95": float(values.quantile(0.95)),
        "max": float(values.max()),
    }


def write_sample_partitions(sample: pd.DataFrame, directory: Path, count: int) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    assignments = sample.extraction_request_id.map(lambda value: hash_int(value) % count)
    paths: list[Path] = []
    for index in range(count):
        path = directory / f"shard-{index:03d}-of-{count:03d}.parquet"
        sample.loc[assignments == index].to_parquet(path, index=False)
        paths.append(path)
    return paths


def count_jsonl_rows(root: Path) -> tuple[int, int]:
    rows = internal_errors = 0
    for path in root.glob("shard-*-of-*/*.jsonl"):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rows += 1
                value = json.loads(line)
                internal_errors += value.get("parser_status") == "extractor_internal_error"
    return rows, internal_errors


def grammar_smoke_rows(source_side: str) -> pd.DataFrame:
    """Exercise each frozen parser, including C absent from this population."""

    sources = {
        "c": "int target(int x) { return x ? x : 0; }\n",
        "cpp": "class Box { public: int target(int x) { return x ? x : 0; } };\n",
        "java": "class Box { int target(int x) { return x > 0 ? x : 0; } }\n",
        "python": "def target(x):\n    return x if x else 0\n",
    }
    rows: list[dict[str, Any]] = []
    for language, source in sources.items():
        row: dict[str, Any] = {
            "row_id": f"grammar-smoke-{language}",
            "extraction_request_id": f"grammar-smoke-{source_side}-{language}",
            "source_side": source_side,
            "language": language,
            "source_scope": "full_file",
            "function_name": "target",
            "class_name": "Box" if language in {"cpp", "java"} else "",
        }
        if source_side == "fixed":
            row["fixed_full_source"] = source
        else:
            row["source_text"] = source
        rows.append(row)
    return pd.DataFrame(rows).fillna("")


def run_validator(
    *, metric_pattern: str, request_input: Path, report: Path,
) -> tuple[dict[str, Any], subprocess.CompletedProcess[str]]:
    command = [
        sys.executable, str(VALIDATOR), metric_pattern,
        "--report", str(report), "--request-input", str(request_input),
        "--require-source-proof",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    value = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
    return value, completed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-dir", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--per-cell", type=int, default=15)
    parser.add_argument("--retained-per-cell", type=int, default=256)
    parser.add_argument("--scaling-sample-rows", type=int, default=512)
    parser.add_argument("--sample-partitions", type=int, default=16)
    parser.add_argument("--worker-count", type=int, action="append", default=[])
    parser.add_argument("--source-side", choices=("faulty", "fixed"), default="faulty")
    parser.add_argument("--population-candidate-rows", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if min(args.per_cell, args.retained_per_cell, args.scaling_sample_rows, args.sample_partitions) < 1:
        parser.error("sample sizes and --sample-partitions must be positive")
    if args.retained_per_cell < args.per_cell:
        parser.error("--retained-per-cell must be at least --per-cell")
    worker_counts = sorted(set(args.worker_count or [1, 4, 8]))
    if not worker_counts or min(worker_counts) < 1:
        parser.error("worker counts must be positive")
    paths = sorted(args.request_dir.resolve().glob("shard-*-of-*.parquet"))
    if not paths:
        parser.error("no prepared request shards found")

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            parser.error(f"{output_dir} is nonempty; pass --overwrite")
        allowed = {
            "latency_sample.parquet", "scaling_sample.parquet",
            "row_timings.parquet", "partitions", "runs", "sample.parquet",
            "grammar_smoke.parquet", "grammar_smoke", "grammar_smoke.validation.json",
        }
        unexpected = sorted(child.name for child in output_dir.iterdir() if child.name not in allowed)
        if unexpected:
            parser.error(f"refusing overwrite with unexpected benchmark paths: {unexpected}")
        for child in list(output_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    pool, cached_population = sample_cached_rows(
        paths, args.retained_per_cell, args.source_side,
    )
    balanced_counts = {key: args.per_cell for key in cached_population}
    sample = select_per_cell(pool, balanced_counts)
    sample_path = output_dir / "latency_sample.parquet"
    sample.to_parquet(sample_path, index=False)

    population_total = sum(cached_population.values())
    scaling_counts = {
        key: max(5, round(args.scaling_sample_rows * count / population_total))
        for key, count in cached_population.items()
    }
    scaling_sample = select_per_cell(pool, scaling_counts)
    scaling_sample_path = output_dir / "scaling_sample.parquet"
    scaling_sample.to_parquet(scaling_sample_path, index=False)

    timing_rows: list[dict[str, Any]] = []
    for record in sample.to_dict(orient="records"):
        started = time.perf_counter()
        result = extract_record(record, args.source_side)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        timing_rows.append({
            "row_id": str(record["row_id"]),
            "extraction_request_id": str(record["extraction_request_id"]),
            "language": str(record["language"]),
            "size_stratum": str(record["benchmark_size_stratum"]),
            "source_size_bytes": int(record["benchmark_source_size_bytes"]),
            "elapsed_ms": elapsed_ms,
            "parser_status": result.get("parser_status"),
            "entity_match_status": result.get("entity_match_status"),
        })
    timings = pd.DataFrame(timing_rows)
    timings_path = output_dir / "row_timings.parquet"
    timings.to_parquet(timings_path, index=False)

    grammar_sample = grammar_smoke_rows(args.source_side)
    grammar_sample_path = output_dir / "grammar_smoke.parquet"
    grammar_sample.to_parquet(grammar_sample_path, index=False)
    grammar_output = output_dir / "grammar_smoke"
    grammar_command = [
        sys.executable, str(STATIC_ENGINE), "--input", str(grammar_sample_path),
        "--output-dir", str(grammar_output), "--source-side", args.source_side,
        "--shard-size", "4", "--no-resume",
    ]
    grammar_completed = subprocess.run(
        grammar_command, check=False, capture_output=True, text=True,
    )
    grammar_validation_path = output_dir / "grammar_smoke.validation.json"
    grammar_validation, grammar_validator_completed = run_validator(
        metric_pattern=str(grammar_output), request_input=grammar_sample_path,
        report=grammar_validation_path,
    )
    grammar_rows = []
    for path in sorted(grammar_output.glob("part-*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            grammar_rows.extend(json.loads(line) for line in handle if line.strip())
    grammar_languages = sorted(str(row.get("language")) for row in grammar_rows)
    grammar_internal_errors = sum(
        row.get("parser_status") == "extractor_internal_error" for row in grammar_rows
    )

    latency_by_cell: dict[str, Any] = {}
    for (language, size_stratum), group in timings.groupby(["language", "size_stratum"], sort=True):
        latency_by_cell[f"{language}:{size_stratum}"] = {
            "elapsed_ms": percentiles(group.elapsed_ms),
            "source_size_bytes": percentiles(group.source_size_bytes.astype(float)),
            "parser_status_counts": group.parser_status.value_counts().sort_index().to_dict(),
            "entity_match_status_counts": group.entity_match_status.value_counts().sort_index().to_dict(),
        }

    partition_dir = output_dir / "partitions"
    partition_paths = write_sample_partitions(scaling_sample, partition_dir, args.sample_partitions)
    partition_row_counts = [len(pd.read_parquet(path, columns=["row_id"])) for path in partition_paths]
    population_candidate_rows = args.population_candidate_rows or sum(
        len(pd.read_parquet(path, columns=["row_id"])) for path in paths
    )
    scaling: list[dict[str, Any]] = []
    for workers in worker_counts:
        run_root = output_dir / "runs" / f"workers-{workers:02d}"
        command = [
            sys.executable, str(RUNNER), "--input-dir", str(partition_dir),
            "--output-root", str(run_root), "--source-side", args.source_side,
            "--limit-partitions", str(args.sample_partitions),
            "--max-workers", str(workers), "--no-resume",
        ]
        started = time.monotonic()
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        wall_seconds = time.monotonic() - started
        rows, internal_errors = count_jsonl_rows(run_root)
        validation_path = output_dir / "runs" / f"workers-{workers:02d}.validation.json"
        validation, validator_completed = run_validator(
            metric_pattern=str(run_root / "shard-*-of-*" / "part-*.jsonl"),
            request_input=partition_dir, report=validation_path,
        )
        throughput = rows / wall_seconds if wall_seconds else 0.0
        scaling.append({
            "workers": workers, "wall_seconds": wall_seconds,
            "rows": rows, "rows_per_second": throughput,
            "internal_error_rows": internal_errors,
            "exit_code": completed.returncode,
            "validation_exit_code": validator_completed.returncode,
            "validation": {
                "path": str(validation_path),
                "sha256": sha256_file(validation_path) if validation_path.is_file() else None,
                "valid": validation.get("valid"),
                "source_proof_complete": validation.get("source_proof_complete"),
                "row_count": validation.get("row_count"),
                "request_count": validation.get("request_count"),
                "error_count_retained": validation.get("error_count_retained"),
            },
            "projected_population_wall_seconds": (
                population_candidate_rows / throughput if throughput else None
            ),
            "stdout": completed.stdout[-4000:], "stderr": completed.stderr[-4000:],
        })

    successful = [
        item for item in scaling
        if item["exit_code"] == 0 and item["rows"] == len(scaling_sample)
        and item["internal_error_rows"] == 0
        and item["validation_exit_code"] == 0
        and item["validation"]["valid"] is True
        and item["validation"]["source_proof_complete"] is True
        and item["validation"]["row_count"] == len(scaling_sample)
        and item["validation"]["request_count"] == len(scaling_sample)
    ]
    best_rate = max((item["rows_per_second"] for item in successful), default=0.0)
    # Prefer the smallest worker count within 95% of peak throughput. This
    # avoids consuming twice the processes for a statistically negligible gain.
    efficient = [item for item in successful if item["rows_per_second"] >= 0.95 * best_rate]
    best = min(efficient, key=lambda item: item["workers"]) if efficient else None
    direct_weighted_mean_ms = sum(
        cached_population[key] * latency_by_cell[key]["elapsed_ms"]["mean"]
        for key in cached_population
    ) / population_total
    grammar_gate = bool(
        grammar_completed.returncode == 0
        and grammar_validator_completed.returncode == 0
        and grammar_validation.get("valid") is True
        and grammar_validation.get("source_proof_complete") is True
        and grammar_validation.get("row_count") == 4
        and grammar_validation.get("request_count") == 4
        and grammar_languages == ["c", "cpp", "java", "python"]
        and grammar_internal_errors == 0
    )
    report = {
        "schema_version": 1, "engine": "benchmark_static_partitions",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "bounded_benchmark_only": True, "source_side": args.source_side,
        "sample_rule": (
            "minimum sha256(extraction_request_id) within each language and fixed "
            "full-file size stratum"
        ),
        "size_strata_bytes": {
            "small_le_8k": [0, 8192],
            "medium_8k_to_64k": [8193, 65536],
            "large_gt_64k": [65537, None],
        },
        "cached_population_cell_counts": cached_population,
        "latency_sample_rows": len(sample),
        "latency_sample_rows_per_cell": args.per_cell,
        "scaling_sample_rows": len(scaling_sample),
        "scaling_sample_cell_counts": scaling_counts,
        "direct_latency_overall_ms": percentiles(timings.elapsed_ms),
        "direct_population_weighted_mean_ms": direct_weighted_mean_ms,
        "direct_population_weighted_ideal_wall_seconds_at_workers": {
            str(workers): population_candidate_rows * direct_weighted_mean_ms / 1000.0 / workers
            for workers in worker_counts
        },
        "direct_latency_by_cell": latency_by_cell,
        "direct_internal_error_rows": int((timings.parser_status == "extractor_internal_error").sum()),
        "grammar_smoke": {
            "languages": grammar_languages,
            "expected_languages": ["c", "cpp", "java", "python"],
            "output_rows": len(grammar_rows),
            "internal_error_rows": grammar_internal_errors,
            "engine_exit_code": grammar_completed.returncode,
            "validator_exit_code": grammar_validator_completed.returncode,
            "valid": grammar_gate,
            "source_proof_complete": grammar_validation.get("source_proof_complete"),
            "sample": {"path": str(grammar_sample_path), "sha256": sha256_file(grammar_sample_path)},
            "validation": {
                "path": str(grammar_validation_path),
                "sha256": sha256_file(grammar_validation_path) if grammar_validation_path.is_file() else None,
            },
        },
        "sample_partition_count": args.sample_partitions,
        "sample_partition_row_count_min": min(partition_row_counts),
        "sample_partition_row_count_max": max(partition_row_counts),
        "end_to_end_scaling": scaling,
        "recommended_workers": best["workers"] if best else None,
        "recommended_workers_basis": (
            "smallest worker count within 95% of peak observed end-to-end throughput "
            "on the cached-population-weighted sample"
            if best else "no successful scaling measurement"
        ),
        "projected_candidate_rows": population_candidate_rows,
        "projected_wall_seconds": (
            best["projected_population_wall_seconds"] if best else None
        ),
        "full_launch_recommended": bool(
            best and len(successful) == len(worker_counts) and grammar_gate
            and int((timings.parser_status == "extractor_internal_error").sum()) == 0
        ),
        "artifacts": {
            "latency_sample": {"path": str(sample_path), "sha256": sha256_file(sample_path)},
            "scaling_sample": {"path": str(scaling_sample_path), "sha256": sha256_file(scaling_sample_path)},
            "row_timings": {"path": str(timings_path), "sha256": sha256_file(timings_path)},
            "partition_directory": str(partition_dir),
        },
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
        "contracts": {
            str(PIPELINE_CONTRACT): sha256_file(PIPELINE_CONTRACT),
            str(PAPER_CONTRACT): sha256_file(PAPER_CONTRACT),
            str(SEMANTICS_PATH): sha256_file(SEMANTICS_PATH),
        },
        "implementations": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(RUNNER): sha256_file(RUNNER),
            str(STATIC_ENGINE): sha256_file(STATIC_ENGINE),
            str(VALIDATOR): sha256_file(VALIDATOR),
        },
    }
    report_path = args.report.resolve()
    atomic_json(report, report_path)
    print(json.dumps({
        "report": str(report_path), "sample_rows": len(sample),
        "p50_ms": report["direct_latency_overall_ms"]["p50"],
        "p95_ms": report["direct_latency_overall_ms"]["p95"],
        "recommended_workers": report["recommended_workers"],
        "projected_wall_seconds": report["projected_wall_seconds"],
        "full_launch_recommended": report["full_launch_recommended"],
    }, indent=2, sort_keys=True))
    return 0 if report["full_launch_recommended"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
