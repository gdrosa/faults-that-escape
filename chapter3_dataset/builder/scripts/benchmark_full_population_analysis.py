#!/usr/bin/env python3
"""Benchmark post-assembly analysis kernels without opening final datasets.

The benchmark uses deterministic synthetic numeric data plus the frozen job
matrix.  It may read the observation ledger only for language/cohort
cardinalities; it never reads or creates a final metric dataset and never
launches an extractor.  Its estimate is deliberately conservative and is an
execution-planning artifact, not a scientific result.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

# Match the production runner's one-thread-per-estimator execution contract.
for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import numpy as np
import pandas as pd

import run_full_population_analysis as analysis


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_PROTOCOL = EXPERIMENT / "config/full_population_analysis_protocol.yaml"
DEFAULT_LEDGER = EXPERIMENT / "data/interim/observation_ledger.parquet"


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def population_counts(protocol: Mapping[str, Any], ledger_path: Path) -> dict[str, Any]:
    if not ledger_path.is_file():
        raise analysis.AnalysisError(f"observation ledger missing: {ledger_path}")
    ledger = pd.read_parquet(ledger_path)
    ledger = ledger[ledger["included_in_labelled_analysis"].astype(bool)].copy()
    ledger["row_id"] = ledger["canonical_row_id"].astype(str)
    ledger["label_binary"] = ledger["residuality"].map({"residual": 1, "non_residual": 0})
    cohorts = analysis.build_characterization_cohorts(ledger, protocol)
    full = cohorts.groupby("language_group").size().to_dict()
    balanced = cohorts[cohorts.project_matched_balanced].groupby("language_group").size().to_dict()
    return {
        "full_population": {str(key): int(value) for key, value in full.items()},
        "project_matched_balanced": {
            str(key): int(value) for key, value in balanced.items()
        },
        "total": int(len(cohorts)),
    }


def scenario_rows(scenario: str, populations: Mapping[str, Any], role: str) -> int:
    full = populations["full_population"]
    total = int(populations["total"])
    if scenario.startswith("within_language_group_cv:"):
        rows = int(full[scenario.rsplit(":", 1)[-1]])
        return math.ceil(rows * (0.8 if role == "train" else 0.2))
    if scenario == "pooled_group_cv":
        return math.ceil(total * (0.8 if role == "train" else 0.2))
    if scenario.startswith("characterization_diagnostic_group_cv:"):
        rows = int(populations["project_matched_balanced"][scenario.rsplit(":", 1)[-1]])
        return math.ceil(rows * (0.8 if role == "train" else 0.2))
    if scenario.startswith("leave_one_language_out:"):
        held_out = int(full[scenario.rsplit(":", 1)[-1]])
        return total - held_out if role == "train" else held_out
    if scenario.startswith("python_external"):
        return 4000 if role == "train" else 505
    raise analysis.AnalysisError(f"unknown runtime scenario {scenario}")


def timed(callable_: Any) -> float:
    started = time.perf_counter()
    callable_()
    return time.perf_counter() - started


def benchmark_kernels(
    protocol: Mapping[str, Any], *, rows: int, features: int, replicates: int,
    seed: int, workers: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    labels = np.tile(np.asarray([0, 1], dtype=np.int8), math.ceil(rows / 2))[:rows]
    rng.shuffle(labels)
    groups = np.asarray([f"g{value}" for value in rng.integers(0, max(20, rows // 20), size=rows)])
    values = pd.Series(rng.lognormal(size=rows))
    delta_seconds = timed(lambda: analysis.project_cluster_bootstrap_delta(
        values, pd.Series(labels), pd.Series(groups), replicates=replicates, seed=seed,
    ))
    predictions = pd.DataFrame({
        "leakage_component_id": groups, "y_true": labels,
        "y_pred": rng.integers(0, 2, size=rows), "score": rng.random(rows),
    })
    prediction_ci_seconds = timed(lambda: analysis.cluster_bootstrap_metric_intervals(
        predictions, replicates=replicates, seed=seed,
    ))
    parallel_delta_seconds = timed(lambda: analysis.threaded_map(
        lambda item: analysis.project_cluster_bootstrap_delta(
            values, pd.Series(labels), pd.Series(groups),
            replicates=replicates, seed=seed + int(item["index"]),
        ),
        [{"index": index} for index in range(workers)], workers=workers,
    ))
    parallel_prediction_ci_seconds = timed(lambda: analysis.threaded_map(
        lambda item: analysis.cluster_bootstrap_metric_intervals(
            predictions, replicates=replicates, seed=seed + int(item["index"]),
        ),
        [{"index": index} for index in range(workers)], workers=workers,
    ))

    model_rows = min(rows, 5000)
    X = pd.DataFrame(
        rng.normal(size=(model_rows, features)),
        columns=[f"feature_{index}" for index in range(features)],
    )
    y = np.tile(np.asarray([0, 1], dtype=np.int8), math.ceil(model_rows / 2))[:model_rows]
    model_times: dict[str, float] = {}
    def fit_supervised(name: str) -> None:
        parameters = analysis.resolve_training_dependent_parameters(
            protocol["prediction"]["unified_extension_fixed_models"][name], y,
        )
        model = analysis._supervised_estimator(name, parameters, seed)
        model.fit(X.to_numpy(dtype=float), y)

    for name in protocol["prediction"]["supervised_models"]:
        model_times[name] = timed(lambda name=str(name): fit_supervised(name))
    parallel_model_seconds = timed(lambda: analysis.threaded_map(
        lambda item: fit_supervised(str(item["name"])),
        [{"name": name} for name in model_times], workers=workers,
    ))

    one_class_rows = X.iloc[y == 0]
    one_class_times: dict[str, float] = {}
    for name, cfg in protocol["prediction"]["one_class_models"]["models"].items():
        def fit_one(name: str = str(name), cfg: Mapping[str, Any] = cfg) -> None:
            from sklearn.ensemble import IsolationForest
            from sklearn.neighbors import LocalOutlierFactor
            from sklearn.svm import OneClassSVM

            constructors = {
                "isolation_forest": IsolationForest,
                "one_class_svm": OneClassSVM,
                "local_outlier_factor": LocalOutlierFactor,
            }
            constructors[name](**dict(cfg)).fit(one_class_rows.to_numpy(dtype=float))

        one_class_times[str(name)] = timed(fit_one)
    return {
        "rows": rows, "features": features, "replicates": replicates,
        "model_rows": model_rows,
        "one_class_model_rows": len(one_class_rows),
        "workers": workers,
        "project_delta_seconds": delta_seconds,
        "parallel_project_delta_seconds": parallel_delta_seconds,
        "prediction_ci_seconds": prediction_ci_seconds,
        "parallel_prediction_ci_seconds": parallel_prediction_ci_seconds,
        "supervised_fit_seconds": model_times,
        "parallel_supervised_fit_seconds": parallel_model_seconds,
        "one_class_fit_seconds": one_class_times,
    }


def scheduled_wall_seconds(durations: Sequence[float], workers: int) -> float:
    """Deterministic list-scheduler bound matching the checkpoint worker pool."""
    lanes = [0.0] * workers
    for duration in durations:
        lane = min(range(workers), key=lanes.__getitem__)
        lanes[lane] += float(duration)
    return max(lanes, default=0.0)


def estimate_runtime(
    protocol: Mapping[str, Any], populations: Mapping[str, Any], kernels: Mapping[str, Any],
) -> dict[str, Any]:
    characterization_jobs = analysis.characterization_jobs(protocol)
    prediction_jobs = analysis.prediction_jobs(protocol)
    benchmark_rows = int(kernels["rows"])
    benchmark_replicates = int(kernels["replicates"])
    workers = int(kernels["workers"])
    target_replicates = int(
        protocol["characterization"]["univariate"]["confidence_interval"]["replicates"]
    )
    delta_unit = float(kernels["project_delta_seconds"]) / (
        benchmark_rows * benchmark_replicates
    )
    characterization_durations: list[float] = []
    for job in characterization_jobs:
        rows = int(populations[job["analysis_cohort"]][job["language_group"]])
        multiplier = 4 if job["kind"] == "repair" else 1 if job["kind"] in {"univariate", "issue"} else 0
        characterization_durations.append(multiplier * (
            0.015 + delta_unit * rows * target_replicates
        ))
    # PCA, correlations, linkage, publication and FDR allowance.
    multivariate_allowance = float(
        protocol["runtime_budget"]["conservative_allowances"][
            "multivariate_characterization_seconds_per_job"
        ]
    )
    characterization_seconds = sum(characterization_durations) + (
        multivariate_allowance
        * sum(job["kind"] == "multivariate" for job in characterization_jobs)
    )
    delta_parallel_factor = max(
        1.0,
        float(kernels["parallel_project_delta_seconds"])
        / max(float(kernels["project_delta_seconds"]), 1e-9),
    )
    characterization_parallel_seconds = (
        scheduled_wall_seconds(characterization_durations, workers)
        * delta_parallel_factor
        + multivariate_allowance
        * sum(job["kind"] == "multivariate" for job in characterization_jobs)
    )

    fit_times = kernels["supervised_fit_seconds"]
    model_rows = int(kernels["model_rows"])
    supervised_durations: dict[str, list[float]] = {"primary": [], "dependent": []}
    grid_candidates = {
        name: math.prod(len(values) for values in cfg.get("grid", {}).values())
        for name, cfg in protocol["prediction"]["supervised_models"].items()
    }
    for job in prediction_jobs:
        if job["kind"] != "supervised":
            continue
        train_rows = scenario_rows(str(job["scenario"]), populations, "train")
        scale = max(train_rows / model_rows, 1.0) ** 1.10
        fits = 1
        if job["model_protocol"] == "python_prediction_grid":
            fits += int(protocol["leakage_controls"]["inner_validation"]["folds"]) * grid_candidates[job["model"]]
        duration = float(fit_times[job["model"]]) * scale * fits
        wave = "dependent" if job.get("tuning_parent_job_id") else "primary"
        supervised_durations[wave].append(duration)
    supervised_seconds = sum(map(sum, supervised_durations.values()))
    ideal_probe = max(map(float, fit_times.values()))
    model_contention_factor = max(
        1.0, float(kernels["parallel_supervised_fit_seconds"]) / max(ideal_probe, 1e-9),
    )
    supervised_parallel_seconds = model_contention_factor * sum(
        scheduled_wall_seconds(durations, workers)
        for durations in supervised_durations.values()
    )

    one_class_durations: list[float] = []
    for job in prediction_jobs:
        if not str(job["kind"]).startswith("one_class"):
            continue
        train_rows = scenario_rows(str(job["scenario"]), populations, "train")
        if job["kind"] == "one_class_clean":
            train_rows = min(
                train_rows,
                int(protocol["prediction"]["one_class_models"]["clean_only_extension"][
                    "maximum_fit_rows"
                ]),
            )
        exponent = {
            "isolation_forest": 1.10,
            "one_class_svm": 2.0,
            "local_outlier_factor": 1.5,
        }[job["model"]]
        scale = max(train_rows / int(kernels["one_class_model_rows"]), 1.0) ** exponent
        one_class_durations.append(
            float(kernels["one_class_fit_seconds"][job["model"]]) * scale
        )
    one_class_seconds = sum(one_class_durations)
    one_class_parallel_seconds = scheduled_wall_seconds(one_class_durations, workers)

    prediction_ci_unit = float(kernels["prediction_ci_seconds"]) / (
        benchmark_rows * benchmark_replicates
    )
    prediction_ci_durations = [
        0.02 + prediction_ci_unit
        * scenario_rows(str(job["scenario"]), populations, "test")
        * int(protocol["prediction"]["evaluation"]["confidence_intervals"]["replicates"])
        for job in prediction_jobs
    ]
    aggregate_groups = len({
        (job["scenario"], job["feature_view"], job["model"], job["kind"])
        for job in prediction_jobs
    })
    aggregate_ci_duration = (
        0.02 + prediction_ci_unit * max(populations["total"] // 5, 505)
        * int(protocol["prediction"]["evaluation"]["confidence_intervals"]["replicates"])
    )
    prediction_ci_seconds = sum(prediction_ci_durations) + aggregate_groups * aggregate_ci_duration
    ci_parallel_factor = max(
        1.0,
        float(kernels["parallel_prediction_ci_seconds"])
        / max(float(kernels["prediction_ci_seconds"]), 1e-9),
    )
    prediction_ci_parallel_seconds = ci_parallel_factor * (
        scheduled_wall_seconds(prediction_ci_durations, workers)
        + scheduled_wall_seconds([aggregate_ci_duration] * aggregate_groups, workers)
    )
    # Conservative fixed allowance for three paper-required SHAP jobs, Parquet I/O,
    # checkpoint hashing, aggregation, and filesystem contention.
    overhead_seconds = float(
        protocol["runtime_budget"]["conservative_allowances"][
            "shap_io_checkpoint_hours"
        ]
    ) * 3600
    components = {
        "characterization": characterization_seconds,
        "supervised_training": supervised_seconds,
        "one_class_training": one_class_seconds,
        "prediction_confidence_intervals": prediction_ci_seconds,
        "shap_io_checkpoint_overhead_allowance": overhead_seconds,
    }
    parallel_components = {
        "characterization": characterization_parallel_seconds,
        "supervised_training": supervised_parallel_seconds,
        "one_class_training": one_class_parallel_seconds,
        "prediction_confidence_intervals": prediction_ci_parallel_seconds,
        "shap_io_checkpoint_overhead_allowance": overhead_seconds,
    }
    total = sum(components.values())
    parallel_total = sum(parallel_components.values())
    target = float(protocol["runtime_budget"]["wall_clock_target_hours"])
    return {
        "components_seconds": components,
        "parallel_components_seconds": parallel_components,
        "estimated_serial_hours": total / 3600,
        "estimated_parallel_wall_hours": parallel_total / 3600,
        "wall_clock_target_hours": target,
        "target_met": parallel_total / 3600 <= target,
        "workers": workers,
        "measured_contention_factors": {
            "characterization": delta_parallel_factor,
            "supervised_models": model_contention_factor,
            "prediction_confidence_intervals": ci_parallel_factor,
        },
        "characterization_jobs": len(characterization_jobs),
        "prediction_jobs": len(prediction_jobs),
        "prediction_job_kinds": dict(Counter(job["kind"] for job in prediction_jobs)),
        "grid_search_jobs": sum(
            job["model_protocol"] == "python_prediction_grid" for job in prediction_jobs
        ),
        "parameter_reuse_jobs": sum(
            job["model_protocol"] == "reuse_full_view_parameters" for job in prediction_jobs
        ),
        "aggregate_prediction_groups": aggregate_groups,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    result.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    result.add_argument("--rows", type=int, default=5000)
    result.add_argument("--features", type=int, default=84)
    result.add_argument("--replicates", type=int, default=100)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--workers", type=int)
    result.add_argument("--output", type=Path)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.rows < 200 or args.features < 2 or args.replicates < 10:
        raise SystemExit("benchmark requires rows>=200, features>=2, replicates>=10")
    validated = analysis.validate_protocol(args.protocol.resolve())
    protocol = validated["protocol"]
    workers = args.workers or int(
        protocol["runtime_budget"]["parallel_execution"]["recommended_workers"]
    )
    analysis.validate_worker_count(protocol, workers)
    populations = population_counts(protocol, args.ledger.resolve())
    kernels = benchmark_kernels(
        protocol, rows=args.rows, features=args.features,
        replicates=args.replicates, seed=args.seed, workers=workers,
    )
    estimate = estimate_runtime(protocol, populations, kernels)
    output = args.output.resolve() if args.output else analysis.resolve_experiment_path(
        protocol["runtime_budget"]["benchmark_output"]
    )
    payload = {
        "schema_version": 1, "stage": "full_population_analysis_runtime_benchmark",
        "created_at_utc": analysis.utcnow(), "complete": True,
        "protocol": {"path": str(args.protocol.resolve()), "sha256": analysis.sha256_file(args.protocol.resolve())},
        "implementation": {"path": str(SCRIPT), "sha256": analysis.sha256_file(SCRIPT)},
        "analysis_implementation_sha256": analysis.sha256_file(analysis.SCRIPT),
        "ledger": {"path": str(args.ledger.resolve()), "sha256": analysis.sha256_file(args.ledger.resolve())},
        "synthetic_kernel_benchmark": kernels, "population_counts": populations,
        "estimate": estimate,
        "invariants": {
            "final_metric_datasets_opened": False, "analysis_jobs_launched": False,
            "extractors_launched": False, "understand_used": False,
            "released_numeric_metrics_used": False,
        },
    }
    atomic_json(output, payload)
    print(analysis.canonical_json({
        "output": str(output), "estimated_serial_hours": estimate["estimated_serial_hours"],
        "estimated_parallel_wall_hours": estimate["estimated_parallel_wall_hours"],
        "target_met": estimate["target_met"],
    }))
    return 0 if estimate["target_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
