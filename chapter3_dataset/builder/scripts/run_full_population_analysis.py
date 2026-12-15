#!/usr/bin/env python3
"""Run the post-assembly characterization and prediction experiments.

The program is deliberately separated from all extraction code.  It accepts
only artifacts named and hashed by the complete final-assembly manifest.  A
preflight against an absent or incomplete assembly never opens a Parquet file.

Execution is resumable at deterministic job boundaries.  A checkpoint is
reused only when it binds the protocol, assembly manifest, implementation,
input files, feature view, split, and seed.  Paper diagnostics and unified
extensions retain different scenario names throughout the outputs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

# Every estimator is intentionally single-threaded; concurrency exists only at
# independent checkpoint boundaries.  Set these before importing numerical
# libraries so a four-worker run cannot silently become a 40+ thread run.
for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
WORKSPACE = SCRIPT.parents[4]
DEFAULT_PROTOCOL = EXPERIMENT / "config/full_population_analysis_protocol.yaml"
ENGINE_VERSION = "2.0.0"


class AnalysisError(RuntimeError):
    """A frozen protocol, provenance, leakage, or completion gate failed."""


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(*values: Any) -> str:
    return sha256_bytes("\x1f".join(clean(value) for value in values).encode("utf-8"))


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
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


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.parquet", dir=path.parent)
    os.close(descriptor)
    try:
        frame.to_parquet(temporary, index=False, compression="zstd")
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.csv", dir=path.parent)
    os.close(descriptor)
    try:
        frame.to_csv(temporary, index=False)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AnalysisError(f"YAML document is not a mapping: {path}")
    return payload


def resolve_experiment_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (EXPERIMENT / path).resolve()


def resolve_workspace_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (WORKSPACE / path).resolve()


def resolve_manifest_path(value: str | Path, expected: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    candidates = [(WORKSPACE / path).resolve(), (EXPERIMENT / path).resolve()]
    if expected is not None:
        for candidate in candidates:
            if candidate == expected.resolve():
                return candidate
    return candidates[0]


def metric_inventory(union: Mapping[str, Any]) -> dict[str, Any]:
    rows = list(union.get("metrics", []))
    ids = [clean(row.get("id")) for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise AnalysisError("metric union is empty or contains duplicate IDs")
    by_id = {clean(row["id"]): dict(row) for row in rows}
    pre_outcome = [metric for metric in ids if not metric.startswith("issue_")]
    issue = [metric for metric in ids if metric.startswith("issue_")]
    repair = list(map(str, union.get("repair_protocol", {}).get("base_metric_ids", [])))
    return {
        "all": ids,
        "all_set": set(ids),
        "pre_outcome": pre_outcome,
        "issue": issue,
        "repair": repair,
        "by_id": by_id,
    }


def resolve_metric_sets(protocol: Mapping[str, Any], inventory: Mapping[str, Any]) -> dict[str, list[str]]:
    specs = protocol.get("metric_sets", {})
    resolved: dict[str, list[str]] = {"all_pre_outcome_union": list(inventory["pre_outcome"])}
    visiting: set[str] = set()

    def visit(name: str) -> list[str]:
        if name in resolved:
            return resolved[name]
        if name in visiting:
            raise AnalysisError(f"cyclic metric-set derivation at {name}")
        if name not in specs:
            raise AnalysisError(f"unknown metric set {name}")
        visiting.add(name)
        spec = specs[name]
        if "metrics" in spec:
            values = list(map(str, spec["metrics"]))
        else:
            derive = spec.get("derive", {})
            values = list(visit(str(derive.get("from"))))
            remove = set(map(str, derive.get("exclude", derive.get("remove", []))))
            values = [value for value in values if value not in remove]
            for value in map(str, derive.get("add", [])):
                if value not in values:
                    values.append(value)
        visiting.remove(name)
        if len(values) != len(set(values)):
            raise AnalysisError(f"metric set {name} contains duplicates")
        unknown = set(values) - inventory["all_set"]
        if unknown:
            raise AnalysisError(f"metric set {name} contains unknown metrics: {sorted(unknown)}")
        expected = int(spec.get("expected_count", len(values)))
        if len(values) != expected:
            raise AnalysisError(f"metric set {name}: expected {expected}, resolved {len(values)}")
        resolved[name] = values
        return values

    for name in specs:
        visit(str(name))
    return resolved


def metric_family(metric: str) -> str:
    if metric == "entropy":
        return "statistical"
    if metric.startswith("product_"):
        return "function_product"
    if metric.startswith("file_"):
        return "file_product"
    if metric.startswith("class_"):
        return "class_product"
    if metric.startswith("process_"):
        return "process"
    raise AnalysisError(f"metric has no predictor family: {metric}")


def forbidden_feature_reasons(metric: str, protocol: Mapping[str, Any]) -> list[str]:
    policy = protocol["predictor_admissibility"]
    reasons: list[str] = []
    if metric in set(map(str, policy.get("forbidden_exact", []))):
        reasons.append("forbidden_exact")
    for value in map(str, policy.get("forbidden_prefixes", [])):
        if metric.startswith(value):
            reasons.append(f"forbidden_prefix:{value}")
    for value in map(str, policy.get("forbidden_suffixes", [])):
        if metric.endswith(value):
            reasons.append(f"forbidden_suffix:{value}")
    for value in map(str, policy.get("forbidden_substrings", [])):
        if value in metric:
            reasons.append(f"forbidden_substring:{value}")
    return reasons


def validate_feature_set(
    features: Sequence[str], protocol: Mapping[str, Any], inventory: Mapping[str, Any], *, label: str,
) -> None:
    values = list(map(str, features))
    if not values or len(values) != len(set(values)):
        raise AnalysisError(f"{label}: feature list is empty or duplicated")
    unknown = set(values) - set(inventory["pre_outcome"])
    if unknown:
        raise AnalysisError(f"{label}: non-metric or post-outcome predictors: {sorted(unknown)}")
    violations = {metric: forbidden_feature_reasons(metric, protocol) for metric in values}
    violations = {metric: reasons for metric, reasons in violations.items() if reasons}
    if violations:
        raise AnalysisError(f"{label}: forbidden predictors: {violations}")


def feature_view(base: Sequence[str], name: str, protocol: Mapping[str, Any]) -> list[str]:
    spec = protocol["prediction"]["feature_views"][name]
    include = set(map(str, spec.get("include_families", [])))
    exclude = set(map(str, spec.get("exclude_families", [])))
    result = [
        metric for metric in base
        if (not include or metric_family(metric) in include) and metric_family(metric) not in exclude
    ]
    if not result:
        raise AnalysisError(f"feature view {name} resolved to zero predictors")
    return result


def validate_protocol(protocol_path: Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    protocol = load_yaml(protocol_path)
    if int(protocol.get("schema_version", 0)) != 2:
        raise AnalysisError("unsupported analysis protocol schema")
    union_spec = protocol["authoritative_inputs"]["metric_union"]
    union_path = resolve_experiment_path(union_spec["path"])
    if not union_path.is_file():
        raise AnalysisError(f"metric union missing: {union_path}")
    observed_hash = sha256_file(union_path)
    if observed_hash != clean(union_spec["sha256"]):
        raise AnalysisError("metric union differs from analysis protocol binding")
    union = load_yaml(union_path)
    inventory = metric_inventory(union)
    sets = resolve_metric_sets(protocol, inventory)
    if len(inventory["all"]) != 89 or len(inventory["pre_outcome"]) != 86:
        raise AnalysisError("analysis expects the frozen 89/86 metric inventory")
    for name, features in sets.items():
        if name == "all_pre_outcome_union" or not any(metric.startswith("issue_") for metric in features):
            validate_feature_set(features, protocol, inventory, label=name)
    if "class_countclasscoupled" not in sets["python_released_83"]:
        raise AnalysisError("released Python 83-set must retain CBO")
    if set(sets["python_released_83"]) != set(inventory["pre_outcome"]) - {
        "entropy", "process_fix_commits", "process_total_modified_statements",
    }:
        raise AnalysisError("released Python 83-set differs from frozen artifact feature list")
    if not set(inventory["repair"]) <= set(inventory["pre_outcome"]):
        raise AnalysisError("repair metrics are outside the pre-outcome union")
    categories = protocol["characterization"]["pca_metric_categories"]["categories"]
    category_metrics = [metric for metrics in categories.values() for metric in metrics]
    if (
        len(category_metrics) != len(set(category_metrics))
        or not set(category_metrics) <= set(inventory["pre_outcome"])
        or not set().union(*(
            set(sets[name]) for name in (
                "characterization_candidates_44", "characterization_executed_cpp_36",
                "characterization_executed_java_36",
            )
        )) <= set(category_metrics)
    ):
        raise AnalysisError("PCA metric-category mapping is duplicated, unknown, or incomplete")
    for view in protocol["prediction"]["feature_views"]:
        validate_feature_set(
            feature_view(sets["unified_common_84"], str(view), protocol),
            protocol, inventory, label=f"feature_view:{view}",
        )
    execution = protocol["prediction"]["feature_view_execution"]
    configured_scenarios = set(map(str, execution["ablation_scenarios"]))
    views_by_scenario = {
        str(scenario): list(map(str, views))
        for scenario, views in execution["ablation_views_by_scenario"].items()
    }
    if set(views_by_scenario) != configured_scenarios:
        raise AnalysisError("ablation scenario/view mapping differs")
    known_views = set(map(str, protocol["prediction"]["feature_views"]))
    for scenario, views in views_by_scenario.items():
        if not views or len(views) != len(set(views)) or "full" in views or not set(views) <= known_views:
            raise AnalysisError(f"invalid ablation views for {scenario}")
        base = sets[
            "python_released_83" if scenario.startswith("python_external")
            else "unified_common_84"
        ]
        resolved = [tuple(feature_view(base, view, protocol)) for view in ["full", *views]]
        if len(resolved) != len(set(resolved)):
            raise AnalysisError(f"duplicate/no-op executed ablation views for {scenario}")
    for scenario, aliases in execution.get("omitted_noop_aliases", {}).items():
        base = sets[
            "python_released_83" if str(scenario).startswith("python_external")
            else "unified_common_84"
        ]
        for omitted, retained in aliases.items():
            if feature_view(base, str(omitted), protocol) != feature_view(base, str(retained), protocol):
                raise AnalysisError(f"declared no-op ablation alias differs: {scenario}/{omitted}")
    parallel = protocol.get("runtime_budget", {}).get("parallel_execution", {})
    recommended = int(parallel.get("recommended_workers", 0))
    maximum = int(parallel.get("maximum_workers", 0))
    if recommended < 1 or maximum < recommended:
        raise AnalysisError("runtime parallel worker bounds are invalid")
    summary = protocol["prediction"]["evaluation"].get("descriptive_model_summary", {})
    if (
        clean(summary.get("status")) != "post_hoc_descriptive_comparison_only"
        or summary.get("unbiased_model_selection_estimate") is not False
        or summary.get("permitted_for_model_selection") is not False
    ):
        raise AnalysisError("best-model summaries must be frozen as post-hoc only")
    return {"protocol": protocol, "union": union, "inventory": inventory, "metric_sets": sets}


def validate_worker_count(protocol: Mapping[str, Any], workers: int) -> int:
    """Enforce the frozen bounded concurrency policy for analysis-only jobs."""
    maximum = int(protocol["runtime_budget"]["parallel_execution"]["maximum_workers"])
    if workers < 1 or workers > maximum:
        raise AnalysisError(f"--workers must be between 1 and {maximum}")
    return workers


def threaded_map(
    function: Callable[[Mapping[str, Any]], Any],
    jobs: Sequence[Mapping[str, Any]], *, workers: int,
) -> list[Any]:
    """Map independent checkpoint jobs in input order with bounded threads."""
    if workers == 1 or len(jobs) < 2:
        return [function(job) for job in jobs]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="analysis-job") as executor:
        return list(executor.map(function, jobs))


def module_status(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{
        "module": name,
        "available": importlib.util.find_spec(name) is not None,
        "purpose": purpose,
    } for name, purpose in protocol.get("runtime_dependencies", {}).get("required_modules", {}).items()]


def parquet_metadata(path: Path) -> tuple[int, set[str]]:
    parquet = pq.ParquetFile(path)
    return parquet.metadata.num_rows, set(parquet.schema_arrow.names)


def parquet_label_counts(path: Path, column: str = "label_binary") -> dict[str, int]:
    values = pq.read_table(path, columns=[column]).column(column).to_pylist()
    return {
        str(int(label)): int(count)
        for label, count in sorted(Counter(value for value in values if value is not None).items())
    }


def input_requirements(
    key: str, spec: Mapping[str, Any], inventory: Mapping[str, Any],
) -> set[str]:
    result = set(map(str, spec.get("required_columns", [])))
    if key in {"clean_unified", "python_predictor"}:
        result.update(inventory["all"])
    elif key == "repair_pairs":
        for metric in inventory["repair"]:
            result.update({
                f"{metric}_faulty", f"{metric}_fixed",
                f"delta_{metric}_signed", f"delta_{metric}_absolute",
            })
    return result


def _manifest_descriptor(manifest: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    value = manifest.get("outputs", {}).get(key)
    return value if isinstance(value, Mapping) else None


def preflight(
    protocol_path: Path = DEFAULT_PROTOCOL, *, check_dependencies: bool = True,
) -> dict[str, Any]:
    validated = validate_protocol(protocol_path)
    protocol, inventory = validated["protocol"], validated["inventory"]
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    for name, spec in protocol.get("source_documents", {}).items():
        path = resolve_workspace_path(spec["path"])
        if not path.is_file():
            checks.append({"check": f"source:{name}", "status": "missing", "path": str(path)})
            blockers.append(f"source:{name}:missing")
        else:
            observed = sha256_file(path)
            ok = observed == clean(spec["sha256"])
            checks.append({
                "check": f"source:{name}", "status": "ok" if ok else "failed",
                "path": str(path), "sha256": observed,
            })
            if not ok:
                blockers.append(f"source:{name}:hash_mismatch")

    dependencies = module_status(protocol) if check_dependencies else []
    missing_dependencies = [item["module"] for item in dependencies if not item["available"]]
    if missing_dependencies:
        blockers.extend(f"dependency:{name}:missing" for name in missing_dependencies)

    manifest_spec = protocol["authoritative_inputs"]["final_assembly_manifest"]
    manifest_path = resolve_experiment_path(manifest_spec["path"])
    validation_spec = protocol["authoritative_inputs"]["final_validation_manifest"]
    validation_path = resolve_experiment_path(validation_spec["path"])
    assembly: dict[str, Any] | None = None
    final_files_opened = False
    input_records: dict[str, Any] = {}
    if not manifest_path.is_file():
        checks.append({"check": "final_assembly_manifest", "status": "missing", "path": str(manifest_path)})
        blockers.append("final_assembly_manifest:missing")
    else:
        try:
            assembly = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            checks.append({"check": "final_assembly_manifest", "status": "failed", "detail": repr(exc)})
            blockers.append("final_assembly_manifest:invalid_json")
            assembly = None
        if assembly is not None:
            gate_errors: list[str] = []
            if assembly.get("complete") is not True:
                gate_errors.append("complete is not true")
            if clean(assembly.get("stage")) != clean(manifest_spec["required_stage"]):
                gate_errors.append("stage differs")
            for name, expected in manifest_spec.get("required_invariants", {}).items():
                if assembly.get("invariants", {}).get(name) != expected:
                    gate_errors.append(f"invariant {name} differs")
            bound_union = clean(assembly.get("contracts", {}).get("paper_metric_union_sha256"))
            if bound_union != clean(protocol["authoritative_inputs"]["metric_union"]["sha256"]):
                gate_errors.append("assembly metric-union hash differs")
            checks.append({
                "check": "final_assembly_manifest", "status": "failed" if gate_errors else "ok",
                "path": str(manifest_path), "sha256": sha256_file(manifest_path),
                "errors": gate_errors,
            })
            if gate_errors:
                blockers.extend(f"final_assembly_manifest:{error}" for error in gate_errors)
            else:
                validation_errors: list[str] = []
                validation: dict[str, Any] | None = None
                if not validation_path.is_file():
                    validation_errors.append("validation manifest absent")
                else:
                    try:
                        validation = json.loads(validation_path.read_text(encoding="utf-8"))
                    except Exception as exc:
                        validation_errors.append(f"invalid JSON: {exc!r}")
                if validation is not None:
                    if clean(validation.get("stage")) != clean(validation_spec["required_stage"]):
                        validation_errors.append("validation stage differs")
                    if validation_spec.get("required_complete") and validation.get("complete") is not True:
                        validation_errors.append("validation manifest is incomplete")
                    if clean(validation.get("assembly_manifest", {}).get("sha256")) != sha256_file(manifest_path):
                        validation_errors.append("validation does not bind the current assembly manifest")
                    for name, expected in validation_spec.get("required_invariants", {}).items():
                        if validation.get("invariants", {}).get(name) != expected:
                            validation_errors.append(f"validation invariant {name} differs")
                    report_descriptor = validation.get("report")
                    if not isinstance(report_descriptor, Mapping):
                        validation_errors.append("validation report descriptor absent")
                    else:
                        report_path = resolve_manifest_path(clean(report_descriptor.get("path")))
                        if not report_path.is_file():
                            validation_errors.append("validation report absent")
                        elif clean(report_descriptor.get("sha256")) != sha256_file(report_path):
                            validation_errors.append("validation report hash differs")
                        else:
                            try:
                                validation_report = json.loads(report_path.read_text(encoding="utf-8"))
                            except Exception as exc:
                                validation_errors.append(f"invalid validation report JSON: {exc!r}")
                            else:
                                if validation_spec.get("required_report_valid") and (
                                    validation_report.get("valid") is not True
                                    or validation_report.get("complete") is not True
                                ):
                                    validation_errors.append("validation report is not complete and valid")
                                if clean(validation_report.get("assembly_manifest", {}).get("sha256")) != sha256_file(manifest_path):
                                    validation_errors.append("validation report assembly binding differs")
                checks.append({
                    "check": "final_validation_manifest",
                    "status": "failed" if validation_errors else "ok",
                    "path": str(validation_path),
                    "sha256": sha256_file(validation_path) if validation_path.is_file() else None,
                    "errors": validation_errors,
                })
                if validation_errors:
                    blockers.extend(
                        f"final_validation_manifest:{error}" for error in validation_errors
                    )

            if not gate_errors and not any(
                blocker.startswith("final_validation_manifest:") for blocker in blockers
            ):
                # Final Parquets are opened only after both assembly and the
                # independent post-assembly validator are complete and bound.
                final_files_opened = True
                for key, input_spec in protocol["authoritative_inputs"]["datasets"].items():
                    output_key = clean(input_spec["assembly_output_key"])
                    descriptor = _manifest_descriptor(assembly, output_key)
                    expected_path = resolve_experiment_path(input_spec["expected_path"])
                    errors: list[str] = []
                    if descriptor is None:
                        errors.append("assembly output descriptor absent")
                        path = expected_path
                    else:
                        path = resolve_manifest_path(descriptor.get("path", ""), expected_path)
                        if path != expected_path:
                            errors.append("output path differs from frozen expected path")
                    if not path.is_file():
                        errors.append("Parquet absent")
                        rows, columns = -1, set()
                    else:
                        rows, columns = parquet_metadata(path)
                        observed = sha256_file(path)
                        if descriptor is None or clean(descriptor.get("sha256")) != observed:
                            errors.append("Parquet hash differs from assembly manifest")
                        if descriptor is not None and descriptor.get("rows") is not None:
                            if int(descriptor["rows"]) != rows:
                                errors.append("Parquet rows differ from assembly manifest")
                        if input_spec.get("expected_rows") is not None and rows != int(input_spec["expected_rows"]):
                            errors.append("Parquet rows differ from frozen expected count")
                        expected_labels = input_spec.get("expected_label_counts")
                        if expected_labels is not None and "label_binary" in columns:
                            observed_labels = parquet_label_counts(path)
                            if observed_labels != {str(key): int(value) for key, value in expected_labels.items()}:
                                errors.append(
                                    f"label counts differ: observed={observed_labels}, expected={expected_labels}"
                                )
                        missing = sorted(input_requirements(str(key), input_spec, inventory) - columns)
                        if missing:
                            errors.append(f"missing columns: {missing}")
                    checks.append({
                        "check": f"dataset:{key}", "status": "failed" if errors else "ok",
                        "path": str(path), "rows": rows, "errors": errors,
                    })
                    if errors:
                        blockers.extend(f"dataset:{key}:{error}" for error in errors)
                    input_records[str(key)] = {
                        "path": str(path), "rows": rows,
                        "sha256": sha256_file(path) if path.is_file() else None,
                    }

    return {
        "schema_version": 1,
        "stage": "full_population_analysis_preflight",
        "created_at_utc": utcnow(),
        "preflight_complete": True,
        "ready_to_run": not blockers,
        "protocol": {"path": str(protocol_path.resolve()), "sha256": sha256_file(protocol_path)},
        "implementation": {"path": str(SCRIPT), "sha256": sha256_file(SCRIPT), "version": ENGINE_VERSION},
        "final_assembly_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        },
        "final_validation_manifest": {
            "path": str(validation_path),
            "sha256": sha256_file(validation_path) if validation_path.is_file() else None,
        },
        "metric_counts": {
            "union": len(inventory["all"]), "pre_outcome": len(inventory["pre_outcome"]),
            "repair_base": len(inventory["repair"]),
        },
        "runtime_dependencies_checked": check_dependencies,
        "runtime_dependencies": dependencies,
        "blocker_count": len(blockers),
        "blockers": blockers,
        "checks": checks,
        "validated_inputs": input_records,
        "invariants": {
            "extractors_launched": False,
            "final_dataset_files_opened": final_files_opened,
            "analysis_jobs_launched": False,
            "chapter_written": False,
            "understand_used": False,
            "released_numeric_metrics_used": False,
        },
    }


def require_ready(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    report = preflight(protocol_path)
    if not report["ready_to_run"]:
        raise AnalysisError(
            f"analysis preflight has {report['blocker_count']} blocker(s); run preflight for details"
        )
    return report, validate_protocol(protocol_path)


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def leakage_keys(frame: pd.DataFrame) -> pd.DataFrame:
    project = frame.get("repo_slug", pd.Series("", index=frame.index)).map(clean)
    observation_commit = frame.get(
        "observation_commit", pd.Series("", index=frame.index)
    ).map(clean)
    revision = pd.Series([
        f"{repo}\x1f{commit}" if repo and commit else ""
        for repo, commit in zip(project, observation_commit, strict=True)
    ], index=frame.index, dtype="string")
    fixed_commit = frame.get("fixed_commit", pd.Series("", index=frame.index)).map(clean)
    fixed_revision = pd.Series([
        f"{repo}\x1f{commit}" if repo and commit else ""
        for repo, commit in zip(project, fixed_commit, strict=True)
    ], index=frame.index, dtype="string")
    primary_code = frame.get(
        "source_faulty_matched_entity_source_sha256", pd.Series("", index=frame.index)
    ).map(clean)
    fallback_code = frame.get("faulty_source_sha256", pd.Series("", index=frame.index)).map(clean)
    code = primary_code.where(primary_code.ne(""), fallback_code)
    path = frame.get(
        "path_at_observation", frame.get("path", pd.Series("", index=frame.index))
    ).map(clean)
    entity_name = frame.get(
        "entity_qualified_name", frame.get("function_name", pd.Series("", index=frame.index))
    ).map(clean)
    entity = pd.Series([
        f"{repo}\x1f{source_path}\x1f{name}" if repo and source_path and name else ""
        for repo, source_path, name in zip(project, path, entity_name, strict=True)
    ], index=frame.index, dtype="string")
    issue = frame.get("issue_url_canonical", pd.Series("", index=frame.index)).map(clean)
    return pd.DataFrame({
        "project_key": project,
        "revision_key": revision,
        "fixed_revision_key": fixed_revision,
        "code_key": code,
        "entity_key": entity,
        "issue_key": issue,
    }, index=frame.index)


def assign_leakage_components(
    frame: pd.DataFrame, id_column: str,
    key_columns: Sequence[str] = (
        "project_key", "revision_key", "fixed_revision_key", "code_key",
        "entity_key", "issue_key",
    ),
) -> pd.DataFrame:
    if frame[id_column].astype(str).duplicated().any():
        raise AnalysisError(f"{id_column} is not unique")
    keys = leakage_keys(frame)
    dsu = DisjointSet(len(frame))
    unknown = set(key_columns) - set(keys.columns)
    if unknown or not key_columns:
        raise AnalysisError(f"invalid leakage component keys: {sorted(unknown)}")
    for column in key_columns:
        first: dict[str, int] = {}
        for position, value in enumerate(keys[column].tolist()):
            token = clean(value)
            if not token:
                continue
            if token in first:
                dsu.union(position, first[token])
            else:
                first[token] = position
    members: dict[int, list[str]] = defaultdict(list)
    ids = frame[id_column].astype(str).tolist()
    for position, row_id in enumerate(ids):
        members[dsu.find(position)].append(row_id)
    component_id = {
        root: stable_hash("leakage-component-v1", canonical_json(list(key_columns)), min(values))[:24]
        for root, values in members.items()
    }
    result = keys.copy()
    result["leakage_component_id"] = [component_id[dsu.find(position)] for position in range(len(frame))]
    return result


def language_group_series(frame: pd.DataFrame, protocol: Mapping[str, Any]) -> pd.Series:
    lookup = {
        language: group
        for group, languages in protocol["language_groups"].items()
        for language in map(str, languages)
    }
    result = frame["language"].astype(str).map(lookup)
    if result.isna().any():
        raise AnalysisError(f"unsupported languages in analysis input: {sorted(frame.loc[result.isna(), 'language'].unique())}")
    return result.astype("string")


def assign_component_folds(
    frame: pd.DataFrame, *, component_column: str = "leakage_component_id",
    strata: Sequence[str] = ("language_group", "label_binary"), folds: int = 5, seed: int = 42,
) -> pd.Series:
    if folds < 2:
        raise AnalysisError("at least two folds are required")
    components = sorted(frame[component_column].astype(str).unique())
    if len(components) < folds:
        raise AnalysisError(f"only {len(components)} leakage components for {folds} folds")
    cell_values = [tuple(map(clean, values)) for values in frame[list(strata)].itertuples(index=False, name=None)]
    cells = sorted(set(cell_values))
    by_component: dict[str, Counter[tuple[str, ...]]] = defaultdict(Counter)
    sizes: Counter[str] = Counter()
    for component, cell in zip(frame[component_column].astype(str), cell_values, strict=True):
        by_component[component][cell] += 1
        sizes[component] += 1
    totals = Counter(cell_values)
    target = {cell: totals[cell] / folds for cell in cells}
    ordered = sorted(components, key=lambda value: (-sizes[value], stable_hash(seed, value)))
    fold_cells = [Counter() for _ in range(folds)]
    fold_sizes = [0] * folds
    assignment: dict[str, int] = {}
    for position, component in enumerate(ordered):
        if position < folds:
            chosen = position
            assignment[component] = chosen
            fold_cells[chosen].update(by_component[component])
            fold_sizes[chosen] += sizes[component]
            continue
        candidates: list[tuple[float, int, str, int]] = []
        for fold in range(folds):
            score = 0.0
            for cell in cells:
                projected = fold_cells[fold][cell] + by_component[component][cell]
                denominator = max(target[cell], 1.0)
                score += ((projected - target[cell]) / denominator) ** 2
            projected_size = fold_sizes[fold] + sizes[component]
            score += 0.05 * (projected_size / max(len(frame) / folds, 1.0)) ** 2
            candidates.append((score, fold_sizes[fold], stable_hash(seed, component, fold), fold))
        chosen = min(candidates)[-1]
        assignment[component] = chosen
        fold_cells[chosen].update(by_component[component])
        fold_sizes[chosen] += sizes[component]
    result = frame[component_column].astype(str).map(assignment).astype("int16")
    missing_folds = sorted(set(range(folds)) - set(map(int, result.unique())))
    if missing_folds:
        raise AnalysisError(f"component assignment left empty folds: {missing_folds}")
    return result


def split_overlap_audit(frame: pd.DataFrame, role_column: str = "fixed_role") -> dict[str, Any]:
    train = frame[role_column].eq("train")
    test = frame[role_column].eq("test")
    result: dict[str, Any] = {}
    for key in (
        "project_key", "revision_key", "fixed_revision_key", "code_key",
        "entity_key", "issue_key", "leakage_component_id",
    ):
        left = {clean(value) for value in frame.loc[train, key] if clean(value)}
        right = {clean(value) for value in frame.loc[test, key] if clean(value)}
        overlap = sorted(left & right)
        result[f"{key}_overlap_count"] = len(overlap)
        result[f"{key}_overlap_sample"] = overlap[:20]
    return result


def cv_overlap_audits(frame: pd.DataFrame, scenario: str, folds: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for fold in range(folds):
        scoped = frame.copy()
        scoped["audit_role"] = np.where(
            scoped["outer_fold"].eq(fold), "test", "train"
        )
        records.append({
            "scenario": scenario,
            "fold": fold,
            **split_overlap_audit(scoped, role_column="audit_role"),
        })
    return records


def validate_leakage_audits(audits: Sequence[Mapping[str, Any]]) -> None:
    for audit in audits:
        scenario = clean(audit.get("scenario"))
        required = [
            "revision_key", "fixed_revision_key", "code_key", "entity_key",
            "issue_key", "leakage_component_id",
        ]
        if scenario == "python_external_paper_corrected":
            required = [
                "revision_key", "fixed_revision_key", "code_key", "entity_key",
                "issue_key",
            ]
        else:
            required.insert(0, "project_key")
        failures = {
            key: int(audit.get(f"{key}_overlap_count", -1))
            for key in required
            if int(audit.get(f"{key}_overlap_count", -1)) != 0
        }
        if failures:
            raise AnalysisError(
                f"leakage audit failed for {scenario} fold={audit.get('fold')}: {failures}"
            )


def expected_leakage_audit_keys(protocol: Mapping[str, Any]) -> set[tuple[str, int | None]]:
    folds = int(protocol["leakage_controls"]["split_assignment"]["folds"])
    keys = {
        (f"within_language_group_cv:{language}", fold)
        for language in protocol["prediction"]["scenarios"]["within_language_group_cv"]["languages"]
        for fold in range(folds)
    }
    keys.update(("pooled_group_cv", fold) for fold in range(folds))
    keys.update({
        (f"characterization_diagnostic_group_cv:{language}", fold)
        for language in protocol["prediction"]["scenarios"]["characterization_diagnostic_group_cv"]["languages"]
        for fold in range(folds)
    })
    keys.update({
        (f"leave_one_language_out:{language}", None)
        for language in protocol["prediction"]["scenarios"]["leave_one_language_out"]["held_out_languages"]
    })
    keys.update({
        ("python_external_paper_corrected", None),
        ("python_external_strict", None),
    })
    return keys


def _plan_rows(
    frame: pd.DataFrame, dataset: str, id_column: str, scenario: str,
    *, fold: pd.Series | None = None, fixed_role: pd.Series | None = None,
    held_out_language: str = "", purge_reason: pd.Series | None = None,
) -> pd.DataFrame:
    result = pd.DataFrame({
        "scenario": scenario,
        "dataset": dataset,
        "analysis_row_id": frame[id_column].astype(str),
        "language_group": frame["language_group"].astype(str),
        "label_binary": frame["label_binary"].astype("int8"),
        "project_key": frame["project_key"].astype(str),
        "revision_key": frame["revision_key"].astype(str),
        "fixed_revision_key": frame["fixed_revision_key"].astype(str),
        "code_key": frame["code_key"].astype(str),
        "entity_key": frame["entity_key"].astype(str),
        "issue_key": frame["issue_key"].astype(str),
        "leakage_component_id": frame["leakage_component_id"].astype(str),
        "outer_fold": fold.astype("Int16") if fold is not None else pd.Series(pd.NA, index=frame.index, dtype="Int16"),
        "fixed_role": fixed_role.astype(str) if fixed_role is not None else "cross_validation",
        "held_out_language": held_out_language,
        "purge_reason": purge_reason.astype(str) if purge_reason is not None else "",
    }, index=frame.index)
    return result.reset_index(drop=True)


def build_analysis_plan(
    clean_frame: pd.DataFrame, predictor_frame: pd.DataFrame, protocol: Mapping[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    clean_frame = clean_frame.copy()
    predictor_frame = predictor_frame.copy()
    clean_frame["language_group"] = language_group_series(clean_frame, protocol)
    predictor_frame["language_group"] = language_group_series(predictor_frame, protocol)
    clean_keys = assign_leakage_components(clean_frame, "row_id")
    predictor_keys = assign_leakage_components(predictor_frame, "predictor_row_id")
    predictor_nonproject_keys = assign_leakage_components(
        predictor_frame, "predictor_row_id", key_columns=(
            "revision_key", "fixed_revision_key", "code_key", "entity_key", "issue_key",
        ),
    )
    clean_frame = pd.concat([clean_frame.reset_index(drop=True), clean_keys.reset_index(drop=True)], axis=1)
    predictor_frame = pd.concat([predictor_frame.reset_index(drop=True), predictor_keys.reset_index(drop=True)], axis=1)
    predictor_frame["nonproject_component_id"] = (
        predictor_nonproject_keys["leakage_component_id"].reset_index(drop=True)
    )
    folds = int(protocol["leakage_controls"]["split_assignment"]["folds"])
    seed = int(protocol["leakage_controls"]["split_assignment"]["seed"])
    plans: list[pd.DataFrame] = []
    audits: list[dict[str, Any]] = []

    for language in protocol["prediction"]["scenarios"]["within_language_group_cv"]["languages"]:
        subset = clean_frame[clean_frame.language_group.eq(language)].copy()
        assigned = assign_component_folds(subset, folds=folds, seed=seed)
        planned = _plan_rows(
            subset, "clean_unified", "row_id", f"within_language_group_cv:{language}", fold=assigned,
        )
        audits.extend(cv_overlap_audits(planned, f"within_language_group_cv:{language}", folds))
        plans.append(planned)

    assigned = assign_component_folds(clean_frame, folds=folds, seed=seed)
    pooled = _plan_rows(clean_frame, "clean_unified", "row_id", "pooled_group_cv", fold=assigned)
    audits.extend(cv_overlap_audits(pooled, "pooled_group_cv", folds))
    plans.append(pooled)

    characterization_membership = build_characterization_cohorts(clean_frame, protocol)
    balanced_ids = set(characterization_membership.loc[
        characterization_membership.project_matched_balanced, "row_id"
    ].astype(str))
    for language in protocol["prediction"]["scenarios"]["characterization_diagnostic_group_cv"]["languages"]:
        subset = clean_frame[
            clean_frame.language_group.eq(language)
            & clean_frame.row_id.astype(str).isin(balanced_ids)
        ].copy()
        counts = subset.label_binary.value_counts().to_dict()
        if int(counts.get(0, 0)) != int(counts.get(1, 0)) or not counts:
            raise AnalysisError(
                f"{language}: characterization diagnostic cohort is not label-balanced"
            )
        assigned = assign_component_folds(subset, folds=folds, seed=seed)
        scenario = f"characterization_diagnostic_group_cv:{language}"
        planned = _plan_rows(subset, "clean_unified", "row_id", scenario, fold=assigned)
        audits.extend(cv_overlap_audits(planned, scenario, folds))
        plans.append(planned)

    for held_out in protocol["prediction"]["scenarios"]["leave_one_language_out"]["held_out_languages"]:
        test_components = set(clean_frame.loc[clean_frame.language_group.eq(held_out), "leakage_component_id"])
        role = pd.Series("train", index=clean_frame.index, dtype="string")
        role.loc[clean_frame.language_group.eq(held_out)] = "test"
        purge = ~clean_frame.language_group.eq(held_out) & clean_frame.leakage_component_id.isin(test_components)
        role.loc[purge] = "purged"
        reason = pd.Series("", index=clean_frame.index, dtype="string")
        reason.loc[purge] = (
            "transitive_project_faulty_or_fixed_revision_code_entity_or_issue_"
            "overlap_with_heldout_language"
        )
        planned = _plan_rows(
            clean_frame, "clean_unified", "row_id", f"leave_one_language_out:{held_out}",
            fixed_role=role, held_out_language=held_out, purge_reason=reason,
        )
        audits.append({"scenario": f"leave_one_language_out:{held_out}", **split_overlap_audit(planned)})
        plans.append(planned)

    eligible = predictor_frame.get(
        "predictor_metric_join_status", pd.Series("", index=predictor_frame.index)
    ).eq("ok_unique_population_lineage")
    base_role = predictor_frame["released_split"].map(
        lambda value: "test" if clean(value) == "test" else "train" if clean(value) in {"train", "dev"} else "excluded"
    ).astype("string")
    base_role.loc[~eligible] = "excluded"
    test = base_role.eq("test")
    test_nonproject_components = set(
        predictor_frame.loc[test, "nonproject_component_id"].astype(str)
    )
    test_components = set(predictor_frame.loc[test, "leakage_component_id"].astype(str))

    paper_role = base_role.copy()
    nonproject_overlap = paper_role.eq("train") & (
        predictor_frame.nonproject_component_id.astype(str).isin(test_nonproject_components)
    )
    paper_role.loc[nonproject_overlap] = "purged"
    paper_reason = pd.Series("", index=predictor_frame.index, dtype="string")
    paper_reason.loc[nonproject_overlap] = (
        "faulty_or_fixed_revision_code_entity_or_issue_overlap_with_external_test"
    )
    paper_plan = _plan_rows(
        predictor_frame, "python_predictor", "predictor_row_id", "python_external_paper_corrected",
        fixed_role=paper_role, purge_reason=paper_reason,
    )
    audits.append({"scenario": "python_external_paper_corrected", **split_overlap_audit(paper_plan)})
    plans.append(paper_plan)

    strict_role = base_role.copy()
    strict_overlap = strict_role.eq("train") & (
        predictor_frame.leakage_component_id.astype(str).isin(test_components)
    )
    strict_role.loc[strict_overlap] = "purged"
    strict_reason = pd.Series("", index=predictor_frame.index, dtype="string")
    strict_reason.loc[strict_overlap] = (
        "project_faulty_or_fixed_revision_code_entity_or_issue_overlap_with_external_test"
    )
    strict_plan = _plan_rows(
        predictor_frame, "python_predictor", "predictor_row_id", "python_external_strict",
        fixed_role=strict_role, purge_reason=strict_reason,
    )
    audits.append({"scenario": "python_external_strict", **split_overlap_audit(strict_plan)})
    plans.append(strict_plan)

    plan = pd.concat(plans, ignore_index=True)
    if plan.duplicated(["scenario", "analysis_row_id"]).any():
        raise AnalysisError("analysis plan duplicates scenario/row")
    validate_leakage_audits(audits)
    return plan.sort_values(["scenario", "analysis_row_id"], kind="stable"), audits


def build_characterization_cohorts(
    clean_frame: pd.DataFrame, protocol: Mapping[str, Any],
) -> pd.DataFrame:
    """Freeze the paper-balanced and full-population observation cohorts."""
    frame = clean_frame.copy()
    if frame["row_id"].astype(str).duplicated().any():
        raise AnalysisError("clean characterization row_id is not unique")
    frame["language_group"] = language_group_series(frame, protocol)
    if not frame["label_binary"].isin([0, 1]).all():
        raise AnalysisError("characterization cohort contains a non-binary label")
    selected_balanced: set[str] = set()
    selected_rank: dict[str, int] = {}
    seed = int(
        protocol["characterization"]["cohorts"]["project_matched_balanced"]["seed"]
    )
    for language in protocol["language_groups"]:
        subset = frame[frame.language_group.eq(language)].copy()
        residual = subset[subset.label_binary.eq(1)].copy()
        if residual.empty:
            raise AnalysisError(f"{language}: balanced characterization has no residual rows")
        residual_projects = set(residual.repo_slug.map(clean)) - {""}
        non_residual_projects = set(
            subset.loc[subset.label_binary.eq(0), "repo_slug"].map(clean)
        ) - {""}
        shared_projects = residual_projects & non_residual_projects
        eligible = subset[subset.repo_slug.map(clean).isin(shared_projects)].copy()
        by_label = {
            label: sorted(
                eligible.loc[eligible.label_binary.eq(label), "row_id"].astype(str),
                key=lambda row_id: (stable_hash(seed, language, label, row_id), row_id),
            )
            for label in (0, 1)
        }
        sample_size = min(map(len, by_label.values()))
        if sample_size < 1:
            raise AnalysisError(f"{language}: same-project balanced characterization is empty")
        for label in (0, 1):
            chosen = by_label[label][:sample_size]
            selected_balanced.update(chosen)
            for rank, row_id in enumerate(chosen, start=1):
                selected_rank[row_id] = rank

    result = frame[[
        "row_id", "observation_id", "language_group", "language", "label_binary",
        "repo_slug",
    ]].copy()
    result["full_population"] = True
    result["project_matched_balanced"] = result.row_id.astype(str).isin(selected_balanced)
    result["balanced_sample_rank_within_language_label"] = pd.array(
        [selected_rank.get(row_id) for row_id in result.row_id.astype(str)], dtype="Int64",
    )
    result["balanced_selection_hash"] = result.row_id.astype(str).map(
        lambda row_id: stable_hash(seed, "project-matched-balanced", row_id)
    )
    for language, group in result.groupby("language_group", sort=True):
        selected = group[group.project_matched_balanced]
        counts = selected.label_binary.value_counts().to_dict()
        if int(counts.get(0, 0)) != int(counts.get(1, 0)) or not counts:
            raise AnalysisError(f"{language}: balanced characterization label counts differ")
        full_language = result[result.language_group.eq(language)]
        full_residual_projects = set(
            full_language.loc[full_language.label_binary.eq(1), "repo_slug"].map(clean)
        )
        full_negative_projects = set(
            full_language.loc[full_language.label_binary.eq(0), "repo_slug"].map(clean)
        )
        if not set(selected.repo_slug.map(clean)) <= (
            full_residual_projects & full_negative_projects
        ):
            raise AnalysisError(f"{language}: balanced row escaped the shared project pool")
    return result.sort_values("row_id", kind="stable").reset_index(drop=True)


def benjamini_hochberg(p_values: Sequence[float | None]) -> np.ndarray:
    values = np.asarray([np.nan if value is None else float(value) for value in p_values], dtype=float)
    result = np.full(len(values), np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(values))
    if not len(finite):
        return result
    order = finite[np.argsort(values[finite], kind="stable")]
    ranked = values[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    result[order] = np.minimum(ranked, 1.0)
    return result


def cliffs_delta(residual: Sequence[float], non_residual: Sequence[float]) -> float:
    from scipy.stats import mannwhitneyu

    left = np.asarray(residual, dtype=float)
    right = np.asarray(non_residual, dtype=float)
    left, right = left[np.isfinite(left)], right[np.isfinite(right)]
    if not len(left) or not len(right):
        return float("nan")
    statistic = float(mannwhitneyu(left, right, alternative="two-sided", method="asymptotic").statistic)
    return 2.0 * statistic / (len(left) * len(right)) - 1.0


def effect_magnitude(delta: float, thresholds: Mapping[str, Any]) -> str:
    value = abs(float(delta))
    if value < float(thresholds["negligible"]):
        return "negligible"
    if value < float(thresholds["small"]):
        return "small"
    if value < float(thresholds["medium"]):
        return "medium"
    return "large"


def project_cluster_bootstrap_delta(
    values: pd.Series, labels: pd.Series, groups: pd.Series, *, replicates: int, seed: int,
) -> tuple[float, float]:
    frame = pd.DataFrame({
        "value": pd.to_numeric(values, errors="coerce"),
        "label": labels, "group": groups.map(clean),
    })
    frame = frame[np.isfinite(frame.value) & frame.label.isin([0, 1])].reset_index(drop=True)
    if frame.empty or frame.label.nunique() != 2 or replicates < 1:
        return float("nan"), float("nan")
    blank = frame.group.eq("")
    frame.loc[blank, "group"] = [f"__ungrouped_row_{position}" for position in frame.index[blank]]
    _group_names, group_codes = np.unique(frame.group.astype(str).to_numpy(), return_inverse=True)
    group_count = len(_group_names)
    order = np.argsort(frame.value.to_numpy(dtype=float), kind="stable")
    sorted_values = frame.value.to_numpy(dtype=float)[order]
    sorted_labels = frame.label.to_numpy(dtype=np.int8)[order]
    sorted_groups = group_codes[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    attempts = 0
    maximum_attempts = max(replicates * 10, 100)
    batch_size = max(1, min(64, 4_000_000 // max(len(frame), 1)))
    probabilities = np.full(group_count, 1.0 / group_count)
    while len(samples) < replicates and attempts < maximum_attempts:
        batch = min(batch_size, replicates - len(samples))
        attempts += batch
        multiplicities = rng.multinomial(group_count, probabilities, size=batch).astype(float)
        weights = multiplicities[:, sorted_groups]
        residual_by_tie = np.add.reduceat(
            weights * (sorted_labels == 1), starts, axis=1,
        )
        non_residual_by_tie = np.add.reduceat(
            weights * (sorted_labels == 0), starts, axis=1,
        )
        non_residual_below = np.cumsum(non_residual_by_tie, axis=1) - non_residual_by_tie
        statistic = np.sum(
            residual_by_tie * (non_residual_below + 0.5 * non_residual_by_tie), axis=1,
        )
        residual_n = residual_by_tie.sum(axis=1)
        non_residual_n = non_residual_by_tie.sum(axis=1)
        valid = (residual_n > 0) & (non_residual_n > 0)
        delta = 2.0 * statistic[valid] / (residual_n[valid] * non_residual_n[valid]) - 1.0
        samples.extend(map(float, delta))
    if len(samples) < replicates:
        raise AnalysisError(
            f"project-cluster bootstrap produced only {len(samples)}/{replicates} valid replicates"
        )
    return tuple(map(float, np.quantile(np.asarray(samples[:replicates]), [0.025, 0.975])))


def descriptive_record(values: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(values, errors="coerce")
    finite = numeric[np.isfinite(numeric)]
    mode = finite.mode().sort_values().iloc[0] if len(finite) and not finite.mode().empty else np.nan
    return {
        "rows": int(len(values)), "numeric_nonmissing": int(len(finite)),
        "missing_fraction": float(1 - len(finite) / len(values)) if len(values) else None,
        "mean": float(finite.mean()) if len(finite) else None,
        "standard_deviation": float(finite.std(ddof=1)) if len(finite) > 1 else None,
        "minimum": float(finite.min()) if len(finite) else None,
        "p25": float(finite.quantile(0.25)) if len(finite) else None,
        "median": float(finite.median()) if len(finite) else None,
        "p75": float(finite.quantile(0.75)) if len(finite) else None,
        "maximum": float(finite.max()) if len(finite) else None,
        "mode_smallest_on_tie": float(mode) if pd.notna(mode) else None,
    }


def univariate_record(
    values: pd.Series, labels: pd.Series, groups: pd.Series, *, replicates: int,
    seed: int, thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    from scipy.stats import ks_2samp

    numeric = pd.to_numeric(values, errors="coerce")
    residual = numeric[labels.eq(1) & np.isfinite(numeric)].to_numpy(dtype=float)
    non_residual = numeric[labels.eq(0) & np.isfinite(numeric)].to_numpy(dtype=float)
    if not len(residual) or not len(non_residual):
        return {
            "residual_n": len(residual), "non_residual_n": len(non_residual),
            "ks_statistic": None, "p_value_raw": None, "cliffs_delta": None,
            "cliffs_ci_low": None, "cliffs_ci_high": None, "effect_magnitude": "unavailable",
        }
    ks = ks_2samp(residual, non_residual, alternative="two-sided", method="auto")
    delta = cliffs_delta(residual, non_residual)
    low, high = project_cluster_bootstrap_delta(
        numeric, labels, groups, replicates=replicates, seed=seed,
    )
    return {
        "residual_n": len(residual), "non_residual_n": len(non_residual),
        "ks_statistic": float(ks.statistic), "p_value_raw": float(ks.pvalue),
        "cliffs_delta": float(delta), "cliffs_ci_low": low, "cliffs_ci_high": high,
        "effect_magnitude": effect_magnitude(delta, thresholds),
    }


def mcnemar_exact(left_correct: Sequence[bool], right_correct: Sequence[bool]) -> dict[str, Any]:
    from scipy.stats import binomtest

    left = np.asarray(left_correct, dtype=bool)
    right = np.asarray(right_correct, dtype=bool)
    if len(left) != len(right):
        raise AnalysisError("McNemar vectors have different lengths")
    left_only = int(np.sum(left & ~right))
    right_only = int(np.sum(~left & right))
    discordant = left_only + right_only
    p_value = float(binomtest(min(left_only, right_only), discordant, 0.5, alternative="two-sided").pvalue) if discordant else 1.0
    return {
        "left_correct_right_wrong": left_only,
        "left_wrong_right_correct": right_only,
        "discordant": discordant,
        "p_value_raw": p_value,
    }


def parse_status_map(value: Any, expected: set[str]) -> dict[str, str]:
    if isinstance(value, Mapping):
        result = {str(key): clean(status) for key, status in value.items()}
    else:
        try:
            loaded = json.loads(clean(value))
        except Exception as exc:
            raise AnalysisError(f"invalid metric_status_map: {exc}") from exc
        if not isinstance(loaded, dict):
            raise AnalysisError("metric_status_map is not an object")
        result = {str(key): clean(status) for key, status in loaded.items()}
    if set(result) != expected or any(not status for status in result.values()):
        raise AnalysisError("metric_status_map is not exhaustive")
    return result


def status_masked_features(
    frame: pd.DataFrame, features: Sequence[str], inventory: Mapping[str, Any],
    accepted: set[str], *, sensitivity: bool = False, extra_statuses: set[str] | None = None,
    acceptance_mask: pd.DataFrame | None = None,
) -> pd.DataFrame:
    result = frame[list(features)].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    allowed = set(accepted)
    if sensitivity:
        allowed.update(extra_statuses or set())
    if acceptance_mask is not None:
        if sensitivity:
            raise AnalysisError("a prebuilt primary-status mask cannot be used for sensitivity statuses")
        missing = set(features) - set(acceptance_mask.columns)
        if missing:
            raise AnalysisError(f"acceptance mask lacks metrics: {sorted(missing)}")
        try:
            mask = acceptance_mask.loc[frame.index, list(features)]
        except KeyError as exc:
            raise AnalysisError("acceptance mask does not cover the requested frame index") from exc
        if not mask.index.equals(frame.index):
            raise AnalysisError("acceptance mask order differs from the requested frame")
        result = result.mask(~mask.to_numpy(dtype=bool))
        return result
    expected = set(inventory["all"])
    masks = np.zeros((len(frame), len(features)), dtype=bool)
    for position, raw in enumerate(frame["metric_status_map"]):
        statuses = parse_status_map(raw, expected)
        masks[position, :] = [statuses[metric] in allowed for metric in features]
    result = result.mask(~masks)
    return result


def build_metric_acceptance_mask(
    frame: pd.DataFrame, inventory: Mapping[str, Any], accepted: set[str],
) -> pd.DataFrame:
    metrics = list(inventory["pre_outcome"])
    expected = set(inventory["all"])
    values = np.zeros((len(frame), len(metrics)), dtype=bool)
    for position, raw in enumerate(frame["metric_status_map"]):
        statuses = parse_status_map(raw, expected)
        values[position, :] = [statuses[metric] in accepted for metric in metrics]
    return pd.DataFrame(values, index=frame.index, columns=metrics, dtype=bool)


class TrainOnlyPreprocessor:
    """Finite conversion, train-only missingness filter/median/scaler."""

    def __init__(self, minimum_nonmissing_fraction: float = 0.50) -> None:
        self.minimum_nonmissing_fraction = float(minimum_nonmissing_fraction)

    def fit(self, frame: pd.DataFrame) -> "TrainOnlyPreprocessor":
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        numeric = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        fraction = numeric.notna().mean(axis=0)
        self.feature_names_in_ = list(numeric.columns)
        self.kept_features_ = [name for name in numeric.columns if fraction[name] >= self.minimum_nonmissing_fraction]
        if not self.kept_features_:
            raise AnalysisError("train-only missingness filter removed every feature")
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()
        imputed = self.imputer_.fit_transform(numeric[self.kept_features_])
        self.scaler_.fit(imputed)
        self.fit_rows_ = len(frame)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        numeric = frame[self.feature_names_in_].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        imputed = self.imputer_.transform(numeric[self.kept_features_])
        return self.scaler_.transform(imputed)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], score: Sequence[float]) -> dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score, average_precision_score, balanced_accuracy_score,
        confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    )

    truth, predicted, scores = np.asarray(y_true), np.asarray(y_pred), np.asarray(score, dtype=float)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {
        "rows": len(truth), "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)) if len(np.unique(truth)) == 2 else None,
        "average_precision": float(average_precision_score(truth, scores)) if len(np.unique(truth)) == 2 else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def cluster_bootstrap_metric_intervals(
    predictions: pd.DataFrame, *, replicates: int, seed: int,
) -> dict[str, tuple[float | None, float | None]]:
    metric_names = (
        "accuracy", "balanced_accuracy", "precision", "recall", "specificity",
        "f1", "roc_auc", "average_precision",
    )
    if predictions.empty or replicates < 1:
        return {name: (None, None) for name in metric_names}
    truth = predictions.y_true.to_numpy(dtype=np.int8)
    predicted = predictions.y_pred.to_numpy(dtype=np.int8)
    scores = predictions.score.to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise AnalysisError("prediction scores contain non-finite values")
    group_values = predictions.leakage_component_id.map(clean).reset_index(drop=True)
    blank = group_values.eq("")
    group_values.loc[blank] = [f"__ungrouped_row_{position}" for position in group_values.index[blank]]
    group_names, group_codes = np.unique(group_values.astype(str).to_numpy(), return_inverse=True)
    group_count = len(group_names)
    if not group_count:
        return {name: (None, None) for name in metric_names}
    confusion_by_group = np.zeros((group_count, 4), dtype=float)
    for index, mask in enumerate((
        (truth == 0) & (predicted == 0), (truth == 0) & (predicted == 1),
        (truth == 1) & (predicted == 0), (truth == 1) & (predicted == 1),
    )):
        np.add.at(confusion_by_group[:, index], group_codes[mask], 1.0)
    score_order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[score_order]
    sorted_truth = truth[score_order]
    sorted_groups = group_codes[score_order]
    score_starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {name: [] for name in metric_names}
    accepted = 0
    attempts = 0
    maximum_attempts = max(replicates * 10, 100)
    batch_size = max(1, min(64, 4_000_000 // max(len(predictions), 1)))
    probabilities = np.full(group_count, 1.0 / group_count)
    while accepted < replicates and attempts < maximum_attempts:
        batch = min(batch_size, replicates - accepted)
        attempts += batch
        multiplicities = rng.multinomial(group_count, probabilities, size=batch).astype(float)
        confusion = multiplicities @ confusion_by_group
        tn, fp, fn, tp = (confusion[:, index] for index in range(4))
        positive = tp + fn
        negative = tn + fp
        valid = (positive > 0) & (negative > 0)
        if not valid.any():
            continue
        multiplicities = multiplicities[valid]
        tn, fp, fn, tp = tn[valid], fp[valid], fn[valid], tp[valid]
        positive, negative = positive[valid], negative[valid]
        total = positive + negative
        precision_denominator = tp + fp
        f1_denominator = 2 * tp + fp + fn
        simple = {
            "accuracy": (tp + tn) / total,
            "balanced_accuracy": 0.5 * (tp / positive + tn / negative),
            "precision": np.divide(
                tp, precision_denominator, out=np.zeros_like(tp),
                where=precision_denominator > 0,
            ),
            "recall": tp / positive,
            "specificity": tn / negative,
            "f1": np.divide(
                2 * tp, f1_denominator, out=np.zeros_like(tp), where=f1_denominator > 0,
            ),
        }
        weights = multiplicities[:, sorted_groups]
        positive_by_score = np.add.reduceat(
            weights * (sorted_truth == 1), score_starts, axis=1,
        )
        negative_by_score = np.add.reduceat(
            weights * (sorted_truth == 0), score_starts, axis=1,
        )
        cumulative_positive = np.cumsum(positive_by_score, axis=1)
        cumulative_negative = np.cumsum(negative_by_score, axis=1)
        total_positive = cumulative_positive[:, -1]
        total_negative = cumulative_negative[:, -1]
        precision_at_score = np.divide(
            cumulative_positive, cumulative_positive + cumulative_negative,
            out=np.zeros_like(cumulative_positive),
            where=(cumulative_positive + cumulative_negative) > 0,
        )
        average_precision = np.sum(
            (positive_by_score / total_positive[:, None]) * precision_at_score, axis=1,
        )
        negative_below = total_negative[:, None] - cumulative_negative
        auc_u = np.sum(
            positive_by_score * (negative_below + 0.5 * negative_by_score), axis=1,
        )
        roc_auc = auc_u / (total_positive * total_negative)
        simple["roc_auc"] = roc_auc
        simple["average_precision"] = average_precision
        for name, items in simple.items():
            values[name].extend(map(float, items))
        accepted += len(tn)
    if accepted < replicates:
        raise AnalysisError(
            f"prediction cluster bootstrap produced only {accepted}/{replicates} valid replicates"
        )
    return {
        name: tuple(map(float, np.quantile(items[:replicates], [0.025, 0.975])))
        if items else (None, None) for name, items in values.items()
    }


def checkpoint_signature(
    protocol_path: Path, preflight_report: Mapping[str, Any], job: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "protocol_sha256": sha256_file(protocol_path),
        "final_assembly_manifest_sha256": preflight_report["final_assembly_manifest"]["sha256"],
        "final_validation_manifest_sha256": preflight_report["final_validation_manifest"]["sha256"],
        "implementation_sha256": sha256_file(SCRIPT),
        "engine_version": ENGINE_VERSION,
        "inputs": preflight_report["validated_inputs"],
        "job": dict(job),
    }


def load_or_run_json_checkpoint(
    path: Path, signature: Mapping[str, Any], compute: Callable[[], Mapping[str, Any]], *, restart: bool,
) -> tuple[dict[str, Any], bool]:
    fingerprint = stable_hash(canonical_json(signature))
    if path.is_file() and not restart:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if clean(payload.get("fingerprint")) != fingerprint:
            raise AnalysisError(f"stale checkpoint requires --restart-job: {path}")
        if payload.get("complete") is not True:
            raise AnalysisError(f"incomplete checkpoint requires --restart-job: {path}")
        return payload, True
    result = dict(compute())
    payload = {
        "schema_version": 1, "complete": True, "created_at_utc": utcnow(),
        "fingerprint": fingerprint, "signature": signature, "result": result,
    }
    atomic_json(path, payload)
    return payload, False


def dataset_paths_from_report(report: Mapping[str, Any]) -> dict[str, Path]:
    return {key: Path(value["path"]) for key, value in report["validated_inputs"].items()}


def build_plan_stage(protocol_path: Path, *, force: bool = False) -> dict[str, Any]:
    report, validated = require_ready(protocol_path)
    protocol = validated["protocol"]
    paths = dataset_paths_from_report(report)
    clean_frame = pd.read_parquet(paths["clean_unified"])
    predictor_frame = pd.read_parquet(paths["python_predictor"])
    plan, audits = build_analysis_plan(clean_frame, predictor_frame, protocol)
    cohorts = build_characterization_cohorts(clean_frame, protocol)
    validate_leakage_audits(audits)
    output = resolve_experiment_path(protocol["resumability"]["plan"])
    cohort_output = resolve_experiment_path(protocol["resumability"]["characterization_cohorts"])
    if output.exists() and not force:
        raise AnalysisError(f"analysis plan exists; use --force to replace: {output}")
    if cohort_output.exists() and not force:
        raise AnalysisError(
            f"characterization cohort assignment exists; use --force to replace: {cohort_output}"
        )
    atomic_parquet(output, plan)
    atomic_parquet(cohort_output, cohorts)
    audit_path = output.with_name("analysis_split_leakage_audit.json")
    atomic_json(audit_path, {"audits": audits})
    manifest_path = resolve_experiment_path(protocol["outputs"]["plan_manifest"])
    manifest = {
        "schema_version": 1, "stage": "full_population_analysis_plan", "complete": True,
        "created_at_utc": utcnow(), "protocol_sha256": sha256_file(protocol_path),
        "assembly_manifest_sha256": report["final_assembly_manifest"]["sha256"],
        "final_validation_manifest_sha256": report["final_validation_manifest"]["sha256"],
        "implementation_sha256": sha256_file(SCRIPT),
        "outputs": {
            "plan": {"path": str(output), "rows": len(plan), "sha256": sha256_file(output)},
            "characterization_cohorts": {
                "path": str(cohort_output), "rows": len(cohorts),
                "sha256": sha256_file(cohort_output),
            },
            "leakage_audit": {"path": str(audit_path), "sha256": sha256_file(audit_path)},
        },
        "counts": {
            "scenarios": int(plan.scenario.nunique()),
            "leakage_audits": len(audits),
            "scenario_rows": plan.groupby("scenario").size().sort_index().to_dict(),
            "fixed_roles": plan.fixed_role.value_counts().sort_index().to_dict(),
            "characterization_cohorts": {
                cohort: {
                    f"{language}:{int(label)}": int(count)
                    for (language, label), count in cohorts[cohorts[cohort]].groupby(
                        ["language_group", "label_binary"]
                    ).size().sort_index().items()
                }
                for cohort in protocol["characterization"]["cohorts"]
            },
        },
        "invariants": {
            "only_final_assembled_inputs": True, "row_level_random_split_used": False,
            "transitive_project_revision_code_components": True,
            "transitive_project_faulty_fixed_revision_code_entity_issue_components": True,
            "paper_external_project_overlap_explicit": True,
            "all_required_leakage_audits_zero": True,
            "paper_characterization_project_matched_and_label_balanced": True,
            "full_population_characterization_preserved": True,
            "characterization_prediction_diagnostics_use_balanced_cohort": True,
        },
    }
    atomic_json(manifest_path, manifest)
    return manifest


def characterization_jobs(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    inventory = metric_inventory(load_yaml(resolve_experiment_path(
        protocol["authoritative_inputs"]["metric_union"]["path"]
    )))
    metric_sets = resolve_metric_sets(protocol, inventory)
    primary = str(protocol["characterization"]["primary_metric_set"])
    paper_cohort = str(protocol["characterization"]["paper_primary_cohort"])
    full_cohort = str(protocol["characterization"]["extension_primary_cohort"])
    view_languages: list[tuple[str, list[str], str, str]] = [
        (
            primary, list(protocol["language_groups"]), paper_cohort,
            "paper_table_balanced_reconstruction",
        ),
        (
            primary, list(protocol["language_groups"]), full_cohort,
            "full_population_table_metric_extension",
        ),
        *[
            (
                str(view), [str(language)], paper_cohort,
                "paper_artifact_balanced_reconstruction_corrected_missingness",
            )
            for language, view in protocol["characterization"]["paper_executed_metric_sets"].items()
        ],
        *[
            (
                str(view),
                ["python"] if str(view) == "python_union_86" else list(protocol["language_groups"]),
                full_cohort, "unified_full_population_extension",
            )
            for view in protocol["characterization"]["extension_metric_sets"]
        ],
    ]
    for view, languages, cohort, role in view_languages:
        for language in languages:
            for metric in metric_sets[view]:
                jobs.append({
                    "kind": "univariate", "view": view, "language_group": language,
                    "metric_id": metric, "analysis_cohort": cohort,
                    "protocol_role": role,
                })
            for label in (0, 1):
                jobs.append({
                    "kind": "multivariate", "view": view, "language_group": language,
                    "label_binary": label, "analysis_cohort": cohort,
                    "protocol_role": role,
                })
    issue_metrics = [
        *protocol["characterization"]["issue_effort"]["paper_metrics"],
        *protocol["characterization"]["issue_effort"]["supplemental_metrics"],
    ]
    repair_metrics = inventory["repair"]
    for cohort in (paper_cohort, full_cohort):
        for language in protocol["language_groups"]:
            role = (
                "paper_balanced_reconstruction"
                if cohort == paper_cohort and language in {"c_cpp", "java"}
                else "unified_extension"
            )
            jobs.extend({
                "kind": "issue", "language_group": language, "metric_id": metric,
                "analysis_cohort": cohort, "protocol_role": role,
            } for metric in issue_metrics)
            jobs.extend({
                "kind": "repair", "language_group": language, "metric_id": metric,
                "analysis_cohort": cohort, "protocol_role": role,
            } for metric in repair_metrics)
    for job in jobs:
        job["job_id"] = stable_hash("characterization", canonical_json(job))[:24]
    return jobs


def characterization_cohort_ids(
    membership: pd.DataFrame, cohort: str, protocol: Mapping[str, Any],
) -> set[str]:
    if cohort not in protocol["characterization"]["cohorts"]:
        raise AnalysisError(f"unknown characterization cohort {cohort}")
    required = {"row_id", cohort}
    if not required <= set(membership.columns):
        raise AnalysisError(f"characterization membership lacks {sorted(required - set(membership.columns))}")
    if membership["row_id"].astype(str).duplicated().any():
        raise AnalysisError("characterization membership row_id is not unique")
    selected = membership[cohort]
    if selected.isna().any() or not selected.isin([True, False]).all():
        raise AnalysisError(f"characterization cohort {cohort} is not boolean and exhaustive")
    result = set(membership.loc[selected.astype(bool), "row_id"].astype(str))
    if not result:
        raise AnalysisError(f"characterization cohort {cohort} is empty")
    return result


def scope_characterization_frame(
    frame: pd.DataFrame, cohort_ids: set[str], *, cohort: str,
) -> pd.DataFrame:
    if "row_id" not in frame:
        raise AnalysisError(f"{cohort}: characterization input has no row_id")
    result = frame[frame.row_id.astype(str).isin(cohort_ids)].copy()
    if result.empty:
        raise AnalysisError(f"{cohort}: characterization cohort has no matching input rows")
    return result


def _characterization_univariate(
    frame: pd.DataFrame, features: Sequence[str], language: str, view: str,
    protocol: Mapping[str, Any], inventory: Mapping[str, Any],
    acceptance_mask: pd.DataFrame | None = None, *, cohort: str = "full_population",
) -> dict[str, Any]:
    groups = protocol["language_groups"][language]
    subset = frame[frame.language.isin(groups)].copy()
    accepted = set(protocol["row_eligibility"]["metric_statuses_accepted"])
    values = status_masked_features(
        subset, features, inventory, accepted, acceptance_mask=acceptance_mask,
    )
    descriptions: list[dict[str, Any]] = []
    effects: list[dict[str, Any]] = []
    cfg = protocol["characterization"]["univariate"]
    replicates = int(cfg["confidence_interval"]["replicates"])
    seed = int(cfg["confidence_interval"]["seed"])
    for metric in features:
        for label in (0, 1):
            descriptions.append({
                "analysis_view": view, "analysis_cohort": cohort,
                "language_group": language, "label_binary": label,
                "metric_id": metric, **descriptive_record(values.loc[subset.label_binary.eq(label), metric]),
            })
        effects.append({
            "analysis_view": view, "analysis_cohort": cohort,
            "language_group": language, "metric_id": metric,
            **univariate_record(
                values[metric], subset.label_binary, subset.repo_slug,
                replicates=replicates, seed=int(stable_hash(seed, view, language, metric)[:8], 16),
                thresholds=cfg["effect_thresholds"],
            ),
        })
    adjusted = benjamini_hochberg([row["p_value_raw"] for row in effects])
    for row, value in zip(effects, adjusted, strict=True):
        row["p_value_fdr_bh"] = float(value) if np.isfinite(value) else None
        row["reject_fdr_0_05"] = bool(np.isfinite(value) and value <= float(cfg["multiplicity"]["alpha"]))
    return {"descriptive": descriptions, "effects": effects}


def _characterization_multivariate(
    frame: pd.DataFrame, features: Sequence[str], language: str, label: int, view: str,
    protocol: Mapping[str, Any], inventory: Mapping[str, Any],
    acceptance_mask: pd.DataFrame | None = None, *, cohort: str = "full_population",
) -> dict[str, Any]:
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    subset = frame[frame.language.isin(protocol["language_groups"][language]) & frame.label_binary.eq(label)].copy()
    accepted = set(protocol["row_eligibility"]["metric_statuses_accepted"])
    values = status_masked_features(
        subset, features, inventory, accepted, acceptance_mask=acceptance_mask,
    )
    threshold = float(protocol["row_eligibility"]["minimum_train_nonmissing_fraction"])
    kept = [metric for metric in features if values[metric].notna().mean() >= threshold]
    if len(kept) < 2:
        raise AnalysisError(f"{view}/{language}/{label}: fewer than two usable metrics")
    imputed = SimpleImputer(strategy="median").fit_transform(values[kept])
    scaled = StandardScaler().fit_transform(imputed)
    pca = PCA(svd_solver="full").fit(scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    summary = [{
        "analysis_view": view, "analysis_cohort": cohort,
        "language_group": language, "label_binary": label,
        "rows": len(subset), "input_metrics": len(features), "retained_metrics": len(kept),
        "components_80": int(np.searchsorted(cumulative, 0.80) + 1),
        "components_95": int(np.searchsorted(cumulative, 0.95) + 1),
        "total_components": len(cumulative),
    }]
    loadings = [{
        "analysis_view": view, "analysis_cohort": cohort,
        "language_group": language, "label_binary": label,
        "metric_id": metric, "component": component + 1,
        "loading": float(pca.components_[component, index]),
        "explained_variance_ratio": float(pca.explained_variance_ratio_[component]),
        "cumulative_explained_variance": float(cumulative[component]),
    } for component in range(len(cumulative)) for index, metric in enumerate(kept)]
    category_cfg = protocol["characterization"]["pca_metric_categories"]
    category_lookup = {
        str(metric): str(category)
        for category, metrics in category_cfg["categories"].items()
        for metric in metrics
    }
    category_loadings: list[dict[str, Any]] = []
    for component in range(len(cumulative)):
        grouped: dict[str, list[float]] = defaultdict(list)
        for index, metric in enumerate(kept):
            category = category_lookup.get(
                metric, f"extension_{metric_family(metric)}",
            )
            grouped[category].append(float(pca.components_[component, index]))
        for category, raw in sorted(grouped.items()):
            category_loadings.append({
                "analysis_view": view, "analysis_cohort": cohort,
                "language_group": language, "label_binary": label,
                "component": component + 1, "metric_category": category,
                "metric_count": len(raw),
                "sum_absolute_loadings": float(np.sum(np.abs(raw))),
                "sum_signed_loadings": float(np.sum(raw)),
                "mean_absolute_loadings": float(np.mean(np.abs(raw))),
                "explained_variance_ratio": float(pca.explained_variance_ratio_[component]),
                "paper_display_component": (component + 1) in set(
                    map(int, category_cfg["paper_display_components"])
                ),
            })

    correlations: list[dict[str, Any]] = []
    corr_matrix = np.eye(len(kept), dtype=float)
    minimum_pair_rows = int(protocol["characterization"]["correlations"]["minimum_pair_rows"])
    for left_index, right_index in combinations(range(len(kept)), 2):
        left, right = kept[left_index], kept[right_index]
        valid = values[left].notna() & values[right].notna()
        rho = (
            float(values.loc[valid, [left, right]].corr(method="spearman").iloc[0, 1])
            if valid.sum() >= minimum_pair_rows else float("nan")
        )
        corr_matrix[left_index, right_index] = corr_matrix[right_index, left_index] = rho if np.isfinite(rho) else 0.0
        correlations.append({
            "analysis_view": view, "analysis_cohort": cohort,
            "language_group": language, "label_binary": label,
            "metric_left": left, "metric_right": right, "pair_rows": int(valid.sum()),
            "spearman_rho": rho if np.isfinite(rho) else None,
        })
    ward = linkage(scaled.T, method="ward", metric="euclidean")
    distance = np.clip(1.0 - np.abs(corr_matrix), 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)
    corr_link = linkage(squareform(distance, checks=True), method="average")
    clustering: list[dict[str, Any]] = []
    for name, matrix in (("paper_ward_reconstructed", ward), ("absolute_spearman_average_extension", corr_link)):
        clustering.extend({
            "analysis_view": view, "analysis_cohort": cohort,
            "language_group": language, "label_binary": label,
            "clustering_protocol": name, "merge_step": index + 1,
            "left_cluster": int(row[0]), "right_cluster": int(row[1]),
            "distance": float(row[2]), "cluster_size": int(row[3]),
            "metric_order_json": canonical_json(kept),
        } for index, row in enumerate(matrix))
    return {
        "pca_summary": summary, "pca_loadings": loadings,
        "pca_category_loadings": category_loadings,
        "correlations": correlations, "clustering": clustering,
    }


def _issue_characterization(
    frame: pd.DataFrame, language: str, protocol: Mapping[str, Any],
    metric_names: Sequence[str] | None = None, *, cohort: str = "full_population",
) -> dict[str, Any]:
    subset = frame[frame.language.isin(protocol["language_groups"][language])].copy()
    subset = subset[subset.issue_url_canonical.astype("string").fillna("").str.len().gt(0)]
    configured_metrics = [
        *protocol["characterization"]["issue_effort"]["paper_metrics"],
        *protocol["characterization"]["issue_effort"]["supplemental_metrics"],
    ]
    metric_names = list(metric_names or configured_metrics)
    unknown = set(metric_names) - set(configured_metrics)
    if unknown:
        raise AnalysisError(f"unknown issue characterization metrics: {sorted(unknown)}")
    unique_rows: list[pd.Series] = []
    conflicts = 0
    for _, group in subset.groupby("issue_url_canonical", sort=False):
        identity = group[["label_binary", *configured_metrics]].astype("string").fillna("")
        if any(identity[column].nunique() > 1 for column in identity.columns):
            conflicts += 1
            continue
        unique_rows.append(group.iloc[0])
    unique = pd.DataFrame(unique_rows, columns=subset.columns)
    records: list[dict[str, Any]] = []
    cfg = protocol["characterization"]["univariate"]
    for metric in metric_names:
        effect = univariate_record(
            unique[metric], unique.label_binary, unique.repo_slug,
            replicates=int(cfg["confidence_interval"]["replicates"]),
            seed=int(stable_hash(cfg["confidence_interval"]["seed"], "issue", language, metric)[:8], 16),
            thresholds=cfg["effect_thresholds"],
        )
        for label in (0, 1):
            records.append({
                "analysis_cohort": cohort, "language_group": language,
                "metric_id": metric, "record_type": "descriptive",
                "label_binary": label, "conflicting_issues_excluded": conflicts,
                **descriptive_record(unique.loc[unique.label_binary.eq(label), metric]),
            })
        records.append({
            "analysis_cohort": cohort, "language_group": language,
            "metric_id": metric, "record_type": "effect",
            "label_binary": None, "conflicting_issues_excluded": conflicts, **effect,
        })
    return {"records": records}


def _repair_characterization(
    repair: pd.DataFrame, language: str, protocol: Mapping[str, Any], inventory: Mapping[str, Any],
    metric_ids: Sequence[str] | None = None, *, cohort: str = "full_population",
    acceptance_mask: pd.DataFrame | None = None,
) -> dict[str, Any]:
    subset = repair[repair.language.isin(protocol["language_groups"][language])].copy()
    if not subset["repair_pair_status"].eq("eligible_exact_faulty_fixed_pair").all():
        raise AnalysisError("clean repair-pair input contains an ineligible pair")
    cfg = protocol["characterization"]["univariate"]
    records: list[dict[str, Any]] = []
    metrics = list(metric_ids or inventory["repair"])
    unknown = set(metrics) - set(inventory["repair"])
    if unknown:
        raise AnalysisError(f"unknown repair metrics: {sorted(unknown)}")
    for metric in metrics:
        view_columns = {
            "faulty": f"{metric}_faulty",
            "fixed": f"{metric}_fixed",
            "signed_delta": f"delta_{metric}_signed",
            "absolute_delta": f"delta_{metric}_absolute",
        }
        if acceptance_mask is None:
            raise AnalysisError("repair analysis requires a prevalidated exact-status mask")
        for analysis_input, column in view_columns.items():
            values = pd.to_numeric(subset[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            try:
                accepted = acceptance_mask.loc[subset.index, column]
            except KeyError as exc:
                raise AnalysisError(f"repair acceptance mask lacks {column}") from exc
            values = values.mask(~accepted.to_numpy(dtype=bool))
            effect = univariate_record(
                values, subset.label_binary, subset.repo_slug,
                replicates=int(cfg["confidence_interval"]["replicates"]),
                seed=int(stable_hash(cfg["confidence_interval"]["seed"], "repair", language, column)[:8], 16),
                thresholds=cfg["effect_thresholds"],
            )
            records.append({
                "analysis_cohort": cohort, "language_group": language,
                "base_metric_id": metric, "analysis_input": analysis_input,
                "repair_comparison_role": (
                    "paper_primary_fixed_minus_faulty"
                    if analysis_input == protocol["characterization"]["repair"]["primary_comparison"]
                    else "supplemental_repair_view"
                ),
                **effect,
                "residual_descriptive_json": canonical_json(
                    descriptive_record(values.loc[subset.label_binary.eq(1)])
                ),
                "non_residual_descriptive_json": canonical_json(
                    descriptive_record(values.loc[subset.label_binary.eq(0)])
                ),
            })
    primary_input = clean(protocol["characterization"]["repair"]["primary_comparison"])
    primary = [row for row in records if row["analysis_input"] == primary_input]
    if len(primary) != len(metrics):
        raise AnalysisError(f"repair primary comparison is invalid: {primary_input}")
    adjusted = benjamini_hochberg([row["p_value_raw"] for row in primary])
    for row, value in zip(primary, adjusted, strict=True):
        row["p_value_fdr_bh"] = float(value) if np.isfinite(value) else None
    return {"records": records}


def repair_status_columns(inventory: Mapping[str, Any]) -> list[str]:
    return [
        column for metric in inventory["repair"] for column in (
            f"{metric}_faulty", f"{metric}_fixed",
            f"delta_{metric}_signed", f"delta_{metric}_absolute",
        )
    ]


def repair_pair_lineage_columns() -> list[str]:
    """Exact ordered identity payload used by final-dataset assembly."""
    side_fields = [
        "selected_extraction_request_id", "source_input_locator", "source_sha256",
        "matched_entity_qualified_name", "matched_enclosing_class_qualified_name",
        "matched_entity_start_line", "matched_entity_end_line",
        "matched_entity_start_byte", "matched_entity_end_byte",
        "matched_entity_source_sha256",
    ]
    return [
        "row_id", "source_faulty_selection_status", "source_fixed_selection_status",
        *[f"source_faulty_{field}" for field in side_fields],
        *[f"source_fixed_{field}" for field in side_fields],
    ]


def validate_repair_pair_bindings(
    repair: pd.DataFrame, inventory: Mapping[str, Any], accepted_statuses: set[str],
) -> pd.DataFrame:
    """Validate exact pair lineage, formulas, and build per-view status masks."""
    required = {
        "row_id", "repair_pair_status", "repair_pair_lineage_key",
        "repair_metric_status_map", "repair_metric_provenance",
        "source_faulty_selection_status", "source_fixed_selection_status",
        "source_faulty_selected_extraction_request_id",
        "source_fixed_selected_extraction_request_id",
        *repair_pair_lineage_columns(),
    }
    missing = sorted(required - set(repair.columns))
    if missing:
        raise AnalysisError(f"repair input lacks exact-pair provenance: {missing}")
    if repair["row_id"].astype(str).duplicated().any():
        raise AnalysisError("repair clean-pair row_id is not unique")
    if not repair["repair_pair_status"].eq("eligible_exact_faulty_fixed_pair").all():
        raise AnalysisError("repair clean-pair input contains an ineligible source pair")
    for side in ("faulty", "fixed"):
        if not repair[f"source_{side}_selection_status"].eq("selected_unique_exact").all():
            raise AnalysisError(f"repair {side} side is not selected_unique_exact")
        for column in (
            f"source_{side}_selected_extraction_request_id",
            f"source_{side}_source_input_locator",
            f"source_{side}_source_sha256",
            f"source_{side}_matched_entity_qualified_name",
            f"source_{side}_matched_entity_start_line",
            f"source_{side}_matched_entity_end_line",
            f"source_{side}_matched_entity_start_byte",
            f"source_{side}_matched_entity_end_byte",
            f"source_{side}_matched_entity_source_sha256",
        ):
            if repair[column].map(clean).eq("").any():
                raise AnalysisError(f"eligible repair pair has blank {column}")
    lineage = repair["repair_pair_lineage_key"].map(clean)
    if not lineage.str.fullmatch(r"[0-9a-f]{64}").all():
        raise AnalysisError("repair_pair_lineage_key is not a SHA-256 identity")
    lineage_columns = repair_pair_lineage_columns()
    expected_lineage = pd.Series([
        sha256_bytes(canonical_json({
            column: clean(values.get(column)) for column in lineage_columns
        }).encode("utf-8"))
        for values in repair[lineage_columns].to_dict(orient="records")
    ], index=repair.index, dtype="string")
    if not lineage.astype("string").eq(expected_lineage).all():
        bad = repair.loc[~lineage.astype("string").eq(expected_lineage), "row_id"]
        raise AnalysisError(
            "repair_pair_lineage_key does not bind the exact faulty/fixed entities; "
            f"sample={bad.head(5).astype(str).tolist()}"
        )
    provenance_expected = {
        "faulty": "canonical_source_and_project_metrics_faulty",
        "fixed": "canonical_source_and_project_metrics_fixed",
        "delta_formula": "fixed_minus_faulty_and_absolute_value",
    }
    for raw in repair["repair_metric_provenance"]:
        try:
            value = json.loads(clean(raw)) if not isinstance(raw, Mapping) else dict(raw)
        except Exception as exc:
            raise AnalysisError(f"invalid repair_metric_provenance: {exc}") from exc
        if value != provenance_expected:
            raise AnalysisError("repair metric provenance differs from exact faulty/fixed contract")

    status_columns = repair_status_columns(inventory)
    status_expected = set(status_columns)
    status_position = {name: index for index, name in enumerate(status_columns)}
    masks = np.zeros((len(repair), len(status_columns)), dtype=bool)
    for position, raw in enumerate(repair["repair_metric_status_map"]):
        statuses = parse_status_map(raw, status_expected)
        for metric in inventory["repair"]:
            faulty = f"{metric}_faulty"
            fixed = f"{metric}_fixed"
            signed = f"delta_{metric}_signed"
            absolute = f"delta_{metric}_absolute"
            left_ok = statuses[faulty] in accepted_statuses
            right_ok = statuses[fixed] in accepted_statuses
            masks[position, status_position[faulty]] = left_ok
            masks[position, status_position[fixed]] = right_ok
            masks[position, status_position[signed]] = left_ok and right_ok
            masks[position, status_position[absolute]] = left_ok and right_ok

    tolerance = 1e-9
    for metric in inventory["repair"]:
        faulty = pd.to_numeric(repair[f"{metric}_faulty"], errors="coerce")
        fixed = pd.to_numeric(repair[f"{metric}_fixed"], errors="coerce")
        signed = pd.to_numeric(repair[f"delta_{metric}_signed"], errors="coerce")
        absolute = pd.to_numeric(repair[f"delta_{metric}_absolute"], errors="coerce")
        if any(np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).any() for series in (
            faulty, fixed, signed, absolute,
        )):
            raise AnalysisError(f"{metric}: repair values contain infinity")
        complete = faulty.notna() & fixed.notna()
        if signed.notna().ne(complete).any() or absolute.notna().ne(complete).any():
            raise AnalysisError(f"{metric}: repair delta nullability differs from its inputs")
        if complete.any():
            expected = fixed[complete] - faulty[complete]
            if not np.isclose(
                signed[complete].to_numpy(dtype=float), expected.to_numpy(dtype=float),
                rtol=1e-12, atol=tolerance,
            ).all():
                raise AnalysisError(f"{metric}: signed repair delta is not fixed minus faulty")
            if not np.isclose(
                absolute[complete].to_numpy(dtype=float), expected.abs().to_numpy(dtype=float),
                rtol=1e-12, atol=tolerance,
            ).all():
                raise AnalysisError(f"{metric}: absolute repair delta formula differs")
    return pd.DataFrame(masks, index=repair.index, columns=status_columns, dtype=bool)


def validate_repair_clean_observation_binding(
    repair: pd.DataFrame, clean_frame: pd.DataFrame,
) -> None:
    """Require repair labels and revision identities to match the clean row."""
    identity = [
        "observation_id", "language", "label_binary", "repo_slug",
        "observation_commit", "fixed_commit",
    ]
    required = {"row_id", *identity}
    for name, frame in (("repair", repair), ("clean", clean_frame)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise AnalysisError(f"{name} observation binding lacks columns: {missing}")
        if frame["row_id"].astype(str).duplicated().any():
            raise AnalysisError(f"{name} observation binding row_id is not unique")
    clean_index = clean_frame.set_index(clean_frame.row_id.astype(str), drop=False)
    repair_ids = repair.row_id.astype(str)
    missing_ids = sorted(set(repair_ids) - set(clean_index.index))
    if missing_ids:
        raise AnalysisError(f"repair rows are absent from clean observations: {missing_ids[:5]}")
    aligned = clean_index.loc[repair_ids]
    for column in identity:
        left = repair[column].map(clean).reset_index(drop=True)
        right = aligned[column].map(clean).reset_index(drop=True)
        mismatch = left.ne(right)
        if mismatch.any():
            raise AnalysisError(
                f"repair/clean observation identity differs for {column}; "
                f"sample={repair_ids.reset_index(drop=True)[mismatch].head(5).tolist()}"
            )


def apply_grouped_fdr(
    rows: list[dict[str, Any]], group_columns: Sequence[str], *, alpha: float,
    predicate: Callable[[Mapping[str, Any]], bool] | None = None,
) -> None:
    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if predicate is not None and not predicate(row):
            continue
        groups[tuple(clean(row.get(column)) for column in group_columns)].append(index)
    for indexes in groups.values():
        adjusted = benjamini_hochberg([rows[index].get("p_value_raw") for index in indexes])
        for index, value in zip(indexes, adjusted, strict=True):
            rows[index]["p_value_fdr_bh"] = float(value) if np.isfinite(value) else None
            rows[index]["reject_fdr_0_05"] = bool(
                np.isfinite(value) and float(value) <= alpha
            )


def run_characterization(
    protocol_path: Path, *, restart_jobs: set[str] | None = None, workers: int = 1,
) -> dict[str, Any]:
    restart_jobs = restart_jobs or set()
    report, validated = require_ready(protocol_path)
    protocol, inventory, sets = validated["protocol"], validated["inventory"], validated["metric_sets"]
    workers = validate_worker_count(protocol, workers)
    paths = dataset_paths_from_report(report)
    frame = pd.read_parquet(paths["clean_unified"])
    repair = pd.read_parquet(paths["repair_pairs"])
    plan_manifest_path = resolve_experiment_path(protocol["outputs"]["plan_manifest"])
    cohort_path = resolve_experiment_path(protocol["resumability"]["characterization_cohorts"])
    if not plan_manifest_path.is_file() or not cohort_path.is_file():
        raise AnalysisError("complete plan and characterization cohort membership are required")
    plan_manifest = json.loads(plan_manifest_path.read_text(encoding="utf-8"))
    cohort_descriptor = plan_manifest.get("outputs", {}).get("characterization_cohorts", {})
    if (
        plan_manifest.get("complete") is not True
        or clean(plan_manifest.get("protocol_sha256")) != sha256_file(protocol_path)
        or clean(plan_manifest.get("assembly_manifest_sha256"))
        != report["final_assembly_manifest"]["sha256"]
        or clean(cohort_descriptor.get("sha256")) != sha256_file(cohort_path)
    ):
        raise AnalysisError("characterization cohort membership is incomplete or hash-mismatched")
    cohort_membership = pd.read_parquet(cohort_path)
    cohort_ids = {
        cohort: characterization_cohort_ids(cohort_membership, cohort, protocol)
        for cohort in protocol["characterization"]["cohorts"]
    }
    scoped_frames = {
        cohort: scope_characterization_frame(frame, ids, cohort=cohort)
        for cohort, ids in cohort_ids.items()
    }
    scoped_repairs = {
        cohort: scope_characterization_frame(repair, ids, cohort=cohort)
        for cohort, ids in cohort_ids.items()
    }
    accepted = set(protocol["row_eligibility"]["metric_statuses_accepted"])
    acceptance_mask = build_metric_acceptance_mask(frame, inventory, accepted)
    validate_repair_clean_observation_binding(repair, frame)
    repair_acceptance_mask = validate_repair_pair_bindings(repair, inventory, accepted)
    root = resolve_experiment_path(protocol["resumability"]["checkpoint_root"]) / "characterization"
    collected: dict[str, list[dict[str, Any]]] = defaultdict(list)
    job_records: list[dict[str, Any]] = []
    jobs = characterization_jobs(protocol)
    job_ids = {job["job_id"] for job in jobs}
    unknown_restarts = restart_jobs - job_ids
    if unknown_restarts:
        raise AnalysisError(f"unknown characterization --restart-job IDs: {sorted(unknown_restarts)}")
    def execute_job(job: Mapping[str, Any]) -> tuple[Mapping[str, Any], dict[str, Any], bool, Path]:
        cohort = str(job["analysis_cohort"])
        scoped_frame = scoped_frames[cohort]
        scoped_repair = scoped_repairs[cohort]
        signature = checkpoint_signature(protocol_path, report, {
            **job, "characterization_cohort_membership_sha256": sha256_file(cohort_path),
        })
        checkpoint = root / f"{job['job_id']}.json"

        def compute() -> Mapping[str, Any]:
            if job["kind"] == "univariate":
                return _characterization_univariate(
                    scoped_frame, [job["metric_id"]], job["language_group"], job["view"],
                    protocol, inventory, acceptance_mask, cohort=cohort,
                )
            if job["kind"] == "multivariate":
                return _characterization_multivariate(
                    scoped_frame, sets[job["view"]], job["language_group"], int(job["label_binary"]),
                    job["view"], protocol, inventory, acceptance_mask, cohort=cohort,
                )
            if job["kind"] == "issue":
                return _issue_characterization(
                    scoped_frame, job["language_group"], protocol, [job["metric_id"]],
                    cohort=cohort,
                )
            if job["kind"] == "repair":
                return _repair_characterization(
                    scoped_repair, job["language_group"], protocol, inventory,
                    [job["metric_id"]], cohort=cohort,
                    acceptance_mask=repair_acceptance_mask,
                )
            raise AnalysisError(f"unknown characterization job: {job}")

        payload, reused = load_or_run_json_checkpoint(
            checkpoint, signature, compute, restart=job["job_id"] in restart_jobs,
        )
        return job, payload, reused, checkpoint

    for job, payload, reused, checkpoint in threaded_map(
        execute_job, jobs, workers=workers,
    ):
        for name, rows in payload["result"].items():
            for row in rows:
                enriched = dict(row)
                enriched["protocol_role"] = job["protocol_role"]
                collected[f"{job['kind']}__{name}"].append(enriched)
        job_records.append({
            **job, "reused": reused, "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_fingerprint": payload["fingerprint"],
        })

    alpha = float(protocol["characterization"]["univariate"]["multiplicity"]["alpha"])
    apply_grouped_fdr(
        collected["univariate__effects"],
        ["analysis_cohort", "analysis_view", "language_group"], alpha=alpha,
    )
    apply_grouped_fdr(
        collected["issue__records"], ["analysis_cohort", "language_group"], alpha=alpha,
        predicate=lambda row: row.get("record_type") == "effect",
    )
    apply_grouped_fdr(
        collected["repair__records"],
        ["analysis_cohort", "language_group", "analysis_input"], alpha=alpha,
    )

    output_root = resolve_experiment_path(protocol["resumability"]["output_root"]) / "characterization"
    outputs: dict[str, Any] = {}
    for name, rows in sorted(collected.items()):
        path = output_root / f"{name}.parquet"
        atomic_parquet(path, pd.DataFrame(rows))
        outputs[name] = {"path": str(path), "rows": len(rows), "sha256": sha256_file(path)}
    manifest_path = resolve_experiment_path(protocol["outputs"]["characterization_manifest"])
    manifest = {
        "schema_version": 1, "stage": "full_population_characterization", "complete": True,
        "created_at_utc": utcnow(), "protocol_sha256": sha256_file(protocol_path),
        "assembly_manifest_sha256": report["final_assembly_manifest"]["sha256"],
        "final_validation_manifest_sha256": report["final_validation_manifest"]["sha256"],
        "plan_manifest_sha256": sha256_file(plan_manifest_path),
        "characterization_cohort_membership_sha256": sha256_file(cohort_path),
        "implementation_sha256": sha256_file(SCRIPT), "jobs": job_records,
        "execution": {"worker_count": workers, "estimator_internal_threads": 1},
        "counts": {"expected_jobs": len(jobs), "completed_jobs": len(job_records)},
        "outputs": outputs,
        "invariants": {
            "canonical_observation_unit": True, "issue_deduplicated": True,
            "paper_project_matched_balanced_cohort": True,
            "full_population_cohort": True,
            "faulty_fixed_signed_and_absolute_repair_views": True,
            "repair_values_exact_status_masked": True,
            "repair_pair_lineage_exact": True,
            "repair_labels_and_revisions_bind_clean_observations": True,
            "paper_pca_category_aggregations_preserved": True,
            "raw_and_fdr_p_values": True,
            "complete_case_deletion_used": False,
        },
    }
    atomic_json(manifest_path, manifest)
    return manifest


def prediction_jobs(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    scenarios: list[tuple[str, list[int | None], str]] = []
    folds = int(protocol["leakage_controls"]["split_assignment"]["folds"])
    scenarios.extend((f"within_language_group_cv:{language}", list(range(folds)), "unified_extension") for language in protocol["prediction"]["scenarios"]["within_language_group_cv"]["languages"])
    scenarios.append(("pooled_group_cv", list(range(folds)), "unified_extension"))
    scenarios.extend((f"leave_one_language_out:{language}", [None], "unified_extension") for language in protocol["prediction"]["scenarios"]["leave_one_language_out"]["held_out_languages"])
    scenarios.extend((name, [None], "paper_released_split_corrected") for name in ("python_external_paper_corrected",))
    scenarios.extend((name, [None], "unified_extension") for name in ("python_external_strict",))
    supervised = list(protocol["prediction"]["supervised_models"])
    feature_views = list(protocol["prediction"]["feature_views"])
    ablation_views_by_scenario = {
        str(scenario): list(map(str, views))
        for scenario, views in protocol["prediction"]["feature_view_execution"][
            "ablation_views_by_scenario"
        ].items()
    }
    ablation_scenarios = set(
        map(str, protocol["prediction"]["feature_view_execution"]["ablation_scenarios"])
    )
    jobs: list[dict[str, Any]] = []
    for scenario, fold_values, provenance in scenarios:
        for fold in fold_values:
            full_by_model: dict[str, dict[str, Any]] = {}
            for model in supervised:
                if scenario == "python_external_paper_corrected" and model in {
                    "random_forest", "xgboost", "catboost",
                }:
                    model_protocol = "python_prediction_grid"
                    role = "paper_metric_model_corrected_leakage_and_preprocessing"
                elif scenario == "python_external_paper_corrected":
                    model_protocol = "python_prediction_fixed"
                    role = "unified_model_extension_on_paper_split"
                else:
                    model_protocol = "unified_extension_fixed"
                    role = provenance
                job = {
                    "kind": "supervised", "scenario": scenario, "fold": fold,
                    "feature_view": "full", "model": model,
                    "model_protocol": model_protocol, "protocol_role": role,
                }
                job["job_id"] = stable_hash("prediction", canonical_json(job))[:24]
                jobs.append(job)
                full_by_model[model] = job

            if scenario not in ablation_scenarios:
                continue
            for view in ablation_views_by_scenario[scenario]:
                for model in supervised:
                    parent = full_by_model[model]
                    job = {
                        "kind": "supervised", "scenario": scenario, "fold": fold,
                        "feature_view": view, "model": model,
                        "model_protocol": "reuse_full_view_parameters",
                        "tuning_parent_job_id": parent["job_id"],
                        "protocol_role": "feature_family_ablation_reusing_full_view_parameters",
                    }
                    job["job_id"] = stable_hash("prediction", canonical_json(job))[:24]
                    jobs.append(job)
    diagnostic = protocol["prediction"]["scenarios"]["characterization_diagnostic_group_cv"]
    for language in diagnostic["languages"]:
        for fold in range(folds):
            for model in diagnostic["models"]:
                job = {
                    "kind": "supervised",
                    "scenario": f"characterization_diagnostic_group_cv:{language}",
                    "fold": fold, "feature_view": "full", "model": model,
                    "model_protocol": "characterization_fixed",
                    "protocol_role": "paper_model_corrected_group_split",
                }
                job["job_id"] = stable_hash("prediction", canonical_json(job))[:24]
                jobs.append(job)
    # Released mixed one-class diagnostics use the full feature set. The strict
    # extension is likewise evaluated on the full view to avoid an explosive,
    # weakly motivated one-class ablation matrix.
    for model in protocol["prediction"]["one_class_models"]["models"]:
        job = {
            "kind": "one_class_mixed", "scenario": "python_external_paper_corrected",
            "fold": None, "feature_view": "full", "model": model,
            "model_protocol": "python_one_class_defaults",
            "protocol_role": "paper_mixed_training_diagnostic_corrected_preprocessing",
        }
        job["job_id"] = stable_hash("prediction", canonical_json(job))[:24]
        jobs.append(job)
    clean_scenarios = [
        *[f"within_language_group_cv:{language}" for language in protocol["prediction"]["scenarios"]["within_language_group_cv"]["languages"]],
        "pooled_group_cv",
        *[f"leave_one_language_out:{language}" for language in protocol["prediction"]["scenarios"]["leave_one_language_out"]["held_out_languages"]],
        "python_external_strict",
    ]
    for scenario in clean_scenarios:
        fold_values = list(range(folds)) if "group_cv" in scenario else [None]
        for fold in fold_values:
            for model in protocol["prediction"]["one_class_models"]["models"]:
                job = {
                    "kind": "one_class_clean", "scenario": scenario, "fold": fold,
                    "feature_view": "full", "model": model,
                    "model_protocol": "python_one_class_defaults",
                    "protocol_role": "clean_only_one_class_extension",
                }
                job["job_id"] = stable_hash("prediction", canonical_json(job))[:24]
                jobs.append(job)
    return jobs


def _split_for_job(plan: pd.DataFrame, job: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    rows = plan[plan.scenario.eq(job["scenario"])]
    if rows.empty:
        raise AnalysisError(f"scenario absent from plan: {job['scenario']}")
    if job.get("fold") is not None:
        test = rows.outer_fold.eq(int(job["fold"]))
        train = rows.outer_fold.ne(int(job["fold"]))
    else:
        train, test = rows.fixed_role.eq("train"), rows.fixed_role.eq("test")
    train_ids = set(rows.loc[train, "analysis_row_id"].astype(str))
    test_ids = set(rows.loc[test, "analysis_row_id"].astype(str))
    if not train_ids or not test_ids or train_ids & test_ids:
        raise AnalysisError(f"invalid train/test partition for {job['scenario']} fold={job.get('fold')}")
    return train_ids, test_ids


def _supervised_estimator(
    name: str, parameters: Mapping[str, Any], seed: int,
) -> Any:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    params = dict(parameters)
    if name == "logistic_regression":
        params.setdefault("random_state", seed)
        return LogisticRegression(**params)
    if name == "random_forest":
        params.setdefault("random_state", seed)
        return RandomForestClassifier(**params)
    if name == "xgboost":
        from xgboost import XGBClassifier

        params.setdefault("random_state", seed)
        return XGBClassifier(**params)
    if name == "catboost":
        from catboost import CatBoostClassifier

        params.setdefault("random_seed", seed)
        return CatBoostClassifier(**params)
    raise AnalysisError(f"unknown supervised model {name}")


def resolve_training_dependent_parameters(
    parameters: Mapping[str, Any], y_train: np.ndarray,
) -> dict[str, Any]:
    result = dict(parameters)
    for name, value in list(result.items()):
        if value == "training_negative_to_positive_ratio":
            result[name] = float(np.sum(y_train == 0) / max(np.sum(y_train == 1), 1))
    return result


def _fit_supervised(
    name: str, X_train: pd.DataFrame, y_train: np.ndarray, inner_groups: np.ndarray,
    protocol: Mapping[str, Any], seed: int, *, model_protocol: str,
    reused_parameters: Mapping[str, Any] | None = None,
) -> tuple[Any, TrainOnlyPreprocessor, dict[str, Any]]:
    from sklearn.metrics import f1_score
    from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold

    if len(np.unique(y_train)) != 2:
        raise AnalysisError("outer training partition does not contain both labels")
    if model_protocol == "characterization_fixed":
        cfg = protocol["characterization"]["released_diagnostic_models"]["models"][name]
        base_parameters = dict(cfg)
        tune = False
        parameter_source = "characterization_released_fixed"
    elif model_protocol == "python_prediction_grid":
        cfg = protocol["prediction"]["supervised_models"][name]
        base_parameters = dict(cfg["parameters"])
        tune = bool(cfg.get("tune", "grid" in cfg))
        parameter_source = "released_python_grid"
    elif model_protocol == "python_prediction_fixed":
        cfg = protocol["prediction"]["supervised_models"][name]
        base_parameters = dict(cfg["parameters"])
        tune = False
        parameter_source = "released_python_fixed"
    elif model_protocol == "unified_extension_fixed":
        base_parameters = dict(protocol["prediction"]["unified_extension_fixed_models"][name])
        tune = False
        parameter_source = "unified_extension_frozen_fixed"
    elif model_protocol == "reuse_full_view_parameters":
        if not reused_parameters:
            raise AnalysisError("ablation job lacks its full-view parameter dependency")
        base_parameters = dict(reused_parameters)
        tune = False
        parameter_source = "matching_full_view_checkpoint"
    else:
        raise AnalysisError(f"unknown supervised protocol {model_protocol}")

    threshold = float(protocol["row_eligibility"]["minimum_train_nonmissing_fraction"])
    if not tune:
        pre = TrainOnlyPreprocessor(threshold)
        transformed = pre.fit_transform(X_train)
        fitted_parameters = resolve_training_dependent_parameters(base_parameters, y_train)
        model = _supervised_estimator(name, fitted_parameters, seed).fit(transformed, y_train)
        return model, pre, {
            "parameters": base_parameters,
            "fitted_parameters": {
                **fitted_parameters,
                ("random_seed" if name == "catboost" else "random_state"):
                    fitted_parameters.get(
                        "random_seed" if name == "catboost" else "random_state", seed,
                    ),
            },
            "parameter_source": parameter_source,
            "inner_cv": "fixed_no_tuning",
            "preprocessing_fit_scope": "outer_training_partition_only",
        }

    grid = {key: list(values) for key, values in cfg["grid"].items()}
    unique_groups = len(set(map(str, inner_groups)))
    n_splits = int(protocol["leakage_controls"]["inner_validation"]["folds"])
    if unique_groups < n_splits:
        raise AnalysisError(f"only {unique_groups} inner groups for {n_splits}-fold tuning")
    scoring = clean(cfg.get("scoring")) or "f1"
    if scoring != "f1":
        raise AnalysisError(f"unsupported frozen tuning score {scoring}")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(X_train, y_train, groups=inner_groups))
    trials: list[dict[str, Any]] = []
    for candidate in ParameterGrid(grid):
        scores: list[float] = []
        retained_counts: list[int] = []
        for inner_fold, (fit_index, validation_index) in enumerate(splits):
            inner_y = y_train[fit_index]
            if len(np.unique(inner_y)) != 2:
                raise AnalysisError(
                    f"inner training fold {inner_fold} does not contain both labels"
                )
            inner_pre = TrainOnlyPreprocessor(threshold)
            fit_values = inner_pre.fit_transform(X_train.iloc[fit_index])
            validation_values = inner_pre.transform(X_train.iloc[validation_index])
            symbolic_parameters = {**base_parameters, **candidate}
            parameters = resolve_training_dependent_parameters(symbolic_parameters, inner_y)
            estimator = _supervised_estimator(name, parameters, seed + inner_fold)
            estimator.fit(fit_values, inner_y)
            predicted = np.asarray(estimator.predict(validation_values), dtype=int)
            scores.append(float(f1_score(y_train[validation_index], predicted, zero_division=0)))
            retained_counts.append(len(inner_pre.kept_features_))
        trials.append({
            "params": dict(candidate),
            "mean_test_score": float(np.mean(scores)),
            "fold_scores": scores,
            "retained_feature_counts": retained_counts,
        })
    ordered = sorted(
        range(len(trials)),
        key=lambda index: (-trials[index]["mean_test_score"], canonical_json(trials[index]["params"])),
    )
    for rank, index in enumerate(ordered, start=1):
        trials[index]["rank_test_score"] = rank
    best = trials[ordered[0]]
    pre = TrainOnlyPreprocessor(threshold)
    transformed = pre.fit_transform(X_train)
    best_symbolic_parameters = {**base_parameters, **best["params"]}
    best_parameters = resolve_training_dependent_parameters(best_symbolic_parameters, y_train)
    model = _supervised_estimator(name, best_parameters, seed).fit(transformed, y_train)
    return model, pre, {
        "best_params": best["params"], "best_score": best["mean_test_score"],
        "fitted_parameters": {
            **best_parameters,
            ("random_seed" if name == "catboost" else "random_state"):
                best_parameters.get(
                    "random_seed" if name == "catboost" else "random_state", seed,
                ),
        },
        "parameter_source": parameter_source,
        "inner_cv": f"StratifiedGroupKFold({n_splits}, shuffle=True)",
        "preprocessing_fit_scope": "each_inner_training_fold_then_outer_training_partition",
        "trials": trials,
    }


def _fit_one_class(
    name: str, X_train: pd.DataFrame, y_train: np.ndarray, protocol: Mapping[str, Any],
    *, clean_only: bool, groups: np.ndarray | None = None, seed: int = 42,
) -> tuple[Any, TrainOnlyPreprocessor, np.ndarray]:
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM

    cfg = dict(protocol["prediction"]["one_class_models"]["models"][name])
    constructors = {
        "isolation_forest": IsolationForest,
        "one_class_svm": OneClassSVM,
        "local_outlier_factor": LocalOutlierFactor,
    }
    pre = TrainOnlyPreprocessor(protocol["row_eligibility"]["minimum_train_nonmissing_fraction"])
    fit_frame = X_train.loc[y_train == 0].copy() if clean_only else X_train.copy()
    available_rows = len(fit_frame)
    if clean_only:
        maximum = int(
            protocol["prediction"]["one_class_models"]["clean_only_extension"][
                "maximum_fit_rows"
            ]
        )
        clean_groups = (
            np.asarray(groups, dtype=str)[y_train == 0]
            if groups is not None else fit_frame.index.astype(str).to_numpy()
        )
        selected = deterministic_group_round_robin_indices(
            fit_frame.index.astype(str).tolist(), clean_groups, maximum, seed,
        )
        fit_frame = fit_frame.iloc[selected]
    fit_values = pre.fit_transform(fit_frame)
    if not len(fit_values):
        raise AnalysisError("one-class clean-only training has no non-residual rows")
    model = constructors[name](**cfg).fit(fit_values)
    pre.one_class_available_fit_rows_ = available_rows
    pre.one_class_sampled_fit_rows_ = len(fit_frame)
    pre.one_class_sampling_policy_ = (
        "deterministic_leakage_component_round_robin" if clean_only
        else "released_mixed_all_training_rows"
    )
    return model, pre, fit_values


def _model_importance(model: Any, feature_names: Sequence[str]) -> list[dict[str, Any]]:
    raw: np.ndarray | None = None
    signed: np.ndarray | None = None
    method = "unavailable"
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
        method = "native_feature_importances"
    elif hasattr(model, "get_feature_importance"):
        raw = np.asarray(model.get_feature_importance(), dtype=float)
        method = "catboost_native_feature_importance"
    elif hasattr(model, "coef_"):
        signed = np.asarray(model.coef_[0], dtype=float)
        raw = np.abs(signed)
        method = "absolute_standardized_coefficient"
    if raw is None or len(raw) != len(feature_names):
        return []
    denominator = float(np.sum(np.abs(raw)))
    normalized = np.abs(raw) / denominator if denominator else np.zeros_like(raw)
    return [{
        "feature": feature, "raw_importance": float(raw[index]),
        "normalized_importance": float(normalized[index]),
        "signed_coefficient": float(signed[index]) if signed is not None else None,
        "importance_method": method,
    } for index, feature in enumerate(feature_names)]


def deterministic_sample_indices(ids: Sequence[str], maximum: int, seed: int) -> np.ndarray:
    if maximum < 1:
        raise AnalysisError("sample maximum must be positive")
    ranked = sorted(
        range(len(ids)),
        key=lambda index: (stable_hash(seed, ids[index]), index),
    )
    return np.asarray(ranked[:maximum], dtype=int)


def deterministic_group_round_robin_indices(
    ids: Sequence[str], groups: Sequence[str], maximum: int, seed: int,
) -> np.ndarray:
    """Select group-diverse rows deterministically without inspecting labels/features."""
    if len(ids) != len(groups):
        raise AnalysisError("group-balanced sample IDs/groups differ in length")
    if maximum < 1:
        raise AnalysisError("group-balanced sample maximum must be positive")
    if len(ids) <= maximum:
        return np.arange(len(ids), dtype=int)
    members: dict[str, list[int]] = defaultdict(list)
    for index, (row_id, group) in enumerate(zip(ids, groups, strict=True)):
        key = clean(group) or f"__ungrouped_{row_id}"
        members[key].append(index)
    for group, indexes in members.items():
        indexes.sort(key=lambda index: (stable_hash(seed, group, ids[index]), ids[index]))
    group_order = sorted(members, key=lambda group: (stable_hash(seed, group), group))
    selected: list[int] = []
    depth = 0
    while len(selected) < maximum:
        added = False
        for group in group_order:
            if depth < len(members[group]):
                selected.append(members[group][depth])
                added = True
                if len(selected) == maximum:
                    break
        if not added:
            break
        depth += 1
    if len(selected) != maximum:
        raise AnalysisError("group-balanced sampling did not reach its requested maximum")
    return np.asarray(selected, dtype=int)


def requires_shap(job: Mapping[str, Any], protocol: Mapping[str, Any]) -> bool:
    rules = protocol["prediction"]["evaluation"]["explainability"].get("shap_required_for", [])
    for rule in rules:
        if clean(rule.get("scenario")) and clean(rule["scenario"]) != clean(job.get("scenario")):
            continue
        if clean(rule.get("scenario_prefix")) and not clean(job.get("scenario")).startswith(clean(rule["scenario_prefix"])):
            continue
        if clean(rule.get("feature_view")) and clean(rule["feature_view"]) != clean(job.get("feature_view")):
            continue
        if clean(rule.get("model_kind")) and clean(rule["model_kind"]) != clean(job.get("kind")):
            continue
        if rule.get("models") and clean(job.get("model")) not in set(map(str, rule["models"])):
            continue
        return True
    return False


def _shap_importance(
    model: Any, background: np.ndarray, evaluation: np.ndarray,
    feature_names: Sequence[str],
) -> list[dict[str, Any]]:
    import shap

    explained_model = model.get_booster() if hasattr(model, "get_booster") else model
    explainer = shap.TreeExplainer(
        explained_model, data=background, feature_perturbation="interventional",
        feature_names=list(feature_names),
    )
    raw_values = explainer.shap_values(evaluation, check_additivity=False)
    if isinstance(raw_values, list):
        raw_values = raw_values[1 if len(raw_values) > 1 else 0]
    values = np.asarray(raw_values, dtype=float)
    if values.ndim == 3:
        if values.shape[1] == len(feature_names):
            values = values[:, :, 1 if values.shape[2] > 1 else 0]
        elif values.shape[2] == len(feature_names):
            values = values[:, 1 if values.shape[1] > 1 else 0, :]
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise AnalysisError(f"unexpected SHAP shape {values.shape}")
    return [{
        "feature": feature,
        "mean_absolute_shap": float(np.mean(np.abs(values[:, index]))),
        "signed_mean_shap": float(np.mean(values[:, index])),
        "shap_rows": int(values.shape[0]),
        "shap_background_rows": int(len(background)),
    } for index, feature in enumerate(feature_names)]


def _prediction_checkpoint(
    root: Path, signature: Mapping[str, Any], job: Mapping[str, Any], compute: Callable[[], tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]],
    *, restart: bool,
) -> tuple[dict[str, Any], bool]:
    job_id = str(job["job_id"])
    manifest_path = root / f"{job_id}.json"
    predictions_path = root / f"{job_id}.predictions.parquet"
    importance_path = root / f"{job_id}.importance.parquet"
    fingerprint = stable_hash(canonical_json(signature))
    if manifest_path.is_file() and not restart:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("complete") is not True or clean(payload.get("fingerprint")) != fingerprint:
            raise AnalysisError(f"stale/incomplete checkpoint requires --restart-job: {job_id}")
        for name, path in (("predictions", predictions_path), ("importance", importance_path)):
            descriptor = payload["outputs"][name]
            if not path.is_file() or sha256_file(path) != descriptor["sha256"]:
                raise AnalysisError(f"checkpoint output drift: {path}")
        return payload, True
    predictions, metrics, importance = compute()
    atomic_parquet(predictions_path, predictions)
    atomic_parquet(importance_path, importance)
    payload = {
        "schema_version": 1, "complete": True, "created_at_utc": utcnow(),
        "fingerprint": fingerprint, "signature": signature, "job": dict(job), "metrics": metrics,
        "outputs": {
            "predictions": {"path": str(predictions_path), "rows": len(predictions), "sha256": sha256_file(predictions_path)},
            "importance": {"path": str(importance_path), "rows": len(importance), "sha256": sha256_file(importance_path)},
        },
    }
    atomic_json(manifest_path, payload)
    return payload, False


def _execute_prediction_job(
    job: Mapping[str, Any], plan: pd.DataFrame, datasets: Mapping[str, pd.DataFrame],
    protocol: Mapping[str, Any], inventory: Mapping[str, Any], metric_sets: Mapping[str, Sequence[str]],
    acceptance_masks: Mapping[str, pd.DataFrame] | None = None,
    reused_parameters: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    scenario_plan = plan[plan.scenario.eq(job["scenario"])]
    dataset_key = scenario_plan.dataset.iloc[0]
    frame = datasets[dataset_key]
    id_column = "row_id" if dataset_key == "clean_unified" else "predictor_row_id"
    indexed = frame.set_index(frame[id_column].astype(str), drop=False)
    train_ids, test_ids = _split_for_job(plan, job)
    train = indexed.loc[sorted(train_ids)].copy()
    test = indexed.loc[sorted(test_ids)].copy()
    scenario = str(job["scenario"])
    if scenario.startswith("characterization_diagnostic_group_cv:"):
        language = scenario.rsplit(":", 1)[-1]
        base_name = str(protocol["characterization"]["paper_executed_metric_sets"][language])
        features = list(metric_sets[base_name])
    else:
        base_name = "python_released_83" if scenario.startswith("python_external") else "unified_common_84"
        features = feature_view(metric_sets[base_name], str(job["feature_view"]), protocol)
    validate_feature_set(features, protocol, inventory, label=str(job["job_id"]))
    accepted = set(protocol["row_eligibility"]["metric_statuses_accepted"])
    dataset_mask = acceptance_masks.get(dataset_key) if acceptance_masks is not None else None
    X_train = status_masked_features(
        train, features, inventory, accepted, acceptance_mask=dataset_mask,
    )
    X_test = status_masked_features(
        test, features, inventory, accepted, acceptance_mask=dataset_mask,
    )
    y_train = train.label_binary.to_numpy(dtype=int)
    y_test = test.label_binary.to_numpy(dtype=int)
    if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2:
        raise AnalysisError(
            f"train/test label support is incomplete for {job['scenario']} fold={job.get('fold')}"
        )
    planned = scenario_plan.set_index("analysis_row_id")
    inner_groups = planned.loc[train[id_column].astype(str), "leakage_component_id"].to_numpy(dtype=str)
    seed = int(stable_hash(42, job["job_id"])[:8], 16)
    tuning: dict[str, Any]
    if job["kind"] == "supervised":
        model, preprocessor, tuning = _fit_supervised(
            str(job["model"]), X_train, y_train, inner_groups, protocol, seed,
            model_protocol=str(job["model_protocol"]),
            reused_parameters=reused_parameters,
        )
        transformed = preprocessor.transform(X_test)
        if hasattr(model, "predict_proba"):
            score = np.asarray(model.predict_proba(transformed))[:, 1]
        elif hasattr(model, "decision_function"):
            raw = np.asarray(model.decision_function(transformed), dtype=float)
            score = 1.0 / (1.0 + np.exp(-raw))
        else:
            score = np.asarray(model.predict(transformed), dtype=float)
        predicted = (score >= float(protocol["prediction"]["threshold"])).astype(int)
    else:
        clean_only = job["kind"] == "one_class_clean"
        one_class_sample_seed = int(stable_hash(
            42, job["scenario"], job.get("fold"), "one-class-clean-sample",
        )[:8], 16)
        model, preprocessor, _ = _fit_one_class(
            str(job["model"]), X_train, y_train, protocol, clean_only=clean_only,
            groups=inner_groups, seed=one_class_sample_seed,
        )
        transformed = preprocessor.transform(X_test)
        raw_prediction = np.asarray(model.predict(transformed))
        predicted = (raw_prediction == -1).astype(int)
        if hasattr(model, "score_samples"):
            score = -np.asarray(model.score_samples(transformed), dtype=float)
        else:
            score = -np.asarray(model.decision_function(transformed), dtype=float)
        tuning = {
            "parameters": protocol["prediction"]["one_class_models"]["models"][job["model"]],
            "clean_only": clean_only,
            "available_fit_rows": preprocessor.one_class_available_fit_rows_,
            "sampled_fit_rows": preprocessor.one_class_sampled_fit_rows_,
            "sampling_policy": preprocessor.one_class_sampling_policy_,
            "sampling_seed": one_class_sample_seed,
            "all_held_out_rows_evaluated": True,
        }
    prediction = pd.DataFrame({
        "job_id": job["job_id"], "scenario": job["scenario"], "fold": job.get("fold"),
        "feature_view": job["feature_view"], "model": job["model"], "model_kind": job["kind"],
        "model_protocol": job["model_protocol"], "protocol_role": job["protocol_role"],
        "analysis_row_id": test[id_column].astype(str).to_numpy(),
        "y_true": y_test, "y_pred": predicted, "score": score,
        "leakage_component_id": planned.loc[test[id_column].astype(str), "leakage_component_id"].to_numpy(dtype=str),
    })
    metrics = classification_metrics(y_test, predicted, score)
    ci_cfg = protocol["prediction"]["evaluation"]["confidence_intervals"]
    intervals = cluster_bootstrap_metric_intervals(
        prediction, replicates=int(ci_cfg["replicates"]), seed=seed,
    )
    metrics["confidence_intervals"] = intervals
    metrics["tuning"] = tuning
    metrics["input_features"] = features
    metrics["retained_features"] = preprocessor.kept_features_
    importance = pd.DataFrame(_model_importance(model, preprocessor.kept_features_))
    if requires_shap(job, protocol):
        explainability = protocol["prediction"]["evaluation"]["explainability"]
        background_index = deterministic_sample_indices(
            train[id_column].astype(str).tolist(),
            min(int(explainability["shap_background_max_rows"]), len(train)), seed,
        )
        evaluation_index = deterministic_sample_indices(
            test[id_column].astype(str).tolist(),
            min(int(explainability["shap_evaluation_max_rows"]), len(test)), seed + 1,
        )
        background = preprocessor.transform(X_train.iloc[background_index])
        evaluation = preprocessor.transform(X_test.iloc[evaluation_index])
        shap_frame = pd.DataFrame(_shap_importance(
            model, background, evaluation, preprocessor.kept_features_,
        ))
        importance = (
            importance.merge(shap_frame, on="feature", how="outer", validate="one_to_one")
            if not importance.empty else shap_frame
        )
    if not importance.empty:
        importance["job_id"] = job["job_id"]
        importance["scenario"] = job["scenario"]
        importance["feature_view"] = job["feature_view"]
        importance["model"] = job["model"]
        importance["model_kind"] = job["kind"]
        importance["model_protocol"] = job["model_protocol"]
        importance["protocol_role"] = job["protocol_role"]
    return prediction, metrics, importance


def _pairwise_mcnemar(predictions: pd.DataFrame, *, alpha: float = 0.05) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    scopes: list[tuple[str, Sequence[str]]] = [
        ("fold", ["scenario", "fold", "feature_view"]),
        ("aggregate_oof_or_fixed_test", ["scenario", "feature_view"]),
    ]
    for scope, group_columns in scopes:
        for key, group in predictions.groupby(list(group_columns), dropna=False, sort=True):
            key_values = key if isinstance(key, tuple) else (key,)
            group_values = dict(zip(group_columns, key_values, strict=True))
            models = sorted(group.model.unique())
            for left, right in combinations(models, 2):
                a = group[group.model.eq(left)][["analysis_row_id", "y_true", "y_pred"]]
                b = group[group.model.eq(right)][["analysis_row_id", "y_true", "y_pred"]]
                if a.analysis_row_id.duplicated().any() or b.analysis_row_id.duplicated().any():
                    raise AnalysisError(f"duplicate prediction rows in McNemar scope {scope}")
                merged = a.merge(b, on=["analysis_row_id", "y_true"], suffixes=("_left", "_right"), validate="one_to_one")
                if len(merged) != len(a) or len(merged) != len(b):
                    raise AnalysisError(
                        f"unpaired prediction rows in McNemar scope {scope}: {left}/{right}"
                    )
                result = mcnemar_exact(
                    merged.y_pred_left.eq(merged.y_true), merged.y_pred_right.eq(merged.y_true),
                )
                records.append({
                    "comparison_scope": scope,
                    "scenario": group_values["scenario"],
                    "fold": group_values.get("fold"),
                    "feature_view": group_values["feature_view"],
                    "model_left": left, "model_right": right, "rows": len(merged),
                    "protocol_role": "metric_model_subset_extension",
                    **result,
                })
    frame = pd.DataFrame(records)
    if not frame.empty:
        frame["p_value_fdr_bh"] = np.nan
        for _, indexes in frame.groupby(
            ["comparison_scope", "scenario", "fold", "feature_view"],
            dropna=False, sort=True,
        ).groups.items():
            frame.loc[indexes, "p_value_fdr_bh"] = benjamini_hochberg(
                frame.loc[indexes, "p_value_raw"]
            )
        frame["reject_fdr_0_05"] = frame["p_value_fdr_bh"].le(float(alpha))
    return frame


def aggregate_prediction_metrics(
    predictions: pd.DataFrame, protocol: Mapping[str, Any], seed: int, *, workers: int = 1,
) -> pd.DataFrame:
    columns = [
        "scenario", "feature_view", "model", "model_kind", "model_protocol",
        "protocol_role",
    ]
    ci_cfg = protocol["prediction"]["evaluation"]["confidence_intervals"]
    groups = list(predictions.groupby(columns, dropna=False, sort=True))

    def summarize(item: Mapping[str, Any]) -> dict[str, Any]:
        key = item["key"]
        group = item["group"]
        if group.analysis_row_id.duplicated().any():
            raise AnalysisError(f"duplicate out-of-fold predictions for {key}")
        metrics = classification_metrics(group.y_true, group.y_pred, group.score)
        intervals = cluster_bootstrap_metric_intervals(
            group,
            replicates=int(ci_cfg["replicates"]),
            seed=int(stable_hash(seed, *key)[:8], 16),
        )
        return {
            **dict(zip(columns, key, strict=True)),
            **metrics,
            "folds": int(group["fold"].nunique(dropna=True)),
            "confidence_intervals_json": canonical_json(intervals),
        }

    records = threaded_map(
        summarize,
        [{"key": key, "group": group} for key, group in groups],
        workers=workers,
    )
    return pd.DataFrame(records)


def posthoc_model_summary(
    aggregate_metrics: pd.DataFrame, protocol: Mapping[str, Any],
) -> pd.DataFrame:
    """Rank already-evaluated models for descriptive reporting only.

    This table is never consumed by model fitting, threshold choice, or the
    reported out-of-fold estimates.  Its deliberately repetitive disclaimer
    prevents a downstream table generator from relabeling a test-set ranking
    as unbiased model selection.
    """
    cfg = protocol["prediction"]["evaluation"]["descriptive_model_summary"]
    group_columns = list(map(str, cfg["comparison_scope"]))
    ranking_metric = clean(cfg["ranking_metric"])
    tie_breakers = list(map(str, cfg["tie_breakers"]))
    required = {*group_columns, ranking_metric, *tie_breakers, "model", "model_kind"}
    missing = sorted(required - set(aggregate_metrics.columns))
    if missing:
        raise AnalysisError(f"post-hoc model summary lacks columns: {missing}")
    rows: list[pd.DataFrame] = []
    for _, group in aggregate_metrics.groupby(group_columns, dropna=False, sort=True):
        ranked = group.copy()
        numeric_sort = [ranking_metric, *[
            name for name in tie_breakers if name not in {"model", "model_kind"}
        ]]
        text_sort = [
            name for name in tie_breakers if name in {"model", "model_kind"}
        ]
        ranked = ranked.sort_values(
            [*numeric_sort, *text_sort],
            ascending=[*[False] * len(numeric_sort), *[True] * len(text_sort)],
            na_position="last", kind="stable",
        ).reset_index(drop=True)
        ranked["posthoc_rank"] = np.arange(1, len(ranked) + 1, dtype=int)
        ranked["posthoc_best"] = ranked["posthoc_rank"].eq(1)
        ranked["ranking_metric"] = ranking_metric
        ranked["summary_status"] = clean(cfg["status"])
        ranked["unbiased_model_selection_estimate"] = False
        ranked["permitted_for_model_selection"] = False
        ranked["interpretation"] = (
            "post-hoc ranking of fixed out-of-fold/test predictions; not an unbiased "
            "model-selection performance estimate"
        )
        rows.append(ranked)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def tuning_reuse_bindings(
    completed_payloads: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Prove every ablation reused its matching full-view model parameters."""
    by_id = {
        clean(payload.get("job", {}).get("job_id")): payload
        for payload in completed_payloads
    }
    records: list[dict[str, Any]] = []
    for payload in completed_payloads:
        job = payload["job"]
        if clean(job.get("model_protocol")) != "reuse_full_view_parameters":
            continue
        parent_id = clean(job.get("tuning_parent_job_id"))
        parent = by_id.get(parent_id)
        if parent is None:
            raise AnalysisError(f"completed ablation lacks completed parent: {job['job_id']}")
        parent_job = parent["job"]
        matching = all(
            clean(parent_job.get(key)) == clean(job.get(key))
            for key in ("scenario", "fold", "model")
        )
        parent_parameters = parent["metrics"].get("tuning", {}).get("fitted_parameters")
        reused_parameters = payload["metrics"].get("tuning", {}).get("parameters")
        child_fitted_parameters = payload["metrics"].get("tuning", {}).get(
            "fitted_parameters"
        )
        exact = (
            matching
            and parent_job.get("feature_view") == "full"
            and isinstance(parent_parameters, Mapping)
            and isinstance(reused_parameters, Mapping)
            and isinstance(child_fitted_parameters, Mapping)
            and canonical_json(parent_parameters) == canonical_json(reused_parameters)
            and canonical_json(parent_parameters) == canonical_json(child_fitted_parameters)
        )
        if not exact:
            raise AnalysisError(
                f"ablation parameters do not match the full-view parent: {job['job_id']}"
            )
        records.append({
            "job_id": job["job_id"], "tuning_parent_job_id": parent_id,
            "scenario": job["scenario"], "fold": job.get("fold"),
            "model": job["model"], "feature_view": job["feature_view"],
            "parent_feature_view": parent_job["feature_view"],
            "matching_keys": "scenario,fold,model",
            "parent_fitted_parameters_json": canonical_json(parent_parameters),
            "reused_parameters_json": canonical_json(reused_parameters),
            "exact_parameter_reuse": True,
            "exact_fitted_parameter_reuse": True,
            "ablation_retuning_performed": False,
        })
    columns = [
        "job_id", "tuning_parent_job_id", "scenario", "fold", "model",
        "feature_view", "parent_feature_view", "matching_keys",
        "parent_fitted_parameters_json", "reused_parameters_json",
        "exact_parameter_reuse", "exact_fitted_parameter_reuse",
        "ablation_retuning_performed",
    ]
    return pd.DataFrame(records, columns=columns)


def run_prediction(
    protocol_path: Path, *, selected_scenarios: set[str] | None = None,
    selected_models: set[str] | None = None, selected_views: set[str] | None = None,
    selected_folds: set[int] | None = None, restart_jobs: set[str] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    restart_jobs = restart_jobs or set()
    report, validated = require_ready(protocol_path)
    protocol, inventory, sets = validated["protocol"], validated["inventory"], validated["metric_sets"]
    workers = validate_worker_count(protocol, workers)
    plan_path = resolve_experiment_path(protocol["resumability"]["plan"])
    plan_manifest_path = resolve_experiment_path(protocol["outputs"]["plan_manifest"])
    if not plan_path.is_file() or not plan_manifest_path.is_file():
        raise AnalysisError("analysis plan and complete plan manifest are required")
    plan_manifest = json.loads(plan_manifest_path.read_text(encoding="utf-8"))
    if (
        plan_manifest.get("complete") is not True
        or sha256_file(plan_path) != plan_manifest["outputs"]["plan"]["sha256"]
        or clean(plan_manifest.get("protocol_sha256")) != sha256_file(protocol_path)
        or clean(plan_manifest.get("assembly_manifest_sha256")) != report["final_assembly_manifest"]["sha256"]
        or plan_manifest.get("invariants", {}).get("all_required_leakage_audits_zero") is not True
    ):
        raise AnalysisError("analysis plan is incomplete or hash-mismatched")
    plan = pd.read_parquet(plan_path)
    paths = dataset_paths_from_report(report)
    datasets = {
        "clean_unified": pd.read_parquet(paths["clean_unified"]),
        "python_predictor": pd.read_parquet(paths["python_predictor"]),
    }
    accepted = set(protocol["row_eligibility"]["metric_statuses_accepted"])
    acceptance_masks: dict[str, pd.DataFrame] = {}
    for dataset_key, frame in datasets.items():
        mask = build_metric_acceptance_mask(frame, inventory, accepted)
        id_column = "row_id" if dataset_key == "clean_unified" else "predictor_row_id"
        mask.index = frame[id_column].astype(str)
        if not mask.index.is_unique:
            raise AnalysisError(f"{dataset_key} acceptance-mask index is not unique")
        acceptance_masks[dataset_key] = mask
    all_jobs = prediction_jobs(protocol)
    expected_by_id = {job["job_id"]: job for job in all_jobs}
    if len(expected_by_id) != len(all_jobs):
        raise AnalysisError("prediction job IDs are not unique")
    known_scenarios = {job["scenario"] for job in all_jobs}
    known_models = {job["model"] for job in all_jobs}
    known_views = {job["feature_view"] for job in all_jobs}
    if selected_scenarios and not selected_scenarios <= known_scenarios:
        raise AnalysisError(f"unknown --scenario values: {sorted(selected_scenarios - known_scenarios)}")
    if selected_models and not selected_models <= known_models:
        raise AnalysisError(f"unknown --model values: {sorted(selected_models - known_models)}")
    if selected_views and not selected_views <= known_views:
        raise AnalysisError(f"unknown --feature-view values: {sorted(selected_views - known_views)}")
    if restart_jobs - set(expected_by_id):
        raise AnalysisError(f"unknown prediction --restart-job IDs: {sorted(restart_jobs - set(expected_by_id))}")
    selected: list[dict[str, Any]] = []
    for job in all_jobs:
        if selected_scenarios and job["scenario"] not in selected_scenarios:
            continue
        if selected_models and job["model"] not in selected_models:
            continue
        if selected_views and job["feature_view"] not in selected_views:
            continue
        if selected_folds:
            if job.get("fold") is None or int(job["fold"]) not in selected_folds:
                continue
        selected.append(job)
    checkpoint_root = resolve_experiment_path(protocol["resumability"]["checkpoint_root"]) / "prediction"
    plan_sha256 = sha256_file(plan_path)

    def parent_payload(job: Mapping[str, Any]) -> tuple[dict[str, Any], Path] | None:
        parent_id = clean(job.get("tuning_parent_job_id"))
        if not parent_id:
            return None
        parent_job = expected_by_id.get(parent_id)
        if (
            parent_job is None
            or parent_job.get("kind") != "supervised"
            or parent_job.get("feature_view") != "full"
            or job.get("feature_view") == "full"
            or any(clean(parent_job.get(key)) != clean(job.get(key)) for key in (
                "scenario", "fold", "model",
            ))
        ):
            raise AnalysisError(f"invalid tuning parent for {job['job_id']}: {parent_id}")
        path = checkpoint_root / f"{parent_id}.json"
        if not path.is_file():
            raise AnalysisError(
                f"ablation {job['job_id']} requires completed full-view job {parent_id}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected_signature = checkpoint_signature(
            protocol_path, report, {**parent_job, "analysis_plan_sha256": plan_sha256},
        )
        if (
            payload.get("complete") is not True
            or clean(payload.get("fingerprint"))
            != stable_hash(canonical_json(expected_signature))
        ):
            raise AnalysisError(f"full-view tuning parent is stale: {parent_id}")
        for output_name in ("predictions", "importance"):
            descriptor = payload.get("outputs", {}).get(output_name, {})
            output_path = Path(clean(descriptor.get("path")))
            if not output_path.is_file() or sha256_file(output_path) != clean(descriptor.get("sha256")):
                raise AnalysisError(f"full-view tuning parent output drift: {parent_id}/{output_name}")
        if not isinstance(payload.get("metrics", {}).get("tuning", {}).get("fitted_parameters"), Mapping):
            raise AnalysisError(f"full-view tuning parent has no fitted parameters: {parent_id}")
        return payload, path

    def signature_for(job: Mapping[str, Any]) -> dict[str, Any]:
        signature_job = {**job, "analysis_plan_sha256": plan_sha256}
        parent = parent_payload(job)
        if parent is not None:
            _payload, parent_path = parent
            signature_job["tuning_parent_checkpoint_sha256"] = sha256_file(parent_path)
        return checkpoint_signature(protocol_path, report, signature_job)

    def execute_job(job: Mapping[str, Any]) -> dict[str, Any]:
        parent = parent_payload(job)
        reused_parameters = (
            parent[0]["metrics"]["tuning"]["fitted_parameters"] if parent is not None else None
        )
        signature = signature_for(job)
        payload, reused = _prediction_checkpoint(
            checkpoint_root, signature, job,
            lambda job=job: _execute_prediction_job(
                job, plan, datasets, protocol, inventory, sets, acceptance_masks,
                reused_parameters,
            ),
            restart=job["job_id"] in restart_jobs,
        )
        return {"job_id": job["job_id"], "reused": reused, "metrics": payload["metrics"]}

    # A reused-parameter ablation is allowed to start only after its full-view
    # parent checkpoint is complete.  Separate waves preserve that dependency
    # while all independent jobs within each wave execute concurrently.
    primary_jobs = [job for job in selected if not clean(job.get("tuning_parent_job_id"))]
    dependent_jobs = [job for job in selected if clean(job.get("tuning_parent_job_id"))]
    job_records = threaded_map(execute_job, primary_jobs, workers=workers)
    job_records.extend(threaded_map(execute_job, dependent_jobs, workers=workers))

    expected_ids = set(expected_by_id)
    completed_payloads: list[dict[str, Any]] = []
    completed_checkpoints: list[dict[str, Any]] = []
    stale_checkpoint_ids: list[str] = []
    for path in sorted(checkpoint_root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        job_id = clean(payload.get("job", {}).get("job_id"))
        if job_id not in expected_ids:
            continue
        try:
            expected_signature = signature_for(expected_by_id[job_id])
        except AnalysisError:
            stale_checkpoint_ids.append(job_id)
            continue
        expected_fingerprint = stable_hash(canonical_json(expected_signature))
        valid = payload.get("complete") is True and clean(payload.get("fingerprint")) == expected_fingerprint
        for output_name in ("predictions", "importance"):
            descriptor = payload.get("outputs", {}).get(output_name, {})
            output_path = Path(clean(descriptor.get("path")))
            valid = bool(
                valid and output_path.is_file()
                and sha256_file(output_path) == clean(descriptor.get("sha256"))
            )
        if valid:
            completed_payloads.append(payload)
            completed_checkpoints.append({
                "job_id": job_id, "path": str(path), "sha256": sha256_file(path),
                "fingerprint": payload["fingerprint"],
            })
        else:
            stale_checkpoint_ids.append(job_id)
    completed_ids = {payload["job"]["job_id"] for payload in completed_payloads}
    complete = completed_ids == expected_ids
    output_root = resolve_experiment_path(protocol["resumability"]["output_root"]) / "prediction"
    outputs: dict[str, Any] = {}
    if completed_payloads:
        prediction_frames = [pd.read_parquet(payload["outputs"]["predictions"]["path"]) for payload in completed_payloads]
        importance_frames = [pd.read_parquet(payload["outputs"]["importance"]["path"]) for payload in completed_payloads if payload["outputs"]["importance"]["rows"]]
        predictions = pd.concat(prediction_frames, ignore_index=True)
        metrics_frame = pd.DataFrame([{
            **payload["job"],
            **{key: value for key, value in payload["metrics"].items() if key not in {"confidence_intervals", "tuning", "input_features", "retained_features"}},
            "confidence_intervals_json": canonical_json(payload["metrics"]["confidence_intervals"]),
            "tuning_json": canonical_json(payload["metrics"]["tuning"]),
            "input_features_json": canonical_json(payload["metrics"]["input_features"]),
            "retained_features_json": canonical_json(payload["metrics"]["retained_features"]),
        } for payload in completed_payloads])
        tuning_rows: list[dict[str, Any]] = []
        for payload in completed_payloads:
            job = payload["job"]
            tuning = payload["metrics"].get("tuning", {})
            trials = tuning.get("trials") if isinstance(tuning, Mapping) else None
            if isinstance(trials, list) and trials:
                for trial_index, trial in enumerate(trials):
                    tuning_rows.append({
                        **job, "tuning_record_type": "grid_candidate",
                        "trial_index": trial_index,
                        "parameters_json": canonical_json(trial.get("params", {})),
                        "mean_test_score": trial.get("mean_test_score"),
                        "rank_test_score": trial.get("rank_test_score"),
                        "fold_scores_json": canonical_json(trial.get("fold_scores", [])),
                        "retained_feature_counts_json": canonical_json(
                            trial.get("retained_feature_counts", [])
                        ),
                        "fitted_parameters_json": None,
                        "parameter_source": tuning.get("parameter_source"),
                    })
            else:
                tuning_rows.append({
                    **job, "tuning_record_type": "fixed_or_reused_parameters",
                    "trial_index": 0,
                    "parameters_json": canonical_json(tuning.get("parameters", {})),
                    "mean_test_score": None, "rank_test_score": None,
                    "fold_scores_json": canonical_json([]),
                    "retained_feature_counts_json": canonical_json([]),
                    "fitted_parameters_json": canonical_json(
                        tuning.get("fitted_parameters", tuning.get("parameters", {}))
                    ),
                    "parameter_source": tuning.get(
                        "parameter_source", "one_class_frozen_parameters"
                    ),
                })
        tuning_frame = pd.DataFrame(tuning_rows)
        reuse_frame = tuning_reuse_bindings(completed_payloads)
        importance = pd.concat(importance_frames, ignore_index=True) if importance_frames else pd.DataFrame()
        mcnemar = _pairwise_mcnemar(
            predictions,
            alpha=float(protocol["prediction"]["evaluation"]["paired_tests"]["alpha"]),
        )
        aggregate_metrics = aggregate_prediction_metrics(
            predictions, protocol, seed=42, workers=workers,
        )
        posthoc_summary = posthoc_model_summary(aggregate_metrics, protocol)
        for name, frame in (
            ("row_predictions", predictions), ("fold_metrics", metrics_frame),
            ("aggregate_metrics", aggregate_metrics), ("feature_importance", importance),
            ("hyperparameter_trials", tuning_frame),
            ("tuning_reuse_bindings", reuse_frame),
            ("posthoc_model_summary", posthoc_summary), ("mcnemar", mcnemar),
        ):
            path = output_root / f"{name}.parquet"
            atomic_parquet(path, frame)
            outputs[name] = {"path": str(path), "rows": len(frame), "sha256": sha256_file(path)}
    manifest_path = resolve_experiment_path(protocol["outputs"]["prediction_manifest"])
    manifest = {
        "schema_version": 1, "stage": "full_population_prediction", "complete": complete,
        "created_at_utc": utcnow(), "protocol_sha256": sha256_file(protocol_path),
        "assembly_manifest_sha256": report["final_assembly_manifest"]["sha256"],
        "final_validation_manifest_sha256": report["final_validation_manifest"]["sha256"],
        "plan_manifest_sha256": sha256_file(plan_manifest_path),
        "implementation_sha256": sha256_file(SCRIPT),
        "execution": {"worker_count": workers, "estimator_internal_threads": 1},
        "counts": {
            "expected_jobs": len(expected_ids), "completed_jobs": len(completed_ids),
            "remaining_jobs": len(expected_ids - completed_ids),
            "stale_checkpoints": len(set(stale_checkpoint_ids)),
            "grid_search_jobs": sum(
                payload["job"].get("model_protocol") == "python_prediction_grid"
                for payload in completed_payloads
            ),
            "parameter_reuse_jobs": sum(
                payload["job"].get("model_protocol") == "reuse_full_view_parameters"
                for payload in completed_payloads
            ),
        },
        "remaining_job_ids": sorted(expected_ids - completed_ids), "executed_this_invocation": job_records,
        "stale_checkpoint_ids": sorted(set(stale_checkpoint_ids)),
        "completed_checkpoints": sorted(completed_checkpoints, key=lambda row: row["job_id"]),
        "outputs": outputs,
        "model_level_tuning_reuse": {
            "enabled": True,
            "source_view": "full",
            "target_views": sorted(
                {job["feature_view"] for job in all_jobs
                 if job.get("model_protocol") == "reuse_full_view_parameters"}
            ),
            "matching_keys": ["scenario", "fold", "model"],
            "completed_binding_rows": int(sum(
                payload["job"].get("model_protocol") == "reuse_full_view_parameters"
                for payload in completed_payloads
            )),
            "all_completed_bindings_exact": True,
            "ablation_tuning_runs": 0,
        },
        "best_model_summary_policy": dict(
            protocol["prediction"]["evaluation"]["descriptive_model_summary"]
        ),
        "invariants": {
            "train_only_preprocessing": True, "true_label_imputation": False,
            "predictors_exact_named_metric_sets": True, "issue_fixed_repair_fields_excluded": True,
            "row_predictions_preserved": True,
            "hyperparameter_trials_or_fixed_parameters_preserved": True,
            "ablations_reuse_matching_full_view_parameters": True,
            "released_full_grid_restricted_to_corrected_paper_split": True,
            "released_mixed_one_class_uses_all_training_rows": True,
            "unified_clean_one_class_fit_is_deterministically_bounded": True,
            "all_one_class_heldout_rows_evaluated": True,
            "model_level_tuning_reuse_exact": True,
            "best_model_summaries_posthoc_not_unbiased_selection_estimates": True,
        },
    }
    atomic_json(manifest_path, manifest)
    return manifest


def finalize(protocol_path: Path) -> dict[str, Any]:
    report, validated = require_ready(protocol_path)
    protocol = validated["protocol"]
    required = {
        "plan": resolve_experiment_path(protocol["outputs"]["plan_manifest"]),
        "characterization": resolve_experiment_path(protocol["outputs"]["characterization_manifest"]),
        "prediction": resolve_experiment_path(protocol["outputs"]["prediction_manifest"]),
    }
    manifests: dict[str, Any] = {}
    stage_payloads: dict[str, dict[str, Any]] = {}
    for name, path in required.items():
        if not path.is_file():
            raise AnalysisError(f"missing required stage manifest: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("complete") is not True:
            raise AnalysisError(f"stage manifest is incomplete: {path}")
        if clean(payload.get("protocol_sha256")) != sha256_file(protocol_path):
            raise AnalysisError(f"stage protocol drift: {path}")
        if clean(payload.get("assembly_manifest_sha256")) != report["final_assembly_manifest"]["sha256"]:
            raise AnalysisError(f"stage assembly lineage drift: {path}")
        if clean(payload.get("final_validation_manifest_sha256")) != report[
            "final_validation_manifest"
        ]["sha256"]:
            raise AnalysisError(f"stage final-validation lineage drift: {path}")
        if clean(payload.get("implementation_sha256")) != sha256_file(SCRIPT):
            raise AnalysisError(f"stage implementation drift: {path}")
        if name != "plan" and clean(payload.get("plan_manifest_sha256")) != sha256_file(
            required["plan"]
        ):
            raise AnalysisError(f"stage plan lineage drift: {path}")
        verified_outputs: dict[str, Any] = {}
        for output_name, descriptor in payload.get("outputs", {}).items():
            output_path = resolve_manifest_path(clean(descriptor.get("path")))
            if not output_path.is_file():
                raise AnalysisError(f"stage output missing: {output_path}")
            output_hash = sha256_file(output_path)
            if output_hash != clean(descriptor.get("sha256")):
                raise AnalysisError(f"stage output hash drift: {output_path}")
            if descriptor.get("rows") is not None and output_path.suffix == ".parquet":
                rows, _ = parquet_metadata(output_path)
                if rows != int(descriptor["rows"]):
                    raise AnalysisError(f"stage output row-count drift: {output_path}")
            verified_outputs[output_name] = {
                "path": str(output_path), "sha256": output_hash,
                "rows": descriptor.get("rows"),
            }
        if not verified_outputs:
            raise AnalysisError(f"stage manifest has no outputs: {path}")
        if name == "plan":
            expected_outputs = {"plan", "characterization_cohorts", "leakage_audit"}
            if set(verified_outputs) != expected_outputs:
                raise AnalysisError("analysis plan output set differs from the frozen protocol")
            audit_payload = json.loads(
                Path(verified_outputs["leakage_audit"]["path"]).read_text(encoding="utf-8")
            )
            audits = audit_payload.get("audits", [])
            validate_leakage_audits(audits)
            observed_audits = {
                (
                    clean(audit.get("scenario")),
                    int(audit["fold"]) if audit.get("fold") is not None else None,
                )
                for audit in audits
            }
            if (
                observed_audits != expected_leakage_audit_keys(protocol)
                or len(audits) != len(observed_audits)
            ):
                raise AnalysisError("analysis leakage-audit scenario/fold set is incomplete")
            for invariant in (
                "all_required_leakage_audits_zero",
                "paper_characterization_project_matched_and_label_balanced",
                "full_population_characterization_preserved",
                "characterization_prediction_diagnostics_use_balanced_cohort",
                "transitive_project_faulty_fixed_revision_code_entity_issue_components",
            ):
                if payload.get("invariants", {}).get(invariant) is not True:
                    raise AnalysisError(f"plan invariant is false: {invariant}")
        elif name == "characterization":
            if clean(payload.get("characterization_cohort_membership_sha256")) != clean(
                stage_payloads["plan"]["outputs"]["characterization_cohorts"]["sha256"]
            ):
                raise AnalysisError("characterization cohort lineage drift")
            expected_jobs_by_id = {
                job["job_id"]: job for job in characterization_jobs(protocol)
            }
            expected_jobs = set(expected_jobs_by_id)
            observed_jobs = {clean(job.get("job_id")) for job in payload.get("jobs", [])}
            if observed_jobs != expected_jobs or len(payload.get("jobs", [])) != len(expected_jobs):
                raise AnalysisError("characterization checkpoint job set is incomplete")
            if int(payload.get("counts", {}).get("completed_jobs", -1)) != len(expected_jobs):
                raise AnalysisError("characterization completed-job count differs")
            for checkpoint in payload["jobs"]:
                checkpoint_path = Path(clean(checkpoint.get("checkpoint")))
                if (
                    not checkpoint_path.is_file()
                    or sha256_file(checkpoint_path) != clean(checkpoint.get("checkpoint_sha256"))
                ):
                    raise AnalysisError(f"characterization checkpoint drift: {checkpoint_path}")
                checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                expected_signature = checkpoint_signature(protocol_path, report, {
                    **expected_jobs_by_id[clean(checkpoint.get("job_id"))],
                    "characterization_cohort_membership_sha256": clean(
                        payload.get("characterization_cohort_membership_sha256")
                    ),
                })
                expected_fingerprint = stable_hash(canonical_json(expected_signature))
                if (
                    checkpoint_payload.get("complete") is not True
                    or clean(checkpoint_payload.get("fingerprint"))
                    != expected_fingerprint
                    or clean(checkpoint.get("checkpoint_fingerprint"))
                    != expected_fingerprint
                ):
                    raise AnalysisError(f"characterization checkpoint incomplete: {checkpoint_path}")
            required_outputs = {
                "univariate__descriptive", "univariate__effects",
                "multivariate__pca_summary", "multivariate__pca_loadings",
                "multivariate__pca_category_loadings",
                "multivariate__correlations", "multivariate__clustering",
                "issue__records", "repair__records",
            }
            if set(verified_outputs) != required_outputs:
                raise AnalysisError("characterization output set differs")
            for invariant in (
                "paper_project_matched_balanced_cohort",
                "full_population_cohort",
                "faulty_fixed_signed_and_absolute_repair_views",
                "repair_values_exact_status_masked",
                "repair_pair_lineage_exact",
                "repair_labels_and_revisions_bind_clean_observations",
                "paper_pca_category_aggregations_preserved",
                "raw_and_fdr_p_values",
            ):
                if payload.get("invariants", {}).get(invariant) is not True:
                    raise AnalysisError(f"characterization invariant is false: {invariant}")
        elif name == "prediction":
            expected_jobs_by_id = {job["job_id"]: job for job in prediction_jobs(protocol)}
            expected_jobs = set(expected_jobs_by_id)
            counts = payload.get("counts", {})
            if (
                int(counts.get("expected_jobs", -1)) != len(expected_jobs)
                or int(counts.get("completed_jobs", -1)) != len(expected_jobs)
                or int(counts.get("remaining_jobs", -1)) != 0
                or int(counts.get("stale_checkpoints", -1)) != 0
            ):
                raise AnalysisError("prediction completion counts differ")
            checkpoints = payload.get("completed_checkpoints", [])
            if {clean(item.get("job_id")) for item in checkpoints} != expected_jobs:
                raise AnalysisError("prediction checkpoint set is incomplete")
            checkpoint_by_id = {
                clean(checkpoint.get("job_id")): checkpoint for checkpoint in checkpoints
            }
            analysis_plan_sha256 = clean(
                stage_payloads["plan"]["outputs"]["plan"]["sha256"]
            )
            for checkpoint in checkpoints:
                job_id = clean(checkpoint.get("job_id"))
                checkpoint_path = Path(clean(checkpoint.get("path")))
                if (
                    not checkpoint_path.is_file()
                    or sha256_file(checkpoint_path) != clean(checkpoint.get("sha256"))
                ):
                    raise AnalysisError(f"prediction checkpoint drift: {checkpoint_path}")
                checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                expected_job = expected_jobs_by_id[job_id]
                signature_job = {**expected_job, "analysis_plan_sha256": analysis_plan_sha256}
                parent_id = clean(expected_job.get("tuning_parent_job_id"))
                if parent_id:
                    signature_job["tuning_parent_checkpoint_sha256"] = clean(
                        checkpoint_by_id[parent_id]["sha256"]
                    )
                expected_signature = checkpoint_signature(
                    protocol_path, report, signature_job,
                )
                expected_fingerprint = stable_hash(canonical_json(expected_signature))
                if (
                    checkpoint_payload.get("complete") is not True
                    or checkpoint_payload.get("job") != expected_job
                    or clean(checkpoint_payload.get("fingerprint")) != expected_fingerprint
                    or clean(checkpoint.get("fingerprint")) != expected_fingerprint
                ):
                    raise AnalysisError(f"prediction checkpoint fingerprint drift: {job_id}")
                for output_name in ("predictions", "importance"):
                    descriptor = checkpoint_payload.get("outputs", {}).get(output_name, {})
                    output_path = Path(clean(descriptor.get("path")))
                    if (
                        not output_path.is_file()
                        or sha256_file(output_path) != clean(descriptor.get("sha256"))
                    ):
                        raise AnalysisError(
                            f"prediction checkpoint output drift: {job_id}/{output_name}"
                        )
                    rows, _ = parquet_metadata(output_path)
                    if rows != int(descriptor.get("rows", -1)):
                        raise AnalysisError(
                            f"prediction checkpoint output rows drift: {job_id}/{output_name}"
                        )
            required_outputs = {
                "row_predictions", "fold_metrics", "aggregate_metrics",
                "feature_importance", "hyperparameter_trials",
                "tuning_reuse_bindings", "posthoc_model_summary", "mcnemar",
            }
            if set(verified_outputs) != required_outputs:
                raise AnalysisError("prediction output set differs")
            reuse = pd.read_parquet(verified_outputs["tuning_reuse_bindings"]["path"])
            expected_reuse = {
                job["job_id"] for job in prediction_jobs(protocol)
                if job.get("model_protocol") == "reuse_full_view_parameters"
            }
            if (
                set(reuse.get("job_id", pd.Series(dtype=str)).astype(str)) != expected_reuse
                or len(reuse) != len(expected_reuse)
                or not reuse["exact_parameter_reuse"].astype(bool).all()
                or not reuse["exact_fitted_parameter_reuse"].astype(bool).all()
                or reuse["ablation_retuning_performed"].astype(bool).any()
                or not reuse["matching_keys"].eq("scenario,fold,model").all()
            ):
                raise AnalysisError("model-level ablation tuning-reuse proof differs")
            reuse_policy = payload.get("model_level_tuning_reuse", {})
            if (
                reuse_policy.get("enabled") is not True
                or reuse_policy.get("matching_keys") != ["scenario", "fold", "model"]
                or int(reuse_policy.get("completed_binding_rows", -1)) != len(expected_reuse)
                or int(reuse_policy.get("ablation_tuning_runs", -1)) != 0
                or reuse_policy.get("all_completed_bindings_exact") is not True
            ):
                raise AnalysisError("prediction tuning-reuse manifest policy differs")
            posthoc = pd.read_parquet(verified_outputs["posthoc_model_summary"]["path"])
            expected_summary_rows = int(verified_outputs["aggregate_metrics"]["rows"])
            summary_cfg = protocol["prediction"]["evaluation"]["descriptive_model_summary"]
            if (
                len(posthoc) != expected_summary_rows
                or not posthoc["summary_status"].eq(summary_cfg["status"]).all()
                or posthoc["unbiased_model_selection_estimate"].astype(bool).any()
                or posthoc["permitted_for_model_selection"].astype(bool).any()
                or not posthoc.groupby(
                    list(summary_cfg["comparison_scope"]), dropna=False
                )["posthoc_best"].sum().eq(1).all()
            ):
                raise AnalysisError("post-hoc best-model summary contract differs")
            for invariant in (
                "train_only_preprocessing",
                "true_label_imputation",
                "predictors_exact_named_metric_sets",
                "issue_fixed_repair_fields_excluded",
                "row_predictions_preserved",
                "hyperparameter_trials_or_fixed_parameters_preserved",
                "ablations_reuse_matching_full_view_parameters",
                "released_full_grid_restricted_to_corrected_paper_split",
                "released_mixed_one_class_uses_all_training_rows",
                "unified_clean_one_class_fit_is_deterministically_bounded",
                "all_one_class_heldout_rows_evaluated",
                "model_level_tuning_reuse_exact",
                "best_model_summaries_posthoc_not_unbiased_selection_estimates",
            ):
                expected = False if invariant == "true_label_imputation" else True
                if payload.get("invariants", {}).get(invariant) is not expected:
                    raise AnalysisError(f"prediction invariant is false: {invariant}")
            if payload.get("best_model_summary_policy") != summary_cfg:
                raise AnalysisError("prediction best-model summary policy differs")
        manifests[name] = {
            "path": str(path), "sha256": sha256_file(path),
            "verified_outputs": verified_outputs,
        }
        stage_payloads[name] = payload

    benchmark_path = resolve_experiment_path(protocol["runtime_budget"]["benchmark_output"])
    if not benchmark_path.is_file():
        raise AnalysisError(f"runtime benchmark missing: {benchmark_path}")
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    recommended_workers = int(
        protocol["runtime_budget"]["parallel_execution"]["recommended_workers"]
    )
    target_hours = float(protocol["runtime_budget"]["wall_clock_target_hours"])
    estimate = benchmark.get("estimate", {})
    if (
        benchmark.get("complete") is not True
        or clean(benchmark.get("protocol", {}).get("sha256")) != sha256_file(protocol_path)
        or clean(benchmark.get("analysis_implementation_sha256")) != sha256_file(SCRIPT)
        or estimate.get("target_met") is not True
        or int(estimate.get("workers", -1)) != recommended_workers
        or float(estimate.get("estimated_parallel_wall_hours", math.inf)) > target_hours
        or benchmark.get("invariants", {}).get("analysis_jobs_launched") is not False
        or benchmark.get("invariants", {}).get("final_metric_datasets_opened") is not False
    ):
        raise AnalysisError("runtime benchmark is stale or does not meet the frozen target")
    for stage in ("characterization", "prediction"):
        validate_worker_count(
            protocol, int(stage_payloads[stage].get("execution", {}).get("worker_count", 0))
        )
    final_path = resolve_experiment_path(protocol["outputs"]["final_manifest"])
    manifest = {
        "schema_version": 1, "stage": "full_population_analysis_complete", "complete": True,
        "created_at_utc": utcnow(), "protocol": {"path": str(protocol_path), "sha256": sha256_file(protocol_path)},
        "assembly_manifest": report["final_assembly_manifest"],
        "final_validation_manifest": report["final_validation_manifest"],
        "implementation_sha256": sha256_file(SCRIPT),
        "stage_manifests": manifests,
        "runtime_benchmark": {
            "path": str(benchmark_path), "sha256": sha256_file(benchmark_path),
            "workers": int(estimate["workers"]),
            "estimated_serial_hours": float(estimate["estimated_serial_hours"]),
            "estimated_parallel_wall_hours": float(estimate["estimated_parallel_wall_hours"]),
            "wall_clock_target_hours": target_hours, "target_met": True,
        },
        "execution": {
            "characterization_worker_count": int(
                stage_payloads["characterization"]["execution"]["worker_count"]
            ),
            "prediction_worker_count": int(
                stage_payloads["prediction"]["execution"]["worker_count"]
            ),
            "estimator_internal_threads": 1,
        },
        "model_level_tuning_reuse": stage_payloads["prediction"][
            "model_level_tuning_reuse"
        ],
        "best_model_summary_policy": stage_payloads["prediction"][
            "best_model_summary_policy"
        ],
        "invariants": {
            "only_final_assembled_inputs": True, "all_configured_jobs_complete": True,
            "train_only_transforms": True, "post_outcome_predictors_excluded": True,
            "paper_diagnostics_named_separately": True, "understand_used": False,
            "final_dataset_validation_passed": True,
            "paper_balanced_and_full_population_characterizations_complete": True,
            "repair_exact_pair_views_complete": True,
            "repair_lineage_key_recomputed_from_exact_faulty_fixed_entities": True,
            "model_level_ablation_tuning_reuse_verified": True,
            "best_model_summaries_are_posthoc_not_unbiased_selection_estimates": True,
            "runtime_benchmark_target_met": True,
            "chapter_written": False,
        },
    }
    atomic_json(final_path, manifest)
    return manifest


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="validate contracts and final-assembly gate only")
    plan = commands.add_parser("plan", help="build immutable leakage-safe split assignments")
    plan.add_argument("--force", action="store_true")
    characterize = commands.add_parser("characterize", help="run resumable characterization jobs")
    characterize.add_argument("--restart-job", action="append", default=[])
    characterize.add_argument("--workers", type=int, default=1)
    predict = commands.add_parser("predict", help="run resumable prediction jobs")
    predict.add_argument("--scenario", action="append")
    predict.add_argument("--model", action="append")
    predict.add_argument("--feature-view", action="append")
    predict.add_argument("--fold", action="append", type=int)
    predict.add_argument("--restart-job", action="append", default=[])
    predict.add_argument("--workers", type=int, default=1)
    commands.add_parser("finalize", help="publish complete analysis manifest after all stages")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    protocol_path = args.protocol.resolve()
    if args.command == "preflight":
        report = preflight(protocol_path)
        protocol = load_yaml(protocol_path)
        output = resolve_experiment_path(protocol["outputs"]["preflight_manifest"])
        atomic_json(output, report)
        print(canonical_json({
            "ready_to_run": report["ready_to_run"], "blocker_count": report["blocker_count"],
            "manifest": str(output), "final_dataset_files_opened": report["invariants"]["final_dataset_files_opened"],
        }))
        return 0 if report["ready_to_run"] else 2
    if args.command == "plan":
        manifest = build_plan_stage(protocol_path, force=args.force)
    elif args.command == "characterize":
        manifest = run_characterization(
            protocol_path, restart_jobs=set(args.restart_job), workers=args.workers,
        )
    elif args.command == "predict":
        manifest = run_prediction(
            protocol_path, selected_scenarios=set(args.scenario or []),
            selected_models=set(args.model or []), selected_views=set(args.feature_view or []),
            selected_folds=set(args.fold or []), restart_jobs=set(args.restart_job),
            workers=args.workers,
        )
    else:
        manifest = finalize(protocol_path)
    print(canonical_json({"stage": manifest["stage"], "complete": manifest["complete"]}))
    return 0 if manifest["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
