#!/usr/bin/env python3
"""Fail-closed provenance validation for canonical source-metric selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from custom_static_metrics import (
    CONTRACT_PATH as PAPER_CONTRACT,
    ENGINE_VERSION as STATIC_ENGINE_VERSION,
    SCRIPT as STATIC_ENGINE,
    SEMANTICS_PATH as SOURCE_SEMANTICS,
    input_column_names,
    sha256_file,
    source_input_control_audit,
)


SCRIPT = Path(__file__).resolve()
RUNNER = SCRIPT.with_name("run_static_metric_partitions.py")
RECOVERY = SCRIPT.with_name("recover_python_artifact_encoding_metrics.py")
RECOVERY_AUDIT = SCRIPT.with_name("audit_python_artifact_encoding_recovery.py")
SELECTOR = SCRIPT.with_name("select_metric_candidates.py")
PIPELINE_CONTRACT = SCRIPT.parents[1] / "config/metric_pipeline_artifacts.yaml"
REQUIRED_FORBIDDEN_INPUTS = {
    "Understand executable", "Understand database", "released source-metric values",
}


class SourceProvenanceError(ValueError):
    """A source-metric artifact is not bound to the reviewed custom engine."""


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def same_path(declared: Any, expected: Path) -> bool:
    text = clean(declared)
    if not text:
        return False
    candidate = Path(text)
    possibilities = [candidate] if candidate.is_absolute() else [Path.cwd() / candidate]
    for possibility in possibilities:
        try:
            if possibility.resolve() == expected.resolve():
                return True
        except OSError:
            pass
    return expected.resolve().as_posix().endswith("/" + text.replace("\\", "/").lstrip("./"))


def checked_file(record: Mapping[str, Any], label: str) -> Path:
    path = Path(clean(record.get("path"))).resolve()
    if not path.is_file():
        raise SourceProvenanceError(f"{label} is absent: {path}")
    observed = sha256_file(path)
    if clean(record.get("sha256")) != observed:
        raise SourceProvenanceError(f"{label} SHA-256 mismatch: {path}")
    return path


def record_set(records: Sequence[Mapping[str, Any]], label: str) -> dict[Path, Mapping[str, Any]]:
    result: dict[Path, Mapping[str, Any]] = {}
    for record in records:
        path = checked_file(record, label)
        if path in result and dict(result[path]) != dict(record):
            raise SourceProvenanceError(f"conflicting {label} descriptor: {path}")
        result[path] = record
    return result


def validate_static_partition_chain(
    manifest_path: Path, *, source_side: str, request_paths: Sequence[Path],
) -> dict[str, Any]:
    """Validate launcher, workers, current engine/contracts, and every shard."""
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if manifest.get("engine") != "run_static_metric_partitions":
        errors.append("launcher engine mismatch")
    if manifest.get("source_side") != source_side:
        errors.append("launcher source side mismatch")
    if manifest.get("complete") is not True or manifest.get("full_pass") is not True:
        errors.append("launcher is not a complete full pass")
    if int(manifest.get("failed_partition_count", -1)) != 0:
        errors.append("launcher retains failed partitions")
    launcher_contract = manifest.get("contract", {})
    if (
        not same_path(launcher_contract.get("path"), PIPELINE_CONTRACT)
        or clean(launcher_contract.get("sha256")) != sha256_file(PIPELINE_CONTRACT)
    ):
        errors.append("launcher metric-pipeline contract differs from current reviewed contract")
    implementations = manifest.get("implementations", {})
    if implementations.get(str(RUNNER)) != sha256_file(RUNNER):
        errors.append("launcher implementation differs from current reviewed runner")
    if implementations.get(str(STATIC_ENGINE)) != sha256_file(STATIC_ENGINE):
        errors.append("launcher extractor differs from current reviewed custom engine")
    expected_requests = {path.resolve(): sha256_file(path.resolve()) for path in request_paths}
    declared_requests: dict[Path, str] = {}
    output_dirs: list[Path] = []
    for result in manifest.get("results", []):
        record = result.get("input", {})
        path = Path(clean(record.get("path"))).resolve()
        if path in declared_requests:
            errors.append(f"launcher duplicates request shard: {path}")
        declared_requests[path] = clean(record.get("sha256"))
        if result.get("exit_code") != 0:
            errors.append(f"launcher partition failed: {path}")
        output_dirs.append(Path(clean(result.get("output_dir"))).resolve())
    if declared_requests != expected_requests:
        errors.append("launcher request shard path/hash set differs")
    if int(manifest.get("all_partition_count", -1)) != len(expected_requests):
        errors.append("launcher partition cardinality differs")

    declared_outputs: dict[Path, Mapping[str, Any]] = {}
    worker_manifests: list[dict[str, Any]] = []
    for output_dir in output_dirs:
        if not output_dir.is_dir():
            errors.append(f"worker output directory is absent: {output_dir}")
            continue
        manifests = sorted(output_dir.glob("run-*.manifest.json"))
        if not manifests:
            errors.append(f"worker manifest absent: {output_dir}")
            continue
        for path in manifests:
            worker = json.loads(path.read_text(encoding="utf-8"))
            worker_errors: list[str] = []
            if worker.get("engine") != "custom_static_metrics":
                worker_errors.append("engine")
            if worker.get("engine_version") != STATIC_ENGINE_VERSION:
                worker_errors.append("engine_version")
            if worker.get("source_side") != source_side:
                worker_errors.append("source_side")
            if worker.get("implementation", {}).get(str(STATIC_ENGINE)) != sha256_file(STATIC_ENGINE):
                worker_errors.append("implementation")
            contracts = worker.get("contracts", {})
            if contracts.get(str(PAPER_CONTRACT)) != sha256_file(PAPER_CONTRACT):
                worker_errors.append("paper_contract")
            if contracts.get(str(SOURCE_SEMANTICS)) != sha256_file(SOURCE_SEMANTICS):
                worker_errors.append("source_semantics")
            if set(worker.get("forbidden_inputs", [])) != REQUIRED_FORBIDDEN_INPUTS:
                worker_errors.append("forbidden_inputs")
            input_record = worker.get("input", {})
            input_path = Path(clean(input_record.get("path"))).resolve()
            if expected_requests.get(input_path) != clean(input_record.get("sha256")):
                worker_errors.append("input")
            controls = worker.get("input_controls", {})
            current_controls = source_input_control_audit()
            for key, expected in current_controls.items():
                if controls.get(key) != expected:
                    worker_errors.append(f"input_controls.{key}")
            if controls.get("input_columns") != input_column_names(input_path):
                worker_errors.append("input_controls.input_columns")
            if controls.get("forbidden_numeric_input_columns_found") != []:
                worker_errors.append("input_controls.forbidden_numeric_input_columns_found")
            if controls.get("released_numeric_metrics_read") is not False:
                worker_errors.append("input_controls.released_numeric_metrics_read")
            if controls.get("released_numeric_metrics_used") is not False:
                worker_errors.append("input_controls.released_numeric_metrics_used")
            if controls.get("understand_used") is not False:
                worker_errors.append("input_controls.understand_used")
            if int(worker.get("rows_internal_error", -1)) != 0:
                worker_errors.append("internal_errors")
            if worker_errors:
                errors.append(f"invalid custom worker {path}: {','.join(worker_errors)}")
            for record in worker.get("generated_shards", []):
                output_path = Path(clean(record.get("path"))).resolve()
                try:
                    checked_file(record, "custom worker output")
                except SourceProvenanceError as exc:
                    errors.append(str(exc))
                previous = declared_outputs.get(output_path)
                if previous is not None and dict(previous) != dict(record):
                    errors.append(f"conflicting worker output descriptor: {output_path}")
                declared_outputs[output_path] = record
            worker_manifests.append({"path": str(path.resolve()), "sha256": sha256_file(path)})
        actual_outputs = {path.resolve() for path in output_dir.glob("part-*.jsonl")}
        actual_outputs |= {path.resolve() for path in output_dir.glob("part-*.parquet")}
        undeclared = actual_outputs - set(declared_outputs)
        if undeclared:
            errors.append(f"worker output files lack manifest declarations: {sorted(map(str, undeclared))[:3]}")
    expected_output_set = {
        path.resolve()
        for output_dir in output_dirs
        for pattern in ("part-*.jsonl", "part-*.parquet")
        for path in output_dir.glob(pattern)
    }
    if set(declared_outputs) != expected_output_set:
        errors.append("aggregate worker output declaration set differs from disk")
    if errors:
        raise SourceProvenanceError("; ".join(errors[:30]))
    return {
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "request_shards": [
            {"path": str(path), "sha256": digest} for path, digest in sorted(
                expected_requests.items(), key=lambda item: str(item[0])
            )
        ],
        "baseline_metric_shards": [
            {"path": str(path), "sha256": clean(record.get("sha256")),
             "rows": record.get("rows")}
            for path, record in sorted(declared_outputs.items(), key=lambda item: str(item[0]))
        ],
        "worker_manifests": worker_manifests,
        "worker_manifest_count": len(worker_manifests),
        "baseline_metric_shard_count": len(declared_outputs),
    }


def validate_recovery_chain(
    manifest_path: Path, *, source_side: str, request_paths: Sequence[Path],
    baseline_proof: Mapping[str, Any], selected_metric_paths: Sequence[Path],
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if manifest.get("engine") != "recover_python_artifact_encoding_metrics":
        errors.append("recovery engine mismatch")
    if manifest.get("complete") is not True or manifest.get("source_side") != source_side:
        errors.append("recovery is incomplete or side-mismatched")
    implementation = manifest.get("implementation", {})
    for path in (RECOVERY, RECOVERY_AUDIT, STATIC_ENGINE):
        if implementation.get(str(path)) != sha256_file(path):
            errors.append(f"recovery implementation mismatch: {path.name}")
    contracts = manifest.get("contracts", {})
    for path in (PIPELINE_CONTRACT, PAPER_CONTRACT, SOURCE_SEMANTICS):
        if contracts.get(str(path)) != sha256_file(path):
            errors.append(f"recovery contract mismatch: {path.name}")
    baseline_record = manifest.get("inputs", {}).get("baseline_partition_manifest", {})
    expected_baseline = baseline_proof["manifest"]
    if (
        not same_path(baseline_record.get("path"), Path(expected_baseline["path"]))
        or clean(baseline_record.get("sha256")) != expected_baseline["sha256"]
    ):
        errors.append("recovery baseline partition binding differs")
    expected_requests = {path.resolve(): sha256_file(path.resolve()) for path in request_paths}
    try:
        declared_requests = record_set(
            manifest.get("inputs", {}).get("request_shards", []), "recovery request shard",
        )
        if {path: clean(record.get("sha256")) for path, record in declared_requests.items()} != expected_requests:
            errors.append("recovery request shard set differs")
        declared_baseline = record_set(
            manifest.get("inputs", {}).get("baseline_metric_shards", []),
            "recovery baseline metric shard",
        )
        expected_baseline_set = {
            Path(record["path"]).resolve(): clean(record.get("sha256"))
            for record in baseline_proof["baseline_metric_shards"]
        }
        if {path: clean(record.get("sha256")) for path, record in declared_baseline.items()} != expected_baseline_set:
            errors.append("recovery baseline metric shard set differs")
        declared_overlay = record_set(
            manifest.get("outputs", {}).get("overlay_metric_shards", []),
            "recovery overlay metric shard",
        )
        expected_overlay = {
            path.resolve(): sha256_file(path.resolve()) for path in selected_metric_paths
        }
        if {path: clean(record.get("sha256")) for path, record in declared_overlay.items()} != expected_overlay:
            errors.append("selected metric shards differ from recovery overlay")
    except SourceProvenanceError as exc:
        errors.append(str(exc))
        declared_overlay = {}
    invariants = manifest.get("invariants", {})
    required_invariants = {
        "baseline_metric_files_unchanged": True,
        "overlay_key_set_equals_baseline_key_set": True,
        "overlay_row_count_equals_baseline_row_count": True,
        "derived_outputs_are_python_only": True,
        "derived_rows_had_no_other_baseline_exact_candidate": True,
        "at_most_one_derived_exact_candidate_per_canonical_row": True,
        "source_locator_and_sha256_bound": True,
        "exact_name_scope_and_unique_entity_bound": True,
        "candidate_rank_or_order_used": False,
        "java_cpp_recovery_attempted": False,
    }
    for name, expected in required_invariants.items():
        if invariants.get(name) is not expected:
            errors.append(f"recovery invariant {name} differs")
    if errors:
        raise SourceProvenanceError("; ".join(errors[:30]))
    return {
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "overlay_metric_shards": [
            {"path": str(path), "sha256": clean(record.get("sha256")),
             "rows": record.get("rows")}
            for path, record in sorted(declared_overlay.items(), key=lambda item: str(item[0]))
        ],
    }


def validate_selection_inputs(
    *, source_side: str, request_paths: Sequence[Path], metric_paths: Sequence[Path],
    baseline_partition_manifest: Path, recovery_manifest: Path | None,
) -> dict[str, Any]:
    baseline = validate_static_partition_chain(
        baseline_partition_manifest, source_side=source_side,
        request_paths=request_paths,
    )
    if recovery_manifest is not None:
        recovery = validate_recovery_chain(
            recovery_manifest, source_side=source_side, request_paths=request_paths,
            baseline_proof=baseline, selected_metric_paths=metric_paths,
        )
        mode = "strict_python_recovery_overlay"
    else:
        expected = {
            Path(record["path"]).resolve(): clean(record.get("sha256"))
            for record in baseline["baseline_metric_shards"]
        }
        observed = {path.resolve(): sha256_file(path.resolve()) for path in metric_paths}
        if observed != expected:
            raise SourceProvenanceError("selected metrics differ from complete baseline shards")
        recovery = None
        mode = "complete_custom_static_baseline"
    return {
        "verified": True,
        "source_side": source_side,
        "metric_input_mode": mode,
        "released_numeric_metrics_used": False,
        "understand_used": False,
        "baseline": baseline,
        "recovery": recovery,
        "reviewed_implementations": {
            str(STATIC_ENGINE): sha256_file(STATIC_ENGINE),
            str(RUNNER): sha256_file(RUNNER),
            str(SELECTOR): sha256_file(SELECTOR),
            **({
                str(RECOVERY): sha256_file(RECOVERY),
                str(RECOVERY_AUDIT): sha256_file(RECOVERY_AUDIT),
            } if recovery is not None else {}),
        },
        "reviewed_contracts": {
            str(PAPER_CONTRACT): sha256_file(PAPER_CONTRACT),
            str(SOURCE_SEMANTICS): sha256_file(SOURCE_SEMANTICS),
            str(PIPELINE_CONTRACT): sha256_file(PIPELINE_CONTRACT),
        },
        "proof": (
            "Current reviewed custom parser engine plus complete full-pass launcher and all "
            "worker/request/output hashes were verified. Recovery, when present, is bound "
            "to that baseline and changes only strict derived Python matches. Therefore no "
            "released numeric metric or SciTools Understand value is in this source artifact."
        ),
    }


def validate_selector_manifest_chain(
    manifest_path: Path, *, source_side: str,
    expected_baseline_manifest: Path | None = None,
    expected_recovery_manifest: Path | None = None,
) -> dict[str, Any]:
    """Independently replay a selector manifest's complete custom-source chain."""
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if manifest.get("engine") != "select_metric_candidates":
        errors.append("canonical source manifest engine mismatch")
    if manifest.get("complete") is not True or manifest.get("source_side") != source_side:
        errors.append("canonical source manifest incomplete or side-mismatched")
    implementation = manifest.get("implementation", {})
    if implementation.get("path") != str(SELECTOR):
        errors.append("selector implementation path mismatch")
    if implementation.get("sha256") != sha256_file(SELECTOR):
        errors.append("selector implementation hash mismatch")
    inputs = manifest.get("inputs", {})
    try:
        requests = list(record_set(inputs.get("requests", []), "selector request shard"))
        metrics = list(record_set(inputs.get("metrics", []), "selector metric shard"))
    except SourceProvenanceError as exc:
        errors.append(str(exc))
        requests, metrics = [], []
    provenance = manifest.get("source_metric_provenance")
    if not isinstance(provenance, Mapping) or provenance.get("verified") is not True:
        errors.append("selector source provenance is not verified")
        provenance = {}
    if provenance.get("released_numeric_metrics_used") is not False:
        errors.append("released numeric exclusion is not proven")
    if provenance.get("understand_used") is not False:
        errors.append("Understand exclusion is not proven")
    baseline_record = provenance.get("baseline", {}).get("manifest", {})
    recovery_record = provenance.get("recovery", {}).get("manifest", {}) if provenance.get("recovery") else None
    if expected_baseline_manifest is not None and not same_path(
        baseline_record.get("path"), expected_baseline_manifest,
    ):
        errors.append("selector baseline manifest path differs from assembly contract")
    if expected_recovery_manifest is not None:
        if not isinstance(recovery_record, Mapping) or not same_path(
            recovery_record.get("path"), expected_recovery_manifest,
        ):
            errors.append("selector recovery manifest path differs from assembly contract")
    if errors:
        raise SourceProvenanceError("; ".join(errors[:30]))
    baseline_path = checked_file(baseline_record, "selector baseline manifest")
    recovery_path = (
        checked_file(recovery_record, "selector recovery manifest")
        if isinstance(recovery_record, Mapping) else None
    )
    replayed = validate_selection_inputs(
        source_side=source_side, request_paths=requests, metric_paths=metrics,
        baseline_partition_manifest=baseline_path, recovery_manifest=recovery_path,
    )
    if replayed.get("metric_input_mode") != provenance.get("metric_input_mode"):
        raise SourceProvenanceError("selector metric input mode differs after provenance replay")
    if replayed.get("reviewed_implementations") != provenance.get("reviewed_implementations"):
        raise SourceProvenanceError("selector reviewed implementation hashes differ after replay")
    if replayed.get("reviewed_contracts") != provenance.get("reviewed_contracts"):
        raise SourceProvenanceError("selector reviewed contract hashes differ after replay")
    return replayed
