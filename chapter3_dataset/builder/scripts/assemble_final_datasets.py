#!/usr/bin/env python3
"""Validate and assemble the authoritative full-population metric datasets.

The command is deliberately fail-closed.  It consumes only the custom metric
artifacts named in ``config/final_dataset_assembly.yaml``; released numeric
columns are never read.  ``preflight`` is read-only except for its JSON report,
and ``assemble`` refuses to publish any dataset until every upstream artifact,
manifest, schema, cardinality, and join-key check passes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from source_metric_provenance import (
    SourceProvenanceError,
    validate_selector_manifest_chain,
)
from canonical_source_binding import (
    BINDING_PAYLOAD_FIELDS, ELIGIBLE_STATUS, validate_binding,
)
from finalize_issue_lifecycle_provenance import (
    CONTRACT_VALIDATION_POLICY as ISSUE_CONTRACT_VALIDATION_POLICY,
    EXPECTED_METRICS as EXPECTED_ISSUE_METRICS,
    current_issue_contract_binding,
)
from validate_project_metric_shards import validate_row as validate_project_row
from process_metrics import (
    DEFAULT_METRIC_CONTRACT as PROCESS_METRIC_CONTRACT,
    DEFAULT_SEMANTICS as PROCESS_SEMANTICS,
    ENTITY_LINEAGE_POLICY as PROCESS_ENTITY_LINEAGE_POLICY,
    EXTRACTOR_ID as PROCESS_EXTRACTOR_ID,
    EXTRACTOR_VERSION as PROCESS_EXTRACTOR_VERSION,
    FILE_RENAME_POLICY as PROCESS_FILE_RENAME_POLICY,
    HISTORY_SCOPE_POLICY as PROCESS_HISTORY_SCOPE_POLICY,
    MERGE_POLICY as PROCESS_MERGE_POLICY,
    PROCESS_METRICS,
    SCRIPT as PROCESS_ENGINE,
    SOURCE_BYTES_POLICY as PROCESS_SOURCE_BYTES_POLICY,
    TMS_POLICY as PROCESS_TMS_POLICY,
)


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_CONFIG = EXPERIMENT / "config/final_dataset_assembly.yaml"
ASSEMBLER_VERSION = "2.1.0"

LEDGER_COLUMNS = {
    "row_id", "source_corpus", "source_artifact_sha256", "source_row_number",
    "language", "population_role", "cohort_role", "residuality", "label_status",
    "label_evidence", "included_in_extractable_universe", "repo_url", "repo_slug",
    "project", "fixing_commit_sha", "faulty_revision", "faulty_revision_kind",
    "identity_enrichment_status", "path", "function_name", "class_name",
    "faulty_code_sha256", "fixed_code_sha256", "issue_url", "native_index",
    "released_split", "released_dataset_origin", "source_classification", "source_label",
}
ROW_MAP_COLUMNS = {
    "row_id", "observation_id", "canonical_row_id", "row_count", "residuality",
    "label_status", "included_in_labelled_analysis", "duplicate_rank",
}
OBSERVATION_COLUMNS = {
    "observation_id", "language", "canonical_row_id", "row_count", "residuality",
    "label_status", "included_in_labelled_analysis", "source_corpora_json",
    "label_values_json",
}
PREDICTOR_COLUMNS = {
    "predictor_row_id", "predictor_native_index", "released_split", "residuality",
    "membership_status", "link_rule", "selected_population_row_id",
}
PREDICTOR_CANDIDATE_COLUMNS = {
    "predictor_row_id", "candidate_population_row_id", "candidate_observation_id",
    "candidate_rank",
}
SOURCE_PROVENANCE_COLUMNS = {
    "row_id", "source_side", "selection_status", "selected_extraction_request_id",
    "metric_status_map", "source_input_locator", "source_sha256", "source_size_bytes",
    "language", "source_scope", "source_retrieval_status", "product_extractor_version",
    "parser_status", "entity_match_status", "family_status_map", "diagnostics",
    "entity_match_evidence",
    "matched_entity_qualified_name", "matched_entity_start_line", "matched_entity_end_line",
    "matched_entity_start_byte", "matched_entity_end_byte",
    "matched_entity_source_sha256", "matched_enclosing_class_qualified_name",
}
PROJECT_PROVENANCE_COLUMNS = {
    "row_id", "source_side", "extraction_request_id", "project_metric_status_map",
    "project_index_status", "project_index_engine_version", "project_index_diagnostics",
    "requested_revision", "resolved_revision", "repo_slug", "matched_entity_path",
    "language", "entity_match_status", "matched_entity_qualified_name",
    "matched_enclosing_class_qualified_name", "matched_entity_blob_sha",
    "matched_entity_start_line", "matched_entity_end_line", "matched_entity_start_byte",
    "matched_entity_end_byte", "matched_entity_source_sha256", "source_input_locator",
    "source_git_blob_sha", "source_sha256", "source_size_bytes",
    "canonical_source_binding_sha256",
    "canonical_source_selected_extraction_request_id",
    "canonical_project_eligibility_status", "canonical_binding_match_status",
    "canonical_source_requested_path", "canonical_source_requested_revision",
    "canonical_source_retrieved_resolved_path",
    "canonical_source_retrieved_resolved_revision",
    "canonical_source_retrieved_blob_oid", "canonical_source_sha256",
    "canonical_source_size_bytes", "canonical_matched_entity_start_line",
    "canonical_matched_entity_end_line", "canonical_matched_entity_start_byte",
    "canonical_matched_entity_end_byte",
    "canonical_matched_entity_source_sha256",
}
PROCESS_PROVENANCE_COLUMNS = {
    "row_id", "process_status", "process_status_detail", "process_extractor_id",
    "process_extractor_version", "process_semantics_sha256",
    "process_observation_commit", "process_observation_time_utc",
    "process_first_touch_commit", "process_first_touch_time_utc",
    "process_last_touch_commit", "process_last_touch_time_utc",
    "process_entity_match_method", "process_entity_qualified_name",
    "process_path_at_observation", "process_faulty_revision_kind",
    "process_metric_status_map",
    "process_entity_map_sha256", "process_history_mode",
    "process_history_scope_policy", "process_merge_policy",
    "process_entity_lineage_policy", "process_file_rename_policy",
    "process_source_bytes_policy", "process_tms_policy",
    "process_bug_classifier_version",
    "process_checkpoint_group_id", "process_extractor_script_sha256",
    "process_metric_contract_sha256",
    "process_avg_code_churn_per_author_released",
    "process_avg_code_churn_per_author_released_status",
}
ENTROPY_COLUMNS = {
    "row_id", "language", "repo_slug", "entropy_fold", "entropy",
    "entropy_fixed", "entropy_repair_delta", "entropy_status",
    "entropy_fixed_status", "entropy_model_id",
    "entropy_faulty_entity_sha256", "entropy_fixed_entity_sha256",
}
ISSUE_COLUMNS = {
    "row_id", "issue_time_to_close_days", "issue_users_to_close",
    "issue_avg_developer_experience", "issue_time_to_close_status",
    "issue_users_to_close_status", "issue_avg_developer_experience_status",
    "issue_metric_status_map", "issue_snapshot_manifest", "issue_link_status",
    "issue_number",
}
ISSUE_URL_SOURCE_COLUMNS = {
    "issue_url_canonical", "issue_url_canonical_x", "issue_url_canonical_y",
}


class AssemblyError(RuntimeError):
    """A completion-gate or assembly invariant failed."""


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def entropy_identity_hash(value: Any) -> str:
    """Reproduce entropy_metrics_exact_sources.canonical_hash exactly."""

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        table = pa.Table.from_pandas(frame, preserve_index=False)
        pq.write_table(table, temporary, compression="zstd", use_dictionary=True)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        frame.to_csv(temporary, index=False)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_preflight_artifacts(
    report: Mapping[str, Any], report_path: Path, manifest_path: Path,
) -> None:
    atomic_text(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    policy = report.get("policy", {})
    source_provenance = policy.get("reviewed_custom_source_provenance_verified") is True
    end_to_end_provenance = policy.get(
        "end_to_end_custom_metric_provenance_verified"
    ) is True
    manifest = {
        "stage": "final_dataset_assembly_preflight_manifest",
        "preflight_complete": True,
        "ready_to_assemble": bool(report["ready_to_assemble"]),
        "created_at_utc": utcnow(),
        "generated_by": str(SCRIPT),
        "generated_by_sha256": sha256_file(SCRIPT),
        "report": {
            "path": str(report_path), "sha256": sha256_file(report_path),
            "failed_or_missing_count": int(report["failed_or_missing_count"]),
            "blocked_artifact_count": int(report["blocked_artifact_count"]),
        },
        "configuration_sha256": report["configuration_sha256"],
        "metric_contract_sha256": report["metric_contract_sha256"],
        "pipeline_contract_sha256": report["pipeline_contract_sha256"],
        "invariants": {
            "extractors_launched": False,
            "final_datasets_written": False,
            "reviewed_custom_source_provenance_verified": source_provenance,
            "end_to_end_custom_metric_provenance_verified": end_to_end_provenance,
            "released_numeric_metrics_read": (
                False if policy.get("released_numeric_metrics_used") is False else None
            ),
            "understand_used": (
                False if policy.get("understand_used") is False else None
            ),
        },
    }
    atomic_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AssemblyError(f"YAML document is not a mapping: {path}")
    return payload


def resolve_path(root: Path, value: str | Path) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def load_configuration(path: Path) -> tuple[dict[str, Any], Path, dict[str, Any], dict[str, Any]]:
    config = load_yaml(path)
    if int(config.get("schema_version", 0)) != 1:
        raise AssemblyError("unsupported final dataset assembly schema")
    configured_root = config.get("experiment_root")
    root = resolve_path(path.parent, configured_root).resolve() if configured_root else path.parent.parent.resolve()
    contracts = config.get("contracts", {})
    union_path = resolve_path(root, contracts["metric_union"])
    pipeline_path = resolve_path(root, contracts["metric_pipeline"])
    return config, root, load_yaml(union_path), load_yaml(pipeline_path)


def metric_inventory(contract: Mapping[str, Any]) -> dict[str, Any]:
    metrics = list(contract.get("metrics", []))
    ids = [str(metric["id"]) for metric in metrics]
    if len(ids) != len(set(ids)):
        raise AssemblyError("paper metric contract contains duplicate metric IDs")
    source = [
        str(metric["id"]) for metric in metrics
        if metric.get("level") in {"function", "file", "class"}
        and metric.get("family") != "statistical"
    ]
    process = [str(metric["id"]) for metric in metrics if str(metric["id"]).startswith("process_")]
    issue = [str(metric["id"]) for metric in metrics if str(metric["id"]).startswith("issue_")]
    entropy = [str(metric["id"]) for metric in metrics if str(metric["id"]) == "entropy"]
    expected = set(source) | set(process) | set(issue) | set(entropy)
    if expected != set(ids):
        raise AssemblyError(f"unclassified metric IDs: {sorted(set(ids) - expected)}")
    repair = [str(item) for item in contract.get("repair_protocol", {}).get("base_metric_ids", [])]
    if not set(repair) <= set(source):
        raise AssemblyError("repair protocol refers to a non-source metric")
    by_id = {str(metric["id"]): dict(metric) for metric in metrics}
    return {
        "all": ids, "source": source, "process": process, "issue": issue,
        "entropy": entropy, "repair": repair, "by_id": by_id,
    }


def project_metrics(pipeline: Mapping[str, Any]) -> list[str]:
    values = pipeline.get("project_metric_overrides", {}).get("required_metrics", [])
    result = [str(item) for item in values]
    if len(result) != 7 or len(set(result)) != 7:
        raise AssemblyError("project pipeline contract must freeze exactly seven unique metrics")
    return result


def artifact_paths(config: Mapping[str, Any], root: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, raw in config.get("inputs", {}).items():
        spec = dict(raw)
        spec["path"] = resolve_path(root, spec["path"])
        if spec.get("manifest"):
            spec["manifest"] = resolve_path(root, spec["manifest"])
        result[str(name)] = spec
    return result


def output_paths(config: Mapping[str, Any], root: Path) -> dict[str, Path]:
    return {str(name): resolve_path(root, value) for name, value in config.get("outputs", {}).items()}


def required_columns(role: str, inventory: Mapping[str, Any], project: Sequence[str]) -> set[str]:
    if role == "ledger":
        return LEDGER_COLUMNS
    if role == "row_observation_map":
        return ROW_MAP_COLUMNS
    if role == "observations":
        return OBSERVATION_COLUMNS
    if role == "predictor_membership":
        return PREDICTOR_COLUMNS
    if role == "predictor_candidates":
        return PREDICTOR_CANDIDATE_COLUMNS
    if role in {"source_faulty", "source_fixed"}:
        return SOURCE_PROVENANCE_COLUMNS | set(inventory["source"])
    if role in {"project_faulty", "project_fixed"}:
        return PROJECT_PROVENANCE_COLUMNS | set(project)
    if role in {"project_requests_faulty", "project_requests_fixed"}:
        return {
            "row_id", "source_side", "extraction_request_id",
            *BINDING_PAYLOAD_FIELDS, "canonical_source_binding_sha256",
        }
    if role == "process":
        return PROCESS_PROVENANCE_COLUMNS | set(inventory["process"])
    if role == "entropy":
        return ENTROPY_COLUMNS
    if role == "issue":
        return ISSUE_COLUMNS
    raise AssemblyError(f"unknown input artifact role: {role}")


def iter_dicts(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from iter_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_dicts(child)


def declared_path_matches(declared: Any, target: Path, root: Path) -> bool:
    text = clean(declared)
    if not text:
        return False
    candidate = Path(text)
    possibilities = [candidate] if candidate.is_absolute() else [Path.cwd() / candidate, root / candidate]
    for possibility in possibilities:
        try:
            if possibility.resolve() == target.resolve():
                return True
        except OSError:
            continue
    normalized = text.replace("\\", "/").lstrip("./")
    return target.resolve().as_posix().endswith("/" + normalized)


def manifest_artifact_descriptor(manifest: Mapping[str, Any], target: Path, root: Path) -> dict[str, Any] | None:
    for mapping in iter_dicts(manifest):
        if "path" in mapping and declared_path_matches(mapping.get("path"), target, root):
            return mapping
        for key in ("output_parquet", "row_output", "output"):
            if key in mapping and declared_path_matches(mapping.get(key), target, root):
                return mapping
    return None


def entropy_provenance_errors(
    manifest: Mapping[str, Any], *, config: Mapping[str, Any], root: Path,
    pipeline: Mapping[str, Any], specs: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Reject interim ledger-snippet entropy and stale source selections.

    The final naturalness models are trained and scored from the exact byte
    spans selected by the source-metric pipeline.  A row-complete Parquet is
    therefore insufficient: its manifest must bind both canonical selections,
    the pre-existing fold assignment, and the frozen normalization/model
    protocol by path and digest.
    """
    errors: list[str] = []
    if manifest.get("engine") != "entropy_metrics_exact_sources":
        errors.append("engine is not entropy_metrics_exact_sources")
    if manifest.get("stage") != "canonical_exact_entity_entropy":
        errors.append("stage is not canonical_exact_entity_entropy")
    if manifest.get("candidate_run") is not False:
        errors.append("canonical entropy manifest is a candidate/partial run")
    if manifest.get("prepared_only") is not False:
        errors.append("canonical entropy manifest is preparation-only")
    selected_languages = manifest.get("selected_languages")
    if (
        not isinstance(selected_languages, list)
        or len(selected_languages) != 3
        or set(selected_languages) != {"cpp", "java", "python"}
    ):
        errors.append("canonical entropy selected-language inventory differs")
    if manifest.get("entity_source_policy") != "canonical_exact_matched_byte_spans_only":
        errors.append("exact canonical entity source policy is absent")
    if manifest.get("training_source_policy") != "exact_fixed_entities_outside_heldout_fold":
        errors.append("exact fixed-entity training policy is absent")

    entropy_invariant_expectations = {
        "ledger_snippet_artifact_read": False,
        "interim_snippet_models_read": False,
        "fold_assignments_recomputed": False,
        "exact_entity_sources_null_when_unverifiable": True,
        "new_models_trained_from_exact_fixed_entities": True,
        "all_scores_use_heldout_repository_fold_model": True,
        "all_output_rows_follow_frozen_fold_assignment": True,
        "numeric_missing_values_zero_filled": False,
        "released_numeric_metrics_read": False,
        "released_numeric_metrics_used": False,
        "understand_used": False,
    }
    entropy_invariants = manifest.get("invariants")
    if not isinstance(entropy_invariants, Mapping):
        errors.append("exact entropy invariants are absent")
        entropy_invariants = {}
    for name, expected in entropy_invariant_expectations.items():
        if entropy_invariants.get(name) is not expected:
            errors.append(f"exact entropy invariant {name} differs")

    success = clean(pipeline.get("selection", {}).get("canonical_success_status"))
    bindings = manifest.get("canonical_source_inputs")
    if not isinstance(bindings, Mapping):
        errors.append("canonical_source_inputs is absent")
        bindings = {}
    for side in ("faulty", "fixed"):
        record = bindings.get(side)
        if not isinstance(record, Mapping):
            errors.append(f"canonical_source_inputs.{side} is absent")
            continue
        source_spec = specs[f"source_{side}"]
        source_path = Path(source_spec["path"])
        source_manifest = Path(source_spec["manifest"])
        if not declared_path_matches(record.get("path"), source_path, root):
            errors.append(f"canonical {side} source path differs")
        elif not source_path.is_file():
            errors.append(f"canonical {side} source file is absent")
        elif clean(record.get("sha256")) != sha256_file(source_path):
            errors.append(f"canonical {side} source hash differs")
        if not declared_path_matches(record.get("manifest_path"), source_manifest, root):
            errors.append(f"canonical {side} source manifest path differs")
        elif not source_manifest.is_file():
            errors.append(f"canonical {side} source manifest is absent")
        elif clean(record.get("manifest_sha256")) != sha256_file(source_manifest):
            errors.append(f"canonical {side} source manifest hash differs")
        if clean(record.get("canonical_success_status")) != success:
            errors.append(f"canonical {side} success status differs")

    entropy_spec = specs["entropy"]
    assignment_value = entropy_spec.get("fold_assignments")
    assignment_expected_hash = clean(entropy_spec.get("fold_assignments_sha256"))
    assignment_record = manifest.get("fold_assignment_input")
    assignment_path: Path | None = None
    if not assignment_value or not assignment_expected_hash:
        errors.append("assembly config does not freeze entropy fold assignments")
    elif not isinstance(assignment_record, Mapping):
        errors.append("fold_assignment_input is absent")
    else:
        assignment_path = resolve_path(root, assignment_value)
        if not assignment_path.is_file():
            errors.append("frozen fold assignment file is absent")
        elif sha256_file(assignment_path) != assignment_expected_hash:
            errors.append("frozen fold assignment changed from assembly config")
        if not declared_path_matches(assignment_record.get("path"), assignment_path, root):
            errors.append("entropy fold assignment path differs")
        elif clean(assignment_record.get("sha256")) != assignment_expected_hash:
            errors.append("entropy fold assignment hash differs")

    semantics_value = config.get("contracts", {}).get("entropy_semantics")
    semantics_protocol: Mapping[str, Any] = {}
    protocol_record = manifest.get("protocol")
    if not semantics_value:
        errors.append("assembly config does not declare entropy semantics")
    elif not isinstance(protocol_record, Mapping):
        errors.append("entropy protocol binding is absent")
    else:
        semantics_path = resolve_path(root, semantics_value)
        if not semantics_path.is_file():
            errors.append("entropy semantics file is absent")
        else:
            semantics_document = load_yaml(semantics_path)
            candidate_protocol = semantics_document.get("protocol")
            if isinstance(candidate_protocol, Mapping):
                semantics_protocol = candidate_protocol
            else:
                errors.append("entropy semantics protocol is absent")
            expected_hash = sha256_file(semantics_path)
            if not declared_path_matches(protocol_record.get("path"), semantics_path, root):
                errors.append("entropy protocol path differs")
            elif clean(protocol_record.get("sha256")) != expected_hash:
                errors.append("entropy protocol hash differs")

    parameters = manifest.get("parameters")
    if not isinstance(parameters, Mapping):
        errors.append("exact entropy parameters are absent")
        parameters = {}
    for name in (
        "folds", "seed", "order", "percentile", "split_unit",
        "model_partition", "training_side",
    ):
        if name in semantics_protocol and parameters.get(name) != semantics_protocol.get(name):
            errors.append(f"exact entropy parameter {name} differs from semantics")
    if not clean(parameters.get("memory")):
        errors.append("exact entropy KenLM memory parameter is absent")
    runtime_info = manifest.get("runtime")
    if not isinstance(runtime_info, Mapping):
        errors.append("exact entropy runtime provenance is absent")
        runtime_info = {}
    normalization_runtime = manifest.get("normalization_runtime")
    if not isinstance(normalization_runtime, Mapping):
        errors.append("exact entropy normalization runtime provenance is absent")
        normalization_runtime = {}

    pipeline_record = manifest.get("pipeline_contract")
    pipeline_path = resolve_path(root, config["contracts"]["metric_pipeline"])
    if not isinstance(pipeline_record, Mapping):
        errors.append("entropy pipeline contract binding is absent")
    elif not declared_path_matches(pipeline_record.get("path"), pipeline_path, root):
        errors.append("entropy pipeline contract path differs")
    elif clean(pipeline_record.get("sha256")) != sha256_file(pipeline_path):
        errors.append("entropy pipeline contract hash differs")

    implementation = manifest.get("implementation")
    expected_implementation_value = pipeline.get("exact_entity_entropy", {}).get(
        "implementation"
    )
    if not isinstance(implementation, Mapping):
        errors.append("exact entropy implementation bindings are absent")
    elif not expected_implementation_value:
        errors.append("pipeline contract does not name exact entropy implementation")
    else:
        expected_script = resolve_path(root, expected_implementation_value)
        # External fixture/config roots may reference the production pipeline
        # contract by absolute path. In that case, resolve its internal paths
        # against the contract's experiment directory, exactly as production's
        # own root would.
        if not expected_script.is_file():
            contract_relative = (
                pipeline_path.parent.parent / Path(expected_implementation_value)
            ).resolve()
            if contract_relative.is_file():
                expected_script = contract_relative
        matching = [
            (Path(str(path)), clean(digest))
            for path, digest in implementation.items()
            if declared_path_matches(path, expected_script, root)
        ]
        if not matching:
            errors.append("exact entropy implementation is not hash-bound")
        elif not expected_script.is_file() or matching[0][1] != sha256_file(expected_script):
            errors.append("exact entropy implementation hash differs")
        for path_value, digest in implementation.items():
            path = Path(str(path_value))
            candidates = [path] if path.is_absolute() else [root / path, Path.cwd() / path]
            present = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
            if present is None or clean(digest) != sha256_file(present):
                errors.append(f"entropy implementation dependency changed: {path_value}")

    implementation_binding = dict(implementation) if isinstance(implementation, Mapping) else {}
    source_identity_binding = dict(bindings) if isinstance(bindings, Mapping) else {}
    fold_identity_binding = (
        dict(assignment_record) if isinstance(assignment_record, Mapping) else {}
    )
    protocol_identity_binding = (
        dict(protocol_record) if isinstance(protocol_record, Mapping) else {}
    )
    identity_assignments: pd.DataFrame | None = None
    if assignment_path is not None and assignment_path.is_file():
        try:
            identity_assignments = pd.read_parquet(
                assignment_path,
                columns=["row_id", "language", "repo_slug", "entropy_fold"],
            )
            identity_assignments["row_id"] = identity_assignments["row_id"].astype(str)
            identity_assignments["language"] = (
                identity_assignments["language"].astype(str).str.lower()
            )
            if identity_assignments["row_id"].duplicated().any():
                errors.append("frozen entropy fold assignment duplicates row_id")
        except Exception as exc:
            errors.append(f"frozen entropy fold assignment cannot support identity replay: {exc!r}")
            identity_assignments = None

    # Recompute the preparation identity from the exact inputs instead of
    # accepting an opaque digest copied into the prepared and fold manifests.
    prepared_sha_by_language: dict[str, str] = {}
    preparation_identity_by_language: dict[str, str] = {}
    prepared_records = manifest.get("prepared_exact_entities")
    if not isinstance(prepared_records, Mapping):
        errors.append("prepared exact-entity inventory is absent")
        prepared_records = {}
    elif set(prepared_records) != {"cpp", "java", "python"}:
        errors.append("prepared exact-entity language inventory differs")
    for language in ("cpp", "java", "python"):
        record = prepared_records.get(language)
        if not isinstance(record, Mapping):
            errors.append(f"prepared exact-entity record is absent: {language}")
            continue
        prepared_path = resolve_path(root, clean(record.get("path")))
        prepared_manifest_path = resolve_path(root, clean(record.get("manifest_path")))
        if not prepared_path.is_file():
            errors.append(f"prepared exact-entity file is absent: {language}")
            continue
        prepared_sha = sha256_file(prepared_path)
        if clean(record.get("sha256")) != prepared_sha:
            errors.append(f"prepared exact-entity hash differs: {language}")
            continue
        if not prepared_manifest_path.is_file():
            errors.append(f"prepared exact-entity manifest is absent: {language}")
            continue
        if clean(record.get("manifest_sha256")) != sha256_file(prepared_manifest_path):
            errors.append(f"prepared exact-entity manifest hash differs: {language}")
            continue
        try:
            prepared_manifest = json.loads(
                prepared_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"prepared exact-entity manifest cannot be read: {language}: {exc!r}")
            continue
        expected_preparation_identity = entropy_identity_hash({
            "engine": "entropy_metrics_exact_sources",
            "language": language,
            "canonical_sources": source_identity_binding,
            "fold_assignment": fold_identity_binding,
            "protocol": protocol_identity_binding,
            "canonical_success_status": success,
            "normalization_runtime": normalization_runtime,
            "implementation": implementation_binding,
        })
        observed_identity = clean(record.get("preparation_identity"))
        prepared_output = prepared_manifest.get("output", {})
        if (
            prepared_manifest.get("complete") is not True
            or prepared_manifest.get("stage") != "exact_entity_source_preparation"
            or clean(prepared_manifest.get("language")) != language
            or clean(prepared_manifest.get("preparation_identity")) != observed_identity
            or observed_identity != expected_preparation_identity
            or not isinstance(prepared_output, Mapping)
            or not declared_path_matches(prepared_output.get("path"), prepared_path, root)
            or clean(prepared_output.get("sha256")) != prepared_sha
            or prepared_manifest.get("implementation") != implementation_binding
            or prepared_manifest.get("normalization_runtime") != normalization_runtime
        ):
            errors.append(f"prepared exact-entity identity chain differs: {language}")
            continue
        try:
            prepared_frame = pd.read_parquet(
                prepared_path, columns=["row_id", "language", "repo_slug", "fold"],
            )
            prepared_frame["row_id"] = prepared_frame["row_id"].astype(str)
            prepared_frame["language"] = prepared_frame["language"].astype(str).str.lower()
        except Exception as exc:
            errors.append(f"prepared exact-entity rows cannot be read: {language}: {exc!r}")
            continue
        if prepared_frame["row_id"].duplicated().any():
            errors.append(f"prepared exact-entity rows duplicate row_id: {language}")
            continue
        if identity_assignments is not None:
            expected_part = identity_assignments[
                identity_assignments["language"].eq(language)
            ].sort_values("row_id", kind="stable")
            prepared_ordered = prepared_frame.reset_index(drop=True)
            if prepared_ordered["row_id"].tolist() != expected_part["row_id"].tolist():
                errors.append(f"prepared exact-entity row/order binding differs: {language}")
                continue
            expected_by_id = expected_part.set_index("row_id")
            prepared_by_id = prepared_ordered.set_index("row_id")
            if (
                not prepared_by_id["language"].eq(language).all()
                or prepared_by_id["repo_slug"].fillna("").astype(str).ne(
                    expected_by_id["repo_slug"].fillna("").astype(str)
                ).any()
                or pd.to_numeric(prepared_by_id["fold"], errors="coerce").ne(
                    pd.to_numeric(expected_by_id["entropy_fold"], errors="coerce")
                ).any()
            ):
                errors.append(f"prepared exact-entity fold/repository binding differs: {language}")
                continue
        try:
            declared_prepared_rows = int(record.get("rows", -1))
        except (TypeError, ValueError):
            declared_prepared_rows = -1
        if declared_prepared_rows != len(prepared_frame):
            errors.append(f"prepared exact-entity row count differs: {language}")
            continue
        prepared_sha_by_language[language] = prepared_sha
        preparation_identity_by_language[language] = expected_preparation_identity

    # Every expected language/fold model must remain present and transitively
    # bound through its own completed manifest. This prevents a structurally
    # plausible final manifest from silently pointing at an old snippet model.
    folds = 0
    if semantics_value:
        semantics_path = resolve_path(root, semantics_value)
        if semantics_path.is_file():
            folds = int(load_yaml(semantics_path).get("protocol", {}).get("folds", 0))
    expected_model_keys = {
        (language, fold) for language in ("cpp", "java", "python")
        for fold in range(folds)
    }
    observed_model_keys: set[tuple[str, int]] = set()
    model_identity_by_key: dict[tuple[str, int], str] = {}
    model_records = manifest.get("fold_models")
    if not isinstance(model_records, list):
        errors.append("exact entropy fold model inventory is absent")
        model_records = []
    for record in model_records:
        if not isinstance(record, Mapping):
            errors.append("exact entropy fold model record is malformed")
            continue
        try:
            key = (clean(record.get("language")), int(record.get("fold")))
        except (TypeError, ValueError):
            errors.append("exact entropy fold model key is malformed")
            continue
        if key in observed_model_keys:
            errors.append(f"duplicate exact entropy fold model: {key}")
        observed_model_keys.add(key)
        expected_test_ids: list[str] | None = None
        expected_fold_identity: str | None = None
        if (
            identity_assignments is not None
            and key[0] in preparation_identity_by_language
            and key[0] in prepared_sha_by_language
        ):
            expected_test_ids = identity_assignments.loc[
                identity_assignments["language"].eq(key[0])
                & pd.to_numeric(
                    identity_assignments["entropy_fold"], errors="coerce"
                ).eq(key[1]),
                "row_id",
            ].sort_values(kind="stable").astype(str).tolist()
            test_ids_sha256 = hashlib.sha256(
                ("\n".join(expected_test_ids) + "\n").encode("utf-8")
            ).hexdigest()
            expected_fold_identity = entropy_identity_hash({
                "preparation_identity": preparation_identity_by_language[key[0]],
                "prepared_sha256": prepared_sha_by_language[key[0]],
                "runtime": runtime_info,
                "language": key[0], "fold": key[1],
                "parameters": dict(parameters),
                "test_row_ids_sha256": test_ids_sha256,
                "implementation": implementation_binding,
            })
        fold_manifest_path = resolve_path(root, clean(record.get("manifest_path")))
        if not fold_manifest_path.is_file():
            errors.append(f"exact entropy fold manifest is absent: {key}")
            continue
        if clean(record.get("manifest_sha256")) != sha256_file(fold_manifest_path):
            errors.append(f"exact entropy fold manifest hash differs: {key}")
            continue
        fold_manifest = json.loads(fold_manifest_path.read_text(encoding="utf-8"))
        try:
            manifest_fold = int(fold_manifest.get("fold", -1))
        except (TypeError, ValueError):
            manifest_fold = -1
        observed_fold_identity = clean(record.get("fold_identity"))
        if (
            expected_fold_identity is None
            or fold_manifest.get("complete") is not True
            or fold_manifest.get("stage") != "exact_entity_entropy_fold"
            or clean(fold_manifest.get("fold_identity")) != observed_fold_identity
            or observed_fold_identity != expected_fold_identity
            or clean(fold_manifest.get("language")) != key[0]
            or manifest_fold != key[1]
            or clean(fold_manifest.get("preparation_identity"))
            != preparation_identity_by_language.get(key[0], "")
            or clean(fold_manifest.get("prepared_sha256"))
            != prepared_sha_by_language.get(key[0], "")
            or fold_manifest.get("parameters") != dict(parameters)
        ):
            errors.append(f"exact entropy fold manifest identity differs: {key}")
        else:
            model_identity_by_key[key] = expected_fold_identity

        fold_rows = fold_manifest.get("outputs", {}).get("rows", {})
        if not isinstance(fold_rows, Mapping):
            errors.append(f"exact entropy fold row binding is absent: {key}")
        else:
            fold_rows_path = resolve_path(root, clean(fold_rows.get("path")))
            if (
                not fold_rows_path.is_file()
                or clean(fold_rows.get("sha256")) != sha256_file(fold_rows_path)
            ):
                errors.append(f"exact entropy fold row file/hash differs: {key}")
            elif expected_test_ids is not None and expected_fold_identity is not None:
                try:
                    fold_output = pd.read_parquet(
                        fold_rows_path, columns=["row_id", "entropy_model_id"],
                    )
                    observed_ids = fold_output["row_id"].astype(str).tolist()
                    observed_identities = fold_output["entropy_model_id"].fillna("").astype(str)
                    if (
                        observed_ids != expected_test_ids
                        or not observed_identities.eq(expected_fold_identity).all()
                        or int(fold_rows.get("rows", -1)) != len(expected_test_ids)
                    ):
                        errors.append(f"exact entropy fold row/model identity differs: {key}")
                except Exception as exc:
                    errors.append(f"exact entropy fold rows cannot be replayed: {key}: {exc!r}")
        model = record.get("model")
        if not isinstance(model, Mapping):
            errors.append(f"exact entropy model binding is absent: {key}")
            continue
        model_path = resolve_path(root, clean(model.get("path")))
        if not model_path.is_file() or clean(model.get("sha256")) != sha256_file(model_path):
            errors.append(f"exact entropy model file/hash differs: {key}")
        fold_model = fold_manifest.get("outputs", {}).get("model", {})
        if (
            not declared_path_matches(fold_model.get("path"), model_path, root)
            or clean(fold_model.get("sha256")) != clean(model.get("sha256"))
        ):
            errors.append(f"exact entropy fold-to-model binding differs: {key}")
    if observed_model_keys != expected_model_keys:
        errors.append(
            "exact entropy fold model keys differ: missing="
            + repr(sorted(expected_model_keys - observed_model_keys)[:10])
            + ", extra=" + repr(sorted(observed_model_keys - expected_model_keys)[:10])
        )

    # The top-level artifact hash proves immutability only after publication;
    # it does not prove that its row-level fold/model/source identities agree
    # with the frozen inputs. Replay those relations here so a structurally
    # plausible manifest cannot silently score a row with another fold model
    # or claim exact bytes from another canonical entity.
    entropy_path = Path(entropy_spec["path"])
    required_output_columns = {
        "row_id", "language", "repo_slug", "entropy_fold", "entropy",
        "entropy_fixed", "entropy_repair_delta", "entropy_status",
        "entropy_fixed_status", "entropy_model_id",
        "entropy_faulty_entity_sha256", "entropy_fixed_entity_sha256",
    }
    if assignment_path is not None and assignment_path.is_file() and entropy_path.is_file():
        try:
            entropy_frame = pd.read_parquet(
                entropy_path, columns=sorted(required_output_columns),
            )
            assignments = pd.read_parquet(
                assignment_path,
                columns=["row_id", "language", "repo_slug", "entropy_fold"],
            )
        except Exception as exc:
            errors.append(f"exact entropy row provenance cannot be read: {exc!r}")
        else:
            for frame, label in (
                (entropy_frame, "exact entropy output"),
                (assignments, "frozen entropy fold assignment"),
            ):
                frame["row_id"] = frame["row_id"].astype(str)
                if frame["row_id"].duplicated().any():
                    errors.append(f"{label} duplicates row_id")
            output_ids = set(entropy_frame["row_id"])
            assignment_ids = set(assignments["row_id"])
            if output_ids != assignment_ids or len(entropy_frame) != len(assignments):
                errors.append(
                    "exact entropy output rows differ from frozen fold assignments"
                )
            elif not entropy_frame["row_id"].duplicated().any() and not assignments[
                "row_id"
            ].duplicated().any():
                assigned = assignments.set_index("row_id")
                scored = entropy_frame.set_index("row_id")
                for column in ("language", "repo_slug"):
                    mismatch = scored[column].fillna("").astype(str).ne(
                        assigned[column].fillna("").astype(str)
                    )
                    if mismatch.any():
                        errors.append(
                            f"exact entropy output {column} differs from frozen assignments"
                        )
                scored_fold = pd.to_numeric(scored["entropy_fold"], errors="coerce")
                assigned_fold = pd.to_numeric(
                    assigned["entropy_fold"], errors="coerce",
                )
                if scored_fold.isna().any() or not scored_fold.eq(assigned_fold).all():
                    errors.append(
                        "exact entropy output fold differs from frozen assignments"
                    )

                expected_models = pd.Series({
                    row_id: model_identity_by_key.get((
                        clean(assigned.at[row_id, "language"]),
                        int(assigned.at[row_id, "entropy_fold"]),
                    ))
                    for row_id in assigned.index
                })
                if scored["entropy_model_id"].fillna("").astype(str).ne(
                    expected_models.reindex(scored.index).fillna("").astype(str)
                ).any():
                    errors.append(
                        "exact entropy output model identity differs from held-out fold"
                    )

                for side, value_column, status_column, entity_column in (
                    (
                        "faulty", "entropy", "entropy_status",
                        "entropy_faulty_entity_sha256",
                    ),
                    (
                        "fixed", "entropy_fixed", "entropy_fixed_status",
                        "entropy_fixed_entity_sha256",
                    ),
                ):
                    source_path = Path(specs[f"source_{side}"]["path"])
                    try:
                        source = pd.read_parquet(
                            source_path,
                            columns=["row_id", "matched_entity_source_sha256"],
                        )
                    except Exception as exc:
                        errors.append(
                            f"canonical {side} entity identities cannot be read: {exc!r}"
                        )
                        continue
                    source["row_id"] = source["row_id"].astype(str)
                    if source["row_id"].duplicated().any() or set(source["row_id"]) != output_ids:
                        errors.append(
                            f"canonical {side} entity identities differ from entropy rows"
                        )
                        continue
                    source_sha = source.set_index("row_id")[
                        "matched_entity_source_sha256"
                    ].fillna("").astype(str)
                    status_ok = scored[status_column].fillna("").astype(str).eq(
                        "ok_exact_entity_source"
                    )
                    numeric = pd.to_numeric(scored[value_column], errors="coerce")
                    if not numeric.notna().eq(status_ok).all():
                        errors.append(
                            f"exact entropy {side} numeric/status consistency differs"
                        )
                    emitted_sha = scored[entity_column].fillna("").astype(str)
                    if emitted_sha[status_ok].ne(
                        source_sha.reindex(scored.index)[status_ok]
                    ).any():
                        errors.append(
                            f"exact entropy {side} entity identity differs from canonical source"
                        )

                faulty_numeric = pd.to_numeric(scored["entropy"], errors="coerce")
                fixed_numeric = pd.to_numeric(scored["entropy_fixed"], errors="coerce")
                delta_numeric = pd.to_numeric(
                    scored["entropy_repair_delta"], errors="coerce",
                )
                paired = faulty_numeric.notna() & fixed_numeric.notna()
                if delta_numeric.notna().ne(paired).any():
                    errors.append("exact entropy repair delta nullability differs")
                elif paired.any():
                    expected_delta = fixed_numeric[paired] - faulty_numeric[paired]
                    tolerance = 1e-10 * expected_delta.abs().clip(lower=1.0)
                    if (delta_numeric[paired] - expected_delta).abs().gt(tolerance).any():
                        errors.append("exact entropy repair delta formula differs")
    return errors


def issue_provenance_errors(
    attestation: Mapping[str, Any], *, issue_manifest: Mapping[str, Any],
    issue_manifest_path: Path, config: Mapping[str, Any], root: Path,
    specs: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Validate the independent, post-run issue provenance attestation.

    The issue manifest proves endpoint completion and dense row cardinality.
    The attestation separately re-derives numeric values from primary evidence
    and binds the exact executed custom implementation.  Keeping this proof
    external avoids rewriting the completed issue artifacts merely to add
    metadata, while the final assembler still fails closed on any stale hash.
    """
    errors: list[str] = []
    if attestation.get("stage") != "07_issue_lifecycle_provenance_attestation":
        errors.append("issue provenance attestation stage differs")
    if attestation.get("complete") is not True:
        errors.append("issue provenance attestation is not complete")

    invariant_expectations = {
        "custom_issue_extractor_exclusive": True,
        "executed_implementation_hash_bound_by_source_manifest": True,
        "historical_source_snapshot_available": True,
        "input_and_output_hashes_verified": True,
        "issue_metric_artifacts_rewritten": False,
        "metadata_only_finalization": True,
        "network_accessed": False,
        "numeric_values_rederived_from_primary_evidence": True,
        "issue_contract_compatibility_subset_verified": True,
        "executed_contract_descriptor_prior_attestation_verified": True,
        "unrelated_metric_contract_changes_do_not_invalidate_issue_evidence": True,
        "released_numeric_metrics_read": False,
        "released_numeric_metrics_used": False,
        "understand_used": False,
    }
    invariants = attestation.get("invariants")
    if not isinstance(invariants, Mapping):
        errors.append("issue provenance invariants are absent")
        invariants = {}
    for name, expected in invariant_expectations.items():
        if invariants.get(name) is not expected:
            errors.append(f"issue provenance invariant {name} differs")

    manifest_record = attestation.get("issue_manifest")
    if not isinstance(manifest_record, Mapping):
        errors.append("issue manifest attestation binding is absent")
    else:
        current_manifest_hash = sha256_file(issue_manifest_path)
        if not declared_path_matches(manifest_record.get("path"), issue_manifest_path, root):
            errors.append("attested issue manifest path differs")
        if clean(manifest_record.get("sha256_before")) != current_manifest_hash:
            errors.append("attested issue manifest pre-finalization hash differs")
        if clean(manifest_record.get("sha256_after")) != current_manifest_hash:
            errors.append("attested issue manifest post-finalization hash differs")

    issue_path = Path(specs["issue"]["path"])
    row_record = attestation.get("outputs", {}).get("row_metrics", {})
    if not isinstance(row_record, Mapping):
        errors.append("attested dense issue row output is absent")
    elif not declared_path_matches(row_record.get("path"), issue_path, root):
        errors.append("attested dense issue row output path differs")
    elif not issue_path.is_file() or clean(row_record.get("sha256")) != sha256_file(issue_path):
        errors.append("attested dense issue row output hash differs")

    # Bind the finalizer and the exact extractor snapshot.  The completed issue
    # manifest already stores the implementation hash that executed the run;
    # the attestation must agree with it and with a still-readable source file.
    finalizer = attestation.get("finalizer")
    if not isinstance(finalizer, Mapping):
        errors.append("issue provenance finalizer binding is absent")
    else:
        finalizer_path = Path(clean(finalizer.get("path")))
        if not finalizer_path.is_file():
            errors.append("issue provenance finalizer source is absent")
        elif clean(finalizer.get("sha256")) != sha256_file(finalizer_path):
            errors.append("issue provenance finalizer source hash differs")
    extractor = attestation.get("issue_extractor")
    if not isinstance(extractor, Mapping):
        errors.append("issue extractor attestation binding is absent")
    else:
        snapshot_path = Path(clean(extractor.get("executed_snapshot_path")))
        snapshot_hash = clean(extractor.get("executed_snapshot_sha256"))
        manifest_hash = clean(issue_manifest.get("generated_by_sha256"))
        if not snapshot_path.is_file():
            errors.append("executed issue extractor snapshot is absent")
        elif sha256_file(snapshot_path) != snapshot_hash:
            errors.append("executed issue extractor snapshot hash differs")
        if not snapshot_hash or snapshot_hash != manifest_hash:
            errors.append("executed issue extractor hash differs from issue manifest")
        if clean(extractor.get("manifest_generated_by_sha256")) != manifest_hash:
            errors.append("attested issue manifest implementation hash differs")
        if extractor.get("historical_source_snapshot_available") is not True:
            errors.append("historical issue extractor source snapshot is unavailable")

    expected_inputs = {
        "ledger": Path(specs["ledger"]["path"]),
        "metric_contract": resolve_path(root, config["contracts"]["metric_union"]),
    }
    issue_semantics = config.get("contracts", {}).get("issue_semantics")
    if not issue_semantics:
        errors.append("assembly config does not bind issue semantics")
    else:
        expected_inputs["semantics"] = resolve_path(root, issue_semantics)
    input_records = attestation.get("inputs")
    if not isinstance(input_records, Mapping):
        errors.append("issue provenance input bindings are absent")
        input_records = {}
    for name, expected_path in expected_inputs.items():
        record = input_records.get(name)
        if not isinstance(record, Mapping):
            errors.append(f"attested issue input {name} is absent")
        elif not declared_path_matches(record.get("path"), expected_path, root):
            errors.append(f"attested issue input {name} path differs")
        elif not expected_path.is_file() or clean(record.get("sha256")) != sha256_file(
            expected_path
        ):
            errors.append(f"attested issue input {name} hash differs")

    compatibility = attestation.get("metric_contract_compatibility")
    current_contract = expected_inputs["metric_contract"]
    if not isinstance(compatibility, Mapping):
        errors.append("issue metric-contract compatibility proof is absent")
    else:
        expected_binding = current_issue_contract_binding(current_contract)
        if clean(compatibility.get("policy")) != ISSUE_CONTRACT_VALIDATION_POLICY:
            errors.append("issue metric-contract compatibility policy differs")
        if sorted(map(str, compatibility.get("required_metric_ids", []))) != sorted(
            EXPECTED_ISSUE_METRICS
        ):
            errors.append("issue metric-contract compatibility IDs differ")
        if clean(compatibility.get("current_contract_subset_sha256")) != clean(
            expected_binding.get("compatibility_subset_sha256")
        ):
            errors.append("issue metric-contract compatibility subset hash differs")
        if clean(compatibility.get("current_full_contract_sha256")) != sha256_file(
            current_contract
        ):
            errors.append("issue current full metric-contract hash differs")
        executed_contract = issue_manifest.get("inputs", {}).get(
            "metric_contract", {}
        )
        if clean(compatibility.get("executed_full_contract_sha256")) != clean(
            executed_contract.get("sha256")
        ):
            errors.append("issue executed metric-contract hash differs from issue manifest")
        executed_input = attestation.get("executed_inputs", {}).get(
            "metric_contract", {}
        )
        if clean(executed_input.get("sha256")) != clean(
            executed_contract.get("sha256")
        ):
            errors.append("attested executed issue contract descriptor differs")
        prior = attestation.get("prior_contract_attestation")
        if clean(executed_contract.get("sha256")) != sha256_file(current_contract):
            if not isinstance(prior, Mapping):
                errors.append("prior executed-contract attestation is absent")
            else:
                prior_path = Path(clean(prior.get("path")))
                if not prior_path.is_file() or clean(prior.get("sha256")) != sha256_file(
                    prior_path
                ):
                    errors.append("prior executed-contract attestation archive differs")

    # Verify every additional primary-evidence/input/output descriptor retained
    # by the production finalizer, even when it is not otherwise an assembler
    # input. This catches a stale link table or evidence ledger transitively.
    for family in ("inputs", "outputs"):
        records = attestation.get(family, {})
        if not isinstance(records, Mapping):
            continue
        for name, record in records.items():
            if not isinstance(record, Mapping) or not clean(record.get("path")):
                continue
            declared = Path(clean(record.get("path")))
            candidates = [declared] if declared.is_absolute() else [root / declared, Path.cwd() / declared]
            present = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
            if present is None:
                errors.append(f"attested issue {family} artifact {name} is absent")
            elif clean(record.get("sha256")) != sha256_file(present):
                errors.append(f"attested issue {family} artifact {name} hash differs")
    return errors


def process_provenance_errors(
    manifest: Mapping[str, Any], *, root: Path,
    specs: Mapping[str, Mapping[str, Any]], inventory: Mapping[str, Any],
) -> list[str]:
    """Verify the final process artifact and its exact semantic lineage."""

    errors: list[str] = []
    process_path = Path(specs["process"]["path"])
    ledger_path = Path(specs["ledger"]["path"])
    entity_path = Path(specs["source_faulty"]["path"])
    entity_manifest_path = Path(specs["source_faulty"]["manifest"])
    consolidator = SCRIPT.with_name("consolidate_process_metrics.py")

    if (
        manifest.get("engine") != "consolidate_process_metrics"
        or manifest.get("stage") != "canonical_process_metrics"
        or manifest.get("complete") is not True
    ):
        errors.append("process manifest is not a complete canonical consolidation")
    counts = manifest.get("counts", {})
    expected_rows = specs["process"].get("rows")
    if expected_rows is not None and (
        int(manifest.get("expected_rows", -1)) != int(expected_rows)
        or int(counts.get("rows", -1)) != int(expected_rows)
        or int(counts.get("unique_row_ids", -1)) != int(expected_rows)
    ):
        errors.append("process manifest dense row cardinality differs")

    output = manifest.get("outputs", {}).get("canonical_process_metrics", {})
    if (
        not declared_path_matches(output.get("path"), process_path, root)
        or not process_path.is_file()
        or clean(output.get("sha256")) != sha256_file(process_path)
    ):
        errors.append("canonical process output path/hash differs")
    required_output_columns = PROCESS_PROVENANCE_COLUMNS | set(inventory["process"])
    if not required_output_columns <= set(map(str, output.get("columns", []))):
        errors.append("process manifest output column inventory is incomplete")

    implementations = manifest.get("implementations", {})
    for name, expected_path in (
        ("consolidator", consolidator), ("extractor", PROCESS_ENGINE),
    ):
        record = implementations.get(name, {})
        if (
            not isinstance(record, Mapping)
            or not declared_path_matches(record.get("path"), expected_path, root)
            or not expected_path.is_file()
            or clean(record.get("sha256")) != sha256_file(expected_path)
        ):
            errors.append(f"process {name} implementation changed")

    contracts = manifest.get("contracts", {})
    if int(contracts.get("process_metric_count", -1)) != len(PROCESS_METRICS):
        errors.append("process metric count differs")
    if set(PROCESS_METRICS) != set(inventory["process"]):
        errors.append("assembler/process extractor metric IDs differ")
    if clean(contracts.get("semantics_sha256")) != sha256_file(PROCESS_SEMANTICS):
        errors.append("process semantics hash differs")
    if clean(contracts.get("metric_contract_sha256")) != sha256_file(
        PROCESS_METRIC_CONTRACT
    ):
        errors.append("process metric contract hash differs")
    policies = contracts.get("semantic_policies", {})
    expected_policies = {
        "history_scope": PROCESS_HISTORY_SCOPE_POLICY,
        "merge": PROCESS_MERGE_POLICY,
        "entity_lineage": PROCESS_ENTITY_LINEAGE_POLICY,
        "file_rename": PROCESS_FILE_RENAME_POLICY,
        "source_bytes": PROCESS_SOURCE_BYTES_POLICY,
        "tms": PROCESS_TMS_POLICY,
        "bug_classifier": "bug-message-v1",
    }
    for name, expected in expected_policies.items():
        if clean(policies.get(name)) != expected:
            errors.append(f"process semantic policy {name} differs")

    inputs = manifest.get("inputs", {})
    ledger = inputs.get("ledger", {})
    if (
        not declared_path_matches(ledger.get("path"), ledger_path, root)
        or not ledger_path.is_file()
        or clean(ledger.get("sha256")) != sha256_file(ledger_path)
    ):
        errors.append("process ledger binding differs")
    entity = inputs.get("entity_map", {})
    if (
        not declared_path_matches(entity.get("path"), entity_path, root)
        or not entity_path.is_file()
        or clean(entity.get("sha256")) != sha256_file(entity_path)
        or not declared_path_matches(
            entity.get("manifest_path"), entity_manifest_path, root,
        )
        or not entity_manifest_path.is_file()
        or clean(entity.get("manifest_sha256"))
        != sha256_file(entity_manifest_path)
    ):
        errors.append("process canonical faulty entity-map binding differs")
    assembly_preflight = inputs.get("assembly_preflight", {})
    assembly_preflight_path = Path(clean(assembly_preflight.get("path")))
    if (
        not assembly_preflight_path.is_file()
        or clean(assembly_preflight.get("sha256"))
        != sha256_file(assembly_preflight_path)
    ):
        errors.append("process frozen assembly-schema preflight is absent or changed")
    shards = inputs.get("shards", [])
    if not isinstance(shards, list) or not shards:
        errors.append("process shard provenance inventory is absent")
    else:
        for shard in shards:
            shard_path = Path(clean(shard.get("path")))
            shard_manifest_path = Path(clean(shard.get("manifest_path")))
            if (
                not shard_path.is_file()
                or clean(shard.get("sha256")) != sha256_file(shard_path)
                or not shard_manifest_path.is_file()
                or clean(shard.get("manifest_sha256"))
                != sha256_file(shard_manifest_path)
            ):
                errors.append("process shard or shard-manifest provenance changed")
                break

    invariant_expectations = {
        "exact_expected_row_ids_once": True,
        "all_25_metric_statuses_explicit": True,
        "algebraic_metric_invariants_verified": True,
        "entity_map_hash_bound_on_every_row": True,
        "history_mode_path_replay_only": True,
        "frozen_semantic_policy_columns_verified_on_every_row": True,
        "integrity_failure_statuses_absent": True,
        "understand_used": False,
        "released_numeric_metrics_used": False,
    }
    invariants = manifest.get("invariants", {})
    for name, expected in invariant_expectations.items():
        if invariants.get(name) is not expected:
            errors.append(f"process invariant {name} differs")

    if process_path.is_file() and not errors:
        columns = sorted(required_output_columns)
        frame = pd.read_parquet(process_path, columns=columns)
        entity_hash = sha256_file(entity_path)
        uniform = {
            "process_entity_map_sha256": entity_hash,
            "process_history_mode": "path-replay",
            "process_semantics_sha256": sha256_file(PROCESS_SEMANTICS),
            "process_extractor_id": PROCESS_EXTRACTOR_ID,
            "process_extractor_version": PROCESS_EXTRACTOR_VERSION,
            "process_extractor_script_sha256": sha256_file(PROCESS_ENGINE),
            "process_metric_contract_sha256": sha256_file(PROCESS_METRIC_CONTRACT),
            "process_history_scope_policy": PROCESS_HISTORY_SCOPE_POLICY,
            "process_merge_policy": PROCESS_MERGE_POLICY,
            "process_entity_lineage_policy": PROCESS_ENTITY_LINEAGE_POLICY,
            "process_file_rename_policy": PROCESS_FILE_RENAME_POLICY,
            "process_source_bytes_policy": PROCESS_SOURCE_BYTES_POLICY,
            "process_tms_policy": PROCESS_TMS_POLICY,
            "process_bug_classifier_version": "bug-message-v1",
        }
        for column, expected in uniform.items():
            if set(frame[column].fillna("").astype(str).unique()) != {expected}:
                errors.append(f"process row provenance {column} differs")
        if not frame["process_checkpoint_group_id"].fillna("").astype(str).str.fullmatch(
            r"[0-9a-f]{32}"
        ).all():
            errors.append("process checkpoint group identity is invalid")

        status_maps = []
        for value in frame["process_metric_status_map"]:
            try:
                parsed = value if isinstance(value, Mapping) else json.loads(clean(value))
            except (TypeError, json.JSONDecodeError):
                parsed = None
            if not isinstance(parsed, Mapping) or set(parsed) != set(PROCESS_METRICS):
                errors.append("process row metric status map differs")
                status_maps = []
                break
            status_maps.append(parsed)
        if status_maps:
            authoritative_ok = pd.Series([
                clean(mapping.get("process_avg_code_churn_per_author")) == "ok"
                for mapping in status_maps
            ], index=frame.index)
            method_churn = pd.to_numeric(
                frame["process_total_method_churn"], errors="coerce"
            )
            authors = pd.to_numeric(frame["process_distinct_authors"], errors="coerce")
            authoritative = pd.to_numeric(
                frame["process_avg_code_churn_per_author"], errors="coerce"
            )
            expected_authoritative = method_churn / authors
            difference = (authoritative - expected_authoritative).abs()
            tolerance = 1e-10 * expected_authoritative.abs().clip(lower=1.0)
            if not (
                authoritative_ok
                & authors.gt(0)
                & authoritative.notna()
                & difference.le(tolerance)
            )[authoritative_ok].all():
                errors.append("authoritative process ACCA formula differs")

        success = frame["process_status"].astype(str).isin({
            "ok", "ok_statement_metric_unavailable", "ok_author_metrics_unavailable",
        })
        released = pd.to_numeric(
            frame["process_avg_code_churn_per_author_released"], errors="coerce"
        )
        commit_churn = pd.to_numeric(
            frame["process_total_commit_churn"], errors="coerce"
        )
        commits = pd.to_numeric(frame["process_total_commits"], errors="coerce")
        released_expected = commit_churn / commits
        released_difference = (released - released_expected).abs()
        released_tolerance = 1e-10 * released_expected.abs().clip(lower=1.0)
        released_ok = frame[
            "process_avg_code_churn_per_author_released_status"
        ].astype(str).eq("ok")
        if not (
            released_ok & commits.gt(0) & released.notna()
            & released_difference.le(released_tolerance)
        )[success].all():
            errors.append("released process ACCA sensitivity formula differs")
    return errors


def deep_scalar(mapping: Mapping[str, Any], name: str) -> Any:
    found: list[Any] = []
    for item in iter_dicts(mapping):
        if name in item and not isinstance(item[name], (dict, list)):
            found.append(item[name])
    return found[0] if found else None


def parquet_metadata(path: Path) -> tuple[int, set[str]]:
    parquet = pq.ParquetFile(path)
    return parquet.metadata.num_rows, set(parquet.schema_arrow.names)


def check_result(name: str, status: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"check": name, "status": status, "detail": detail, **extra}


def aggregate_end_to_end_metric_provenance(
    *, required: bool, source: Mapping[str, Any], project: Mapping[str, Any],
    process: Mapping[str, Any] | None, entropy: Mapping[str, Any] | None,
    issue: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Aggregate independently verified family proofs without inventing claims.

    Production assembly opts into this gate by requiring the reviewed custom
    source chain for both source sides.  Fixture configurations may omit that
    expensive chain, but then the aggregate and both forbidden-input claims
    remain ``None`` rather than being asserted.  Every production family must
    supply a hash-bound proof before the aggregate can become true.
    """

    expected_source = {"faulty", "fixed"}
    expected_project = {"faulty", "fixed"}
    source_complete = set(source) == expected_source and all(
        isinstance(source[side], Mapping)
        and source[side].get("verified") is True
        and source[side].get("released_numeric_metrics_used") is False
        and source[side].get("understand_used") is False
        for side in expected_source
    )
    project_complete = set(project) == expected_project and all(
        isinstance(project[side], Mapping)
        and project[side].get("verified") is True
        and project[side].get("released_numeric_metrics_used") is False
        and project[side].get("understand_used") is False
        for side in expected_project
    )
    singleton_proofs = {
        "process": process, "entropy": entropy, "issue": issue,
    }
    singleton_complete = {
        name: (
            isinstance(proof, Mapping)
            and proof.get("verified") is True
            and proof.get("released_numeric_metrics_used") is False
            and proof.get("understand_used") is False
        )
        for name, proof in singleton_proofs.items()
    }
    family_status = {
        "source": source_complete,
        "project": project_complete,
        **singleton_complete,
    }
    verified = all(family_status.values()) if required else None
    return {
        "required": required,
        "verified": verified,
        "family_verified": family_status,
        "source": dict(source),
        "project": dict(project),
        "process": dict(process) if isinstance(process, Mapping) else None,
        "entropy": dict(entropy) if isinstance(entropy, Mapping) else None,
        "issue": dict(issue) if isinstance(issue, Mapping) else None,
        "released_numeric_metrics_used": False if verified is True else None,
        "understand_used": False if verified is True else None,
    }


def preflight(
    config_path: Path = DEFAULT_CONFIG,
    *,
    deep: bool = True,
) -> dict[str, Any]:
    config, root, contract, pipeline = load_configuration(config_path)
    inventory = metric_inventory(contract)
    project = project_metrics(pipeline)
    specs = artifact_paths(config, root)
    checks: list[dict[str, Any]] = []
    artifact_ready: dict[str, bool] = {}
    source_requirements = {
        side: specs[f"source_{side}"].get("reviewed_custom_provenance_required") is True
        for side in ("faulty", "fixed")
    }
    source_requirement_consistent = len(set(source_requirements.values())) == 1
    production_source_proof_required = all(source_requirements.values())
    if not source_requirement_consistent:
        checks.append(check_result(
            "source_custom_provenance:configuration", "failed",
            "faulty and fixed source sides must use the same reviewed-provenance policy",
            requirements=source_requirements,
        ))

    for role, spec in specs.items():
        path = Path(spec["path"])
        required = required_columns(role, inventory, project)
        ok = True
        if not path.is_file():
            checks.append(check_result(
                f"artifact:{role}", "missing", str(path),
                required_columns=sorted(required), expected_rows=spec.get("rows"),
                required_manifest=str(spec.get("manifest") or ""),
            ))
            artifact_ready[role] = False
            continue
        try:
            rows, columns = parquet_metadata(path)
        except Exception as exc:
            checks.append(check_result(f"artifact:{role}", "failed", f"invalid parquet: {exc}"))
            artifact_ready[role] = False
            continue
        missing_columns = sorted(required - columns)
        if missing_columns:
            ok = False
            checks.append(check_result(
                f"schema:{role}", "failed", f"missing {len(missing_columns)} columns",
                missing_columns=missing_columns,
            ))
        else:
            checks.append(check_result(f"schema:{role}", "ok", f"{len(columns)} columns"))
        if role == "issue" and not (columns & ISSUE_URL_SOURCE_COLUMNS):
            ok = False
            checks.append(check_result(
                "schema:issue_canonical_url_source", "failed",
                "none of issue_url_canonical, issue_url_canonical_x, or "
                "issue_url_canonical_y is present",
            ))
        elif role == "issue":
            checks.append(check_result(
                "schema:issue_canonical_url_source", "ok",
                canonical_json(sorted(columns & ISSUE_URL_SOURCE_COLUMNS)),
            ))
        expected_rows = spec.get("rows")
        if expected_rows is not None and rows != int(expected_rows):
            ok = False
            checks.append(check_result(
                f"rows:{role}", "failed", f"expected {expected_rows}, found {rows}", rows=rows,
            ))
        else:
            checks.append(check_result(f"rows:{role}", "ok", str(rows), rows=rows))

        manifest_path = spec.get("manifest")
        if manifest_path:
            manifest_path = Path(manifest_path)
            if not manifest_path.is_file():
                ok = False
                checks.append(check_result(f"manifest:{role}", "missing", str(manifest_path)))
            else:
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if spec.get("manifest_complete_required") and manifest.get("complete") is not True:
                        ok = False
                        checks.append(check_result(
                            f"manifest_complete:{role}", "failed", "manifest complete is not true",
                            artifact_path=str(path), manifest_path=str(manifest_path),
                            required_columns=sorted(required),
                        ))
                    else:
                        checks.append(check_result(
                            f"manifest_complete:{role}", "ok",
                            "complete=true" if manifest.get("complete") is True else "structural completion manifest",
                        ))
                    descriptor = manifest_artifact_descriptor(manifest, path, root)
                    if descriptor is None:
                        ok = False
                        checks.append(check_result(
                            f"manifest_output:{role}", "failed", "manifest does not identify artifact path",
                        ))
                    else:
                        declared_hash = clean(
                            descriptor.get("sha256") or descriptor.get("output_parquet_sha256")
                            or descriptor.get("output_sha256")
                        )
                        observed_hash = sha256_file(path)
                        if not declared_hash:
                            ok = False
                            checks.append(check_result(
                                f"manifest_hash:{role}", "failed", "artifact descriptor has no SHA-256",
                            ))
                        elif declared_hash != observed_hash:
                            ok = False
                            checks.append(check_result(
                                f"manifest_hash:{role}", "failed", "declared SHA-256 differs",
                                declared=declared_hash, observed=observed_hash,
                            ))
                        else:
                            checks.append(check_result(f"manifest_hash:{role}", "ok", observed_hash))
                        declared_rows = descriptor.get("rows")
                        if declared_rows is not None and int(declared_rows) != rows:
                            ok = False
                            checks.append(check_result(
                                f"manifest_rows:{role}", "failed",
                                f"declared {declared_rows}, parquet has {rows}",
                            ))
                except Exception as exc:
                    ok = False
                    checks.append(check_result(f"manifest:{role}", "failed", repr(exc)))
        else:
            checks.append(check_result(f"manifest:{role}", "not_required", "validated relationally"))
        artifact_ready[role] = ok

    # A schema-compatible source Parquet is not sufficient evidence that its
    # values came from the reviewed custom parser.  Replay the selector's
    # complete launcher -> worker -> shard -> strict-recovery hash chain against
    # the current implementation and semantics before accepting either side.
    source_provenance_proofs: dict[str, dict[str, Any]] = {}
    for side in ("faulty", "fixed"):
        role = f"source_{side}"
        spec = specs[role]
        required_proof = spec.get("reviewed_custom_provenance_required") is True
        if not required_proof:
            checks.append(check_result(
                f"source_custom_provenance:{role}", "not_required",
                "assembly fixture/configuration does not request the production proof chain",
            ))
            continue
        manifest_path = spec.get("manifest")
        if not artifact_ready.get(role) or not manifest_path or not Path(manifest_path).is_file():
            artifact_ready[role] = False
            checks.append(check_result(
                f"source_custom_provenance:{role}", "failed",
                "canonical source artifact/manifest is unavailable for provenance replay",
            ))
            continue
        baseline_value = spec.get("baseline_partition_manifest")
        recovery_value = spec.get("recovery_manifest")
        if not baseline_value or not recovery_value:
            artifact_ready[role] = False
            checks.append(check_result(
                f"source_custom_provenance:{role}", "failed",
                "assembly contract does not bind baseline and recovery manifests",
            ))
            continue
        baseline_path = resolve_path(root, baseline_value)
        recovery_path = resolve_path(root, recovery_value)
        try:
            proof = validate_selector_manifest_chain(
                Path(manifest_path), source_side=side,
                expected_baseline_manifest=baseline_path,
                expected_recovery_manifest=recovery_path,
            )
        except (SourceProvenanceError, OSError, ValueError, json.JSONDecodeError) as exc:
            artifact_ready[role] = False
            checks.append(check_result(
                f"source_custom_provenance:{role}", "failed", str(exc),
            ))
            continue
        source_provenance_proofs[side] = proof
        proof["canonical_selector_manifest"] = {
            "path": str(Path(manifest_path).resolve()),
            "sha256": sha256_file(Path(manifest_path)),
        }
        proof["canonical_source_artifact"] = {
            "path": str(Path(spec["path"]).resolve()),
            "sha256": sha256_file(Path(spec["path"])),
        }
        checks.append(check_result(
            f"source_custom_provenance:{role}", "ok",
            "complete current custom-parser hash chain replayed",
            baseline_manifest=proof["baseline"]["manifest"],
            recovery_manifest=(proof.get("recovery") or {}).get("manifest"),
            metric_input_mode=proof.get("metric_input_mode"),
        ))

    # Project overrides are sparse, so only their frozen manifests and request
    # tables can prove that sparse means complete rather than prematurely stopped.
    project_provenance_proofs: dict[str, dict[str, Any]] = {}
    for role in ("project_faulty", "project_fixed"):
        # A side declared under omitted_inputs has no spec at all; its absence is
        # recorded there, never by an override table whose manifest would have to
        # claim a temporal-index binding that was never built.
        spec = specs.get(role)
        if spec is None:
            continue
        manifest_path = spec.get("manifest")
        if not artifact_ready.get(role) or not manifest_path or not Path(manifest_path).is_file():
            continue
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        side = role.rsplit("_", 1)[-1]
        project_path = Path(spec["path"])
        request_path = Path(specs[f"project_requests_{side}"]["path"])
        values = {name: deep_scalar(manifest, name) for name in (
            "request_rows", "output_rows", "unique_row_side_count",
            "missing_request_rows", "duplicate_row_side_count",
            "validation_error_count", "worker_signature_error_rows",
            "complete_temporal_index_required",
            "temporal_index_incomplete_output_rows",
        )}
        temporal_value = spec.get("temporal_index_manifest")
        temporal_binding = manifest.get("temporal_index_manifest")
        temporal_binding_ok = False
        if temporal_value and isinstance(temporal_binding, Mapping):
            expected_temporal = resolve_path(root, temporal_value)
            temporal_binding_ok = bool(
                expected_temporal.is_file()
                and declared_path_matches(
                    temporal_binding.get("path"), expected_temporal, root,
                )
                and clean(temporal_binding.get("sha256"))
                == sha256_file(expected_temporal)
            )
        proof_ok = (
            manifest.get("engine") == "consolidate_project_metrics"
            and manifest.get("complete") is True
            and
            values["request_rows"] is not None
            and int(values["request_rows"]) == int(values["output_rows"])
            and int(values["output_rows"]) == int(values["unique_row_side_count"])
            and int(values["missing_request_rows"]) == 0
            and int(values["duplicate_row_side_count"]) == 0
            and int(values["validation_error_count"]) == 0
            and int(values["worker_signature_error_rows"]) == 0
            and values["complete_temporal_index_required"] is True
            and int(values["temporal_index_incomplete_output_rows"]) == 0
            and temporal_binding_ok
        )
        request_record = manifest.get("inputs", {}).get("requests", {})
        output_record = manifest.get("output", {})
        binding_records_ok = bool(
            declared_path_matches(request_record.get("path"), request_path, root)
            and request_path.is_file()
            and clean(request_record.get("sha256")) == sha256_file(request_path)
            and declared_path_matches(output_record.get("path"), project_path, root)
            and project_path.is_file()
            and clean(output_record.get("sha256")) == sha256_file(project_path)
        )
        current_bindings_ok = True
        for record_name, expected_path in (
            ("implementation", SCRIPT.with_name("consolidate_project_metrics.py")),
            ("project_engine", SCRIPT.with_name("project_source_index.py")),
            ("validator", SCRIPT.with_name("validate_project_metric_shards.py")),
        ):
            record = manifest.get(record_name, {})
            if not (
                isinstance(record, Mapping)
                and declared_path_matches(record.get("path"), expected_path, root)
                and expected_path.is_file()
                and clean(record.get("sha256")) == sha256_file(expected_path)
            ):
                current_bindings_ok = False
        invariants = manifest.get("invariants", {})
        invariants_ok = bool(
            invariants.get("output_rows_bind_exact_canonical_request_identity") is True
            and invariants.get(
                "eligible_rows_require_complete_source_and_temporal_proofs"
            ) is True
            and invariants.get(
                "terminal_rows_are_explicit_nulls_with_signed_worker_identity"
            ) is True
        )
        proof_ok = bool(
            proof_ok and binding_records_ok and current_bindings_ok and invariants_ok
        )
        checks.append(check_result(
            f"project_completeness:{role}", "ok" if proof_ok else "failed",
            canonical_json({
                **values, "temporal_manifest_binding_ok": temporal_binding_ok,
                "request_and_output_binding_ok": binding_records_ok,
                "current_implementation_bindings_ok": current_bindings_ok,
                "exact_identity_invariants_ok": invariants_ok,
            }),
        ))
        artifact_ready[role] = artifact_ready[role] and proof_ok
        if proof_ok:
            project_provenance_proofs[side] = {
                "verified": True,
                "source_side": side,
                "manifest": {
                    "path": str(Path(manifest_path).resolve()),
                    "sha256": sha256_file(Path(manifest_path)),
                },
                "requests": {
                    "path": str(request_path.resolve()),
                    "sha256": sha256_file(request_path),
                },
                "output": {
                    "path": str(project_path.resolve()),
                    "sha256": sha256_file(project_path),
                },
                "temporal_index_manifest": dict(temporal_binding),
                "implementation_bindings": {
                    name: dict(manifest[name])
                    for name in ("implementation", "project_engine", "validator")
                },
                "released_numeric_metrics_used": False,
                "understand_used": False,
                "proof": (
                    "Current custom project index/consolidator/validator hashes, exact "
                    "canonical request identities, complete temporal index, and output "
                    "cardinality were independently verified."
                ),
            }

    process_spec = specs["process"]
    process_manifest_path = process_spec.get("manifest")
    process_provenance_proof: dict[str, Any] | None = None
    if (
        artifact_ready.get("process") and process_manifest_path
        and Path(process_manifest_path).is_file()
    ):
        process_manifest = json.loads(
            Path(process_manifest_path).read_text(encoding="utf-8")
        )
        process_errors = process_provenance_errors(
            process_manifest, root=root, specs=specs, inventory=inventory,
        )
        checks.append(check_result(
            "process_exact_provenance", "failed" if process_errors else "ok",
            "; ".join(process_errors) if process_errors else (
                "current extractor/consolidator, exact history policies, entity map, "
                "and authoritative/released ACCA formulas match"
            ),
        ))
        artifact_ready["process"] = not process_errors
        if not process_errors:
            process_provenance_proof = {
                "verified": True,
                "manifest": {
                    "path": str(Path(process_manifest_path).resolve()),
                    "sha256": sha256_file(Path(process_manifest_path)),
                },
                "output": {
                    "path": str(Path(process_spec["path"]).resolve()),
                    "sha256": sha256_file(Path(process_spec["path"])),
                },
                "released_numeric_metrics_used": False,
                "understand_used": False,
            }

    # Endpoint completion alone does not prove that issue values were produced
    # exclusively by the custom extractor. Require the independent offline
    # re-derivation/source-hash attestation and bind it to the current manifest.
    issue_spec = specs["issue"]
    issue_attestation_value = issue_spec.get("provenance_attestation")
    issue_manifest_path = issue_spec.get("manifest")
    issue_provenance_proof: dict[str, Any] | None = None
    if not issue_attestation_value:
        checks.append(check_result(
            "issue_custom_provenance", "failed",
            "assembly config does not bind an issue provenance attestation",
        ))
        artifact_ready["issue"] = False
    elif (
        artifact_ready.get("issue") and issue_manifest_path
        and Path(issue_manifest_path).is_file()
    ):
        issue_attestation_path = resolve_path(root, issue_attestation_value)
        if not issue_attestation_path.is_file():
            issue_errors = [f"issue provenance attestation is absent: {issue_attestation_path}"]
        else:
            issue_manifest = json.loads(Path(issue_manifest_path).read_text(encoding="utf-8"))
            issue_attestation = json.loads(
                issue_attestation_path.read_text(encoding="utf-8")
            )
            issue_errors = issue_provenance_errors(
                issue_attestation, issue_manifest=issue_manifest,
                issue_manifest_path=Path(issue_manifest_path), config=config,
                root=root, specs=specs,
            )
        checks.append(check_result(
            "issue_custom_provenance", "failed" if issue_errors else "ok",
            "; ".join(issue_errors) if issue_errors else (
                "custom extractor, offline re-derivation, and current artifact hashes match"
            ),
        ))
        artifact_ready["issue"] = not issue_errors
        if not issue_errors:
            issue_provenance_proof = {
                "verified": True,
                "manifest": {
                    "path": str(Path(issue_manifest_path).resolve()),
                    "sha256": sha256_file(Path(issue_manifest_path)),
                },
                "attestation": {
                    "path": str(issue_attestation_path.resolve()),
                    "sha256": sha256_file(issue_attestation_path),
                },
                "output": {
                    "path": str(Path(issue_spec["path"]).resolve()),
                    "sha256": sha256_file(Path(issue_spec["path"])),
                },
                "released_numeric_metrics_used": False,
                "understand_used": False,
            }

    # The former entropy artifact was trained from ledger snippets, some of
    # which are demonstrably malformed or empty.  Only the post-selection
    # exact-span retraining manifest is a final input.
    entropy_spec = specs["entropy"]
    entropy_manifest_path = entropy_spec.get("manifest")
    entropy_provenance_proof: dict[str, Any] | None = None
    if (
        artifact_ready.get("entropy") and entropy_manifest_path
        and Path(entropy_manifest_path).is_file()
    ):
        entropy_manifest = json.loads(Path(entropy_manifest_path).read_text(encoding="utf-8"))
        entropy_errors = entropy_provenance_errors(
            entropy_manifest, config=config, root=root, pipeline=pipeline, specs=specs,
        )
        checks.append(check_result(
            "entropy_exact_source_provenance", "failed" if entropy_errors else "ok",
            "; ".join(entropy_errors) if entropy_errors else (
                "both canonical selections, frozen folds, and protocol hashes match"
            ),
        ))
        artifact_ready["entropy"] = not entropy_errors
        if not entropy_errors:
            entropy_provenance_proof = {
                "verified": True,
                "manifest": {
                    "path": str(Path(entropy_manifest_path).resolve()),
                    "sha256": sha256_file(Path(entropy_manifest_path)),
                },
                "output": {
                    "path": str(Path(entropy_spec["path"]).resolve()),
                    "sha256": sha256_file(Path(entropy_spec["path"])),
                },
                "released_numeric_metrics_used": False,
                "understand_used": False,
            }

    if deep and all(artifact_ready.values()):
        try:
            relational_checks(config, root, contract, pipeline, specs)
            checks.append(check_result("relational_invariants", "ok", "all exact key/cardinality checks passed"))
        except Exception as exc:
            checks.append(check_result("relational_invariants", "failed", repr(exc)))

    end_to_end_provenance = aggregate_end_to_end_metric_provenance(
        required=production_source_proof_required and source_requirement_consistent,
        source=source_provenance_proofs, project=project_provenance_proofs,
        process=process_provenance_proof, entropy=entropy_provenance_proof,
        issue=issue_provenance_proof,
    )
    if end_to_end_provenance["required"]:
        verified = end_to_end_provenance["verified"] is True
        checks.append(check_result(
            "end_to_end_custom_metric_provenance", "ok" if verified else "failed",
            "all custom metric-family proof chains are hash-bound and current"
            if verified else "one or more custom metric-family proof chains are incomplete",
            family_verified=end_to_end_provenance["family_verified"],
        ))
    else:
        checks.append(check_result(
            "end_to_end_custom_metric_provenance", "not_required",
            "non-production fixture configuration; forbidden-input claims remain unset",
            family_verified=end_to_end_provenance["family_verified"],
        ))

    failed = [item for item in checks if item["status"] in {"missing", "failed"}]
    blockers = [{
        "role": role,
        "path": str(spec["path"]),
        "manifest": str(spec.get("manifest") or ""),
        "manifest_complete_required": bool(spec.get("manifest_complete_required")),
        "expected_rows": spec.get("rows"),
        "required_columns": sorted(required_columns(role, inventory, project)),
    } for role, spec in specs.items() if not artifact_ready.get(role, False)]
    source_proof_verified = end_to_end_provenance["family_verified"]["source"]
    report = {
        "stage": "final_dataset_assembly_preflight",
        "created_at_utc": utcnow(),
        "ready_to_assemble": not failed and all(artifact_ready.values()),
        "configuration": str(config_path.resolve()),
        "configuration_sha256": sha256_file(config_path),
        "omitted_inputs": config.get("omitted_inputs", []),
        "metric_contract_sha256": sha256_file(resolve_path(root, config["contracts"]["metric_union"])),
        "pipeline_contract_sha256": sha256_file(resolve_path(root, config["contracts"]["metric_pipeline"])),
        "metric_counts": {
            "source": len(inventory["source"]), "process": len(inventory["process"]),
            "entropy": len(inventory["entropy"]), "issue": len(inventory["issue"]),
            "union": len(inventory["all"]), "repair_base": len(inventory["repair"]),
            "project_overrides": len(project),
        },
        "failed_or_missing_count": len(failed),
        "failed_or_missing": failed,
        "blocked_artifact_count": len(blockers),
        "blocked_artifacts": blockers,
        "checks": checks,
        "source_metric_provenance": source_provenance_proofs,
        "end_to_end_metric_provenance": end_to_end_provenance,
        "policy": {
            "released_numeric_fallback": "forbidden",
            "reviewed_custom_source_provenance_verified": source_proof_verified,
            "end_to_end_custom_metric_provenance_verified": (
                end_to_end_provenance["verified"]
            ),
            "released_numeric_metrics_used": end_to_end_provenance[
                "released_numeric_metrics_used"
            ],
            "understand_used": end_to_end_provenance["understand_used"],
            "partial_upstream_outputs_accepted": False,
        },
    }
    return report


def read_key_frame(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    return pd.read_parquet(path, columns=list(columns))


def assert_unique(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    if frame.duplicated(list(columns)).any():
        example = frame.loc[frame.duplicated(list(columns), keep=False), list(columns)].head(5)
        raise AssemblyError(f"{label} duplicates {list(columns)}: {example.to_dict('records')}")


def assert_exact_keys(observed: Iterable[str], expected: set[str], label: str) -> None:
    values = {clean(value) for value in observed}
    if values != expected:
        raise AssemblyError(
            f"{label} key mismatch: missing={len(expected - values)}, extra={len(values - expected)}"
        )


def normalized_scalar(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        number = float(value)
        return int(number) if number.is_integer() else number
    text = clean(value)
    return text or None


def relational_checks(
    config: Mapping[str, Any], root: Path, contract: Mapping[str, Any],
    pipeline: Mapping[str, Any], specs: Mapping[str, Mapping[str, Any]],
) -> None:
    ledger = read_key_frame(
        Path(specs["ledger"]["path"]), ["row_id", "included_in_extractable_universe"]
    )
    assert_unique(ledger, ["row_id"], "ledger")
    extractable = ledger[ledger["included_in_extractable_universe"].astype(bool)]
    row_ids = set(extractable["row_id"].astype(str))
    snapshot = config.get("population_snapshot", {})
    if len(row_ids) != int(snapshot["extractable_rows"]):
        raise AssemblyError("extractable population snapshot drift")

    exact_roles = [
        "row_observation_map", "source_faulty", "source_fixed", "process", "entropy",
    ]
    for role in exact_roles:
        columns = ["row_id"] + (["source_side"] if role.startswith("source_") else [])
        frame = read_key_frame(Path(specs[role]["path"]), columns)
        assert_unique(frame, columns, role)
        assert_exact_keys(frame["row_id"], row_ids, role)
        if "source_side" in columns:
            expected_side = specs[role]["source_side"]
            if set(frame["source_side"].astype(str)) != {expected_side}:
                raise AssemblyError(f"{role} contains a wrong source_side")

    observations = read_key_frame(
        Path(specs["observations"]["path"]), ["observation_id", "canonical_row_id"]
    )
    assert_unique(observations, ["observation_id"], "observations")
    if not set(observations["canonical_row_id"].astype(str)) <= row_ids:
        raise AssemblyError("observation canonical row is outside extractable population")
    row_map = read_key_frame(
        Path(specs["row_observation_map"]["path"]), ["row_id", "observation_id"]
    )
    if set(row_map["observation_id"].astype(str)) != set(observations["observation_id"].astype(str)):
        raise AssemblyError("row-observation map does not cover the observation ledger exactly")

    issue = read_key_frame(Path(specs["issue"]["path"]), ["row_id"])
    assert_unique(issue, ["row_id"], "issue")
    issue_ids = set(issue["row_id"].astype(str))
    if not row_ids <= issue_ids:
        raise AssemblyError(f"issue rows omit {len(row_ids - issue_ids)} extractable row IDs")

    source_success = str(pipeline.get("selection", {}).get("canonical_success_status", ""))
    if not source_success:
        raise AssemblyError("pipeline contract has no canonical source-selection success status")
    for side in ("faulty", "fixed"):
        source_columns = [
            "row_id", "source_side", "selection_status",
            "selected_extraction_request_id", "source_scope",
            "source_retrieval_status", "source_input_locator", "source_sha256",
            "source_size_bytes", "entity_match_status", "entity_match_evidence",
            "matched_entity_qualified_name",
            "matched_enclosing_class_qualified_name",
            "matched_entity_start_line", "matched_entity_end_line",
            "matched_entity_start_byte", "matched_entity_end_byte",
            "matched_entity_source_sha256",
        ]
        source = read_key_frame(
            Path(specs[f"source_{side}"]["path"]), source_columns,
        )
        selected = set(source.loc[source["selection_status"].eq(source_success), "row_id"].astype(str))
        if f"project_{side}" not in specs:
            continue  # project index is faulty-side only; see omitted_inputs
        requests = pd.read_parquet(Path(specs[f"project_requests_{side}"]["path"]))
        overrides = pd.read_parquet(Path(specs[f"project_{side}"]["path"]))
        assert_unique(requests, ["row_id", "source_side"], f"project_requests_{side}")
        assert_unique(overrides, ["row_id", "source_side"], f"project_{side}")
        if set(requests["source_side"].astype(str)) != {side}:
            raise AssemblyError(f"project request {side} has wrong source_side")
        if set(overrides["source_side"].astype(str)) != {side}:
            raise AssemblyError(f"project override {side} has wrong source_side")
        request_ids = set(requests["row_id"].astype(str))
        override_ids = set(overrides["row_id"].astype(str))
        if request_ids != selected:
            raise AssemblyError(
                f"project requests {side} differ from uniquely selected source rows: "
                f"missing={len(selected-request_ids)}, extra={len(request_ids-selected)}"
            )
        if override_ids != request_ids:
            raise AssemblyError(f"project overrides {side} do not exactly cover project requests")

        request_records = requests.to_dict(orient="records")
        binding_errors = []
        for row in request_records:
            row_errors = validate_binding(row)
            if row_errors:
                binding_errors.append({
                    "row_id": clean(row.get("row_id")), "errors": row_errors,
                })
        if binding_errors:
            raise AssemblyError(
                f"project requests {side} contain invalid canonical bindings: "
                f"{binding_errors[:5]}"
            )
        source_by_row = {
            clean(row["row_id"]): row for row in source.to_dict(orient="records")
        }
        source_to_binding = {
            "row_id": "canonical_source_row_id",
            "source_side": "canonical_source_side",
            "selection_status": "canonical_source_selection_status",
            "selected_extraction_request_id": (
                "canonical_source_selected_extraction_request_id"
            ),
            "source_scope": "canonical_source_scope",
            "source_retrieval_status": "canonical_source_retrieval_status",
            "source_input_locator": "canonical_source_input_locator",
            "source_sha256": "canonical_source_sha256",
            "source_size_bytes": "canonical_source_size_bytes",
            "entity_match_status": "canonical_entity_match_status",
            "entity_match_evidence": "canonical_entity_match_evidence",
            "matched_entity_qualified_name": (
                "canonical_matched_entity_qualified_name"
            ),
            "matched_enclosing_class_qualified_name": (
                "canonical_matched_enclosing_class_qualified_name"
            ),
            "matched_entity_start_line": "canonical_matched_entity_start_line",
            "matched_entity_end_line": "canonical_matched_entity_end_line",
            "matched_entity_start_byte": "canonical_matched_entity_start_byte",
            "matched_entity_end_byte": "canonical_matched_entity_end_byte",
            "matched_entity_source_sha256": (
                "canonical_matched_entity_source_sha256"
            ),
        }
        request_by_row = {clean(row["row_id"]): row for row in request_records}
        for row_id, request in request_by_row.items():
            source_row = source_by_row[row_id]
            for source_column, binding_column in source_to_binding.items():
                if normalized_scalar(source_row.get(source_column)) != normalized_scalar(
                    request.get(binding_column)
                ):
                    raise AssemblyError(
                        f"project request {side}:{row_id} {binding_column} differs "
                        f"from canonical selected source {source_column}"
                    )

        override_by_row = {
            clean(row["row_id"]): row for row in overrides.to_dict(orient="records")
        }
        for row_id, request in request_by_row.items():
            override = override_by_row[row_id]
            project_errors = validate_project_row(override)
            if project_errors:
                raise AssemblyError(
                    f"project override {side}:{row_id} fails current validator: "
                    f"{project_errors[:5]}"
                )
            for column in (
                "extraction_request_id", "canonical_source_binding_sha256",
                "canonical_source_selected_extraction_request_id",
                "canonical_project_eligibility_status",
                "canonical_source_requested_path",
                "canonical_source_requested_revision",
                "canonical_source_retrieved_resolved_path",
                "canonical_source_retrieved_resolved_revision",
                "canonical_source_retrieved_blob_oid", "canonical_source_sha256",
                "canonical_source_size_bytes", "canonical_matched_entity_start_line",
                "canonical_matched_entity_end_line",
                "canonical_matched_entity_start_byte",
                "canonical_matched_entity_end_byte",
                "canonical_matched_entity_source_sha256",
            ):
                if normalized_scalar(override.get(column)) != normalized_scalar(
                    request.get(column)
                ):
                    raise AssemblyError(
                        f"project override {side}:{row_id} {column} differs from request"
                    )

    membership = read_key_frame(
        Path(specs["predictor_membership"]["path"]),
        ["predictor_row_id", "membership_status", "selected_population_row_id"],
    )
    assert_unique(membership, ["predictor_row_id"], "predictor membership")
    for row in membership.itertuples(index=False):
        selected = clean(row.selected_population_row_id)
        ambiguous = clean(row.membership_status) == "ambiguous_observation"
        if ambiguous and selected:
            raise AssemblyError("ambiguous predictor membership selected a population row")
        if not ambiguous and selected not in row_ids:
            raise AssemblyError("resolved predictor membership is absent from population")


def parse_status_map(value: Any, expected: set[str], label: str) -> dict[str, str]:
    if isinstance(value, Mapping):
        mapping = dict(value)
    else:
        text = clean(value)
        if not text:
            raise AssemblyError(f"{label} is blank")
        try:
            mapping = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AssemblyError(f"{label} is invalid JSON: {exc}") from exc
    if not isinstance(mapping, dict):
        raise AssemblyError(f"{label} is not a JSON object")
    keys = set(map(str, mapping))
    if keys != expected:
        raise AssemblyError(
            f"{label} key mismatch: missing={sorted(expected-keys)}, extra={sorted(keys-expected)}"
        )
    result = {str(key): clean(value) for key, value in mapping.items()}
    if any(not status for status in result.values()):
        raise AssemblyError(f"{label} contains a blank status")
    return result


def load_ledger_and_map(specs: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    ledger_path = Path(specs["ledger"]["path"])
    available = set(pq.ParquetFile(ledger_path).schema_arrow.names)
    columns = sorted((LEDGER_COLUMNS - {"included_in_labelled_analysis"}) & available)
    ledger = pd.read_parquet(ledger_path, columns=columns)
    ledger = ledger[ledger["included_in_extractable_universe"].astype(bool)].copy()
    assert_unique(ledger, ["row_id"], "extractable ledger")
    row_map = pd.read_parquet(Path(specs["row_observation_map"]["path"]))
    assert_unique(row_map, ["row_id"], "row-observation map")
    map_columns = [
        "row_id", "observation_id", "canonical_row_id", "row_count", "duplicate_rank",
        "included_in_labelled_analysis",
    ]
    row_map = row_map[map_columns].rename(columns={
        "row_count": "row_map_observation_row_count",
        "included_in_labelled_analysis": "row_map_included_in_labelled_analysis",
    })
    merged = ledger.merge(row_map, on="row_id", how="left", validate="one_to_one", sort=False)
    if merged["observation_id"].isna().any():
        raise AssemblyError("row-observation map missed extractable ledger rows")
    return merged


def effective_source_side(
    side: str,
    specs: Mapping[str, Mapping[str, Any]],
    inventory: Mapping[str, Any],
    project_ids: Sequence[str],
    metric_languages: Mapping[str, set[str]],
    row_languages: Mapping[str, str],
    success_status: str,
) -> pd.DataFrame:
    source = pd.read_parquet(Path(specs[f"source_{side}"]["path"]))
    assert_unique(source, ["row_id", "source_side"], f"canonical source {side}")
    if set(source["source_side"].astype(str)) != {side}:
        raise AssemblyError(f"canonical source {side} has a wrong source_side")
    source_maps = source["metric_status_map"].tolist()

    project_spec = specs.get(f"project_{side}")
    omitted_project_side = project_spec is None
    if omitted_project_side:
        # Declared under omitted_inputs: this side has no project index, so every
        # project metric stays null and carries its own status below. Never
        # zero-filled, and never backed by a synthesized override table.
        overrides = pd.DataFrame({
            column: pd.Series(dtype="object") for column in
            ["row_id", "source_side", "project_metric_status_map", *project_ids]
        })
    else:
        overrides = pd.read_parquet(Path(project_spec["path"]))
    assert_unique(overrides, ["row_id", "source_side"], f"canonical project {side}")
    if not overrides.empty and set(overrides["source_side"].astype(str)) != {side}:
        raise AssemblyError(f"canonical project {side} has a wrong source_side")
    project_status_by_row = {
        clean(row_id): status
        for row_id, status in zip(
            overrides["row_id"], overrides["project_metric_status_map"], strict=True
        )
    }
    project_values_by_metric = {
        metric: dict(zip(overrides["row_id"].astype(str), overrides[metric], strict=True))
        for metric in project_ids
    }
    project_rows = set(overrides["row_id"].astype(str))

    effective_maps: list[str] = []
    for row_id, selection, raw_map in zip(
        source["row_id"].astype(str), source["selection_status"].astype(str),
        source_maps, strict=True,
    ):
        statuses = parse_status_map(raw_map, set(inventory["source"]), f"source {side}:{row_id}")
        if row_id in project_rows:
            project_map = parse_status_map(
                project_status_by_row[row_id], set(project_ids), f"project {side}:{row_id}"
            )
            statuses.update(project_map)
        else:
            language = clean(row_languages.get(row_id))
            for metric in project_ids:
                if language not in metric_languages[metric]:
                    statuses[metric] = "not_applicable_language"
                elif omitted_project_side:
                    statuses[metric] = "project_index_not_produced_for_side"
                elif selection == success_status:
                    statuses[metric] = "project_override_missing"
                else:
                    statuses[metric] = f"project_prerequisite_{selection or 'missing_selection_status'}"
        effective_maps.append(canonical_json(statuses))

    result_data: dict[str, Any] = {"row_id": source["row_id"].astype(str)}
    for metric in inventory["source"]:
        if metric in project_ids:
            result_data[metric] = source["row_id"].astype(str).map(project_values_by_metric[metric])
        else:
            result_data[metric] = source[metric]
    result_data[f"source_{side}_metric_status_map"] = effective_maps
    result_data[f"source_{side}_parser_metric_status_map"] = source["metric_status_map"].map(
        lambda value: canonical_json(parse_status_map(
            value, set(inventory["source"]), f"source {side} metric status map"
        ))
    )
    result_data[f"source_{side}_project_metric_status_map"] = source["row_id"].astype(str).map(
        lambda row_id: canonical_json(parse_status_map(
            project_status_by_row[row_id], set(project_ids), f"project {side}:{row_id}"
        )) if row_id in project_rows else None
    )
    result_data[f"source_{side}_project_override_present"] = source["row_id"].astype(str).isin(project_rows)

    metric_columns = set(inventory["source"])
    for column in source.columns:
        if column in {"row_id", "metric_status_map"} | metric_columns:
            continue
        result_data[f"source_{side}_{column}"] = source[column]
    for column in overrides.columns:
        if column in {"row_id", "source_side", "project_metric_status_map"} | set(project_ids):
            continue
        mapping = dict(zip(overrides["row_id"].astype(str), overrides[column], strict=True))
        result_data[f"source_{side}_project_{column}"] = source["row_id"].astype(str).map(mapping)
    return pd.DataFrame(result_data, index=source.index)


def merge_metric_family(
    base: pd.DataFrame, path: Path, metrics: Sequence[str], family: str,
) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    assert_unique(frame, ["row_id"], family)
    metric_set = set(metrics)
    renamed: dict[str, str] = {}
    for column in frame.columns:
        if column == "row_id" or column in metric_set:
            continue
        if family == "process" and column.startswith("process_"):
            continue
        if family == "entropy" and column.startswith("entropy_"):
            continue
        if family == "issue" and column.startswith("issue_"):
            continue
        renamed[column] = f"{family}_{column}"
    frame = frame.rename(columns=renamed)
    result = base.merge(frame, on="row_id", how="left", validate="one_to_one", sort=False)
    if result[list(metrics)].isna().all(axis=1).all() and len(result):
        # Families may legitimately be null for many rows, never for every row
        # in a completed 290k-row artifact.
        raise AssemblyError(f"{family} joined but every metric is null")
    return result


def first_existing(frame: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return pd.Series(pd.NA, index=frame.index, dtype="object")


def nonblank(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip().ne("")


def coalesce_issue_identity(frame: pd.DataFrame) -> pd.DataFrame:
    """Publish one canonical issue URL and reject conflicting upstream joins."""
    candidates = [
        name for name in (
            "issue_url_canonical", "issue_url_canonical_x", "issue_url_canonical_y",
        ) if name in frame.columns
    ]
    if not candidates:
        raise AssemblyError("issue artifact exposes no canonical issue URL source column")
    canonical = pd.Series(pd.NA, index=frame.index, dtype="string")
    for name in candidates:
        values = frame[name].astype("string").str.strip().replace("", pd.NA)
        conflict = canonical.notna() & values.notna() & canonical.ne(values)
        if conflict.any():
            sample = frame.loc[conflict, ["row_id", *candidates]].head(5).to_dict("records")
            raise AssemblyError(f"canonical issue URL sources disagree: {sample}")
        canonical = canonical.fillna(values)
    frame["issue_url_canonical"] = canonical

    linked = frame.get(
        "issue_link_status", pd.Series(pd.NA, index=frame.index, dtype="object")
    ).astype("string").eq("ok")
    missing_url = linked & ~nonblank(frame["issue_url_canonical"])
    missing_number = linked & ~nonblank(frame["issue_number"])
    if missing_url.any() or missing_number.any():
        raise AssemblyError(
            "successfully linked issue rows lack canonical URL/number: "
            f"url={int(missing_url.sum())}, number={int(missing_number.sum())}"
        )
    return frame


def build_controls(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame
    result["label_text"] = result["residuality"]
    result["label_binary"] = pd.array(
        result["residuality"].map({"residual": 1, "non_residual": 0}), dtype="Int8"
    )
    result["classification_reason"] = result["label_evidence"].where(
        result["label_evidence"].astype("string").str.len().fillna(0).gt(0), result["label_status"]
    )
    result["split"] = result["released_split"]
    result["repository_url_canonical"] = result["repo_slug"].map(
        lambda value: f"https://github.com/{clean(value)}" if clean(value) else None
    )
    result["observation_commit"] = result["faulty_revision"]
    result["fixed_commit"] = result["fixing_commit_sha"]
    result["path_at_observation"] = result["path"]
    result["entity_qualified_name"] = first_existing(result, [
        "source_faulty_matched_entity_qualified_name",
    ])
    enclosing = first_existing(result, [
        "source_faulty_matched_enclosing_class_qualified_name",
    ])
    result["enclosing_class_qualified_name"] = enclosing
    emitted_kind = first_existing(result, ["source_faulty_matched_entity_kind"])
    derived_kind = pd.Series(
        "function", index=result.index, dtype="string",
    ).where(~nonblank(enclosing), "method")
    result["entity_kind"] = emitted_kind.where(nonblank(emitted_kind), derived_kind)
    result.loc[~nonblank(result["entity_qualified_name"]), "entity_kind"] = pd.NA
    result["faulty_source_sha256"] = first_existing(result, ["source_faulty_source_sha256"])
    result["source_retrieval_status"] = first_existing(result, [
        "source_faulty_source_retrieval_status", "source_faulty_selection_status",
    ])
    result["entity_match_status"] = first_existing(result, [
        "source_faulty_entity_match_status", "source_faulty_selection_status",
    ])
    result["product_extractor_version"] = first_existing(result, [
        "source_faulty_product_extractor_version", "source_faulty_extractor_version",
        "source_faulty_engine_version",
    ])
    result["process_extractor_version"] = first_existing(result, [
        "process_extractor_version",
    ])
    result["entropy_model_manifest"] = first_existing(result, ["entropy_model_id"])
    result["issue_snapshot_manifest"] = first_existing(result, ["issue_snapshot_manifest"])
    return result


def validate_required_controls(
    frame: pd.DataFrame, contract: Mapping[str, Any], pipeline: Mapping[str, Any],
) -> None:
    required = [
        str(value)
        for value in contract.get("controls_and_provenance", {}).get("required", [])
    ]
    if not required:
        raise AssemblyError("paper metric contract has no required control/provenance fields")
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise AssemblyError(f"required control/provenance columns are absent: {missing}")

    violations: list[str] = []

    def require(mask: pd.Series, columns: Sequence[str], condition: str) -> None:
        for column in columns:
            failed = mask & ~nonblank(frame[column])
            if failed.any():
                sample = frame.loc[failed, "row_id"].astype(str).head(5).tolist()
                violations.append(
                    f"{column} blank for {int(failed.sum())} rows where {condition}; sample={sample}"
                )

    all_rows = pd.Series(True, index=frame.index)
    require(all_rows, ["row_id", "language", "classification_reason", "metric_status_map"], "always")
    labelled = frame["label_text"].isin(["residual", "non_residual"])
    require(labelled, ["label_text", "label_binary"], "the canonical label is binary")
    repository_known = nonblank(frame.get(
        "repo_slug", pd.Series(pd.NA, index=frame.index, dtype="object")
    ))
    require(repository_known, ["repository_url_canonical", "project"], "the repository is known")

    success = clean(pipeline.get("selection", {}).get("canonical_success_status"))
    if not success:
        raise AssemblyError("pipeline contract has no canonical source-selection success status")
    faulty_exact = frame["source_faulty_selection_status"].astype("string").eq(success)
    require(faulty_exact, [
        "observation_commit", "entity_qualified_name", "entity_kind",
        "faulty_source_sha256", "source_retrieval_status", "entity_match_status",
        "product_extractor_version",
    ], "faulty source selection is exact")
    fixed_exact = frame["source_fixed_selection_status"].astype("string").eq(success)
    require(fixed_exact, ["fixed_commit", "fixed_source_sha256"], "fixed source selection is exact")

    linked_issue = frame["issue_link_status"].astype("string").eq("ok")
    require(linked_issue, [
        "issue_url_canonical", "issue_number", "issue_snapshot_manifest",
    ], "issue linkage succeeded")
    process_ok = frame["process_status"].astype("string").str.startswith("ok", na=False)
    require(process_ok, ["process_extractor_version"], "process extraction succeeded")
    entropy_ok = frame["entropy_status"].astype("string").str.startswith("ok", na=False)
    require(entropy_ok, ["entropy_model_manifest"], "entropy scoring succeeded")

    if violations:
        raise AssemblyError("required control/provenance validation failed: " + "; ".join(violations))


def combine_metric_statuses(frame: pd.DataFrame, inventory: Mapping[str, Any]) -> pd.Series:
    expected_source = set(inventory["source"])
    expected_process = set(inventory["process"])
    output: list[str] = []
    for row in frame.itertuples(index=False):
        values = row._asdict()
        source = parse_status_map(
            values["source_faulty_metric_status_map"], expected_source,
            f"final source:{values['row_id']}",
        )
        process = parse_status_map(
            values["process_metric_status_map"], expected_process,
            f"final process:{values['row_id']}",
        )
        issue = {
            "issue_time_to_close_days": clean(values.get("issue_time_to_close_status")) or "missing_status",
            "issue_users_to_close": clean(values.get("issue_users_to_close_status")) or "missing_status",
            "issue_avg_developer_experience": clean(
                values.get("issue_avg_developer_experience_status")
            ) or "missing_status",
        }
        statuses = {
            **source,
            "entropy": clean(values.get("entropy_status")) or "missing_status",
            **process,
            **issue,
        }
        if set(statuses) != set(inventory["all"]):
            raise AssemblyError(f"final metric status map is not exhaustive for {values['row_id']}")
        output.append(canonical_json(statuses))
    return pd.Series(output, index=frame.index, dtype="string")


def metric_provenance_map(inventory: Mapping[str, Any], project: Sequence[str]) -> str:
    project_set = set(project)
    mapping: dict[str, str] = {}
    for metric in inventory["source"]:
        mapping[metric] = (
            "canonical_project_metric_overrides_faulty" if metric in project_set
            else "canonical_source_metrics_faulty"
        )
    mapping["entropy"] = "entropy_metrics_project_held_out_fixed_code_kenlm"
    mapping.update({metric: "canonical_process_metrics" for metric in inventory["process"]})
    mapping.update({metric: "issue_lifecycle_metrics_by_row" for metric in inventory["issue"]})
    return canonical_json(mapping)


def assemble_main(
    specs: Mapping[str, Mapping[str, Any]], contract: Mapping[str, Any],
    pipeline: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    inventory = metric_inventory(contract)
    project = project_metrics(pipeline)
    base = load_ledger_and_map(specs)
    row_languages = dict(zip(base["row_id"].astype(str), base["language"].astype(str), strict=True))
    metric_languages = {
        metric: set(map(str, inventory["by_id"][metric].get("languages", []))) for metric in project
    }
    success = str(pipeline["selection"]["canonical_success_status"])
    faulty = effective_source_side(
        "faulty", specs, inventory, project, metric_languages, row_languages, success
    )
    fixed = effective_source_side(
        "fixed", specs, inventory, project, metric_languages, row_languages, success
    )
    assert_exact_keys(faulty["row_id"], set(base["row_id"].astype(str)), "faulty source")
    assert_exact_keys(fixed["row_id"], set(base["row_id"].astype(str)), "fixed source")
    main = base.merge(faulty, on="row_id", how="left", validate="one_to_one", sort=False)
    main = merge_metric_family(main, Path(specs["process"]["path"]), inventory["process"], "process")
    main = merge_metric_family(main, Path(specs["entropy"]["path"]), ["entropy"], "entropy")
    main = merge_metric_family(main, Path(specs["issue"]["path"]), inventory["issue"], "issue")
    main = coalesce_issue_identity(main)
    fixed_hash = dict(zip(fixed["row_id"], first_existing(fixed, ["source_fixed_source_sha256"]), strict=True))
    main["fixed_source_sha256"] = main["row_id"].map(fixed_hash)
    fixed_selection = dict(zip(
        fixed["row_id"], first_existing(fixed, ["source_fixed_selection_status"]), strict=True,
    ))
    main["source_fixed_selection_status"] = main["row_id"].map(fixed_selection)
    main = build_controls(main)
    main["included_in_labelled_analysis"] = main["row_map_included_in_labelled_analysis"].astype(bool)
    main["metric_status_map"] = combine_metric_statuses(main, inventory)
    main["metric_provenance_map"] = metric_provenance_map(inventory, project)
    main["assembly_version"] = ASSEMBLER_VERSION
    validate_required_controls(main, contract, pipeline)
    return main, fixed, inventory, project


def build_observation_view(
    main: pd.DataFrame, observations_path: Path, row_map_path: Path,
) -> pd.DataFrame:
    observations = pd.read_parquet(observations_path)
    assert_unique(observations, ["observation_id"], "observation ledger")
    row_map = pd.read_parquet(row_map_path, columns=["row_id", "observation_id"])
    row_ids_json = row_map.groupby("observation_id", sort=False)["row_id"].agg(
        lambda values: canonical_json(sorted(map(str, values)))
    )
    metadata = observations.rename(columns={
        column: f"observation_{column}"
        for column in observations.columns
        if column not in {"observation_id", "canonical_row_id"}
    })
    metadata["observation_row_ids_json"] = metadata["observation_id"].map(row_ids_json)
    representative = main.drop(
        columns=["observation_id", "canonical_row_id"], errors="ignore"
    )
    selected = metadata.merge(
        representative, left_on="canonical_row_id", right_on="row_id", how="left",
        validate="one_to_one", sort=False,
    )
    if selected["row_id"].isna().any():
        raise AssemblyError("observation ledger selected a missing canonical row")
    selected["residuality"] = selected["observation_residuality"]
    selected["label_text"] = selected["observation_residuality"]
    selected["label_status"] = selected["observation_label_status"]
    selected["label_binary"] = pd.array(
        selected["label_text"].map({"residual": 1, "non_residual": 0}), dtype="Int8"
    )
    selected["included_in_labelled_analysis"] = selected[
        "observation_included_in_labelled_analysis"
    ].astype(bool)
    return selected


def null_metric_payload(inventory: Mapping[str, Any], status: str) -> tuple[dict[str, Any], str]:
    values = {metric: None for metric in inventory["all"]}
    statuses = canonical_json({metric: status for metric in inventory["all"]})
    return values, statuses


def build_predictor_view(
    main: pd.DataFrame, summary_path: Path, candidates_path: Path,
    inventory: Mapping[str, Any],
) -> pd.DataFrame:
    summary = pd.read_parquet(summary_path)
    candidates = pd.read_parquet(candidates_path)
    assert_unique(summary, ["predictor_row_id"], "predictor membership")
    candidate_groups = candidates.groupby("predictor_row_id", sort=False).agg({
        "candidate_population_row_id": lambda values: canonical_json(sorted(set(map(str, values)))),
        "candidate_observation_id": lambda values: canonical_json(sorted(set(map(str, values)))),
    }).rename(columns={
        "candidate_population_row_id": "candidate_population_row_ids_json",
        "candidate_observation_id": "candidate_observation_ids_json",
    })
    summary = summary.merge(
        candidate_groups, left_on="predictor_row_id", right_index=True, how="left",
        validate="one_to_one", sort=False,
    )
    summary["_metric_join_row_id"] = summary["selected_population_row_id"].map(clean)
    ambiguous = summary["membership_status"].eq("ambiguous_observation")
    summary.loc[ambiguous, "_metric_join_row_id"] = pd.NA
    result = summary.merge(
        main, left_on="_metric_join_row_id", right_on="row_id", how="left",
        validate="one_to_one", sort=False, suffixes=("_predictor", ""),
    )
    resolved = ~ambiguous
    if result.loc[resolved, "row_id"].isna().any():
        raise AssemblyError("resolved predictor membership failed to join metrics")
    if result.loc[ambiguous, "row_id"].notna().any():
        raise AssemblyError("ambiguous predictor membership was joined arbitrarily")
    ambiguous_values, ambiguous_status = null_metric_payload(
        inventory, "predictor_membership_ambiguous"
    )
    for metric, value in ambiguous_values.items():
        result.loc[ambiguous, metric] = value
    result.loc[ambiguous, "metric_status_map"] = ambiguous_status
    result.loc[ambiguous, "metric_provenance_map"] = canonical_json({
        metric: "unresolved_predictor_membership" for metric in inventory["all"]
    })
    result.loc[ambiguous, "language"] = "python"
    result.loc[ambiguous, "label_text"] = result.loc[ambiguous, "residuality_predictor"]
    result.loc[ambiguous, "residuality"] = result.loc[ambiguous, "residuality_predictor"]
    result["label_binary"] = pd.array(
        result["residuality_predictor"].map({"residual": 1, "non_residual": 0}), dtype="Int8"
    )
    result["predictor_metric_join_status"] = "ok_unique_population_lineage"
    result.loc[ambiguous, "predictor_metric_join_status"] = "ambiguous_population_observation"
    result = result.drop(columns=["_metric_join_row_id"])
    return result.sort_values("predictor_native_index", kind="stable").reset_index(drop=True)


def build_repair_views(
    main: pd.DataFrame, fixed: pd.DataFrame, observations: pd.DataFrame,
    inventory: Mapping[str, Any], pipeline: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    faulty_pair_provenance = [
        "source_faulty_selected_extraction_request_id",
        "source_faulty_source_input_locator", "source_faulty_source_sha256",
        "source_faulty_matched_entity_qualified_name",
        "source_faulty_matched_enclosing_class_qualified_name",
        "source_faulty_matched_entity_start_line", "source_faulty_matched_entity_end_line",
        "source_faulty_matched_entity_start_byte", "source_faulty_matched_entity_end_byte",
        "source_faulty_matched_entity_source_sha256",
    ]
    fixed_pair_provenance = [
        "source_fixed_selected_extraction_request_id",
        "source_fixed_source_input_locator", "source_fixed_source_sha256",
        "source_fixed_matched_entity_qualified_name",
        "source_fixed_matched_enclosing_class_qualified_name",
        "source_fixed_matched_entity_start_line", "source_fixed_matched_entity_end_line",
        "source_fixed_matched_entity_start_byte", "source_fixed_matched_entity_end_byte",
        "source_fixed_matched_entity_source_sha256",
    ]
    control_columns = [
        column for column in (
            "row_id", "observation_id", "language", "residuality", "label_text", "label_binary",
            "label_status", "repo_slug", "project", "observation_commit", "fixed_commit",
            "path_at_observation", "entity_qualified_name", "source_faulty_selection_status",
            "source_faulty_metric_status_map", "entropy", "entropy_fixed",
            "entropy_repair_delta", "entropy_status", "entropy_fixed_status", "entropy_model_id",
            *faulty_pair_provenance,
        ) if column in main.columns
    ]
    repair = main[control_columns].copy()
    fixed_columns = [
        "row_id", "source_fixed_selection_status", "source_fixed_metric_status_map",
        *(column for column in fixed_pair_provenance if column in fixed.columns),
        *inventory["repair"],
    ]
    fixed_subset = fixed[fixed_columns].rename(columns={
        metric: f"__fixed_{metric}" for metric in inventory["repair"]
    })
    repair = repair.merge(fixed_subset, on="row_id", how="left", validate="one_to_one", sort=False)
    success = str(pipeline["selection"]["canonical_success_status"])
    eligible = repair["source_faulty_selection_status"].eq(success) & repair[
        "source_fixed_selection_status"
    ].eq(success)
    repair["repair_pair_status"] = "ineligible_source_pair"
    repair.loc[eligible, "repair_pair_status"] = "eligible_exact_faulty_fixed_pair"
    required_pair_provenance = [
        *[column for column in faulty_pair_provenance if column != "source_faulty_matched_enclosing_class_qualified_name"],
        *[column for column in fixed_pair_provenance if column != "source_fixed_matched_enclosing_class_qualified_name"],
    ]
    absent_pair_columns = sorted(set(required_pair_provenance) - set(repair.columns))
    if absent_pair_columns:
        raise AssemblyError(f"repair pair provenance columns are absent: {absent_pair_columns}")
    for column in required_pair_provenance:
        missing = eligible & ~nonblank(repair[column])
        if missing.any():
            raise AssemblyError(
                f"eligible repair pairs lack {column}: {int(missing.sum())} rows; "
                f"sample={repair.loc[missing, 'row_id'].head(5).astype(str).tolist()}"
            )

    lineage_columns = [
        "row_id", "source_faulty_selection_status", "source_fixed_selection_status",
        *faulty_pair_provenance, *fixed_pair_provenance,
    ]
    repair["repair_pair_lineage_key"] = [
        hashlib.sha256(canonical_json({
            column: clean(values.get(column)) for column in lineage_columns
        }).encode("utf-8")).hexdigest()
        for values in repair[lineage_columns].to_dict(orient="records")
    ]

    repair_values: dict[str, pd.Series] = {}
    metric_inputs_present: dict[str, Any] = {}
    for metric in inventory["repair"]:
        faulty_column = main[metric]
        fixed_column = repair[f"__fixed_{metric}"]
        faulty_number = pd.to_numeric(faulty_column, errors="coerce")
        fixed_number = pd.to_numeric(fixed_column, errors="coerce")
        signed = fixed_number - faulty_number
        repair_values[f"{metric}_faulty"] = faulty_column
        repair_values[f"{metric}_fixed"] = fixed_column
        repair_values[f"delta_{metric}_signed"] = signed
        repair_values[f"delta_{metric}_absolute"] = signed.abs()
        metric_inputs_present[metric] = (faulty_number.notna() & fixed_number.notna()).to_numpy()
    repair = pd.concat([repair, pd.DataFrame(repair_values, index=repair.index)], axis=1)

    status_maps: list[str] = []
    for position, (row_id, faulty_raw, fixed_raw) in enumerate(zip(
        repair["row_id"], repair["source_faulty_metric_status_map"],
        repair["source_fixed_metric_status_map"], strict=True,
    )):
        faulty_status = parse_status_map(
            faulty_raw, set(inventory["source"]), f"repair faulty:{row_id}",
        )
        fixed_status = parse_status_map(
            fixed_raw, set(inventory["source"]), f"repair fixed:{row_id}",
        )
        output_status: dict[str, str] = {}
        for metric in inventory["repair"]:
            if metric_inputs_present[metric][position]:
                delta_status = (
                    "ok" if faulty_status[metric] == "ok" and fixed_status[metric] == "ok"
                    else f"computed_with_status_faulty={faulty_status[metric]};fixed={fixed_status[metric]}"
                )
            else:
                delta_status = (
                    f"input_unavailable_faulty={faulty_status[metric]};fixed={fixed_status[metric]}"
                )
            output_status[f"{metric}_faulty"] = faulty_status[metric]
            output_status[f"{metric}_fixed"] = fixed_status[metric]
            output_status[f"delta_{metric}_signed"] = delta_status
            output_status[f"delta_{metric}_absolute"] = delta_status
        status_maps.append(canonical_json(output_status))
    entropy_status_maps = [canonical_json({
        "entropy_faulty": clean(faulty_status) or "missing_status",
        "entropy_fixed": clean(fixed_status) or "missing_status",
        "delta_entropy_signed": (
            "ok" if clean(faulty_status) == "ok" and clean(fixed_status) == "ok"
            else f"input_status_faulty={clean(faulty_status) or 'missing'};fixed={clean(fixed_status) or 'missing'}"
        ),
        "delta_entropy_absolute": (
            "ok" if clean(faulty_status) == "ok" and clean(fixed_status) == "ok"
            else f"input_status_faulty={clean(faulty_status) or 'missing'};fixed={clean(fixed_status) or 'missing'}"
        ),
    }) for faulty_status, fixed_status in zip(
        repair.get("entropy_status", pd.Series(pd.NA, index=repair.index)),
        repair.get("entropy_fixed_status", pd.Series(pd.NA, index=repair.index)), strict=True,
    )]
    repair = pd.concat([repair, pd.DataFrame({
        "repair_metric_status_map": status_maps,
        "repair_metric_provenance": canonical_json({
            "faulty": "canonical_source_and_project_metrics_faulty",
            "fixed": "canonical_source_and_project_metrics_fixed",
            "delta_formula": "fixed_minus_faulty_and_absolute_value",
        }),
        "entropy_faulty": repair.get("entropy"),
        "delta_entropy_signed": repair.get("entropy_repair_delta"),
        "delta_entropy_absolute": repair.get("entropy_repair_delta").abs(),
        "entropy_repair_status_map": entropy_status_maps,
    }, index=repair.index)], axis=1)
    repair = repair.drop(columns=[f"__fixed_{metric}" for metric in inventory["repair"]])

    observation_keys = observations[[
        "observation_id", "canonical_row_id", "included_in_labelled_analysis",
        "language", "residuality", "label_text", "label_binary", "label_status",
    ]].copy()
    canonical_repairs = observation_keys.merge(
        repair, left_on="canonical_row_id", right_on="row_id", how="left",
        validate="one_to_one", sort=False, suffixes=("_observation", ""),
    )
    clean_pairs = canonical_repairs[
        canonical_repairs["included_in_labelled_analysis"].astype(bool)
        & canonical_repairs["repair_pair_status"].eq("eligible_exact_faulty_fixed_pair")
    ].copy()
    clean_pairs["language"] = clean_pairs["language_observation"]
    clean_pairs["residuality"] = clean_pairs["residuality_observation"]
    clean_pairs["label_text"] = clean_pairs["label_text_observation"]
    clean_pairs["label_binary"] = clean_pairs["label_binary_observation"]
    clean_pairs["label_status"] = clean_pairs["label_status_observation"]
    return repair, clean_pairs


def metric_coverage(
    frame: pd.DataFrame, view: str, inventory: Mapping[str, Any],
) -> list[dict[str, Any]]:
    counters: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    group_rows: Counter[tuple[str, str]] = Counter()
    for language, label, raw_map in zip(
        frame["language"], frame["label_text"], frame["metric_status_map"], strict=True,
    ):
        group = (clean(language) or "missing", clean(label) or "missing")
        group_rows[group] += 1
        statuses = parse_status_map(raw_map, set(inventory["all"]), f"coverage:{view}")
        for metric, status in statuses.items():
            counters[(group[0], group[1], metric)][status] += 1
    non_null: dict[tuple[str, str, str], int] = {}
    grouped = frame.groupby(["language", "label_text"], dropna=False, sort=True)
    for metric in inventory["all"]:
        counts = grouped[metric].count()
        for (language, label), count in counts.items():
            non_null[(clean(language) or "missing", clean(label) or "missing", metric)] = int(count)
    rows: list[dict[str, Any]] = []
    for (language, label), population_rows in sorted(group_rows.items()):
        for metric in inventory["all"]:
            statuses = counters[(language, label, metric)]
            present = non_null.get((language, label, metric), 0)
            definition = inventory["by_id"][metric]
            rows.append({
                "population_view": view,
                "language": language,
                "label_text": label,
                "metric_id": metric,
                "metric_level": definition.get("level"),
                "metric_family": definition.get("family"),
                "rows": population_rows,
                "value_non_null": present,
                "value_missing": population_rows - present,
                "value_coverage_fraction": present / population_rows if population_rows else None,
                "ok_status_rows": sum(value for status, value in statuses.items() if status.startswith("ok")),
                "status_counts_json": canonical_json(dict(sorted(statuses.items()))),
            })
    return rows


def view_count_rows(name: str, frame: pd.DataFrame) -> list[dict[str, Any]]:
    result = [{
        "view": name, "language": "all", "label_text": "all", "rows": len(frame),
        "unique_row_ids": int(frame["row_id"].nunique()) if "row_id" in frame else None,
        "unique_observation_ids": int(frame["observation_id"].nunique()) if "observation_id" in frame else None,
    }]
    if "language" not in frame or "label_text" not in frame:
        return result
    for (language, label), group in frame.groupby(["language", "label_text"], dropna=False, sort=True):
        result.append({
            "view": name, "language": clean(language) or "missing",
            "label_text": clean(label) or "missing", "rows": len(group),
            "unique_row_ids": int(group["row_id"].nunique()) if "row_id" in group else None,
            "unique_observation_ids": (
                int(group["observation_id"].nunique()) if "observation_id" in group else None
            ),
        })
    return result


def parquet_description(path: Path) -> dict[str, Any]:
    parquet = pq.ParquetFile(path)
    return {
        "path": str(path), "rows": parquet.metadata.num_rows,
        "sha256": sha256_file(path),
        "columns": [
            {"name": field.name, "type": str(field.type), "nullable": field.nullable}
            for field in parquet.schema_arrow
        ],
    }


def assert_outputs_absent(paths: Mapping[str, Path], force: bool) -> None:
    material_outputs = [
        path for name, path in paths.items()
        if name not in {"preflight", "preflight_manifest"}
    ]
    existing = [path for path in material_outputs if path.exists()]
    if existing and not force:
        raise AssemblyError(
            "refusing to replace existing final outputs without --force: "
            + ", ".join(map(str, existing[:8]))
        )


def assemble(config_path: Path = DEFAULT_CONFIG, *, force: bool = False) -> dict[str, Any]:
    config, root, contract, pipeline = load_configuration(config_path)
    report = preflight(config_path, deep=True)
    outputs = output_paths(config, root)
    write_preflight_artifacts(report, outputs["preflight"], outputs["preflight_manifest"])
    if not report["ready_to_assemble"]:
        raise AssemblyError(
            f"completion gate failed with {report['failed_or_missing_count']} missing/failed checks; "
            f"see {outputs['preflight']}"
        )
    assert_outputs_absent(outputs, force)
    specs = artifact_paths(config, root)
    main, fixed, inventory, project = assemble_main(specs, contract, pipeline)
    observations = build_observation_view(
        main, Path(specs["observations"]["path"]), Path(specs["row_observation_map"]["path"])
    )
    clean_unified = observations[observations["included_in_labelled_analysis"].astype(bool)].copy()
    language_frames: dict[str, pd.DataFrame] = {}
    for name, languages in config["language_views"].items():
        language_frames[name] = clean_unified[clean_unified["language"].isin(languages)].copy()
    predictor = build_predictor_view(
        main, Path(specs["predictor_membership"]["path"]),
        Path(specs["predictor_candidates"]["path"]), inventory,
    )
    repair, clean_repairs = build_repair_views(main, fixed, observations, inventory, pipeline)

    expected = config["population_snapshot"]
    cardinalities = {
        "row_preserving": len(main), "observation_deduplicated": len(observations),
        "clean_unified": len(clean_unified), "predictor": len(predictor),
        "repair_by_row": len(repair), "repair_clean_pairs": len(clean_repairs),
        **{f"clean_{name}": len(frame) for name, frame in language_frames.items()},
    }
    if cardinalities["row_preserving"] != int(expected["extractable_rows"]):
        raise AssemblyError("assembled row-preserving cardinality drift")
    if cardinalities["observation_deduplicated"] != int(expected["observation_rows"]):
        raise AssemblyError("assembled observation cardinality drift")
    if cardinalities["clean_unified"] != int(expected["clean_labelled_observations"]):
        raise AssemblyError("assembled clean-label cardinality drift")
    if cardinalities["predictor"] != int(expected["predictor_rows"]):
        raise AssemblyError("assembled predictor cardinality drift")
    if not main["row_id"].is_unique or not observations["observation_id"].is_unique:
        raise AssemblyError("final stable identifiers are not unique")

    atomic_parquet(main, outputs["row_preserving"])
    atomic_parquet(observations, outputs["observation_deduplicated"])
    atomic_parquet(clean_unified, outputs["clean_unified"])
    atomic_parquet(language_frames["c_cpp"], outputs["clean_c_cpp"])
    atomic_parquet(language_frames["java"], outputs["clean_java"])
    atomic_parquet(language_frames["python"], outputs["clean_python"])
    atomic_parquet(predictor, outputs["predictor"])
    atomic_parquet(repair, outputs["repair_by_row"])
    atomic_parquet(clean_repairs, outputs["repair_clean_pairs"])

    coverage_rows: list[dict[str, Any]] = []
    for name, frame in (
        ("row_preserving_all", main),
        ("clean_labelled_observations", clean_unified),
        ("python_predictor_exact", predictor),
    ):
        coverage_rows.extend(metric_coverage(frame, name, inventory))
    coverage = pd.DataFrame(coverage_rows).sort_values(
        ["population_view", "language", "label_text", "metric_id"], kind="stable"
    )
    atomic_csv(coverage, outputs["coverage"])

    count_rows: list[dict[str, Any]] = []
    for name, frame in (
        ("row_preserving", main), ("observation_deduplicated", observations),
        ("clean_unified", clean_unified), ("clean_c_cpp", language_frames["c_cpp"]),
        ("clean_java", language_frames["java"]), ("clean_python", language_frames["python"]),
        ("predictor", predictor), ("repair_by_row", repair),
        ("repair_clean_pairs", clean_repairs),
    ):
        count_rows.extend(view_count_rows(name, frame))
    atomic_csv(pd.DataFrame(count_rows), outputs["view_counts"])

    parquet_names = [
        "row_preserving", "observation_deduplicated", "clean_unified", "clean_c_cpp",
        "clean_java", "clean_python", "predictor", "repair_by_row", "repair_clean_pairs",
    ]
    descriptions = {name: parquet_description(outputs[name]) for name in parquet_names}
    schema_document = {
        "schema_version": 1,
        "created_at_utc": utcnow(),
        "stable_keys": {
            "row_preserving": "row_id", "observation_deduplicated": "observation_id",
            "predictor": "predictor_row_id", "repair_by_row": "row_id",
        },
        "metric_inventory": {
            "source": inventory["source"], "process": inventory["process"],
            "entropy": inventory["entropy"], "issue": inventory["issue"],
            "repair_base": inventory["repair"], "project_overrides": project,
        },
        "status_maps": {
            "metric_status_map": "JSON object with exactly the 89 paper-union metric IDs",
            "metric_provenance_map": "JSON object mapping each metric ID to its custom provider",
            "repair_metric_status_map": "JSON object with faulty/fixed/signed/absolute status per 23 repair metrics",
            "null_policy": "null is never converted to numeric zero",
        },
        "coverage_columns": [
            {"name": column, "dtype": str(dtype)} for column, dtype in coverage.dtypes.items()
        ],
        "datasets": descriptions,
    }
    atomic_text(outputs["schema"], json.dumps(schema_document, indent=2, sort_keys=True) + "\n")

    input_manifest = {
        name: {"path": str(spec["path"]), "sha256": sha256_file(Path(spec["path"]))}
        for name, spec in specs.items()
    }
    output_manifest = {
        **{name: {
            "path": str(outputs[name]), "rows": descriptions[name]["rows"],
            "sha256": descriptions[name]["sha256"],
        } for name in parquet_names},
        "schema": {"path": str(outputs["schema"]), "sha256": sha256_file(outputs["schema"])},
        "coverage": {
            "path": str(outputs["coverage"]), "rows": len(coverage),
            "sha256": sha256_file(outputs["coverage"]),
        },
        "view_counts": {
            "path": str(outputs["view_counts"]), "rows": len(count_rows),
            "sha256": sha256_file(outputs["view_counts"]),
        },
    }
    manifest = {
        "stage": "08_final_dataset_assembly", "complete": True,
        "created_at_utc": utcnow(), "assembler_version": ASSEMBLER_VERSION,
        "generated_by": str(SCRIPT), "generated_by_sha256": sha256_file(SCRIPT),
        "configuration": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "omitted_inputs": report.get("omitted_inputs", []),
        "contracts": {
            "paper_metric_union_sha256": report["metric_contract_sha256"],
            "metric_pipeline_artifacts_sha256": report["pipeline_contract_sha256"],
        },
        "inputs": input_manifest, "outputs": output_manifest,
        "source_metric_provenance": report.get("source_metric_provenance", {}),
        "end_to_end_metric_provenance": report.get(
            "end_to_end_metric_provenance", {}
        ),
        "counts": cardinalities,
        "invariants": {
            "preflight_ready": True, "row_id_unique": True,
            "observation_id_unique": True, "predictor_rows_preserved": True,
            "predictor_ambiguous_membership_not_selected": True,
            "unknown_and_conflicting_labels_excluded_only_from_clean_views": True,
            "project_metrics_populated_only_by_project_override_artifacts": True,
            "reviewed_custom_source_provenance_verified": report["policy"].get(
                "reviewed_custom_source_provenance_verified"
            ) is True,
            "end_to_end_custom_metric_provenance_verified": report["policy"].get(
                "end_to_end_custom_metric_provenance_verified"
            ) is True,
            "released_numeric_metrics_used": report["policy"].get(
                "released_numeric_metrics_used"
            ),
            "understand_used": report["policy"].get("understand_used"),
            "numeric_missing_values_zero_filled": False,
            "all_metric_status_maps_have_exact_union_keys": True,
        },
    }
    atomic_text(outputs["manifest"], json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    subparsers = result.add_subparsers(dest="command", required=True)
    pre = subparsers.add_parser("preflight", help="report completion-gate gaps without assembling")
    pre.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    pre.add_argument("--no-deep", action="store_true", help="skip relational key checks")
    pre.add_argument("--report", type=Path)
    build = subparsers.add_parser("assemble", help="assemble only after the full preflight passes")
    build.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    build.add_argument("--force", action="store_true", help="replace an earlier complete output set")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "preflight":
        report = preflight(args.config, deep=not args.no_deep)
        config, root, _, _ = load_configuration(args.config)
        report_path = args.report or output_paths(config, root)["preflight"]
        write_preflight_artifacts(
            report, report_path, output_paths(config, root)["preflight_manifest"]
        )
        print(canonical_json({
            "ready_to_assemble": report["ready_to_assemble"],
            "failed_or_missing_count": report["failed_or_missing_count"],
            "report": str(report_path),
        }))
        return 0 if report["ready_to_assemble"] else 2
    manifest = assemble(args.config, force=args.force)
    print(canonical_json({
        "complete": manifest["complete"], "counts": manifest["counts"],
        "manifest": str(output_paths(load_configuration(args.config)[0], load_configuration(args.config)[1])["manifest"]),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
