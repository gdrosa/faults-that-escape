from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml


EXPERIMENT = Path(__file__).resolve().parents[1]
SCRIPTS = EXPERIMENT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import assemble_final_datasets as assembler  # noqa: E402
from canonical_source_binding import (  # noqa: E402
    binding_from_selection,
    binding_sha256,
)
from project_source_index import ENGINE_VERSION as PROJECT_ENGINE_VERSION  # noqa: E402
from process_metrics import (  # noqa: E402
    DEFAULT_METRIC_CONTRACT as PROCESS_METRIC_CONTRACT,
    DEFAULT_SEMANTICS as PROCESS_SEMANTICS,
    ENTITY_LINEAGE_POLICY as PROCESS_ENTITY_LINEAGE_POLICY,
    EXTRACTOR_ID as PROCESS_EXTRACTOR_ID,
    EXTRACTOR_VERSION as PROCESS_EXTRACTOR_VERSION,
    FILE_RENAME_POLICY as PROCESS_FILE_RENAME_POLICY,
    HISTORY_SCOPE_POLICY as PROCESS_HISTORY_SCOPE_POLICY,
    MERGE_POLICY as PROCESS_MERGE_POLICY,
    SCRIPT as PROCESS_ENGINE,
    SOURCE_BYTES_POLICY as PROCESS_SOURCE_BYTES_POLICY,
    TMS_POLICY as PROCESS_TMS_POLICY,
)


def write_parquet(root: Path, relative: str, rows: list[dict[str, Any]]) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(
    root: Path, relative: str, paths: list[Path], *, complete: bool | None = True,
    project_rows: int | None = None, temporal_manifest: Path | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "stage": "fixture",
        "outputs": {
            f"artifact_{index}": {
                "path": str(path), "rows": len(pd.read_parquet(path)), "sha256": digest(path),
            }
            for index, path in enumerate(paths)
        },
    }
    if complete is not None:
        payload["complete"] = complete
    if project_rows is not None:
        payload["counts"] = {
            "request_rows": project_rows, "output_rows": project_rows,
            "unique_row_side_count": project_rows, "missing_request_rows": 0,
            "duplicate_row_side_count": 0,
        }
        if temporal_manifest is not None:
            payload["complete_temporal_index_required"] = True
            payload["temporal_index_incomplete_output_rows"] = 0
            payload["temporal_index_manifest"] = {
                "path": str(temporal_manifest), "sha256": digest(temporal_manifest),
            }
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_project_manifest(
    root: Path, relative: str, *, project: Path, requests: Path,
    temporal_manifest: Path,
) -> Path:
    consolidator = EXPERIMENT / "scripts/consolidate_project_metrics.py"
    project_engine = EXPERIMENT / "scripts/project_source_index.py"
    validator = EXPERIMENT / "scripts/validate_project_metric_shards.py"
    rows = len(pd.read_parquet(requests))
    payload = {
        "schema_version": 2,
        "engine": "consolidate_project_metrics",
        "complete": True,
        "request_rows": rows,
        "output_rows": rows,
        "unique_row_side_count": rows,
        "missing_request_rows": 0,
        "duplicate_row_side_count": 0,
        "validation_error_count": 0,
        "worker_signature_error_rows": 0,
        "complete_temporal_index_required": True,
        "temporal_index_incomplete_output_rows": 0,
        "temporal_index_manifest": {
            "path": str(temporal_manifest), "sha256": digest(temporal_manifest),
        },
        "inputs": {
            "requests": {"path": str(requests), "sha256": digest(requests)},
        },
        "output": {"path": str(project), "sha256": digest(project)},
        "implementation": {
            "path": str(consolidator), "sha256": digest(consolidator),
        },
        "project_engine": {
            "path": str(project_engine), "sha256": digest(project_engine),
            "engine_version": PROJECT_ENGINE_VERSION,
        },
        "validator": {"path": str(validator), "sha256": digest(validator)},
        "invariants": {
            "output_rows_bind_exact_canonical_request_identity": True,
            "eligible_rows_require_complete_source_and_temporal_proofs": True,
            "terminal_rows_are_explicit_nulls_with_signed_worker_identity": True,
        },
    }
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_process_manifest(
    root: Path, relative: str, *, process: Path, ledger: Path,
    entity_map: Path, entity_manifest: Path,
) -> Path:
    consolidator = EXPERIMENT / "scripts/consolidate_process_metrics.py"
    frozen_preflight = root / "manifests/process_input_schema_preflight.json"
    frozen_preflight.write_text(json.dumps({"complete": True}), encoding="utf-8")
    shard = root / "data/interim/process_fixture_shard.parquet"
    shard.parent.mkdir(parents=True, exist_ok=True)
    pd.read_parquet(process).to_parquet(shard, index=False)
    shard_manifest = root / "manifests/process_fixture_shard.json"
    shard_manifest.write_text(json.dumps({
        "complete": True, "output_parquet_sha256": digest(shard),
    }), encoding="utf-8")
    rows = len(pd.read_parquet(process))
    columns = list(pd.read_parquet(process).columns)
    payload = {
        "schema_version": 1,
        "engine": "consolidate_process_metrics",
        "stage": "canonical_process_metrics",
        "complete": True,
        "expected_rows": rows,
        "counts": {"rows": rows, "unique_row_ids": rows, "shards": 1},
        "inputs": {
            "ledger": {"path": str(ledger), "sha256": digest(ledger), "rows": rows},
            "entity_map": {
                "path": str(entity_map), "sha256": digest(entity_map), "rows": rows,
                "manifest_path": str(entity_manifest),
                "manifest_sha256": digest(entity_manifest),
            },
            "assembly_preflight": {
                "path": str(frozen_preflight), "sha256": digest(frozen_preflight),
            },
            "shards": [{
                "index": 0, "rows": rows, "path": str(shard),
                "sha256": digest(shard), "manifest_path": str(shard_manifest),
                "manifest_sha256": digest(shard_manifest),
            }],
        },
        "contracts": {
            "process_metric_count": 25,
            "required_column_count": len(columns),
            "semantics_sha256": digest(PROCESS_SEMANTICS),
            "metric_contract_sha256": digest(PROCESS_METRIC_CONTRACT),
            "semantic_policies": {
                "history_scope": PROCESS_HISTORY_SCOPE_POLICY,
                "merge": PROCESS_MERGE_POLICY,
                "entity_lineage": PROCESS_ENTITY_LINEAGE_POLICY,
                "file_rename": PROCESS_FILE_RENAME_POLICY,
                "source_bytes": PROCESS_SOURCE_BYTES_POLICY,
                "tms": PROCESS_TMS_POLICY,
                "bug_classifier": "bug-message-v1",
            },
        },
        "implementations": {
            "consolidator": {
                "path": str(consolidator), "sha256": digest(consolidator),
            },
            "extractor": {"path": str(PROCESS_ENGINE), "sha256": digest(PROCESS_ENGINE)},
        },
        "outputs": {
            "canonical_process_metrics": {
                "path": str(process), "sha256": digest(process), "rows": rows,
                "columns": columns,
            },
        },
        "invariants": {
            "exact_expected_row_ids_once": True,
            "path_key_shard_assignment_verified": True,
            "all_25_metric_statuses_explicit": True,
            "null_value_status_consistency_verified": True,
            "algebraic_metric_invariants_verified": True,
            "entity_map_hash_bound_on_every_row": True,
            "entity_map_manifest_complete_and_hash_verified": True,
            "history_mode_path_replay_only": True,
            "frozen_semantic_policy_columns_verified_on_every_row": True,
            "cross_cutoff_derivation_disabled": True,
            "canonical_name_snippet_fallback_forbidden": True,
            "integrity_failure_statuses_absent": True,
            "understand_used": False,
            "released_numeric_metrics_used": False,
        },
    }
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_exact_entropy_manifest(
    root: Path, relative: str, entropy: Path, *, source_paths: dict[str, Path],
    source_manifests: dict[str, Path], fold_assignments: Path,
) -> Path:
    semantics = EXPERIMENT / "config/entropy_metric_semantics.yaml"
    pipeline = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
    exact_script = EXPERIMENT / "scripts/entropy_metrics_exact_sources.py"
    normalizer_script = EXPERIMENT / "scripts/entropy_metrics.py"
    protocol = yaml.safe_load(semantics.read_text())["protocol"]
    folds = int(protocol["folds"])
    assignment_frame = pd.read_parquet(fold_assignments)
    assignment_frame["row_id"] = assignment_frame["row_id"].astype(str)
    entropy_frame = pd.read_parquet(entropy)
    entropy_frame["row_id"] = entropy_frame["row_id"].astype(str)
    implementation = {
        str(exact_script): digest(exact_script),
        str(normalizer_script): digest(normalizer_script),
    }
    source_bindings = {
        side: {
            "path": str(source_paths[side]), "sha256": digest(source_paths[side]),
            "manifest_path": str(source_manifests[side]),
            "manifest_sha256": digest(source_manifests[side]),
            "canonical_success_status": "selected_unique_exact",
        }
        for side in ("faulty", "fixed")
    }
    fold_binding = {
        "path": str(fold_assignments), "sha256": digest(fold_assignments),
        "rows": len(assignment_frame),
    }
    protocol_binding = {"path": str(semantics), "sha256": digest(semantics)}
    normalization_runtime = {"fixture": "normalization-runtime-v1"}
    runtime = {"fixture": "kenlm-runtime-v1"}
    parameters = {
        "folds": folds, "seed": int(protocol["seed"]),
        "order": int(protocol["order"]),
        "percentile": float(protocol["percentile"]), "memory": "fixture",
        "split_unit": protocol["split_unit"],
        "model_partition": protocol["model_partition"],
        "training_side": protocol["training_side"],
    }

    prepared_exact_entities = {}
    prepared_sha_by_language = {}
    preparation_identity_by_language = {}
    for language in ("cpp", "java", "python"):
        prepared = assignment_frame.loc[
            assignment_frame["language"].eq(language),
            ["row_id", "language", "repo_slug", "entropy_fold"],
        ].sort_values("row_id", kind="stable").rename(columns={"entropy_fold": "fold"})
        prepared_path = root / f"prepared/{language}.parquet"
        prepared_path.parent.mkdir(parents=True, exist_ok=True)
        prepared.to_parquet(prepared_path, index=False)
        prepared_sha = digest(prepared_path)
        preparation_identity = assembler.entropy_identity_hash({
            "engine": "entropy_metrics_exact_sources", "language": language,
            "canonical_sources": source_bindings,
            "fold_assignment": fold_binding, "protocol": protocol_binding,
            "canonical_success_status": "selected_unique_exact",
            "normalization_runtime": normalization_runtime,
            "implementation": implementation,
        })
        prepared_manifest_path = root / f"prepared/{language}.json"
        prepared_manifest_path.write_text(json.dumps({
            "complete": True, "stage": "exact_entity_source_preparation",
            "language": language, "preparation_identity": preparation_identity,
            "rows": len(prepared), "implementation": implementation,
            "normalization_runtime": normalization_runtime,
            "output": {
                "path": str(prepared_path), "sha256": prepared_sha,
                "rows": len(prepared),
            },
        }), encoding="utf-8")
        prepared_exact_entities[language] = {
            "path": str(prepared_path), "sha256": prepared_sha,
            "manifest_path": str(prepared_manifest_path),
            "manifest_sha256": digest(prepared_manifest_path),
            "rows": len(prepared), "status_counts": {},
            "preparation_identity": preparation_identity,
        }
        prepared_sha_by_language[language] = prepared_sha
        preparation_identity_by_language[language] = preparation_identity

    fold_identities = {}
    for language in ("cpp", "java", "python"):
        for fold in range(folds):
            fold_row_ids = assignment_frame.loc[
                assignment_frame["language"].eq(language)
                & assignment_frame["entropy_fold"].eq(fold), "row_id",
            ].sort_values(kind="stable").astype(str).tolist()
            test_ids_sha256 = hashlib.sha256(
                ("\n".join(fold_row_ids) + "\n").encode("utf-8")
            ).hexdigest()
            fold_identities[(language, fold)] = assembler.entropy_identity_hash({
                "preparation_identity": preparation_identity_by_language[language],
                "prepared_sha256": prepared_sha_by_language[language],
                "runtime": runtime, "language": language, "fold": fold,
                "parameters": parameters, "test_row_ids_sha256": test_ids_sha256,
                "implementation": implementation,
            })
    assigned = assignment_frame.set_index("row_id")
    entropy_frame["entropy_model_id"] = [
        fold_identities[(
            str(assigned.at[row_id, "language"]),
            int(assigned.at[row_id, "entropy_fold"]),
        )]
        for row_id in entropy_frame["row_id"]
    ]
    entropy_frame.to_parquet(entropy, index=False)

    fold_models = []
    for language in ("cpp", "java", "python"):
        for fold in range(folds):
            model = root / f"models/{language}/fold-{fold:02d}.binary"
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_bytes(f"fixture-{language}-{fold}".encode())
            fold_identity = fold_identities[(language, fold)]
            fold_row_ids = assignment_frame.loc[
                assignment_frame["language"].eq(language)
                & assignment_frame["entropy_fold"].eq(fold),
                "row_id",
            ].sort_values(kind="stable").astype(str).tolist()
            fold_rows = root / f"folds/{language}/fold-{fold:02d}.parquet"
            fold_rows.parent.mkdir(parents=True, exist_ok=True)
            entropy_frame.loc[
                entropy_frame["row_id"].astype(str).isin(set(fold_row_ids))
            ].sort_values("row_id", kind="stable").to_parquet(fold_rows, index=False)
            fold_manifest = root / f"models/{language}/fold-{fold:02d}.json"
            fold_manifest.write_text(json.dumps({
                "complete": True, "stage": "exact_entity_entropy_fold",
                "language": language, "fold": fold,
                "fold_identity": fold_identity,
                "preparation_identity": preparation_identity_by_language[language],
                "prepared_sha256": prepared_sha_by_language[language],
                "parameters": parameters,
                "outputs": {
                    "model": {"path": str(model), "sha256": digest(model)},
                    "rows": {
                        "path": str(fold_rows), "sha256": digest(fold_rows),
                        "rows": len(fold_row_ids),
                    },
                },
            }), encoding="utf-8")
            fold_models.append({
                "language": language, "fold": fold,
                "fold_identity": fold_identity,
                "manifest_path": str(fold_manifest),
                "manifest_sha256": digest(fold_manifest),
                "model": {"path": str(model), "sha256": digest(model)},
            })
    payload = {
        "schema_version": 2,
        "engine": "entropy_metrics_exact_sources",
        "stage": "canonical_exact_entity_entropy",
        "complete": True,
        "candidate_run": False, "prepared_only": False,
        "selected_languages": ["cpp", "java", "python"],
        "entity_source_policy": "canonical_exact_matched_byte_spans_only",
        "training_source_policy": "exact_fixed_entities_outside_heldout_fold",
        "canonical_source_inputs": source_bindings,
        "fold_assignment_input": fold_binding,
        "protocol": protocol_binding,
        "pipeline_contract": {"path": str(pipeline), "sha256": digest(pipeline)},
        "implementation": implementation,
        "normalization_runtime": normalization_runtime,
        "runtime": runtime, "parameters": parameters,
        "prepared_exact_entities": prepared_exact_entities,
        "fold_models": fold_models,
        "invariants": {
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
        },
        "outputs": {
            "metrics": {
                "path": str(entropy), "rows": len(pd.read_parquet(entropy)),
                "sha256": digest(entropy),
            },
        },
    }
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_issue_provenance_attestation(
    root: Path, relative: str, *, issue: Path, issue_manifest: Path,
    ledger: Path,
) -> Path:
    extractor = EXPERIMENT / "scripts/issue_lifecycle_metrics.py"
    finalizer = EXPERIMENT / "scripts/finalize_issue_lifecycle_provenance.py"
    issue_manifest_value = json.loads(issue_manifest.read_text(encoding="utf-8"))
    issue_manifest_value["generated_by"] = str(extractor)
    issue_manifest_value["generated_by_sha256"] = digest(extractor)
    issue_manifest.write_text(json.dumps(issue_manifest_value), encoding="utf-8")
    manifest_hash = digest(issue_manifest)
    semantics = EXPERIMENT / "config/issue_lifecycle_semantics.yaml"
    contract = EXPERIMENT / "config/paper_metric_union.yaml"
    contract_binding = assembler.current_issue_contract_binding(contract)
    issue_manifest_value = json.loads(issue_manifest.read_text(encoding="utf-8"))
    issue_manifest_value.setdefault("inputs", {})["metric_contract"] = {
        "path": str(contract), "sha256": digest(contract),
    }
    issue_manifest.write_text(json.dumps(issue_manifest_value), encoding="utf-8")
    manifest_hash = digest(issue_manifest)
    payload = {
        "schema_version": 2,
        "stage": "07_issue_lifecycle_provenance_attestation",
        "complete": True,
        "finalizer": {"path": str(finalizer), "sha256": digest(finalizer)},
        "inputs": {
            "ledger": {"path": str(ledger), "sha256": digest(ledger)},
            "metric_contract": contract_binding,
            "semantics": {"path": str(semantics), "sha256": digest(semantics)},
        },
        "executed_inputs": {
            "metric_contract": {
                "path": str(contract), "sha256": digest(contract),
                "verified_by_prior_completed_attestation": False,
            },
        },
        "prior_contract_attestation": None,
        "metric_contract_compatibility": {
            "policy": assembler.ISSUE_CONTRACT_VALIDATION_POLICY,
            "required_metric_ids": sorted(assembler.EXPECTED_ISSUE_METRICS),
            "current_contract_subset_sha256": contract_binding[
                "compatibility_subset_sha256"
            ],
            "current_full_contract_sha256": digest(contract),
            "executed_full_contract_sha256": digest(contract),
        },
        "outputs": {
            "row_metrics": {"path": str(issue), "sha256": digest(issue)},
        },
        "issue_manifest": {
            "path": str(issue_manifest), "sha256_before": manifest_hash,
            "sha256_after": manifest_hash,
        },
        "issue_extractor": {
            "executed_snapshot_path": str(extractor),
            "executed_snapshot_sha256": digest(extractor),
            "manifest_generated_by_sha256": digest(extractor),
            "historical_source_snapshot_available": True,
        },
        "invariants": {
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
        },
    }
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def base_ledger_row(row_id: str, source_row: int, language: str, residuality: str) -> dict[str, Any]:
    return {
        "row_id": row_id, "source_corpus": "fixture", "source_artifact_sha256": "a" * 64,
        "source_row_number": source_row, "language": language, "population_role": "test",
        "cohort_role": "test", "residuality": residuality, "label_status": "resolved_label",
        "label_evidence": "fixture", "included_in_extractable_universe": True,
        "repo_url": f"https://github.com/example/{language}", "repo_slug": f"example/{language}",
        "project": language, "fixing_commit_sha": f"fixed-{row_id}",
        "faulty_revision": f"faulty-{row_id}", "faulty_revision_kind": "commit",
        "identity_enrichment_status": "ok", "path": f"src/{row_id}.txt",
        "function_name": f"f_{row_id}", "class_name": "", "faulty_code_sha256": "b" * 64,
        "fixed_code_sha256": "c" * 64, "issue_url": "", "native_index": str(source_row),
        "released_split": "train", "released_dataset_origin": "fixture",
        "source_classification": residuality, "source_label": residuality,
    }


def build_fixture(tmp_path: Path) -> Path:
    contract = yaml.safe_load((EXPERIMENT / "config/paper_metric_union.yaml").read_text())
    pipeline = yaml.safe_load((EXPERIMENT / "config/metric_pipeline_artifacts.yaml").read_text())
    inventory = assembler.metric_inventory(contract)
    project_metrics = assembler.project_metrics(pipeline)
    row_ids = ["r1", "r2", "r3"]
    languages = {"r1": "cpp", "r2": "cpp", "r3": "python"}
    labels = {"r1": "residual", "r2": "residual", "r3": "non_residual"}

    ledger = write_parquet(tmp_path, "data/interim/ledger.parquet", [
        base_ledger_row(row_id, index, languages[row_id], labels[row_id])
        for index, row_id in enumerate(row_ids, 1)
    ])
    row_map = write_parquet(tmp_path, "data/interim/row_map.parquet", [
        {"row_id": "r1", "observation_id": "o1", "canonical_row_id": "r1", "row_count": 2,
         "residuality": "residual", "label_status": "resolved_label",
         "included_in_labelled_analysis": True, "duplicate_rank": 0},
        {"row_id": "r2", "observation_id": "o1", "canonical_row_id": "r1", "row_count": 2,
         "residuality": "residual", "label_status": "resolved_label",
         "included_in_labelled_analysis": True, "duplicate_rank": 1},
        {"row_id": "r3", "observation_id": "o2", "canonical_row_id": "r3", "row_count": 1,
         "residuality": "non_residual", "label_status": "resolved_label",
         "included_in_labelled_analysis": True, "duplicate_rank": 0},
    ])
    observations = write_parquet(tmp_path, "data/interim/observations.parquet", [
        {"observation_id": "o1", "language": "cpp", "canonical_row_id": "r1", "row_count": 2,
         "residuality": "residual", "label_status": "resolved_label",
         "included_in_labelled_analysis": True, "source_corpora_json": '["fixture"]',
         "label_values_json": '["residual"]'},
        {"observation_id": "o2", "language": "python", "canonical_row_id": "r3", "row_count": 1,
         "residuality": "non_residual", "label_status": "resolved_label",
         "included_in_labelled_analysis": True, "source_corpora_json": '["fixture"]',
         "label_values_json": '["non_residual"]'},
    ])
    predictor = write_parquet(tmp_path, "data/interim/predictor.parquet", [
        {"predictor_row_id": "p1", "predictor_native_index": 1, "released_split": "train",
         "residuality": "residual", "recorded_revision": "faulty-r1",
         "recorded_repo_slug": "example/cpp", "candidate_row_count": 1,
         "observation_count": 1, "membership_status": "unique_observation",
         "link_rule": "fixture", "selected_population_row_id": "r1"},
        {"predictor_row_id": "p2", "predictor_native_index": 2, "released_split": "train",
         "residuality": "non_residual", "recorded_revision": "ambiguous",
         "recorded_repo_slug": "example/python", "candidate_row_count": 2,
         "observation_count": 2, "membership_status": "ambiguous_observation",
         "link_rule": "fixture", "selected_population_row_id": ""},
    ])
    predictor_candidates = write_parquet(tmp_path, "data/interim/predictor_candidates.parquet", [
        {"predictor_row_id": "p1", "candidate_population_row_id": "r1",
         "candidate_observation_id": "o1", "candidate_rank": 1},
        {"predictor_row_id": "p2", "candidate_population_row_id": "r1",
         "candidate_observation_id": "o1", "candidate_rank": 1},
        {"predictor_row_id": "p2", "candidate_population_row_id": "r3",
         "candidate_observation_id": "o2", "candidate_rank": 2},
    ])

    source_paths: dict[str, Path] = {}
    source_manifest_paths: dict[str, Path] = {}
    temporal_manifest_paths: dict[str, Path] = {}
    project_paths: dict[str, Path] = {}
    request_paths: dict[str, Path] = {}
    for side, offset in (("faulty", 0.0), ("fixed", 10.0)):
        source_rows = []
        project_rows = []
        request_rows = []
        for index, row_id in enumerate(row_ids, 1):
            revision = (f"{index + (8 if side == 'fixed' else 0):x}" * 40)[:40]
            blob_oid = (f"{index + (4 if side == 'fixed' else 0):x}" * 40)[:40]
            source_sha256 = (f"{index + (4 if side == 'fixed' else 0):x}" * 64)[:64]
            entity_sha256 = (f"{index + (8 if side == 'fixed' else 0):x}" * 64)[:64]
            requested_path = f"src/{row_id}.txt"
            row = {
                "row_id": row_id, "source_side": side,
                "selection_status": "selected_unique_exact",
                "selected_extraction_request_id": f"x-{side}-{row_id}",
                "metric_status_map": json.dumps({metric: "ok" for metric in inventory["source"]}),
                "source_input_locator": (
                    f"git:example/{languages[row_id]}@{revision}:{requested_path}"
                ),
                "source_sha256": source_sha256,
                "source_size_bytes": 10, "matched_entity_qualified_name": f"Q.{row_id}",
                "matched_entity_start_line": 1, "matched_entity_end_line": 2,
                "matched_entity_start_byte": 0, "matched_entity_end_byte": 10,
                "matched_entity_source_sha256": entity_sha256,
                "matched_enclosing_class_qualified_name": "Q",
                "language": languages[row_id], "source_scope": "full_file",
                "source_retrieval_status": "ok", "product_extractor_version": "fixture",
                "parser_status": "ok", "entity_match_status": "matched_exact",
                "entity_match_evidence": "qualified_name_and_exact_span",
                "family_status_map": "{}", "diagnostics": "{}",
            }
            row.update({metric: float(index) + offset for metric in inventory["source"]})
            source_rows.append(row)
            request_row = {
                "row_id": row_id, "source_side": side,
                "extraction_request_id": f"x-{side}-{row_id}",
                "candidate_path": requested_path,
                "path_at_observation": requested_path,
                "faulty_revision": revision,
                "fixing_commit_sha": revision,
                "retrieved_resolved_path": requested_path,
                "retrieved_resolved_revision": revision,
                "retrieved_blob_oid": blob_oid,
            }
            selected_for_binding = dict(row)
            selected_for_binding["extraction_request_id"] = row[
                "selected_extraction_request_id"
            ]
            binding = binding_from_selection(
                selected_for_binding, request_row, side,
            )
            request_row.update(binding)
            project_row = {
                "row_id": row_id, "source_side": side,
                "extraction_request_id": f"x-{side}-{row_id}",
                "project_metric_status_map": {
                    metric: "ok_exact_revision" for metric in project_metrics
                },
                "project_index_status": "targeted_index",
                "project_index_engine_version": PROJECT_ENGINE_VERSION,
                "project_index_diagnostics": {
                    "source_coverage_complete": True,
                    "temporal_index_valid": True,
                    "discovery_incomplete_reasons": [],
                },
                "requested_revision": revision,
                "resolved_revision": revision,
                "repo_slug": f"example/{languages[row_id]}",
                "language": languages[row_id], "entity_match_status": "matched_exact",
                "matched_entity_qualified_name": f"Q.{row_id}",
                "matched_enclosing_class_qualified_name": "Q",
                "matched_entity_path": requested_path,
                "matched_entity_blob_sha": blob_oid,
                "matched_entity_start_line": 1, "matched_entity_end_line": 2,
                "matched_entity_start_byte": 0, "matched_entity_end_byte": 10,
                "matched_entity_source_sha256": entity_sha256,
                "source_input_locator": row["source_input_locator"],
                "source_git_blob_sha": blob_oid, "source_sha256": source_sha256,
                "source_size_bytes": 10,
                "canonical_binding_match_status": (
                    "matched_exact_file_entity_identity"
                ),
            }
            project_row.update(binding)
            project_row.update({
                metric: int(1000 + offset + index) for metric in project_metrics
            })
            project_rows.append(project_row)
            request_rows.append(request_row)
        source_paths[side] = write_parquet(
            tmp_path, f"data/processed/source_{side}.parquet", source_rows
        )
        project_paths[side] = write_parquet(
            tmp_path, f"data/processed/project_{side}.parquet", project_rows
        )
        request_paths[side] = write_parquet(
            tmp_path, f"data/production/project_requests_{side}.parquet", request_rows
        )

    process_rows = []
    for index, row_id in enumerate(row_ids, 1):
        row = {
            "row_id": row_id, "process_status": "ok", "process_status_detail": "",
            "process_extractor_id": PROCESS_EXTRACTOR_ID,
            "process_extractor_version": PROCESS_EXTRACTOR_VERSION,
            "process_semantics_sha256": digest(PROCESS_SEMANTICS),
            "process_observation_commit": f"faulty-{row_id}",
            "process_observation_time_utc": "2020-01-01T00:00:00Z",
            "process_first_touch_commit": "first", "process_first_touch_time_utc": "2019-01-01T00:00:00Z",
            "process_last_touch_commit": "last", "process_last_touch_time_utc": "2020-01-01T00:00:00Z",
            "process_entity_match_method": "exact", "process_entity_qualified_name": f"Q.{row_id}",
            "process_path_at_observation": f"src/{row_id}.txt", "process_faulty_revision_kind": "commit",
            "process_metric_status_map": json.dumps({metric: "ok" for metric in inventory["process"]}),
            "process_entity_map_sha256": "pending-entity-map-hash",
            "process_history_mode": "path-replay",
            "process_history_scope_policy": PROCESS_HISTORY_SCOPE_POLICY,
            "process_merge_policy": PROCESS_MERGE_POLICY,
            "process_entity_lineage_policy": PROCESS_ENTITY_LINEAGE_POLICY,
            "process_file_rename_policy": PROCESS_FILE_RENAME_POLICY,
            "process_source_bytes_policy": PROCESS_SOURCE_BYTES_POLICY,
            "process_tms_policy": PROCESS_TMS_POLICY,
            "process_bug_classifier_version": "bug-message-v1",
            "process_checkpoint_group_id": f"{index:x}" * 32,
            "process_extractor_script_sha256": digest(PROCESS_ENGINE),
            "process_metric_contract_sha256": digest(PROCESS_METRIC_CONTRACT),
            "process_avg_code_churn_per_author_released": 1.0,
            "process_avg_code_churn_per_author_released_status": "ok",
        }
        row.update({metric: float(index) for metric in inventory["process"]})
        row["process_total_method_churn"] = float(index * 2)
        row["process_distinct_authors"] = float(index)
        row["process_avg_code_churn_per_author"] = 2.0
        row["process_total_commit_churn"] = float(index)
        row["process_total_commits"] = float(index)
        process_rows.append(row)
    process = write_parquet(tmp_path, "data/processed/process.parquet", process_rows)
    faulty_source_by_row = pd.read_parquet(source_paths["faulty"]).set_index("row_id")
    fixed_source_by_row = pd.read_parquet(source_paths["fixed"]).set_index("row_id")
    entropy = write_parquet(tmp_path, "data/interim/entropy.parquet", [
        {
            "row_id": row_id, "language": languages[row_id],
            "repo_slug": f"example/{languages[row_id]}",
            "entropy_fold": (index - 1) % 2,
            "entropy": float(index), "entropy_fixed": float(index) + 0.5,
            "entropy_repair_delta": 0.5,
            "entropy_status": "ok_exact_entity_source",
            "entropy_fixed_status": "ok_exact_entity_source",
            "entropy_model_id": hashlib.sha256(
                f"fixture-{languages[row_id]}-{(index - 1) % 2}".encode()
            ).hexdigest(),
            "entropy_faulty_entity_sha256": faulty_source_by_row.at[
                row_id, "matched_entity_source_sha256"
            ],
            "entropy_fixed_entity_sha256": fixed_source_by_row.at[
                row_id, "matched_entity_source_sha256"
            ],
        }
        for index, row_id in enumerate(row_ids, 1)
    ])
    issue = write_parquet(tmp_path, "data/processed/issue.parquet", [
        {"row_id": row_id, "issue_time_to_close_days": float(index),
         "issue_users_to_close": float(index), "issue_avg_developer_experience": 0.5,
         "issue_time_to_close_status": "ok", "issue_users_to_close_status": "ok",
         "issue_avg_developer_experience_status": "ok",
         "issue_metric_status_map": json.dumps({metric: "ok" for metric in inventory["issue"]}),
         "issue_snapshot_manifest": f"snapshot-{row_id}", "issue_link_status": "ok",
         "issue_url_canonical_x": f"https://github.com/example/repo/issues/{index}",
         "issue_url_canonical_y": f"https://github.com/example/repo/issues/{index}",
         "issue_number": index}
        for index, row_id in enumerate(row_ids, 1)
    ])

    fold_assignments = write_parquet(tmp_path, "data/interim/fold_assignments.parquet", [
        {
            "row_id": row_id, "language": languages[row_id],
            "repo_slug": f"example/{languages[row_id]}", "entropy_fold": index % 2,
        }
        for index, row_id in enumerate(row_ids)
    ])
    write_manifest(tmp_path, "manifests/ledger.json", [ledger], complete=None)
    write_manifest(tmp_path, "manifests/observations.json", [row_map, observations], complete=True)
    write_manifest(tmp_path, "manifests/predictor.json", [predictor, predictor_candidates], complete=True)
    for side in ("faulty", "fixed"):
        temporal_manifest_paths[side] = tmp_path / f"manifests/temporal_{side}.json"
        temporal_manifest_paths[side].write_text(
            json.dumps({"complete": True, "source_side": side}), encoding="utf-8",
        )
        source_manifest_paths[side] = write_manifest(
            tmp_path, f"manifests/source_{side}.json", [source_paths[side]], complete=True,
        )
        write_project_manifest(
            tmp_path, f"manifests/project_{side}.json",
            project=project_paths[side], requests=request_paths[side],
            temporal_manifest=temporal_manifest_paths[side],
        )
    process_frame = pd.read_parquet(process)
    process_frame["process_entity_map_sha256"] = digest(source_paths["faulty"])
    process_frame.to_parquet(process, index=False)
    write_process_manifest(
        tmp_path, "manifests/process.json", process=process, ledger=ledger,
        entity_map=source_paths["faulty"],
        entity_manifest=source_manifest_paths["faulty"],
    )
    write_exact_entropy_manifest(
        tmp_path, "manifests/entropy.json", entropy,
        source_paths=source_paths, source_manifests=source_manifest_paths,
        fold_assignments=fold_assignments,
    )
    issue_manifest = write_manifest(
        tmp_path, "manifests/issue.json", [issue], complete=True,
    )
    issue_attestation = write_issue_provenance_attestation(
        tmp_path, "manifests/issue_attestation.json", issue=issue,
        issue_manifest=issue_manifest, ledger=ledger,
    )

    config = {
        "schema_version": 1, "experiment_root": str(tmp_path),
        "contracts": {
            "metric_union": str(EXPERIMENT / "config/paper_metric_union.yaml"),
            "metric_pipeline": str(EXPERIMENT / "config/metric_pipeline_artifacts.yaml"),
            "entropy_semantics": str(EXPERIMENT / "config/entropy_metric_semantics.yaml"),
            "issue_semantics": str(EXPERIMENT / "config/issue_lifecycle_semantics.yaml"),
        },
        "population_snapshot": {
            "ledger_rows": 3, "extractable_rows": 3, "observation_rows": 2,
            "predictor_rows": 2, "predictor_candidate_rows": 3,
            "clean_labelled_observations": 2, "clean_residual_observations": 1,
            "clean_non_residual_observations": 1,
        },
        "inputs": {
            "ledger": {"path": str(ledger.relative_to(tmp_path)), "manifest": "manifests/ledger.json", "rows": 3},
            "row_observation_map": {"path": str(row_map.relative_to(tmp_path)), "manifest": "manifests/observations.json", "rows": 3, "manifest_complete_required": True},
            "observations": {"path": str(observations.relative_to(tmp_path)), "manifest": "manifests/observations.json", "rows": 2, "manifest_complete_required": True},
            "predictor_membership": {"path": str(predictor.relative_to(tmp_path)), "manifest": "manifests/predictor.json", "rows": 2, "manifest_complete_required": True},
            "predictor_candidates": {"path": str(predictor_candidates.relative_to(tmp_path)), "manifest": "manifests/predictor.json", "rows": 3, "manifest_complete_required": True},
            "source_faulty": {"path": str(source_paths["faulty"].relative_to(tmp_path)), "manifest": "manifests/source_faulty.json", "rows": 3, "source_side": "faulty", "manifest_complete_required": True},
            "source_fixed": {"path": str(source_paths["fixed"].relative_to(tmp_path)), "manifest": "manifests/source_fixed.json", "rows": 3, "source_side": "fixed", "manifest_complete_required": True},
            "project_faulty": {"path": str(project_paths["faulty"].relative_to(tmp_path)), "manifest": "manifests/project_faulty.json", "source_side": "faulty", "manifest_complete_required": True, "temporal_index_manifest": "manifests/temporal_faulty.json"},
            "project_fixed": {"path": str(project_paths["fixed"].relative_to(tmp_path)), "manifest": "manifests/project_fixed.json", "source_side": "fixed", "manifest_complete_required": True, "temporal_index_manifest": "manifests/temporal_fixed.json"},
            "project_requests_faulty": {"path": str(request_paths["faulty"].relative_to(tmp_path)), "manifest": "manifests/project_faulty.json", "source_side": "faulty", "manifest_complete_required": True},
            "project_requests_fixed": {"path": str(request_paths["fixed"].relative_to(tmp_path)), "manifest": "manifests/project_fixed.json", "source_side": "fixed", "manifest_complete_required": True},
            "process": {"path": str(process.relative_to(tmp_path)), "manifest": "manifests/process.json", "rows": 3, "manifest_complete_required": True},
            "entropy": {
                "path": str(entropy.relative_to(tmp_path)),
                "manifest": "manifests/entropy.json", "rows": 3,
                "manifest_complete_required": True,
                "fold_assignments": str(fold_assignments.relative_to(tmp_path)),
                "fold_assignments_sha256": digest(fold_assignments),
                "exact_entity_source_required": True,
            },
            "issue": {
                "path": str(issue.relative_to(tmp_path)),
                "manifest": "manifests/issue.json", "rows": 3,
                "manifest_complete_required": True,
                "provenance_attestation": str(issue_attestation.relative_to(tmp_path)),
            },
        },
        "language_views": {"c_cpp": ["c", "cpp"], "java": ["java"], "python": ["python"]},
        "outputs": {
            "row_preserving": "out/row.parquet", "observation_deduplicated": "out/observation.parquet",
            "clean_unified": "out/clean.parquet", "clean_c_cpp": "out/cpp.parquet",
            "clean_java": "out/java.parquet", "clean_python": "out/python.parquet",
            "predictor": "out/predictor.parquet", "repair_by_row": "out/repair.parquet",
            "repair_clean_pairs": "out/repair_clean.parquet", "schema": "out/schema.json",
            "coverage": "coverage/metrics.csv", "view_counts": "coverage/views.csv",
            "preflight": "coverage/preflight.json",
            "preflight_manifest": "manifests/preflight.json",
            "manifest": "manifests/final.json",
        },
    }
    config_path = tmp_path / "assembly.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def test_preflight_and_assembly_are_fail_closed_and_preserve_views(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is True

    manifest = assembler.assemble(config)
    assert manifest["complete"] is True
    assert manifest["counts"]["row_preserving"] == 3
    assert manifest["counts"]["observation_deduplicated"] == 2
    assert manifest["counts"]["predictor"] == 2

    row = pd.read_parquet(tmp_path / "out/row.parquet")
    assert row["row_id"].tolist() == ["r1", "r2", "r3"]
    # The project metric must come from the project override, never the parser placeholder.
    assert row.loc[row.row_id.eq("r1"), "product_fan_out"].item() == 1001.0
    statuses = json.loads(row.loc[row.row_id.eq("r1"), "metric_status_map"].item())
    assert len(statuses) == 89
    assert statuses["product_fan_out"] == "ok_exact_revision"
    first = row.loc[row.row_id.eq("r1")].iloc[0]
    assert first["entity_kind"] == "method"
    assert first["issue_url_canonical"] == "https://github.com/example/repo/issues/1"

    observation = pd.read_parquet(tmp_path / "out/observation.parquet")
    assert observation["observation_id"].tolist() == ["o1", "o2"]
    assert json.loads(observation.loc[observation.observation_id.eq("o1"), "observation_row_ids_json"].item()) == ["r1", "r2"]

    predictor = pd.read_parquet(tmp_path / "out/predictor.parquet")
    ambiguous = predictor[predictor.predictor_row_id.eq("p2")].iloc[0]
    assert ambiguous["predictor_metric_join_status"] == "ambiguous_population_observation"
    assert pd.isna(ambiguous["product_countline"])
    assert json.loads(ambiguous["metric_status_map"])["product_countline"] == "predictor_membership_ambiguous"

    repair = pd.read_parquet(tmp_path / "out/repair.parquet")
    repaired = repair[repair.row_id.eq("r1")].iloc[0]
    assert repaired["delta_product_countline_signed"] == 10.0
    assert repaired["delta_product_fan_out_signed"] == 10.0
    assert repaired["delta_product_countline_absolute"] == 10.0
    assert repaired["source_faulty_selected_extraction_request_id"] == "x-faulty-r1"
    assert repaired["source_fixed_selected_extraction_request_id"] == "x-fixed-r1"
    assert len(repaired["repair_pair_lineage_key"]) == 64


def test_preflight_reports_missing_upstream_without_assembling(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    process = tmp_path / "data/processed/process.parquet"
    process.unlink()
    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    assert any(item["check"] == "artifact:process" for item in report["failed_or_missing"])
    process_blocker = next(item for item in report["blocked_artifacts"] if item["role"] == "process")
    assert "process_metric_status_map" in process_blocker["required_columns"]
    frozen_inventory = assembler.metric_inventory(
        yaml.safe_load((EXPERIMENT / "config/paper_metric_union.yaml").read_text())
    )
    assert len(frozen_inventory["all"]) == 89
    assert len(frozen_inventory["source"]) == 60
    assert "product_componentreuse" in frozen_inventory["source"]
    assert not (tmp_path / "out/row.parquet").exists()


def test_row_complete_but_offline_incomplete_issue_snapshot_is_rejected(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    manifest_path = tmp_path / "manifests/issue.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["complete"] = False
    manifest["mode"] = "offline_cache_only"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    assert any(
        item["check"] == "manifest_complete:issue" for item in report["failed_or_missing"]
    )
    assert not (tmp_path / "out/row.parquet").exists()


def test_issue_provenance_attestation_must_bind_current_dense_output(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    attestation_path = tmp_path / "manifests/issue_attestation.json"
    attestation = json.loads(attestation_path.read_text(encoding="utf-8"))
    attestation["outputs"]["row_metrics"]["sha256"] = "0" * 64
    attestation_path.write_text(json.dumps(attestation), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    check = next(
        item for item in report["checks"]
        if item["check"] == "issue_custom_provenance"
    )
    assert check["status"] == "failed"
    assert "dense issue row output hash differs" in check["detail"]


def test_interim_ledger_snippet_entropy_manifest_is_rejected(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    manifest_path = tmp_path / "manifests/entropy.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["engine"] = "entropy_metrics"
    manifest["inputs"] = {
        "ledger": {"path": "data/interim/ledger.parquet", "sha256": "a" * 64},
    }
    manifest.pop("canonical_source_inputs")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    check = next(
        item for item in report["checks"]
        if item["check"] == "entropy_exact_source_provenance"
    )
    assert check["status"] == "failed"
    assert "engine is not entropy_metrics_exact_sources" in check["detail"]
    assert "canonical_source_inputs is absent" in check["detail"]


def test_entropy_manifest_must_bind_both_current_canonical_source_hashes(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    manifest_path = tmp_path / "manifests/entropy.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["canonical_source_inputs"]["fixed"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    check = next(
        item for item in report["checks"]
        if item["check"] == "entropy_exact_source_provenance"
    )
    assert check["status"] == "failed"
    assert "canonical fixed source hash differs" in check["detail"]


def test_partial_entropy_manifest_is_rejected(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    manifest_path = tmp_path / "manifests/entropy.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["candidate_run"] = True
    manifest["selected_languages"] = ["python"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    check = next(
        item for item in report["checks"]
        if item["check"] == "entropy_exact_source_provenance"
    )
    assert check["status"] == "failed"
    assert "candidate/partial run" in check["detail"]
    assert "selected-language inventory differs" in check["detail"]


def test_entropy_preparation_identity_is_independently_recomputed(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    manifest_path = tmp_path / "manifests/entropy.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = manifest["prepared_exact_entities"]["python"]
    prepared_manifest_path = Path(record["manifest_path"])
    prepared_manifest = json.loads(prepared_manifest_path.read_text(encoding="utf-8"))
    prepared_manifest["preparation_identity"] = "0" * 64
    prepared_manifest_path.write_text(json.dumps(prepared_manifest), encoding="utf-8")
    record["preparation_identity"] = "0" * 64
    record["manifest_sha256"] = digest(prepared_manifest_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    check = next(
        item for item in report["checks"]
        if item["check"] == "entropy_exact_source_provenance"
    )
    assert check["status"] == "failed"
    assert "prepared exact-entity identity chain differs: python" in check["detail"]


def test_entropy_parameters_must_equal_frozen_semantics(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    manifest_path = tmp_path / "manifests/entropy.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["parameters"]["order"] = 4
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    check = next(
        item for item in report["checks"]
        if item["check"] == "entropy_exact_source_provenance"
    )
    assert check["status"] == "failed"
    assert "exact entropy parameter order differs from semantics" in check["detail"]


@pytest.mark.parametrize(
    ("column", "replacement", "expected_error"),
    [
        (
            "entropy_fold", 4,
            "exact entropy output fold differs from frozen assignments",
        ),
        (
            "entropy_model_id", "0" * 64,
            "exact entropy output model identity differs from held-out fold",
        ),
        (
            "entropy_faulty_entity_sha256", "0" * 64,
            "exact entropy faulty entity identity differs from canonical source",
        ),
    ],
)
def test_entropy_row_lineage_tamper_is_rejected(
    tmp_path: Path, column: str, replacement: object, expected_error: str,
) -> None:
    config = build_fixture(tmp_path)
    entropy_path = tmp_path / "data/interim/entropy.parquet"
    entropy = pd.read_parquet(entropy_path)
    entropy.loc[entropy["row_id"].eq("r1"), column] = replacement
    entropy.to_parquet(entropy_path, index=False)
    manifest_path = tmp_path / "manifests/entropy.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"]["metrics"]["sha256"] = digest(entropy_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    check = next(
        item for item in report["checks"]
        if item["check"] == "entropy_exact_source_provenance"
    )
    assert check["status"] == "failed"
    assert expected_error in check["detail"]


def test_project_request_binding_tamper_is_rejected_relationally(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    request_path = tmp_path / "data/production/project_requests_faulty.parquet"
    requests = pd.read_parquet(request_path)
    selected = requests["row_id"].eq("r1")
    requests.loc[selected, "canonical_matched_entity_qualified_name"] = "Q.other"
    record = requests.loc[selected].iloc[0].to_dict()
    requests.loc[selected, "canonical_source_binding_sha256"] = binding_sha256(record)
    requests.to_parquet(request_path, index=False)
    manifest_path = tmp_path / "manifests/project_faulty.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["inputs"]["requests"]["sha256"] = digest(request_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    relational = next(
        item for item in report["checks"] if item["check"] == "relational_invariants"
    )
    assert relational["status"] == "failed"
    assert "differs from canonical selected source" in relational["detail"]


def test_process_row_policy_tamper_fails_exact_provenance(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    process_path = tmp_path / "data/processed/process.parquet"
    process = pd.read_parquet(process_path)
    process.loc[process["row_id"].eq("r1"), "process_merge_policy"] = "tampered"
    process.to_parquet(process_path, index=False)
    manifest_path = tmp_path / "manifests/process.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"]["canonical_process_metrics"]["sha256"] = digest(process_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    check = next(
        item for item in report["checks"]
        if item["check"] == "process_exact_provenance"
    )
    assert check["status"] == "failed"
    assert "process row provenance process_merge_policy differs" in check["detail"]


def test_old_project_manifest_without_temporal_exact_proof_is_rejected(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    manifest_path = tmp_path / "manifests/project_faulty.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("complete_temporal_index_required")
    manifest.pop("temporal_index_incomplete_output_rows")
    manifest.pop("temporal_index_manifest")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    check = next(
        item for item in report["checks"]
        if item["check"] == "project_completeness:project_faulty"
    )
    assert check["status"] == "failed"
    assert '"complete_temporal_index_required":null' in check["detail"]


def test_project_manifest_must_bind_current_temporal_index_hash(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    manifest_path = tmp_path / "manifests/project_fixed.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["temporal_index_manifest"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = assembler.preflight(config)
    assert report["ready_to_assemble"] is False
    check = next(
        item for item in report["checks"]
        if item["check"] == "project_completeness:project_fixed"
    )
    assert check["status"] == "failed"
    assert '"temporal_manifest_binding_ok":false' in check["detail"]


def test_conflicting_canonical_issue_urls_are_rejected(tmp_path: Path) -> None:
    config = build_fixture(tmp_path)
    issue_path = tmp_path / "data/processed/issue.parquet"
    issue = pd.read_parquet(issue_path)
    issue.loc[issue.row_id.eq("r1"), "issue_url_canonical_y"] = (
        "https://github.com/example/repo/issues/999"
    )
    issue.to_parquet(issue_path, index=False)
    manifest_path = tmp_path / "manifests/issue.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    descriptor = next(iter(manifest["outputs"].values()))
    descriptor["sha256"] = digest(issue_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    # Keep the independent issue provenance proof current so this test reaches
    # the intended relational URL-conflict assertion.
    write_issue_provenance_attestation(
        tmp_path, "manifests/issue_attestation.json", issue=issue_path,
        issue_manifest=manifest_path,
        ledger=tmp_path / "data/interim/ledger.parquet",
    )

    with pytest.raises(assembler.AssemblyError, match="issue URL sources disagree"):
        assembler.assemble(config)


def test_required_control_schema_is_enforced_exactly(tmp_path: Path) -> None:
    config_path = build_fixture(tmp_path)
    config, _, contract, pipeline = assembler.load_configuration(config_path)
    required = contract["controls_and_provenance"]["required"]
    frame = pd.DataFrame([{column: "value" for column in required}])
    frame["row_id"] = "r1"
    frame["label_text"] = "residual"
    frame["label_binary"] = 1
    frame["repo_slug"] = "example/repo"
    frame["source_faulty_selection_status"] = "not_selected"
    frame["source_fixed_selection_status"] = "not_selected"
    frame["issue_link_status"] = "missing_issue_url"
    frame["process_status"] = "not_available"
    frame["entropy_status"] = "not_available"
    assembler.validate_required_controls(frame, contract, pipeline)
    with pytest.raises(assembler.AssemblyError, match="columns are absent"):
        assembler.validate_required_controls(frame.drop(columns=["entity_kind"]), contract, pipeline)


def test_production_source_gate_rejects_unreviewed_selector_manifests(tmp_path: Path) -> None:
    config_path = build_fixture(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for side in ("faulty", "fixed"):
        spec = config["inputs"][f"source_{side}"]
        spec["reviewed_custom_provenance_required"] = True
        spec["baseline_partition_manifest"] = f"manifests/baseline_{side}.json"
        spec["recovery_manifest"] = f"manifests/recovery_{side}.json"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    report = assembler.preflight(config_path)
    assert report["ready_to_assemble"] is False
    for side in ("faulty", "fixed"):
        check = next(
            item for item in report["checks"]
            if item["check"] == f"source_custom_provenance:source_{side}"
        )
        assert check["status"] == "failed"
    assert report["policy"]["released_numeric_metrics_used"] is None
    assert report["policy"]["understand_used"] is None
    report_path = tmp_path / "proof-preflight.json"
    manifest_path = tmp_path / "proof-preflight-manifest.json"
    assembler.write_preflight_artifacts(report, report_path, manifest_path)
    published = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert published["invariants"]["released_numeric_metrics_read"] is None
    assert published["invariants"]["understand_used"] is None


def test_end_to_end_provenance_aggregation_never_invents_forbidden_input_claims() -> None:
    source = {
        side: {
            "verified": True, "released_numeric_metrics_used": False,
            "understand_used": False,
        }
        for side in ("faulty", "fixed")
    }
    project = {
        side: {
            "verified": True, "released_numeric_metrics_used": False,
            "understand_used": False,
        }
        for side in ("faulty", "fixed")
    }
    singleton = {
        "verified": True, "released_numeric_metrics_used": False,
        "understand_used": False,
    }
    complete = assembler.aggregate_end_to_end_metric_provenance(
        required=True, source=source, project=project,
        process=singleton, entropy=singleton, issue=singleton,
    )
    assert complete["verified"] is True
    assert complete["released_numeric_metrics_used"] is False
    assert complete["understand_used"] is False

    incomplete = assembler.aggregate_end_to_end_metric_provenance(
        required=True, source=source, project=project,
        process=singleton, entropy=None, issue=singleton,
    )
    assert incomplete["verified"] is False
    assert incomplete["released_numeric_metrics_used"] is None
    assert incomplete["understand_used"] is None

    fixture = assembler.aggregate_end_to_end_metric_provenance(
        required=False, source={}, project={}, process=singleton,
        entropy=singleton, issue=singleton,
    )
    assert fixture["verified"] is None
    assert fixture["released_numeric_metrics_used"] is None
    assert fixture["understand_used"] is None
