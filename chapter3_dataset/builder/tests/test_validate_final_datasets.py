from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import validate_final_datasets as validator  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def canonical(value: dict[str, str]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def metric_rows() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "row_id": "r-java", "observation_id": "o-java", "language": "java",
            "product_common": 1.0, "product_py": None, "issue_effort": None,
            "metric_status_map": canonical({
                "product_common": "ok", "product_py": "not_applicable",
                "issue_effort": "missing_issue_url",
            }),
            "metric_provenance_map": canonical({
                "product_common": "custom_static", "product_py": "custom_static",
                "issue_effort": "custom_issue",
            }),
            "process_status": "ok",
        },
        {
            "row_id": "r-python", "observation_id": "o-python", "language": "python",
            "product_common": 2.0, "product_py": 3.0, "issue_effort": 4.0,
            "metric_status_map": canonical({
                "product_common": "resolved_lower_bound", "product_py": "ok",
                "issue_effort": "ok",
            }),
            "metric_provenance_map": canonical({
                "product_common": "custom_project", "product_py": "custom_static",
                "issue_effort": "custom_issue",
            }),
            "process_status": "ok_statement_metric_unavailable",
        },
    ])


def repair_rows() -> pd.DataFrame:
    statuses = canonical({
        "product_common_faulty": "ok", "product_common_fixed": "ok",
        "delta_product_common_signed": "ok", "delta_product_common_absolute": "ok",
    })
    entropy_statuses = canonical({
        "entropy_faulty": "empty_faulty_normalization",
        "entropy_fixed": "empty_fixed_normalization",
        "delta_entropy_signed": "input_status_faulty=missing;fixed=missing",
        "delta_entropy_absolute": "input_status_faulty=missing;fixed=missing",
    })
    return pd.DataFrame([
        {
            "row_id": "r-java", "observation_id": "o-java", "language": "java",
            "product_common_faulty": 1.0, "product_common_fixed": 2.0,
            "delta_product_common_signed": 1.0, "delta_product_common_absolute": 1.0,
            "repair_metric_status_map": statuses, "entropy_faulty": None,
            "entropy_fixed": None, "delta_entropy_signed": None,
            "delta_entropy_absolute": None, "entropy_repair_status_map": entropy_statuses,
            "repair_pair_status": "eligible_exact_faulty_fixed_pair",
        },
        {
            "row_id": "r-python", "observation_id": "o-python", "language": "python",
            "product_common_faulty": 2.0, "product_common_fixed": 5.0,
            "delta_product_common_signed": 3.0, "delta_product_common_absolute": 3.0,
            "repair_metric_status_map": statuses, "entropy_faulty": None,
            "entropy_fixed": None, "delta_entropy_signed": None,
            "delta_entropy_absolute": None, "entropy_repair_status_map": entropy_statuses,
            "repair_pair_status": "eligible_exact_faulty_fixed_pair",
        },
    ])


@pytest.fixture()
def final_fixture(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "experiment"
    (root / "config").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "data/interim").mkdir(parents=True)
    (root / "manifests").mkdir(parents=True)
    generator = root / "scripts/assemble.py"
    generator.parent.mkdir()
    generator.write_text("# synthetic assembler\n", encoding="utf-8")

    union = {
        "schema_version": 1,
        "metrics": [
            {"id": "product_common", "languages": ["c", "cpp", "java", "python"]},
            {"id": "product_py", "languages": ["python"]},
            {"id": "issue_effort", "languages": ["c", "cpp", "java", "python"]},
        ],
        "repair_protocol": {"base_metric_ids": ["product_common"]},
    }
    union_path = root / "config/paper_metric_union.yaml"
    write_yaml(union_path, union)
    pipeline_path = root / "config/metric_pipeline_artifacts.yaml"
    write_yaml(pipeline_path, {"schema_version": 1})
    analysis = {
        "schema_version": 1,
        "authoritative_inputs": {
            "metric_union": {"path": "config/paper_metric_union.yaml", "sha256": sha256(union_path)}
        },
        "metric_sets": {
            "unified_common": {
                "expected_count": 1, "metrics": ["product_common"],
            },
            "python_features": {
                "expected_count": 2, "metrics": ["product_common", "product_py"],
            },
        },
        "predictor_admissibility": {
            "permitted_metric_names_only": True,
            "forbidden_exact": ["label_binary", "released_split", "row_id"],
            "forbidden_prefixes": ["issue_", "delta_", "repair_", "source_fixed_"],
            "forbidden_suffixes": ["_fixed", "_status", "_sha256", "_manifest"],
            "forbidden_substrings": ["provenance", "faulty_code", "fixed_code"],
        },
        "row_eligibility": {"metric_statuses_accepted": ["ok", "ok_exact_revision"]},
        "prediction": {
            "scenarios": {
                "cross_language": {
                    "languages": ["c_cpp", "java", "python"], "feature_set": "unified_common",
                },
                "python_only": {"languages": ["python"], "feature_set": "python_features"},
            }
        },
    }
    analysis_path = root / "config/full_population_analysis_protocol.yaml"
    write_yaml(analysis_path, analysis)

    outputs = {
        "row_preserving": root / "data/processed/rows.parquet",
        "clean_unified": root / "data/processed/clean.parquet",
        "clean_java": root / "data/processed/java.parquet",
        "repair_by_row": root / "data/processed/repair.parquet",
    }
    frames = {
        "row_preserving": metric_rows(),
        "clean_unified": metric_rows(),
        "clean_java": metric_rows().iloc[[0]].copy(),
        "repair_by_row": repair_rows(),
    }
    for name, path in outputs.items():
        frames[name].to_parquet(path, index=False)

    ledger = root / "data/interim/ledger.parquet"
    pd.DataFrame({
        "row_id": ["r-java", "r-python"],
        "included_in_extractable_universe": [True, True],
    }).to_parquet(ledger, index=False)
    upstream_manifest = root / "manifests/ledger.json"
    write_json(upstream_manifest, {
        "complete": True, "generated_by": str(generator),
        "generated_by_sha256": sha256(generator),
        "outputs": {"ledger": {"path": str(ledger), "sha256": sha256(ledger), "rows": 2}},
    })
    assembly_config = {
        "schema_version": 1,
        "population_snapshot": {
            "extractable_rows": 2, "observation_rows": 2,
            "clean_labelled_observations": 2, "predictor_rows": 0,
        },
        "inputs": {
            "ledger": {
                "path": "data/interim/ledger.parquet", "manifest": "manifests/ledger.json",
                "rows": 2, "manifest_complete_required": True,
            }
        },
        "outputs": {name: str(path.relative_to(root)) for name, path in outputs.items()},
    }
    assembly_config_path = root / "config/final_dataset_assembly.yaml"
    write_yaml(assembly_config_path, assembly_config)
    assembly_manifest_path = root / "manifests/08_final_dataset_assembly.json"
    assembly_manifest = {
        "stage": "08_final_dataset_assembly", "complete": True,
        "generated_by": str(generator), "generated_by_sha256": sha256(generator),
        "configuration": {"path": str(assembly_config_path), "sha256": sha256(assembly_config_path)},
        "contracts": {
            "paper_metric_union_sha256": sha256(union_path),
            "metric_pipeline_artifacts_sha256": sha256(pipeline_path),
        },
        "inputs": {"ledger": {"path": str(ledger), "sha256": sha256(ledger)}},
        "end_to_end_metric_provenance": {
            "required": True, "verified": True,
            "family_verified": {
                "source": True, "project": True, "process": True,
                "entropy": True, "issue": True,
            },
            "released_numeric_metrics_used": False, "understand_used": False,
        },
        "outputs": {
            name: {"path": str(path), "sha256": sha256(path), "rows": len(frames[name])}
            for name, path in outputs.items()
        },
        "invariants": {
            "preflight_ready": True, "row_id_unique": True,
            "observation_id_unique": True, "predictor_rows_preserved": True,
            "predictor_ambiguous_membership_not_selected": True,
            "reviewed_custom_source_provenance_verified": True,
            "end_to_end_custom_metric_provenance_verified": True,
            "released_numeric_metrics_used": False, "understand_used": False,
            "numeric_missing_values_zero_filled": False,
            "all_metric_status_maps_have_exact_union_keys": True,
        },
    }
    write_json(assembly_manifest_path, assembly_manifest)

    policy = {
        "schema_version": 1,
        "assembly": {
            "configuration": "config/final_dataset_assembly.yaml",
            "manifest": "manifests/08_final_dataset_assembly.json",
            "required_stage": "08_final_dataset_assembly", "required_complete": True,
            "required_invariants": assembly_manifest["invariants"],
        },
        "contracts": {
            "metric_union": "config/paper_metric_union.yaml",
            "metric_pipeline": "config/metric_pipeline_artifacts.yaml",
            "analysis_protocol": "config/full_population_analysis_protocol.yaml",
        },
        "authoritative_key_sources": {
            "row_population": {
                "assembly_input": "ledger", "key": "row_id",
                "filter_column": "included_in_extractable_universe", "filter_value": True,
            }
        },
        "datasets": {
            "row_preserving": {
                "output_key": "row_preserving", "role": "metric_base", "key": "row_id",
                "expected_rows_from": "extractable_rows", "expected_key_source": "row_population",
            },
            "clean_unified": {
                "output_key": "clean_unified", "role": "metric_clean", "key": "observation_id",
                "expected_rows_from": "clean_labelled_observations",
            },
            "clean_java": {
                "output_key": "clean_java", "role": "metric_language_view",
                "key": "observation_id", "languages": ["java"],
            },
            "repair_by_row": {
                "output_key": "repair_by_row", "role": "repair_base", "key": "row_id",
                "expected_rows_from": "extractable_rows", "expected_key_source": "row_population",
            },
        },
        "status_value_policy": {
            "exact_value_statuses": ["ok", "ok_exact_revision"],
            "explicitly_partial_value_statuses": [
                "parsed_with_recovery", "syntactic_lower_bound_unresolved_symbols",
                "resolved_lower_bound",
            ],
            "forbidden_status_exact": [
                "pending", "missing_status", "extractor_internal_error",
                "status_missing_internal_error", "extractor_exception",
            ],
            "forbidden_status_regex": [
                "(^|_)pending($|_)", "internal_error", "extractor_exception", "retryable",
            ],
            "python_only_non_python_status": "not_applicable",
        },
        "repair_status_value_policy": {
            "exact_value_statuses": ["ok", "ok_exact_revision"],
            "explicitly_partial_value_statuses": [
                "parsed_with_recovery", "syntactic_lower_bound_unresolved_symbols",
                "resolved_lower_bound",
            ],
            "explicitly_partial_value_status_regex": ["^computed_with_status_"],
            "forbidden_status_regex": [
                "(^|_)pending($|_)", "internal_error", "extractor_exception", "retryable",
            ],
        },
        "manifest_chain": {
            "verify_all_assembly_outputs": True, "verify_all_configured_inputs": True,
            "verify_nested_path_sha256_descriptors": True,
            "verify_generator_hashes_when_resolvable": True,
        },
        "reports": {
            "preflight": "reports/preflight.json", "preflight_manifest": "reports/preflight.manifest.json",
            "validation": "reports/validation.json", "validation_manifest": "reports/validation.manifest.json",
            "maximum_retained_errors": 100,
        },
    }
    policy_path = root / "config/final_dataset_validation.yaml"
    write_yaml(policy_path, policy)
    return {
        "root": root, "policy": policy_path, "analysis": analysis_path,
        "assembly_manifest": assembly_manifest_path, "assembly_config": assembly_config_path,
        "outputs": outputs, "frames": frames, "ledger": ledger,
    }


def refresh_output(fixture: dict[str, Any], name: str, frame: pd.DataFrame) -> None:
    path = fixture["outputs"][name]
    frame.to_parquet(path, index=False)
    manifest = json.loads(fixture["assembly_manifest"].read_text(encoding="utf-8"))
    manifest["outputs"][name].update({"sha256": sha256(path), "rows": len(frame)})
    write_json(fixture["assembly_manifest"], manifest)


def error_codes(result: dict[str, Any]) -> set[str]:
    return set(result.get("error_counts_by_code", {}))


def test_preflight_is_read_only_and_blocks_absent_assembly(tmp_path: Path) -> None:
    root = tmp_path / "experiment"
    (root / "config").mkdir(parents=True)
    write_yaml(root / "config/final_dataset_assembly.yaml", {"schema_version": 1, "outputs": {}})
    union = root / "config/paper_metric_union.yaml"
    write_yaml(union, {"schema_version": 1, "metrics": []})
    write_yaml(root / "config/metric_pipeline_artifacts.yaml", {"schema_version": 1})
    write_yaml(root / "config/full_population_analysis_protocol.yaml", {
        "schema_version": 1,
        "authoritative_inputs": {"metric_union": {"path": str(union), "sha256": sha256(union)}},
    })
    policy = root / "config/final_dataset_validation.yaml"
    write_yaml(policy, {
        "schema_version": 1,
        "assembly": {
            "configuration": "config/final_dataset_assembly.yaml",
            "manifest": "manifests/08_final_dataset_assembly.json",
            "required_stage": "08_final_dataset_assembly", "required_complete": True,
        },
        "contracts": {
            "metric_union": "config/paper_metric_union.yaml",
            "metric_pipeline": "config/metric_pipeline_artifacts.yaml",
            "analysis_protocol": "config/full_population_analysis_protocol.yaml",
        },
        "datasets": {}, "reports": {"maximum_retained_errors": 10},
    })
    result = validator.preflight(policy)
    assert result["ready_to_validate"] is False
    assert result["datasets_opened"] is False
    assert result["blocked_reason"] == "assembly_manifest_absent"


def test_valid_final_dataset_allows_explicit_lower_bound(final_fixture: dict[str, Any]) -> None:
    gate = validator.preflight(final_fixture["policy"])
    assert gate["ready_to_validate"] is True, gate["errors"]
    result = validator.validate(final_fixture["policy"])
    assert result["valid"] is True, result["errors"]
    assert result["metric_count"] == 3
    assert result["datasets"]["row_preserving"]["metric_status_counts"][
        "resolved_lower_bound"
    ] == 1


def test_preflight_rejects_unattested_end_to_end_provenance(
    final_fixture: dict[str, Any],
) -> None:
    path = final_fixture["assembly_manifest"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["end_to_end_metric_provenance"]["family_verified"]["entropy"] = False
    manifest["end_to_end_metric_provenance"]["verified"] = False
    # A forged summary invariant cannot substitute for the detailed family proof.
    manifest["invariants"]["end_to_end_custom_metric_provenance_verified"] = True
    write_json(path, manifest)

    result = validator.preflight(final_fixture["policy"])
    assert result["ready_to_validate"] is False
    assert "end_to_end_provenance_attestation_invalid" in error_codes(result)


@pytest.mark.parametrize(
    ("value", "status", "expected_code"),
    [
        (None, "ok", "value_status_ok_null"),
        (7.0, "missing_issue_url", "value_status_failure_numeric"),
        (None, "pending", "forbidden_metric_status"),
        (None, "extractor_internal_error", "forbidden_metric_status"),
    ],
)
def test_rejects_status_value_contradictions(
    final_fixture: dict[str, Any], value: Any, status: str, expected_code: str,
) -> None:
    frame = final_fixture["frames"]["row_preserving"].copy()
    frame.loc[0, "product_common"] = value
    statuses = json.loads(frame.loc[0, "metric_status_map"])
    statuses["product_common"] = status
    frame.loc[0, "metric_status_map"] = canonical(statuses)
    refresh_output(final_fixture, "row_preserving", frame)
    result = validator.validate(final_fixture["policy"])
    assert result["validation_started"] is True
    assert result["valid"] is False
    assert expected_code in error_codes(result)


def test_rejects_python_only_value_on_java(final_fixture: dict[str, Any]) -> None:
    frame = final_fixture["frames"]["row_preserving"].copy()
    frame.loc[0, "product_py"] = 0.0
    statuses = json.loads(frame.loc[0, "metric_status_map"])
    statuses["product_py"] = "ok"
    frame.loc[0, "metric_status_map"] = canonical(statuses)
    refresh_output(final_fixture, "row_preserving", frame)
    result = validator.validate(final_fixture["policy"])
    assert "python_only_metric_on_non_python_row" in error_codes(result)


def test_rejects_duplicate_and_relational_key_drift(final_fixture: dict[str, Any]) -> None:
    frame = final_fixture["frames"]["row_preserving"].copy()
    frame.loc[1, "row_id"] = "r-java"
    refresh_output(final_fixture, "row_preserving", frame)
    result = validator.validate(final_fixture["policy"])
    assert {"duplicate_dataset_key", "relational_key_drift"} <= error_codes(result)


def test_rejects_cardinality_preserving_authoritative_key_substitution(
    final_fixture: dict[str, Any],
) -> None:
    frame = final_fixture["frames"]["row_preserving"].copy()
    frame.loc[1, "row_id"] = "r-substituted"
    refresh_output(final_fixture, "row_preserving", frame)
    result = validator.validate(final_fixture["policy"])
    assert "authoritative_key_drift" in error_codes(result)
    check = result["relational_key_checks"]["row_preserving_equals_row_population"]
    assert check["missing"] == 1
    assert check["extra"] == 1


def test_rejects_leaking_predictor_feature_allowlist(final_fixture: dict[str, Any]) -> None:
    analysis = yaml.safe_load(final_fixture["analysis"].read_text(encoding="utf-8"))
    analysis["metric_sets"]["leaking"] = {
        "expected_count": 1, "metrics": ["label_binary"],
    }
    analysis["prediction"]["scenarios"]["leak"] = {
        "languages": ["python"], "feature_set": "leaking",
    }
    write_yaml(final_fixture["analysis"], analysis)
    result = validator.validate(final_fixture["policy"])
    assert "predictor_feature_leakage" in error_codes(result)


def test_rejects_python_metric_in_cross_language_allowlist(final_fixture: dict[str, Any]) -> None:
    analysis = yaml.safe_load(final_fixture["analysis"].read_text(encoding="utf-8"))
    analysis["prediction"]["scenarios"]["cross_language"]["feature_set"] = "python_features"
    write_yaml(final_fixture["analysis"], analysis)
    result = validator.validate(final_fixture["policy"])
    assert "python_only_cross_language_feature" in error_codes(result)


def test_validates_language_keyed_feature_sets(final_fixture: dict[str, Any]) -> None:
    analysis = yaml.safe_load(final_fixture["analysis"].read_text(encoding="utf-8"))
    analysis["prediction"]["scenarios"]["language_keyed"] = {
        "languages": ["c_cpp", "java"],
        "feature_sets": {"c_cpp": "unified_common", "java": "unified_common"},
    }
    write_yaml(final_fixture["analysis"], analysis)
    result = validator.validate(final_fixture["policy"])
    assert result["valid"] is True, result["errors"]
    assert result["feature_allowlist_audit"]["scenario_feature_sets"][
        "language_keyed:c_cpp"
    ]["count"] == 1


def test_preflight_rejects_stale_output_and_nested_input_hashes(
    final_fixture: dict[str, Any],
) -> None:
    final_fixture["outputs"]["row_preserving"].write_bytes(b"stale")
    final_fixture["ledger"].write_bytes(b"stale-input")
    result = validator.preflight(final_fixture["policy"])
    assert result["ready_to_validate"] is False
    codes = error_codes(result)
    assert "assembly_output_hash_mismatch" in codes
    assert "assembly_input_hash_mismatch" in codes
    assert "nested_artifact_hash_mismatch" in codes


def test_validate_never_opens_incomplete_final_data(final_fixture: dict[str, Any]) -> None:
    manifest = json.loads(final_fixture["assembly_manifest"].read_text(encoding="utf-8"))
    manifest["complete"] = False
    write_json(final_fixture["assembly_manifest"], manifest)
    final_fixture["outputs"]["row_preserving"].write_bytes(b"not parquet")
    result = validator.validate(final_fixture["policy"])
    assert result["validation_started"] is False
    assert result["blocked_reason"] == "preflight_not_ready"


def test_cli_writes_only_its_report_bundle(final_fixture: dict[str, Any]) -> None:
    protected = [
        final_fixture["policy"], final_fixture["analysis"],
        final_fixture["assembly_manifest"], final_fixture["assembly_config"],
        final_fixture["ledger"], *final_fixture["outputs"].values(),
    ]
    before = {path: sha256(path) for path in protected}
    report = final_fixture["root"] / "reports/validation.json"
    manifest = final_fixture["root"] / "reports/validation.manifest.json"
    result = validator.main([
        "validate", "--config", str(final_fixture["policy"]),
        "--report", str(report), "--manifest", str(manifest),
    ])
    assert result == 0
    assert report.is_file() and manifest.is_file()
    assert {path: sha256(path) for path in protected} == before
