from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml


EXPERIMENT = Path(__file__).resolve().parents[1]
SCRIPTS = EXPERIMENT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_full_population_analysis as analysis  # noqa: E402


PROTOCOL = EXPERIMENT / "config/full_population_analysis_protocol.yaml"
UNION = EXPERIMENT / "config/paper_metric_union.yaml"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def bind_exact_repair_lineage(row: dict[str, Any], *, suffix: str = "0") -> None:
    for side in ("faulty", "fixed"):
        row.update({
            f"source_{side}_source_input_locator": f"git:p/r@{side}-{suffix}:x.py",
            f"source_{side}_matched_entity_qualified_name": "C.f",
            f"source_{side}_matched_enclosing_class_qualified_name": "C",
            f"source_{side}_matched_entity_start_line": 1,
            f"source_{side}_matched_entity_end_line": 2,
            f"source_{side}_matched_entity_start_byte": 0,
            f"source_{side}_matched_entity_end_byte": 10,
        })
    columns = analysis.repair_pair_lineage_columns()
    row["repair_pair_lineage_key"] = analysis.sha256_bytes(
        analysis.canonical_json({
            column: analysis.clean(row.get(column)) for column in columns
        }).encode("utf-8")
    )


def test_frozen_protocol_resolves_exact_metric_and_job_sets() -> None:
    validated = analysis.validate_protocol(PROTOCOL)
    sets = validated["metric_sets"]
    assert len(validated["inventory"]["all"]) == 89
    assert len(validated["inventory"]["pre_outcome"]) == 86
    assert len(sets["python_table_i_enumerated_82"]) == 82
    assert len(sets["python_released_83"]) == 83
    assert "class_countclasscoupled" in sets["python_released_83"]
    assert len(sets["characterization_candidates_44"]) == 44
    assert len(sets["characterization_executed_cpp_36"]) == 36
    assert len(sets["characterization_executed_java_36"]) == 36
    assert len(sets["unified_common_84"]) == 84

    characterization = analysis.characterization_jobs(validated["protocol"])
    prediction = analysis.prediction_jobs(validated["protocol"])
    assert len(characterization) == len({job["job_id"] for job in characterization}) == 854
    assert len(prediction) == len({job["job_id"] for job in prediction}) == 355
    assert {job["kind"] for job in characterization} == {
        "univariate", "multivariate", "issue", "repair",
    }
    assert {job["model"] for job in prediction if job["kind"] == "supervised"} == {
        "logistic_regression", "random_forest", "xgboost", "catboost",
    }
    assert {job["model"] for job in prediction if job["kind"].startswith("one_class")} == {
        "isolation_forest", "one_class_svm", "local_outlier_factor",
    }
    assert sum(job["model_protocol"] == "python_prediction_grid" for job in prediction) == 3
    ablations = [job for job in prediction if job["model_protocol"] == "reuse_full_view_parameters"]
    assert len(ablations) == 160
    assert all(job["tuning_parent_job_id"] for job in ablations)
    assert {job["analysis_cohort"] for job in characterization} == {
        "project_matched_balanced", "full_population",
    }
    assert all(job["protocol_role"] for job in characterization + prediction)
    assert validated["protocol"]["prediction"]["scenarios"][
        "characterization_diagnostic_group_cv"
    ]["cohort"] == "project_matched_balanced"


def test_feature_admissibility_is_exact_and_rejects_outcomes() -> None:
    validated = analysis.validate_protocol(PROTOCOL)
    protocol, inventory = validated["protocol"], validated["inventory"]
    for view in protocol["prediction"]["feature_views"]:
        features = analysis.feature_view(validated["metric_sets"]["unified_common_84"], view, protocol)
        analysis.validate_feature_set(features, protocol, inventory, label=view)
        assert not any(metric.startswith("issue_") for metric in features)
    for forbidden in (
        "issue_time_to_close_days", "label_binary", "delta_product_cyclomatic_signed",
        "product_cyclomatic_fixed", "repair_pair_status", "faulty_source_sha256",
    ):
        with pytest.raises(analysis.AnalysisError):
            analysis.validate_feature_set(
                [forbidden], protocol, inventory, label="forbidden-regression",
            )


def test_incomplete_assembly_gate_never_opens_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "experiment"
    (root / "config").mkdir(parents=True)
    (root / "config/paper_metric_union.yaml").write_bytes(UNION.read_bytes())
    write_json(root / "manifests/08_final_dataset_assembly.json", {
        "stage": "08_final_dataset_assembly", "complete": False,
    })
    monkeypatch.setattr(analysis, "EXPERIMENT", root)

    def forbidden_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("an incomplete assembly must not open a final dataset")

    monkeypatch.setattr(analysis, "parquet_metadata", forbidden_open)
    monkeypatch.setattr(analysis, "parquet_label_counts", forbidden_open)
    report = analysis.preflight(PROTOCOL, check_dependencies=False)
    assert report["ready_to_run"] is False
    assert report["invariants"]["final_dataset_files_opened"] is False
    assert report["validated_inputs"] == {}
    assert any("complete is not true" in blocker for blocker in report["blockers"])


def test_complete_hashed_assembly_is_the_only_gate_that_opens_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "experiment"
    (root / "config").mkdir(parents=True)
    (root / "config/paper_metric_union.yaml").write_bytes(UNION.read_bytes())
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    metric_union = yaml.safe_load(UNION.read_text(encoding="utf-8"))
    metrics = [row["id"] for row in metric_union["metrics"]]
    repair_metrics = metric_union["repair_protocol"]["base_metric_ids"]
    protocol["authoritative_inputs"]["datasets"]["clean_unified"]["expected_rows"] = 1
    protocol["authoritative_inputs"]["datasets"]["clean_unified"]["expected_label_counts"] = {"1": 1}
    protocol["authoritative_inputs"]["datasets"]["python_predictor"]["expected_rows"] = 1
    protocol_path = root / "analysis.yaml"
    write_yaml(protocol_path, protocol)

    status_map = json.dumps({metric: "ok" for metric in metrics}, sort_keys=True)
    common = {metric: 1.0 for metric in metrics}
    clean = pd.DataFrame([{
        **common, "row_id": "r1", "observation_id": "o1", "language": "python",
        "label_binary": 1, "label_text": "residual", "repo_slug": "p/r", "project": "p/r",
        "observation_commit": "a" * 40, "fixed_commit": "c" * 40,
        "path_at_observation": "x.py", "entity_qualified_name": "C.f",
        "faulty_source_sha256": "b" * 64,
        "source_faulty_matched_entity_source_sha256": "b" * 64,
        "issue_url_canonical": "https://github.com/p/r/issues/1", "metric_status_map": status_map,
    }])
    predictor = clean.drop(columns=["row_id", "observation_id", "label_text", "project"]).assign(
        predictor_row_id="p1", predictor_native_index=0, released_split="test",
        predictor_metric_join_status="ok_unique_population_lineage",
    )
    repair_values: dict[str, Any] = {}
    for metric in repair_metrics:
        repair_values.update({
            f"{metric}_faulty": 1.0, f"{metric}_fixed": 2.0,
            f"delta_{metric}_signed": 1.0, f"delta_{metric}_absolute": 1.0,
        })
    repair_statuses = {
        column: "ok" for metric in repair_metrics for column in (
            f"{metric}_faulty", f"{metric}_fixed",
            f"delta_{metric}_signed", f"delta_{metric}_absolute",
        )
    }
    repair_row = {
        **repair_values, "row_id": "r1", "observation_id": "o1", "language": "python",
        "label_binary": 1, "repo_slug": "p/r", "observation_commit": "a" * 40,
        "fixed_commit": "c" * 40, "repair_pair_status": "eligible_exact_faulty_fixed_pair",
        "repair_metric_status_map": json.dumps(repair_statuses),
        "repair_metric_provenance": json.dumps({
            "faulty": "canonical_source_and_project_metrics_faulty",
            "fixed": "canonical_source_and_project_metrics_fixed",
            "delta_formula": "fixed_minus_faulty_and_absolute_value",
        }),
        "source_faulty_selection_status": "selected_unique_exact",
        "source_fixed_selection_status": "selected_unique_exact",
        "source_faulty_selected_extraction_request_id": "xf",
        "source_fixed_selected_extraction_request_id": "xx",
        "source_faulty_source_sha256": "a" * 64,
        "source_fixed_source_sha256": "b" * 64,
        "source_faulty_matched_entity_source_sha256": "c" * 64,
        "source_fixed_matched_entity_source_sha256": "d" * 64,
    }
    bind_exact_repair_lineage(repair_row)
    repair = pd.DataFrame([repair_row])
    outputs: dict[str, Any] = {}
    for key, frame, relative in (
        ("clean_unified", clean, "data/processed/clean_labelled_metrics_unified.parquet"),
        ("predictor", predictor, "data/processed/python_predictor_cohort_metrics.parquet"),
        ("repair_clean_pairs", repair, "data/processed/repair_pairs_clean_observations.parquet"),
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        outputs[key] = {"path": str(path), "rows": len(frame), "sha256": digest(path)}
    assembly_path = root / "manifests/08_final_dataset_assembly.json"
    write_json(assembly_path, {
        "stage": "08_final_dataset_assembly", "complete": True,
        "contracts": {"paper_metric_union_sha256": digest(root / "config/paper_metric_union.yaml")},
        "invariants": protocol["authoritative_inputs"]["final_assembly_manifest"]["required_invariants"],
        "outputs": outputs,
    })
    validation_report_path = root / "results/validation/final_dataset_validation.json"
    write_json(validation_report_path, {
        "stage": "final_dataset_validation", "complete": True, "valid": True,
        "assembly_manifest": {"sha256": digest(assembly_path)},
    })
    write_json(root / "manifests/09_final_dataset_validation.json", {
        "stage": "09_final_dataset_validation", "complete": True,
        "assembly_manifest": {"sha256": digest(assembly_path)},
        "report": {"path": str(validation_report_path), "sha256": digest(validation_report_path)},
        "invariants": protocol["authoritative_inputs"]["final_validation_manifest"]["required_invariants"],
    })
    monkeypatch.setattr(analysis, "EXPERIMENT", root)
    report = analysis.preflight(protocol_path, check_dependencies=False)
    assert report["ready_to_run"] is True
    assert report["invariants"]["final_dataset_files_opened"] is True
    assert set(report["validated_inputs"]) == {"clean_unified", "python_predictor", "repair_pairs"}


def test_complete_assembly_without_independent_validation_never_opens_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "experiment"
    (root / "config").mkdir(parents=True)
    (root / "config/paper_metric_union.yaml").write_bytes(UNION.read_bytes())
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    protocol_path = root / "analysis.yaml"
    write_yaml(protocol_path, protocol)
    write_json(root / "manifests/08_final_dataset_assembly.json", {
        "stage": "08_final_dataset_assembly", "complete": True,
        "contracts": {"paper_metric_union_sha256": digest(root / "config/paper_metric_union.yaml")},
        "invariants": protocol["authoritative_inputs"]["final_assembly_manifest"]["required_invariants"],
        "outputs": {},
    })
    monkeypatch.setattr(analysis, "EXPERIMENT", root)

    def forbidden_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("final Parquets must remain closed before independent validation")

    monkeypatch.setattr(analysis, "parquet_metadata", forbidden_open)
    report = analysis.preflight(protocol_path, check_dependencies=False)
    assert report["ready_to_run"] is False
    assert report["invariants"]["final_dataset_files_opened"] is False
    assert any("validation manifest absent" in blocker for blocker in report["blockers"])


def test_transitive_components_and_fold_audits_are_leakage_free() -> None:
    frame = pd.DataFrame([
        {"row_id": "r0", "repo_slug": "a", "observation_commit": "1", "faulty_source_sha256": "x", "language_group": "python", "label_binary": 0},
        {"row_id": "r1", "repo_slug": "a", "observation_commit": "2", "faulty_source_sha256": "y", "language_group": "python", "label_binary": 1},
        {"row_id": "r2", "repo_slug": "b", "observation_commit": "3", "faulty_source_sha256": "y", "language_group": "python", "label_binary": 0},
        *[
            {"row_id": f"r{i}", "repo_slug": f"p{i}", "observation_commit": str(i), "faulty_source_sha256": f"h{i}", "language_group": "python", "label_binary": i % 2}
            for i in range(3, 12)
        ],
    ])
    keys = analysis.assign_leakage_components(frame, "row_id")
    assert keys.loc[0, "leakage_component_id"] == keys.loc[1, "leakage_component_id"]
    assert keys.loc[1, "leakage_component_id"] == keys.loc[2, "leakage_component_id"]
    planned_source = pd.concat([frame, keys], axis=1)
    folds = analysis.assign_component_folds(planned_source, folds=3, seed=42)
    planned = analysis._plan_rows(
        planned_source, "clean_unified", "row_id", "synthetic", fold=folds,
    )
    audits = analysis.cv_overlap_audits(planned, "synthetic", 3)
    analysis.validate_leakage_audits(audits)
    assert all(audit["project_key_overlap_count"] == 0 for audit in audits)
    assert all(audit["code_key_overlap_count"] == 0 for audit in audits)


def test_paper_external_audit_allows_only_explicit_project_overlap() -> None:
    frame = pd.DataFrame([
        {"fixed_role": "train", "project_key": "same", "revision_key": "r1", "fixed_revision_key": "f1", "code_key": "c1", "entity_key": "e1", "issue_key": "i1", "leakage_component_id": "project-component"},
        {"fixed_role": "test", "project_key": "same", "revision_key": "r2", "fixed_revision_key": "f2", "code_key": "c2", "entity_key": "e2", "issue_key": "i2", "leakage_component_id": "project-component"},
    ])
    audit = {"scenario": "python_external_paper_corrected", **analysis.split_overlap_audit(frame)}
    analysis.validate_leakage_audits([audit])
    strict = {**audit, "scenario": "python_external_strict"}
    with pytest.raises(analysis.AnalysisError):
        analysis.validate_leakage_audits([strict])


def test_statistics_are_tie_aware_clustered_and_fdr_corrected() -> None:
    np.testing.assert_allclose(
        analysis.benjamini_hochberg([0.01, 0.04, 0.03, None]),
        [0.03, 0.04, 0.04, np.nan], equal_nan=True,
    )
    assert analysis.cliffs_delta([2, 2, 3], [1, 2, 2]) == pytest.approx(5 / 9)
    result = analysis.mcnemar_exact([True, True, False, False], [True, False, True, False])
    assert result == {
        "left_correct_right_wrong": 1,
        "left_wrong_right_correct": 1,
        "discordant": 2,
        "p_value_raw": 1.0,
    }
    low, high = analysis.project_cluster_bootstrap_delta(
        pd.Series([1, 2, 5, 6]), pd.Series([0, 0, 1, 1]),
        pd.Series(["a", "b", "c", "d"]), replicates=50, seed=4,
    )
    assert np.isfinite(low) and np.isfinite(high) and low <= high


def test_weighted_cluster_delta_bootstrap_matches_literal_group_resampling() -> None:
    values = pd.Series([1, 4, 2, 5, 3, 6, 1, 7], dtype=float)
    labels = pd.Series([0, 1, 0, 1, 0, 1, 1, 0], dtype=int)
    groups = pd.Series(["a", "a", "b", "b", "c", "c", "d", "d"])
    replicates, seed = 80, 17
    observed = analysis.project_cluster_bootstrap_delta(
        values, labels, groups, replicates=replicates, seed=seed,
    )
    names = sorted(groups.unique())
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=replicates)
    literal: list[float] = []
    for weights in multiplicities:
        indexes = [
            index for name, count in zip(names, weights, strict=True)
            for _ in range(int(count)) for index in groups.index[groups.eq(name)]
        ]
        sample_values, sample_labels = values.loc[indexes], labels.loc[indexes]
        literal.append(analysis.cliffs_delta(
            sample_values[sample_labels.eq(1)], sample_values[sample_labels.eq(0)],
        ))
    np.testing.assert_allclose(observed, np.quantile(literal, [0.025, 0.975]))


def test_characterization_cohort_is_deterministic_balanced_and_same_project_pool() -> None:
    protocol = analysis.validate_protocol(PROTOCOL)["protocol"]
    rows: list[dict[str, Any]] = []
    for language, raw_language in (("c_cpp", "cpp"), ("java", "java"), ("python", "python")):
        for index, (label, project) in enumerate([
            (1, "shared"), (1, "shared"), (1, "residual-only"),
            (0, "shared"), (0, "shared"), (0, "shared"), (0, "negative-only"),
        ]):
            rows.append({
                "row_id": f"{language}-{index}", "observation_id": f"o-{language}-{index}",
                "language": raw_language, "label_binary": label,
                "repo_slug": f"{language}/{project}",
            })
    frame = pd.DataFrame(rows)
    first = analysis.build_characterization_cohorts(frame, protocol)
    second = analysis.build_characterization_cohorts(frame.sample(frac=1, random_state=9), protocol)
    pd.testing.assert_frame_equal(first, second)
    selected = first[first.project_matched_balanced]
    counts = selected.groupby(["language_group", "label_binary"]).size().unstack()
    assert (counts[0] == counts[1]).all()
    assert set(selected.repo_slug.str.rsplit("/", n=1).str[-1]) == {"shared"}


def _repair_fixture() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    validated = analysis.validate_protocol(PROTOCOL)
    inventory, protocol = validated["inventory"], copy.deepcopy(validated["protocol"])
    protocol["characterization"]["univariate"]["confidence_interval"]["replicates"] = 20
    status_columns = analysis.repair_status_columns(inventory)
    rows: list[dict[str, Any]] = []
    provenance = json.dumps({
        "faulty": "canonical_source_and_project_metrics_faulty",
        "fixed": "canonical_source_and_project_metrics_fixed",
        "delta_formula": "fixed_minus_faulty_and_absolute_value",
    })
    for index, label in enumerate((0, 0, 1, 1)):
        row: dict[str, Any] = {
            "row_id": f"r{index}", "observation_id": f"o{index}",
            "language": "cpp", "label_binary": label,
            "repo_slug": f"p{index // 2}", "repair_pair_status": "eligible_exact_faulty_fixed_pair",
            "observation_commit": f"{index + 1:040x}",
            "fixed_commit": f"{index + 11:040x}",
            "repair_metric_provenance": provenance,
            "source_faulty_selection_status": "selected_unique_exact",
            "source_fixed_selection_status": "selected_unique_exact",
            "source_faulty_selected_extraction_request_id": f"faulty-{index}",
            "source_fixed_selected_extraction_request_id": f"fixed-{index}",
            "source_faulty_source_sha256": "a" * 64,
            "source_fixed_source_sha256": "b" * 64,
            "source_faulty_matched_entity_source_sha256": "c" * 64,
            "source_fixed_matched_entity_source_sha256": "d" * 64,
        }
        bind_exact_repair_lineage(row, suffix=str(index))
        statuses = {column: "ok" for column in status_columns}
        for metric in inventory["repair"]:
            faulty = float(index + 1)
            fixed = faulty + (2 if label else 1)
            row[f"{metric}_faulty"] = faulty
            row[f"{metric}_fixed"] = fixed
            row[f"delta_{metric}_signed"] = fixed - faulty
            row[f"delta_{metric}_absolute"] = abs(fixed - faulty)
        row["repair_metric_status_map"] = json.dumps(statuses)
        rows.append(row)
    return pd.DataFrame(rows), inventory, protocol


def test_repair_analysis_requires_exact_pair_statuses_and_emits_all_four_views() -> None:
    repair, inventory, protocol = _repair_fixture()
    clean_frame = repair[[
        "row_id", "observation_id", "language", "label_binary", "repo_slug",
        "observation_commit", "fixed_commit",
    ]].copy()
    analysis.validate_repair_clean_observation_binding(repair, clean_frame)
    mask = analysis.validate_repair_pair_bindings(repair, inventory, {"ok", "ok_exact_revision"})
    result = analysis._repair_characterization(
        repair, "c_cpp", protocol, inventory, ["product_countline"],
        cohort="full_population", acceptance_mask=mask,
    )
    assert {row["analysis_input"] for row in result["records"]} == {
        "faulty", "fixed", "signed_delta", "absolute_delta",
    }
    assert all(row["analysis_cohort"] == "full_population" for row in result["records"])
    assert next(
        row for row in result["records"] if row["analysis_input"] == "signed_delta"
    )["repair_comparison_role"] == "paper_primary_fixed_minus_faulty"

    broken = repair.copy()
    broken.loc[0, "delta_product_countline_signed"] = 999.0
    with pytest.raises(analysis.AnalysisError, match="fixed minus faulty"):
        analysis.validate_repair_pair_bindings(broken, inventory, {"ok", "ok_exact_revision"})

    broken_lineage = repair.copy()
    broken_lineage.loc[0, "source_fixed_matched_entity_end_byte"] = 11
    with pytest.raises(analysis.AnalysisError, match="does not bind"):
        analysis.validate_repair_pair_bindings(
            broken_lineage, inventory, {"ok", "ok_exact_revision"},
        )
    mismatched_clean = clean_frame.copy()
    mismatched_clean.loc[0, "fixed_commit"] = "f" * 40
    with pytest.raises(analysis.AnalysisError, match="fixed_commit"):
        analysis.validate_repair_clean_observation_binding(repair, mismatched_clean)


def test_posthoc_model_summary_and_model_level_parameter_reuse_are_explicit() -> None:
    protocol = analysis.validate_protocol(PROTOCOL)["protocol"]
    aggregate = pd.DataFrame([
        {
            "scenario": "s", "feature_view": "full", "model": "a",
            "model_kind": "supervised", "model_protocol": "fixed",
            "protocol_role": "extension", "f1": 0.8,
            "balanced_accuracy": 0.7, "roc_auc": 0.9,
        },
        {
            "scenario": "s", "feature_view": "full", "model": "b",
            "model_kind": "supervised", "model_protocol": "fixed",
            "protocol_role": "extension", "f1": 0.7,
            "balanced_accuracy": 0.8, "roc_auc": 0.8,
        },
    ])
    summary = analysis.posthoc_model_summary(aggregate, protocol)
    assert summary.loc[summary.posthoc_best, "model"].tolist() == ["a"]
    assert not summary["unbiased_model_selection_estimate"].any()
    assert not summary["permitted_for_model_selection"].any()
    assert summary["summary_status"].eq("post_hoc_descriptive_comparison_only").all()

    parameters = {"n_estimators": 300, "random_state": 123}
    parent_job = {
        "job_id": "parent", "kind": "supervised", "scenario": "s", "fold": 1,
        "feature_view": "full", "model": "random_forest",
        "model_protocol": "unified_extension_fixed",
    }
    child_job = {
        "job_id": "child", "kind": "supervised", "scenario": "s", "fold": 1,
        "feature_view": "without_process", "model": "random_forest",
        "model_protocol": "reuse_full_view_parameters",
        "tuning_parent_job_id": "parent",
    }
    payloads = [
        {"job": parent_job, "metrics": {"tuning": {"fitted_parameters": parameters}}},
        {"job": child_job, "metrics": {"tuning": {
            "parameters": parameters, "fitted_parameters": parameters,
        }}},
    ]
    binding = analysis.tuning_reuse_bindings(payloads)
    assert binding["exact_parameter_reuse"].tolist() == [True]
    assert binding["matching_keys"].tolist() == ["scenario,fold,model"]


def test_worker_count_is_bounded_by_frozen_runtime_policy() -> None:
    protocol = analysis.validate_protocol(PROTOCOL)["protocol"]
    assert analysis.validate_worker_count(protocol, 4) == 4
    with pytest.raises(analysis.AnalysisError, match="--workers"):
        analysis.validate_worker_count(protocol, 0)
    with pytest.raises(analysis.AnalysisError, match="--workers"):
        analysis.validate_worker_count(protocol, 9)


def test_train_only_transform_never_learns_from_heldout_values() -> None:
    train = pd.DataFrame({"a": [1.0, np.nan, 3.0], "drop": [np.nan, np.nan, 1.0]})
    heldout = pd.DataFrame({"a": [10_000.0, np.nan], "drop": [8.0, 9.0]})
    transformer = analysis.TrainOnlyPreprocessor(minimum_nonmissing_fraction=0.5).fit(train)
    assert transformer.kept_features_ == ["a"]
    assert transformer.fit_rows_ == 3
    before = transformer.imputer_.statistics_.copy(), transformer.scaler_.mean_.copy()
    transformed = transformer.transform(heldout)
    after = transformer.imputer_.statistics_, transformer.scaler_.mean_
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    assert transformed.shape == (2, 1)


def test_status_acceptance_mask_is_prebuilt_once_and_index_safe() -> None:
    validated = analysis.validate_protocol(PROTOCOL)
    inventory = validated["inventory"]
    statuses = {metric: "ok" for metric in inventory["all"]}
    statuses["product_cyclomatic"] = "missing_source"
    frame = pd.DataFrame([
        {
            "metric_status_map": json.dumps(statuses),
            "product_cyclomatic": 99.0,
            "product_maxnesting": 2.0,
        }
    ], index=["row-a"])
    mask = analysis.build_metric_acceptance_mask(frame, inventory, {"ok"})
    assert not bool(mask.at["row-a", "product_cyclomatic"])
    assert bool(mask.at["row-a", "product_maxnesting"])
    values = analysis.status_masked_features(
        frame, ["product_cyclomatic", "product_maxnesting"], inventory, {"ok"},
        acceptance_mask=mask,
    )
    assert pd.isna(values.at["row-a", "product_cyclomatic"])
    assert values.at["row-a", "product_maxnesting"] == 2.0
    with pytest.raises(analysis.AnalysisError, match="cover"):
        analysis.status_masked_features(
            frame.rename(index={"row-a": "different"}), ["product_cyclomatic"],
            inventory, {"ok"}, acceptance_mask=mask,
        )


def test_grid_tuning_refits_preprocessing_inside_every_inner_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol = copy.deepcopy(analysis.validate_protocol(PROTOCOL)["protocol"])
    protocol["leakage_controls"]["inner_validation"]["folds"] = 2
    cfg = protocol["prediction"]["supervised_models"]["random_forest"]
    cfg["parameters"] = {"class_weight": "balanced", "n_jobs": 1}
    cfg["grid"] = {
        "n_estimators": [2, 3], "max_depth": [2], "min_samples_split": [2],
        "min_samples_leaf": [1],
    }
    X = pd.DataFrame({"a": np.arange(8, dtype=float), "b": [1, np.nan] * 4})
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1])
    groups = np.asarray(["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3"])
    fit_lengths: list[int] = []
    original = analysis.TrainOnlyPreprocessor.fit

    def spy(self: analysis.TrainOnlyPreprocessor, frame: pd.DataFrame) -> analysis.TrainOnlyPreprocessor:
        fit_lengths.append(len(frame))
        return original(self, frame)

    monkeypatch.setattr(analysis.TrainOnlyPreprocessor, "fit", spy)
    _, _, tuning = analysis._fit_supervised(
        "random_forest", X, y, groups, protocol, 42,
        model_protocol="python_prediction_grid",
    )
    assert fit_lengths.count(4) == 4
    assert fit_lengths.count(8) == 1
    assert tuning["preprocessing_fit_scope"] == "each_inner_training_fold_then_outer_training_partition"


def test_clean_only_one_class_fits_transformer_only_on_clean_rows() -> None:
    protocol = copy.deepcopy(analysis.validate_protocol(PROTOCOL)["protocol"])
    protocol["prediction"]["one_class_models"]["models"]["isolation_forest"]["n_estimators"] = 2
    X = pd.DataFrame({"a": [1.0, 2.0, 100.0, 200.0], "b": [1.0, 2.0, 3.0, 4.0]})
    y = np.asarray([0, 0, 1, 1])
    _, transformer, fitted = analysis._fit_one_class(
        "isolation_forest", X, y, protocol, clean_only=True,
    )
    assert transformer.fit_rows_ == 2
    assert len(fitted) == 2
    assert transformer.scaler_.mean_[0] == pytest.approx(1.5)


def test_unified_one_class_fit_cap_is_deterministic_and_group_diverse() -> None:
    protocol = copy.deepcopy(analysis.validate_protocol(PROTOCOL)["protocol"])
    protocol["prediction"]["one_class_models"]["models"]["isolation_forest"]["n_estimators"] = 2
    protocol["prediction"]["one_class_models"]["clean_only_extension"]["maximum_fit_rows"] = 2
    X = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0, 100.0, 200.0]},
        index=[f"r{index}" for index in range(6)],
    )
    y = np.asarray([0, 0, 0, 0, 1, 1])
    groups = np.asarray(["g0", "g0", "g1", "g1", "g2", "g3"])
    first = analysis.deterministic_group_round_robin_indices(
        X.index[:4], groups[:4], 2, 42,
    )
    second = analysis.deterministic_group_round_robin_indices(
        X.index[:4], groups[:4], 2, 42,
    )
    np.testing.assert_array_equal(first, second)
    assert len(set(groups[:4][first])) == 2
    _, transformer, fitted = analysis._fit_one_class(
        "isolation_forest", X, y, protocol, clean_only=True,
        groups=groups, seed=42,
    )
    assert len(fitted) == transformer.fit_rows_ == 2
    assert transformer.one_class_available_fit_rows_ == 4
    assert transformer.one_class_sampling_policy_ == "deterministic_leakage_component_round_robin"


def test_mcnemar_and_aggregate_outputs_preserve_paired_rows() -> None:
    rows: list[dict[str, Any]] = []
    truths = [0, 1, 0, 1]
    for model, predictions in (("m1", [0, 1, 1, 1]), ("m2", [0, 0, 0, 1])):
        for index, (truth, predicted) in enumerate(zip(truths, predictions, strict=True)):
            rows.append({
                "scenario": "pooled_group_cv", "fold": index % 2, "feature_view": "full",
                "model": model, "model_kind": "supervised",
                "model_protocol": "unified_extension_fixed", "protocol_role": "test",
                "analysis_row_id": f"r{index}",
                "y_true": truth, "y_pred": predicted, "score": float(predicted),
                "leakage_component_id": f"g{index}",
            })
    frame = pd.DataFrame(rows)
    mcnemar = analysis._pairwise_mcnemar(frame)
    assert set(mcnemar.comparison_scope) == {"fold", "aggregate_oof_or_fixed_test"}
    assert mcnemar.p_value_fdr_bh.notna().all()
    protocol = copy.deepcopy(analysis.validate_protocol(PROTOCOL)["protocol"])
    protocol["prediction"]["evaluation"]["confidence_intervals"]["replicates"] = 20
    aggregate = analysis.aggregate_prediction_metrics(frame, protocol, seed=42)
    assert len(aggregate) == 2
    assert set(aggregate.rows) == {4}


def test_shap_scope_is_limited_to_frozen_paper_diagnostics() -> None:
    protocol = analysis.validate_protocol(PROTOCOL)["protocol"]
    assert analysis.requires_shap({
        "scenario": "python_external_paper_corrected", "feature_view": "full", "kind": "supervised",
        "model": "random_forest",
    }, protocol)
    assert not analysis.requires_shap({
        "scenario": "python_external_paper_corrected", "feature_view": "full", "kind": "supervised",
        "model": "logistic_regression",
    }, protocol)
    assert not analysis.requires_shap({
        "scenario": "characterization_diagnostic_group_cv:java", "feature_view": "full", "kind": "supervised",
        "model": "xgboost",
    }, protocol)
    assert not analysis.requires_shap({
        "scenario": "pooled_group_cv", "feature_view": "full", "kind": "supervised", "model": "xgboost",
    }, protocol)
    assert not analysis.requires_shap({
        "scenario": "python_external_paper_corrected", "feature_view": "without_process", "kind": "supervised",
        "model": "xgboost",
    }, protocol)
