#!/usr/bin/env python3
"""Recover a separately versioned structural-metric cohort from preserved data.

This does not reconstruct the unavailable historical full feature matrix.
Labels retain the original collection assignments. No labels or metric values
are predicted, imputed, borrowed across bodies, or copied from paper scores.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_ablation as experiment

HERE = Path(__file__).resolve().parent
STATIC = experiment.ROOT / "material/experiments/full_population_metrics/data/processed/canonical_source_metrics_faulty.parquet"
CORPORA = {
    "cpp_dsn_residual": 1, "cpp_local_nonresidual_candidates": 0,
    "java_dsn_residual": 1, "java_local_nonresidual_candidates": 0,
    "python_pyresbugs_public": 1, "python_historical_comparison": 0,
}
EXPECTED_COUNTS = {"cpp": (65325, 1942), "java": (65965, 2907), "python": (130754, 4988)}


def main():
    output = HERE / "inputs"
    if output.exists():
        raise RuntimeError("Reconstructed inputs already exist; do not overwrite evidence")
    ledger = pd.read_parquet(experiment.LEDGER, columns=[
        "row_id", "language", "source_corpus", "source_row_number", "source_classification",
        "faulty_code_sha256", "fixing_commit_sha", "repo_slug"])
    original_audit = json.loads((experiment.ARCHIVE / "data/audit.json").read_text())
    expected_ledger = next(v for k, v in original_audit["inputs"].items() if k.endswith("source_record_ledger.parquet"))
    assert experiment.sha256_file(experiment.LEDGER) == expected_ledger
    static = pd.read_parquet(STATIC, columns=["row_id"] + experiment.PRODUCT + [
        "entity_match_status", "matched_entity_source_sha256", "source_input_locator",
        "matched_entity_start_byte", "matched_entity_end_byte", "source_sha256"])
    assert ledger.row_id.is_unique and static.row_id.is_unique
    book = ledger.merge(static, on="row_id", how="left", validate="one_to_one")
    book["body_key"] = book.faulty_code_sha256
    recovered = book.faulty_code_sha256.eq("") & book.entity_match_status.eq("matched_exact")
    source_proofs = []
    for row in book.loc[recovered].itertuples():
        path = Path(row.source_input_locator)
        content = path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == row.source_sha256
        start, end = int(row.matched_entity_start_byte), int(row.matched_entity_end_byte)
        assert 0 <= start < end <= len(content)
        body_hash = hashlib.sha256(content[start:end]).hexdigest()
        assert body_hash == row.matched_entity_source_sha256
        book.loc[book.row_id.eq(row.row_id), "body_key"] = body_hash
        source_proofs.append({"row_id": row.row_id, "path": str(path), "file_sha256": row.source_sha256,
                              "start_byte": start, "end_byte": end, "body_sha256": body_hash})
    candidates = book[book.source_corpus.isin(CORPORA)].copy()
    candidates = candidates[~candidates.source_corpus.eq("java_local_nonresidual_candidates")
                            | candidates.source_classification.eq("pre-release")]
    candidates["label"] = candidates.source_corpus.map(CORPORA).astype(int)
    missing = candidates.body_key.fillna("").eq("")
    missing_ids = candidates.loc[missing, "row_id"].tolist()
    candidates = candidates[~missing]
    conflicts = candidates.groupby(["language", "body_key"]).label.nunique()
    conflicting_keys = set(conflicts[conflicts.gt(1)].index)
    conflicts_mask = pd.MultiIndex.from_frame(candidates[["language", "body_key"]]).isin(conflicting_keys)
    conflicting_ids = candidates.loc[conflicts_mask, "row_id"].tolist()
    assert len(conflicting_keys) == 11 and len(conflicting_ids) == 23
    candidates = candidates[~conflicts_mask].drop_duplicates(["language", "body_key"], keep="first")
    candidates["metric_source"] = "canonical_source_metrics_faulty"
    inputs = {str(experiment.LEDGER): expected_ledger, str(STATIC): experiment.sha256_file(STATIC),
              str(Path(__file__)): experiment.sha256_file(__file__)}
    reports = {}
    # Preserve archived measurements only at their exact original row identity.
    # There is no matching by function name, project, class or similar body.
    for language, (expected_nr, expected_r) in EXPECTED_COUNTS.items():
        selected = candidates[candidates.language.eq(language)]
        assert (int(selected.label.eq(0).sum()), int(selected.label.eq(1).sum())) == (expected_nr, expected_r)
        archived = []
        for kind in ("pool_used", "test"):
            path = experiment.ARCHIVE / "data" / f"{language}_{kind}.parquet"
            inputs[str(path)] = experiment.sha256_file(path)
            archived.append(pd.read_parquet(path, columns=["row_id", "bug_label"] + experiment.PRODUCT))
        archived = pd.concat(archived).drop_duplicates("row_id").set_index("row_id")
        historical_path = experiment.ARCHIVE / "data" / f"{language}_pool_membership.parquet"
        inputs[str(historical_path)] = experiment.sha256_file(historical_path)
        historical = pd.read_parquet(historical_path)
        assert set(historical.row_id) <= set(selected.row_id)
        check = selected.set_index("row_id").loc[historical.row_id]
        assert np.array_equal(check.label.to_numpy(), historical.bug_label.to_numpy())
        assert set(archived.index) <= set(selected.row_id)
        index = candidates.index[candidates.language.eq(language) & candidates.row_id.isin(archived.index)]
        saved = archived.loc[candidates.loc[index, "row_id"]]
        assert np.array_equal(saved.bug_label.to_numpy(), candidates.loc[index, "label"].to_numpy())
        canonical = candidates.loc[index, experiment.PRODUCT].to_numpy(dtype=float)
        old = saved[experiment.PRODUCT].to_numpy(dtype=float)
        equal = np.isclose(canonical, old, equal_nan=True).all(axis=1)
        candidates.loc[index, experiment.PRODUCT] = old
        candidates.loc[index, "metric_source"] = "archived_prediction_exact_row_id"
        reports[language] = {"rows": len(selected), "nr": expected_nr, "r": expected_r,
                             "archived_measurements": len(index), "identical_to_current_canonical": int(equal.sum()),
                             "historical_population_rows": original_audit["languages"][language]["full_population"],
                             "population_delta": len(selected) - original_audit["languages"][language]["full_population"]}
    # The static selection currently recovers one more Java body. Its identity is
    # retained, not silently dropped merely to obtain an old aggregate count.
    chosen = candidates[["row_id", "language", "label", "body_key", "metric_source"] + experiment.PRODUCT].copy()
    for (language, label), subset in chosen.groupby(["language", "label"]):
        reports[language].setdefault("feature_coverage", {})[str(label)] = {
            "rows": len(subset), "any_product": int(subset[experiment.PRODUCT].notna().any(axis=1).sum()),
            "all_product": int(subset[experiment.PRODUCT].notna().all(axis=1).sum()),
            "nonnull_by_feature": {c: int(subset[c].notna().sum()) for c in experiment.PRODUCT}}
    output.mkdir(exist_ok=False)
    chosen.to_parquet(output / "structural_cohort.parquet", index=False)
    book[["row_id", "language", "repo_slug", "fixing_commit_sha", "body_key"]].to_parquet(
        output / "component_ledger.parquet", index=False)
    experiment.dump(output / "recovered_source_proofs.json", source_proofs)
    manifest = {"complete": True, "historical_cohort_reproduced": False,
                "labels": "original_collection_assignments_not_independent_release_verification",
                "feature_view": "product_metrics_and_four_product_ratios", "feature_count": 19,
                "inputs": inputs, "languages": reports, "missing_body_rows_excluded": len(missing_ids),
                "missing_body_row_ids": missing_ids, "conflicting_row_ids": conflicting_ids,
                "outputs": {p.name: experiment.sha256_file(p) for p in output.iterdir()}}
    experiment.dump(output / "manifest.json", manifest)
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
