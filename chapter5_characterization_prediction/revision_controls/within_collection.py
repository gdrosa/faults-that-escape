#!/usr/bin/env python3
"""Predefined admission gate and, only if admitted, same-collection controls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import run_prediction as base
from model import PRODUCT
from prepare import components


def main():
    out = base.HERE / "within_collection"
    out.mkdir(exist_ok=False)
    frame = pd.read_parquet(base.LEDGER, columns=["row_id", "language", "source_corpus", "residuality", "label_status",
        "fixing_commit_sha", "faulty_code_sha256", "repo_slug"])
    component = components(frame[frame.language.eq("cpp")])
    frame = frame[frame.source_corpus.eq("cpp_local_nonresidual_candidates") &
                  frame.residuality.isin(["residual", "non_residual"])].copy()
    ledger_counts = frame.groupby("residuality").size().to_dict()
    metric_path = base.ROOT / "material/experiments/full_population_metrics/data/processed/canonical_source_metrics_faulty.parquet"
    metrics = pd.read_parquet(metric_path, columns=["row_id", "exact_entity_downstream_eligibility"] + PRODUCT,
                              filters=[("row_id", "in", frame.row_id.tolist())])
    frame = frame.merge(metrics, on="row_id", how="left", validate="one_to_one")
    eligibility_counts = frame.groupby(["residuality", "exact_entity_downstream_eligibility"], dropna=False).size()
    admission = [{"class": str(a), "eligibility": str(b), "rows": int(n)} for (a,b),n in eligibility_counts.items()]
    frame = frame[frame.exact_entity_downstream_eligibility.eq("eligible_exact_full_source_entity") &
                  frame.fixing_commit_sha.astype(str).str.fullmatch("[0-9a-f]{40}")].copy()
    conflicts = frame.groupby("faulty_code_sha256").residuality.nunique()
    conflicting = set(conflicts[conflicts.gt(1)].index)
    frame = frame[~frame.faulty_code_sha256.isin(conflicting)]
    frame = frame.sort_values("row_id").drop_duplicates("faulty_code_sha256").reset_index(drop=True)
    frame["event"] = [component(sha, body) for sha,body in
                       zip(frame.fixing_commit_sha,frame.faulty_code_sha256)]
    frame["project"] = frame.repo_slug
    frame["bug_label"] = frame.residuality.eq("residual").astype(int)
    event_counts = frame.groupby(["project", "residuality"]).event.nunique().unstack(fill_value=0)
    adequate = event_counts[(event_counts >= 5).all(axis=1)].index.tolist()
    kept = frame[frame.project.isin(adequate)].reset_index(drop=True)
    overall = kept.groupby("residuality").event.nunique().to_dict()
    gate = len(adequate) >= 3 and all(overall.get(k, 0) >= 20 for k in ("residual", "non_residual"))
    summary = {"target": "explicit source-ledger label within one acquisition collection, not independently verified release status",
        "ledger_sha256": base.file_hash(base.LEDGER), "metric_input_sha256": base.file_hash(metric_path),
        "script_sha256": base.file_hash(__file__), "explicit_ledger_counts": ledger_counts,
        "metric_admission": admission, "conflicting_body_hashes": len(conflicting),
        "eligible_deduplicated_rows": len(frame), "adequate_projects": adequate,
        "events_by_project_class": event_counts.reset_index().to_dict("records"),
        "candidate_rows_after_project_gate": len(kept), "candidate_event_counts": overall,
        "gate_passed": bool(gate), "gate": "3 projects each with >=5 observed fix components/class; >=20 components/class overall"}
    frame.drop(columns=PRODUCT).to_parquet(out / "admission_membership.parquet", index=False)
    if not gate:
        summary["result"] = "No model fitted: admission gate failed; source-label coexistence is not sufficient."
        base.dump(out / "results.json", summary)
        print(json.dumps(summary, indent=2))
        return
    specs = dict(base.refine.candidates())
    matrix = base.numeric(kept, np.zeros(len(kept)))[PRODUCT]
    y = kept.bug_label.to_numpy()
    oof = {name: np.full(len(kept), np.nan) for name in ("hist_7", "rf", "logit_1")}
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=base.SEED)
    for number,(fit,valid) in enumerate(splitter.split(kept,y,kept.event)):
        base.assert_disjoint(kept.iloc[fit], kept.iloc[valid])
        fitting = kept.iloc[fit]
        event_sizes = fitting.groupby("event").row_id.transform("size").to_numpy()
        weights = 1 / event_sizes
        grouping = fitting[["project", "bug_label"]].copy()
        grouping["weight"] = weights
        sums = grouping.groupby(["project", "bug_label"]).weight.transform("sum").to_numpy()
        weights = weights / sums
        weights *= len(fit) / weights.sum()
        for name in oof:
            model = base.refine.estimator(specs[name])
            model.fit(matrix.iloc[fit], y[fit], model__sample_weight=weights)
            oof[name][valid] = model.predict_proba(matrix.iloc[valid])[:,1]
        print(f"within-collection fold {number+1}/5",flush=True)
    event_weights = 1 / kept.groupby("event").row_id.transform("size").to_numpy()
    summary["scores"] = {name: base.historical.metrics(y,score,weights=event_weights) for name,score in oof.items()}
    summary["constant_baselines"] = {name: base.historical.metrics(y,np.full(len(y),value),weights=event_weights)
                                      for name,value in (("always_residual",1),("always_nonresidual",0))}
    kept[["row_id", "project", "event", "bug_label"]].assign(**oof).to_parquet(out / "predictions.parquet", index=False)
    base.dump(out / "results.json", summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
