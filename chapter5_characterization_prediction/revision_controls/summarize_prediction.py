#!/usr/bin/env python3
"""Saved-prediction project uncertainty, with no test-based model selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_prediction as base

FOUR = ("accuracy", "recall", "f1", "specificity")


def confusion_cells(y, scores, weights=None):
    if weights is None:
        weights = np.ones(len(y))
    pred = scores >= .5
    return np.array([weights[(y==0)&~pred].sum(), weights[(y==0)&pred].sum(),
                     weights[(y==1)&~pred].sum(), weights[(y==1)&pred].sum()])


def four(cells):
    tn,fp,fn,tp = np.moveaxis(cells,-1,0)
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.stack([(tn+tp)/(tn+tp+fn+fp),tp/(tp+fn),
                         2*tp/(2*tp+fp+fn),tn/(tn+fp)],axis=-1)


def main():
    rng = np.random.default_rng(20261002)
    result = {"seed": 20261002, "bootstrap_replicates": 5000,
              "uncertainty": "paired project-cluster percentile intervals, conditional on saved predictions and selection",
              "script_sha256": base.file_hash(__file__), "languages": {}}
    for lang in ("cpp","java","python"):
        directory = base.OUT / lang
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["complete"]
        for name,digest in manifest["outputs"].items():
            assert base.file_hash(directory / name) == digest
        selection = json.loads((directory / "selection.json").read_text())
        frame = pd.read_parquet(directory / "test_predictions.parquet")
        y = frame.bug_label.to_numpy()
        primary_key = "corrected|" + manifest["new_primary"]
        fixed_key = manifest["historical_primary"]
        projects = sorted(frame.project.unique())
        policies = [c for c in frame if "|" in c]
        policies += ["always_residual", "always_nonresidual"]
        frame["always_residual"] = 1.
        frame["always_nonresidual"] = 0.
        cells = np.zeros((len(projects),len(policies),4))
        for p,project in enumerate(projects):
            take = frame.project.eq(project).to_numpy()
            for k,policy in enumerate(policies):
                cells[p,k] = confusion_cells(y[take],frame[policy].to_numpy()[take])
        weights = rng.multinomial(len(projects),np.full(len(projects),1/len(projects)),size=5000)
        draws = four((weights @ cells.reshape(len(projects),-1)).reshape(5000,len(policies),4))
        valid = np.isfinite(draws).all(axis=(1,2))
        draws = draws[valid]
        metrics = {}
        event_weights = 1 / frame.groupby("event").row_id.transform("size").to_numpy()
        for k,policy in enumerate(policies):
            scores = frame[policy].to_numpy()
            ci = np.percentile(draws[:,k], [2.5,97.5],axis=0)
            metrics[policy] = {"function_weighted": base.historical.metrics(y,scores),
                "event_weighted": base.historical.metrics(y,scores,weights=event_weights),
                "project_cluster_95": {metric: ci[:,j].tolist() for j,metric in enumerate(FOUR)},
                "confusion_cells_tn_fp_fn_tp": cells[:,k].sum(axis=0).astype(int).tolist()}
        comparisons = {}
        for title,left,right in (
            ("fixed_policy_correction_vs_replay",f"corrected|{fixed_key}",f"replay|{fixed_key}"),
            ("replay_vs_archive",f"replay|{fixed_key}",f"archived|{fixed_key}"),
            ("selected_correction_vs_archive",primary_key,f"archived|{fixed_key}")):
            delta = draws[:,policies.index(left)]-draws[:,policies.index(right)]
            intervals = np.percentile(delta,[2.5,97.5],axis=0)
            comparisons[title] = {metric: {"difference": metrics[left]["function_weighted"][metric]-
                                                         metrics[right]["function_weighted"][metric],
                                          "project_cluster_95": intervals[:,j].tolist()}
                                  for j,metric in enumerate(FOUR)}
        result["languages"][lang] = {"selection": selection, "primary_policy": primary_key,
            "historical_policy": fixed_key, "test_rows": len(frame), "positive": int(y.sum()),
            "projects": len(projects), "observed_event_components": int(frame.event.nunique()),
            "valid_draws": int(valid.sum()), "degenerate_draws": int((~valid).sum()),
            "metrics": metrics, "comparisons": comparisons, "runtime_seconds": manifest["duration_seconds"],
            "inputs": {"predictions_sha256":base.file_hash(directory / "test_predictions.parquet"),
                       "manifest_sha256":base.file_hash(directory / "manifest.json")}}
        print(lang,primary_key,metrics[primary_key]["function_weighted"],flush=True)
        print("  fixed-policy correction",comparisons["fixed_policy_correction_vs_replay"],flush=True)
    base.dump(base.OUT / "summary.json",result)


if __name__ == "__main__":
    main()
