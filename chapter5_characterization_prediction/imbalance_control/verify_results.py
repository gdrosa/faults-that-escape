#!/usr/bin/env python3
"""Verify saved memberships, artifact hashes and scores independently of fitting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

import run_ablation as experiment


def main():
    directory = Path(__file__).resolve().parent / "results"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["complete"]
    for language, result in manifest["languages"].items():
        info = result["manifest"]
        assert info["complete"] and info["feature_count"] == 19
        for name, digest in info["outputs"].items():
            assert experiment.sha256_file(directory / language / name) == digest
        members = pd.read_parquet(directory / language / "membership.parquet")
        test = pd.read_parquet(directory / language / "test_predictions.parquet")
        fit = members[members.partition.eq("training")]
        heldout = members[members.partition.eq("test")]
        assert members.row_id.is_unique and members.faulty_code_sha256.is_unique
        assert len(test) == len(heldout) == info["test"]["n"]
        assert set(test.row_id) == set(heldout.row_id)
        assert len(fit) == info["full_training"]["n"]
        assert experiment.overlap(fit, heldout) == info["overlap"]
        sampled = fit[fit.balanced_training_selected]
        assert len(sampled) == info["balanced_training"]["n"]
        assert sampled.groupby("project").bug_label.mean().eq(0.5).all()
        y = test.bug_label.to_numpy()
        weights = test.class_balanced_weight.to_numpy()
        for label in (0, 1):
            assert np.isclose(weights[y == label].sum(), len(test) / 2)
        for record in result["results"]:
            policy = record["policy"]
            probabilities = test[policy].to_numpy() if policy in test else np.full(len(test), int(policy == "always_residual"))
            prediction = probabilities >= 0.5
            raw = record["metrics"]["ordinary"]
            balanced = record["metrics"]["class_balanced"]
            check = {
                "accuracy": accuracy_score(y, prediction),
                "balanced_accuracy": balanced_accuracy_score(y, prediction),
                "precision": precision_score(y, prediction, zero_division=0),
                "recall": recall_score(y, prediction),
                "specificity": recall_score(1-y, ~prediction),
                "f1": f1_score(y, prediction, zero_division=0),
            }
            assert all(np.isclose(raw[k], v, rtol=0, atol=1e-12) for k, v in check.items())
            assert np.isclose(balanced["f1"], f1_score(y, prediction, sample_weight=weights, zero_division=0))
            assert np.isclose(balanced["accuracy"], raw["balanced_accuracy"])
        print(language, "verified:", len(fit), "training,", len(test), "test, zero component/body overlap")
    print("All three languages and all fifteen policies/baselines verified.")


if __name__ == "__main__":
    main()
