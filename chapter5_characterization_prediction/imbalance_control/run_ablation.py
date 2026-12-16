#!/usr/bin/env python3
"""Separate full-population sampling control; never changes primary results."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

for task_thread_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[task_thread_key] = "2"

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / "material/experiments/thesis_revision_experiments_20261002"
ARCHIVE = HERE.parent / "represented_projects"  # release layout
sys.path.insert(0, str(ARCHIVE / "code"))
from model import numeric_frame, PRODUCT, PROCESS, AGE
from prepare import components
import refine

LEDGER = ROOT / "material/experiments/full_population_metrics/data/interim/source_record_ledger.parquet"
EXPECTED_ROWS = {"cpp": 67267, "java": 68872, "python": 135742}
POLICIES = ("balanced", "full", "full_class_weighted")
SPLIT_SEED = 20261009
SAMPLING_SEED = 20260906
refine.JOBS = 2


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def inverse_class_weights(y):
    y = np.asarray(y, dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both classes are required for class-balanced weights")
    counts = np.bincount(y, minlength=2)
    return len(y) / (2.0 * counts[y])


def scores(y, probability, weights=None):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if len(y) != len(probability) or not np.isfinite(probability).all():
        raise ValueError("Invalid prediction vector")
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("Predictions must be probabilities")
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1], sample_weight=weights).ravel()
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    return {
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": recall,
        "specificity": specificity,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "roc_auc": float(roc_auc_score(y, probability, sample_weight=weights)),
        "average_precision": float(average_precision_score(y, probability, sample_weight=weights)),
        "confusion": {k: float(v) for k, v in zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))},
    }


def evaluate(y, probability):
    raw = scores(y, probability)
    balanced = scores(y, probability, inverse_class_weights(y))
    assert np.isclose(raw["recall"], balanced["recall"])
    assert np.isclose(raw["specificity"], balanced["specificity"])
    assert np.isclose(raw["balanced_accuracy"], balanced["accuracy"])
    return {"ordinary": raw, "class_balanced": balanced}


def balanced_sample(frame):
    selected = []
    for _, project in frame.groupby("project", sort=True):
        count = min(int(project.bug_label.eq(0).sum()), int(project.bug_label.eq(1).sum()))
        if count:
            for label in (0, 1):
                selected.append(project[project.bug_label.eq(label)].sample(n=count, random_state=SAMPLING_SEED))
    if not selected:
        raise ValueError("No training project contains both classes")
    return pd.concat(selected).sort_values("row_id").reset_index(drop=True)


def overlap(fit, test):
    result = {}
    for column in ("row_id", "event", "faulty_code_sha256"):
        shared = set(fit[column].dropna()) & set(test[column].dropna())
        result[column] = len(shared)
        if shared:
            raise ValueError(f"Training/test overlap in {column}: {len(shared)}")
    return result


def counts(frame):
    return {"n": len(frame), "nr": int(frame.bug_label.eq(0).sum()),
            "r": int(frame.bug_label.eq(1).sum()), "projects": int(frame.project.nunique()),
            "components": int(frame.event.nunique()), "residual_fraction": float(frame.bug_label.mean())}


def product_frame(frame):
    numeric = numeric_frame(frame)
    ratios = ["ratio_" + c + "_per_loc" for c in (
        "product_cyclomatic", "product_countstmt", "product_halsteadtotaloperators", "product_halsteadtotaloperands")]
    return numeric[PRODUCT + ratios]


def prepare(cohort, ledger, lang, audit):
    book = ledger[ledger.language.eq(lang)].copy()
    component = components(book)
    book["event"] = [component(sha, body) for sha, body in zip(book.fixing_commit_sha, book.faulty_code_sha256)]
    joined = cohort[cohort.language.eq(lang)].drop(columns=["repo_slug", "residuality"], errors="ignore").merge(
        book[["row_id", "repo_slug", "event", "faulty_code_sha256"]],
        on="row_id", how="left", validate="one_to_one")
    if len(joined) != EXPECTED_ROWS[lang] or joined.event.isna().any():
        raise ValueError(f"Incomplete cohort for {lang}")
    joined["project"] = joined.repo_slug
    joined["bug_label"] = joined.label.astype(int)
    assert set(joined.bug_label) == {0, 1}
    assert joined.row_id.is_unique and joined.faulty_code_sha256.is_unique
    membership = pd.read_parquet(ARCHIVE / "data" / f"{lang}_pool_membership.parquet")
    original_test = pd.read_parquet(ARCHIVE / "data" / f"{lang}_test.parquet")
    for saved in (membership, original_test):
        recovered = joined.set_index("row_id").loc[saved.row_id]
        assert np.array_equal(recovered.bug_label.to_numpy(), saved.bug_label.to_numpy())
        paired = pd.DataFrame({"old": saved.event.to_numpy(), "recovered": recovered.event.to_numpy()})
        assert paired.groupby("old").recovered.nunique().eq(1).all()
    if lang in ("cpp", "java"):
        import gzip
        name = "manybugs" if lang == "cpp" else "defects4j"
        path = ROOT / "material/experiments/thesis_chapter5/experiments/rq4_heuristic_benchmarks/results/original_benchmarks" / (name + ".jsonl.gz")
        content = gzip.decompress(path.read_bytes())
        expected_hash = next(v for k, v in audit["inputs"].items() if name + "_extracted_v3.jsonl" in k)
        assert hashlib.sha256(content).hexdigest() == expected_hash
        commits = {str(json.loads(line).get("fixed_commit", "")).lower() for line in content.splitlines() if line.strip()}
        touched = set(book.loc[book.fixing_commit_sha.fillna("").str.lower().isin(commits), "event"])
    else:
        touched = set(book.loc[book.source_corpus.eq("python_bugsinpy_external"), "event"])
    external = joined.event.isin(touched)
    expected = audit["languages"][lang]["blocked_external_connected"]
    if int(external.sum()) != expected:
        raise ValueError(f"Cannot reproduce external exclusions for {lang}")
    return joined[~external].sort_values("row_id").reset_index(drop=True), int(external.sum())


def run_language(cohort, ledger, lang, audit, directory):
    started = time.monotonic()
    directory.mkdir(exist_ok=False)
    frame, external_count = prepare(cohort, ledger, lang, audit)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    fit_index, test_index = next(splitter.split(frame, frame.bug_label, frame.event))
    full = frame.iloc[fit_index].reset_index(drop=True)
    test = frame.iloc[test_index].reset_index(drop=True)
    overlap_report = overlap(full, test)
    balanced = balanced_sample(full)
    tests = test[["row_id", "project", "event", "faulty_code_sha256", "bug_label"]].copy()
    tests["class_balanced_weight"] = inverse_class_weights(test.bug_label)
    membership = frame[["row_id", "project", "event", "faulty_code_sha256", "bug_label"]].copy()
    membership["partition"] = "training"
    membership.loc[test_index, "partition"] = "test"
    membership["balanced_training_selected"] = membership.row_id.isin(balanced.row_id)
    membership.to_parquet(directory / "membership.parquet", index=False)
    manifest = {
        "language": lang, "complete": False, "split_seed": SPLIT_SEED,
        "sampling_seed": SAMPLING_SEED, "test_fold": 0, "folds": 5,
        "threshold": 0.5, "feature_view": "product_metrics_and_four_product_ratios", "feature_count": 19,
        "cohort": counts(frame), "full_training": counts(full), "test": counts(test),
        "balanced_training": counts(balanced), "external_excluded": external_count,
        "overlap": overlap_report,
    }
    name = json.loads((PRIOR / "prediction" / lang / "selection.json").read_text())["primary"]["model"]
    params = dict(refine.candidates())[name]
    if params["family"] not in ("hist", "xgb"):
        raise ValueError("Protocol requires a primary histogram or XGBoost learner")
    manifest.update({"model": name, "parameters": params, "model_seed": refine.SEED})
    dump(directory / "manifest.json", manifest)
    matrix_test = product_frame(test).reset_index(drop=True)
    assert matrix_test.shape[1] == 19
    records = []
    for policy in POLICIES:
        fit = balanced if policy == "balanced" else full
        weights = inverse_class_weights(fit.bug_label) if policy == "full_class_weighted" else np.ones(len(fit))
        matrix_fit = product_frame(fit).reset_index(drop=True)
        pipeline = refine.estimator(params)
        print(f"[{lang}] {policy}: train={len(fit)}, R={int(fit.bug_label.sum())}, test={len(test)}", flush=True)
        with threadpool_limits(limits=2):
            pipeline.fit(matrix_fit, fit.bug_label.to_numpy(), model__sample_weight=weights)
            probability = pipeline.predict_proba(matrix_test)[:, 1]
        tests[policy] = probability
        records.append({"policy": policy, "training": counts(fit), "metrics": evaluate(test.bug_label, probability)})
        print(f"[{lang}] {policy} finished after {time.monotonic()-started:.1f}s", flush=True)
    for policy, value in (("always_nonresidual", 0.0), ("always_residual", 1.0)):
        records.append({"policy": policy, "training": None,
                        "metrics": evaluate(test.bug_label, np.full(len(test), value))})
    tests.to_parquet(directory / "test_predictions.parquet", index=False)
    dump(directory / "results.json", records)
    manifest.update({"complete": True, "duration_seconds": time.monotonic()-started,
                     "outputs": {p.name: sha256_file(p) for p in directory.iterdir() if p.name != "manifest.json"}})
    dump(directory / "manifest.json", manifest)
    return {"manifest": manifest, "results": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=HERE / "inputs/structural_cohort.parquet")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    arguments = parser.parse_args()
    if not arguments.cohort.is_file():
        parser.error("Run reconstruct_cohort.py first; no result can be generated without verified inputs")
    actual_hash = sha256_file(arguments.cohort)
    reconstruction_path = arguments.cohort.parent / "manifest.json"
    reconstruction = json.loads(reconstruction_path.read_text())
    if not reconstruction.get("complete") or actual_hash != reconstruction["outputs"].get(arguments.cohort.name):
        parser.error("Cohort is incomplete or differs from its reconstruction manifest")
    for name, expected in reconstruction["outputs"].items():
        if sha256_file(arguments.cohort.parent / name) != expected:
            parser.error("Reconstruction artifact changed: " + name)
    audit = json.loads((ARCHIVE / "data/audit.json").read_text())
    expected_ledger_hash = next(v for k, v in audit["inputs"].items() if k.endswith("source_record_ledger.parquet"))
    if sha256_file(LEDGER) != expected_ledger_hash:
        parser.error("Source ledger no longer matches the original experiment")
    if arguments.output_dir.exists():
        parser.error("Output directory already exists; historical results will not be overwritten")
    cohort = pd.read_parquet(arguments.cohort)
    ledger = pd.read_parquet(arguments.cohort.parent / "component_ledger.parquet").rename(columns={"body_key": "faulty_code_sha256"})
    corpus = pd.read_parquet(LEDGER, columns=["row_id", "source_corpus"])
    ledger = ledger.merge(corpus, on="row_id", how="left", validate="one_to_one")
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    global_manifest = {
        "complete": False, "cohort": {"path": str(arguments.cohort.resolve()), "sha256": actual_hash},
        "ledger_sha256": expected_ledger_hash,
        "reconstruction_manifest": reconstruction,
        "reconstruction_manifest_sha256": sha256_file(reconstruction_path),
        "inputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in (
            Path(__file__), HERE / "protocol.md", ARCHIVE / "code/model.py", ARCHIVE / "code/refine.py",
            ARCHIVE / "code/prepare.py", ARCHIVE / "data/audit.json")},
        "packages": {k: importlib.metadata.version(k) for k in ("numpy", "pandas", "scikit-learn", "pyarrow", "xgboost")},
        "languages": {},
    }
    for name in ("manybugs", "defects4j"):
        path = ROOT / "material/experiments/thesis_chapter5/experiments/rq4_heuristic_benchmarks/results/original_benchmarks" / (name + ".jsonl.gz")
        global_manifest["inputs"][str(path.relative_to(ROOT))] = sha256_file(path)
    dump(arguments.output_dir / "manifest.json", global_manifest)
    for lang in EXPECTED_ROWS:
        for kind in ("pool_membership", "test"):
            p = ARCHIVE / "data" / f"{lang}_{kind}.parquet"
            global_manifest["inputs"][str(p.relative_to(ROOT))] = sha256_file(p)
        p = PRIOR / "prediction" / lang / "selection.json"
        global_manifest["inputs"][str(p.relative_to(ROOT))] = sha256_file(p)
        global_manifest["languages"][lang] = run_language(cohort, ledger, lang, audit, arguments.output_dir / lang)
        dump(arguments.output_dir / "manifest.json", global_manifest)
    global_manifest["complete"] = True
    dump(arguments.output_dir / "manifest.json", global_manifest)


if __name__ == "__main__":
    main()
