#!/usr/bin/env python3
"""Post-review fold-isolation experiment; never runs or imports BugGen."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "2")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = HERE.parent / "represented_projects"  # release layout
sys.path.insert(0, str(ARCHIVE / "code"))
import refine
from model import numeric_frame
import final as historical

ENTROPY_SCRIPT = HERE.parents[1] / "chapter3_dataset/builder/scripts/entropy_metrics.py"  # release layout
spec = importlib.util.spec_from_file_location("archived_entropy", ENTROPY_SCRIPT)
entropy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = entropy
spec.loader.exec_module(entropy)
LEDGER = ROOT / "material/experiments/full_population_metrics/data/interim/source_record_ledger.parquet"
VIEWS = ("metrics", "metrics_noentropy", "metrics+embed")
SEED = 20260910
refine.JOBS = 2
OUT = HERE / "prediction"


def file_hash(path):
    return entropy.sha256_file(Path(path))


def identity_hash(values):
    return hashlib.sha256(("\n".join(map(str, values)) + "\n").encode()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def assert_disjoint(fit, hold):
    report = {}
    for column in ("row_id", "event", "faulty_code_sha256"):
        left = set(fit[column].dropna().astype(str)) - {"", "nan", "None"}
        right = set(hold[column].dropna().astype(str)) - {"", "nan", "None"}
        report[column] = len(left & right)
        if report[column]:
            raise ValueError(f"{column} overlaps: {report[column]}")
    return report


def load_data(lang):
    pool = pd.read_parquet(ARCHIVE / "data" / f"{lang}_pool_used.parquet")
    train = pool[pool.frozen_development].reset_index(drop=True)
    test = pd.read_parquet(ARCHIVE / "data" / f"{lang}_test.parquet").reset_index(drop=True)
    expected = np.load(ARCHIVE / "final_v1" / f"oof_{lang}_frozen.npz")
    assert np.array_equal(train.row_id.to_numpy(), expected["row_id"])
    assert np.array_equal(train.bug_label.to_numpy(), expected["y"])
    source = pd.read_parquet(LEDGER, columns=["row_id", "faulty_code", "faulty_code_sha256"],
                             filters=[("row_id", "in", train.row_id.tolist() + test.row_id.tolist())])
    assert source.row_id.is_unique
    source = source.set_index("row_id")
    for frame in (train, test):
        assert frame.row_id.isin(source.index).all()
        aligned = source.loc[frame.row_id]
        assert np.array_equal(aligned.faulty_code_sha256.astype(str).to_numpy(),
                              frame.faulty_code_sha256.astype(str).to_numpy())
        frame["faulty_code"] = aligned.faulty_code.to_numpy()
        for row in frame.itertuples():
            body = entropy.source_text(row.faulty_code)
            if body:
                assert hashlib.sha256(body.encode()).hexdigest() == row.faulty_code_sha256
    assert_disjoint(train, test)
    return train, test


def embedding_matrix(lang, frame):
    data = np.load(ARCHIVE / "embeddings" / f"embeddings_{lang}.npz", allow_pickle=False)
    lookup = {row: i for i, row in enumerate(data["row_id"].tolist())}
    values = np.zeros((len(frame), data["vectors"].shape[1]), dtype=np.float32)
    for j, row in enumerate(frame.row_id):
        if row in lookup:
            values[j] = data["vectors"][lookup[row]]
    return values


def fill_embeddings(fit, other):
    available = np.isfinite(fit).all(axis=1) & (np.abs(fit).sum(axis=1) > 0)
    fill = fit[available].mean(axis=0) if available.any() else np.zeros(fit.shape[1])
    outputs = []
    for values in (fit, other):
        block = values.copy()
        present = np.isfinite(block).all(axis=1) & (np.abs(block).sum(axis=1) > 0)
        block[~present] = fill
        outputs.append(pd.DataFrame(block, columns=[f"emb_{j:03d}" for j in range(block.shape[1])]))
    return outputs, fill


def language_runtime():
    binary = Path("/mnt/ssd/giuseppe/fault_pred/new_training/dataset/kenlm/build/bin")
    boost = ROOT / "material/experiments/full_population_metrics/tools/boost-1.83/usr/lib/x86_64-linux-gnu"
    return entropy.Runtime(binary / "lmplz", binary / "build_binary", binary / "query", boost)


def lm_score(rows, fit_indices, score_indices, directory, runtime):
    directory.mkdir(parents=True, exist_ok=False)
    corpus = directory / "training.txt"
    # write_corpus historically names its source fixed_lines. Here that field
    # deliberately aliases normalized FAULTY training code, never fixed code.
    lines, corpus_hash = entropy.write_corpus(rows, fit_indices, corpus)
    if not lines:
        raise ValueError("empty fitting corpus")
    arpa = directory / "model.arpa"
    environment = runtime.environment()
    entropy.run_command([str(runtime.lmplz), "-o", "5", "-S", "256M", "--discount_fallback"],
                        stdin=corpus, stdout=arpa, stderr=directory / "lmplz.stderr",
                        environment=environment, timeout=600)
    scores, evidence = entropy.score_side(rows, score_indices, "faulty", arpa, runtime.query,
                                          directory, environment, 90)
    values = np.asarray([scores[i][0] if scores[i][0] is not None else np.nan for i in score_indices])
    dump(directory / "manifest.json", {
        "training_rows": len(fit_indices), "training_lines": lines,
        "training_ids_sha256": identity_hash(rows[i]["row_id"] for i in fit_indices),
        "scored_ids_sha256": identity_hash(rows[i]["row_id"] for i in score_indices),
        "corpus_sha256": corpus_hash, "model_sha256": file_hash(arpa), "evidence": evidence})
    return values


def numeric(frame, entropies):
    result = numeric_frame(frame).reset_index(drop=True)
    result["entropy_p90"] = entropies
    return result


def assemble(view, numbers, embeddings):
    if view == "metrics_noentropy":
        return numbers.drop(columns=["entropy_p90"])
    if view == "metrics+embed":
        return pd.concat([numbers, embeddings], axis=1)
    return numbers


def choose(records):
    return sorted(records, key=lambda r: (-r["cv_min4"], -r["cv_mean4"], r["view"], r["model"]))[0]


def run(lang):
    start = time.monotonic()
    directory = OUT / lang
    directory.mkdir(parents=True, exist_ok=False)
    train, test = load_data(lang)
    embed_train, embed_test = embedding_matrix(lang, train), embedding_matrix(lang, test)
    rows = []
    for frame in (train, test):
        for row in frame.itertuples():
            lines, status = entropy.normalize_snippet(row.faulty_code, lang)
            rows.append({"row_id": row.row_id, "faulty_lines": lines, "fixed_lines": lines,
                         "normalization": status})
    runtime = language_runtime()
    runtime_info = entropy.validate_runtime(runtime)
    packages = {k: importlib.metadata.version(k) for k in
                ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "xgboost", "pyarrow")}
    input_paths = [LEDGER, Path(__file__).resolve(), ENTROPY_SCRIPT, HERE / "protocol.md",
                   ARCHIVE / "data" / f"{lang}_pool_used.parquet",
                   ARCHIVE / "data" / f"{lang}_test.parquet",
                   ARCHIVE / "embeddings" / f"embeddings_{lang}.npz",
                   ARCHIVE / "code/refine.py", ARCHIVE / "code/model.py"]
    manifest = {"language": lang, "seed": SEED, "folds": 5, "crossfit_folds": 4,
                "packages": packages, "runtime": runtime_info,
                "inputs": {str(p.relative_to(ROOT)): file_hash(p) for p in input_paths},
                "outer_overlap": assert_disjoint(train, test), "train_rows": len(train),
                "test_rows": len(test), "missing_training_bodies": sum(not r["faulty_lines"] for r in rows[:len(train)]),
                "missing_training_vectors": int(sum(np.abs(embed_train).sum(axis=1) == 0)),
                "missing_test_vectors": int(sum(np.abs(embed_test).sum(axis=1) == 0)), "fold_details": []}
    dump(directory / "manifest.json", manifest)
    y = train.bug_label.to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(train, y, train.event))
    fold_ids = np.full(len(train), -1)
    oof_entropy = np.full(len(train), np.nan)
    specs = dict(refine.candidates())
    keys = [f"{v}|{m}" for v in VIEWS for m in specs]
    oof = {key: np.full(len(train), np.nan) for key in keys}
    for index, (fit_indices, valid_indices) in enumerate(folds):
        print(f"[{lang}] preparing fold {index + 1}/5", flush=True)
        fit, valid = train.iloc[fit_indices], train.iloc[valid_indices]
        overlap = assert_disjoint(fit, valid)
        fit_entropy = np.full(len(fit), np.nan)
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
        for subfold, (subfit, subvalid) in enumerate(inner.split(fit, fit.bug_label, fit.event)):
            assert_disjoint(fit.iloc[subfit], fit.iloc[subvalid])
            fit_entropy[subvalid] = lm_score(rows, fit_indices[subfit].tolist(), fit_indices[subvalid].tolist(),
                                             directory / "entropy" / f"fold-{index}-crossfit-{subfold}", runtime)
        valid_entropy = lm_score(rows, fit_indices.tolist(), valid_indices.tolist(),
                                  directory / "entropy" / f"fold-{index}-validation", runtime)
        oof_entropy[valid_indices] = valid_entropy
        fold_ids[valid_indices] = index
        numbers_fit, numbers_valid = numeric(fit, fit_entropy), numeric(valid, valid_entropy)
        (vectors_fit, vectors_valid), fill = fill_embeddings(embed_train[fit_indices], embed_train[valid_indices])
        np.savez_compressed(directory / f"features_fold_{index}.npz", fit_rows=fit_indices,
                            valid_rows=valid_indices, fit_entropy=fit_entropy,
                            valid_entropy=valid_entropy, embedding_fill=fill)
        for view in VIEWS:
            fit_matrix = assemble(view, numbers_fit, vectors_fit)
            valid_matrix = assemble(view, numbers_valid, vectors_valid)
            for name, params in specs.items():
                pipeline = refine.estimator(params)
                pipeline.fit(fit_matrix, y[fit_indices], model__sample_weight=np.ones(len(fit_indices)))
                oof[f"{view}|{name}"][valid_indices] = pipeline.predict_proba(valid_matrix)[:, 1]
            print(f"[{lang}] fold {index + 1}/5 {view} finished ({time.monotonic()-start:.0f}s)", flush=True)
        manifest["fold_details"].append({"fold": index, "overlap": overlap,
                                         "fit_rows": len(fit), "validation_rows": len(valid),
                                         "fit_ids_sha256": identity_hash(fit.row_id),
                                         "validation_ids_sha256": identity_hash(valid.row_id),
                                         "features_sha256": file_hash(directory / f"features_fold_{index}.npz")})
        dump(directory / "manifest.json", manifest)
        np.savez_compressed(directory / "oof_partial.npz", **oof)
    records = []
    for key, values in oof.items():
        assert np.isfinite(values).all()
        view, name = key.split("|")
        scores = historical.metrics(y, values)
        lo, mean = historical.objective(scores)
        records.append({"language": lang, "view": view, "model": name, "cv_min4": lo, "cv_mean4": mean,
                        **{"cv_" + k: v for k, v in scores.items()}})
    pd.DataFrame(records).to_csv(directory / "development_grid.csv", index=False)
    winners = {view: choose([r for r in records if r["view"] == view]) for view in VIEWS}
    primary = choose(list(winners.values()))
    # Winners are persisted before any test score is calculated.
    dump(directory / "selection.json", {"views": winners, "primary": primary, "threshold": 0.5})
    old_grid = pd.read_csv(ARCHIVE / "final_v1" / f"grid_{lang}.csv")
    old_grid = old_grid[old_grid.pool.eq("frozen")]
    old_primary = old_grid.sort_values(["cv_min4", "cv_mean4", "view", "model"],
                                       ascending=[False, False, True, True]).iloc[0]
    requested = {f"{r['view']}|{r['model']}" for r in winners.values()}
    historical_key = f"{old_primary['view']}|{old_primary['model']}"
    requested.add(historical_key)
    test_indices = list(range(len(train), len(rows)))
    test_entropy = lm_score(rows, list(range(len(train))), test_indices,
                             directory / "entropy/final-test", runtime)
    numbers_train, numbers_test = numeric(train, oof_entropy), numeric(test, test_entropy)
    (vectors_train, vectors_test), fill = fill_embeddings(embed_train, embed_test)
    predictions = test[["row_id", "event", "project", "bug_label"]].copy()
    test_records = []
    for key in sorted(requested):
        view, name = key.split("|")
        pipeline = refine.estimator(specs[name])
        pipeline.fit(assemble(view, numbers_train, vectors_train), y, model__sample_weight=np.ones(len(y)))
        scores = pipeline.predict_proba(assemble(view, numbers_test, vectors_test))[:, 1]
        predictions[f"corrected|{key}"] = scores
        test_records.append({"view": view, "model": name, "policy": "corrected",
                             **historical.metrics(test.bug_label, scores)})
    # Fixed-policy replay with original entropy and development-wide mean.
    view, name = historical_key.split("|")
    replay = refine.estimator(specs[name])
    replay.fit(assemble(view, numeric_frame(train).reset_index(drop=True), vectors_train), y,
               model__sample_weight=np.ones(len(y)))
    replay_score = replay.predict_proba(assemble(view, numeric_frame(test).reset_index(drop=True), vectors_test))[:, 1]
    predictions[f"replay|{historical_key}"] = replay_score
    old_test = np.load(ARCHIVE / "final_v1" / f"test_{lang}.npz", allow_pickle=False)
    assert np.array_equal(test.row_id.to_numpy(), old_test["row_id"])
    predictions[f"archived|{historical_key}"] = old_test[f"frozen|{historical_key}"]
    test_records.append({"view": view, "model": name, "policy": "replay",
                         **historical.metrics(test.bug_label, replay_score)})
    predictions.to_parquet(directory / "test_predictions.parquet", index=False)
    train[["row_id", "event", "project", "bug_label"]].assign(fold=fold_ids,
        entropy_p90=oof_entropy).to_parquet(directory / "development_membership.parquet", index=False)
    np.savez_compressed(directory / "oof.npz", **oof, row_id=train.row_id.to_numpy().astype(str),
                        y=y, fold=fold_ids, entropy_p90=oof_entropy)
    np.savez_compressed(directory / "test_features.npz", entropy_p90=test_entropy, embedding_fill=fill)
    dump(directory / "test_metrics.json", test_records)
    manifest.update({"complete": True, "duration_seconds": time.monotonic()-start,
                     "historical_primary": historical_key, "new_primary": f"{primary['view']}|{primary['model']}",
                     "outputs": {p.name: file_hash(p) for p in directory.iterdir() if p.is_file() and p.name != "manifest.json"}})
    dump(directory / "manifest.json", manifest)
    print(f"[{lang}] completed in {manifest['duration_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("language", choices=["cpp", "java", "python"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run(args.language)
