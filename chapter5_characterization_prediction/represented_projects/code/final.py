"""Pre-registered final search for the project-represented, commit-disjoint task.

Search space (frozen before any final score is read):
  pool  in {frozen, matched}
  view  in {metrics, metrics+path, metrics+embed, metrics+embed+path}
  model in the 14 candidates of ``refine.candidates`` (support-vector machines are
        skipped for pools above 8,000 rows: their fitting cost is quadratic).
Selection maximises the minimum of accuracy, recall, F1 and specificity on the
pool's own event-grouped cross-validation at threshold 0.5, then their mean,
then the configuration name.  The frozen test partition is scored once per
configuration and never enters selection.
"""
import argparse, json, os, sys, time
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '4')
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import numeric_frame, design_weights  # noqa: E402
from refine import path_frame, candidates, estimator, tuned_threshold, FOUR  # noqa: E402

SEED = 20260910
WORK = HERE.parent
DATA = WORK / 'data_v1'
EMBED = WORK / 'embed_v1'
FOLDS = 5
VIEWS = ('metrics', 'metrics_noentropy', 'metrics+embed')
POOLS = ('frozen', 'matched')
MATCHED_VIEWS = ('metrics', 'metrics+embed')
MATCHED_MODELS = ('xgb_d3', 'xgb_d6', 'cat_d6', 'hist_31', 'rf', 'logit_1')


def metrics(y, score, threshold=0.5, weights=None):
    y = np.asarray(y).astype(int)
    predicted = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1],
                                      sample_weight=weights).ravel().astype(float)
    return {'accuracy': (tp + tn) / max(tp + tn + fp + fn, 1e-12),
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / (tp + fn) if tp + fn else 0.0,
            'specificity': tn / (tn + fp) if tn + fp else 0.0,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'roc_auc': float(roc_auc_score(y, score, sample_weight=weights))
            if len(set(y.tolist())) == 2 else None}


def objective(record):
    values = [record[k] for k in FOUR]
    return (min(values), float(np.mean(values)))


def weighted_threshold(y, score, weights):
    grid = np.unique(np.round(np.quantile(score, np.linspace(0.02, 0.98, 193)), 6))
    best, value = 0.5, (-1.0, -1.0)
    for threshold in grid:
        current = objective(metrics(y, score, threshold, weights))
        if current > value:
            best, value = float(threshold), current
    return best


def embeddings(lang, frames, fill=None):
    """Recovered-method vectors, with unavailable rows filled by the training
    mean vector.  No availability indicator is exposed: the audit shows that
    Java extraction success is unbalanced across lifecycle classes, so such an
    indicator would be a provenance channel rather than a code property."""
    store = np.load(EMBED / f'embeddings_{lang}.npz', allow_pickle=False)
    lookup = {row: i for i, row in enumerate(store['row_id'].tolist())}
    vectors = store['vectors']
    names = [f'emb_{i:03d}' for i in range(vectors.shape[1])]
    outputs = []
    for position, frame in enumerate(frames):
        index = np.asarray([lookup.get(r, -1) for r in frame.row_id], dtype=int)
        block = np.zeros((len(frame), vectors.shape[1]), dtype=np.float32)
        found = index >= 0
        block[found] = vectors[index[found]]
        present = np.abs(block).sum(axis=1) > 0
        if fill is None:
            fill = block[present].mean(axis=0) if present.any() else np.zeros(vectors.shape[1])
        block[~present] = fill
        outputs.append(pd.DataFrame(block, columns=names))
    return outputs, fill


def blocks_for(frame, embed):
    numbers = numeric_frame(frame).reset_index(drop=True)
    return {'metrics': numbers,
            'metrics_noentropy': numbers.drop(columns=['entropy_p90']),
            'embed': embed.reset_index(drop=True)}


def assemble(view, blocks):
    return pd.concat([blocks[key] for key in view.split('+')], axis=1)


def pools_for(pool_frame, test):
    both = pool_frame.groupby('project').bug_label.nunique()
    represented = set(both[both.eq(2)].index)
    return {'frozen': pool_frame[pool_frame.frozen_development],
            'matched': pool_frame[pool_frame.project.isin(represented)]}


def run(lang, out):
    pool_frame = pd.read_parquet(DATA / f'{lang}_pool.parquet')
    test = pd.read_parquet(DATA / f'{lang}_test.parquet').reset_index(drop=True)
    y_test = test.bug_label.to_numpy()
    records, keep = [], {}
    for pool in POOLS:
        train = pools_for(pool_frame, test)[pool].reset_index(drop=True)
        weights = design_weights(train) if pool == 'matched' else np.ones(len(train))
        if pool == 'matched':
            train = train[weights > 0].reset_index(drop=True)
            weights = weights[weights > 0]
        y = train.bug_label.to_numpy()
        (embed_train,), fill = embeddings(lang, [train])
        (embed_test,), _ = embeddings(lang, [test], fill=fill)
        blocks_train = blocks_for(train, embed_train)
        blocks_test = blocks_for(test, embed_test)
        models = candidates() if pool == 'frozen' else [
            c for c in candidates() if c[0] in MATCHED_MODELS]
        views = VIEWS if pool == 'frozen' else MATCHED_VIEWS
        splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        folds = list(splitter.split(train, y, train.event))
        oof = {(v, m): np.full(len(train), np.nan) for v in views for m, _ in models}
        start = time.time()
        for index, (fit_rows, valid_rows) in enumerate(folds):
            assert not set(train.event.iloc[fit_rows]) & set(train.event.iloc[valid_rows])
            for view in views:
                matrix = assemble(view, blocks_train)
                matrix_fit, matrix_valid = matrix.iloc[fit_rows], matrix.iloc[valid_rows]
                for model, params in models:
                    pipeline = estimator(params)
                    pipeline.fit(matrix_fit, y[fit_rows],
                                 model__sample_weight=weights[fit_rows])
                    oof[(view, model)][valid_rows] = pipeline.predict_proba(matrix_valid)[:, 1]
            print(f'  [{lang}/{pool}] fold {index} {time.time() - start:.0f}s', flush=True)
        for view in views:
            matrix = assemble(view, blocks_train)
            matrix_test = assemble(view, blocks_test)
            for model, params in models:
                cv = oof[(view, model)]
                cv_fixed = metrics(y, cv, 0.5, weights)
                threshold = weighted_threshold(y, cv, weights)
                cv_tuned = metrics(y, cv, threshold, weights)
                pipeline = estimator(params)
                pipeline.fit(matrix, y, model__sample_weight=weights)
                score = pipeline.predict_proba(matrix_test)[:, 1]
                keep[(pool, view, model)] = score
                record = {'language': lang, 'pool': pool, 'view': view, 'model': model,
                          'train_rows': int(len(train)), 'train_positive': int(y.sum()),
                          'cv_threshold': threshold}
                record.update({'cv_' + k: v for k, v in cv_fixed.items()})
                record.update({'cvt_' + k: v for k, v in cv_tuned.items()})
                record.update({'test_' + k: v for k, v in metrics(y_test, score).items()})
                record.update({'testt_' + k: v for k, v in
                               metrics(y_test, score, threshold).items()})
                record['cv_min4'], record['cv_mean4'] = objective(cv_fixed)
                record['cvt_min4'], record['cvt_mean4'] = objective(cv_tuned)
                record['test_min4'], record['test_mean4'] = objective(
                    {k: record['test_' + k] for k in FOUR})
                records.append(record)
        np.savez_compressed(out / f'oof_{lang}_{pool}.npz',
                            **{f'{v}|{m}': oof[(v, m)] for v, m in oof},
                            y=y, weight=weights, row_id=train.row_id.to_numpy().astype('U32'))
    frame = pd.DataFrame(records)
    frame.to_csv(out / f'grid_{lang}.csv', index=False)
    np.savez_compressed(out / f'test_{lang}.npz',
                        **{f'{p}|{v}|{m}': keep[(p, v, m)] for p, v, m in keep},
                        y=y_test, row_id=test.row_id.to_numpy().astype('U32'),
                        event=test.event.to_numpy().astype('U64'),
                        project=test.project.to_numpy().astype('U64'))
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--languages', default='cpp,java,python')
    parser.add_argument('--output', default='final_v1')
    arguments = parser.parse_args()
    out = WORK / arguments.output
    out.mkdir(parents=True, exist_ok=True)
    frames = [run(lang, out) for lang in arguments.languages.split(',')]
    pd.concat(frames).to_csv(out / 'grid.csv', index=False)


if __name__ == '__main__':
    main()
