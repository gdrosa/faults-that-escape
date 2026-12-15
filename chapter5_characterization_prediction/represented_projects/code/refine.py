"""Model refinement on the project-represented, commit-disjoint cohorts.

Training rows and evaluation rows come from the same projects and never from the
same fixing-commit component.  Everything that chooses a model, a feature view
or a threshold is computed with event-grouped cross-validation inside the
development partition; the frozen test partition is scored once per candidate
and is never consulted for selection.
"""
import argparse, json, os, time
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '4')
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              ExtraTreesClassifier)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SEED = 20260910
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = WORK / 'data_v1'
EMBED = WORK.parent / 'rq4_representation_20260907/data_v3'
FOLDS = 5
JOBS = 4
FOUR = ('accuracy', 'recall', 'f1', 'specificity')

import sys
sys.path.insert(0, str(HERE))
from model import numeric_frame  # noqa: E402  (identical numeric definition)

PATH_FLAGS = ['test', 'tests', 'spec', 'src', 'main', 'include', 'lib', 'doc', 'example',
              'contrib', 'internal', 'util', 'bench', 'mock', 'sample', 'demo', 'third_party',
              'vendor', 'plugin', 'core', 'api', 'tool', 'script']
NAME_PREFIX = ['test', 'get', 'set', 'is', 'has', 'init', 'create', 'build', 'parse', 'read',
               'write', 'add', 'remove', 'update', 'handle', 'process', 'validate', 'to', 'from']


def path_frame(frame):
    path = frame.path.fillna('').astype(str).str.lower()
    name = frame.function_name.fillna('').astype(str)
    lower = name.str.lower()
    out = pd.DataFrame(index=frame.index)
    out['path_depth'] = path.str.count('/').astype(float)
    out['path_length'] = path.str.len().astype(float)
    out['path_basename_length'] = path.str.rsplit('/', n=1).str[-1].str.len().astype(float)
    for flag in PATH_FLAGS:
        out['path_has_' + flag] = path.str.contains(flag, regex=False).astype(float)
    out['name_length'] = lower.str.len().astype(float)
    out['name_underscores'] = lower.str.count('_').astype(float)
    out['name_camel'] = name.str.count('[A-Z]').astype(float)
    out['name_private'] = name.str.startswith('_').astype(float)
    for prefix in NAME_PREFIX:
        out['name_starts_' + prefix] = lower.str.startswith(prefix).astype(float)
    return out


def text_features(fit_text, other_texts, analyzer, ngram, components, min_df=3):
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=min_df,
                                 max_features=200000, sublinear_tf=True, lowercase=False,
                                 dtype=np.float32,
                                 token_pattern=r'[A-Za-z_][A-Za-z0-9_]+' if analyzer == 'word' else None)
    matrix = vectorizer.fit_transform(fit_text)
    k = int(min(components, max(2, min(matrix.shape) - 1)))
    svd = TruncatedSVD(n_components=k, random_state=SEED, n_iter=7)
    fitted = svd.fit_transform(matrix)
    names = [f'{analyzer}_{ngram[0]}{ngram[1]}_svd_{i:03d}' for i in range(k)]
    others = [pd.DataFrame(svd.transform(vectorizer.transform(text)), columns=names)
              for text in other_texts]
    return pd.DataFrame(fitted, columns=names), others


def load_embeddings(lang, frames):
    store = np.load(EMBED / lang / 'source_embeddings.npz', allow_pickle=False)
    lookup = {row: i for i, row in enumerate(store['row_id'].tolist())}
    vectors = store['vectors']
    names = [f'emb_{i:03d}' for i in range(vectors.shape[1])]
    outputs = []
    for frame in frames:
        index = np.asarray([lookup.get(r, -1) for r in frame.row_id], dtype=int)
        block = np.zeros((len(frame), vectors.shape[1]), dtype=np.float32)
        found = index >= 0
        block[found] = vectors[index[found]]
        table = pd.DataFrame(block, columns=names)
        table['emb_available'] = found.astype(float)
        outputs.append(table)
    return outputs


def candidates():
    specs = [
        ('xgb_d3', dict(family='xgb', n_estimators=600, max_depth=3, learning_rate=0.04,
                        reg_lambda=5, min_child_weight=5)),
        ('xgb_d6', dict(family='xgb', n_estimators=700, max_depth=6, learning_rate=0.04,
                        reg_lambda=10, min_child_weight=5)),
        ('cat_d6', dict(family='cat', iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=10)),
        ('cat_d4', dict(family='cat', iterations=600, depth=4, learning_rate=0.05, l2_leaf_reg=5)),
        ('hist_31', dict(family='hist', max_iter=400, max_leaf_nodes=31, l2_regularization=5)),
        ('hist_7', dict(family='hist', max_iter=400, max_leaf_nodes=7, l2_regularization=5)),
        ('rf', dict(family='rf', n_estimators=800, min_samples_leaf=2, max_features='sqrt')),
        ('extra', dict(family='extra', n_estimators=800, min_samples_leaf=2, max_features='sqrt')),
        ('logit_1', dict(family='logit', C=1.0)),
        ('logit_01', dict(family='logit', C=0.1)),
        ('svm_c1_scale', dict(family='svm', C=1.0, gamma='scale')),
        ('svm_c10_scale', dict(family='svm', C=10.0, gamma='scale')),
        ('svm_c3_auto', dict(family='svm', C=3.0, gamma='auto')),
        ('svm_c30_scale', dict(family='svm', C=30.0, gamma='scale')),
    ]
    return specs


def estimator(params):
    params = dict(params)
    family = params.pop('family')
    if family == 'xgb':
        model = XGBClassifier(**params, tree_method='hist', eval_metric='logloss', subsample=0.85,
                              colsample_bytree=0.85, random_state=SEED, n_jobs=JOBS)
    elif family == 'cat':
        model = CatBoostClassifier(**params, random_seed=SEED, thread_count=JOBS, verbose=False,
                                   allow_writing_files=False)
    elif family == 'hist':
        model = HistGradientBoostingClassifier(**params, learning_rate=0.05, early_stopping=False,
                                               random_state=SEED)
    elif family == 'rf':
        model = RandomForestClassifier(**params, random_state=SEED, n_jobs=JOBS)
    elif family == 'extra':
        model = ExtraTreesClassifier(**params, random_state=SEED, n_jobs=JOBS)
    elif family == 'logit':
        model = LogisticRegression(**params, max_iter=5000, random_state=SEED)
    elif family == 'svm':
        model = SVC(**params, probability=True, random_state=SEED, cache_size=500)
    else:
        raise ValueError(family)
    steps = []
    if family in ('rf', 'extra', 'logit', 'svm'):
        steps.append(('imputer', SimpleImputer(strategy='median', keep_empty_features=True)))
    if family in ('logit', 'svm'):
        steps.append(('quantile', QuantileTransformer(output_distribution='normal',
                                                      n_quantiles=500, random_state=SEED)))
        steps.append(('scale', StandardScaler()))
    return Pipeline(steps + [('model', model)])


def metrics(y, score, threshold=0.5):
    y = np.asarray(y).astype(int)
    predicted = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel().astype(float)
    return {'accuracy': (tp + tn) / max(tp + tn + fp + fn, 1e-12),
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / (tp + fn) if tp + fn else 0.0,
            'specificity': tn / (tn + fp) if tn + fp else 0.0,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'roc_auc': float(roc_auc_score(y, score)) if len(set(y.tolist())) == 2 else None}


def objective(record):
    values = [record[k] for k in FOUR]
    return (min(values), float(np.mean(values)))


def tuned_threshold(y, score):
    grid = np.unique(np.round(np.quantile(score, np.linspace(0.02, 0.98, 193)), 6))
    best, value = 0.5, (-1.0, -1.0)
    for threshold in grid:
        current = objective(metrics(y, score, threshold))
        if current > value:
            best, value = float(threshold), current
    return best


def assemble(view, blocks):
    parts = [blocks[key] for key in view.split('+')]
    return pd.concat([p.reset_index(drop=True) for p in parts], axis=1)


def run(lang, views, out):
    pool = pd.read_parquet(DATA / f'{lang}_pool.parquet')
    test = pd.read_parquet(DATA / f'{lang}_test.parquet')
    dev = pool[pool.frozen_development].reset_index(drop=True)
    dev['faulty_code'] = dev.faulty_code.fillna('').astype(str)
    test = test.reset_index(drop=True)
    test['faulty_code'] = test.faulty_code.fillna('').astype(str)
    y = dev.bug_label.to_numpy()
    y_test = test.bug_label.to_numpy()
    embed_dev, embed_test = load_embeddings(lang, [dev, test])
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(dev, y, dev.event))
    names = [(view, model) for view in views for model, _ in candidates()]
    oof = {key: np.full(len(dev), np.nan) for key in names}
    start = time.time()
    for index, (fit_rows, valid_rows) in enumerate(folds):
        fit, valid = dev.iloc[fit_rows], dev.iloc[valid_rows]
        assert not set(fit.event) & set(valid.event)
        blocks_fit, blocks_valid = {}, {}
        blocks_fit['metrics'], blocks_valid['metrics'] = numeric_frame(fit), numeric_frame(valid)
        blocks_fit['path'], blocks_valid['path'] = path_frame(fit), path_frame(valid)
        blocks_fit['embed'] = embed_dev.iloc[fit_rows]
        blocks_valid['embed'] = embed_dev.iloc[valid_rows]
        if any('code' in v for v in views):
            blocks_fit['code'], (blocks_valid['code'],) = text_features(
                fit.faulty_code, [valid.faulty_code], 'char_wb', (3, 5), 128)
        if any('token' in v for v in views):
            blocks_fit['token'], (blocks_valid['token'],) = text_features(
                fit.faulty_code, [valid.faulty_code], 'word', (1, 2), 96)
        for view in views:
            matrix_fit = assemble(view, blocks_fit)
            matrix_valid = assemble(view, blocks_valid)
            for model, params in candidates():
                pipeline = estimator(params)
                pipeline.fit(matrix_fit, fit.bug_label.to_numpy())
                oof[(view, model)][valid_rows] = pipeline.predict_proba(matrix_valid)[:, 1]
        print(f'  [{lang}] fold {index} {time.time() - start:.0f}s', flush=True)

    blocks_dev, blocks_test = {}, {}
    blocks_dev['metrics'], blocks_test['metrics'] = numeric_frame(dev), numeric_frame(test)
    blocks_dev['path'], blocks_test['path'] = path_frame(dev), path_frame(test)
    blocks_dev['embed'], blocks_test['embed'] = embed_dev, embed_test
    if any('code' in v for v in views):
        blocks_dev['code'], (blocks_test['code'],) = text_features(
            dev.faulty_code, [test.faulty_code], 'char_wb', (3, 5), 128)
    if any('token' in v for v in views):
        blocks_dev['token'], (blocks_test['token'],) = text_features(
            dev.faulty_code, [test.faulty_code], 'word', (1, 2), 96)
    records, scores = [], {}
    for view in views:
        matrix_dev = assemble(view, blocks_dev)
        matrix_test = assemble(view, blocks_test)
        for model, params in candidates():
            cv = oof[(view, model)]
            cv_fixed = metrics(y, cv)
            threshold = tuned_threshold(y, cv)
            cv_tuned = metrics(y, cv, threshold)
            pipeline = estimator(params)
            pipeline.fit(matrix_dev, y)
            score = pipeline.predict_proba(matrix_test)[:, 1]
            scores[(view, model)] = score
            record = {'language': lang, 'view': view, 'model': model, 'cv_threshold': threshold}
            record.update({'cv_' + k: v for k, v in cv_fixed.items()})
            record.update({'cvt_' + k: v for k, v in cv_tuned.items()})
            record.update({'test_' + k: v for k, v in metrics(y_test, score).items()})
            record.update({'testt_' + k: v for k, v in metrics(y_test, score, threshold).items()})
            record['cv_min4'], record['cv_mean4'] = objective(cv_fixed)
            record['cvt_min4'], record['cvt_mean4'] = objective(cv_tuned)
            record['test_min4'], record['test_mean4'] = objective(
                {k: record['test_' + k] for k in FOUR})
            record['testt_min4'], record['testt_mean4'] = objective(
                {k: record['testt_' + k] for k in FOUR})
            records.append(record)
    frame = pd.DataFrame(records)
    frame.to_csv(out / f'grid_{lang}.csv', index=False)
    np.savez_compressed(out / f'oof_{lang}.npz', **{f'{v}|{m}': oof[(v, m)] for v, m in names},
                        y=y, row_id=dev.row_id.to_numpy().astype('U32'))
    np.savez_compressed(out / f'test_{lang}.npz', **{f'{v}|{m}': scores[(v, m)] for v, m in names},
                        y=y_test, row_id=test.row_id.to_numpy().astype('U32'),
                        event=test.event.to_numpy().astype('U64'))
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--languages', default='cpp,java,python')
    parser.add_argument('--views', default='metrics,metrics+path,embed,metrics+embed,'
                                           'metrics+embed+path,metrics+path+code,'
                                           'metrics+embed+path+code+token')
    parser.add_argument('--output', default='refine_v1')
    arguments = parser.parse_args()
    out = WORK / arguments.output
    out.mkdir(parents=True, exist_ok=True)
    views = arguments.views.split(',')
    everything = []
    for lang in arguments.languages.split(','):
        everything.append(run(lang, views, out))
    pd.concat(everything).to_csv(out / 'grid.csv', index=False)


if __name__ == '__main__':
    main()
