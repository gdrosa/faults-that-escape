"""Grouped model search for the project-represented, commit-disjoint cohorts.

Every selection quantity is computed inside the training pool with
event-grouped cross-validation.  The frozen test partition is scored once per
configuration and is never used to choose a configuration.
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
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SEED = 20260910
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = WORK / 'data_v1'
FOLDS = 3
JOBS = 6

PRODUCT = ['product_halsteaddifficulty', 'product_halsteadvocabulary', 'product_halsteadvol',
           'product_halsteadeffort', 'product_halsteadtotaloperators', 'product_halsteadtotaloperands',
           'product_halsteaddistinctoperators', 'product_halsteaddistinctoperands', 'product_cyclomatic',
           'product_countpath', 'product_loc', 'product_countstmt', 'product_countstmtdecl',
           'product_countlinecodedecl', 'product_countlinecodeexe']
PROCESS = ['process_bug_density', 'process_avg_codechurn', 'process_max_codechurn',
           'process_total_codechurn', 'process_total_commits', 'process_commits_count',
           'process_max_commit_loc_changes', 'process_avg_commit_loc_changes',
           'process_total_commit_churn', 'process_commit_churn_added', 'process_commit_churn_deleted',
           'process_change_pattern_count', 'process_method_churn_added', 'process_method_churn_deleted',
           'process_total_method_churn', 'process_avg_method_loc_changes',
           'process_max_method_loc_changes', 'process_distinct_authors',
           'process_avg_developer_experience', 'process_avg_commits_per_author']
AGE = ['method_age_days_to_reference', 'process_age_fraction']
EXTRA = ['entropy_p90']
VIEWS = ('numeric', 'code', 'fusion', 'fusion_project')


def numeric_frame(frame):
    result = pd.DataFrame(index=frame.index)
    for column in PRODUCT + PROCESS + AGE + EXTRA:
        values = pd.to_numeric(frame.get(column, pd.Series(np.nan, index=frame.index)), errors='coerce')
        result[column] = values.astype(float).replace([np.inf, -np.inf], np.nan).clip(0, 1e15)
    for numerator in ['product_cyclomatic', 'product_countstmt', 'product_halsteadtotaloperators',
                      'product_halsteadtotaloperands', 'process_total_method_churn',
                      'process_max_method_loc_changes']:
        result['ratio_' + numerator + '_per_loc'] = result[numerator] / (1 + result.product_loc)
    for numerator, denominator in [('process_total_method_churn', 'process_total_commit_churn'),
                                   ('process_method_churn_deleted', 'process_total_method_churn'),
                                   ('process_distinct_authors', 'process_total_commits'),
                                   ('product_halsteaddistinctoperands', 'product_halsteadtotaloperands')]:
        result['ratio_' + numerator] = result[numerator] / (1 + result[denominator])
    return result.replace([np.inf, -np.inf], np.nan)


def code_features(fit_text, other_texts, components=128):
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3,
                                 max_features=200000, sublinear_tf=True, lowercase=False,
                                 dtype=np.float32)
    matrix = vectorizer.fit_transform(fit_text)
    k = int(min(components, max(2, min(matrix.shape) - 1)))
    svd = TruncatedSVD(n_components=k, random_state=SEED, algorithm='randomized', n_iter=5)
    fitted = svd.fit_transform(matrix)
    outputs = [svd.transform(vectorizer.transform(text)) for text in other_texts]
    names = [f'code_svd_{i:03d}' for i in range(k)]
    return pd.DataFrame(fitted, columns=names), [pd.DataFrame(o, columns=names) for o in outputs]


def project_features(fit_frame, frames, prior=20.0):
    rate = fit_frame.bug_label.mean()
    stats = fit_frame.groupby('project').bug_label.agg(['sum', 'size'])
    smoothed = (stats['sum'] + prior * rate) / (stats['size'] + prior)
    outputs = []
    for frame in frames:
        outputs.append(pd.DataFrame({
            'project_residual_rate': frame.project.map(smoothed).fillna(rate).to_numpy(),
            'project_rows_seen': np.log1p(frame.project.map(stats['size']).fillna(0).to_numpy())},
            index=frame.index))
    return outputs


def assemble(view, numeric, code, project):
    parts = {'numeric': [numeric], 'code': [code], 'fusion': [numeric, code],
             'fusion_project': [numeric, code, project]}[view]
    return pd.concat([p.reset_index(drop=True) for p in parts], axis=1)


def candidates():
    return [
        ('xgb_shallow', dict(family='xgb', n_estimators=500, max_depth=3, learning_rate=0.05,
                             reg_lambda=5, min_child_weight=5)),
        ('xgb_deep', dict(family='xgb', n_estimators=700, max_depth=6, learning_rate=0.05,
                          reg_lambda=10, min_child_weight=5)),
        ('cat', dict(family='cat', iterations=700, depth=6, learning_rate=0.05, l2_leaf_reg=10)),
        ('hist', dict(family='hist', max_iter=400, max_leaf_nodes=31, l2_regularization=5)),
        ('rf', dict(family='rf', n_estimators=500, min_samples_leaf=2, max_features='sqrt')),
        ('extra', dict(family='extra', n_estimators=500, min_samples_leaf=2, max_features='sqrt')),
        ('logit', dict(family='logit', C=1.0)),
    ]


def estimator(params, positive_weight, internal_balance=True):
    """When explicit design weights are supplied the estimator must not also
    rebalance the classes internally, or the two corrections compound."""
    params = dict(params)
    family = params.pop('family')
    if family == 'xgb':
        model = XGBClassifier(**params, tree_method='hist', eval_metric='logloss', subsample=0.85,
                              colsample_bytree=0.85,
                              scale_pos_weight=positive_weight if internal_balance else 1.0,
                              random_state=SEED, n_jobs=JOBS)
    elif family == 'cat':
        model = CatBoostClassifier(**params, random_seed=SEED, thread_count=JOBS, verbose=False,
                                   allow_writing_files=False,
                                   auto_class_weights='Balanced' if internal_balance else None)
    elif family == 'hist':
        model = HistGradientBoostingClassifier(**params, learning_rate=0.05, early_stopping=False,
                                               class_weight='balanced' if internal_balance else None,
                                               random_state=SEED)
    elif family == 'rf':
        model = RandomForestClassifier(**params,
                                       class_weight='balanced_subsample' if internal_balance else None,
                                       random_state=SEED, n_jobs=JOBS)
    elif family == 'extra':
        model = ExtraTreesClassifier(**params,
                                     class_weight='balanced_subsample' if internal_balance else None,
                                     random_state=SEED, n_jobs=JOBS)
    elif family == 'logit':
        model = LogisticRegression(**params, max_iter=4000,
                                   class_weight='balanced' if internal_balance else None,
                                   random_state=SEED)
    else:
        raise ValueError(family)
    steps = []
    if family in ('rf', 'extra', 'logit'):
        steps.append(('imputer', SimpleImputer(strategy='median', keep_empty_features=True)))
    if family == 'logit':
        steps.extend([('scale', StandardScaler())])
    return Pipeline(steps + [('model', model)])


def balanced_weights(y):
    y = np.asarray(y)
    weights = np.ones(len(y), dtype=float)
    for value in (0, 1):
        mask = y == value
        if mask.sum():
            weights[mask] = len(y) / (2.0 * mask.sum())
    return weights


def metrics(y, score, threshold=0.5, weights=None):
    y = np.asarray(y).astype(int)
    predicted = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1],
                                      sample_weight=weights).ravel().astype(float)
    return {'n': int(len(y)), 'accuracy': (tp + tn) / max(tp + tn + fp + fn, 1e-12),
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / (tp + fn) if tp + fn else 0.0,
            'specificity': tn / (tn + fp) if tn + fp else 0.0,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'roc_auc': float(roc_auc_score(y, score, sample_weight=weights))
            if len(set(y.tolist())) == 2 else None}


FOUR = ('accuracy', 'recall', 'f1', 'specificity')


def objective(record):
    values = [record[k] for k in FOUR]
    return (min(values), float(np.mean(values)))


def tuned_threshold(y, score, weights):
    """Threshold chosen on training-pool out-of-fold scores only.

    The objective is the project's four-metric rule (maximise the minimum of
    accuracy, recall, F1 and specificity, then their mean), which cannot be
    satisfied by the degenerate all-positive rule that maximises F1 alone.
    """
    grid = np.unique(np.round(np.quantile(score, np.linspace(0.02, 0.98, 97)), 6))
    best, value = 0.5, (-1.0, -1.0)
    for threshold in grid:
        current = objective(metrics(y, score, threshold, weights))
        if current > value:
            best, value = float(threshold), current
    return best


def design_weights(frame):
    """Reproduce the per-project balanced evaluation design with every row.

    The published cohort keeps min(#residual, #non-residual) rows of each class
    in each project.  Instead of discarding the surplus non-residual rows we
    keep them and give each project/class cell the mass that the balanced
    design would have assigned to it, so the fitted distribution matches the
    evaluation design while using all available observations.
    """
    counts = frame.groupby(['project', 'bug_label']).size().unstack(fill_value=0)
    for column in (0, 1):
        if column not in counts:
            counts[column] = 0
    mass = counts[[0, 1]].min(axis=1)
    weight = np.ones(len(frame), dtype=float)
    per_cell = {}
    for project in counts.index:
        for label in (0, 1):
            n = int(counts.loc[project, label])
            per_cell[(project, label)] = (float(mass[project]) / n) if n else 0.0
    weight = np.asarray([per_cell[(p, l)] for p, l in
                         zip(frame.project, frame.bug_label)], dtype=float)
    return weight


def training_sets(pool, test):
    projects = set(test.project)
    both = pool.groupby('project').bug_label.nunique()
    represented = set(both[both.eq(2)].index)
    return {'frozen': pool[pool.frozen_development],
            'projects': pool[pool.project.isin(projects)],
            'expanded': pool,
            'matched': pool[pool.project.isin(represented)],
            'matched_test': pool[pool.project.isin(represented & projects)]}


def run(lang, wanted_sets, views, out, tag=''):
    pool = pd.read_parquet(DATA / f'{lang}_pool.parquet')
    test = pd.read_parquet(DATA / f'{lang}_test.parquet')
    pool['faulty_code'] = pool.faulty_code.fillna('').astype(str)
    test['faulty_code'] = test.faulty_code.fillna('').astype(str)
    test_numeric = numeric_frame(test)
    records = []
    for name, train in training_sets(pool, test).items():
        if name not in wanted_sets:
            continue
        train = train.reset_index(drop=True)
        y = train.bug_label.to_numpy()
        matched = name.startswith('matched')
        design = design_weights(train) if matched else np.ones(len(train), dtype=float)
        if matched:
            keep = design > 0
            train, y, design = (train[keep].reset_index(drop=True), y[keep], design[keep])
        positive_weight = float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)
        splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        oof = {(view, model): np.full(len(train), np.nan)
               for view in views for model, _ in candidates()}
        start = time.time()
        for fold, (fit_rows, valid_rows) in enumerate(splitter.split(train, y, train.event)):
            fit, valid = train.iloc[fit_rows], train.iloc[valid_rows]
            assert not set(fit.event) & set(valid.event)
            need_code = any(v in ('code', 'fusion', 'fusion_project') for v in views)
            if need_code:
                code_fit, (code_valid,) = code_features(fit.faulty_code, [valid.faulty_code])
            else:
                code_fit = pd.DataFrame(index=fit.index)
                code_valid = pd.DataFrame(index=valid.index)
            project_fit, project_valid = project_features(fit, [fit, valid])
            numeric_fit, numeric_valid = numeric_frame(fit), numeric_frame(valid)
            fold_weight = float((fit.bug_label == 0).sum()) / max(float((fit.bug_label == 1).sum()), 1.0)
            for view in views:
                matrix_fit = assemble(view, numeric_fit, code_fit, project_fit)
                matrix_valid = assemble(view, numeric_valid, code_valid, project_valid)
                for model, params in candidates():
                    pipeline = estimator(params, fold_weight, internal_balance=not matched)
                    if matched:
                        pipeline.fit(matrix_fit, fit.bug_label.to_numpy(),
                                     model__sample_weight=design[fit_rows])
                    else:
                        pipeline.fit(matrix_fit, fit.bug_label.to_numpy())
                    oof[(view, model)][valid_rows] = pipeline.predict_proba(matrix_valid)[:, 1]
            print(f'  [{lang}/{name}] fold {fold} done {time.time() - start:.0f}s', flush=True)
        weights = design.copy() if matched else balanced_weights(y)
        if any(v in ('code', 'fusion', 'fusion_project') for v in views):
            code_train, (code_test,) = code_features(train.faulty_code, [test.faulty_code])
        else:
            code_train = pd.DataFrame(index=train.index)
            code_test = pd.DataFrame(index=test.index)
        project_train, project_test = project_features(train, [train, test])
        numeric_train = numeric_frame(train)
        for view in views:
            matrix_train = assemble(view, numeric_train, code_train, project_train)
            matrix_test = assemble(view, test_numeric, code_test, project_test)
            for model, params in candidates():
                cv_scores = oof[(view, model)]
                cv_fixed = metrics(y, cv_scores, 0.5, weights)
                threshold = tuned_threshold(y, cv_scores, weights)
                cv_tuned = metrics(y, cv_scores, threshold, weights)
                pipeline = estimator(params, positive_weight, internal_balance=not matched)
                if matched:
                    pipeline.fit(matrix_train, y, model__sample_weight=design)
                else:
                    pipeline.fit(matrix_train, y)
                score = pipeline.predict_proba(matrix_test)[:, 1]
                record = {'language': lang, 'training_set': name, 'view': view, 'model': model,
                          'train_rows': int(len(train)), 'train_positive': int(y.sum()),
                          'cv_threshold': threshold}
                record.update({'cv_' + k: v for k, v in cv_fixed.items()})
                record.update({'cvt_' + k: v for k, v in cv_tuned.items()})
                record.update({'test_' + k: v for k, v in
                               metrics(test.bug_label.to_numpy(), score, 0.5).items()})
                record.update({'testt_' + k: v for k, v in
                               metrics(test.bug_label.to_numpy(), score, threshold).items()})
                record['cv_min4'], record['cv_mean4'] = objective(cv_fixed)
                record['cvt_min4'], record['cvt_mean4'] = objective(cv_tuned)
                record['test_min4'], record['test_mean4'] = objective(
                    {k: record['test_' + k] for k in FOUR})
                record['testt_min4'], record['testt_mean4'] = objective(
                    {k: record['testt_' + k] for k in FOUR})
                records.append(record)
                np.save(out / f'scores_{lang}_{name}_{view}_{model}.npy', score)
                np.save(out / f'oof_{lang}_{name}_{view}_{model}.npy', cv_scores)
                print('   ', json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                         for k, v in record.items()
                                         if k in ('view', 'model', 'cv_f1', 'cvt_f1', 'test_f1',
                                                  'test_accuracy', 'test_recall', 'test_specificity')}),
                      flush=True)
        pd.DataFrame(records).to_csv(out / f'grid_{lang}{tag}.csv', index=False)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--languages', default='cpp,java,python')
    parser.add_argument('--training-sets', default='frozen,projects')
    parser.add_argument('--views', default=','.join(VIEWS))
    parser.add_argument('--tag', default='')
    parser.add_argument('--output', default='models_v1')
    arguments = parser.parse_args()
    out = WORK / arguments.output
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(arguments.training_sets.split(','))
    views = tuple(arguments.views.split(','))
    everything = []
    for lang in arguments.languages.split(','):
        everything.extend(run(lang, wanted, views, out, arguments.tag))
    pd.DataFrame(everything).to_csv(out / f'grid{arguments.tag}.csv', index=False)


if __name__ == '__main__':
    main()
