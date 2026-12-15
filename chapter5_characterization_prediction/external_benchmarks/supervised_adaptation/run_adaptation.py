#!/usr/bin/env python3
"""Exploratory adaptation, kept separate from the frozen zero-shot experiment.

Unsupervised: batch/project percentile ranks, selected on source projects only.
Supervised Python: nested fixing-commit CV with 16% or 80% target labels per fit.
The external corpus was already inspected in the zero-shot study: neither
extension is a fresh confirmatory experiment. No zero-shot result is replaced.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import run_experiments as r
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = r.OUT / 'adaptation'


def ranked(frame, mode):
    x = r.feature_matrix(frame, 'ratios_age')
    # Target batch ranks use only its metric values, never its labels.
    return (x.groupby(frame.project).rank(method='average', pct=True)
            if mode == 'project_ranks' else x.rank(method='average', pct=True))


def rank_cv(lang, mode, spec):
    data = pd.read_parquet(r.OUT / lang / 'source.parquet')
    data = data[data.partition.eq('development')].reset_index(drop=True)
    p = np.full(len(data), np.nan)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=r.SEED)
    for train, valid in splitter.split(data, data.bug_label, data.project):
        model = r.estimator(spec).fit(ranked(data.iloc[train], mode), data.bug_label.iloc[train])
        p[valid] = model.predict_proba(ranked(data.iloc[valid], mode))[:, 1]
    return {'language': lang, 'mode': mode, 'spec': spec,
            'development': r.select_threshold(data.bug_label.to_numpy(), p, 'f2')}


def unsupervised(jobs):
    OUT.mkdir(exist_ok=True)
    specs = r.reference_specs()
    r.write_json(OUT / 'unsupervised_search_space.json', {
        'models': specs, 'modes': ['pooled_ranks', 'project_ranks'],
        'selection': 'source project OOF F2 with specificity >= 0.60',
        'target_labels_used': False, 'transductive': True})
    cv = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(rank_cv, lang, mode, spec) for lang in r.LANGS
                   for mode in ['pooled_ranks', 'project_ranks'] for spec in specs]
        for future in as_completed(futures):
            value = future.result()
            cv.append(value)
            print('RANK CV', value['language'], value['mode'], value['spec']['name'],
                  value['development']['f2'] if value['development'] else None, flush=True)
    r.write_json(OUT / 'unsupervised_cv.json', cv)
    selections = []
    for lang in r.LANGS:
        for mode in ['pooled_ranks', 'project_ranks']:
            eligible = [v for v in cv if v['language'] == lang and v['mode'] == mode and v['development']]
            winner = max(eligible, key=lambda v: (v['development']['f2'], v['spec']['name']))
            selections.append(winner)
    # Receipt precedes target scoring for this separate extension.
    r.write_json(OUT / 'unsupervised_selected.json', selections)
    results = []
    for selection in selections:
        lang, mode, spec = selection['language'], selection['mode'], selection['spec']
        data = pd.read_parquet(r.OUT / lang / 'source.parquet')
        development = data[data.partition.eq('development')].reset_index(drop=True)
        model = r.estimator(spec).fit(ranked(development, mode), development.bug_label)
        joblib.dump(model, OUT / f'{lang}_{mode}.joblib')
        for evaluation, frame in [
            ('source_test', data[data.partition.eq('test')].reset_index(drop=True)),
            ('external', pd.read_parquet(r.OUT / lang / 'external.parquet'))]:
            probability = model.predict_proba(ranked(frame, mode))[:, 1]
            threshold = selection['development']['threshold']
            values = r.metric_values(frame.bug_label.to_numpy(), probability, threshold)
            results.append({'language': lang, 'mode': mode, 'model': spec['name'],
                            'evaluation': evaluation, **values})
            predictions = frame[['row_id', 'event', 'project', 'bug_label']].copy()
            predictions['probability'] = probability
            predictions['prediction'] = (probability >= threshold).astype(int)
            predictions.to_csv(OUT / f'{lang}_{mode}_{evaluation}_predictions.csv', index=False)
            print('RANK RESULT', lang, mode, evaluation, json.dumps(values), flush=True)
    pd.DataFrame(results).to_csv(OUT / 'unsupervised_results.csv', index=False)


def fit_target(strategy, x, y, source_x, source_y):
    if strategy == 'score_calibration':
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=r.SEED))
        model.fit(x[['source_score']], y)
    elif strategy == 'target_hist':
        spec = {'family': 'hist', 'params': {'max_iter': 150, 'max_leaf_nodes': 7,
                                            'min_samples_leaf': 10, 'l2_regularization': 10}}
        model = r.estimator(spec).fit(x, y)
    elif strategy == 'joint_xgb':
        spec = {'family': 'xgb', 'params': {'n_estimators': 250, 'max_depth': 3,
                                           'learning_rate': 0.05, 'reg_lambda': 10,
                                           'min_child_weight': 5}}
        model = r.estimator(spec)
        combined = pd.concat([source_x, x], ignore_index=True)
        weights = np.r_[np.ones(len(source_x)), np.full(len(x), 4 * len(source_x) / len(x))]
        model.fit(combined, np.r_[source_y, np.asarray(y)], model__sample_weight=weights)
    else:
        raise ValueError(strategy)
    return model


def predict_target(model, strategy, x):
    return model.predict_proba(x[['source_score']] if strategy == 'score_calibration' else x)[:, 1]


def supervised_task(strategy, fraction):
    frame = pd.read_parquet(r.OUT / 'python/external.parquet')
    scored = pd.read_csv(r.OUT / 'python/external_predictions.csv')
    assert frame.row_id.tolist() == scored.row_id.tolist()
    x = r.feature_matrix(frame, 'ratios_age')
    x['source_score'] = scored.f1_probability.to_numpy()
    y = frame.bug_label.to_numpy()
    source = pd.read_parquet(r.OUT / 'python/source.parquet')
    source = source[source.partition.eq('development')].reset_index(drop=True)
    source_x = r.feature_matrix(source, 'ratios_age')
    rule = json.loads((r.OUT / 'selected_policies.json').read_text())['python']['f1']
    source_x['source_score'] = np.mean([
        joblib.load(r.OUT / 'python' / (spec['name'] + '.joblib'))['model'].predict_proba(
            r.feature_matrix(source, spec['features']))[:, 1] for spec in rule['members']], axis=0)
    probability, prediction = np.full(len(frame), np.nan), np.full(len(frame), -1)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r.SEED)
    folds = []
    for fold, (available, test) in enumerate(outer.split(x, y, frame.event)):
        train = available
        if fraction < 1:
            subset = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r.SEED + fold)
            _, calibration = next(subset.split(x.iloc[available], y[available], frame.event.iloc[available]))
            train = available[calibration]
        assert not (set(frame.event.iloc[train]) & set(frame.event.iloc[test]))
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=r.SEED + fold)
        p = np.full(len(train), np.nan)
        for fit, valid in inner.split(x.iloc[train], y[train], frame.event.iloc[train]):
            estimator = fit_target(strategy, x.iloc[train[fit]], y[train[fit]], source_x, source.bug_label)
            p[valid] = predict_target(estimator, strategy, x.iloc[train[valid]])
        threshold_info = r.select_threshold(y[train], p, 'f1')
        threshold = threshold_info['threshold'] if threshold_info else 0.5
        estimator = fit_target(strategy, x.iloc[train], y[train], source_x, source.bug_label)
        probability[test] = predict_target(estimator, strategy, x.iloc[test])
        prediction[test] = (probability[test] >= threshold).astype(int)
        folds.append({'fold': fold, 'target_train_n': len(train),
                      'target_train_events': int(frame.event.iloc[train].nunique()),
                      'target_test_n': len(test), 'threshold': threshold,
                      'train_ids': frame.row_id.iloc[train].tolist(),
                      'test_ids': frame.row_id.iloc[test].tolist()})
    assert np.isfinite(probability).all() and (prediction >= 0).all()
    metrics = r.metric_values(y, prediction, 0.5)
    metrics['roc_auc'] = float(roc_auc_score(y, probability))
    metrics['average_precision'] = float(average_precision_score(y, probability))
    metrics['threshold'] = None  # thresholds selected independently within each outer fold
    name = strategy + ('_small' if fraction < 1 else '_large')
    saved = frame[['row_id', 'event', 'project', 'bug_label']].copy()
    saved['probability'], saved['prediction'] = probability, prediction
    saved.to_csv(OUT / (name + '_predictions.csv'), index=False)
    r.write_json(OUT / (name + '_folds.json'), folds)
    return {'strategy': strategy, 'target_budget': 'about_16pct' if fraction < 1 else 'about_80pct',
            'mean_target_train_rows': float(np.mean([f['target_train_n'] for f in folds])),
            'mean_target_train_events': float(np.mean([f['target_train_events'] for f in folds])), **metrics}


def supervised(jobs):
    OUT.mkdir(exist_ok=True)
    protocol = {'outer_cv': '5 folds grouped by fixing commit',
                'inner_cv': '3 folds grouped by fixing commit, select F1 threshold with specificity >= .60',
                'budgets': '20% or 100% of the outer training pool (about 16% or 80% of target corpus)',
                'strategies': ['score_calibration', 'target_hist', 'joint_xgb'],
                'source_data': 'frozen source development pool and frozen source F1-policy scores',
                'model_selection': 'none between strategies; report every prespecified result',
                'interpretation': 'supervised target adaptation; exploratory, not zero-shot transfer'}
    r.write_json(OUT / 'supervised_protocol.json', protocol)
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(supervised_task, strategy, fraction)
                   for strategy in protocol['strategies'] for fraction in [0.2, 1.0]]
        for future in as_completed(futures):
            value = future.result()
            results.append(value)
            print('TARGET ADAPTATION', json.dumps(value), flush=True)
    pd.DataFrame(results).to_csv(OUT / 'supervised_python_results.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['unsupervised', 'supervised'])
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--output-dir', type=Path, default=r.OUT)
    args = parser.parse_args()
    r.OUT = args.output_dir
    OUT = r.OUT / 'adaptation'
    (unsupervised if args.stage == 'unsupervised' else supervised)(args.jobs)
