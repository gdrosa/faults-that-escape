#!/usr/bin/env python3
"""Source-only model/threshold selection with audited external-benchmark exclusion.

Run with the thesis-analysis environment. See protocol.md for the fixed search.
Stages are separate so selected policies are on disk before benchmark scoring.
"""
from __future__ import annotations

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import shutil
import sys
import textwrap
import time

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEED = 20260906
BASE = Path('/home/giuseppe/characterization')
REPRO = BASE / 'repro_outputs'
CORPUS = Path('/home/giuseppe/tesi-process-metrics-distributed')
OUT = REPRO / 'rq4_improvement_20260906'
LANGS = ('cpp', 'java', 'python')
PRODUCT = ['product_halsteaddifficulty', 'product_halsteadvocabulary',
           'product_halsteadvol', 'product_halsteadeffort',
           'product_halsteadtotaloperators', 'product_halsteadtotaloperands',
           'product_halsteaddistinctoperators', 'product_halsteaddistinctoperands',
           'product_cyclomatic', 'product_countpath', 'product_loc',
           'product_countstmt', 'product_countstmtdecl', 'product_countlinecodedecl',
           'product_countlinecodeexe']
PROCESS = ['process_bug_density', 'process_avg_codechurn', 'process_max_codechurn',
           'process_total_codechurn', 'process_total_commits', 'process_commits_count',
           'process_max_commit_loc_changes', 'process_avg_commit_loc_changes',
           'process_total_commit_churn', 'process_commit_churn_added',
           'process_commit_churn_deleted', 'process_change_pattern_count',
           'process_method_churn_added', 'process_method_churn_deleted',
           'process_total_method_churn', 'process_avg_method_loc_changes',
           'process_max_method_loc_changes', 'process_distinct_authors',
           'process_avg_developer_experience', 'process_avg_commits_per_author']


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_jsonl(path):
    with Path(path).open() as stream:
        return pd.DataFrame([json.loads(line) for line in stream if line.strip()])


def benchmarks():
    return {
        'cpp': BASE / 'ood_benchmarks/manybugs_extracted_v3.jsonl',
        'java': BASE / 'ood_benchmarks/defects4j_extracted_v3.jsonl',
        'python': BASE / 'python_rep_package/rep_package/dataset/BugsInPy_classified.jsonl',
    }


def numeric(frame, columns):
    # Fixed clipping is only a numerical guard against gigantic path counts.
    # It is not estimated on any population, and cannot use target information.
    result = pd.DataFrame(index=frame.index)
    for column in columns:
        values = pd.to_numeric(frame.get(column, pd.Series(np.nan, index=frame.index)),
                               errors='coerce')
        result[column] = values.astype(float).replace([np.inf, -np.inf], np.nan).clip(0, 1e15)
    return result


def extract_python_products(frame, code_column):
    sys.path.insert(0, str(CORPUS / 'scripts'))
    import custom_static_metrics as csm
    products, status = [], []
    for _, row in frame.iterrows():
        source = str(row.get(code_column) or '')
        if source.count('\\n') > source.count('\n'):
            source = source.replace('\\n', '\n').replace('\\t', '\t')
        source = textwrap.dedent(source).strip()
        found = re.search(r'\b(?:async\s+)?def\s+(\w+)\s*\(', source)
        request = {'function_name': found.group(1) if found else '', 'faulty_code': source}
        values, _, diagnostics = csm.extract_python(source, False, request)
        products.append({c: values.get(c) for c in PRODUCT})
        status.append(diagnostics.get('entity_match_status', 'unknown'))
    return numeric(pd.DataFrame(products, index=frame.index), PRODUCT), pd.Series(status).value_counts().to_dict()


def prepare():
    if (OUT / 'audit.json').exists():
        raise RuntimeError('Output already contains an experiment; choose a new --output-dir')
    OUT.mkdir(parents=True, exist_ok=True)
    fullpath = REPRO / 'fullpop_characterization_analysis/fullpop_cohort.parquet'
    ledgerpath = CORPUS / 'data/interim/source_record_ledger.parquet'
    full = pd.read_parquet(fullpath)
    ledger = pd.read_parquet(ledgerpath, columns=[
        'row_id', 'source_corpus', 'repo_slug', 'project', 'fixing_commit_sha',
        'faulty_code_sha256', 'residuality'])
    assert ledger.row_id.is_unique
    full = full.merge(ledger.drop(columns=['repo_slug', 'residuality']), on='row_id',
                      how='left', validate='one_to_one')
    assert full.faulty_code_sha256.notna().all()
    audit = {'seed': SEED, 'inputs': {str(fullpath): digest(fullpath),
                                     str(ledgerpath): digest(ledgerpath)},
             'languages': {}}
    for lang, targetpath in benchmarks().items():
        target = load_jsonl(targetpath)
        target_commits = set(target['commit' if lang == 'python' else 'fixed_commit'].dropna())
        aliases = ledger[ledger.fixing_commit_sha.isin(target_commits)]
        forbidden_hashes = set(aliases.faulty_code_sha256.dropna())
        if lang == 'python':
            forbidden_hashes |= set(ledger.loc[
                ledger.source_corpus.eq('python_bugsinpy_external'), 'faulty_code_sha256'].dropna())
        # Propagate exclusions through duplicate ledger aliases, including aliases
        # attributed to another collection procedure by the full-population dedup.
        source = full[full.language.eq(lang)].copy()
        original_count = len(source)
        forbidden = (source.fixing_commit_sha.isin(target_commits)
                     | source.faulty_code_sha256.isin(forbidden_hashes))
        excluded = source.loc[forbidden, ['row_id', 'source_corpus', 'fixing_commit_sha']]
        source = source[~forbidden].copy()
        assert not source.faulty_code_sha256.isin(forbidden_hashes).any()
        # The original cohort is byte-distinct within each language.
        assert source.faulty_code_sha256.is_unique
        parts = []
        for project, group in source.groupby('repo_slug'):
            n = min(int(group.label.eq(0).sum()), int(group.label.eq(1).sum()))
            if n:
                parts.extend(group[group.label.eq(label)].sample(n=n, random_state=SEED)
                             for label in (0, 1))
        source = pd.concat(parts).sort_values('row_id').reset_index(drop=True)
        source['bug_label'] = source.label.astype(int)
        source['event'] = source.fixing_commit_sha.fillna('').astype(str)
        unknown = ~source.event.str.fullmatch('[0-9a-fA-F]{40}')
        source.loc[unknown, 'event'] = 'hash:' + source.loc[unknown, 'faulty_code_sha256']
        source['project'] = source.repo_slug
        # Build connected event components through every alias of a retained
        # byte-identical function, not only the representative's fixing commit.
        retained_hashes = set(source.faulty_code_sha256)
        alias_events = ledger[ledger.faulty_code_sha256.isin(retained_hashes)]
        parent = {}

        def root(key):
            parent.setdefault(key, key)
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        for _, aliases_for_hash in alias_events.groupby('faulty_code_sha256'):
            events = [s for s in aliases_for_hash.fixing_commit_sha.dropna().unique()
                      if re.fullmatch('[0-9a-fA-F]{40}', str(s))]
            for event in events[1:]:
                parent[root(event)] = root(events[0])
        source['event'] = source.event.map(root)
        split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        development, test = next(split.split(source, source.bug_label, source.event))
        source['partition'] = 'development'
        source.loc[test, 'partition'] = 'test'
        assert not (set(source.iloc[development].event) & set(source.iloc[test].event))
        assert set(source.bug_label) == {0, 1}
        for partition, group in source.groupby('partition'):
            assert set(group.bug_label) == {0, 1}, (lang, partition)
        metrics = numeric(source, PRODUCT + PROCESS)
        python_status = None
        if lang == 'python':
            repaired_path = REPRO / 'faulty_product_recompute/input_python_repaired.parquet'
            repaired = pd.read_parquet(repaired_path, filters=[('row_id', 'in', source.row_id.tolist())])
            code = source[['row_id']].merge(repaired[['row_id', 'faulty_code']], how='left',
                                          on='row_id', validate='one_to_one')
            code['faulty_code'] = code.faulty_code.fillna('')
            product, python_status = extract_python_products(code, 'faulty_code')
            metrics[PRODUCT] = product
            audit['inputs'][str(repaired_path)] = digest(repaired_path)
        metadata = source[['row_id', 'project', 'source_corpus', 'fixing_commit_sha',
                           'faulty_code_sha256', 'event', 'bug_label', 'partition']]
        directory = OUT / lang
        directory.mkdir(exist_ok=True)
        pd.concat([metadata, metrics], axis=1).to_parquet(directory / 'source.parquet', index=False)
        excluded.to_csv(directory / 'excluded_benchmark_overlap.csv', index=False)
        metadata.to_csv(directory / 'source_membership.csv', index=False)
        targetmeta = pd.DataFrame(index=target.index)
        targetmeta['row_id'] = (target.row_id if 'row_id' in target else
                                pd.Series([f'bugsinpy-{i}' for i in range(len(target))]))
        targetmeta['bug_label'] = ((target.classification == 'post-release').astype(int)
                                    if lang == 'python' else target.bug_label.astype(int))
        targetmeta['event'] = target['commit' if lang == 'python' else 'fixed_commit']
        targetmeta['project'] = target['Project' if lang == 'python' else 'project']
        targetmetrics = numeric(target, PRODUCT + PROCESS)
        targetstatus = None
        if lang == 'python':
            products, targetstatus = extract_python_products(target, 'Faulty Code')
            targetmetrics[PRODUCT] = products
        pd.concat([targetmeta, targetmetrics], axis=1).to_parquet(directory / 'external.parquet', index=False)
        historical = load_jsonl(REPRO / f'local_datasets/{lang}_local_balanced.jsonl')
        historical = historical.merge(ledger[['row_id', 'fixing_commit_sha', 'faulty_code_sha256']],
                                      on='row_id', validate='one_to_one')
        oldtrain = historical[historical.split.ne('test')]
        oldtest = historical[historical.split.eq('test')]
        audit['languages'][lang] = {
            'full_population': original_count, 'excluded_for_external_overlap': len(excluded),
            'balanced_source_n': len(source), 'projects': source.project.nunique(),
            'events': source.event.nunique(),
            'development_n': len(development), 'test_n': len(test),
            'partition_labels': pd.crosstab(source.partition, source.bug_label).to_dict(),
            'external_n': len(target), 'external_labels': targetmeta.bug_label.value_counts().to_dict(),
            'external_events': targetmeta.event.nunique(),
            'old_external_rows_sharing_train_commit': int(targetmeta.event.isin(set(oldtrain.fixing_commit_sha)).sum()),
            'old_test_rows_sharing_train_hash': int((oldtest.faulty_code_sha256.fillna('').ne('')
                & oldtest.faulty_code_sha256.isin(set(oldtrain.faulty_code_sha256))).sum()),
            'old_test_rows_sharing_train_commit': int(oldtest.fixing_commit_sha.isin(set(oldtrain.fixing_commit_sha)).sum()),
            'python_source_parse_status': python_status, 'python_target_parse_status': targetstatus,
            'source_product_complete': float(metrics[PRODUCT].notna().all(axis=1).mean()),
            'source_process_complete': float(metrics[PROCESS].notna().all(axis=1).mean()),
            'external_product_complete': float(targetmetrics[PRODUCT].notna().all(axis=1).mean()),
            'external_process_complete': float(targetmetrics[PROCESS].notna().all(axis=1).mean()),
        }
        audit['inputs'][str(targetpath)] = digest(targetpath)
        print('PREPARED', lang, json.dumps(audit['languages'][lang]), flush=True)
    write_json(OUT / 'audit.json', audit)
    write_json(OUT / 'environment.json', {
        'python': sys.version, 'versions': {p: __import__(p).__version__
                                          for p in ['numpy', 'pandas', 'sklearn', 'xgboost', 'catboost']},
        'script_sha256': digest(__file__), 'protocol_sha256': digest(Path(__file__).with_name('protocol.md'))})


def feature_matrix(frame, mode):
    if mode == 'product':
        return numeric(frame, PRODUCT)
    if mode == 'process':
        return numeric(frame, PROCESS)
    x = numeric(frame, PRODUCT + PROCESS)
    if mode in ['age_raw', 'ratios_age']:
        x['method_age_days_to_reference'] = numeric(frame, ['method_age_days_to_reference']).iloc[:, 0]
    if mode in ['age_normalized', 'ratios_age']:
        x['process_age_fraction'] = numeric(frame, ['process_age_fraction']).iloc[:, 0]
    if mode in ['ratios', 'ratios_age']:
        for numerator in ['product_cyclomatic', 'product_countstmt',
                          'product_halsteadtotaloperators', 'product_halsteadtotaloperands',
                          'process_total_method_churn', 'process_max_method_loc_changes']:
            x['ratio_' + numerator + '_per_loc'] = x[numerator] / (1 + x.product_loc)
        for numerator, denominator in [
            ('process_total_method_churn', 'process_total_commit_churn'),
            ('process_method_churn_deleted', 'process_total_method_churn'),
            ('process_distinct_authors', 'process_total_commits'),
            ('product_halsteaddistinctoperands', 'product_halsteadtotaloperands')]:
            x['ratio_' + numerator] = x[numerator] / (1 + x[denominator])
    return x


def candidate_specs():
    specs = []
    choices = [
        ('rf', {'n_estimators': 400, 'min_samples_leaf': 2, 'max_features': 'sqrt'}),
        ('rf', {'n_estimators': 400, 'min_samples_leaf': 8, 'max_features': 0.8}),
        ('extra', {'n_estimators': 400, 'min_samples_leaf': 2, 'max_features': 0.8}),
        ('xgb', {'n_estimators': 400, 'max_depth': 2, 'learning_rate': 0.05, 'reg_lambda': 5, 'min_child_weight': 5}),
        ('xgb', {'n_estimators': 500, 'max_depth': 4, 'learning_rate': 0.05, 'reg_lambda': 5, 'min_child_weight': 5}),
        ('xgb', {'n_estimators': 600, 'max_depth': 6, 'learning_rate': 0.05, 'reg_lambda': 10, 'min_child_weight': 5}),
        ('cat', {'iterations': 400, 'depth': 4, 'learning_rate': 0.04, 'l2_leaf_reg': 5}),
        ('cat', {'iterations': 600, 'depth': 6, 'learning_rate': 0.05, 'l2_leaf_reg': 10}),
        ('hist', {'max_iter': 300, 'max_leaf_nodes': 7, 'l2_regularization': 5}),
        ('hist', {'max_iter': 300, 'max_leaf_nodes': 15, 'l2_regularization': 10}),
        ('logit', {'C': 0.1}), ('logit', {'C': 1.0}),
        ('svm', {'C': 1.0}), ('svm', {'C': 10.0}),
    ]
    for mode in ['all', 'product', 'process', 'ratios', 'age_raw', 'age_normalized', 'ratios_age']:
        for i, (family, parameters) in enumerate(choices):
            specs.append({'name': f'{mode}_{family}_{i:02d}', 'features': mode,
                          'family': family, 'params': parameters})
    return specs


def estimator(spec):
    family, params = spec['family'], spec['params']
    if family == 'rf':
        model = RandomForestClassifier(**params, random_state=SEED, n_jobs=1)
    elif family == 'extra':
        model = ExtraTreesClassifier(**params, random_state=SEED, n_jobs=1)
    elif family == 'xgb':
        model = XGBClassifier(**params, tree_method='hist', eval_metric='logloss',
                              subsample=0.85, colsample_bytree=0.85,
                              random_state=SEED, n_jobs=1)
    elif family == 'cat':
        model = CatBoostClassifier(**params, random_seed=SEED, thread_count=1,
                                   verbose=False, allow_writing_files=False)
    elif family == 'hist':
        model = HistGradientBoostingClassifier(**params, learning_rate=0.05,
                                               early_stopping=False, random_state=SEED)
    elif family == 'logit':
        model = LogisticRegression(**params, max_iter=3000, random_state=SEED)
    elif family == 'svm':
        model = SVC(**params, probability=True, random_state=SEED, cache_size=300)
    else:
        raise ValueError(family)
    steps = []
    if family in ['rf', 'extra', 'logit', 'svm'] or spec.get('median', False):
        steps.append(('imputer', SimpleImputer(strategy='median', keep_empty_features=True)))
    if family in ['logit', 'svm']:
        steps.extend([('log', FunctionTransformer(np.log1p)), ('scale', StandardScaler())])
    return Pipeline(steps + [('model', model)])


def metric_values(y, probability, threshold):
    prediction = np.asarray(probability) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    result = {'n': len(y), 'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
              'threshold': float(threshold), 'recall': float(tp / (tp + fn)) if tp + fn else None}
    result.update({
        'precision': float(tp / (tp + fp)) if both and tp + fp else (0.0 if both else None),
        'f1': float(2 * tp / (2 * tp + fp + fn)) if both and 2 * tp + fp + fn else None,
        'f2': float(5 * tp / (5 * tp + 4 * fn + fp)) if both and 5 * tp + 4 * fn + fp else None,
        'specificity': float(tn / (tn + fp)) if both else None,
        'accuracy': float((tp + tn) / len(y)) if both else None,
        'roc_auc': float(roc_auc_score(y, probability)) if both else None,
        'average_precision': float(average_precision_score(y, probability)) if both else None,
    })
    return result


def select_threshold(y, p, objective):
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    predicted = np.asarray(p)[:, None] >= thresholds[None, :]
    y = np.asarray(y, dtype=bool)
    tp, fp = predicted[y].sum(axis=0), predicted[~y].sum(axis=0)
    fn, tn = y.sum() - tp, (~y).sum() - fp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f2 = 5 * tp / np.maximum(5 * tp + 4 * fn + fp, 1)
    specificity = tn / max((~y).sum(), 1)
    feasible = np.flatnonzero(specificity >= 0.60)
    if not len(feasible):
        return None
    score = f1 if objective == 'f1' else f2
    i = max(feasible, key=lambda j: (score[j], specificity[j], thresholds[j]))
    return metric_values(y.astype(int), p, thresholds[i])


def cv_candidate(lang, spec):
    start = time.monotonic()
    directory = OUT / lang
    frame = pd.read_parquet(directory / 'source.parquet')
    frame = frame[frame.partition.eq('development')].reset_index(drop=True)
    y = frame.bug_label.to_numpy()
    x = feature_matrix(frame, spec['features'])
    predictions = {}
    for validation, group in [('event', 'event'), ('project', 'project')]:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        p = np.full(len(frame), np.nan)
        for training, validation_rows in splitter.split(x, y, frame[group]):
            assert not (set(frame.iloc[training][group]) & set(frame.iloc[validation_rows][group]))
            fitted = estimator(spec).fit(x.iloc[training], y[training])
            p[validation_rows] = fitted.predict_proba(x.iloc[validation_rows])[:, 1]
        assert np.isfinite(p).all()
        predictions[validation] = p
    np.savez_compressed(directory / 'cv_predictions' / (spec['name'] + '.npz'), **predictions)
    return {'spec': spec, 'seconds': time.monotonic() - start,
            'event': select_threshold(y, predictions['event'], 'f1'),
            'project': select_threshold(y, predictions['project'], 'f2')}


def search(jobs):
    if (OUT / 'evaluation_receipt.json').exists():
        raise RuntimeError('Evaluation already performed; choose a new --output-dir')
    signatures = {lang: digest(OUT / lang / 'source.parquet') for lang in LANGS}
    cache_manifest = OUT / 'cv_source_signatures.json'
    if cache_manifest.exists():
        assert json.loads(cache_manifest.read_text()) == signatures, 'Source changed since cached CV'
    write_json(cache_manifest, signatures)
    specs = candidate_specs()
    write_json(OUT / 'search_space.json', specs)
    pending = []
    for lang in LANGS:
        directory = OUT / lang
        (directory / 'cv_predictions').mkdir(exist_ok=True)
        (directory / 'cv_results').mkdir(exist_ok=True)
        for spec in specs:
            result = directory / 'cv_results' / (spec['name'] + '.json')
            if not result.exists():
                pending.append((lang, spec))
    print('SEARCH', len(pending), 'candidates, each with 3 event and 3 project folds', flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(cv_candidate, lang, spec): (lang, spec) for lang, spec in pending}
        for number, future in enumerate(as_completed(futures), start=1):
            lang, spec = futures[future]
            try:
                result = future.result()
                write_json(OUT / lang / 'cv_results' / (spec['name'] + '.json'), result)
                print('CV', number, '/', len(pending), lang, spec['name'],
                      'event-F1', round(result['event']['f1'], 3) if result['event'] else None,
                      'project-F2', round(result['project']['f2'], 3) if result['project'] else None,
                      flush=True)
            except Exception as exc:
                write_json(OUT / lang / 'cv_results' / (spec['name'] + '.error.json'),
                           {'error': repr(exc), 'spec': spec})
                print('FAILED', lang, spec['name'], repr(exc), flush=True)
    selections = {}
    for lang in LANGS:
        directory = OUT / lang
        frame = pd.read_parquet(directory / 'source.parquet')
        frame = frame[frame.partition.eq('development')].reset_index(drop=True)
        y = frame.bug_label.to_numpy()
        results = [json.loads(p.read_text()) for p in sorted((directory / 'cv_results').glob('*.json'))
                   if not p.name.endswith('.error.json')]
        assert results, lang
        rows = []
        for result in results:
            row = {'candidate': result['spec']['name'], 'features': result['spec']['features'],
                   'family': result['spec']['family']}
            for validation in ['event', 'project']:
                row.update({validation + '_' + key: value
                            for key, value in (result[validation] or {}).items()})
            rows.append(row)
        pd.DataFrame(rows).to_csv(directory / 'cv_summary.csv', index=False)
        policies = {}
        for policy, validation, objective in [('f1', 'event', 'f1'), ('transfer', 'project', 'f2')]:
            ranked = sorted([r for r in results if r[validation]],
                            key=lambda r: (-r[validation][objective],
                                           -r[validation]['specificity'], r['spec']['name']))
            winner = ranked[0]
            selected_specs = [winner['spec']]
            selected_metrics = winner[validation]
            top = ranked[:3]
            probability = np.mean([np.load(directory / 'cv_predictions' /
                                           (r['spec']['name'] + '.npz'))[validation] for r in top], axis=0)
            ensemble_metrics = select_threshold(y, probability, objective)
            if ensemble_metrics and ensemble_metrics[objective] > selected_metrics[objective]:
                selected_specs = [r['spec'] for r in top]
                selected_metrics = ensemble_metrics
            threshold = selected_metrics['threshold']
            cross_metrics = {}
            for scheme in ['event', 'project']:
                probabilities = np.mean([np.load(directory / 'cv_predictions' /
                                                (s['name'] + '.npz'))[scheme] for s in selected_specs], axis=0)
                cross_metrics[scheme] = metric_values(y, probabilities, threshold)
            policies[policy] = {'members': selected_specs, 'threshold': threshold,
                                'development_metrics': cross_metrics}
        selections[lang] = policies
        print('SELECTED', lang, json.dumps(policies), flush=True)
    write_json(OUT / 'selected_policies.json', selections)
    print('SELECTION FROZEN', digest(OUT / 'selected_policies.json'), flush=True)


def add_age():
    """Harmonize age clocks from timestamps, without any target outcome.

    C/C++ and Java first-touch dates retain the existing walk's 60-commit cap
    and file-level fallbacks. They are approximations, not exact appearances.
    """
    assert not (OUT / 'evaluation_receipt.json').exists(), 'Must precede evaluation'
    old = OUT / 'selected_policies.json'
    if old.exists() and not (OUT / 'selected_without_age.json').exists():
        write_json(OUT / 'selected_without_age.json', json.loads(old.read_text()))
    full = pd.read_parquet(REPRO / 'fullpop_characterization_analysis/fullpop_cohort.parquet',
                          columns=['row_id', 'method_age_days_to_reference', 'process_age_fraction'])
    reference = pd.Timestamp(full.attrs['age_reference_date'])
    dates = pd.read_parquet(REPRO / 'faulty_product_recompute/project_ages.parquet')
    dates = dates.drop_duplicates('repo_slug').set_index('repo_slug').project_first_commit_utc
    audit = {'reference': reference.isoformat(), 'languages': {}}
    for lang, path in benchmarks().items():
        directory = OUT / lang
        source = pd.read_parquet(directory / 'source.parquet')
        source = source.drop(columns=['method_age_days_to_reference', 'process_age_fraction'], errors='ignore')
        source = source.merge(full, on='row_id', how='left', validate='one_to_one')
        source.to_parquet(directory / 'source.parquet', index=False)
        external = pd.read_parquet(directory / 'external.parquet')
        raw = load_jsonl(path)
        history = []
        if lang == 'python':
            first = pd.to_datetime(raw.process_oldest_commit, utc=True, errors='coerce')
            slug = raw.repo_url.str.replace(r'^https?://(?:www\.)?github.com/', '', regex=True).str.removesuffix('.git').str.strip('/')
            lookup = dates.copy()
            lookup.index = lookup.index.str.lower()
            lookup = lookup[~lookup.index.duplicated()]
            start = pd.to_datetime(slug.str.lower().map(lookup), utc=True)
            raw_age = (reference - first).dt.days
            project_age = (reference - start).dt.days
            fraction = raw_age / project_age.where(project_age > 0)
            history = [{'project': p, 'project_start_available': bool(k)}
                       for p, k in zip(raw.Project, start.notna())]
        else:
            collection = 'manybugs' if lang == 'cpp' else 'defects4j'
            repos = BASE / 'ood_benchmarks' / collection / 'repos'
            starts, observations = {}, []
            for project in sorted(raw.project.unique()):
                repository = repos / project

                def git(*args):
                    return subprocess.check_output(['git', '-C', str(repository), *args], text=True).strip()

                shallow = git('rev-parse', '--is-shallow-repository') == 'true'
                roots = git('rev-list', '--max-parents=0', '--all').splitlines()
                times = [int(git('show', '-s', '--format=%ct', root)) for root in roots]
                starts[project] = pd.to_datetime(min(times), unit='s', utc=True) if times and not shallow else pd.NaT
                history.append({'project': project, 'shallow': shallow, 'roots': len(roots),
                                'project_start': str(starts[project])})
            for _, row in raw.iterrows():
                value = subprocess.check_output(['git', '-C', str(repos / row.project), 'show', '-s',
                                                  '--format=%ct', row.buggy_commit], text=True).strip()
                observations.append(pd.to_datetime(int(value), unit='s', utc=True))
            first = pd.Series(observations) - pd.to_timedelta(pd.to_numeric(raw.process_age_days, errors='coerce'), unit='D')
            raw_age = (reference - first).dt.days
            project_age = (reference - raw.project.map(starts)).dt.days
            fraction = raw_age / project_age.where(project_age > 0)
        external['method_age_days_to_reference'] = raw_age.where(raw_age >= 0)
        external['process_age_fraction'] = fraction.where(fraction.between(0, 1.02)).clip(upper=1)
        external.to_parquet(directory / 'external.parquet', index=False)
        audit['languages'][lang] = {
            'source_age_available': int(source.method_age_days_to_reference.notna().sum()),
            'source_normalized_age_available': int(source.process_age_fraction.notna().sum()),
            'external_age_available': int(external.method_age_days_to_reference.notna().sum()),
            'external_normalized_age_available': int(external.process_age_fraction.notna().sum()),
            'history': history,
        }
        print('AGE', lang, {k: v for k, v in audit['languages'][lang].items() if k != 'history'}, flush=True)
    write_json(OUT / 'age_audit.json', audit)


def cluster_intervals(frame, probability, threshold, repetitions=2000):
    y = frame.bug_label.to_numpy().astype(bool)
    p = probability >= threshold
    cluster = frame.event.fillna(frame.row_id).astype(str)
    contributions = pd.DataFrame({'event': cluster, 'tp': (y & p).astype(int),
                                  'fp': (~y & p).astype(int), 'fn': (y & ~p).astype(int),
                                  'tn': (~y & ~p).astype(int)})
    counts = contributions.groupby('event')[['tp', 'fp', 'fn', 'tn']].sum().to_numpy()
    rng = np.random.default_rng(SEED)
    samples = counts[rng.integers(len(counts), size=(repetitions, len(counts)))].sum(axis=1)
    tp, fp, fn, tn = samples.T.astype(float)
    statistics = {'recall': np.divide(tp, tp + fn, out=np.full(len(tp), np.nan), where=(tp + fn) > 0)}
    if len(np.unique(y)) == 2:
        statistics.update({'precision': tp / np.maximum(tp + fp, 1),
                           'f1': 2 * tp / np.maximum(2 * tp + fp + fn, 1),
                           'specificity': np.divide(tn, tn + fp, out=np.full(len(tp), np.nan), where=(tn + fp) > 0)})
    return {key: [float(v) for v in np.nanquantile(value, [0.025, 0.975])]
            for key, value in statistics.items()}


def reference_specs():
    return [
        {'name': 'reference_RF', 'features': 'ratios_age', 'family': 'rf',
         'params': {'n_estimators': 500, 'min_samples_leaf': 2, 'max_features': 'sqrt'}},
        {'name': 'reference_XGB', 'features': 'ratios_age', 'family': 'xgb', 'median': True,
         'params': {'n_estimators': 500, 'max_depth': 6, 'learning_rate': 0.05}},
        {'name': 'reference_CatBoost', 'features': 'ratios_age', 'family': 'cat', 'median': True,
         'params': {'iterations': 500, 'depth': 6, 'learning_rate': 0.05, 'l2_leaf_reg': 5}},
    ]


def evaluate():
    if (OUT / 'evaluation_receipt.json').exists():
        raise RuntimeError('Evaluation is immutable; choose a new --output-dir')
    shutil.copy2(__file__, OUT / 'run_experiments.executed.py')
    selected_path = OUT / 'selected_policies.json'
    selections = json.loads(selected_path.read_text())
    # Persist this receipt before opening any external feature/label file.
    write_json(OUT / 'evaluation_receipt.json', {
        'selected_policies_sha256': digest(selected_path),
        'search_space_sha256': digest(OUT / 'search_space.json'),
        'script_sha256': digest(__file__),
        'target_used_for_selection': False})
    results, intervals = [], {}
    for lang in LANGS:
        directory = OUT / lang
        data = pd.read_parquet(directory / 'source.parquet')
        development = data[data.partition.eq('development')].reset_index(drop=True)
        test = data[data.partition.eq('test')].reset_index(drop=True)
        external = pd.read_parquet(directory / 'external.parquet')
        rules = {**selections[lang], **{
            s['name']: {'members': [s], 'threshold': 0.5} for s in reference_specs()}}
        fitted = {}
        for name, rule in rules.items():
            for spec in rule['members']:
                if spec['name'] not in fitted:
                    model = estimator(spec).fit(feature_matrix(development, spec['features']), development.bug_label)
                    fitted[spec['name']] = model
                    joblib.dump({'model': model, 'spec': spec}, directory / (spec['name'] + '.joblib'))
        rules['all_positive'] = {'members': [], 'threshold': 0.5}
        for split_name, frame in [('source_test', test), ('external', external)]:
            saved = frame[['row_id', 'project', 'event', 'bug_label']].copy()
            for name, rule in rules.items():
                probability = (np.mean([fitted[s['name']].predict_proba(feature_matrix(frame, s['features']))[:, 1]
                                       for s in rule['members']], axis=0)
                               if rule['members'] else np.ones(len(frame)))
                threshold = rule['threshold']
                saved[name + '_probability'] = probability
                saved[name + '_prediction'] = (probability >= threshold).astype(int)
                metrics = metric_values(frame.bug_label.to_numpy(), probability, threshold)
                results.append({'language': lang, 'evaluation': split_name, 'policy': name,
                                'members': '+'.join(s['name'] for s in rule['members']), **metrics})
                intervals[f'{lang}/{split_name}/{name}'] = cluster_intervals(frame, probability, threshold)
                print('EVALUATED', lang, split_name, name, json.dumps(metrics), flush=True)
            saved.to_csv(directory / (split_name + '_predictions.csv'), index=False)
    pd.DataFrame(results).to_csv(OUT / 'results.csv', index=False)
    write_json(OUT / 'cluster_bootstrap_95ci.json', intervals)
    assert digest(selected_path) == json.loads((OUT / 'evaluation_receipt.json').read_text())['selected_policies_sha256']


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'add-age', 'search', 'evaluate'])
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'add-age':
        add_age()
    elif args.stage == 'search':
        search(args.jobs)
    else:
        evaluate()


if __name__ == '__main__':
    main()
