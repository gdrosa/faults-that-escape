"""Does project representation in training change external benchmark transfer?

The published direct-transfer models of `rq4_improvement_20260906` exclude
benchmark rows from training at fixing-commit and code-hash level only; whole
projects were never removed.  Each benchmark row can therefore be labelled by
whether its project also appears in the training corpus, and the frozen
predictions can be read separately in the two regimes.  This is an observational
contrast between two groups of projects, not a controlled intervention.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = WORK / 'data_v1'
REF = WORK.parent / 'rq4_improvement_20260906'
LANGS = ('cpp', 'java', 'python')
POLICIES = ('f1', 'transfer', 'reference_RF', 'reference_XGB', 'reference_CatBoost')
ALIAS = {'jacksondatabind': 'jackson-databind', 'jacksoncore': 'jackson-core',
         'jacksonxml': 'jackson-dataformat-xml', 'closure': 'closure-compiler',
         'lang': 'commons-lang', 'math': 'commons-math', 'cli': 'commons-cli',
         'codec': 'commons-codec', 'collections': 'commons-collections',
         'compress': 'commons-compress', 'csv': 'commons-csv', 'jxpath': 'commons-jxpath',
         'time': 'joda-time'}
REPLICATES = 8000
SEED = 20260910


def slug(series):
    return series.astype(str).str.lower().str.split('/').str[-1].map(lambda s: ALIAS.get(s, s))


def rate(mask, correct, weights):
    total = float(mask.dot(weights))
    return float((mask & correct).dot(weights)) / total if total else np.nan


def cluster_interval(frame, column, groups, replicates=REPLICATES, seed=SEED):
    """Bootstrap whole projects: the represented/unrepresented contrast is a
    project-level property, so projects are the resampling unit."""
    rng = np.random.default_rng(seed)
    unique, index = np.unique(groups, return_inverse=True)
    members = [np.where(index == i)[0] for i in range(len(unique))]
    positive = frame.bug_label.eq(1).to_numpy()
    represented = frame.represented.to_numpy()
    correct = frame[column].to_numpy() == 1
    differences = np.full(replicates, np.nan)
    for r in range(replicates):
        draw = rng.integers(0, len(members), len(members))
        weights = np.zeros(len(frame))
        for group in draw:
            weights[members[group]] += 1
        inside = rate(positive & represented, correct, weights)
        outside = rate(positive & ~represented, correct, weights)
        differences[r] = inside - outside
    valid = differences[np.isfinite(differences)]
    return {'replicates_valid': int(len(valid)),
            'interval': [float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975))]
            if len(valid) else None}


def main():
    corpus = {}
    for lang in LANGS:
        pool = pd.read_parquet(DATA / f'{lang}_pool.parquet', columns=['project', 'bug_label'])
        pool['slug'] = slug(pool.project)
        corpus[lang] = set(pool.slug.unique())
    summary, rows = {}, []
    for lang in LANGS:
        frame = pd.read_csv(REF / lang / 'external_predictions.csv')
        frame['slug'] = slug(frame.project)
        frame['represented'] = frame.slug.isin(corpus[lang])
        positive = frame.bug_label.eq(1)
        summary[lang] = {
            'rows': int(len(frame)), 'positives': int(positive.sum()),
            'benchmark_projects': int(frame.slug.nunique()),
            'represented_projects': sorted(frame.loc[frame.represented, 'slug'].unique().tolist()),
            'unrepresented_projects': sorted(frame.loc[~frame.represented, 'slug'].unique().tolist()),
            'rows_represented': int(frame.represented.sum()),
            'policies': {}}
        ones = np.ones(len(frame))
        for policy in POLICIES:
            column = policy + '_prediction'
            record = {
                'recall_represented': rate(positive.to_numpy() & frame.represented.to_numpy(),
                                           (frame[column] == 1).to_numpy(), ones),
                'recall_unrepresented': rate(positive.to_numpy() & ~frame.represented.to_numpy(),
                                             (frame[column] == 1).to_numpy(), ones)}
            record['difference'] = record['recall_represented'] - record['recall_unrepresented']
            if frame.represented.any() and (~frame.represented).any():
                record.update(cluster_interval(frame, column, frame.slug.to_numpy()))
            summary[lang]['policies'][policy] = record
            rows.append({'language': lang, 'policy': policy, **record})
        print(lang, json.dumps({k: v for k, v in summary[lang].items()
                                if k != 'policies'})[:400], flush=True)
    out = WORK / 'report_v1'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'external_representation.json').open('w') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    pd.DataFrame(rows).to_csv(out / 'external_representation.csv', index=False)


if __name__ == '__main__':
    main()
