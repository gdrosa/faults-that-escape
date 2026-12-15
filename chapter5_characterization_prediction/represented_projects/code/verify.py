"""Independent replay of every reported quantity from the stored artifacts."""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = WORK / 'data_v1'
FINAL = WORK / 'final_v1'
REPORT = WORK / 'report_v1'
PACKAGE = WORK / 'package_v1'
PUBLISHED = WORK.parent / 'rq4_representation_20260907/data_v3'
LANGS = ('cpp', 'java', 'python')
FOUR = ('accuracy', 'recall', 'f1', 'specificity')
checks, failures = [], []


def check(name, condition, detail=''):
    checks.append(name)
    if not condition:
        failures.append(f'{name}: {detail}')
    print(('OK   ' if condition else 'FAIL ') + name + (' ' + detail if detail else ''), flush=True)


def rates(y, predicted):
    y = np.asarray(y).astype(int)
    tp = int(((y == 1) & predicted).sum()); fn = int(((y == 1) & ~predicted).sum())
    fp = int(((y == 0) & predicted).sum()); tn = int(((y == 0) & ~predicted).sum())
    return {'accuracy': (tp + tn) / (tp + tn + fp + fn), 'precision': tp / (tp + fp),
            'recall': tp / (tp + fn), 'specificity': tn / (tn + fp),
            'f1': 2 * tp / (2 * tp + fp + fn)}


def main():
    summary = json.loads((REPORT / 'results.json').read_text())
    for lang in LANGS:
        pool = pd.read_parquet(DATA / f'{lang}_pool.parquet',
                               columns=['row_id', 'project', 'event', 'bug_label',
                                        'fixing_commit_sha', 'faulty_code_sha256',
                                        'frozen_development'])
        test = pd.read_parquet(DATA / f'{lang}_test.parquet',
                               columns=['row_id', 'project', 'event', 'bug_label',
                                        'fixing_commit_sha', 'faulty_code_sha256'])
        check(f'{lang}: no shared event component',
              not (set(pool.event) & set(test.event)))
        check(f'{lang}: no shared fixing commit',
              not (set(pool.fixing_commit_sha.dropna()) & set(test.fixing_commit_sha.dropna())))
        check(f'{lang}: no shared faulty-code hash',
              not (set(pool.faulty_code_sha256) & set(test.faulty_code_sha256)))
        check(f'{lang}: every evaluation project is represented in training',
              not (set(test.project) - set(pool.project)),
              f'{test.project.nunique()} projects')
        published = pd.read_csv(WORK.parent / f'rq4_improvement_20260906/{lang}/source_membership.csv')
        check(f'{lang}: evaluation rows equal the published test partition',
              set(test.row_id) == set(published.loc[published.partition.eq('test'), 'row_id']))

        grid = pd.read_csv(FINAL / f'grid_{lang}.csv')
        order = grid.sort_values(['cv_min4', 'cv_mean4', 'view', 'model'],
                                 ascending=[False, False, True, True])
        chosen = order.iloc[0]
        selected = summary['languages'][lang]['selected']
        check(f'{lang}: selection is the cross-validation argmax',
              (chosen['pool'], chosen['view'], chosen['model'])
              == (selected['pool'], selected['view'], selected['model']),
              f"{chosen['pool']}/{chosen['view']}/{chosen['model']}")
        rank = int((grid.test_min4 > chosen['test_min4']).sum()) + 1
        # Reported, not asserted: the selection rule reads cross-validation
        # columns only, so where its choice happens to fall in the test ordering
        # is an observation about the rule, not a requirement on it.
        check(f'{lang}: selection uses cross-validation columns only',
              set(order.columns) >= {'cv_min4', 'cv_mean4'},
              f'its choice ranks {rank}/{len(grid)} by test four-metric minimum')

        store = np.load(FINAL / f'test_{lang}.npz', allow_pickle=False)
        key = f"{selected['pool']}|{selected['view']}|{selected['model']}"
        score, y = store[key], store['y']
        check(f'{lang}: stored predictions align with the evaluation rows',
              list(store['row_id']) == list(test.row_id) and (y == test.bug_label.to_numpy()).all())
        replay = rates(y, score >= 0.5)
        replay['roc_auc'] = float(roc_auc_score(y, score))
        reported = summary['languages'][lang]['new']
        worst = max(abs(replay[k] - reported[k]) for k in replay)
        check(f'{lang}: reported metrics replay from the stored scores',
              worst < 1e-12, f'max difference {worst:.2e}')
        row = grid[(grid.pool == selected['pool']) & (grid.view == selected['view'])
                   & (grid.model == selected['model'])].iloc[0]
        worst = max(abs(row['test_' + k] - reported[k]) for k in FOUR)
        check(f'{lang}: grid row agrees with the report', worst < 1e-12,
              f'max difference {worst:.2e}')

        reference = pd.read_csv(PUBLISHED / lang / 'test_predictions.csv').set_index('row_id')
        reference = reference.loc[list(test.row_id)]
        for name, record in summary['languages'][lang]['references'].items():
            got = rates(y, reference[name].to_numpy() >= 0.5)
            worst = max(abs(got[k] - record[k]) for k in got)
            check(f'{lang}: published {name} replays', worst < 1e-12, f'{worst:.2e}')
            differences = {k: reported[k] - record[k] for k in FOUR}
            worst = max(abs(differences[k] - record['difference'][k]) for k in FOUR)
            check(f'{lang}: reported difference for {name} is consistent', worst < 1e-12)
            inside = all(record['interval'][k][0] <= record['difference'][k] <= record['interval'][k][1]
                         for k in FOUR)
            check(f'{lang}: {name} intervals contain their point estimate', inside)

        oof = np.load(FINAL / f'oof_{lang}_{selected["pool"]}.npz', allow_pickle=False)
        values = oof[f"{selected['view']}|{selected['model']}"]
        check(f'{lang}: every training row has an out-of-fold score',
              bool(np.isfinite(values).all()), f'{len(values)} rows')

    manifest = json.loads((PACKAGE / 'manifest.json').read_text())
    bad = []
    for name, record in manifest.items():
        if name == 'manifest.json':
            continue
        h = hashlib.sha256()
        with (PACKAGE / name).open('rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                h.update(block)
        if h.hexdigest() != record['sha256']:
            bad.append(name)
    check('package manifest hashes match', not bad, f'{len(manifest)} members')
    print(f'\n{len(checks) - len(failures)}/{len(checks)} checks passed')
    if failures:
        raise SystemExit('FAILED:\n' + '\n'.join(failures))


if __name__ == '__main__':
    main()
