"""Select the pre-registered primary models and quantify the comparison."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = WORK / 'data_v1'
PUBLISHED = WORK.parent / 'rq4_representation_20260907/data_v3'
FOUR = ('accuracy', 'recall', 'f1', 'specificity')
LANGS = ('cpp', 'java', 'python')
LABEL = {'cpp': 'C/C++', 'java': 'Java', 'python': 'Python'}
REPLICATES = 8000
SEED = 20260910


def confusion(y, predicted, weights):
    y = np.asarray(y).astype(int)
    tp = float(((y == 1) & predicted).dot(weights))
    fn = float(((y == 1) & ~predicted).dot(weights))
    fp = float(((y == 0) & predicted).dot(weights))
    tn = float(((y == 0) & ~predicted).dot(weights))
    return {'accuracy': (tp + tn) / max(tp + tn + fp + fn, 1e-12),
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / (tp + fn) if tp + fn else 0.0,
            'specificity': tn / (tn + fp) if tn + fp else 0.0,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def point(y, score, threshold=0.5):
    return confusion(y, np.asarray(score) >= threshold, np.ones(len(y)))


def paired_intervals(y, a, b, groups, threshold=0.5, replicates=REPLICATES, seed=SEED):
    """Bootstrap test event components; a and b are fixed prediction vectors."""
    rng = np.random.default_rng(seed)
    unique, index = np.unique(groups, return_inverse=True)
    members = [np.where(index == i)[0] for i in range(len(unique))]
    pa, pb = np.asarray(a) >= threshold, np.asarray(b) >= threshold
    differences = {k: np.empty(replicates) for k in FOUR}
    for r in range(replicates):
        draw = rng.integers(0, len(members), len(members))
        counts = np.bincount(draw, minlength=len(members)).astype(float)
        weights = np.zeros(len(y))
        for group, count in zip(range(len(members)), counts):
            if count:
                weights[members[group]] = count
        first, second = confusion(y, pa, weights), confusion(y, pb, weights)
        for key in FOUR:
            differences[key][r] = first[key] - second[key]
    return {key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            for key, values in differences.items()}


def select(grid):
    ordered = grid.sort_values(['cv_min4', 'cv_mean4', 'view', 'model'],
                               ascending=[False, False, True, True])
    return ordered.iloc[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', default='final_v1')
    parser.add_argument('--output', default='report_v1')
    arguments = parser.parse_args()
    models = WORK / arguments.models
    out = WORK / arguments.output
    out.mkdir(parents=True, exist_ok=True)
    summary = {'replicates': REPLICATES, 'seed': SEED, 'languages': {}}
    rows = []
    for lang in LANGS:
        grid = pd.read_csv(models / f'grid_{lang}.csv')
        chosen = select(grid)
        store = np.load(models / f'test_{lang}.npz', allow_pickle=False)
        key = f"{chosen['pool']}|{chosen['view']}|{chosen['model']}"
        score = store[key]
        y = store['y']
        row_id = store['row_id']
        groups = store['event']
        published = pd.read_csv(PUBLISHED / lang / 'test_predictions.csv')
        published = published.set_index('row_id').loc[list(row_id)]
        assert (published.bug_label.to_numpy() == y).all()
        entry = {'selected': {k: (chosen[k].item() if hasattr(chosen[k], 'item') else chosen[k])
                              for k in ('pool', 'view', 'model', 'train_rows', 'train_positive',
                                        'cv_min4', 'cv_mean4', 'cv_threshold')},
                 'test_n': int(len(y)), 'test_positive': int(y.sum()),
                 'new': point(y, score), 'references': {}}
        entry['new']['roc_auc'] = float(pd.Series(score).corr(pd.Series(y), method='spearman'))
        from sklearn.metrics import roc_auc_score
        entry['new']['roc_auc'] = float(roc_auc_score(y, score))
        for name in ('event_reference', 'event_selected', 'project_reference', 'project_selected'):
            reference = published[name].to_numpy()
            record = point(y, reference)
            record['roc_auc'] = float(roc_auc_score(y, reference))
            record['difference'] = {k: entry['new'][k] - record[k] for k in FOUR}
            record['interval'] = paired_intervals(y, score, reference, groups)
            entry['references'][name] = record
        entry['test_events'] = int(len(set(groups.tolist())))
        entry['test_projects'] = int(len(set(store['project'].tolist())))
        summary['languages'][lang] = entry
        rows.append({'language': LABEL[lang], 'policy': 'New selected', **entry['new']})
        for name, record in entry['references'].items():
            rows.append({'language': LABEL[lang], 'policy': name,
                         **{k: record[k] for k in ('accuracy', 'precision', 'recall',
                                                   'specificity', 'f1', 'roc_auc')}})
        print('SELECTED', lang, json.dumps(entry['selected']), json.dumps(entry['new']), flush=True)
    with (out / 'results.json').open('w') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)


if __name__ == '__main__':
    main()
