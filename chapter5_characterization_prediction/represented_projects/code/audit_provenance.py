"""Record the collection-provenance channels that constrain the feature space.

`source_corpus` is perfectly collinear with the lifecycle label in all three
languages, so any predictor that carries provenance carries the label. This
script measures the candidate channels that were consequently excluded from the
pre-registered search space, and the one that remains inside it.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = WORK / 'data_v1'
EMBED = WORK / 'embed_v1'
LANGS = ('cpp', 'java', 'python')


def cohort(lang):
    pool = pd.read_parquet(DATA / f'{lang}_pool.parquet')
    test = pd.read_parquet(DATA / f'{lang}_test.parquet')
    return pd.concat([pool[pool.frozen_development].drop(columns=['frozen_development']), test],
                     ignore_index=True)


def main():
    summary = {}
    for lang in LANGS:
        frame = cohort(lang)
        code = pd.read_parquet(EMBED / f'code_{lang}.parquet', columns=['row_id', 'code', 'status'])
        frame = frame.merge(code, on='row_id', how='left')
        frame['recovered'] = frame.code.fillna('').ne('')
        frame['depth'] = frame.path.fillna('').str.count('/')
        frame['name_length'] = frame.function_name.fillna('').str.len()
        frame['no_extension'] = ~frame.path.fillna('').str.contains(r'\.[A-Za-z0-9]+$', regex=True)
        frame['test_path'] = frame.path.fillna('').str.lower().str.contains('test')
        table = pd.crosstab(frame.source_corpus, frame.bug_label)
        collinear = bool((table.gt(0).sum(axis=1) == 1).all())
        by_label = frame.groupby('bug_label')
        summary[lang] = {
            'rows': int(len(frame)),
            'source_corpus_by_label': {str(k): {str(c): int(v) for c, v in row.items()}
                                       for k, row in table.T.to_dict().items()},
            'source_corpus_collinear_with_label': collinear,
            'function_name_length_mean': {str(k): float(v) for k, v in
                                          by_label.name_length.mean().items()},
            'path_depth_mean': {str(k): float(v) for k, v in by_label.depth.mean().items()},
            'no_extension_rows': {str(k): int(v) for k, v in by_label.no_extension.sum().items()},
            'test_path_rate': {str(k): float(v) for k, v in by_label.test_path.mean().items()},
            'method_recovery_rate': {str(k): float(v) for k, v in by_label.recovered.mean().items()},
        }
        print(lang, json.dumps(summary[lang])[:420], flush=True)
    out = WORK / 'report_v1'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'provenance_audit.json').open('w') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
