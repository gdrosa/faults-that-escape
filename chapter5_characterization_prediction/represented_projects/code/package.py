"""Build the Overleaf archive: everything except the raw corpus text."""
import hashlib, json, shutil, tarfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = WORK / 'package_v1'
LANGS = ('cpp', 'java', 'python')
MEMBERSHIP = ['row_id', 'project', 'source_corpus', 'fixing_commit_sha', 'faulty_code_sha256',
              'event', 'bug_label']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / 'data').mkdir(parents=True)
    (OUT / 'embeddings').mkdir()
    shutil.copytree(HERE, OUT / 'code', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(WORK / 'README.md', OUT / 'README.md')
    for name in ('report_v1', 'final_v1'):
        shutil.copytree(WORK / name, OUT / name)
    (OUT / 'refine_v1').mkdir()
    for path in sorted((WORK / 'refine_v1').glob('grid*.csv')):
        shutil.copy(path, OUT / 'refine_v1' / path.name)
    shutil.copy(WORK / 'data_v1/audit.json', OUT / 'data/audit.json')
    for lang in LANGS:
        pool = pd.read_parquet(WORK / f'data_v1/{lang}_pool.parquet')
        test = pd.read_parquet(WORK / f'data_v1/{lang}_test.parquet')
        both = pool.groupby('project').bug_label.nunique()
        used = pool[pool.frozen_development | pool.project.isin(set(both[both.eq(2)].index))]
        columns = [c for c in pool.columns if c != 'faulty_code']
        used[columns].to_parquet(OUT / f'data/{lang}_pool_used.parquet', index=False)
        # The full pool is kept only as the membership needed to re-check
        # disjointness; its commit and code hashes stay in the used-rows file.
        pool[['row_id', 'project', 'event', 'bug_label', 'frozen_development']].to_parquet(
            OUT / f'data/{lang}_pool_membership.parquet', index=False)
        test[[c for c in test.columns if c != 'faulty_code']].to_parquet(
            OUT / f'data/{lang}_test.parquet', index=False)
        # Vectors are archived for the rows of the primary (balanced) pool and
        # the evaluation partition. The design-matched pool's extra vectors are
        # regenerated deterministically by code/embed.py under the same receipt.
        keep = set(pool.loc[pool.frozen_development, 'row_id']) | set(test.row_id)
        store = np.load(WORK / f'embed_v1/embeddings_{lang}.npz', allow_pickle=False)
        mask = np.asarray([r in keep for r in store['row_id'].tolist()])
        np.savez_compressed(OUT / f'embeddings/embeddings_{lang}.npz',
                            row_id=store['row_id'][mask], vectors=store['vectors'][mask])
        code = pd.read_parquet(WORK / f'embed_v1/code_{lang}.parquet')
        code[code.row_id.isin(set(used.row_id) | set(test.row_id))].drop(
            columns=['code']).to_parquet(
            OUT / f'embeddings/code_status_{lang}.parquet', index=False)
    shutil.copy(WORK / 'embed_v1/receipt.json', OUT / 'embeddings/receipt.json')
    manifest = {str(p.relative_to(OUT)): {'sha256': digest(p), 'bytes': p.stat().st_size}
                for p in sorted(OUT.rglob('*')) if p.is_file()}
    with (OUT / 'manifest.json').open('w') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')
    archive = WORK / 'archive_v1.tar.gz'
    if archive.exists():
        archive.unlink()
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(OUT, arcname='rq4_project_represented')
    print('MEMBERS', len(manifest), 'ARCHIVE', archive.stat().st_size // (1 << 20), 'MiB')


if __name__ == '__main__':
    main()
