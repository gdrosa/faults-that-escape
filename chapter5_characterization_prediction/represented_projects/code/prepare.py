"""Project-represented, commit-disjoint RQ4 cohorts.

Training and evaluation rows may come from the same projects; they never share a
fixing-commit event component nor byte-identical faulty code.  The evaluation
cohort is the frozen per-project-balanced test partition of
rq4_improvement_20260906, so every number is directly comparable with the
already published in-distribution table.
"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

SEED = 20260910
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REPRO = WORK.parent
CHAR = REPRO.parent
CORPUS = Path('/home/giuseppe/tesi-process-metrics-distributed')
REF = REPRO / 'rq4_improvement_20260906'
OUT = WORK / 'data_v1'
LANGS = ('cpp', 'java', 'python')
SHA = re.compile('[0-9a-fA-F]{40}')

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
NUMERIC = PRODUCT + PROCESS + AGE + EXTRA


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as s:
        for block in iter(lambda: s.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def benchmarks():
    return {'cpp': CHAR / 'ood_benchmarks/manybugs_extracted_v3.jsonl',
            'java': CHAR / 'ood_benchmarks/defects4j_extracted_v3.jsonl',
            'python': CHAR / 'python_rep_package/rep_package/dataset/BugsInPy_classified.jsonl'}


class Union:
    def __init__(self):
        self.parent = {}

    def root(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, a, b):
        ra, rb = self.root(a), self.root(b)
        if ra != rb:
            self.parent[rb] = ra


def components(frame):
    """Connected components over the bipartite commit / faulty-code-hash graph."""
    union = Union()
    for sha, code in zip(frame.fixing_commit_sha.fillna('').astype(str),
                         frame.faulty_code_sha256.fillna('').astype(str)):
        node = 'hash:' + code if code else None
        commit = 'commit:' + sha.lower() if SHA.fullmatch(sha) else None
        if node and commit:
            union.join(commit, node)
        elif node:
            union.root(node)
        elif commit:
            union.root(commit)
    def key(sha, code):
        sha, code = str(sha or ''), str(code or '')
        if SHA.fullmatch(sha):
            return union.root('commit:' + sha.lower())
        if code:
            return union.root('hash:' + code)
        return 'unlinked'
    return key


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fullpath = REPRO / 'fullpop_characterization_analysis/fullpop_cohort.parquet'
    ledgerpath = CORPUS / 'data/interim/source_record_ledger.parquet'
    full = pd.read_parquet(fullpath)
    ledger = pd.read_parquet(ledgerpath, columns=[
        'row_id', 'language', 'source_corpus', 'repo_slug', 'project', 'fixing_commit_sha',
        'faulty_code_sha256', 'faulty_code', 'function_name', 'path'])
    assert ledger.row_id.is_unique
    audit = {'seed': SEED, 'inputs': {str(fullpath): digest(fullpath), str(ledgerpath): digest(ledgerpath)},
             'languages': {}}
    for lang in LANGS:
        target = benchmarks()[lang]
        with Path(target).open() as stream:
            bench = pd.DataFrame([json.loads(line) for line in stream if line.strip()])
        commit_column = 'commit' if lang == 'python' else 'fixed_commit'
        target_commits = {str(s).lower() for s in bench[commit_column].dropna()}
        book = ledger[ledger.language.eq(lang)].copy()
        book['sha_lower'] = book.fixing_commit_sha.fillna('').astype(str).str.lower()
        key = components(book)
        book['event'] = [key(s, h) for s, h in zip(book.fixing_commit_sha, book.faulty_code_sha256)]

        # rows whose event component touches an external-benchmark commit
        touched = book.loc[book.sha_lower.isin(target_commits), 'event'].unique()
        if lang == 'python':
            touched = np.union1d(touched, book.loc[
                book.source_corpus.eq('python_bugsinpy_external'), 'event'].unique())
        external_events = set(touched)

        rows = full[full.language.eq(lang)].drop(columns=['repo_slug']).merge(
            book[['row_id', 'source_corpus', 'repo_slug', 'project', 'fixing_commit_sha',
                  'faulty_code_sha256', 'faulty_code', 'function_name', 'path', 'event']],
            on='row_id', how='left', validate='one_to_one')
        assert rows.faulty_code_sha256.notna().all(), lang
        rows['project'] = rows.repo_slug
        rows['bug_label'] = rows.label.astype(int)

        frozen = pd.read_csv(REF / lang / 'source_membership.csv')
        test_ids = set(frozen.loc[frozen.partition.eq('test'), 'row_id'])
        dev_ids = set(frozen.loc[frozen.partition.eq('development'), 'row_id'])
        assert test_ids <= set(rows.row_id), lang
        test_events = set(rows.loc[rows.row_id.isin(test_ids), 'event'])
        test = rows[rows.row_id.isin(test_ids)].copy()

        blocked = rows.event.isin(test_events) | rows.event.isin(external_events)
        pool = rows[~blocked & ~rows.row_id.isin(test_ids)].copy()
        assert not (set(pool.event) & test_events)
        assert not set(pool.faulty_code_sha256) & set(test.faulty_code_sha256)
        pool['frozen_development'] = pool.row_id.isin(dev_ids)
        shared = sorted(set(test.project) & set(pool.project))
        columns = ['row_id', 'project', 'source_corpus', 'fixing_commit_sha', 'faulty_code_sha256',
                   'function_name', 'path', 'event', 'bug_label', 'faulty_code'] + NUMERIC
        test[columns + []].to_parquet(OUT / f'{lang}_test.parquet', index=False)
        pool[columns + ['frozen_development']].to_parquet(OUT / f'{lang}_pool.parquet', index=False)
        audit['inputs'][str(target)] = digest(target)
        audit['languages'][lang] = {
            'full_population': int(len(rows)),
            'test_rows': int(len(test)), 'test_positive': int(test.bug_label.sum()),
            'test_projects': int(test.project.nunique()), 'test_events': int(test.event.nunique()),
            'frozen_development_rows': int(pool.frozen_development.sum()),
            'pool_rows': int(len(pool)), 'pool_positive': int(pool.bug_label.sum()),
            'pool_projects': int(pool.project.nunique()), 'pool_events': int(pool.event.nunique()),
            'blocked_test_connected': int((rows.event.isin(test_events) & ~rows.row_id.isin(test_ids)).sum()),
            'blocked_external_connected': int(rows.event.isin(external_events).sum()),
            'test_projects_represented_in_pool': len(shared),
            'test_rows_in_represented_projects': int(test.project.isin(shared).sum()),
            'pool_rows_in_test_projects': int(pool.project.isin(shared).sum()),
            'shared_commits_train_test': int(len(set(pool.fixing_commit_sha.dropna())
                                               & set(test.fixing_commit_sha.dropna()))),
            'shared_code_hashes': int(len(set(pool.faulty_code_sha256) & set(test.faulty_code_sha256))),
            'code_available_pool': float(pool.faulty_code.fillna('').str.len().gt(0).mean()),
            'code_available_test': float(test.faulty_code.fillna('').str.len().gt(0).mean()),
        }
        print('PREPARED', lang, json.dumps(audit['languages'][lang]), flush=True)
    with (OUT / 'audit.json').open('w') as stream:
        json.dump(audit, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
