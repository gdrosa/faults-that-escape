"""Invariant and implementation tests for the project-represented experiment."""
import sys, unittest
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WORK = HERE.parent
DATA = WORK / 'data_v1'
LANGS = ('cpp', 'java', 'python')

import prepare  # noqa: E402
from model import design_weights, numeric_frame  # noqa: E402
from refine import path_frame  # noqa: E402
import final as F  # noqa: E402


class Components(unittest.TestCase):
    def test_shared_commit_joins_rows(self):
        frame = pd.DataFrame({'fixing_commit_sha': ['a' * 40, 'a' * 40, 'b' * 40],
                              'faulty_code_sha256': ['h1', 'h2', 'h3']})
        key = prepare.components(frame)
        first = key('a' * 40, 'h1')
        self.assertEqual(first, key('a' * 40, 'h2'))
        self.assertNotEqual(first, key('b' * 40, 'h3'))

    def test_shared_code_hash_joins_commits(self):
        frame = pd.DataFrame({'fixing_commit_sha': ['a' * 40, 'b' * 40, 'c' * 40],
                              'faulty_code_sha256': ['h1', 'h1', 'h9']})
        key = prepare.components(frame)
        self.assertEqual(key('a' * 40, 'h1'), key('b' * 40, 'h1'))
        self.assertNotEqual(key('a' * 40, 'h1'), key('c' * 40, 'h9'))

    def test_transitive_chain_joins_all(self):
        frame = pd.DataFrame({'fixing_commit_sha': ['a' * 40, 'a' * 40, 'b' * 40, 'b' * 40],
                              'faulty_code_sha256': ['h1', 'h2', 'h2', 'h3']})
        key = prepare.components(frame)
        keys = {key(s, h) for s, h in zip(frame.fixing_commit_sha, frame.faulty_code_sha256)}
        self.assertEqual(len(keys), 1)

    def test_missing_commit_falls_back_to_hash(self):
        frame = pd.DataFrame({'fixing_commit_sha': [None, ''], 'faulty_code_sha256': ['h1', 'h1']})
        key = prepare.components(frame)
        self.assertEqual(key(None, 'h1'), key('', 'h1'))
        self.assertTrue(key(None, 'h1').startswith('hash:'))


class Cohorts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {lang: (pd.read_parquet(DATA / f'{lang}_pool.parquet'),
                           pd.read_parquet(DATA / f'{lang}_test.parquet')) for lang in LANGS}

    def test_no_shared_event_component(self):
        for lang, (pool, test) in self.data.items():
            self.assertEqual(set(pool.event) & set(test.event), set(), lang)

    def test_no_shared_commit_or_code(self):
        for lang, (pool, test) in self.data.items():
            self.assertEqual(set(pool.fixing_commit_sha.dropna())
                             & set(test.fixing_commit_sha.dropna()), set(), lang)
            self.assertEqual(set(pool.faulty_code_sha256) & set(test.faulty_code_sha256),
                             set(), lang)

    def test_rows_are_unique_and_disjoint(self):
        for lang, (pool, test) in self.data.items():
            self.assertTrue(pool.row_id.is_unique, lang)
            self.assertTrue(test.row_id.is_unique, lang)
            self.assertEqual(set(pool.row_id) & set(test.row_id), set(), lang)

    def test_every_test_project_is_represented_in_training(self):
        for lang, (pool, test) in self.data.items():
            self.assertEqual(set(test.project) - set(pool.project), set(), lang)

    def test_test_partition_matches_published_cohort(self):
        reference = WORK.parent / 'rq4_improvement_20260906'
        for lang, (_, test) in self.data.items():
            frozen = pd.read_csv(reference / lang / 'source_membership.csv')
            expected = set(frozen.loc[frozen.partition.eq('test'), 'row_id'])
            self.assertEqual(set(test.row_id), expected, lang)

    def test_labels_are_binary_and_both_present(self):
        for lang, (pool, test) in self.data.items():
            self.assertEqual(set(test.bug_label.unique()), {0, 1}, lang)
            self.assertEqual(set(pool.bug_label.unique()), {0, 1}, lang)


class Weights(unittest.TestCase):
    def test_design_weight_equalises_classes_within_project(self):
        frame = pd.DataFrame({'project': ['a'] * 6 + ['b'] * 3,
                              'bug_label': [1, 0, 0, 0, 0, 0, 1, 1, 0]})
        weight = design_weights(frame)
        for project in ('a', 'b'):
            mask = frame.project.eq(project).to_numpy()
            positive = weight[mask & frame.bug_label.eq(1).to_numpy()].sum()
            negative = weight[mask & frame.bug_label.eq(0).to_numpy()].sum()
            self.assertAlmostEqual(positive, negative, places=9)

    def test_project_mass_is_the_balanced_design_size(self):
        frame = pd.DataFrame({'project': ['a'] * 6 + ['b'] * 3,
                              'bug_label': [1, 0, 0, 0, 0, 0, 1, 1, 0]})
        weight = design_weights(frame)
        self.assertAlmostEqual(weight[frame.project.eq('a').to_numpy()].sum(), 2.0)
        self.assertAlmostEqual(weight[frame.project.eq('b').to_numpy()].sum(), 2.0)

    def test_single_class_project_gets_zero_mass(self):
        frame = pd.DataFrame({'project': ['a', 'a', 'c'], 'bug_label': [1, 0, 0]})
        weight = design_weights(frame)
        self.assertEqual(weight[2], 0.0)


class Metrics(unittest.TestCase):
    def test_confusion_metrics_match_hand_computation(self):
        y = np.array([1, 1, 0, 0])
        score = np.array([0.9, 0.4, 0.6, 0.1])
        got = F.metrics(y, score)
        self.assertAlmostEqual(got['accuracy'], 0.5)
        self.assertAlmostEqual(got['recall'], 0.5)
        self.assertAlmostEqual(got['specificity'], 0.5)
        self.assertAlmostEqual(got['precision'], 0.5)
        self.assertAlmostEqual(got['f1'], 0.5)

    def test_weights_scale_the_confusion_matrix(self):
        y = np.array([1, 1, 0, 0])
        score = np.array([0.9, 0.4, 0.6, 0.1])
        plain = F.metrics(y, score)
        doubled = F.metrics(y, score, weights=np.full(4, 2.0))
        for key in ('accuracy', 'recall', 'specificity', 'f1'):
            self.assertAlmostEqual(plain[key], doubled[key])

    def test_objective_is_minimum_then_mean(self):
        record = {'accuracy': 0.8, 'recall': 0.6, 'f1': 0.7, 'specificity': 0.9}
        minimum, mean = F.objective(record)
        self.assertAlmostEqual(minimum, 0.6)
        self.assertAlmostEqual(mean, 0.75)

    def test_threshold_search_rejects_the_all_positive_rule(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 400)
        score = np.clip(0.5 + 0.25 * (y - 0.5) + rng.normal(0, 0.1, 400), 0, 1)
        threshold = F.weighted_threshold(y, score, np.ones(400))
        predicted = score >= threshold
        self.assertTrue(0 < predicted.sum() < len(y))


class Features(unittest.TestCase):
    def test_numeric_view_has_no_label_or_identifier_column(self):
        frame = pd.read_parquet(DATA / 'cpp_test.parquet').head(20)
        matrix = numeric_frame(frame)
        forbidden = {'bug_label', 'row_id', 'project', 'event', 'fixing_commit_sha',
                     'faulty_code_sha256', 'faulty_code', 'path', 'function_name'}
        self.assertEqual(set(matrix.columns) & forbidden, set())
        self.assertTrue(matrix.map(lambda v: isinstance(v, float)).all().all())

    def test_path_view_is_a_function_of_path_and_name_only(self):
        frame = pd.DataFrame({'path': ['a/test/b.c', 'a/src/b.c'], 'function_name': ['foo', 'bar'],
                              'bug_label': [1, 0]})
        first = path_frame(frame)
        flipped = frame.assign(bug_label=[0, 1])
        self.assertTrue(first.equals(path_frame(flipped)))
        self.assertEqual(first.path_has_test.tolist(), [1.0, 0.0])

    def test_embedding_lookup_fills_missing_rows_with_the_training_mean(self):
        frame = pd.read_parquet(DATA / 'cpp_test.parquet').head(10)[['row_id']]
        frame = pd.concat([frame, pd.DataFrame({'row_id': ['missing-row-id']})], ignore_index=True)
        (block,), fill = F.embeddings('cpp', [frame])
        self.assertNotIn('emb_available', block.columns)
        self.assertTrue(np.allclose(block.iloc[-1].to_numpy(), fill, atol=1e-6))

    def test_embedding_fill_is_reused_for_the_second_frame(self):
        first = pd.read_parquet(DATA / 'cpp_test.parquet').head(20)[['row_id']]
        second = pd.DataFrame({'row_id': ['missing-a', 'missing-b']})
        (_,), fill = F.embeddings('cpp', [first])
        (block,), again = F.embeddings('cpp', [second], fill=fill)
        self.assertTrue(np.allclose(fill, again))
        self.assertTrue(np.allclose(block.iloc[0].to_numpy(), fill, atol=1e-6))

    def test_no_view_exposes_a_provenance_channel(self):
        frame = pd.read_parquet(DATA / 'python_test.parquet').head(30)
        (embed,), _ = F.embeddings('python', [frame])
        blocks = F.blocks_for(frame, embed)
        forbidden = ('path', 'name_', 'source_corpus', 'emb_available')
        for view in F.VIEWS:
            columns = F.assemble(view, blocks).columns
            for column in columns:
                self.assertFalse(column.startswith(forbidden), (view, column))


class Splits(unittest.TestCase):
    def test_cross_validation_never_shares_an_event(self):
        from sklearn.model_selection import StratifiedGroupKFold
        pool = pd.read_parquet(DATA / 'java_pool.parquet', columns=['event', 'bug_label',
                                                                    'frozen_development'])
        train = pool[pool.frozen_development].reset_index(drop=True)
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=F.SEED)
        for fit, valid in splitter.split(train, train.bug_label, train.event):
            self.assertEqual(set(train.event.iloc[fit]) & set(train.event.iloc[valid]), set())


if __name__ == '__main__':
    unittest.main(verbosity=2)
