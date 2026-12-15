"""Exact tests of class weighting, constant baselines and sampling boundaries."""
import unittest

import numpy as np
import pandas as pd

import run_ablation as ablation


class ClassWeightTests(unittest.TestCase):
    def test_each_class_has_half_total_mass(self):
        y = np.array([0] * 97 + [1] * 3)
        weights = ablation.inverse_class_weights(y)
        self.assertAlmostEqual(float(weights[y == 0].sum()), 50)
        self.assertAlmostEqual(float(weights[y == 1].sum()), 50)
        self.assertAlmostEqual(float(weights.sum()), 100)

    def test_high_majority_accuracy_does_not_become_balanced_performance(self):
        y = np.array([0] * 97 + [1] * 3)
        record = ablation.evaluate(y, np.zeros(len(y)))
        self.assertAlmostEqual(record["ordinary"]["accuracy"], 0.97)
        self.assertAlmostEqual(record["class_balanced"]["accuracy"], 0.5)
        self.assertEqual(record["ordinary"]["recall"], 0)
        self.assertEqual(record["class_balanced"]["f1"], 0)

    def test_positive_constant_balanced_f1_is_two_thirds(self):
        y = np.array([0] * 97 + [1] * 3)
        record = ablation.evaluate(y, np.ones(len(y)))
        self.assertAlmostEqual(record["class_balanced"]["f1"], 2 / 3)
        self.assertEqual(record["ordinary"]["specificity"], 0)

    def test_balanced_scores_ignore_repeated_majority_observations(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.2, 0.9, 0.7, 0.3])
        duplicated_y = np.concatenate([np.repeat(y[:2], 9), y[2:]])
        duplicated_p = np.concatenate([np.repeat(p[:2], 9), p[2:]])
        a = ablation.evaluate(y, p)["class_balanced"]
        b = ablation.evaluate(duplicated_y, duplicated_p)["class_balanced"]
        for key in ("accuracy", "precision", "f1", "recall", "specificity", "roc_auc"):
            self.assertAlmostEqual(a[key], b[key])

    def test_one_class_is_rejected(self):
        with self.assertRaises(ValueError):
            ablation.inverse_class_weights([0, 0])

    def test_invalid_probability_is_rejected(self):
        with self.assertRaises(ValueError):
            ablation.evaluate([0, 1], [0.2, np.nan])
        with self.assertRaises(ValueError):
            ablation.evaluate([0, 1], [0.2, 2])


class SamplingTests(unittest.TestCase):
    def test_sampling_is_balanced_per_project_and_reproducible(self):
        frame = pd.DataFrame({"row_id": [str(i) for i in range(10)],
                              "project": ["a"] * 5 + ["b"] * 3 + ["c"] * 2,
                              "bug_label": [0, 0, 0, 1, 1, 0, 0, 1, 0, 0]})
        sampled = ablation.balanced_sample(frame)
        pd.testing.assert_frame_equal(sampled, ablation.balanced_sample(frame))
        self.assertEqual(set(sampled.project), {"a", "b"})
        for _, group in sampled.groupby("project"):
            self.assertEqual(int(group.bug_label.eq(0).sum()), int(group.bug_label.eq(1).sum()))
        self.assertTrue(set(sampled.row_id) <= set(frame.row_id))

    def test_component_overlap_is_rejected_even_with_distinct_rows(self):
        fit = pd.DataFrame({"row_id": ["a"], "event": ["same-fix"], "faulty_code_sha256": ["one"]})
        test = pd.DataFrame({"row_id": ["b"], "event": ["same-fix"], "faulty_code_sha256": ["two"]})
        with self.assertRaises(ValueError):
            ablation.overlap(fit, test)

    def test_numeric_view_has_no_target_or_entropy(self):
        frame = pd.DataFrame({"bug_label": [0, 1], "entropy_p90": [9, 10], "project": ["a", "b"]})
        numbers = ablation.product_frame(frame)
        self.assertEqual(numbers.shape[1], 19)
        self.assertFalse({"bug_label", "project", "entropy_p90"} & set(numbers.columns))
        self.assertFalse(any(c.startswith("process_") for c in numbers))

    def test_absent_body_hash_does_not_link_unrelated_rows(self):
        # The cohort rejects unrecovered bodies; the overlap guard must also
        # catch any accidentally shared recovered identity.
        fit = pd.DataFrame({"row_id": ["a"], "event": ["one"], "faulty_code_sha256": ["recovered"]})
        test = pd.DataFrame({"row_id": ["b"], "event": ["two"], "faulty_code_sha256": ["recovered"]})
        with self.assertRaises(ValueError):
            ablation.overlap(fit, test)


if __name__ == "__main__":
    unittest.main()
