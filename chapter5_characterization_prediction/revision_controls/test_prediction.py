"""Small invariants tested before the scientific rerun."""
import unittest
import numpy as np
import pandas as pd
import run_prediction as experiment


class IsolationTests(unittest.TestCase):
    def test_embedding_fill_uses_fitting_rows_only(self):
        fit = np.array([[1., 3.], [3., 1.], [0., 0.]])
        held = np.array([[100., 100.], [0., 0.]])
        (filled_fit, filled_held), fill = experiment.fill_embeddings(fit, held)
        np.testing.assert_array_equal(fill, [2., 2.])
        np.testing.assert_array_equal(filled_fit.iloc[2], [2., 2.])
        np.testing.assert_array_equal(filled_held.iloc[1], [2., 2.])
        np.testing.assert_array_equal(held[1], [0., 0.])

    def test_overlap_fails_closed(self):
        left = pd.DataFrame({"row_id": ["a"], "event": ["e"], "faulty_code_sha256": ["h"]})
        right = pd.DataFrame({"row_id": ["b"], "event": ["e"], "faulty_code_sha256": ["j"]})
        with self.assertRaises(ValueError):
            experiment.assert_disjoint(left, right)

    def test_numeric_view_does_not_mutate_archived_entropy(self):
        frame = pd.DataFrame({"entropy_p90": [99.]})
        result = experiment.numeric(frame, np.array([2.]))
        self.assertEqual(result.entropy_p90.iloc[0], 2.)
        self.assertEqual(frame.entropy_p90.iloc[0], 99.)
        self.assertEqual(len(result.columns), 48)
        self.assertEqual(len(experiment.assemble("metrics_noentropy", result, None).columns), 47)

    def test_selector_never_uses_test_scores(self):
        rows = [{"view": "a", "model": "a", "cv_min4": .8, "cv_mean4": .8, "test_accuracy": .1},
                {"view": "b", "model": "b", "cv_min4": .7, "cv_mean4": .9, "test_accuracy": .99}]
        self.assertEqual(experiment.choose(rows)["view"], "a")


if __name__ == "__main__":
    unittest.main()
