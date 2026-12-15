import json
import unittest

import analyze


class DerivationTests(unittest.TestCase):
    def setUp(self):
        self.result = analyze.calculate()

    def test_exact_python_subtraction(self):
        row = self.result["exactly_derived"]["python_non_residual_text"]
        self.assertEqual((row["matches"], row["n"]), (49, 61))
        self.assertAlmostEqual(row["agreement"], 49/61)

    def test_original_micro_f1_is_not_new_performance(self):
        self.assertEqual(self.result["exactly_derived"]["full_routing_micro_f1"]["value"], .855)
        self.assertFalse(self.result["historical_results_changed"])

    def test_pooled_human_bounds(self):
        bounds = self.result["partial_identification_bounds_not_confidence_intervals"]
        self.assertEqual((bounds["pooled:residual"]["matches_min"], bounds["pooled:residual"]["matches_max"],
                          bounds["pooled:residual"]["n"]), (150, 196, 196))
        self.assertEqual((bounds["pooled:non_residual"]["matches_min"], bounds["pooled:non_residual"]["matches_max"],
                          bounds["pooled:non_residual"]["n"]), (146, 192, 204))

    def test_same_human_summaries_allow_different_class_results(self):
        self.assertEqual(self.result["number_of_feasible_class_error_allocations"], 575)
        witnesses = self.result["nonidentifiability_witnesses_hypothetical_not_observed"]
        self.assertNotEqual(witnesses[0], witnesses[1])
        for allocation in witnesses:
            self.assertEqual(sum(allocation.values()), 342)
            self.assertEqual(allocation["cpp:residual"] + allocation["cpp:non_residual"], 97)
            self.assertEqual(allocation["java:residual"] + allocation["java:non_residual"], 122)
            self.assertEqual(allocation["python:residual"], 74)
            self.assertEqual(allocation["python:non_residual"], 49)

    def test_saved_results_recompute(self):
        saved = json.loads((analyze.ROOT / "results.json").read_text())
        # The manuscript can gain a derived-results table without changing the
        # human summary or frozen sample. Preserve the original source hashes
        # in the archived output while checking all analytical results again.
        for path, digest in saved["inputs_sha256"].items():
            if not path.startswith("overleaf/"):
                self.assertEqual(digest, self.result["inputs_sha256"][path])
        saved_without_hashes = {k: v for k, v in saved.items() if k != "inputs_sha256"}
        current_without_hashes = {k: v for k, v in self.result.items() if k != "inputs_sha256"}
        self.assertEqual(saved_without_hashes, current_without_hashes)


if __name__ == "__main__":
    unittest.main()
