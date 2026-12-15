import json
import unittest

import analyze
import report_exact


class ExactReportTests(unittest.TestCase):
    def setUp(self):
        self.result = report_exact.calculate()
        self.rows = {r["language"]: r for r in self.result["by_language_and_route"]}

    def test_symmetric_language_route_counts(self):
        expected = {
            "C/C++": ((97, 119), (97, 119), (None, 0)),
            "Java": ((122, 146), (122, 146), (None, 0)),
            "Python": ((123, 135), (49, 61), (74, 74)),
        }
        self.assertEqual(set(self.rows), set(expected))
        for language, metrics in expected.items():
            for key, counts in zip(("all", "text", "mapping"), metrics):
                metric = self.rows[language][key]
                self.assertEqual((metric["matches"], metric["n"]), counts)

    def test_percentages_are_rounded_exact_fractions(self):
        self.assertEqual(self.rows["C/C++"]["text"]["percent"], "81.51")
        self.assertEqual(self.rows["Java"]["text"]["percent"], "83.56")
        self.assertEqual(self.rows["Python"]["text"]["fraction"], "49/61")
        self.assertEqual(self.rows["Python"]["text"]["percent"], "80.33")

    def test_not_applicable_is_not_zero_agreement(self):
        for language in ("C/C++", "Java"):
            metric = self.rows[language]["mapping"]
            self.assertEqual(metric["status"], "not_applicable")
            self.assertIsNone(metric["percent"])
            self.assertIsNone(metric["fraction"])

    def test_missing_class_matches_are_not_guessed(self):
        cells = self.result["by_assigned_lifecycle"]
        self.assertEqual(len(cells), 6)
        for row in cells:
            if row["language"] != "Python":
                self.assertIsNone(row["matches"])
                self.assertIsNone(row["percent"])
                self.assertEqual(row["status"], "human_match_count_unavailable")
        self.assertEqual([(r["matches"], r["n"]) for r in cells if r["language"] == "Python"],
                         [(74, 74), (49, 61)])

    def test_only_original_reference_is_used(self):
        self.assertFalse(self.result["historical_results_changed"])
        self.assertFalse(self.result["agent_decisions_used"])
        self.assertFalse(self.result["human_labels_imputed"])
        self.assertNotIn("agreement_bounds", json.dumps(self.result))
        self.assertNotIn("wilson", json.dumps(self.result))

    def test_saved_exact_report_recomputes(self):
        saved = json.loads((analyze.ROOT / "exact_results.json").read_text())
        self.assertEqual(saved, self.result)

    def test_manuscript_table_matches_report(self):
        source = (analyze.WORKSPACE / "overleaf/mainmatter/3/tables/fault_type_audit_routes.tex").read_text()
        for language, row in self.rows.items():
            cells = []
            for key in ("all", "text", "mapping"):
                metric = row[key]
                if metric["status"] == "not_applicable":
                    cells.append("N/A")
                else:
                    cells.append(f"{metric['matches']}/{metric['n']} ({metric['percent']}\\%)")
            self.assertIn(language + " & " + " & ".join(cells), source)


if __name__ == "__main__":
    unittest.main()
