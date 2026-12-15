import unittest

from expand_release_evidence import versioned, vulnerable_matches
from refine_primary_versions import version_statements
from recover_patch_sources import touched_method


class ReleaseEvidenceTests(unittest.TestCase):
    def test_product_only_cpe_does_not_confirm_a_release(self):
        for version in ('*', '-', 'unknown', 'n/a'):
            match = {'criteria': f'cpe:2.3:a:vendor:product:{version}:*:*:*:*:*:*:*'}
            self.assertFalse(versioned(match))

    def test_concrete_version_or_bound_confirms_version_evidence(self):
        self.assertTrue(versioned({'criteria': 'cpe:2.3:a:vendor:product:1.2.3:*:*:*:*:*:*:*'}))
        self.assertTrue(versioned({'criteria': 'cpe:2.3:a:vendor:product:*:*:*:*:*:*:*:*',
                                   'versionEndExcluding': '1.2.4'}))

    def test_placeholder_bound_is_not_version_evidence(self):
        self.assertFalse(versioned({'criteria': 'cpe:2.3:a:vendor:product:*:*:*:*:*:*:*:*',
                                    'versionEndExcluding': 'unknown'}))

    def test_escaped_cpe_colon_does_not_shift_version(self):
        self.assertTrue(versioned({'criteria': r'cpe:2.3:a:vendor:product\:name:2.0:*:*:*:*:*:*:*'}))
        self.assertFalse(versioned({'criteria': r'cpe:2.3:a:vendor:product\:name:*:*:*:*:*:*:*:*'}))

    def test_nonvulnerable_and_negated_branches_are_excluded(self):
        vulnerable = {'vulnerable': True, 'criteria': 'cpe:2.3:a:vendor:product:1.0:*:*:*:*:*:*:*'}
        environment = dict(vulnerable, vulnerable=False)
        self.assertEqual(vulnerable_matches([{'nodes': [{'cpeMatch': [vulnerable, environment]}]}]), [vulnerable])
        self.assertEqual(vulnerable_matches([{'negate': True, 'nodes': [{'cpeMatch': [vulnerable]}]}]), [])
        self.assertEqual(vulnerable_matches([{'nodes': [{'negate': True, 'cpeMatch': [vulnerable]}]}]), [])

    def test_cna_placeholder_or_nonaffected_version_is_excluded(self):
        record = {'cveMetadata': {'state': 'PUBLISHED'}, 'containers': {'cna': {'affected': [
            {'product': 'Example', 'versions': [{'version': 'n/a', 'status': 'affected'},
                                                {'version': '1.0', 'status': 'unaffected'}]}]}}}
        self.assertEqual(version_statements(record), [])

    def test_cna_range_and_concrete_version_admit_evidence(self):
        record = {'cveMetadata': {'state': 'PUBLISHED'}, 'containers': {'cna': {'affected': [
            {'product': 'Example', 'versions': [{'version': '*', 'lessThan': '2.1.0', 'status': 'affected'}]}]}}}
        self.assertEqual(len(version_statements(record)), 1)
        record['cveMetadata']['state'] = 'REJECTED'
        self.assertEqual(version_statements(record), [])

    def test_insertions_between_methods_do_not_select_adjacent_methods(self):
        self.assertFalse(touched_method(3, 8, [('insert', 2, 2, 2, 3)]))
        self.assertFalse(touched_method(3, 8, [('insert', 8, 8, 8, 9)]))
        self.assertTrue(touched_method(3, 8, [('insert', 5, 5, 5, 6)]))

    def test_replacements_select_only_overlapping_before_method(self):
        opcodes = [('replace', 4, 6, 4, 7)]
        self.assertTrue(touched_method(3, 8, opcodes))
        self.assertFalse(touched_method(9, 12, opcodes))


if __name__ == '__main__':
    unittest.main()
