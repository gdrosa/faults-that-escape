"""Skip, with the reason, the tests that read files this release does not contain.

The prediction cohorts (represented_projects/data_v1) and the complete 400-record
validation sample of Chapter 4 contain records of the restricted non-residual
pools (Zenodo 10.5281/zenodo.21771968), which are available on request. One
Chapter 3 test hashes the source papers and archives listed in the analysis
protocol, which are not redistributed. The tests run unchanged once those files
are restored at the paths the code reads.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
POOLS = "withheld with the restricted pools"
NEEDS = {  # test file: (input, tests that read it or every test if empty, why it is absent)
    "chapter5_characterization_prediction/represented_projects/code/test_project_represented.py": (
        ROOT / "chapter5_characterization_prediction/represented_projects/data_v1", {
            "Cohorts", "test_embedding_fill_is_reused_for_the_second_frame",
            "test_embedding_lookup_fills_missing_rows_with_the_training_mean",
            "test_no_view_exposes_a_provenance_channel", "test_numeric_view_has_no_label_or_identifier_column",
            "test_cross_validation_never_shares_an_event"}, POOLS),
    "chapter4_fault_categorization/validation/human_audit_metrics/test_analyze.py": (
        ROOT / "residual-taxonomy-labeling/consensus_remediation/validation_sample_400.jsonl", set(), POOLS),
    "chapter4_fault_categorization/validation/human_audit_metrics/test_report_exact.py": (
        ROOT / "residual-taxonomy-labeling/consensus_remediation/validation_sample_400.jsonl", set(), POOLS),
    "chapter3_dataset/builder/tests/test_full_population_analysis.py": (
        ROOT / "mypapers", {"test_complete_hashed_assembly_is_the_only_gate_that_opens_inputs"},
        "the source papers and archives that the analysis protocol hashes are not redistributed"),
}


def pytest_collection_modifyitems(items):
    for item in items:
        need = NEEDS.get(item.path.relative_to(ROOT).as_posix())
        if need and not need[0].exists() and (not need[1] or need[1] & set(item.nodeid.split("::"))):
            item.add_marker(pytest.mark.skip(reason=f"needs {need[0].name}: {need[2]}"))
