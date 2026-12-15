from __future__ import annotations

import json
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
import pandas as pd


EXPERIMENT = Path(__file__).resolve().parents[1]
SCRIPTS = EXPERIMENT / "scripts"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(SCRIPTS))

import custom_static_metrics as metrics_engine  # noqa: E402
import validate_static_metric_shards as static_validator  # noqa: E402
from custom_static_metrics import (  # noqa: E402
    CLASS_METRICS,
    FILE_METRICS,
    FUNCTION_METRICS,
    PROJECT_CLASS_METRICS,
    PROJECT_FUNCTION_METRICS,
    extract_record,
    extraction_request_id,
    half_up_log10,
    java_artifact_whitespace_canonical,
    source_input_control_audit,
    ts_immediate_class_bases,
    walk_ts,
    validate_contract,
)


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def request(language: str, fixture: str, function: str, class_name: str = "") -> dict:
    return {
        "row_id": f"{language}-{class_name}-{function}",
        "language": language,
        "source_scope": "full_file",
        "source_text": fixture_text(fixture),
        "function_name": function,
        "class_name": class_name,
    }


def test_contract_is_exhaustive() -> None:
    contract = validate_contract()
    expected = {
        metric["id"] for metric in contract["metrics"]
        if metric.get("level") in {"function", "file", "class"}
        and metric.get("family") != "statistical"
    }
    assert expected == FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS


def test_python_exact_class_match_and_metrics() -> None:
    result = extract_record(request(
        "python", "source_metrics_sample.py", "compute", "Child",
    ))
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_qualified_name"] == "Child.compute"
    assert result["matched_enclosing_class_qualified_name"] == "Child"
    assert result["product_cyclomatic"] == 4
    assert result["product_countpath"] == 5
    assert result["product_countexit"] == 1
    assert result["product_countearlyexit"] == 0
    assert result["product_pymagicnumbers"] == 2
    assert result["product_countlinecommentwithbefore"] == 1
    assert result["product_countlinecodedecl"] == 1
    assert result["file_maxnesting"] == 2
    assert result["class_countdeclmethod"] == 2
    assert result["class_countdeclinstancevariable"] == 1
    assert result["class_countclassbase"] == 1
    assert result["file_cyclomatic"] == 6  # __init__, method, and free function
    assert result["file_countpath"] == 7
    assert result["product_fan_in"] is None
    assert result["metric_status_map"]["product_fan_in"] == "project_index_required"
    assert result["product_componentreuse"] is None
    assert result["metric_status_map"]["product_componentreuse"] == "project_index_required"
    assert set(result["metric_status_map"]) == FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS
    source = fixture_text("source_metrics_sample.py").encode("utf-8")
    assert result["source_size_bytes"] == len(source)
    assert result["matched_entity_start_line"] <= result["matched_entity_end_line"]
    start, end = result["matched_entity_start_byte"], result["matched_entity_end_byte"]
    assert hashlib.sha256(source[start:end]).hexdigest() == result["matched_entity_source_sha256"]


@pytest.mark.parametrize(
    ("language", "fixture", "class_name", "qualified"),
    [
        ("java", "SourceMetricsSample.java", "Worker", "fixtures.Worker.score"),
        ("cpp", "source_metrics_sample.cpp", "Worker", "fixtures.Worker.score"),
    ],
)
def test_tree_sitter_exact_class_match(language: str, fixture: str, class_name: str, qualified: str) -> None:
    result = extract_record(request(language, fixture, "score", class_name))
    assert result["parser_status"] == "ok"
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_qualified_name"] == qualified
    assert result["product_cyclomatic"] == 4
    assert result["product_countpath"] == 5
    assert result["product_countexit"] == 1
    assert result["product_countearlyexit"] == 0
    assert result["class_countdeclinstancevariable"] == 1
    assert result["class_countclassbase"] == 2 if language == "java" else 1
    assert result["class_countdeclmethod"] == 2 if language == "java" else 1
    for metric in ("class_countdeclmethodall", "class_maxinheritancetree", "class_countclassderived", "class_countclasscoupled"):
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "project_index_required"


def test_duplicate_simple_name_is_not_silently_selected() -> None:
    result = extract_record(request(
        "java", "SourceMetricsSample.java", "score",
    ))
    assert result["entity_match_status"] == "ambiguous_entity"
    for metric in (
        FUNCTION_METRICS
        - {"product_pymaxindent", "product_pymagicnumbers", "product_componentreuse"}
    ) | CLASS_METRICS:
        assert result[metric] is None
        expected = (
            "exact_full_source_class_binding_required"
            if metric in PROJECT_CLASS_METRICS else
            "exact_full_source_binding_required"
            if metric in PROJECT_FUNCTION_METRICS
            else "ambiguous_entity"
        )
        assert result["metric_status_map"][metric] == expected
    for metric in ("product_pymaxindent", "product_pymagicnumbers"):
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "not_applicable"
    assert result["product_componentreuse"] is None
    assert result["metric_status_map"]["product_componentreuse"] == "exact_full_source_binding_required"
    # A full file is still sufficient for file-level metrics.
    assert result["file_countline"] > 0
    assert result["metric_status_map"]["file_countline"] == "ok"


def test_exact_snippet_disambiguates_duplicate_name() -> None:
    source = fixture_text("SourceMetricsSample.java")
    snippet = """int score(int value) {
        for (int index = 0; index < value; index++) {
            if (index > 3 && total > 0) {
                total += index;
            }
        }
        return total;
    }"""
    result = extract_record({
        "row_id": "java-snippet-match", "language": "java",
        "source_scope": "full_file", "source_text": source,
        "function_name": "score", "faulty_code": snippet,
    })
    assert result["entity_match_status"] == "matched_exact"
    assert result["entity_match_evidence"].endswith("exact_normalized_tokens")
    assert result["matched_entity_qualified_name"] == "fixtures.Worker.score"


def test_java_artifact_signature_and_package_omission_match_exact_suffix() -> None:
    source = "package b; class J { void bar() { Helper.test(); } }"
    result = extract_record({
        "row_id": "java-artifact-callable-suffix", "language": "java",
        "source_scope": "full_file", "source_text": source,
        "function_name": "J.bar()", "class_name": "J",
        "faulty_code": "void bar() { Helper.test(); }",
    })
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_qualified_name"] == "b.J.bar"
    assert result["matched_enclosing_class_qualified_name"] == "b.J"
    assert "qualified_name_from_function_name" in result["entity_match_evidence"]


def test_cpp_artifact_signature_and_namespace_omission_match_exact_suffix() -> None:
    source = "namespace n { class A { public: int f(int x) { return x; } }; }"
    result = extract_record({
        "row_id": "cpp-artifact-callable-suffix", "language": "cpp",
        "source_scope": "full_file", "source_text": source,
        "function_name": "A::f(int)", "class_name": "A",
        "faulty_code": "int f(int x) { return x; }",
    })
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_qualified_name"] == "n.A.f"
    assert result["matched_enclosing_class_qualified_name"] == "n.A"


def test_component_suffix_never_guesses_outer_class_for_nested_method() -> None:
    source = (
        "package p; class Outer { class Inner { "
        "void run() { Helper.test(); } } }"
    )
    result = extract_record({
        "row_id": "java-nested-class-conflict", "language": "java",
        "source_scope": "full_file", "source_text": source,
        "function_name": "Outer.run()", "class_name": "Outer",
        "faulty_code": "void run() { Helper.test(); }",
    })
    assert result["entity_match_status"] == "entity_evidence_conflict"
    assert "conflicting_identifier_evidence" in result["entity_match_evidence"]
    assert result["matched_entity_source_sha256"] is None


def test_component_suffix_requires_a_dot_boundary() -> None:
    source = "package foobar; class J { void run() { Helper.test(); } }"
    result = extract_record({
        "row_id": "java-component-boundary-conflict", "language": "java",
        "source_scope": "full_file", "source_text": source,
        "function_name": "bar.J.run()", "class_name": "bar.J",
        "faulty_code": "void run() { Helper.test(); }",
    })
    assert result["entity_match_status"] == "entity_evidence_conflict"
    assert "conflicting_identifier_evidence" in result["entity_match_evidence"]


def test_java_artifact_whitespace_elision_recovers_unique_exact_source() -> None:
    source = '''package p;
class Box {
  public String render() {
    /* spacing in comments is not declaration evidence */
    return "a b/*literal*/";
  }
}
'''
    result = extract_record({
        "row_id": "java-whitespace-elision", "language": "java",
        "source_scope": "full_file", "source_text": source,
        "function_name": "Box.render()", "class_name": "Box",
        "faulty_code": 'publicStringrender(){return"a b/*literal*/";}',
    })
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_qualified_name"] == "p.Box.render"
    assert "exact_whitespace_elided_source" in result["entity_match_evidence"]


def test_java_artifact_whitespace_elision_preserves_literal_contents() -> None:
    source = (
        'class Box { public String render() { '
        'return "a b//literal"; } }'
    )
    result = extract_record({
        "row_id": "java-literal-whitespace-conflict", "language": "java",
        "source_scope": "full_file", "source_text": source,
        "function_name": "Box.render()", "class_name": "Box",
        "faulty_code": 'publicStringrender(){return"ab//literal";}',
    })
    assert result["entity_match_status"] == "matched_identifier_only_code_conflict"
    assert result["exact_entity_downstream_eligibility"] == "ineligible_identifier_only_code_conflict"
    assert result["matched_entity_source_sha256"] is None
    assert result["evidence_entity_source_sha256"]
    assert result["metric_status_map"]["product_cyclomatic"] == "ok_identifier_only_code_conflict"

    left, left_status = java_artifact_whitespace_canonical(
        'String x = "a b // not comment"; /* ignored */ return x;',
    )
    right, right_status = java_artifact_whitespace_canonical(
        'Stringx="a b // not comment";returnx;',
    )
    assert left_status == right_status
    assert left == right


def test_java_artifact_whitespace_elision_never_breaks_duplicate_ties() -> None:
    source = (
        'class A { public int same() { return 1; } } '
        'class B { public int same() { return 1; } }'
    )
    result = extract_record({
        "row_id": "java-whitespace-elision-duplicate", "language": "java",
        "source_scope": "full_file", "source_text": source,
        "function_name": "same",
        "faulty_code": "publicintsame(){return1;}",
    })
    assert result["entity_match_status"] == "ambiguous_entity"
    assert "exact_whitespace_elided_source" in result["entity_match_evidence"]
    assert "duplicate_exact_candidates" in result["entity_match_evidence"]


def test_java_artifact_whitespace_elision_rejects_nested_class_mismatch() -> None:
    source = (
        'package p; class Outer { class Inner { '
        'public void run() { Helper.test(); } } }'
    )
    result = extract_record({
        "row_id": "java-whitespace-nested-conflict", "language": "java",
        "source_scope": "full_file", "source_text": source,
        "function_name": "Outer.run()", "class_name": "Outer",
        "faulty_code": "publicvoidrun(){Helper.test();}",
    })
    assert result["entity_match_status"] == "entity_evidence_conflict"
    assert "exact_whitespace_elided_source" in result["entity_match_evidence"]
    assert "conflicting_identifier_evidence" in result["entity_match_evidence"]


def test_whitespace_elision_recovery_is_not_applied_to_cpp() -> None:
    result = extract_record({
        "row_id": "cpp-no-whitespace-recovery", "language": "cpp",
        "source_scope": "full_file",
        "source_text": "int spaced(int x) { return x; }",
        "function_name": "spaced",
        "faulty_code": "intspaced(intx){returnx;}",
    })
    assert result["entity_match_status"] == "entity_evidence_conflict"
    assert result["entity_match_evidence"] == "supplied_snippet_matches_no_candidate"


@pytest.mark.parametrize(
    ("language", "source", "snippet"),
    [
        (
            "python",
            "class A:\n    def same(self):\n        return 1\n\n"
            "class B:\n    def same(self):\n        return 1\n",
            "def same(self):\n    return 1\n",
        ),
        (
            "cpp",
            "class A { int same(){ return 1; } }; "
            "class B { int same(){ return 1; } };",
            "int same(){ return 1; }",
        ),
    ],
)
def test_identical_token_duplicate_candidates_are_explicitly_ambiguous(
    language: str, source: str, snippet: str,
) -> None:
    result = extract_record({
        "row_id": f"identical-token-duplicate-{language}",
        "language": language, "source_scope": "full_file",
        "source_text": source, "function_name": "same",
        "faulty_code": snippet,
    })
    assert result["parser_status"] == "ok"
    assert result["entity_match_status"] == "artifact_snippet_metrics_only"
    assert result["exact_entity_downstream_eligibility"] == "ineligible_artifact_snippet_function_only"
    assert result["product_cyclomatic"] == 1
    assert result["metric_status_map"]["product_cyclomatic"] == "ok_artifact_snippet"
    assert result["matched_entity_source_sha256"] is None
    assert result["artifact_snippet_entity_source_sha256"]
    assert result["diagnostics"]["strict_full_source_match_status"] == "ambiguous_entity"


def test_c_free_function_marks_class_metrics_not_applicable() -> None:
    result = extract_record(request("c", "source_metrics_sample.c", "classify"))
    assert result["entity_match_status"] == "matched_exact"
    assert result["product_cyclomatic"] == 2
    assert result["product_countpath"] == 2
    for metric in CLASS_METRICS:
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "not_applicable"
    assert result["metric_status_map"]["product_pymaxindent"] == "not_applicable"
    assert result["metric_status_map"]["product_componentreuse"] == "project_index_required"


def test_cpp_out_of_class_definition_resolves_declaring_class() -> None:
    source = """class Item {
    int state;
    static int shared;
    int read(int);
};

int Item::read(int fallback) {
    return state ? state : fallback;
}
"""
    result = extract_record({
        "row_id": "cpp-out-of-class", "language": "cpp",
        "source_scope": "full_file", "source_text": source,
        "function_name": "read", "class_name": "Item",
    })
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_qualified_name"] == "Item.read"
    assert result["class_countdeclmethod"] == 1
    assert result["class_countdeclinstancevariable"] == 1
    assert result["diagnostics"]["class_match_evidence"] == "class_qualified_name"


def test_entity_snippet_does_not_claim_file_or_class_coverage() -> None:
    result = extract_record({
        "row_id": "python-snippet", "language": "python",
        "function_name": "small", "faulty_code": "def small(x):\n    return x + 2\n",
    })
    assert result["source_scope"] == "entity_snippet"
    assert result["entity_match_status"] == "matched_exact"
    assert result["product_countline"] == 2
    for metric in FILE_METRICS:
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "source_scope_insufficient"
    for metric in CLASS_METRICS:
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "not_applicable"


def test_parse_failure_is_null_not_zero() -> None:
    result = extract_record({
        "row_id": "broken", "language": "python", "source_scope": "full_file",
        "source_text": "def broken(:\n  pass", "function_name": "broken",
    })
    assert result["parser_status"] == "parse_error"
    assert result["entity_match_status"] == "not_attempted_parse_error"
    for metric in (
        (FUNCTION_METRICS - PROJECT_FUNCTION_METRICS)
        | FILE_METRICS | (CLASS_METRICS - PROJECT_CLASS_METRICS)
    ):
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "parse_error"
    for metric in PROJECT_FUNCTION_METRICS:
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "exact_full_source_binding_required"
    for metric in PROJECT_CLASS_METRICS:
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "exact_full_source_class_binding_required"


def test_count_path_log_uses_base_ten_half_up() -> None:
    assert half_up_log10(1) == 0
    assert half_up_log10(31) == 1
    assert half_up_log10(32) == 2
    assert half_up_log10(1000) == 3


def test_cache_path_alias_is_full_file(tmp_path: Path) -> None:
    cache_path = tmp_path / "cached.c"
    cache_path.write_text(fixture_text("source_metrics_sample.c"), encoding="utf-8")
    result = extract_record({
        "row_id": "cached-c", "language": "c", "cache_path": str(cache_path),
        "function_name": "classify",
    })
    assert result["source_scope"] == "full_file"
    assert result["source_retrieval_status"] == "local_file:cache_path"
    assert result["source_input_locator"] == str(cache_path.resolve())
    assert result["file_countline"] > 0


def test_experiment_relative_cache_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    relative = Path("cache/source_files/c/fixture.src")
    cache_path = tmp_path / relative
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text(fixture_text("source_metrics_sample.c"), encoding="utf-8")
    monkeypatch.setattr(metrics_engine, "EXPERIMENT", tmp_path)
    result = extract_record({
        "row_id": "relative-cached-c", "language": "c",
        "cache_path": str(relative), "function_name": "classify",
    })
    assert result["source_scope"] == "full_file"
    assert result["source_input_locator"] == str(cache_path.resolve())
    assert result["entity_match_status"] == "matched_exact"


def test_fixed_side_accepts_experiment_relative_fixed_cache_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    relative = Path("cache/source_files/fixed/fixture.py")
    cache_path = tmp_path / relative
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text(fixture_text("source_metrics_sample.py"), encoding="utf-8")
    monkeypatch.setattr(metrics_engine, "EXPERIMENT", tmp_path)
    result = extract_record({
        "row_id": "relative-fixed-python", "language": "python",
        "fixed_cache_path": str(relative), "fixed_function_name": "compute",
        "fixed_class_name": "Child",
    }, "fixed")
    assert result["source_side"] == "fixed"
    assert result["source_scope"] == "full_file"
    assert result["source_retrieval_status"] == "local_file:fixed_cache_path"
    assert result["source_input_locator"] == str(cache_path.resolve())
    assert result["matched_entity_qualified_name"] == "Child.compute"


@pytest.mark.parametrize(
    ("language", "source", "faulty", "fixed", "expected_faulty", "expected_fixed"),
    [
        (
            "python",
            "class A:\n    def choose(self):\n        return 1\n\nclass B:\n    def choose(self):\n        return 2\n",
            "def choose(self):\n    return 1\n",
            "def choose(self):\n    return 2\n",
            "A.choose", "B.choose",
        ),
        (
            "java",
            "class A { int choose() { return 1; } } class B { int choose() { return 2; } }",
            "int choose() { return 1; }",
            "int choose() { return 2; }",
            "A.choose", "B.choose",
        ),
    ],
)
def test_fixed_side_uses_fixed_matching_evidence(
    language: str, source: str, faulty: str, fixed: str,
    expected_faulty: str, expected_fixed: str,
) -> None:
    row = {
        "row_id": f"fixed-side-{language}", "language": language,
        "faulty_file_source": source, "fixed_full_source": source,
        "faulty_code": faulty, "fixed_code": fixed, "function_name": "choose",
    }
    faulty_result = extract_record(row, "faulty")
    fixed_result = extract_record(row, "fixed")
    assert faulty_result["matched_entity_qualified_name"] == expected_faulty
    assert fixed_result["matched_entity_qualified_name"] == expected_fixed
    assert fixed_result["source_side"] == "fixed"
    source_bytes = source.encode("utf-8")
    start = fixed_result["matched_entity_start_byte"]
    end = fixed_result["matched_entity_end_byte"]
    matched_source = source_bytes[start:end]
    assert hashlib.sha256(matched_source).hexdigest() == fixed_result["matched_entity_source_sha256"]
    assert b"choose" in matched_source
    assert b"return 2" in matched_source


def test_candidate_resume_identity_preserves_canonical_row() -> None:
    first = {
        "row_id": "canonical", "source_request_id": "request-a",
        "candidate_rank": 1, "candidate_path": "a/file.py", "faulty_revision": "abc",
    }
    second = {**first, "source_request_id": "request-b", "candidate_rank": 2, "candidate_path": "b/file.py"}
    first_id = extraction_request_id(first, "faulty")
    second_id = extraction_request_id(second, "faulty")
    assert first_id != second_id
    assert extraction_request_id(first, "fixed") != first_id
    assert extraction_request_id({"row_id": "ordinary"}, "faulty") == "ordinary"
    fixed_first = {
        "row_id": "canonical", "fixed_source_request_id": "fixed-a",
        "fixed_candidate_rank": 1, "fixed_candidate_path": "fixed/a.py",
        "fixing_commit_sha": "fixed-commit-a",
    }
    fixed_second = {
        **fixed_first, "fixed_candidate_path": "fixed/b.py",
        "fixing_commit_sha": "fixed-commit-b",
    }
    assert extraction_request_id(fixed_first, "fixed") != extraction_request_id(fixed_second, "fixed")


def test_cli_does_not_skip_expanded_candidates_with_same_row_id(tmp_path: Path) -> None:
    source = fixture_text("source_metrics_sample.py")
    rows = []
    for rank in (1, 2):
        rows.append({
            "row_id": "shared-canonical", "source_request_id": f"candidate-{rank}",
            "candidate_rank": rank, "candidate_path": f"candidate-{rank}.py",
            "faulty_revision": "deadbeef", "language": "python",
            "source_scope": "full_file", "source_text": source,
            "function_name": "compute", "class_name": "Child",
        })
    input_path = tmp_path / "candidate_requests.jsonl"
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output_dir = tmp_path / "candidate_shards"
    subprocess.run([
        sys.executable, str(SCRIPTS / "custom_static_metrics.py"),
        "--input", str(input_path), "--output-dir", str(output_dir),
    ], check=True, capture_output=True, text=True)
    outputs = [json.loads(line) for path in output_dir.glob("part-*.jsonl") for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["row_id"] for row in outputs] == ["shared-canonical", "shared-canonical"]
    assert len({row["extraction_request_id"] for row in outputs}) == 2


def test_cli_shards_resume_and_provenance(tmp_path: Path) -> None:
    input_path = tmp_path / "requests.jsonl"
    rows = [
        request("python", "source_metrics_sample.py", "compute", "Child"),
        request("c", "source_metrics_sample.c", "classify"),
    ]
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output_dir = tmp_path / "shards"
    command = [
        sys.executable, str(SCRIPTS / "custom_static_metrics.py"),
        "--input", str(input_path), "--output-dir", str(output_dir),
        "--shard-size", "1",
    ]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    first_summary = json.loads(first.stdout)
    assert first_summary["rows_processed"] == 2
    assert len(list(output_dir.glob("part-*.jsonl"))) == 2
    manifest = json.loads(Path(first_summary["manifest"]).read_text(encoding="utf-8"))
    assert manifest["rows_internal_error"] == 0
    assert manifest["contracts"]
    assert manifest["implementation"]
    validation_report = tmp_path / "validation.json"
    validation = subprocess.run([
        sys.executable, str(SCRIPTS / "validate_static_metric_shards.py"),
        str(output_dir), "--report", str(validation_report),
        "--request-input", str(input_path), "--require-source-proof",
    ], check=True, capture_output=True, text=True)
    assert json.loads(validation.stdout)["valid"] is True
    assert json.loads(validation_report.read_text(encoding="utf-8"))["row_count"] == 2
    assert json.loads(validation_report.read_text(encoding="utf-8"))["source_proof_complete"] is True

    second = subprocess.run(command, check=True, capture_output=True, text=True)
    second_summary = json.loads(second.stdout)
    assert second_summary["rows_processed"] == 0
    assert second_summary["rows_skipped_completed"] == 2
    assert len(list(output_dir.glob("part-*.jsonl"))) == 2


@pytest.mark.parametrize(
    "raw",
    [
        b"// prefix\nint exact_bytes(int x) {\n return x;\n}\n",
        b"// prefix\r\nint exact_bytes(int x) {\r\n return x;\r\n}\r\n",
        b"// prefix\r\nint exact_bytes(int x) {\n return x;\r\n}",
        b"// invalid:\xff\r\nint exact_bytes(int x) {\r\n return x;\r\n}",
    ],
)
def test_cache_source_identity_and_entity_span_use_exact_raw_bytes(
    tmp_path: Path, raw: bytes,
) -> None:
    cache_path = tmp_path / "exact.c"
    cache_path.write_bytes(raw)
    result = extract_record({
        "row_id": "raw-c", "language": "c", "cache_path": str(cache_path),
        "function_name": "exact_bytes",
    })
    assert result["entity_match_status"] == "matched_exact"
    assert result["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["source_size_bytes"] == len(raw)
    start, end = result["matched_entity_start_byte"], result["matched_entity_end_byte"]
    entity = raw[start:end]
    assert entity.startswith(b"int exact_bytes")
    assert hashlib.sha256(entity).hexdigest() == result["matched_entity_source_sha256"]
    assert result["matched_entity_start_line"] == 2


def test_python_decorated_entity_has_one_raw_byte_and_metric_boundary(tmp_path: Path) -> None:
    raw = (
        "@outer(\"café\")\r\n@inner\r\nasync def décoré(x):\r\n"
        "\tif x:\r\n\t\treturn \"naïve\"\r\n\treturn x\r\n"
    ).encode("utf-8")
    cache_path = tmp_path / "decorated.py"
    cache_path.write_bytes(raw)
    result = extract_record({
        "row_id": "decorated", "language": "python",
        "cache_path": str(cache_path), "function_name": "décoré",
    })
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_start_line"] == 1
    assert result["matched_entity_end_line"] == 6
    start, end = result["matched_entity_start_byte"], result["matched_entity_end_byte"]
    entity = raw[start:end]
    assert entity.startswith("@outer(\"café\")".encode())
    assert entity.endswith(b"return x")
    assert hashlib.sha256(entity).hexdigest() == result["matched_entity_source_sha256"]
    assert result["product_countline"] == 6
    assert result["product_loc"] == 6
    assert result["product_pymaxindent"] == 16
    # Decorator names/string/calls belong to the same authoritative Halstead range.
    assert result["product_halsteadtotaloperands"] >= 7


@pytest.mark.parametrize(
    ("identity", "identity_value"),
    [
        ("function_name", "only"),
        ("entity_qualified_name", "Box.only"),
        ("class_name", "Box"),
    ],
)
def test_nonempty_conflicting_snippet_blocks_identifier_match(
    identity: str, identity_value: str,
) -> None:
    row = {
        "row_id": f"conflict-{identity}", "language": "python",
        "source_scope": "full_file",
        "source_text": "class Box:\n    def only(self):\n        return 1\n",
        "function_name": "only", "class_name": "Box",
        "faulty_code": "def only(self):\n    return 999\n",
    }
    row[identity] = identity_value
    result = extract_record(row)
    assert result["entity_match_status"] == "entity_evidence_conflict"
    assert result["product_cyclomatic"] is None
    assert result["metric_status_map"]["product_cyclomatic"] == "entity_evidence_conflict"
    assert result["matched_entity_source_sha256"] is None


@pytest.mark.parametrize(
    ("identity_fields", "expected_evidence"),
    [
        ({"function_name": "only"}, "simple_name"),
        ({"entity_qualified_name": "Box.only"}, "qualified_name"),
        ({"function_name": "only", "class_name": "Box"}, "enclosing_class"),
    ],
)
def test_matching_snippet_requires_and_records_each_identifier_route(
    identity_fields: dict[str, str], expected_evidence: str,
) -> None:
    row = {
        "row_id": "matching-route", "language": "python",
        "source_scope": "full_file",
        "source_text": "class Box:\n    def only(self):\n        return 1\n",
        "faulty_code": "def only(self):\n    return 1\n",
        **identity_fields,
    }
    result = extract_record(row)
    assert result["entity_match_status"] == "matched_exact"
    assert expected_evidence in result["entity_match_evidence"]

    absent = dict(row)
    absent.pop("faulty_code")
    assert extract_record(absent)["entity_match_status"] == "matched_exact"


def test_matching_snippet_records_python_token_variant() -> None:
    result = extract_record({
        "row_id": "decorated-snippet", "language": "python",
        "source_scope": "full_file",
        "source_text": "@wrapped\ndef only(x):\n    return x\n",
        "function_name": "only", "faulty_code": "def only(x):\n    return x\n",
    })
    assert result["entity_match_status"] == "matched_exact"
    assert "undecorated_full_exact_normalized_tokens" in result["entity_match_evidence"]
    assert result["matched_entity_start_byte"] == 0


def test_cpp_scoped_definition_infers_class_without_request_hint() -> None:
    source = (
        "namespace n { class A { int f(); }; }\n"
        "int n::A::f() { return 0; }\n"
    )
    result = extract_record({
        "row_id": "cpp-inferred-class", "language": "cpp",
        "source_scope": "full_file", "source_text": source,
        "function_name": "f",
    })
    assert result["matched_entity_qualified_name"] == "n.A.f"
    assert result["matched_enclosing_class_qualified_name"] == "n.A"
    assert result["class_countdeclmethod"] == 1
    assert result["diagnostics"]["class_match_evidence"] == "class_qualified_name"


def test_cpp_scoped_definition_without_local_class_is_explicit() -> None:
    result = extract_record({
        "row_id": "cpp-class-elsewhere", "language": "cpp",
        "source_scope": "full_file", "source_text": "int A::f() { return 0; }\n",
        "function_name": "f",
    })
    assert result["matched_enclosing_class_qualified_name"] == "A"
    for metric in CLASS_METRICS:
        assert result[metric] is None
        assert result["metric_status_map"][metric] == "class_declaration_not_in_file"


def test_immediate_generic_bases_count_top_level_erased_types() -> None:
    java = extract_record({
        "row_id": "java-bases", "language": "java", "source_scope": "full_file",
        "source_text": (
            "class X extends pkg.Base<String> implements "
            "java.io.Serializable, I<T> { int f(){ return 1; } }"
        ), "function_name": "f", "class_name": "X",
    })
    cpp = extract_record({
        "row_id": "cpp-bases", "language": "cpp", "source_scope": "full_file",
        "source_text": (
            "class X : public ns::B<T>, virtual C<Nested<int>> "
            "{ int f(){ return 1; } };"
        ), "function_name": "f", "class_name": "X",
    })
    assert java["class_countclassbase"] == 3
    assert java["diagnostics"]["diagnostic_class_declared_bases"] == [
        "I", "java.io.Serializable", "pkg.Base",
    ]
    assert cpp["class_countclassbase"] == 2
    assert cpp["diagnostics"]["diagnostic_class_declared_bases"] == ["C", "ns.B"]


@pytest.mark.parametrize(
    ("language", "source", "expected"),
    [
        (
            "java", b"class X implements I<T>, I<String> {}", ["I"],
        ),
        (
            "cpp", b"class X : public ns::B<T>, private ns::B<int> {};", ["ns.B"],
        ),
    ],
)
def test_immediate_base_identity_deduplicates_erased_spelling(
    language: str, source: bytes, expected: list[str],
) -> None:
    root = metrics_engine.TS_PARSERS[language].parse(source).root_node
    class_node = next(
        node for node in walk_ts(root)
        if node.type in metrics_engine.TS_CLASS_TYPES[language]
    )
    assert ts_immediate_class_bases(class_node, source, language) == expected


def test_cpp_field_groups_statements_and_goto_follow_frozen_formulas() -> None:
    source = """class X {
 int x,y; int *p,q[2]; int ready=1, done=2; static int s,t;
 unsigned bit:1; int :3; int proto(int);
 int f(int input) { int local=0; goto label; label: local++; return input; }
};
"""
    result = extract_record({
        "row_id": "cpp-formulas", "language": "cpp", "source_scope": "full_file",
        "source_text": source, "function_name": "f", "class_name": "X",
        "faulty_code": "int f(int input) { int local=0; goto label; label: local++; return input; }",
    })
    assert result["class_countdeclinstancevariable"] == 7
    assert result["diagnostics"]["diagnostic_class_instance_fields"] == [
        "bit", "done", "p", "q", "ready", "x", "y",
    ]
    assert result["product_countstmtdecl"] == 2  # target + local; not parameter
    assert result["product_countexit"] == 1  # goto is not an exit
    assert result["product_countearlyexit"] == 0


def test_python_only_leading_docstrings_are_not_executable_statements() -> None:
    source = '''def f():
    """doc"""
    "runtime marker"
    return 1
'''
    result = extract_record({
        "row_id": "python-docstring", "language": "python",
        "source_scope": "full_file", "source_text": source,
        "function_name": "f",
    })
    assert result["product_countstmtexe"] == 2


def test_java_grouped_fields_and_python_instance_field_policy() -> None:
    java = extract_record({
        "row_id": "java-fields", "language": "java", "source_scope": "full_file",
        "source_text": (
            "class A { int x, y=2; static int s,t; int f(){ return x; } }"
        ), "function_name": "f", "class_name": "A",
    })
    assert java["class_countdeclinstancevariable"] == 2
    assert java["diagnostics"]["diagnostic_class_instance_fields"] == ["x", "y"]

    python = extract_record({
        "row_id": "python-fields", "language": "python", "source_scope": "full_file",
        "source_text": '''class A:
    annotation: int
    __slots__ = ("slot_a", "slot_b")
    @property
    def property_value(self):
        return 1
    def f(self):
        self.x = 1
        alias = self
        alias.not_counted = 2
''',
        "function_name": "f", "class_name": "A",
    })
    assert python["class_countdeclinstancevariable"] == 3
    assert python["diagnostics"]["diagnostic_class_instance_fields"] == [
        "slot_a", "slot_b", "x",
    ]
    assert python["metric_status_map"]["class_countdeclinstancevariable"] == (
        "syntactic_approximation_dynamic_python"
    )


@pytest.mark.parametrize(
    ("language", "source"),
    [
        ("python", "value = 1\n"),
        ("c", "int value;\n"),
        ("cpp", "int value;\n"),
        ("java", "package fixture;\nimport java.util.List;\n"),
    ],
)
def test_declaration_only_file_has_zero_cyclomatic_and_one_path(
    language: str, source: str,
) -> None:
    result = extract_record({
        "row_id": f"decl-only-{language}", "language": language,
        "source_scope": "full_file", "source_text": source,
        "function_name": "absent",
    })
    assert result["file_cyclomatic"] == 0
    assert result["file_countpath"] == 1


def test_tree_sitter_recovery_status_is_scope_aware() -> None:
    outside_class = extract_record({
        "row_id": "recovery-tail", "language": "java", "source_scope": "full_file",
        "source_text": "class A { int f(){ return 1; } }\n???",
        "function_name": "f", "class_name": "A",
        "faulty_code": "int f(){ return 1; }",
    })
    assert outside_class["parser_status"] == "parsed_with_recovery"
    assert outside_class["entity_match_status"] == "matched_exact"
    assert outside_class["metric_status_map"]["file_cyclomatic"] == "parsed_with_recovery"
    assert outside_class["metric_status_map"]["file_countline"] == "ok"
    assert outside_class["metric_status_map"]["product_cyclomatic"] == "ok"
    assert outside_class["metric_status_map"]["class_countline"] == "ok"

    inside_class = extract_record({
        "row_id": "recovery-class", "language": "java", "source_scope": "full_file",
        "source_text": "class A { int f(){ return 1; } ??? }",
        "function_name": "f", "class_name": "A",
        "faulty_code": "int f(){ return 1; }",
    })
    assert inside_class["entity_match_status"] == "matched_exact"
    assert inside_class["metric_status_map"]["product_cyclomatic"] == "ok"
    assert inside_class["metric_status_map"]["class_countline"] == "parsed_with_recovery"

    inside_function = extract_record({
        "row_id": "recovery-function", "language": "java", "source_scope": "full_file",
        "source_text": "class A { int f(){ return ?; } }",
        "function_name": "f", "class_name": "A",
        "faulty_code": "int f(){ return ?; }",
    })
    assert inside_function["entity_match_status"] == "matched_partial_parse_recovery"
    assert inside_function["metric_status_map"]["product_cyclomatic"] == "parsed_with_recovery"
    assert inside_function["matched_entity_source_sha256"] is None


def test_selector_excludes_partial_recovery_from_primary_exact_row(tmp_path: Path) -> None:
    request_row = {
        "row_id": "partial", "extraction_request_id": "partial",
        "source_side": "faulty", "language": "java",
        "source_scope": "full_file",
        "source_text": "class A { int f(){ return ?; } }",
        "function_name": "f", "class_name": "A",
        "faulty_code": "int f(){ return ?; }",
    }
    metric_row = extract_record(request_row)
    assert metric_row["entity_match_status"] == "matched_partial_parse_recovery"
    ledger = tmp_path / "ledger.parquet"
    pd.DataFrame([{
        **request_row, "included_in_extractable_universe": True,
    }]).to_parquet(ledger, index=False)
    requests = tmp_path / "requests"
    requests.mkdir()
    pd.DataFrame([request_row]).to_parquet(
        requests / "shard-000-of-001.parquet", index=False,
    )
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    (metrics / "part-000000.jsonl").write_text(
        json.dumps(metric_row, sort_keys=True) + "\n", encoding="utf-8",
    )
    canonical = tmp_path / "canonical.parquet"
    subprocess.run([
        sys.executable, str(SCRIPTS / "select_metric_candidates.py"),
        "--ledger", str(ledger), "--request-shards", str(requests),
        "--metric-shards", str(metrics), "--source-side", "faulty",
        "--output", str(canonical),
        "--project-requests-output", str(tmp_path / "project.parquet"),
        "--audit-output", str(tmp_path / "audit.parquet"),
        "--manifest", str(tmp_path / "selection.json"),
    ], check=True, capture_output=True, text=True)
    selected = pd.read_parquet(canonical).iloc[0]
    assert selected["selection_status"] == "candidate_selection_no_exact_match"
    assert selected["candidate_exact_match_count"] == 0
    assert pd.isna(selected["product_cyclomatic"])


def test_union_feasibility_and_project_boundary() -> None:
    contract = validate_contract()
    by_id = {item["id"]: item for item in contract["metrics"]}
    assert by_id["class_countdeclmethod"]["feasibility"] == "parser"
    assert by_id["class_countclassbase"]["feasibility"] == "parser"
    assert metrics_engine.PROJECT_CLASS_METRICS == {
        "class_countdeclmethodall", "class_maxinheritancetree",
        "class_countclassderived", "class_countclasscoupled",
    }


def test_validator_rejects_unknown_status_and_false_recovery_exactness() -> None:
    row = extract_record({
        "row_id": "recovery-validator", "language": "java",
        "source_scope": "full_file",
        "source_text": "class A { int f(){ return 1; } } ???",
        "function_name": "f", "class_name": "A",
        "faulty_code": "int f(){ return 1; }",
    })
    tampered = dict(row)
    tampered["metric_status_map"] = dict(row["metric_status_map"])
    tampered["metric_status_map"]["file_cyclomatic"] = "ok"
    tampered["metric_status_map"]["product_cyclomatic"] = "invented_status"
    errors = static_validator.validate_row(tampered)
    assert any("unknown status invented_status" in error for error in errors)
    assert any("recovered root parser-derived" in error for error in errors)


def test_validator_rehashes_request_and_entity_slice() -> None:
    request_row = {
        "row_id": "proof", "source_side": "faulty", "language": "python",
        "source_scope": "full_file", "source_text": "def f():\n    return 1\n",
        "function_name": "f",
    }
    row = extract_record(request_row)
    proof = static_validator.source_proof_for_request(request_row, "faulty")
    assert static_validator.validate_source_proof(row, proof) == []
    tampered = dict(row)
    tampered["matched_entity_source_sha256"] = "0" * 64
    errors = static_validator.validate_source_proof(tampered, proof)
    assert "matched entity SHA differs from exact proof slice" in errors
    tampered_size = dict(row)
    tampered_size["source_size_bytes"] += 1
    assert any(
        "source proof source_size_bytes differs" in error
        for error in static_validator.validate_source_proof(tampered_size, proof)
    )


def test_validator_uses_tree_sitter_lf_rows_for_java_lone_cr() -> None:
    request_row = {
        "row_id": "java-lone-cr-proof",
        "source_side": "faulty",
        "language": "java",
        "source_scope": "full_file",
        "source_text": "class A {\r  int f() {\r\n    return 1;\n  }\r}\n",
        "function_name": "f",
        "class_name": "A",
    }
    row = extract_record(request_row)
    proof = static_validator.source_proof_for_request(request_row, "faulty")

    # Tree-sitter advances rows only on LF. The lone CR before the method is a
    # column byte, while the CRLF in the method advances exactly one row.
    assert row["entity_match_status"] == "matched_exact"
    assert row["matched_entity_start_line"] == 1
    assert row["matched_entity_end_line"] == 3
    assert static_validator.validate_source_proof(row, proof) == []


def test_validator_line_coordinates_preserve_python_universal_newlines() -> None:
    lone_cr = b"a\rb"
    crlf = b"a\r\nb"

    assert static_validator.parser_line_at_byte(
        lone_cr, 2, language="java",
    ) == 1
    assert static_validator.parser_line_at_byte(
        lone_cr, 2, language="python",
    ) == 2
    assert static_validator.parser_line_at_byte(
        crlf, 3, language="java",
    ) == 2
    assert static_validator.parser_line_at_byte(
        crlf, 3, language="python",
    ) == 2
    # Preserve the validator's established exclusive-end convention: a line
    # terminator at the final byte of the span does not move the end line.
    assert static_validator.parser_line_at_byte(
        crlf, 3, language="java", end_exclusive=True,
    ) == 1
    assert static_validator.parser_line_at_byte(
        crlf, 3, language="python", end_exclusive=True,
    ) == 1


@pytest.mark.parametrize(
    ("field", "replacement", "expected_error"),
    [
        ("row_id", "different-row", "source proof row_id differs"),
        ("source_input_locator", "different-locator", "source proof source_input_locator differs"),
        ("source_sha256", "0" * 64, "source proof source_sha256 differs"),
        ("matched_entity_start_line", 2, "matched entity start line is incoherent"),
        ("matched_entity_end_line", 99, "matched entity end line is incoherent"),
        ("matched_entity_start_byte", 1, "matched entity SHA differs"),
    ],
)
def test_validator_rejects_independent_source_provenance_tampering(
    field: str, replacement: object, expected_error: str,
) -> None:
    request_row = {
        "row_id": "proof-negative", "source_side": "faulty", "language": "python",
        "source_scope": "full_file", "source_text": "def f():\n    return 1\n",
        "function_name": "f",
    }
    row = extract_record(request_row)
    proof = static_validator.source_proof_for_request(request_row, "faulty")
    tampered = dict(row)
    tampered[field] = replacement
    assert any(
        expected_error in error
        for error in static_validator.validate_source_proof(tampered, proof)
    )


def test_validator_rejects_resolver_hash_mismatch() -> None:
    request_row = {
        "row_id": "resolver-hash", "source_side": "faulty", "language": "python",
        "source_scope": "full_file", "source_text": "def f():\n    return 1\n",
        "function_name": "f", "retrieved_source_sha256": "0" * 64,
    }
    row = extract_record(request_row)
    proof = static_validator.source_proof_for_request(request_row, "faulty")
    assert "request retrieved_source_sha256 differs from re-read source bytes" in (
        static_validator.validate_source_proof(row, proof)
    )


def test_validator_cli_rejects_unbound_output_request_key(tmp_path: Path) -> None:
    request_row = {
        "row_id": "bound-key", "source_side": "faulty", "language": "python",
        "source_scope": "full_file", "source_text": "def f():\n    return 1\n",
        "function_name": "f",
    }
    input_path = tmp_path / "requests.jsonl"
    input_path.write_text(json.dumps(request_row) + "\n", encoding="utf-8")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    output = extract_record(request_row)
    output["extraction_request_id"] = "unbound-request-key"
    (output_dir / "part-000000.jsonl").write_text(
        json.dumps(output, sort_keys=True) + "\n", encoding="utf-8",
    )
    report = tmp_path / "validation.json"
    completed = subprocess.run([
        sys.executable, str(SCRIPTS / "validate_static_metric_shards.py"),
        str(output_dir), "--report", str(report),
        "--request-input", str(input_path), "--require-source-proof",
    ], capture_output=True, text=True)
    assert completed.returncode == 1
    validation = json.loads(report.read_text(encoding="utf-8"))
    assert validation["source_proof_complete"] is False
    assert validation["missing_output_request_count"] == 1
    retained = [item["error"] for item in validation["errors"]]
    assert "output key has no prepared-request source proof" in retained
    assert "1 prepared requests lack outputs" in retained


def test_invalid_python_bytes_fail_explicitly_without_losing_source_identity(
    tmp_path: Path,
) -> None:
    raw = b"# invalid byte: \xff\ndef f():\n    return 1\n"
    path = tmp_path / "invalid.py"
    path.write_bytes(raw)
    result = extract_record({
        "row_id": "invalid-python", "language": "python",
        "cache_path": str(path), "function_name": "f",
    })
    assert result["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["source_size_bytes"] == len(raw)
    assert result["parser_status"] == "parse_error"
    assert result["entity_match_status"] == "not_attempted_parse_error"
    assert result["metric_status_map"]["product_cyclomatic"] == "parse_error"


def test_cli_rejects_released_numeric_source_metric_input(tmp_path: Path) -> None:
    input_path = tmp_path / "forbidden.jsonl"
    input_path.write_text(json.dumps({
        "row_id": "forbidden", "language": "python",
        "faulty_code": "def f():\n return 1\n", "function_name": "f",
        "product_cyclomatic": 99,
    }) + "\n", encoding="utf-8")
    completed = subprocess.run([
        sys.executable, str(SCRIPTS / "custom_static_metrics.py"),
        "--input", str(input_path), "--output-dir", str(tmp_path / "out"),
    ], capture_output=True, text=True)
    assert completed.returncode != 0
    assert "forbidden" in completed.stderr
    controls = source_input_control_audit()
    assert controls["understand_used"] is False
    assert controls["released_numeric_metrics_used"] is False
