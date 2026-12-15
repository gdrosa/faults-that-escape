from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "scripts/entropy_metrics.py"
SPEC = importlib.util.spec_from_file_location("entropy_metrics", MODULE_PATH)
assert SPEC and SPEC.loader
entropy_metrics = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = entropy_metrics
SPEC.loader.exec_module(entropy_metrics)


def test_c_style_normalization_removes_comments_and_normalizes_literals() -> None:
    code = '''int f(int name) {
      // a comment with 999
      const char *s = "not // a comment";
      return name + 42;
    }'''
    lines, status = entropy_metrics.normalize_snippet(code, "cpp")
    assert status == "c_style_lexical"
    joined = "\n".join(lines)
    assert "comment" not in joined
    assert "999" not in joined
    assert "42" not in joined
    assert "<STR>" in joined
    assert "<NUM>" in joined
    assert "name" in joined


def test_java_text_block_is_one_literal_and_preserves_following_code() -> None:
    code = '''String value = """
        literal " quote // not a comment
        second line /* also literal */
        """;
    int after = 42;'''
    lines, status = entropy_metrics.normalize_snippet(code, "java")
    assert status == "c_style_lexical"
    joined = "\n".join(lines)
    assert lines == ["String value = <STR>", ";", "int after = <NUM> ;"]
    assert "literal" not in joined
    assert "second" not in joined
    assert "after" in joined


def test_cpp_raw_and_prefixed_literals_are_atomic() -> None:
    code = '''auto raw = u8R"tag(first " quote // literal
second /* still literal */)tag";
const wchar_t *wide = L"also // literal";
int after = 7;'''
    lines, status = entropy_metrics.normalize_snippet(code, "cpp")
    assert status == "c_style_lexical"
    joined = "\n".join(lines)
    assert lines == [
        "auto raw = <STR>",
        ";",
        "const wchar_t * wide = <STR> ;",
        "int after = <NUM> ;",
    ]
    assert "first" not in joined
    assert "second" not in joined
    assert "literal" not in joined
    assert "u8R" not in joined and 'L "' not in joined


def test_python_normalization_uses_tokenizer_and_preserves_identifiers() -> None:
    code = "def answer(value=12):\n    # remove me\n    return value + 'hello'\n"
    lines, status = entropy_metrics.normalize_snippet(code, "python")
    assert status == "python_tokenize"
    assert lines == ["def answer ( value = <NUM> ) :", "return value + <STR>"]


def test_python_fstring_is_one_placeholder_without_embedded_newline() -> None:
    code = "def render(name):\n    return f'''hello {name}\\nworld'''\n"
    lines, status = entropy_metrics.normalize_snippet(code, "python")
    assert status == "python_tokenize"
    assert lines == ["def render ( name ) :", "return <STR>"]
    assert all("\n" not in line and "\r" not in line for line in lines)


def test_invalid_python_has_explicit_fallback() -> None:
    lines, status = entropy_metrics.normalize_snippet("def broken(:\n # x\n return 3", "python")
    assert status == "python_lexical_fallback"
    assert lines
    assert "<NUM>" in " ".join(lines)


def test_group_fold_assignment_never_splits_repository_and_is_deterministic() -> None:
    groups = ["large/repo"] * 10 + ["a/a"] * 3 + ["b/b"] * 2 + ["c/c"] + ["d/d"]
    first, mapping = entropy_metrics.deterministic_group_folds(groups, 3, 42)
    second, mapping_again = entropy_metrics.deterministic_group_folds(groups, 3, 42)
    np.testing.assert_array_equal(first, second)
    assert mapping == mapping_again
    for group in set(groups):
        assert len(set(first[index] for index, value in enumerate(groups) if value == group)) == 1
    assert set(first) == {0, 1, 2}


def test_entropy_uses_log10_to_bits_and_bos_eos_denominator() -> None:
    value = entropy_metrics.aggregate_entropy([-3.0], [4], 90.0)
    assert value is not None
    assert math.isclose(value, 3.0 * math.log2(10.0) / 6.0)
    assert entropy_metrics.aggregate_entropy([], [], 90.0) is None


def test_query_parser_rejects_cardinality_or_noise(tmp_path: Path) -> None:
    valid = tmp_path / "valid.out"
    valid.write_text("Total: -1.25 OOV: 2\nTotal: -3 OOV: 0\n", encoding="utf-8")
    probabilities, oov = entropy_metrics.parse_query_totals(valid, 2)
    assert probabilities == [-1.25, -3.0]
    assert oov == [2, 0]

    invalid = tmp_path / "invalid.out"
    invalid.write_text("unexpected\n", encoding="utf-8")
    try:
        entropy_metrics.parse_query_totals(invalid, 1)
    except ValueError as error:
        assert "unexpected KenLM" in str(error)
    else:
        raise AssertionError("noise must not be silently accepted")


def test_unscored_side_has_null_oov_diagnostic(tmp_path: Path) -> None:
    rows = [{"faulty_lines": []}]
    scored, evidence = entropy_metrics.score_side(
        rows, [0], "faulty", tmp_path / "unused-model",
        tmp_path / "unused-query", tmp_path, {}, 90.0,
    )
    assert scored == {0: (None, None)}
    assert evidence["rows_with_score"] == 0
    assert evidence["total_oov_tokens"] == 0


def test_runtime_dependency_provenance_is_content_bound() -> None:
    info = entropy_metrics.python_dependency_info()
    assert info["implementation"]
    assert len(info["executable"]["sha256"]) == 64
    assert set(info["packages"]) == {"numpy", "pandas", "pyarrow", "PyYAML"}
