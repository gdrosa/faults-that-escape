#!/usr/bin/env python3
"""Open, deterministic source-metric extractor for the DSN union dataset.

The extractor intentionally has no dependency on SciTools Understand and never
reads released metric values.  Python is parsed with the standard-library AST
and tokenizer; C, C++, and Java are parsed with versioned tree-sitter grammars.

It accepts JSONL, CSV, or Parquet rows.  A row may provide a full source file in
``source_text``/``faulty_file_source`` (or a local path in ``source_file``), or
an entity-only fallback in ``faulty_code``.  The latter can populate function
metrics but never masquerades as file/class coverage.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import importlib.metadata
import json
import keyword
import math
import os
import platform
import re
import sys
import tempfile
import tokenize
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pandas as pd
import pyarrow.parquet as pq
import yaml
from tree_sitter import Language, Node, Parser
import tree_sitter_cpp
import tree_sitter_c
import tree_sitter_java


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
CONTRACT_PATH = EXPERIMENT / "config" / "paper_metric_union.yaml"
SEMANTICS_PATH = EXPERIMENT / "config" / "source_metric_semantics.yaml"
ENGINE_VERSION = "1.2.4"


FUNCTION_METRICS = {
    "product_cyclomatic", "product_maxnesting", "product_countpath",
    "product_countpathlog", "product_halsteaddifficulty",
    "product_halsteadlength", "product_halsteadvocabulary",
    "product_halsteadvol", "product_halsteadeffort",
    "product_halsteadmaintainidx", "product_halsteaddistinctoperators",
    "product_halsteaddistinctoperands", "product_halsteadtotaloperators",
    "product_halsteadtotaloperands", "product_countline", "product_loc",
    "product_countlineblank", "product_countlinecodedecl",
    "product_countlinecodeexe", "product_countlinecomment",
    "product_countstmt", "product_countstmtdecl", "product_countstmtexe",
    "product_countinput", "product_countoutput", "product_countexit",
    "product_countearlyexit", "product_ratiocommenttocode",
    "product_countlinecommentwithbefore",
    "product_ratiocommentswithbeforetocode", "product_fan_in",
    "product_fan_out", "product_componentreuse", "product_pymaxindent",
    "product_pymagicnumbers",
}
FILE_METRICS = {
    "file_cyclomatic", "file_maxnesting", "file_countpath",
    "file_countpathlog", "file_countline", "file_countlinecode",
    "file_countlineblank", "file_countstmt", "file_countstmtdecl",
    "file_countstmtexe", "file_countlinecomment",
    "file_ratiocommenttocode",
}
CLASS_METRICS = {
    "class_countline", "class_countlinecode", "class_countlinecodedecl",
    "class_countlinecodeexe", "class_countdeclmethod",
    "class_countdeclmethodall", "class_countdeclinstancevariable",
    "class_countlinecomment", "class_ratiocommenttocode",
    "class_maxinheritancetree", "class_countclassbase",
    "class_countclassderived", "class_countclasscoupled",
}
PROJECT_FUNCTION_METRICS = {
    "product_fan_in", "product_fan_out", "product_componentreuse",
}
PROJECT_CLASS_METRICS = {
    "class_countdeclmethodall", "class_maxinheritancetree",
    "class_countclassderived", "class_countclasscoupled",
}
PYTHON_ONLY_METRICS = {"product_pymaxindent", "product_pymagicnumbers"}
DIRECT_VALUE_STATUSES = {
    "ok", "parsed_with_recovery",
    "syntactic_approximation_unresolved_symbols",
    "syntactic_approximation_dynamic_python",
}

LANGUAGE_ALIASES = {
    "c": "c", "c99": "c", "c11": "c", "c17": "c",
    "cpp": "cpp", "c++": "cpp", "cc": "cpp", "cxx": "cpp",
    "java": "java", "python": "python", "py": "python",
}

TS_LANGUAGES = {
    "c": Language(tree_sitter_c.language()),
    "cpp": Language(tree_sitter_cpp.language()),
    "java": Language(tree_sitter_java.language()),
}
TS_PARSERS = {name: Parser(language) for name, language in TS_LANGUAGES.items()}

TS_FUNCTION_TYPES = {
    "c": {"function_definition"},
    "cpp": {"function_definition"},
    "java": {"method_declaration", "constructor_declaration"},
}
TS_CLASS_TYPES = {
    "c": set(),
    "cpp": {"class_specifier", "struct_specifier", "union_specifier"},
    "java": {
        "class_declaration", "interface_declaration", "enum_declaration",
        "record_declaration", "annotation_type_declaration",
    },
}
TS_DECL_TYPES = {
    "declaration", "field_declaration", "local_variable_declaration",
    "function_definition", "method_declaration",
    "constructor_declaration", "class_declaration", "interface_declaration",
    "enum_declaration", "record_declaration", "class_specifier",
    "struct_specifier", "union_specifier", "type_definition",
    "import_declaration", "package_declaration", "using_declaration",
    "namespace_alias_definition", "alias_declaration",
}
TS_EXEC_TYPES = {
    "expression_statement", "return_statement", "throw_statement",
    "break_statement", "continue_statement", "goto_statement",
    "if_statement", "for_statement", "range_based_for_statement",
    "enhanced_for_statement", "while_statement", "do_statement",
    "switch_statement", "switch_expression", "try_statement", "synchronized_statement",
    "assert_statement", "yield_statement",
}
TS_CONTROL_TYPES = {
    "if_statement", "for_statement", "range_based_for_statement",
    "enhanced_for_statement", "while_statement", "do_statement",
    "catch_clause", "conditional_expression",
}
TS_NEST_TYPES = TS_CONTROL_TYPES | {
    "switch_statement", "switch_expression", "try_statement", "synchronized_statement",
}
TS_EXIT_TYPES = {
    "return_statement", "throw_statement", "break_statement",
    "continue_statement",
}
TS_IDENTIFIER_TYPES = {
    "identifier", "field_identifier", "type_identifier",
    "namespace_identifier", "operator_name", "destructor_name",
}
TS_OPERAND_TYPES = TS_IDENTIFIER_TYPES | {
    "number_literal", "string_literal", "raw_string_literal",
    "char_literal", "true", "false", "null_literal", "nullptr",
    "decimal_integer_literal", "hex_integer_literal", "octal_integer_literal",
    "binary_integer_literal", "decimal_floating_point_literal",
    "hex_floating_point_literal", "character_literal",
}

GROUPING_AND_SEPARATORS = {
    "(", ")", "[", "]", "{", "}", ",", ";",
}
TS_KEYWORDS = {
    # shared / C / C++
    "alignas", "alignof", "asm", "auto", "bool", "break", "case",
    "catch", "char", "class", "const", "constexpr", "continue",
    "default", "delete", "do", "double", "else", "enum", "explicit",
    "export", "extern", "false", "float", "for", "friend", "goto",
    "if", "inline", "int", "long", "namespace", "new", "noexcept",
    "nullptr", "operator", "private", "protected", "public", "register",
    "return", "short", "signed", "sizeof", "static", "struct", "switch",
    "template", "this", "throw", "true", "try", "typedef", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "while",
    # Java
    "abstract", "assert", "boolean", "byte", "extends", "final",
    "finally", "implements", "import", "instanceof", "interface", "native",
    "package", "record", "strictfp", "super", "synchronized", "throws",
    "transient", "var", "yield",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed-as-distribution"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class SourceMaterial:
    """A source payload whose original bytes remain authoritative.

    ``text`` is a parser/line-profile view only.  Hashes, byte sizes, parser
    byte offsets, entity spans, and entity hashes always use ``raw_bytes``.
    This distinction is essential for CRLF files and non-UTF-8 Git blobs.
    """

    text: str
    raw_bytes: bytes
    scope: str
    retrieval_status: str
    locator: str
    encoding: str
    decode_status: str
    present: bool = True


def decode_source_bytes(raw: bytes, language: str) -> tuple[str, str, str]:
    """Decode without changing bytes and report the frozen display policy.

    Python honors its PEP 263 encoding declaration.  Other languages use a
    UTF-8/surrogateescape display view; tree-sitter still receives ``raw``.
    A Python decoding failure is preserved as surrogateescape text so the
    caller can emit an explicit parse/decode failure while retaining exact
    source identity.
    """

    if language == "python":
        try:
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        except (SyntaxError, LookupError) as exc:
            return (
                raw.decode("utf-8", errors="surrogateescape"),
                "utf-8",
                f"python_encoding_detection_error:{type(exc).__name__}",
            )
        try:
            return raw.decode(encoding, errors="strict"), encoding, "python_declared_encoding_exact"
        except (UnicodeDecodeError, LookupError) as exc:
            return (
                raw.decode("utf-8", errors="surrogateescape"),
                encoding,
                f"python_decode_error:{type(exc).__name__}",
            )
    text = raw.decode("utf-8", errors="surrogateescape")
    status = "utf8_exact" if not any(0xDC80 <= ord(char) <= 0xDCFF for char in text) else "utf8_surrogateescape_exact_bytes"
    return text, "utf-8", status


def embedded_source_material(
    text: str, *, scope: str, retrieval_status: str, locator: str,
) -> SourceMaterial:
    """Define the byte identity of an in-memory string as UTF-8."""

    raw = text.encode("utf-8", errors="surrogatepass")
    return SourceMaterial(
        text=text, raw_bytes=raw, scope=scope,
        retrieval_status=retrieval_status, locator=locator,
        encoding="utf-8", decode_status="embedded_utf8_definition",
    )


class PythonByteMapper:
    """Map Python AST UTF-8 columns back to original source-byte offsets."""

    def __init__(self, raw: bytes, text: str, encoding: str) -> None:
        self.raw = raw
        self.text = text
        self.encoding = encoding
        self.raw_lines = raw.splitlines(keepends=True)
        self.text_lines = text.splitlines(keepends=True)
        if raw and not self.raw_lines:
            self.raw_lines = [raw]
        if text and not self.text_lines:
            self.text_lines = [text]
        self.line_offsets = [0]
        for line in self.raw_lines:
            self.line_offsets.append(self.line_offsets[-1] + len(line))

    def _codec_for_line(self, lineno: int) -> tuple[str, int]:
        normalized = self.encoding.lower().replace("_", "-")
        if normalized in {"utf-8-sig", "utf8-sig"}:
            bom = 3 if lineno == 1 and self.raw.startswith(b"\xef\xbb\xbf") else 0
            return "utf-8", bom
        return self.encoding, 0

    def offset(self, lineno: int, utf8_column: int) -> int:
        if lineno < 1 or lineno > max(len(self.raw_lines), len(self.text_lines)):
            raise ValueError(f"Python position line {lineno} outside source")
        raw_line = self.raw_lines[lineno - 1] if lineno <= len(self.raw_lines) else b""
        text_line = self.text_lines[lineno - 1] if lineno <= len(self.text_lines) else ""
        consumed_utf8 = 0
        character_index = 0
        for character_index, char in enumerate(text_line, 1):
            next_count = consumed_utf8 + len(char.encode("utf-8", errors="surrogatepass"))
            if next_count > utf8_column:
                character_index -= 1
                break
            consumed_utf8 = next_count
            if consumed_utf8 == utf8_column:
                break
        else:
            character_index = len(text_line)
        if consumed_utf8 != utf8_column:
            raise ValueError(
                f"Python UTF-8 column {utf8_column} is not a character boundary on line {lineno}"
            )
        prefix = text_line[:character_index]
        codec, bom = self._codec_for_line(lineno)
        try:
            encoded_prefix = prefix.encode(codec, errors="strict")
        except (UnicodeEncodeError, LookupError) as exc:
            raise ValueError(f"cannot map Python source position exactly: {exc}") from exc
        if raw_line[bom:bom + len(encoded_prefix)] != encoded_prefix:
            raise ValueError("decoded Python line does not round-trip to authoritative bytes")
        return self.line_offsets[lineno - 1] + bom + len(encoded_prefix)


def decode_python_entity(raw: bytes, encoding: str) -> str:
    normalized = encoding.lower().replace("_", "-")
    codec = "utf-8" if normalized in {"utf-8-sig", "utf8-sig"} else encoding
    try:
        return raw.decode(codec, errors="strict")
    except (UnicodeDecodeError, LookupError):
        return raw.decode("utf-8", errors="surrogateescape")


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value)
    return "" if text.strip().lower() in {"", "nan", "none", "null", "<na>"} else text


def canonical_language(value: Any, path_hint: str = "") -> str:
    raw = clean(value).strip().lower()
    if raw in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[raw]
    suffix = Path(path_hint).suffix.lower()
    by_suffix = {
        ".c": "c", ".h": "cpp", ".cc": "cpp", ".cpp": "cpp",
        ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".java": "java",
        ".py": "python",
    }
    return by_suffix.get(suffix, "")


def canonical_name(value: Any) -> str:
    """Normalize a requested/candidate qualified name without guessing scope."""
    text = clean(value).strip()
    if not text:
        return ""
    text = re.sub(r"\([^()]*\)\s*$", "", text)
    text = re.sub(r"\s*::\s*", ".", text)
    text = re.sub(r"\s+", "", text)
    return text.strip(".")


def simple_name(value: Any) -> str:
    text = canonical_name(value)
    if not text:
        return ""
    return text.rsplit(".", 1)[-1].lstrip("~")


def qualified_identifier_matches(
    candidate: Any, requested: Any, *, allow_component_suffix: bool,
) -> bool:
    """Compare declaration identities without substring or fuzzy matching.

    The released Java/C++ artifacts commonly omit a package/namespace prefix
    while retaining an exact owner and callable suffix (and may retain a
    parameter signature, which :func:`canonical_name` removes).  A suffix is
    accepted only on a dot-component boundary.  This deliberately does not
    treat an outer class as the enclosing class of a nested declaration:
    ``pkg.Outer.Inner`` does not match requested class ``Outer``.
    """
    candidate_name = canonical_name(candidate)
    requested_name = canonical_name(requested)
    if not candidate_name or not requested_name:
        return False
    return candidate_name == requested_name or (
        allow_component_suffix
        and candidate_name.endswith("." + requested_name)
    )


def java_artifact_whitespace_canonical(source: str) -> tuple[str | None, str]:
    """Remove only Java inter-token whitespace and comments.

    Some released Java snippets were serialized after whitespace between
    lexical material had been removed (for example ``public void`` became
    ``publicvoid``).  Re-tokenizing that malformed snippet cannot reconstruct
    the boundary.  This scanner instead provides an exact character proof:
    whitespace outside literals and comments is omitted on both sides, while
    string, character, and text-block contents are retained exactly.  An
    unterminated literal/comment is rejected rather than guessed.
    """
    result: list[str] = []
    index = 0
    state = "code"
    while index < len(source):
        char = source[index]
        following = source[index:index + 3]
        pair = source[index:index + 2]
        if state == "code":
            if pair == "//":
                state = "line_comment"
                index += 2
                continue
            if pair == "/*":
                state = "block_comment"
                index += 2
                continue
            if following == '\"\"\"':
                result.append(following)
                state = "text_block"
                index += 3
                continue
            if char == '"':
                result.append(char)
                state = "string"
                index += 1
                continue
            if char == "'":
                result.append(char)
                state = "character"
                index += 1
                continue
            if char.isspace():
                index += 1
                continue
            result.append(char)
            index += 1
            continue
        if state == "line_comment":
            if char in "\r\n":
                state = "code"
            index += 1
            continue
        if state == "block_comment":
            if pair == "*/":
                state = "code"
                index += 2
            else:
                index += 1
            continue

        # Literal contents, including whitespace and comment-looking text,
        # are authoritative. Backslash escapes consume the following code
        # point so an escaped quote cannot terminate the literal.
        if char == "\\" and index + 1 < len(source):
            result.extend((char, source[index + 1]))
            index += 2
            continue
        if state == "text_block" and following == '\"\"\"':
            result.append(following)
            state = "code"
            index += 3
            continue
        if state == "string" and char == '"':
            result.append(char)
            state = "code"
            index += 1
            continue
        if state == "character" and char == "'":
            result.append(char)
            state = "code"
            index += 1
            continue
        result.append(char)
        index += 1

    if state == "line_comment":
        state = "code"
    if state != "code":
        return None, f"unterminated_{state}"
    return "".join(result), "exact_outside_literal_whitespace_and_comment_elision"


def candidate_identifier_matches(
    candidate: "Candidate", *, requested_name: str, requested_qualified: str,
    requested_class: str, language: str,
) -> bool:
    """Apply every nonempty requested identity as conjunctive evidence."""
    allow_component_suffix = language in {"java", "cpp"}
    target_q = canonical_name(requested_qualified)
    target_raw = canonical_name(requested_name)
    target_simple = simple_name(requested_name or requested_qualified)
    target_class = canonical_name(requested_class)
    if not target_simple or candidate.simple_name != target_simple:
        return False
    if target_q and not qualified_identifier_matches(
        candidate.qualified_name, target_q,
        allow_component_suffix=allow_component_suffix,
    ):
        return False
    if target_raw and "." in target_raw and not qualified_identifier_matches(
        candidate.qualified_name, target_raw,
        allow_component_suffix=allow_component_suffix,
    ):
        return False
    if target_class and not qualified_identifier_matches(
        candidate.class_qualified_name, target_class,
        allow_component_suffix=allow_component_suffix,
    ):
        return False
    return True


def requested_class_hint(request: Mapping[str, Any]) -> str:
    explicit = canonical_name(
        request.get("enclosing_class_qualified_name") or request.get("class_name")
    )
    if explicit:
        return explicit
    qualified_entity = canonical_name(
        request.get("entity_qualified_name") or request.get("function_name")
    )
    return qualified_entity.rsplit(".", 1)[0] if "." in qualified_entity else ""


def canonical_scope(value: Any, default: str) -> str:
    scope = clean(value).strip().lower()
    if scope in {"full", "file", "full_file", "repository_file"}:
        return "full_file"
    if scope in {"snippet", "entity", "entity_snippet", "function", "method"}:
        return "entity_snippet"
    return default


def walk_ts(node: Node, *, stop_types: set[str] | None = None, include_root: bool = True) -> Iterator[Node]:
    stack = [node]
    first = True
    while stack:
        current = stack.pop()
        if include_root or not first:
            yield current
        first = False
        if current is not node and stop_types and current.type in stop_types:
            continue
        stack.extend(reversed(current.children))


def ts_text(node: Node | None, source: bytes) -> str:
    if node is None:
        return ""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def ts_leaf_nodes(node: Node, *, stop_types: set[str] | None = None) -> Iterator[Node]:
    for current in walk_ts(node, stop_types=stop_types):
        if not current.children:
            yield current


def normalized_python_tokens(source: str) -> tuple[str, ...]:
    result: list[str] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type in {
                tokenize.COMMENT, tokenize.ENCODING, tokenize.ENDMARKER,
                tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE, tokenize.NL,
            }:
                continue
            if token.string.strip():
                result.append(token.string)
    except (tokenize.TokenError, IndentationError):
        return tuple(re.findall(r"[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|\S", source))
    return tuple(result)


def normalized_ts_tokens(node: Node, source: bytes) -> tuple[str, ...]:
    return tuple(
        ts_text(leaf, source)
        for leaf in ts_leaf_nodes(node)
        if leaf.type != "comment" and ts_text(leaf, source).strip()
    )


@dataclass(frozen=True)
class Candidate:
    node: Any
    body: Any | None
    kind: str
    simple_name: str
    qualified_name: str
    class_qualified_name: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    normalized_full: tuple[str, ...]
    normalized_body: tuple[str, ...]
    normalized_authoritative: tuple[str, ...]


@dataclass
class Match:
    candidate: Candidate | None
    status: str
    evidence: str
    candidate_count: int


def match_candidate(
    candidates: Sequence[Candidate], *, requested_name: str, requested_qualified: str,
    requested_class: str, snippet_tokens: tuple[str, ...], language: str = "",
) -> Match:
    """Select only on exact evidence; never use order, proximity, or fuzziness."""
    if not candidates:
        return Match(None, "entity_not_found", "no_entities_in_parse", 0)

    target_q = canonical_name(requested_qualified)
    target_raw = canonical_name(requested_name)
    target_simple = simple_name(requested_name or requested_qualified)
    target_class_q = canonical_name(requested_class)
    allow_component_suffix = language in {"java", "cpp"}

    def unique(pool: Sequence[Candidate], evidence: str) -> Match | None:
        if len(pool) == 1:
            return Match(pool[0], "matched_exact", evidence, len(candidates))
        if len(pool) > 1:
            return Match(None, "ambiguous_entity", evidence + "+duplicate_exact_candidates", len(candidates))
        return None

    def class_matches(candidate: Candidate) -> bool:
        candidate_class = canonical_name(candidate.class_qualified_name)
        return qualified_identifier_matches(
            candidate_class, target_class_q,
            allow_component_suffix=allow_component_suffix,
        )

    # A supplied non-empty body/snippet is mandatory evidence.  Identifier
    # uniqueness must never override contradictory code, even when only one
    # function with that name exists in the file.
    if snippet_tokens:
        def token_variant(candidate: Candidate) -> str:
            if snippet_tokens == candidate.normalized_authoritative:
                return "authoritative_entity"
            if snippet_tokens == candidate.normalized_full:
                return "undecorated_full"
            if snippet_tokens == candidate.normalized_body:
                return "body"
            return ""

        pool = [
            candidate for candidate in candidates
            if token_variant(candidate)
        ]
        if not pool:
            return Match(
                None, "entity_evidence_conflict",
                "supplied_snippet_matches_no_candidate", len(candidates),
            )
        evidence = ["exact_normalized_tokens"]
        if target_q:
            pool = [
                candidate for candidate in pool
                if qualified_identifier_matches(
                    candidate.qualified_name, target_q,
                    allow_component_suffix=allow_component_suffix,
                )
            ]
            evidence.append("qualified_name")
        if target_raw and "." in target_raw:
            pool = [
                candidate for candidate in pool
                if qualified_identifier_matches(
                    candidate.qualified_name, target_raw,
                    allow_component_suffix=allow_component_suffix,
                )
            ]
            evidence.append("qualified_name_from_function_name")
        if target_simple:
            pool = [candidate for candidate in pool if candidate.simple_name == target_simple]
            evidence.append("simple_name")
        if target_class_q:
            pool = [candidate for candidate in pool if class_matches(candidate)]
            evidence.append("enclosing_class")
        if not pool:
            return Match(
                None, "entity_evidence_conflict",
                "+".join(evidence) + "+conflicting_identifier_evidence", len(candidates),
            )
        result = unique(pool, "+".join(evidence))
        if result:
            # Duplicate entities can have byte-for-byte identical normalized
            # tokens.  ``unique`` deliberately returns an explicit ambiguous
            # Match in that case; do not mistake its truthiness for a selected
            # candidate or turn expected ambiguity into an internal error.
            if result.candidate is not None:
                result.evidence = "+".join(
                    evidence[1:] + [
                        token_variant(result.candidate) + "_exact_normalized_tokens"
                    ]
                )
            return result
        return Match(None, "entity_not_found", "exact_tokens_without_exact_entity", len(candidates))

    if target_q:
        result = unique([
            c for c in candidates
            if qualified_identifier_matches(
                c.qualified_name, target_q,
                allow_component_suffix=allow_component_suffix,
            )
        ], "qualified_name")
        if result:
            return result
        if any(c.simple_name == target_simple for c in candidates if target_simple):
            return Match(None, "entity_evidence_conflict", "qualified_name_conflicts_with_candidates", len(candidates))

    if target_raw and "." in target_raw:
        result = unique([
            c for c in candidates
            if qualified_identifier_matches(
                c.qualified_name, target_raw,
                allow_component_suffix=allow_component_suffix,
            )
        ], "qualified_name_from_function_name")
        if result:
            return result
        if any(c.simple_name == target_simple for c in candidates if target_simple):
            return Match(None, "entity_evidence_conflict", "qualified_function_name_conflicts_with_candidates", len(candidates))

    if target_simple and target_class_q:
        pool = [
            c for c in candidates
            if c.simple_name == target_simple
            and class_matches(c)
        ]
        result = unique(pool, "simple_name+enclosing_class")
        if result:
            return result
        if any(c.simple_name == target_simple for c in candidates):
            return Match(None, "entity_evidence_conflict", "enclosing_class_conflicts_with_candidates", len(candidates))

    if target_simple:
        result = unique([c for c in candidates if c.simple_name == target_simple], "unique_simple_name")
        if result:
            return result

    named_count = sum(c.simple_name == target_simple for c in candidates) if target_simple else 0
    if named_count > 1:
        return Match(None, "ambiguous_entity", "duplicate_simple_name_without_disambiguating_evidence", len(candidates))
    return Match(None, "entity_not_found", "no_exact_name_or_token_match", len(candidates))


def match_java_artifact_whitespace_elision(
    candidates: Sequence[Candidate], *, source: bytes, snippet: str,
    requested_name: str, requested_qualified: str, requested_class: str,
) -> Match | None:
    """Recover one Java entity from exact artifact whitespace elision.

    This is deliberately narrower than ordinary token matching: it is Java
    only, applies after ordinary snippet matching failed, requires an exact
    canonical character sequence and every supplied identity, and accepts one
    candidate or none. Duplicate exact candidates remain explicit ambiguity.
    """
    snippet_canonical, snippet_status = java_artifact_whitespace_canonical(snippet)
    if snippet_canonical is None or not snippet_canonical:
        return None
    exact_source: list[Candidate] = []
    for candidate in candidates:
        candidate_text = source[candidate.start_byte:candidate.end_byte].decode(
            "utf-8", errors="surrogateescape",
        )
        candidate_canonical, candidate_status = java_artifact_whitespace_canonical(
            candidate_text,
        )
        if (
            candidate_status == snippet_status
            and candidate_canonical == snippet_canonical
        ):
            exact_source.append(candidate)
    if not exact_source:
        return None
    exact_identity = [
        candidate for candidate in exact_source
        if candidate_identifier_matches(
            candidate, requested_name=requested_name,
            requested_qualified=requested_qualified,
            requested_class=requested_class, language="java",
        )
    ]
    evidence_parts = ["simple_name"]
    if canonical_name(requested_qualified):
        evidence_parts.append("qualified_name")
    if "." in canonical_name(requested_name):
        evidence_parts.append("qualified_name_from_function_name")
    if canonical_name(requested_class):
        evidence_parts.append("enclosing_class")
    evidence_parts.append("exact_whitespace_elided_source")
    evidence = "+".join(evidence_parts)
    if len(exact_identity) == 1:
        return Match(exact_identity[0], "matched_exact", evidence, len(candidates))
    if len(exact_identity) > 1:
        return Match(
            None, "ambiguous_entity",
            evidence + "+duplicate_exact_candidates", len(candidates),
        )
    return Match(
        None, "entity_evidence_conflict",
        evidence + "+conflicting_identifier_evidence", len(candidates),
    )


def match_identifier_only_source_entity(
    candidates: Sequence[Candidate], *, requested_name: str,
    requested_qualified: str, requested_class: str, language: str,
) -> Match | None:
    """Return one non-exact Java source entity from strict identity evidence.

    This tier exists for released snippets that demonstrably describe a
    different revision from the exact retrieved file.  It is deliberately not
    an exact entity match: the caller may calculate within-file source metrics
    from the uniquely named declaration, but the result is ineligible for
    process, entropy, and project-entity joins.  An explicit class is mandatory
    and every supplied qualified-name component remains conjunctive evidence.
    """
    if language != "java" or not canonical_name(requested_class):
        return None
    pool = [
        candidate for candidate in candidates
        if candidate_identifier_matches(
            candidate, requested_name=requested_name,
            requested_qualified=requested_qualified,
            requested_class=requested_class, language=language,
        )
    ]
    evidence = (
        "exact_retrieved_full_file+unique_requested_identifier+"
        "exact_enclosing_class+contradictory_artifact_snippet"
    )
    if len(pool) == 1:
        return Match(
            pool[0], "matched_identifier_only_code_conflict", evidence,
            len(candidates),
        )
    return None


@dataclass
class LineProfile:
    total: int
    blank: int
    comment: int
    code: int
    blank_lines: set[int]
    comment_lines: set[int]
    code_lines: set[int]
    comment_only_lines: set[int]


def physical_line_count(source: str) -> int:
    return len(source.splitlines()) if source else 0


def profile_lines(
    source: str, comment_spans: Sequence[tuple[int, int]], start_line: int = 1,
    end_line: int | None = None,
) -> LineProfile:
    lines = source.splitlines()
    if end_line is None:
        end_line = len(lines)
    if not lines or end_line < start_line:
        return LineProfile(0, 0, 0, 0, set(), set(), set(), set())
    start_line = max(1, start_line)
    end_line = min(len(lines), end_line)
    comment_by_line: dict[int, list[tuple[int, int]]] = {}
    for start, end in comment_spans:
        for line_no in range(max(start, start_line), min(end, end_line) + 1):
            comment_by_line.setdefault(line_no, []).append((start, end))
    blank_lines: set[int] = set()
    comment_lines: set[int] = set()
    code_lines: set[int] = set()
    comment_only: set[int] = set()
    for line_no in range(start_line, end_line + 1):
        value = lines[line_no - 1]
        if not value.strip():
            blank_lines.add(line_no)
            continue
        spans = comment_by_line.get(line_no, [])
        if spans:
            comment_lines.add(line_no)
        masked = value
        # We need only distinguish any code outside comments.  For multi-line
        # comments, mask the whole intermediate line.  Boundaries are found
        # lexically to preserve trailing code.
        for span_start, span_end in spans:
            if span_start < line_no < span_end:
                masked = ""
            elif span_start == span_end == line_no:
                # Both Python '#' and C-like comments: take earliest marker.
                positions = [p for p in (masked.find("#"), masked.find("//"), masked.find("/*")) if p >= 0]
                if positions:
                    p = min(positions)
                    if "/*" in masked[p:] and "*/" in masked[p + 2:]:
                        close = masked.find("*/", p + 2)
                        masked = masked[:p] + " " + masked[close + 2:]
                    else:
                        masked = masked[:p]
            elif span_start == line_no:
                p = masked.find("/*")
                masked = masked[:p] if p >= 0 else ""
            elif span_end == line_no:
                p = masked.find("*/")
                masked = masked[p + 2:] if p >= 0 else ""
        if masked.strip():
            code_lines.add(line_no)
        elif spans:
            comment_only.add(line_no)
    return LineProfile(
        total=end_line - start_line + 1,
        blank=len(blank_lines), comment=len(comment_lines), code=len(code_lines),
        blank_lines=blank_lines, comment_lines=comment_lines,
        code_lines=code_lines, comment_only_lines=comment_only,
    )


def attached_comment_lines(profile: LineProfile, declaration_start: int) -> set[int]:
    attached: set[int] = set()
    cursor = declaration_start - 1
    while cursor in profile.comment_only_lines:
        attached.add(cursor)
        cursor -= 1
    return attached


def python_comment_spans(source: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                spans.append((token.start[0], token.end[0]))
    except (tokenize.TokenError, IndentationError):
        pass
    return spans


def ts_comment_spans(root: Node) -> list[tuple[int, int]]:
    return [
        (node.start_point.row + 1, node.end_point.row + 1)
        for node in walk_ts(root) if node.type == "comment"
    ]


def half_up_log10(value: int) -> int:
    return int(math.floor(math.log10(max(1, value)) + 0.5))


def halstead_from_tokens(operators: Sequence[str], operands: Sequence[str], cyclomatic: int, code_lines: int) -> dict[str, float | int]:
    n1, n2 = len(set(operators)), len(set(operands))
    total1, total2 = len(operators), len(operands)
    vocabulary = n1 + n2
    length = total1 + total2
    volume = length * math.log2(vocabulary) if vocabulary else 0.0
    difficulty = (n1 / 2.0) * (total2 / n2) if n2 else 0.0
    effort = difficulty * volume
    maintainability = max(
        0.0,
        (171.0 - 5.2 * math.log(max(volume, 1.0)) - 0.23 * cyclomatic
         - 16.2 * math.log(max(code_lines, 1))) * 100.0 / 171.0,
    )
    return {
        "product_halsteaddistinctoperators": n1,
        "product_halsteaddistinctoperands": n2,
        "product_halsteadtotaloperators": total1,
        "product_halsteadtotaloperands": total2,
        "product_halsteadvocabulary": vocabulary,
        "product_halsteadlength": length,
        "product_halsteadvol": volume,
        "product_halsteaddifficulty": difficulty,
        "product_halsteadeffort": effort,
        "product_halsteadmaintainidx": maintainability,
    }


def python_halstead(source: str, cyclomatic: int, code_lines: int) -> dict[str, float | int]:
    operators: list[str] = []
    operands: list[str] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type == tokenize.NAME:
                if token.string in {"True", "False", "None"}:
                    operands.append(token.string)
                else:
                    (operators if keyword.iskeyword(token.string) else operands).append(token.string)
            elif token.type in {tokenize.NUMBER, tokenize.STRING}:
                operands.append(token.string)
            elif token.type == tokenize.OP and token.string not in GROUPING_AND_SEPARATORS:
                operators.append(token.string)
    except (tokenize.TokenError, IndentationError):
        pass
    return halstead_from_tokens(operators, operands, cyclomatic, code_lines)


def ts_halstead(node: Node, source: bytes, cyclomatic: int, code_lines: int) -> dict[str, float | int]:
    operators: list[str] = []
    operands: list[str] = []
    for leaf in ts_leaf_nodes(node):
        if leaf.type == "comment":
            continue
        value = ts_text(leaf, source).strip()
        if not value:
            continue
        if leaf.type in TS_OPERAND_TYPES:
            operands.append(value)
        elif value in TS_KEYWORDS or (not leaf.is_named and value not in GROUPING_AND_SEPARATORS):
            operators.append(value)
    return halstead_from_tokens(operators, operands, cyclomatic, code_lines)


def py_children_without_nested(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield child


def py_walk_entity(node: ast.AST, include_root: bool = True) -> Iterator[ast.AST]:
    stack = [node]
    first = True
    while stack:
        current = stack.pop()
        if include_root or not first:
            yield current
        first = False
        stack.extend(reversed(list(py_children_without_nested(current))))


def py_is_docstring_stmt(node: ast.AST) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def py_statement_sets(node: ast.AST, *, whole_file: bool = False) -> tuple[set[ast.AST], set[ast.AST]]:
    nodes = list(ast.walk(node) if whole_file else py_walk_entity(node))
    docstrings: set[ast.AST] = set()
    for container in nodes:
        if not isinstance(container, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = getattr(container, "body", [])
        if body and py_is_docstring_stmt(body[0]):
            docstrings.add(body[0])
    declarations: set[ast.AST] = set()
    executable: set[ast.AST] = set()
    for item in nodes:
        if not isinstance(item, ast.stmt):
            continue
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            declarations.add(item)
        elif item not in docstrings:
            executable.add(item)
    return declarations, executable


def py_span_lines(nodes: Iterable[ast.AST]) -> set[int]:
    result: set[int] = set()
    for node in nodes:
        start = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", start)
        if start is not None:
            result.update(range(start, (end or start) + 1))
    return result


def py_declaration_lines(nodes: Iterable[ast.AST]) -> set[int]:
    """Lines occupied by declaration syntax, excluding declared bodies."""
    result: set[int] = set()
    for node in nodes:
        start = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", start)
        if start is None:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            decorators = getattr(node, "decorator_list", [])
            start = min([start] + [item.lineno for item in decorators])
            body = getattr(node, "body", [])
            if body:
                first_body = getattr(body[0], "lineno", start)
                end = max(start, first_body - 1)
                if first_body == getattr(node, "lineno", start):
                    end = start
        result.update(range(start, (end or start) + 1))
    return result


def py_decisions(node: ast.AST) -> int:
    count = 0
    for item in py_walk_entity(node):
        if isinstance(item, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp, ast.Assert)):
            count += 1
        elif isinstance(item, ast.BoolOp):
            count += max(0, len(item.values) - 1)
        elif isinstance(item, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            count += len(item.generators) + sum(len(gen.ifs) for gen in item.generators)
        elif isinstance(item, ast.Match):
            count += max(0, len(item.cases) - 1)
    return count


PY_NEST_TYPES = (
    ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar,
    ast.With, ast.AsyncWith, ast.Match,
)


def py_max_nesting(node: ast.AST) -> int:
    maximum = 0

    def visit(current: ast.AST, depth: int) -> None:
        nonlocal maximum
        nested = isinstance(current, PY_NEST_TYPES) or isinstance(current, ast.ExceptHandler)
        next_depth = depth + 1 if nested else depth
        maximum = max(maximum, next_depth)
        for child in py_children_without_nested(current):
            visit(child, next_depth)

    for child in py_children_without_nested(node):
        visit(child, 0)
    return maximum


def py_condition_alternatives(node: ast.AST | None) -> int:
    if node is None:
        return 1
    return 1 + sum(max(0, len(item.values) - 1) for item in ast.walk(node) if isinstance(item, ast.BoolOp))


def py_npath_sequence(statements: Sequence[ast.stmt]) -> int:
    result = 1
    for stmt in statements:
        result *= py_npath_stmt(stmt)
    return result


def py_npath_stmt(stmt: ast.stmt) -> int:
    if isinstance(stmt, ast.If):
        return py_condition_alternatives(stmt.test) * (
            py_npath_sequence(stmt.body) + (py_npath_sequence(stmt.orelse) if stmt.orelse else 1)
        )
    if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        condition = stmt.test if isinstance(stmt, ast.While) else None
        base = py_condition_alternatives(condition) * py_npath_sequence(stmt.body) + 1
        return base * (py_npath_sequence(stmt.orelse) if stmt.orelse else 1)
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        paths = py_npath_sequence(stmt.body) + sum(py_npath_sequence(h.body) for h in stmt.handlers)
        if stmt.orelse:
            paths *= py_npath_sequence(stmt.orelse)
        if stmt.finalbody:
            paths *= py_npath_sequence(stmt.finalbody)
        return max(1, paths)
    if isinstance(stmt, ast.Match):
        paths = sum(py_npath_sequence(case.body) for case in stmt.cases)
        has_catchall = any(isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None for case in stmt.cases)
        return max(1, paths + (0 if has_catchall else 1))
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return py_npath_sequence(stmt.body)
    # Nested declarations are one atomic declaration for the parent.
    return 1


def py_function_body(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    return list(node.body)


def py_direct_final_exit(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return bool(node.body and isinstance(node.body[-1], (ast.Return, ast.Raise)))


def py_information_flow(node: ast.FunctionDef | ast.AsyncFunctionDef, qualified_name: str) -> tuple[int, int, dict[str, Any]]:
    args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
    if node.args.vararg:
        args.append(node.args.vararg)
    if node.args.kwarg:
        args.append(node.args.kwarg)
    params = {arg.arg for arg in args if arg.arg not in {"self", "cls"}}
    all_param_names = {arg.arg for arg in args}
    bound = set(all_param_names)
    global_names: set[str] = set()
    call_names: set[str] = set()
    reads: set[str] = set()
    attribute_reads: set[str] = set()
    assigned_targets: set[str] = set()
    return_values = 0

    def dotted(expr: ast.AST) -> str:
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            prefix = dotted(expr.value)
            return f"{prefix}.{expr.attr}" if prefix else expr.attr
        return ""

    for item in py_walk_entity(node):
        if isinstance(item, (ast.Global, ast.Nonlocal)):
            global_names.update(item.names)
        elif isinstance(item, ast.Name):
            if isinstance(item.ctx, ast.Store):
                bound.add(item.id)
                assigned_targets.add(item.id)
            elif isinstance(item.ctx, ast.Load):
                reads.add(item.id)
        elif isinstance(item, ast.Attribute):
            name = dotted(item)
            if isinstance(item.ctx, ast.Load) and name:
                attribute_reads.add(name)
            elif isinstance(item.ctx, ast.Store) and name:
                assigned_targets.add(name)
        elif isinstance(item, ast.Call):
            name = dotted(item.func)
            if name and simple_name(name) != simple_name(qualified_name):
                call_names.add(name)
            if isinstance(item.func, ast.Attribute):
                base = dotted(item.func.value)
                if base:
                    assigned_targets.add(base)
        elif isinstance(item, ast.Return) and item.value is not None:
            return_values += 1
    # Callee root names are not external data inputs.
    callee_roots = {name.split(".", 1)[0] for name in call_names}
    external_reads = reads - bound - callee_roots - {"True", "False", "None"}
    external_attributes = attribute_reads - call_names
    mutated_external_or_param = (
        assigned_targets & (all_param_names | global_names | external_reads)
    ) | {target for target in assigned_targets if "." in target}
    inputs = len(params) + len(external_reads) + len(external_attributes)
    outputs = return_values + len(call_names) + len(mutated_external_or_param)
    return inputs, outputs, {
        "formal_inputs": sorted(params),
        "external_read_lower_bound": sorted(external_reads | external_attributes),
        "syntactic_callees": sorted(call_names),
        "mutated_output_targets": sorted(mutated_external_or_param),
        "return_value_sites": return_values,
    }


def python_candidates(
    tree: ast.Module, source: str, *, source_bytes: bytes | None = None,
    source_encoding: str = "utf-8",
) -> list[Candidate]:
    candidates: list[Candidate] = []
    raw = source_bytes if source_bytes is not None else source.encode("utf-8", errors="surrogatepass")
    mapper = PythonByteMapper(raw, source, source_encoding)

    def visit(body: Sequence[ast.stmt], prefix: list[str], class_prefix: list[str]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + [node.name], class_prefix + [node.name])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = ".".join(prefix + [node.name])
                class_q = ".".join(class_prefix)
                full = ast.get_source_segment(source, node) or ""
                body_source = "\n".join(ast.get_source_segment(source, stmt) or "" for stmt in node.body)
                decorators = list(node.decorator_list)
                start_line = min([node.lineno] + [decorator.lineno for decorator in decorators])
                if decorators:
                    first = min(decorators, key=lambda decorator: (decorator.lineno, decorator.col_offset))
                    start_column = max(0, first.col_offset - 1)  # include the leading '@'
                else:
                    start_column = node.col_offset
                start_byte = mapper.offset(start_line, start_column)
                end_byte = mapper.offset(
                    node.end_lineno or node.lineno, node.end_col_offset or 0,
                )
                authoritative = decode_python_entity(
                    raw[start_byte:end_byte], source_encoding,
                )
                candidates.append(Candidate(
                    node=node, body=node.body, kind="async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                    simple_name=node.name, qualified_name=q,
                    class_qualified_name=class_q, start_line=start_line,
                    end_line=node.end_lineno or node.lineno,
                    start_byte=start_byte, end_byte=end_byte,
                    normalized_full=normalized_python_tokens(full),
                    normalized_body=normalized_python_tokens(body_source),
                    normalized_authoritative=normalized_python_tokens(authoritative),
                ))
                visit(node.body, prefix + [node.name], class_prefix)

    visit(tree.body, [], [])
    return candidates


def python_class_nodes(tree: ast.Module) -> dict[str, ast.ClassDef]:
    result: dict[str, ast.ClassDef] = {}

    def visit(body: Sequence[ast.stmt], prefix: list[str]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                q = ".".join(prefix + [node.name])
                result[q] = node
                visit(node.body, prefix + [node.name])

    visit(tree.body, [])
    return result


def py_class_metrics(node: ast.ClassDef, source: str, profile: LineProfile) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    end = node.end_lineno or node.lineno
    span = profile_lines(source, python_comment_spans(source), start, end)
    # A class aggregate includes statements in its methods and nested members;
    # the physical class span includes them as well.
    declarations, executable = py_statement_sets(node, whole_file=True)
    decl_lines = py_declaration_lines(declarations)
    exec_lines = py_span_lines(executable)
    methods = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
    instance_fields: set[str] = set()
    for method in methods:
        for item in py_walk_entity(method):
            targets: list[ast.AST] = []
            if isinstance(item, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if isinstance(item, ast.Assign):
                    targets = list(item.targets)
                else:
                    targets = [item.target]
            for target in targets:
                for child in ast.walk(target):
                    if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name) and child.value.id == "self":
                        instance_fields.add(child.attr)
    # Explicit slots are instance storage declarations.  Dynamic assignments
    # through aliases/nonstandard receiver names, properties, and ordinary
    # class annotations are deliberately not guessed; the metric carries an
    # approximation status for Python.
    for statement in node.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        if not any(isinstance(target, ast.Name) and target.id == "__slots__" for target in targets):
            continue
        value = statement.value
        literals: list[ast.AST]
        if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            literals = list(value.elts)
        else:
            literals = [value] if value is not None else []
        for literal in literals:
            if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                instance_fields.add(literal.value)
    bases = [ast.unparse(base) for base in node.bases]
    leading = attached_comment_lines(profile, start)
    comment_count = len(span.comment_lines | leading)
    values = {
        "class_countline": span.total,
        "class_countlinecode": span.code,
        "class_countlinecodedecl": len(decl_lines & span.code_lines),
        "class_countlinecodeexe": len(exec_lines & span.code_lines),
        "class_countdeclmethod": len(methods),
        "class_countdeclinstancevariable": len(instance_fields),
        "class_countlinecomment": comment_count,
        "class_ratiocommenttocode": (comment_count / span.code) if span.code else None,
        "class_countclassbase": len(set(bases)),
    }
    statuses = {key: "ok" for key in values if values[key] is not None}
    statuses["class_countdeclinstancevariable"] = "syntactic_approximation_dynamic_python"
    if values["class_ratiocommenttocode"] is None:
        statuses["class_ratiocommenttocode"] = "undefined_zero_code_lines"
    diagnostics = {
        "diagnostic_class_declared_bases": sorted(set(bases)),
        "diagnostic_class_instance_fields": sorted(instance_fields),
        "diagnostic_python_instance_field_policy": (
            "literal self.<name> assignment plus literal __slots__; excludes "
            "receiver aliases, properties, and ordinary class annotations"
        ),
        "diagnostic_class_local_methods": sorted(method.name for method in methods),
    }
    return values, statuses, diagnostics


def extract_python(
    source: str, full_file: bool, request: Mapping[str, Any], *,
    source_bytes: bytes | None = None, source_encoding: str = "utf-8",
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    values = {metric: None for metric in FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS}
    statuses: dict[str, str] = {}
    diagnostics: dict[str, Any] = {}
    raw_source = source_bytes if source_bytes is not None else source.encode("utf-8", errors="surrogatepass")
    try:
        tree = ast.parse(source, type_comments=True)
    except (SyntaxError, UnicodeError, ValueError, TypeError) as exc:
        for metric in values:
            statuses[metric] = "parse_error"
        if not full_file:
            for metric in FILE_METRICS | CLASS_METRICS:
                statuses[metric] = "source_scope_insufficient"
        diagnostics["parser_error"] = f"{type(exc).__name__}: {exc}"
        diagnostics["parser_status"] = "parse_error"
        diagnostics["entity_match_status"] = "not_attempted_parse_error"
        return values, statuses, diagnostics

    diagnostics["parser_status"] = "ok"
    comments = python_comment_spans(source)
    whole_profile = profile_lines(source, comments)
    try:
        candidates = python_candidates(
            tree, source, source_bytes=raw_source, source_encoding=source_encoding,
        )
    except ValueError as exc:
        for metric in values:
            statuses[metric] = "source_byte_mapping_error"
        if not full_file:
            for metric in FILE_METRICS | CLASS_METRICS:
                statuses[metric] = "source_scope_insufficient"
        diagnostics["parser_error"] = f"{type(exc).__name__}: {exc}"
        diagnostics["parser_status"] = "source_byte_mapping_error"
        diagnostics["entity_match_status"] = "not_attempted_source_byte_mapping_error"
        return values, statuses, diagnostics
    snippet = clean(request.get("faulty_code") or request.get("entity_source") or request.get("snippet"))
    match = match_candidate(
        candidates,
        requested_name=clean(request.get("function_name") or request.get("method_name") or request.get("entity_name")),
        requested_qualified=clean(request.get("entity_qualified_name")),
        requested_class=requested_class_hint(request),
        snippet_tokens=normalized_python_tokens(snippet) if snippet else tuple(),
        language="python",
    )
    diagnostics.update({
        "entity_match_status": match.status,
        "entity_match_evidence": match.evidence,
        "entity_candidate_count": match.candidate_count,
    })

    # File metrics require actual file scope; a function snippet is not a file.
    if full_file:
        declarations, executable = py_statement_sets(tree, whole_file=True)
        functions = candidates
        top_level_exec = [stmt for stmt in tree.body if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        file_paths = sum(py_npath_sequence(candidate.node.body) for candidate in functions)
        if top_level_exec:
            file_paths += py_npath_sequence(top_level_exec)
        if source and file_paths == 0:
            file_paths = 1
        file_cyclomatic = sum(1 + py_decisions(candidate.node) for candidate in functions)
        top_module = ast.Module(body=top_level_exec, type_ignores=[])
        file_cyclomatic += py_decisions(top_module)
        file_max_nesting = max(
            [py_max_nesting(candidate.node) for candidate in functions]
            + [py_max_nesting(top_module)]
        )
        file_values = {
            "file_countline": whole_profile.total,
            "file_countlineblank": whole_profile.blank,
            "file_countlinecode": whole_profile.code,
            "file_countlinecomment": whole_profile.comment,
            "file_countstmtdecl": len(declarations),
            "file_countstmtexe": len(executable),
            "file_countstmt": len(declarations | executable),
            "file_cyclomatic": file_cyclomatic,
            "file_maxnesting": file_max_nesting,
            "file_countpath": file_paths,
            "file_countpathlog": half_up_log10(file_paths),
            "file_ratiocommenttocode": (whole_profile.comment / whole_profile.code) if whole_profile.code else None,
        }
        values.update(file_values)
        for metric, value in file_values.items():
            statuses[metric] = "ok" if value is not None else "undefined_zero_code_lines"
    else:
        for metric in FILE_METRICS:
            statuses[metric] = "source_scope_insufficient"

    if match.candidate is None:
        for metric in FUNCTION_METRICS:
            statuses[metric] = match.status
        for metric in CLASS_METRICS:
            statuses[metric] = match.status
        return values, statuses, diagnostics

    candidate = match.candidate
    node = candidate.node
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    start, end = candidate.start_line, candidate.end_line
    entity_source = decode_python_entity(
        raw_source[candidate.start_byte:candidate.end_byte], source_encoding,
    )
    span = profile_lines(source, comments, start, end)
    declarations, executable = py_statement_sets(node)
    decl_lines = py_declaration_lines(declarations)
    exec_lines = py_span_lines(executable)
    cyclomatic = 1 + py_decisions(node)
    npath = py_npath_sequence(node.body)
    exits = sum(isinstance(item, (ast.Return, ast.Raise, ast.Break, ast.Continue)) for item in py_walk_entity(node))
    inputs, outputs, flow_diagnostics = py_information_flow(node, candidate.qualified_name)
    leading = attached_comment_lines(whole_profile, start)
    comment_with_before = len(span.comment_lines | leading)
    product_values: dict[str, Any] = {
        "product_cyclomatic": cyclomatic,
        "product_maxnesting": py_max_nesting(node),
        "product_countpath": npath,
        "product_countpathlog": half_up_log10(npath),
        "product_countline": span.total,
        "product_loc": span.code,
        "product_countlineblank": span.blank,
        "product_countlinecodedecl": len(decl_lines & span.code_lines),
        "product_countlinecodeexe": len(exec_lines & span.code_lines),
        "product_countlinecomment": span.comment,
        "product_countstmtdecl": len(declarations),
        "product_countstmtexe": len(executable),
        "product_countstmt": len(declarations | executable),
        "product_countinput": inputs,
        "product_countoutput": outputs,
        "product_countexit": exits,
        "product_countearlyexit": max(0, exits - (1 if py_direct_final_exit(node) else 0)),
        "product_ratiocommenttocode": (span.comment / span.code) if span.code else None,
        "product_countlinecommentwithbefore": comment_with_before,
        "product_ratiocommentswithbeforetocode": (comment_with_before / span.code) if span.code else None,
        "product_pymaxindent": max(
            [len(line.expandtabs(8)) - len(line.expandtabs(8).lstrip(" "))
             for line in entity_source.splitlines() if line.strip() and not line.lstrip().startswith("#")]
            or [0]
        ),
        "product_pymagicnumbers": sum(
            isinstance(item, ast.Constant) and isinstance(item.value, (int, float, complex))
            and not isinstance(item.value, bool) and item.value not in {-1, 0, 1}
            for item in py_walk_entity(node)
        ),
    }
    product_values.update(python_halstead(entity_source, cyclomatic, span.code))
    values.update(product_values)
    for metric, value in product_values.items():
        if value is None:
            statuses[metric] = "undefined_zero_code_lines"
        elif metric in {"product_countinput", "product_countoutput"}:
            statuses[metric] = "syntactic_approximation_unresolved_symbols"
        else:
            statuses[metric] = "ok"
    for metric in {"product_fan_in", "product_fan_out"}:
        statuses[metric] = "project_index_required"
    statuses["product_componentreuse"] = "project_index_required"
    diagnostics.update(flow_diagnostics)
    diagnostics["matched_entity_qualified_name"] = candidate.qualified_name
    diagnostics["matched_enclosing_class_qualified_name"] = candidate.class_qualified_name
    diagnostics["matched_entity_start_line"] = start
    diagnostics["matched_entity_end_line"] = end
    diagnostics["matched_entity_start_byte"] = candidate.start_byte
    diagnostics["matched_entity_end_byte"] = candidate.end_byte

    requested_class = canonical_name(
        request.get("enclosing_class_qualified_name") or request.get("class_name")
    )
    if not candidate.class_qualified_name and not requested_class:
        for metric in CLASS_METRICS:
            statuses[metric] = "not_applicable"
    elif not full_file:
        for metric in CLASS_METRICS:
            statuses[metric] = "source_scope_insufficient"
    else:
        classes = python_class_nodes(tree)
        class_node = classes.get(candidate.class_qualified_name)
        if class_node is None:
            for metric in CLASS_METRICS:
                statuses[metric] = "class_declaration_not_in_file"
        else:
            class_values, class_statuses, class_diagnostics = py_class_metrics(class_node, source, whole_profile)
            values.update(class_values)
            statuses.update(class_statuses)
            diagnostics.update(class_diagnostics)
            for metric in PROJECT_CLASS_METRICS:
                statuses[metric] = "project_index_required"
    return values, statuses, diagnostics


def ts_declaration_name(node: Node, source: bytes) -> str:
    direct = node.child_by_field_name("name")
    if direct is not None:
        return ts_text(direct, source)
    declarator = node.child_by_field_name("declarator")
    if declarator is None:
        return ""
    current = declarator
    while True:
        child = current.child_by_field_name("declarator")
        if child is None:
            break
        current = child
    if current.type in TS_IDENTIFIER_TYPES or "identifier" in current.type:
        return ts_text(current, source)
    named = [leaf for leaf in ts_leaf_nodes(declarator) if leaf.type in TS_IDENTIFIER_TYPES]
    return ts_text(named[-1], source) if named else ""


def ts_ancestor(node: Node, types: set[str]) -> Node | None:
    current = node.parent
    while current is not None:
        if current.type in types:
            return current
        current = current.parent
    return None


def ts_class_name(node: Node, source: bytes) -> str:
    name = node.child_by_field_name("name")
    return ts_text(name, source) if name is not None else ""


def ts_namespace_parts(node: Node, source: bytes) -> list[str]:
    parts: list[str] = []
    current = node.parent
    while current is not None:
        if current.type == "namespace_definition":
            name = current.child_by_field_name("name")
            if name is not None:
                parts.append(ts_text(name, source))
        current = current.parent
    return list(reversed(parts))


def ts_package_prefix(root: Node, source: bytes) -> list[str]:
    for node in root.children:
        if node.type == "package_declaration":
            value = ts_text(node, source)
            value = re.sub(r"^\s*package\s+|\s*;\s*$", "", value)
            return [value] if value else []
    return []


def ts_declared_class_names(root: Node, source: bytes, language: str) -> set[str]:
    package = ts_package_prefix(root, source) if language == "java" else []
    result: set[str] = set()
    for node in walk_ts(root):
        if node.type not in TS_CLASS_TYPES[language]:
            continue
        ancestors: list[Node] = []
        current = node.parent
        while current is not None:
            if current.type in TS_CLASS_TYPES[language]:
                ancestors.append(current)
            current = current.parent
        ancestors.reverse()
        class_parts = [
            ts_class_name(item, source) for item in ancestors + [node]
            if ts_class_name(item, source)
        ]
        namespaces = ts_namespace_parts(node, source) if language == "cpp" else []
        qualified = canonical_name(".".join(package + namespaces + class_parts))
        if qualified:
            result.add(qualified)
    return result


def ts_declared_namespace_names(root: Node, source: bytes) -> set[str]:
    result: set[str] = set()
    for node in walk_ts(root):
        if node.type != "namespace_definition":
            continue
        name = node.child_by_field_name("name")
        own = canonical_name(ts_text(name, source)) if name is not None else ""
        parent_parts = ts_namespace_parts(node, source)
        qualified = canonical_name(".".join(parent_parts + ([own] if own else [])))
        if qualified:
            result.add(qualified)
    return result


def ts_function_candidates(root: Node, source: bytes, language: str) -> list[Candidate]:
    candidates: list[Candidate] = []
    package = ts_package_prefix(root, source) if language == "java" else []
    declared_classes = ts_declared_class_names(root, source, language)
    declared_namespaces = ts_declared_namespace_names(root, source) if language == "cpp" else set()
    for node in walk_ts(root):
        if node.type not in TS_FUNCTION_TYPES[language]:
            continue
        raw_name = ts_declaration_name(node, source)
        normalized_raw = canonical_name(raw_name)
        class_nodes: list[Node] = []
        current = node.parent
        while current is not None:
            if current.type in TS_CLASS_TYPES[language]:
                class_nodes.append(current)
            current = current.parent
        class_nodes.reverse()
        class_parts = [ts_class_name(item, source) for item in class_nodes if ts_class_name(item, source)]
        namespace_parts = ts_namespace_parts(node, source) if language in {"c", "cpp"} else []
        prefix = package + namespace_parts + class_parts
        name_parts = normalized_raw.split(".") if normalized_raw else []
        if language == "cpp" and not class_parts and len(name_parts) > 1:
            raw_scope = name_parts[:-1]
            lexical_namespace = canonical_name(".".join(namespace_parts)).split(".") if namespace_parts else []
            if lexical_namespace and raw_scope[:len(lexical_namespace)] == lexical_namespace:
                declaring_scope = raw_scope
            else:
                declaring_scope = lexical_namespace + raw_scope
            scope_q = canonical_name(".".join(declaring_scope))
            qualified = canonical_name(".".join(declaring_scope + [name_parts[-1]]))
            # A known namespace-qualified free function has no enclosing class.
            # Otherwise a scoped definition denotes a class member; absence of
            # the declaration is retained for an explicit terminal class status.
            class_q = "" if scope_q in declared_namespaces and scope_q not in declared_classes else scope_q
        else:
            qualified = canonical_name(".".join(prefix + name_parts))
            class_q = canonical_name(".".join(package + namespace_parts + class_parts)) if class_parts else ""
        body = node.child_by_field_name("body")
        candidates.append(Candidate(
            node=node, body=body, kind=node.type,
            simple_name=simple_name(normalized_raw), qualified_name=qualified,
            class_qualified_name=class_q, start_line=node.start_point.row + 1,
            end_line=max(node.start_point.row + 1, node.end_point.row + (0 if node.end_point.column == 0 else 1)),
            start_byte=node.start_byte, end_byte=node.end_byte,
            normalized_full=normalized_ts_tokens(node, source),
            normalized_body=normalized_ts_tokens(body, source) if body is not None else tuple(),
            normalized_authoritative=normalized_ts_tokens(node, source),
        ))
    return candidates


def ts_find_requested_class(
    root: Node, source: bytes, language: str, requested_class: str,
) -> tuple[Node | None, str]:
    """Resolve a class declaration by exact qualified or unique simple name."""
    target = canonical_name(requested_class)
    if not target:
        return None, "class_not_requested"
    package = ts_package_prefix(root, source) if language == "java" else []
    entries: list[tuple[str, Node]] = []
    for node in walk_ts(root):
        if node.type not in TS_CLASS_TYPES[language]:
            continue
        ancestors: list[Node] = []
        current = node.parent
        while current is not None:
            if current.type in TS_CLASS_TYPES[language]:
                ancestors.append(current)
            current = current.parent
        ancestors.reverse()
        names = [ts_class_name(item, source) for item in ancestors + [node]]
        namespaces = ts_namespace_parts(node, source) if language == "cpp" else []
        qualified = canonical_name(".".join(package + namespaces + [name for name in names if name]))
        entries.append((qualified, node))
    exact = [node for qualified, node in entries if qualified == target]
    if len(exact) == 1:
        return exact[0], "class_qualified_name"
    if len(exact) > 1:
        return None, "ambiguous_class_declaration"
    if "." not in target:
        simple = [node for qualified, node in entries if simple_name(qualified) == target]
        if len(simple) == 1:
            return simple[0], "unique_simple_class_name"
        if len(simple) > 1:
            return None, "ambiguous_class_declaration"
    return None, "class_declaration_not_in_file"


def ts_descendants_entity(node: Node, language: str) -> Iterator[Node]:
    stops = TS_FUNCTION_TYPES[language] | TS_CLASS_TYPES[language] | {"lambda_expression"}
    yield node
    stack = list(reversed(node.children))
    while stack:
        current = stack.pop()
        if current.type in stops:
            continue
        yield current
        stack.extend(reversed(current.children))


def ts_binary_operator(node: Node, source: bytes) -> str:
    operator = node.child_by_field_name("operator")
    if operator is not None:
        return ts_text(operator, source)
    for child in node.children:
        value = ts_text(child, source)
        if value in {"&&", "||"}:
            return value
    return ""


def ts_is_nondefault_case(node: Node, source: bytes) -> bool:
    if node.type not in {"case_statement", "switch_label", "switch_rule"}:
        return False
    return not ts_text(node, source).lstrip().startswith("default")


def ts_decisions(node: Node, source: bytes, language: str, *, entity_scope: bool = True) -> int:
    nodes = ts_descendants_entity(node, language) if entity_scope else walk_ts(node)
    result = 0
    for item in nodes:
        if item is node:
            continue
        if item.type in TS_CONTROL_TYPES:
            result += 1
        elif ts_is_nondefault_case(item, source):
            result += 1
        elif item.type == "binary_expression" and ts_binary_operator(item, source) in {"&&", "||"}:
            result += 1
    return result


def ts_max_nesting(node: Node, language: str, *, entity_scope: bool = True) -> int:
    maximum = 0
    stops = TS_FUNCTION_TYPES[language] | TS_CLASS_TYPES[language] | {"lambda_expression"}

    def visit(current: Node, depth: int, is_root: bool = False) -> None:
        nonlocal maximum
        if not is_root and entity_scope and current.type in stops:
            return
        next_depth = depth + 1 if current.type in TS_NEST_TYPES else depth
        maximum = max(maximum, next_depth)
        for child in current.children:
            visit(child, next_depth)

    for child in node.children:
        visit(child, 0)
    return maximum


def ts_condition_alternatives(node: Node | None, source: bytes) -> int:
    if node is None:
        return 1
    return 1 + sum(
        item.type == "binary_expression" and ts_binary_operator(item, source) in {"&&", "||"}
        for item in walk_ts(node)
    )


def ts_named_body_children(node: Node | None) -> list[Node]:
    if node is None:
        return []
    return [child for child in node.named_children if child.type not in {"comment"}]


def ts_npath_sequence(nodes: Sequence[Node], source: bytes, language: str) -> int:
    result = 1
    for node in nodes:
        result *= ts_npath_node(node, source, language)
    return result


def ts_npath_node(node: Node, source: bytes, language: str) -> int:
    if node.type == "if_statement":
        condition = node.child_by_field_name("condition")
        then = node.child_by_field_name("consequence")
        otherwise = node.child_by_field_name("alternative")
        return ts_condition_alternatives(condition, source) * (
            ts_npath_node(then, source, language) + (ts_npath_node(otherwise, source, language) if otherwise else 1)
        )
    if node.type in {"for_statement", "range_based_for_statement", "enhanced_for_statement", "while_statement", "do_statement"}:
        condition = node.child_by_field_name("condition")
        body = node.child_by_field_name("body")
        return ts_condition_alternatives(condition, source) * ts_npath_node(body, source, language) + 1
    if node.type in {"compound_statement", "block", "declaration_list", "class_body", "field_declaration_list"}:
        return ts_npath_sequence(ts_named_body_children(node), source, language)
    if node.type in {"else_clause", "catch_clause", "finally_clause"}:
        children = ts_named_body_children(node)
        # Catch parameters and exception types each contribute one and do not
        # alter the product, while the body retains its branch structure.
        return ts_npath_sequence(children, source, language)
    if node.type in {"switch_statement", "switch_expression"}:
        body = node.child_by_field_name("body")
        cases = [
            item for item in walk_ts(body)
            if item.type in {"case_statement", "switch_rule", "switch_block_statement_group"}
        ] if body else []
        if not cases:
            return 1
        paths = sum(ts_npath_sequence(ts_named_body_children(case), source, language) for case in cases)
        has_default = any(ts_text(case, source).lstrip().startswith("default") for case in cases)
        return max(1, paths + (0 if has_default else 1))
    if node.type == "try_statement":
        body = node.child_by_field_name("body")
        handlers = [child for child in node.named_children if child.type == "catch_clause"]
        finally_nodes = [child for child in node.named_children if child.type == "finally_clause"]
        paths = ts_npath_node(body, source, language) + sum(ts_npath_node(h, source, language) for h in handlers)
        for final in finally_nodes:
            paths *= ts_npath_node(final, source, language)
        return max(1, paths)
    if node.type in TS_FUNCTION_TYPES[language] or node.type in TS_CLASS_TYPES[language] or node.type == "lambda_expression":
        return 1
    return 1


def ts_statement_sets(node: Node, language: str, *, entity_scope: bool) -> tuple[set[Node], set[Node]]:
    iterator = ts_descendants_entity(node, language) if entity_scope else walk_ts(node)
    declarations: set[Node] = set()
    executable: set[Node] = set()
    for item in iterator:
        if item.type in TS_DECL_TYPES:
            declarations.add(item)
            if item.type in {"declaration", "field_declaration", "local_variable_declaration"}:
                initialized = any(
                    child.type == "init_declarator"
                    or (
                        child.type == "variable_declarator"
                        and child.child_by_field_name("value") is not None
                    )
                    for child in walk_ts(item)
                )
                if initialized:
                    executable.add(item)
        if item.type in TS_EXEC_TYPES:
            executable.add(item)
    return declarations, executable


def ts_span_lines(nodes: Iterable[Node]) -> set[int]:
    result: set[int] = set()
    for node in nodes:
        start = node.start_point.row + 1
        end = node.end_point.row + (0 if node.end_point.column == 0 else 1)
        result.update(range(start, max(start, end) + 1))
    return result


def ts_declaration_lines(nodes: Iterable[Node]) -> set[int]:
    """Declaration-token lines without charging the entire declared body."""
    result: set[int] = set()
    body_bearing = TS_DECL_TYPES & {
        "function_definition", "method_declaration", "constructor_declaration",
        "class_declaration", "interface_declaration", "enum_declaration",
        "record_declaration", "class_specifier", "struct_specifier",
        "union_specifier",
    }
    for node in nodes:
        start = node.start_point.row + 1
        if node.type in body_bearing:
            body = node.child_by_field_name("body")
            if body is not None:
                end = body.start_point.row + 1
            else:
                end = node.end_point.row + (0 if node.end_point.column == 0 else 1)
        else:
            end = node.end_point.row + (0 if node.end_point.column == 0 else 1)
        result.update(range(start, max(start, end) + 1))
    return result


def ts_parameter_names(node: Node, source: bytes) -> set[str]:
    parameters = node.child_by_field_name("parameters")
    if parameters is None:
        declarator = node.child_by_field_name("declarator")
        if declarator is not None:
            parameters = next((item for item in walk_ts(declarator) if "parameter_list" in item.type or item.type == "formal_parameters"), None)
    if parameters is None:
        return set()
    result: set[str] = set()
    for parameter in walk_ts(parameters):
        if parameter.type in {"parameter_declaration", "formal_parameter", "spread_parameter", "optional_parameter_declaration"}:
            name = parameter.child_by_field_name("name") or parameter.child_by_field_name("declarator")
            if name is not None:
                identifiers = [leaf for leaf in ts_leaf_nodes(name) if leaf.type in {"identifier", "field_identifier"}]
                if identifiers:
                    result.add(ts_text(identifiers[-1], source))
    return result


def ts_callee_name(call: Node, source: bytes) -> str:
    function = call.child_by_field_name("function") or call.child_by_field_name("name")
    if function is None and call.named_children:
        function = call.named_children[0]
    return canonical_name(ts_text(function, source)) if function is not None else ""


def ts_information_flow(node: Node, source: bytes, language: str, qualified_name: str) -> tuple[int, int, dict[str, Any]]:
    params = ts_parameter_names(node, source)
    bound = set(params)
    reads: set[str] = set()
    callees: set[str] = set()
    assigned: set[str] = set()
    excluded_read_nodes: set[Node] = set()
    return_values = 0
    nodes = list(ts_descendants_entity(node, language))
    for item in nodes:
        if item.type in {"declaration", "local_variable_declaration"}:
            for declarator in [n for n in walk_ts(item) if n.type in {"init_declarator", "variable_declarator"}]:
                name = declarator.child_by_field_name("declarator") or declarator.child_by_field_name("name")
                if name is not None:
                    ids = [leaf for leaf in ts_leaf_nodes(name) if leaf.type in {"identifier", "field_identifier"}]
                    if ids:
                        bound.add(ts_text(ids[-1], source))
        elif item.type in {"call_expression", "method_invocation", "object_creation_expression"}:
            name = ts_callee_name(item, source)
            if name and simple_name(name) != simple_name(qualified_name):
                callees.add(name)
            function = item.child_by_field_name("function") or item.child_by_field_name("name")
            if function is None and item.named_children:
                function = item.named_children[0]
            if function is not None:
                excluded_read_nodes.update(
                    leaf for leaf in ts_leaf_nodes(function)
                    if leaf.type in {"identifier", "field_identifier"}
                )
        elif item.type == "return_statement" and item.named_children:
            return_values += 1
        elif item.type in {"assignment_expression", "update_expression"}:
            left = item.child_by_field_name("left") or item.child_by_field_name("argument")
            if left is not None:
                assigned.update(ts_text(leaf, source) for leaf in ts_leaf_nodes(left) if leaf.type in {"identifier", "field_identifier"})
    for leaf in ts_leaf_nodes(node, stop_types=(TS_FUNCTION_TYPES[language] | TS_CLASS_TYPES[language] | {"lambda_expression"})):
        if leaf.type not in {"identifier", "field_identifier"}:
            continue
        if leaf in excluded_read_nodes:
            continue
        parent = leaf.parent
        value = ts_text(leaf, source)
        if parent is not None and parent.type in {
            "function_declarator", "parameter_declaration", "formal_parameter",
            "type_identifier", "scoped_type_identifier", "field_declaration",
        }:
            continue
        if parent is not None and parent.type in {"call_expression", "method_invocation"}:
            continue
        reads.add(value)
    callee_roots = {name.split(".", 1)[0] for name in callees}
    external = reads - bound - callee_roots - {"this", "super", simple_name(qualified_name)}
    mutated = assigned & (params | external)
    inputs = len(params) + len(external)
    outputs = return_values + len(callees) + len(mutated)
    return inputs, outputs, {
        "formal_inputs": sorted(params), "external_read_lower_bound": sorted(external),
        "syntactic_callees": sorted(callees), "mutated_output_targets": sorted(mutated),
        "return_value_sites": return_values,
    }


def ts_direct_final_exit(body: Node | None) -> bool:
    if body is None:
        return False
    children = [child for child in body.named_children if child.type != "comment"]
    return bool(children and children[-1].type in {"return_statement", "throw_statement"})


def ts_immediate_class_bases(node: Node, source: bytes, language: str) -> list[str]:
    base_nodes: list[Node] = []
    if language == "java":
        for field in ("superclass", "interfaces"):
            part = node.child_by_field_name(field)
            if part is None:
                continue
            containers = [child for child in part.named_children if child.type != "annotation"]
            if len(containers) == 1 and containers[0].type in {
                "type_list", "interface_type_list",
            }:
                containers = [
                    child for child in containers[0].named_children
                    if child.type != "annotation"
                ]
            base_nodes.extend(containers)
    else:
        clause = next((child for child in node.children if child.type == "base_class_clause"), None)
        if clause is not None:
            base_nodes.extend(
                child for child in clause.named_children
                if child.type not in {"access_specifier", "attribute_specifier"}
            )

    def erased_identity(raw: str) -> str:
        without_annotations = re.sub(r"@[A-Za-z_$][\w$]*(?:\([^)]*\))?\s*", "", raw)
        without_modifiers = re.sub(
            r"\b(?:public|protected|private|virtual|extends|implements)\b", " ",
            without_annotations,
        )
        result: list[str] = []
        depth = 0
        for char in without_modifiers:
            if char == "<":
                depth += 1
            elif char == ">" and depth:
                depth -= 1
            elif depth == 0:
                result.append(char)
        return canonical_name("".join(result).strip())

    bases = [erased_identity(ts_text(base, source)) for base in base_nodes]
    return sorted(set(base for base in bases if base))


def ts_direct_class_methods(node: Node, language: str) -> list[Node]:
    methods = [
        item for item in walk_ts(node)
        if item.type in TS_FUNCTION_TYPES[language]
        and ts_ancestor(item, TS_CLASS_TYPES[language]) == node
    ]
    if language == "cpp":
        for item in walk_ts(node):
            if item.type != "function_declarator":
                continue
            if ts_ancestor(item, TS_CLASS_TYPES[language]) != node:
                continue
            # A function declarator inside a function definition is already
            # represented by that definition, not a second method.
            current = item.parent
            inside_definition = False
            while current is not None and current != node:
                if current.type == "function_definition":
                    inside_definition = True
                    break
                current = current.parent
            if not inside_definition:
                methods.append(item)
    return methods


def ts_instance_fields(node: Node, source: bytes, language: str) -> list[str]:
    fields: set[str] = set()
    for item in walk_ts(node):
        if item.type != "field_declaration" or ts_ancestor(item, TS_CLASS_TYPES[language]) != node:
            continue
        if any(child.type == "function_declarator" for child in walk_ts(item)):
            continue
        raw = ts_text(item, source)
        if re.search(r"\bstatic\b", raw):
            continue
        declarators = list(item.children_by_field_name("declarator"))
        if not declarators and language == "java":
            declarators = [
                child for child in item.named_children
                if child.type == "variable_declarator"
            ]
        for declarator in declarators:
            if any(child.type == "function_declarator" for child in walk_ts(declarator)):
                continue
            ids = [
                leaf for leaf in ts_leaf_nodes(declarator)
                if leaf.type in {"identifier", "field_identifier"}
            ]
            if ids:
                name = ts_text(ids[-1], source)
                if name:
                    fields.add(name)
    return sorted(fields)


def ts_class_metrics(node: Node, source_text: str, source: bytes, root_profile: LineProfile, language: str) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    start = node.start_point.row + 1
    end = node.end_point.row + (0 if node.end_point.column == 0 else 1)
    span = profile_lines(source_text, ts_comment_spans(node), start, end)
    declarations, executable = ts_statement_sets(node, language, entity_scope=False)
    decl_lines = ts_declaration_lines(declarations)
    exec_lines = ts_span_lines(executable)
    methods = ts_direct_class_methods(node, language)
    fields = ts_instance_fields(node, source, language)
    bases = ts_immediate_class_bases(node, source, language)
    leading = attached_comment_lines(root_profile, start)
    comments = len(span.comment_lines | leading)
    values = {
        "class_countline": span.total,
        "class_countlinecode": span.code,
        "class_countlinecodedecl": len(decl_lines & span.code_lines),
        "class_countlinecodeexe": len(exec_lines & span.code_lines),
        "class_countdeclmethod": len(methods),
        "class_countdeclinstancevariable": len(fields),
        "class_countlinecomment": comments,
        "class_ratiocommenttocode": (comments / span.code) if span.code else None,
        "class_countclassbase": len(bases),
    }
    statuses = {metric: ("ok" if value is not None else "undefined_zero_code_lines") for metric, value in values.items()}
    diagnostics = {
        "diagnostic_class_declared_bases": bases,
        "diagnostic_class_instance_fields": fields,
        "diagnostic_class_local_methods": sorted(ts_declaration_name(method, source) for method in methods),
    }
    return values, statuses, diagnostics


def extract_tree_sitter(
    source_text: str, language: str, full_file: bool,
    request: Mapping[str, Any], *, source_bytes: bytes | None = None,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    values = {metric: None for metric in FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS}
    statuses: dict[str, str] = {}
    diagnostics: dict[str, Any] = {}
    source = source_bytes if source_bytes is not None else source_text.encode("utf-8", errors="surrogatepass")
    parser = TS_PARSERS[language]
    tree = parser.parse(source)
    root = tree.root_node
    parse_status = "parsed_with_recovery" if root.has_error else "ok"
    diagnostics["parser_status"] = parse_status
    comments = ts_comment_spans(root)
    whole_profile = profile_lines(source_text, comments)
    candidates = ts_function_candidates(root, source, language)
    snippet = clean(request.get("faulty_code") or request.get("entity_source") or request.get("snippet"))
    # Parse the snippet independently only to obtain its comment-free tokens.
    snippet_tokens: tuple[str, ...] = tuple()
    if snippet:
        snippet_tree = parser.parse(snippet.encode("utf-8", errors="surrogatepass"))
        snippet_candidates = ts_function_candidates(snippet_tree.root_node, snippet.encode("utf-8", errors="surrogatepass"), language)
        snippet_tokens = snippet_candidates[0].normalized_full if len(snippet_candidates) == 1 else normalized_ts_tokens(snippet_tree.root_node, snippet.encode("utf-8", errors="surrogatepass"))
    match = match_candidate(
        candidates,
        requested_name=clean(request.get("function_name") or request.get("method_name") or request.get("entity_name")),
        requested_qualified=clean(request.get("entity_qualified_name")),
        requested_class=requested_class_hint(request),
        snippet_tokens=snippet_tokens,
        language=language,
    )
    if (
        language == "java" and snippet
        and match.status == "entity_evidence_conflict"
        and match.evidence == "supplied_snippet_matches_no_candidate"
    ):
        recovered = match_java_artifact_whitespace_elision(
            candidates, source=source, snippet=snippet,
            requested_name=clean(
                request.get("function_name") or request.get("method_name")
                or request.get("entity_name")
            ),
            requested_qualified=clean(request.get("entity_qualified_name")),
            requested_class=requested_class_hint(request),
        )
        if recovered is not None:
            match = recovered
    if (
        full_file and not root.has_error and snippet
        and match.status == "entity_evidence_conflict"
    ):
        original_match = match
        identifier_only = match_identifier_only_source_entity(
            candidates,
            requested_name=clean(
                request.get("function_name") or request.get("method_name")
                or request.get("entity_name")
            ),
            requested_qualified=clean(request.get("entity_qualified_name")),
            requested_class=requested_class_hint(request), language=language,
        )
        if identifier_only is not None:
            match = identifier_only
            diagnostics.update({
                "strict_full_source_match_status": original_match.status,
                "strict_full_source_match_evidence": original_match.evidence,
            })
    if root.has_error and match.candidate is not None:
        exact_source_evidence = (
            "exact_normalized_tokens" in match.evidence
            or "exact_whitespace_elided_source" in match.evidence
        )
        if not exact_source_evidence:
            match = Match(
                None, "recovery_requires_exact_token_evidence",
                "parse_recovery_can_hide_name_candidates", match.candidate_count,
            )
        elif match.candidate.node.has_error:
            match.status = "matched_partial_parse_recovery"
            match.evidence += "+entity_scope_contains_parse_error"
    diagnostics.update({
        "entity_match_status": match.status,
        "entity_match_evidence": match.evidence,
        "entity_candidate_count": match.candidate_count,
    })

    if full_file:
        declarations, executable = ts_statement_sets(root, language, entity_scope=False)
        file_paths = 0
        for candidate in candidates:
            file_paths += ts_npath_node(candidate.body, source, language) if candidate.body is not None else 1
        # Top-level execution is uncommon for Java/C++, but global initializers
        # and C statements under parser recovery still have one sequential path.
        top_exec = [
            child for child in root.named_children
            if child.type not in TS_FUNCTION_TYPES[language] | TS_CLASS_TYPES[language]
            and child.type in TS_EXEC_TYPES
        ]
        if top_exec:
            file_paths += ts_npath_sequence(top_exec, source, language)
        if source_text and file_paths == 0:
            file_paths = 1
        file_cyclomatic = sum(1 + ts_decisions(candidate.node, source, language) for candidate in candidates)
        top_decisions = 0
        for child in root.named_children:
            if child.type in TS_FUNCTION_TYPES[language] | TS_CLASS_TYPES[language]:
                continue
            top_decisions += ts_decisions(child, source, language, entity_scope=True)
        file_cyclomatic += top_decisions
        file_values = {
            "file_countline": whole_profile.total,
            "file_countlineblank": whole_profile.blank,
            "file_countlinecode": whole_profile.code,
            "file_countlinecomment": whole_profile.comment,
            "file_countstmtdecl": len(declarations),
            "file_countstmtexe": len(executable),
            "file_countstmt": len(declarations | executable),
            "file_cyclomatic": file_cyclomatic,
            "file_maxnesting": ts_max_nesting(root, language, entity_scope=False),
            "file_countpath": file_paths,
            "file_countpathlog": half_up_log10(file_paths),
            "file_ratiocommenttocode": (whole_profile.comment / whole_profile.code) if whole_profile.code else None,
        }
        values.update(file_values)
        for metric, value in file_values.items():
            if value is None:
                statuses[metric] = "undefined_zero_code_lines"
            elif root.has_error and metric not in {"file_countline", "file_countlineblank"}:
                statuses[metric] = "parsed_with_recovery"
            else:
                statuses[metric] = "ok"
    else:
        for metric in FILE_METRICS:
            statuses[metric] = "source_scope_insufficient"

    if match.candidate is None:
        for metric in FUNCTION_METRICS:
            statuses[metric] = match.status
        for metric in CLASS_METRICS:
            statuses[metric] = match.status
        for metric in PYTHON_ONLY_METRICS:
            statuses[metric] = "not_applicable"
        if language == "c":
            for metric in CLASS_METRICS:
                statuses[metric] = "not_applicable"
        return values, statuses, diagnostics

    candidate = match.candidate
    node = candidate.node
    start, end = candidate.start_line, candidate.end_line
    span = profile_lines(source_text, comments, start, end)
    declarations, executable = ts_statement_sets(node, language, entity_scope=True)
    decl_lines = ts_declaration_lines(declarations)
    exec_lines = ts_span_lines(executable)
    cyclomatic = 1 + ts_decisions(node, source, language)
    body = candidate.body
    npath = ts_npath_node(body, source, language) if body is not None else 1
    scoped_nodes = list(ts_descendants_entity(node, language))
    exits = sum(item.type in TS_EXIT_TYPES for item in scoped_nodes)
    inputs, outputs, flow_diagnostics = ts_information_flow(node, source, language, candidate.qualified_name)
    leading = attached_comment_lines(whole_profile, start)
    comment_with_before = len(span.comment_lines | leading)
    product_values: dict[str, Any] = {
        "product_cyclomatic": cyclomatic,
        "product_maxnesting": ts_max_nesting(node, language),
        "product_countpath": npath,
        "product_countpathlog": half_up_log10(npath),
        "product_countline": span.total,
        "product_loc": span.code,
        "product_countlineblank": span.blank,
        "product_countlinecodedecl": len(decl_lines & span.code_lines),
        "product_countlinecodeexe": len(exec_lines & span.code_lines),
        "product_countlinecomment": span.comment,
        "product_countstmtdecl": len(declarations),
        "product_countstmtexe": len(executable),
        "product_countstmt": len(declarations | executable),
        "product_countinput": inputs,
        "product_countoutput": outputs,
        "product_countexit": exits,
        "product_countearlyexit": max(0, exits - (1 if ts_direct_final_exit(body) else 0)),
        "product_ratiocommenttocode": (span.comment / span.code) if span.code else None,
        "product_countlinecommentwithbefore": comment_with_before,
        "product_ratiocommentswithbeforetocode": (comment_with_before / span.code) if span.code else None,
    }
    product_values.update(ts_halstead(node, source, cyclomatic, span.code))
    values.update(product_values)
    entity_scope_partial = bool(node.has_error)
    diagnostics["entity_scope_parse_status"] = (
        "parsed_with_recovery" if entity_scope_partial else "ok"
    )
    diagnostics["root_recovery_outside_entity_scope"] = bool(
        root.has_error and not entity_scope_partial
    )
    for metric, value in product_values.items():
        if value is None:
            statuses[metric] = "undefined_zero_code_lines"
        elif entity_scope_partial:
            statuses[metric] = "parsed_with_recovery"
        elif metric in {"product_countinput", "product_countoutput"}:
            statuses[metric] = "syntactic_approximation_unresolved_symbols"
        else:
            statuses[metric] = "ok"
    for metric in PYTHON_ONLY_METRICS:
        statuses[metric] = "not_applicable"
    for metric in {"product_fan_in", "product_fan_out"}:
        statuses[metric] = "project_index_required"
    statuses["product_componentreuse"] = "project_index_required"
    diagnostics.update(flow_diagnostics)
    diagnostics["matched_entity_qualified_name"] = candidate.qualified_name
    diagnostics["matched_enclosing_class_qualified_name"] = candidate.class_qualified_name
    diagnostics["matched_entity_start_line"] = start
    diagnostics["matched_entity_end_line"] = end
    diagnostics["matched_entity_start_byte"] = candidate.start_byte
    diagnostics["matched_entity_end_byte"] = candidate.end_byte

    requested_class = canonical_name(
        request.get("enclosing_class_qualified_name") or request.get("class_name")
    )
    class_target = canonical_name(candidate.class_qualified_name) or requested_class
    if language == "c" or not class_target:
        for metric in CLASS_METRICS:
            statuses[metric] = "not_applicable"
    elif not full_file:
        for metric in CLASS_METRICS:
            statuses[metric] = "source_scope_insufficient"
    else:
        class_node = ts_ancestor(node, TS_CLASS_TYPES[language])
        class_lookup_status = "lexical_ancestor"
        if class_node is None and class_target:
            class_node, class_lookup_status = ts_find_requested_class(
                root, source, language, class_target,
            )
        if class_node is None:
            for metric in CLASS_METRICS:
                statuses[metric] = class_lookup_status
        else:
            class_values, class_statuses, class_diagnostics = ts_class_metrics(
                class_node, source_text, source, whole_profile, language,
            )
            values.update(class_values)
            statuses.update(class_statuses)
            diagnostics.update(class_diagnostics)
            diagnostics["class_match_evidence"] = class_lookup_status
            class_scope_partial = bool(class_node.has_error)
            diagnostics["class_scope_parse_status"] = (
                "parsed_with_recovery" if class_scope_partial else "ok"
            )
            diagnostics["root_recovery_outside_class_scope"] = bool(
                root.has_error and not class_scope_partial
            )
            if class_scope_partial:
                for metric in CLASS_METRICS - PROJECT_CLASS_METRICS:
                    if values.get(metric) is not None:
                        statuses[metric] = "parsed_with_recovery"
            for metric in PROJECT_CLASS_METRICS:
                statuses[metric] = "project_index_required"
    return values, statuses, diagnostics


@lru_cache(maxsize=1)
def validate_contract() -> dict[str, Any]:
    contract = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))
    declared = {
        item["id"] for item in contract["metrics"]
        if item.get("level") in {"function", "file", "class"}
        and item.get("family") != "statistical"
    }
    implemented = FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS
    if declared != implemented:
        missing = sorted(declared - implemented)
        extra = sorted(implemented - declared)
        raise RuntimeError(f"source metric contract mismatch; missing={missing}, extra={extra}")
    return contract


def source_material_for_record(
    record: Mapping[str, Any], side: str, language: str | None = None,
) -> SourceMaterial:
    """Return exact source material without treating repository paths as local."""

    selected_language = language or canonical_language(
        record.get("language"),
        clean(record.get("fixed_path") if side == "fixed" else record.get("path")),
    )
    full_columns = (
        ["fixed_file_source", "fixed_full_source", "file_source_fixed"] if side == "fixed" else
        ["faulty_file_source", "file_source", "full_source", "source_text", "source_code"]
    )
    for column in full_columns:
        value = clean(record.get(column))
        if value:
            scope = canonical_scope(record.get("source_scope"), "full_file")
            return embedded_source_material(
                value, scope=scope, retrieval_status=f"embedded:{column}", locator=column,
            )
    path_columns = (
        ["fixed_source_file", "fixed_source_path", "fixed_cache_path",
         "fixed_source_cache_path", "fixed_cached_source_path"] if side == "fixed" else
        ["source_file", "source_path", "cache_path", "source_cache_path",
         "cached_source_path", "faulty_source_path"]
    )
    for column in path_columns:
        value = clean(record.get(column))
        if not value:
            continue
        raw_path = Path(value)
        if raw_path.is_absolute():
            candidates = [raw_path]
        elif column in {
            "cache_path", "source_cache_path", "cached_source_path",
            "fixed_cache_path", "fixed_source_cache_path", "fixed_cached_source_path",
        }:
            candidates = [EXPERIMENT / raw_path, raw_path]
        else:
            candidates = [raw_path, EXPERIMENT / raw_path]
        for path in candidates:
            if path.is_file():
                try:
                    resolved = str(path.resolve())
                    raw = path.read_bytes()
                    text, encoding, decode_status = decode_source_bytes(raw, selected_language)
                    return SourceMaterial(
                        text=text, raw_bytes=raw, scope="full_file",
                        retrieval_status=f"local_file:{column}", locator=resolved,
                        encoding=encoding, decode_status=decode_status,
                    )
                except OSError as exc:
                    return SourceMaterial(
                        text="", raw_bytes=b"", scope="",
                        retrieval_status=f"read_error:{column}:{type(exc).__name__}",
                        locator=str(path), encoding="", decode_status="not_decoded",
                        present=False,
                    )
    snippet_columns = ["fixed_code"] if side == "fixed" else ["faulty_code", "entity_source", "snippet"]
    for column in snippet_columns:
        value = clean(record.get(column))
        if value:
            return embedded_source_material(
                value, scope="entity_snippet",
                retrieval_status=f"embedded:{column}", locator=column,
            )
    return SourceMaterial(
        text="", raw_bytes=b"", scope="", retrieval_status="source_unavailable",
        locator="", encoding="", decode_status="not_decoded", present=False,
    )


def source_for_record(record: Mapping[str, Any], side: str) -> tuple[str, str, str, str]:
    """Compatibility text view; exact-byte consumers use source_material_for_record."""

    material = source_material_for_record(record, side)
    return (
        material.text, material.scope, material.retrieval_status, material.locator,
    )


def family_statuses(statuses: Mapping[str, str]) -> dict[str, str]:
    families = {
        "function_direct": FUNCTION_METRICS - PROJECT_FUNCTION_METRICS - PYTHON_ONLY_METRICS,
        "function_project_index": PROJECT_FUNCTION_METRICS,
        "python_specific": PYTHON_ONLY_METRICS,
        "file_direct": FILE_METRICS,
        "class_direct": CLASS_METRICS - PROJECT_CLASS_METRICS,
        "class_project_index": PROJECT_CLASS_METRICS,
    }
    result: dict[str, str] = {}
    for family, metrics in families.items():
        observed = sorted({statuses.get(metric, "status_missing") for metric in metrics})
        result[family] = observed[0] if len(observed) == 1 else "mixed:" + ",".join(observed)
    return result


def tagged_evidence_status(status: str, tier: str) -> str:
    """Make non-exact numeric provenance visible at metric-column level."""
    return f"{status}_{tier}" if status in DIRECT_VALUE_STATUSES else status


def artifact_snippet_metrics(
    snippet: str, language: str, request: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]] | None:
    """Parse a released snippet independently for function-only metrics.

    Acceptance is intentionally strict: the standalone snippet must parse
    without recovery and select exactly one entity under its own code and
    identity evidence.  File and class metrics are never returned from this
    tier, and the relative snippet span is kept separate from canonical source
    provenance.
    """
    if not snippet:
        return None
    snippet_bytes = snippet.encode("utf-8", errors="surrogatepass")
    if language == "python":
        values, statuses, diagnostics = extract_python(
            snippet, False, request, source_bytes=snippet_bytes,
            source_encoding="utf-8",
        )
    elif language in TS_LANGUAGES:
        values, statuses, diagnostics = extract_tree_sitter(
            snippet, language, False, request, source_bytes=snippet_bytes,
        )
    else:
        return None
    if not (
        diagnostics.get("parser_status") == "ok"
        and diagnostics.get("entity_match_status") == "matched_exact"
    ):
        return None
    start = diagnostics.get("matched_entity_start_byte")
    end = diagnostics.get("matched_entity_end_byte")
    if not (
        isinstance(start, int) and isinstance(end, int)
        and 0 <= start < end <= len(snippet_bytes)
    ):
        return None
    direct_function = FUNCTION_METRICS - PROJECT_FUNCTION_METRICS
    projected_values = {metric: values.get(metric) for metric in direct_function}
    projected_statuses = {
        metric: tagged_evidence_status(
            statuses.get(metric, "status_missing_internal_error"),
            "artifact_snippet",
        )
        for metric in direct_function
    }
    proof = {
        "artifact_snippet_sha256": sha256_bytes(snippet_bytes),
        "artifact_snippet_size_bytes": len(snippet_bytes),
        "artifact_snippet_parser_status": diagnostics.get("parser_status"),
        "artifact_snippet_entity_match_status": diagnostics.get("entity_match_status"),
        "artifact_snippet_entity_match_evidence": diagnostics.get("entity_match_evidence"),
        "artifact_snippet_entity_qualified_name": diagnostics.get(
            "matched_entity_qualified_name"
        ),
        "artifact_snippet_enclosing_class_qualified_name": diagnostics.get(
            "matched_enclosing_class_qualified_name"
        ),
        "artifact_snippet_entity_start_line": diagnostics.get("matched_entity_start_line"),
        "artifact_snippet_entity_end_line": diagnostics.get("matched_entity_end_line"),
        "artifact_snippet_entity_start_byte": start,
        "artifact_snippet_entity_end_byte": end,
        "artifact_snippet_entity_source_sha256": sha256_bytes(snippet_bytes[start:end]),
    }
    return projected_values, projected_statuses, proof


def extraction_request_id(record: Mapping[str, Any], side: str) -> str:
    canonical_row = clean(record.get("row_id"))
    explicit = clean(record.get("candidate_run_id") or record.get("extraction_request_id"))
    if explicit:
        return explicit
    source_request = clean(
        record.get("fixed_source_request_id") if side == "fixed" else None
    ) or clean(record.get("source_request_id"))
    candidate_rank = clean(
        record.get("fixed_candidate_rank") if side == "fixed" else None
    ) or clean(record.get("candidate_rank"))
    candidate_path = clean(
        record.get("fixed_candidate_path") if side == "fixed" else None
    ) or clean(record.get("candidate_path"))
    if source_request or candidate_rank or candidate_path:
        fallback_path = clean(
            record.get("fixed_path") if side == "fixed" else record.get("path")
        )
        revision = clean(
            record.get("fixed_revision") or record.get("fixed_commit")
            or record.get("fixing_commit_sha")
        ) if side == "fixed" else clean(
            record.get("faulty_revision") or record.get("observation_commit")
        )
        identity = "\x1f".join([
            canonical_row, side, source_request, candidate_rank,
            candidate_path or fallback_path, revision,
        ])
        return sha256_bytes(identity.encode("utf-8"))[:24]
    return canonical_row or sha256_bytes(
        json.dumps(dict(record), sort_keys=True, default=str).encode("utf-8")
    )[:24]


def extract_record(record: Mapping[str, Any], side: str = "faulty") -> dict[str, Any]:
    validate_contract()
    row_id = clean(record.get("row_id")) or sha256_bytes(
        json.dumps(dict(record), sort_keys=True, default=str).encode("utf-8")
    )[:24]
    request_id = extraction_request_id(record, side)
    language = canonical_language(record.get("language"), clean(record.get("path")))
    material = source_material_for_record(record, side, language)
    source, source_bytes = material.text, material.raw_bytes
    scope, retrieval, source_locator = (
        material.scope, material.retrieval_status, material.locator,
    )
    base = {
        "row_id": row_id,
        "extraction_request_id": request_id,
        "source_side": side,
        "language": language or None,
        "source_scope": scope or None,
        "source_retrieval_status": retrieval,
        "source_input_locator": source_locator or None,
        "source_sha256": sha256_bytes(source_bytes) if material.present else None,
        "source_size_bytes": len(source_bytes) if material.present else None,
        "source_encoding": material.encoding or None,
        "source_decode_status": material.decode_status,
        "matched_entity_start_line": None,
        "matched_entity_end_line": None,
        "matched_entity_start_byte": None,
        "matched_entity_end_byte": None,
        "matched_entity_source_sha256": None,
        "evidence_entity_start_line": None,
        "evidence_entity_end_line": None,
        "evidence_entity_start_byte": None,
        "evidence_entity_end_byte": None,
        "evidence_entity_source_sha256": None,
        "artifact_snippet_sha256": None,
        "artifact_snippet_size_bytes": None,
        "artifact_snippet_parser_status": None,
        "artifact_snippet_entity_match_status": None,
        "artifact_snippet_entity_match_evidence": None,
        "artifact_snippet_entity_qualified_name": None,
        "artifact_snippet_enclosing_class_qualified_name": None,
        "artifact_snippet_entity_start_line": None,
        "artifact_snippet_entity_end_line": None,
        "artifact_snippet_entity_start_byte": None,
        "artifact_snippet_entity_end_byte": None,
        "artifact_snippet_entity_source_sha256": None,
        "product_extractor_version": ENGINE_VERSION,
    }
    all_metrics = FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS
    if not material.present:
        statuses = {metric: "source_unavailable" for metric in all_metrics}
        if language in {"c", "cpp", "java", "python"}:
            statuses["product_componentreuse"] = "exact_full_source_binding_required"
        if language and language != "python":
            for metric in PYTHON_ONLY_METRICS:
                statuses[metric] = "not_applicable"
        if language == "c":
            for metric in CLASS_METRICS:
                statuses[metric] = "not_applicable"
        return {
            **base, **{metric: None for metric in all_metrics},
            "parser_status": "not_attempted_source_unavailable",
            "entity_match_status": "not_attempted_source_unavailable",
            "function_metric_evidence_tier": "unavailable",
            "file_metric_evidence_tier": "unavailable",
            "class_metric_evidence_tier": "unavailable",
            "exact_entity_downstream_eligibility": "ineligible_source_unavailable",
            "metric_status_map": statuses,
            "family_status_map": family_statuses(statuses),
            "diagnostics": {},
        }
    if not language:
        statuses = {metric: "unsupported_language" for metric in all_metrics}
        return {
            **base, **{metric: None for metric in all_metrics},
            "parser_status": "not_attempted_unsupported_language",
            "entity_match_status": "not_attempted_unsupported_language",
            "function_metric_evidence_tier": "unavailable",
            "file_metric_evidence_tier": "unavailable",
            "class_metric_evidence_tier": "unavailable",
            "exact_entity_downstream_eligibility": "ineligible_unsupported_language",
            "metric_status_map": statuses,
            "family_status_map": family_statuses(statuses),
            "diagnostics": {},
        }
    full_file = scope == "full_file"
    match_record = dict(record)
    if side == "fixed":
        # Matching evidence must come from the same revision side as the parsed
        # source.  Keeping faulty_code here silently selects the wrong overload
        # or class when a repair moves/changes an entity.
        match_record["faulty_code"] = clean(record.get("fixed_code"))
        if clean(record.get("fixed_entity_qualified_name")):
            match_record["entity_qualified_name"] = clean(record.get("fixed_entity_qualified_name"))
        if clean(record.get("fixed_function_name")):
            match_record["function_name"] = clean(record.get("fixed_function_name"))
        if clean(record.get("fixed_class_name")):
            match_record["class_name"] = clean(record.get("fixed_class_name"))
    if language == "python":
        values, statuses, diagnostics = extract_python(
            source, full_file, match_record,
            source_bytes=source_bytes, source_encoding=material.encoding,
        )
    elif language in TS_LANGUAGES:
        values, statuses, diagnostics = extract_tree_sitter(
            source, language, full_file, match_record, source_bytes=source_bytes,
        )
    else:  # guarded by canonical_language, retained for future aliases
        values = {metric: None for metric in all_metrics}
        statuses = {metric: "unsupported_language" for metric in all_metrics}
        diagnostics = {"parser_status": "not_attempted_unsupported_language", "entity_match_status": "not_attempted_unsupported_language"}

    strict_entity_status = str(diagnostics.get("entity_match_status") or "")
    snippet_proof: dict[str, Any] = {}
    if full_file and strict_entity_status not in {
        "matched_exact", "matched_identifier_only_code_conflict",
    }:
        snippet = clean(match_record.get("faulty_code"))
        snippet_result = artifact_snippet_metrics(snippet, language, match_record)
        if snippet_result is not None:
            snippet_values, snippet_statuses, snippet_proof = snippet_result
            original = {
                "entity_match_status": diagnostics.get("entity_match_status"),
                "entity_match_evidence": diagnostics.get("entity_match_evidence"),
                "entity_candidate_count": diagnostics.get("entity_candidate_count"),
            }
            values.update(snippet_values)
            statuses.update(snippet_statuses)
            for metric in PROJECT_FUNCTION_METRICS:
                values[metric] = None
                statuses[metric] = "exact_full_source_binding_required"
            if language == "c":
                for metric in CLASS_METRICS:
                    values[metric] = None
                    statuses[metric] = "not_applicable"
            else:
                for metric in CLASS_METRICS:
                    values[metric] = None
                    statuses[metric] = "exact_full_source_class_binding_required"
            diagnostics.update({
                "strict_full_source_match_status": original["entity_match_status"],
                "strict_full_source_match_evidence": original["entity_match_evidence"],
                "strict_full_source_candidate_count": original["entity_candidate_count"],
                "entity_match_status": "artifact_snippet_metrics_only",
                "entity_match_evidence": (
                    "independently_parsed_side_specific_artifact_snippet+"
                    + str(snippet_proof["artifact_snippet_entity_match_evidence"])
                ),
            })
            strict_entity_status = "artifact_snippet_metrics_only"

    exact_full_source = full_file and strict_entity_status == "matched_exact"
    identifier_only = strict_entity_status == "matched_identifier_only_code_conflict"
    if identifier_only:
        for metric in (
            (FUNCTION_METRICS - PROJECT_FUNCTION_METRICS)
            | (CLASS_METRICS - PROJECT_CLASS_METRICS)
        ):
            statuses[metric] = tagged_evidence_status(
                statuses.get(metric, "status_missing_internal_error"),
                "identifier_only_code_conflict",
            )
    project_status = (
        "project_index_required" if exact_full_source
        else "exact_full_source_binding_required"
    )
    if language in {"c", "cpp", "java", "python"}:
        for metric in PROJECT_FUNCTION_METRICS:
            values[metric] = None
            statuses[metric] = project_status
        if not exact_full_source:
            for metric in PROJECT_CLASS_METRICS:
                if statuses.get(metric) not in {"not_applicable", "source_scope_insufficient"}:
                    values[metric] = None
                    statuses[metric] = "exact_full_source_class_binding_required"
        values["product_componentreuse"] = None
        statuses["product_componentreuse"] = project_status
    # Every declared source metric gets exactly one value and one status.
    for metric in all_metrics:
        values.setdefault(metric, None)
        statuses.setdefault(metric, "status_missing_internal_error")
    entity_start = diagnostics.get("matched_entity_start_byte")
    entity_end = diagnostics.get("matched_entity_end_byte")
    matched_provenance: dict[str, Any] = {}
    if (
        diagnostics.get("entity_match_status") == "matched_exact"
        and isinstance(entity_start, int) and isinstance(entity_end, int)
        and 0 <= entity_start < entity_end <= len(source_bytes)
    ):
        matched_provenance = {
            "matched_entity_start_line": diagnostics.get("matched_entity_start_line"),
            "matched_entity_end_line": diagnostics.get("matched_entity_end_line"),
            "matched_entity_start_byte": entity_start,
            "matched_entity_end_byte": entity_end,
            "matched_entity_source_sha256": sha256_bytes(source_bytes[entity_start:entity_end]),
        }
    evidence_provenance: dict[str, Any] = {}
    if (
        identifier_only and isinstance(entity_start, int) and isinstance(entity_end, int)
        and 0 <= entity_start < entity_end <= len(source_bytes)
    ):
        evidence_provenance = {
            "evidence_entity_start_line": diagnostics.get("matched_entity_start_line"),
            "evidence_entity_end_line": diagnostics.get("matched_entity_end_line"),
            "evidence_entity_start_byte": entity_start,
            "evidence_entity_end_byte": entity_end,
            "evidence_entity_source_sha256": sha256_bytes(
                source_bytes[entity_start:entity_end]
            ),
        }
    if exact_full_source:
        function_tier = class_tier = "exact_full_source_entity"
        downstream = "eligible_exact_full_source_entity"
    elif identifier_only:
        function_tier = class_tier = "identifier_only_source_sensitivity"
        downstream = "ineligible_identifier_only_code_conflict"
    elif strict_entity_status == "artifact_snippet_metrics_only":
        function_tier = "artifact_snippet_function_only"
        class_tier = "unavailable_without_exact_full_source_entity"
        downstream = "ineligible_artifact_snippet_function_only"
    elif scope == "entity_snippet" and strict_entity_status == "matched_exact":
        function_tier = "artifact_snippet_function_only"
        class_tier = "unavailable_without_full_source"
        downstream = "ineligible_source_scope_entity_snippet"
    else:
        function_tier = "unavailable_without_entity_binding"
        class_tier = "unavailable_without_entity_binding"
        downstream = "ineligible_no_exact_full_source_entity"
    file_tier = (
        "exact_full_source_file" if full_file and diagnostics.get("parser_status") in {
            "ok", "parsed_with_recovery",
        } else "unavailable_without_full_source"
    )
    return {
        **base, **values,
        "parser_status": diagnostics.get("parser_status"),
        "entity_match_status": diagnostics.get("entity_match_status"),
        "entity_match_evidence": diagnostics.get("entity_match_evidence"),
        "matched_entity_qualified_name": diagnostics.get("matched_entity_qualified_name"),
        "matched_enclosing_class_qualified_name": diagnostics.get("matched_enclosing_class_qualified_name"),
        **matched_provenance,
        **evidence_provenance,
        **snippet_proof,
        "function_metric_evidence_tier": function_tier,
        "file_metric_evidence_tier": file_tier,
        "class_metric_evidence_tier": class_tier,
        "exact_entity_downstream_eligibility": downstream,
        "metric_status_map": statuses,
        "family_status_map": family_statuses(statuses),
        "diagnostics": diagnostics,
    }


def iter_input(path: Path, batch_size: int = 4096) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(f"{path}:{line_no}: expected JSON object")
                    yield value
    elif suffix == ".csv":
        for frame in pd.read_csv(path, chunksize=batch_size, low_memory=False):
            yield from frame.to_dict(orient="records")
    elif suffix in {".parquet", ".pq"}:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size):
            yield from batch.to_pylist()
    else:
        raise ValueError(f"unsupported input format: {path}")


def input_column_names(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return sorted(pq.read_schema(path).names)
    if suffix == ".csv":
        return sorted(pd.read_csv(path, nrows=0).columns.astype(str).tolist())
    if suffix in {".jsonl", ".ndjson"}:
        names: set[str] = set()
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    value = json.loads(line)
                    if isinstance(value, dict):
                        names.update(map(str, value))
        return sorted(names)
    return []


def released_numeric_source_columns(columns: Iterable[str]) -> list[str]:
    allowed_prefixed_inputs = {
        "file_source", "file_source_fixed", "class_name", "fixed_class_name",
    }
    canonical_metrics = FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS
    result: list[str] = []
    for column in columns:
        text = str(column)
        lowered = text.lower()
        if (
            lowered in canonical_metrics
            or lowered.startswith("product_")
            or (lowered.startswith("file_") and lowered not in allowed_prefixed_inputs)
            or (lowered.startswith("class_") and lowered not in allowed_prefixed_inputs)
        ):
            result.append(text)
    return sorted(set(result))


@lru_cache(maxsize=1)
def source_input_control_audit() -> dict[str, Any]:
    """Machine-check the custom engine's forbidden dependency/input boundary."""

    syntax = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imports: set[str] = set()
    record_accesses: set[str] = set()
    external_invocations: set[str] = set()
    for node in ast.walk(syntax):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "get" and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"record", "request"} and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                record_accesses.add(node.args[0].value)
            if isinstance(node.func.value, ast.Name) and (
                (node.func.value.id == "subprocess")
                or (node.func.value.id == "os" and node.func.attr in {"system", "popen", "spawnl", "spawnlp", "spawnv", "spawnvp"})
            ):
                external_invocations.add(f"{node.func.value.id}.{node.func.attr}")
    forbidden_imports = sorted(imports & {"understand", "scitools", "understand_python"})
    released_accesses = released_numeric_source_columns(record_accesses)
    return {
        "audit_method": "python_ast_import_record_access_and_process_invocation_scan_v1",
        "implementation_sha256": sha256_file(SCRIPT),
        "forbidden_analyzer_imports_found": forbidden_imports,
        "released_source_metric_record_accesses_found": released_accesses,
        "external_process_invocations_found": sorted(external_invocations),
        "understand_used": not (not forbidden_imports and not external_invocations),
        "released_numeric_metrics_used": bool(released_accesses),
    }


def read_completed(output_dir: Path) -> set[tuple[str, str]]:
    completed: set[tuple[str, str]] = set()
    for path in sorted(output_dir.glob("part-*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    completed.add((
                        clean(row.get("extraction_request_id") or row.get("row_id")),
                        clean(row.get("source_side")) or "faulty",
                    ))
    return completed


def resume_signature(input_path: Path, side: str) -> dict[str, Any]:
    return {
        "input_sha256": sha256_file(input_path),
        "source_side": side,
        "contracts": {
            str(CONTRACT_PATH): sha256_file(CONTRACT_PATH),
            str(SEMANTICS_PATH): sha256_file(SEMANTICS_PATH),
        },
        "implementation": {str(SCRIPT): sha256_file(SCRIPT)},
    }


def validate_output_compatibility(
    output_dir: Path, signature: Mapping[str, Any], resume: bool,
) -> None:
    parts = sorted(output_dir.glob("part-*.jsonl"))
    manifests = sorted(output_dir.glob("run-*.manifest.json"))
    if not parts:
        return
    if not resume:
        raise RuntimeError(
            f"output directory already contains {len(parts)} shard(s); use an empty "
            "directory or --resume so runs cannot be silently mixed"
        )
    if not manifests:
        raise RuntimeError("existing shards have no run manifest; move or audit them before resuming")
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        observed = {
            "input_sha256": manifest.get("input", {}).get("sha256"),
            "source_side": manifest.get("source_side"),
            "contracts": manifest.get("contracts"),
            "implementation": manifest.get("implementation"),
        }
        if observed != dict(signature):
            raise RuntimeError(
                f"resume provenance mismatch in {path}; use a new output directory "
                "after changing input, side, contract, or implementation"
            )


def atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return sha256_file(path)


def run_cli(args: argparse.Namespace) -> dict[str, Any]:
    validate_contract()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    signature = resume_signature(input_path, args.source_side)
    input_columns = input_column_names(input_path)
    forbidden_numeric_input_columns = released_numeric_source_columns(input_columns)
    if forbidden_numeric_input_columns:
        raise RuntimeError(
            "input contains released/source numeric metric columns forbidden to the "
            f"custom extractor: {forbidden_numeric_input_columns}"
        )
    controls = source_input_control_audit()
    if controls["understand_used"] or controls["released_numeric_metrics_used"]:
        raise RuntimeError("custom engine implementation fails forbidden-input control audit")
    validate_output_compatibility(output_dir, signature, args.resume)
    completed = read_completed(output_dir) if args.resume else set()
    existing_parts = sorted(output_dir.glob("part-*.jsonl"))
    next_part = max([int(path.stem.split("-")[-1]) for path in existing_parts] or [-1]) + 1
    generated: list[dict[str, Any]] = []
    buffer: list[dict[str, Any]] = []
    seen = processed = skipped = failures = 0

    def flush() -> None:
        nonlocal next_part, buffer
        if not buffer:
            return
        path = output_dir / f"part-{next_part:06d}.jsonl"
        checksum = atomic_jsonl(path, buffer)
        generated.append({"path": str(path), "rows": len(buffer), "sha256": checksum})
        next_part += 1
        buffer = []

    for ordinal, record in enumerate(iter_input(input_path), 1):
        if ordinal <= args.start:
            continue
        if args.limit is not None and seen >= args.limit:
            break
        seen += 1
        row_key = (extraction_request_id(record, args.source_side), args.source_side)
        if row_key in completed:
            skipped += 1
            continue
        try:
            result = extract_record(record, args.source_side)
        except Exception as exc:  # preserve row-level progress with explicit failure
            failures += 1
            all_metrics = FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS
            statuses = {metric: "extractor_internal_error" for metric in all_metrics}
            result = {
                "row_id": clean(record.get("row_id")) or row_key[0],
                "extraction_request_id": row_key[0], "source_side": args.source_side,
                "language": canonical_language(record.get("language"), clean(record.get("path"))) or None,
                **{metric: None for metric in all_metrics},
                "source_retrieval_status": "extractor_internal_error",
                "source_input_locator": None,
                "parser_status": "extractor_internal_error",
                "entity_match_status": "extractor_internal_error",
                "metric_status_map": statuses,
                "family_status_map": family_statuses(statuses),
                "diagnostics": {"exception_type": type(exc).__name__, "exception": str(exc)},
                "product_extractor_version": ENGINE_VERSION,
            }
        buffer.append(result)
        processed += 1
        if len(buffer) >= args.shard_size:
            flush()
    flush()

    manifest = {
        "schema_version": 1,
        "engine": "custom_static_metrics",
        "engine_version": ENGINE_VERSION,
        "created_at_utc": utc_now(),
        "input": {"path": str(input_path), "sha256": signature["input_sha256"]},
        "source_side": args.source_side,
        "selection": {"start": args.start, "limit": args.limit},
        "resume": bool(args.resume),
        "rows_seen": seen,
        "rows_processed": processed,
        "rows_skipped_completed": skipped,
        "rows_internal_error": failures,
        "generated_shards": generated,
        "contracts": signature["contracts"],
        "implementation": signature["implementation"],
        "input_controls": {
            **controls,
            "input_columns": input_columns,
            "forbidden_numeric_input_columns_found": forbidden_numeric_input_columns,
            "released_numeric_metrics_read": False,
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "tree_sitter": distribution_version("tree-sitter"),
            "tree_sitter_c": distribution_version("tree-sitter-c"),
            "tree_sitter_cpp": distribution_version("tree-sitter-cpp"),
            "tree_sitter_java": distribution_version("tree-sitter-java"),
            "pyyaml": yaml.__version__,
        },
        "forbidden_inputs": ["Understand executable", "Understand database", "released source-metric values"],
    }
    manifest_name = f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}.manifest.json"
    manifest_path = output_dir / manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL, CSV, or Parquet request/ledger")
    parser.add_argument(
        "--output-dir", default=str(EXPERIMENT / "data" / "interim" / "source_metric_shards"),
        help="Directory for atomic JSONL shards and run manifests",
    )
    parser.add_argument("--source-side", choices=("faulty", "fixed"), default="faulty")
    parser.add_argument("--start", type=int, default=0, help="Skip this many input rows before limit")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = run_cli(args)
    print(json.dumps({
        "manifest": manifest["manifest_path"],
        "rows_processed": manifest["rows_processed"],
        "rows_skipped_completed": manifest["rows_skipped_completed"],
        "rows_internal_error": manifest["rows_internal_error"],
    }, indent=2))
    return 0 if manifest["rows_internal_error"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
