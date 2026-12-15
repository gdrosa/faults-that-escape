#!/usr/bin/env python3
"""Validate custom-static-metric JSONL shards against algebra and status rules."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from custom_static_metrics import (
    CLASS_METRICS,
    FILE_METRICS,
    FUNCTION_METRICS,
    PROJECT_CLASS_METRICS,
    PROJECT_FUNCTION_METRICS,
    PYTHON_ONLY_METRICS,
    half_up_log10,
    extraction_request_id,
    iter_input,
    sha256_file,
    source_material_for_record,
    validate_contract,
)


ALL_METRICS = FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS
DIRECT_VALUE_STATUSES = {
    "ok", "parsed_with_recovery", "syntactic_approximation_unresolved_symbols",
    "syntactic_approximation_dynamic_python",
    "ok_identifier_only_code_conflict",
    "syntactic_approximation_unresolved_symbols_identifier_only_code_conflict",
    "syntactic_approximation_dynamic_python_identifier_only_code_conflict",
    "ok_artifact_snippet",
    "syntactic_approximation_unresolved_symbols_artifact_snippet",
    "syntactic_approximation_dynamic_python_artifact_snippet",
}
NULL_STATUSES = {
    "ambiguous_entity", "entity_not_found", "entity_evidence_conflict", "parse_error",
    "not_attempted_parse_error", "not_applicable", "source_scope_insufficient",
    "source_unavailable", "unsupported_language", "project_index_required",
    "class_declaration_not_in_file",
    "ambiguous_class_declaration", "class_not_requested",
    "undefined_zero_code_lines", "extractor_internal_error",
    "status_missing_internal_error", "source_byte_mapping_error",
    "not_attempted_source_byte_mapping_error",
    "recovery_requires_exact_token_evidence",
    "exact_full_source_binding_required",
    "exact_full_source_class_binding_required",
}
KNOWN_STATUSES = DIRECT_VALUE_STATUSES | NULL_STATUSES
COUNT_SUFFIXES = (
    "countline", "countlineblank", "countlinecode", "countlinecodedecl",
    "countlinecodeexe", "countlinecomment", "countstmt", "countstmtdecl",
    "countstmtexe", "cyclomatic", "maxnesting", "countpath", "countpathlog",
    "countinput", "countoutput", "countexit", "countearlyexit",
    "distinctoperators", "distinctoperands", "totaloperators", "totaloperands",
    "vocabulary", "length", "pymagicnumbers", "pymaxindent",
    "countdeclmethod", "countdeclmethodall", "countdeclinstancevariable",
    "countclassbase", "countclassderived", "countclasscoupled",
    "maxinheritancetree",
)


def close(left: float, right: float, tolerance: float = 1e-9) -> bool:
    return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)


def shard_paths(patterns: Sequence[str]) -> list[Path]:
    result: set[Path] = set()
    for pattern in patterns:
        path = Path(pattern)
        if path.is_dir():
            result.update(path.glob("part-*.jsonl"))
        else:
            result.update(Path(item) for item in glob.glob(pattern))
    return sorted(path.resolve() for path in result)


def records(paths: Iterable[Path]) -> Iterable[tuple[Path, int, dict[str, Any]]]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(f"{path}:{line_no}: expected object")
                    yield path, line_no, value


def request_paths(patterns: Sequence[str]) -> list[Path]:
    result: set[Path] = set()
    for pattern in patterns:
        path = Path(pattern)
        if path.is_dir():
            result.update(path.glob("*.parquet"))
            result.update(path.glob("*.jsonl"))
            result.update(path.glob("*.csv"))
        else:
            result.update(Path(item) for item in glob.glob(pattern))
    return sorted(path.resolve() for path in result)


def line_at_byte(raw: bytes, offset: int, *, end_exclusive: bool = False) -> int:
    """Return the physical 1-based line for a raw byte position."""

    position = max(0, offset - 1) if end_exclusive else offset
    return 1 + sum(
        match.end() <= position
        for match in re.finditer(rb"\r\n|\r|\n", raw)
    )


def parser_line_at_byte(
    raw: bytes, offset: int, *, language: str, end_exclusive: bool = False,
) -> int:
    """Map a byte offset to the parser's one-based row coordinate.

    Tree-sitter points advance rows on LF bytes; a lone CR is a column
    character and CRLF advances exactly once at LF. Python AST coordinates use
    Python's universal-newline interpretation, for which lone CR, LF, and CRLF
    each delimit a line. This distinction is coordinate provenance, not a
    change to the exact source bytes or entity span.
    """
    position = max(0, offset - 1) if end_exclusive else offset
    if language in {"c", "cpp", "java"}:
        return 1 + raw[:position].count(b"\n")
    return line_at_byte(raw, offset, end_exclusive=end_exclusive)


def source_proof_for_request(request: Mapping[str, Any], side: str) -> dict[str, Any]:
    material = source_material_for_record(request, side)
    locator_path = Path(material.locator) if material.locator else None
    local_file = bool(locator_path is not None and locator_path.is_absolute() and locator_path.is_file())
    snippet_value = request.get("fixed_code") if side == "fixed" else request.get("faulty_code")
    snippet = str(snippet_value or "")
    return {
        "row_id": str(request.get("row_id") or ""),
        "source_side": side,
        "source_input_locator": material.locator or None,
        "source_sha256": (
            hashlib.sha256(material.raw_bytes).hexdigest() if material.present else None
        ),
        "source_size_bytes": len(material.raw_bytes) if material.present else None,
        "request_retrieved_source_sha256": str(
            request.get("retrieved_source_sha256") or ""
        ) or None,
        "request_retrieval_status": str(request.get("retrieval_status") or "") or None,
        "raw_bytes": material.raw_bytes if material.present and not local_file else None,
        "raw_source_path": str(locator_path) if local_file else None,
        "artifact_snippet_bytes": snippet.encode("utf-8", errors="surrogatepass"),
    }


@lru_cache(maxsize=16)
def read_exact_source(path: str) -> bytes:
    return Path(path).read_bytes()


def validate_source_proof(row: Mapping[str, Any], proof: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in ("row_id", "source_side", "source_input_locator", "source_sha256", "source_size_bytes"):
        if row.get(field) != proof.get(field):
            errors.append(
                f"source proof {field} differs from request/re-read: "
                f"{row.get(field)!r} != {proof.get(field)!r}"
            )
    retrieved_sha = proof.get("request_retrieved_source_sha256")
    if retrieved_sha and retrieved_sha != proof.get("source_sha256"):
        errors.append("request retrieved_source_sha256 differs from re-read source bytes")
    raw = proof.get("raw_bytes")
    raw_path = proof.get("raw_source_path")
    if raw is None and raw_path:
        try:
            raw = read_exact_source(str(raw_path))
        except OSError as exc:
            errors.append(f"cannot re-read request source bytes: {type(exc).__name__}")
    if raw is None:
        if row.get("matched_entity_source_sha256") is not None:
            errors.append("matched entity provenance exists without request source bytes")
        return errors
    def validate_span(prefix: str, content: bytes, label: str) -> None:
        start = row.get(f"{prefix}_start_byte")
        end = row.get(f"{prefix}_end_byte")
        if not isinstance(start, int) or not isinstance(end, int) or not (
            0 <= start < end <= len(content)
        ):
            errors.append(f"{label} byte span cannot be sliced from proof bytes")
            return
        expected_hash = hashlib.sha256(content[start:end]).hexdigest()
        if row.get(f"{prefix}_source_sha256") != expected_hash:
            errors.append(f"{label} SHA differs from exact proof slice")
        language = str(row.get("language") or "")
        expected_start_line = parser_line_at_byte(
            content, start, language=language,
        )
        expected_end_line = parser_line_at_byte(
            content, end, language=language, end_exclusive=True,
        )
        if row.get(f"{prefix}_start_line") != expected_start_line:
            errors.append(f"{label} start line is incoherent with raw byte start")
        if row.get(f"{prefix}_end_line") != expected_end_line:
            errors.append(f"{label} end line is incoherent with raw byte end")

    if row.get("entity_match_status") == "matched_exact":
        validate_span("matched_entity", raw, "matched entity")
    if row.get("entity_match_status") == "matched_identifier_only_code_conflict":
        validate_span("evidence_entity", raw, "identifier-only evidence entity")
    if row.get("entity_match_status") == "artifact_snippet_metrics_only":
        snippet_bytes = proof.get("artifact_snippet_bytes") or b""
        if row.get("artifact_snippet_sha256") != hashlib.sha256(snippet_bytes).hexdigest():
            errors.append("artifact snippet SHA differs from side-specific request snippet")
        if row.get("artifact_snippet_size_bytes") != len(snippet_bytes):
            errors.append("artifact snippet size differs from side-specific request snippet")
        validate_span("artifact_snippet_entity", snippet_bytes, "artifact snippet entity")
    return errors


def validate_row(row: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    statuses = row.get("metric_status_map")
    if not isinstance(statuses, dict):
        return ["metric_status_map is not an object"]
    if set(statuses) != ALL_METRICS:
        missing = sorted(ALL_METRICS - set(statuses))
        extra = sorted(set(statuses) - ALL_METRICS)
        errors.append(f"metric status keys differ: missing={missing}, extra={extra}")
    missing_columns = sorted(metric for metric in ALL_METRICS if metric not in row)
    if missing_columns:
        errors.append(f"metric columns missing: {missing_columns}")

    for metric in ALL_METRICS:
        if metric not in row or metric not in statuses:
            continue
        value, status = row[metric], statuses[metric]
        if status not in KNOWN_STATUSES:
            errors.append(f"{metric}: unknown status {status}")
        if status in {"extractor_internal_error", "status_missing_internal_error"}:
            errors.append(f"{metric}: internal extractor status {status}")
        if value is None and status in DIRECT_VALUE_STATUSES:
            errors.append(f"{metric}: null paired with value-producing status {status}")
        if value is not None and status in NULL_STATUSES:
            errors.append(f"{metric}: value paired with null status {status}")
        if value is not None and isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                errors.append(f"{metric}: non-finite number")
            if metric.endswith(COUNT_SUFFIXES) and value < 0:
                errors.append(f"{metric}: negative count")
        if "ratio" in metric and value is not None and value < 0:
            errors.append(f"{metric}: negative ratio")

    language = row.get("language")
    if language != "python":
        for metric in PYTHON_ONLY_METRICS:
            if row.get(metric) is not None or statuses.get(metric) != "not_applicable":
                errors.append(f"{metric}: non-Python row must be null/not_applicable")
    if language == "c":
        for metric in CLASS_METRICS:
            if row.get(metric) is not None or statuses.get(metric) != "not_applicable":
                errors.append(f"{metric}: C row must be null/not_applicable")
    if row.get("source_scope") == "entity_snippet":
        for metric in FILE_METRICS:
            if row.get(metric) is not None or statuses.get(metric) != "source_scope_insufficient":
                errors.append(f"{metric}: snippet must not claim file coverage")

    source_hash = row.get("source_sha256")
    source_size = row.get("source_size_bytes")
    if source_hash is not None and (
        not isinstance(source_hash, str)
        or len(source_hash) != 64
        or any(character not in "0123456789abcdef" for character in source_hash)
    ):
        errors.append("source_sha256 is not a lowercase SHA-256")
    if source_size is not None and (
        not isinstance(source_size, int) or isinstance(source_size, bool) or source_size < 0
    ):
        errors.append("source_size_bytes must be a nonnegative integer when present")
    matched = row.get("entity_match_status") == "matched_exact"
    span_fields = (
        "matched_entity_start_line", "matched_entity_end_line",
        "matched_entity_start_byte", "matched_entity_end_byte",
        "matched_entity_source_sha256",
    )
    if matched:
        if any(row.get(field) is None for field in span_fields):
            errors.append("matched_exact row lacks deterministic entity span/hash")
        else:
            start_line, end_line = row["matched_entity_start_line"], row["matched_entity_end_line"]
            start_byte, end_byte = row["matched_entity_start_byte"], row["matched_entity_end_byte"]
            if not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in (start_line, end_line, start_byte, end_byte)
            ):
                errors.append("matched entity span values must be integers")
            elif not (1 <= start_line <= end_line and 0 <= start_byte < end_byte):
                errors.append("matched entity span is invalid")
            elif source_size is not None and end_byte > source_size:
                errors.append("matched entity byte span exceeds source_size_bytes")
            entity_hash = row.get("matched_entity_source_sha256")
            if (
                not isinstance(entity_hash, str) or len(entity_hash) != 64
                or any(character not in "0123456789abcdef" for character in entity_hash)
            ):
                errors.append("matched_entity_source_sha256 is not a lowercase SHA-256")
    elif any(row.get(field) is not None for field in span_fields):
        errors.append("unmatched row contains matched entity span/hash")

    entity_status = str(row.get("entity_match_status") or "")
    downstream = row.get("exact_entity_downstream_eligibility")
    exact_full_source = matched and row.get("source_scope") == "full_file"
    expected_downstream = (
        "eligible_exact_full_source_entity" if exact_full_source else None
    )
    if expected_downstream and downstream != expected_downstream:
        errors.append("exact full-source row lacks downstream eligibility marker")
    if not exact_full_source and downstream == "eligible_exact_full_source_entity":
        errors.append("non-exact/source-snippet row claims downstream exact-entity eligibility")

    evidence_fields = (
        "evidence_entity_start_line", "evidence_entity_end_line",
        "evidence_entity_start_byte", "evidence_entity_end_byte",
        "evidence_entity_source_sha256",
    )
    identifier_only = entity_status == "matched_identifier_only_code_conflict"
    if identifier_only:
        if row.get("source_scope") != "full_file":
            errors.append("identifier-only tier requires an exact full source file")
        if any(row.get(field) is None for field in evidence_fields):
            errors.append("identifier-only tier lacks separate evidence entity span/hash")
        if row.get("function_metric_evidence_tier") != "identifier_only_source_sensitivity":
            errors.append("identifier-only function values lack explicit sensitivity tier")
        if downstream != "ineligible_identifier_only_code_conflict":
            errors.append("identifier-only tier lacks explicit downstream ineligibility")
        for metric in (FUNCTION_METRICS - PROJECT_FUNCTION_METRICS) | (
            CLASS_METRICS - PROJECT_CLASS_METRICS
        ):
            if row.get(metric) is not None and not str(statuses.get(metric) or "").endswith(
                "_identifier_only_code_conflict"
            ):
                errors.append(f"{metric}: identifier-only value lacks column-level tier status")
    elif any(row.get(field) is not None for field in evidence_fields):
        errors.append("non-identifier row contains identifier-only evidence span/hash")

    snippet_fields = (
        "artifact_snippet_sha256", "artifact_snippet_size_bytes",
        "artifact_snippet_parser_status", "artifact_snippet_entity_match_status",
        "artifact_snippet_entity_start_line", "artifact_snippet_entity_end_line",
        "artifact_snippet_entity_start_byte", "artifact_snippet_entity_end_byte",
        "artifact_snippet_entity_source_sha256",
    )
    snippet_tier = entity_status == "artifact_snippet_metrics_only"
    if snippet_tier:
        if any(row.get(field) is None for field in snippet_fields):
            errors.append("artifact-snippet tier lacks side-specific snippet proof")
        if row.get("artifact_snippet_parser_status") != "ok":
            errors.append("artifact-snippet tier was not parsed without recovery")
        if row.get("artifact_snippet_entity_match_status") != "matched_exact":
            errors.append("artifact-snippet tier lacks an exact relative entity match")
        if row.get("function_metric_evidence_tier") != "artifact_snippet_function_only":
            errors.append("artifact-snippet function values lack explicit evidence tier")
        if downstream != "ineligible_artifact_snippet_function_only":
            errors.append("artifact-snippet tier lacks explicit downstream ineligibility")
        for metric in FUNCTION_METRICS - PROJECT_FUNCTION_METRICS:
            if row.get(metric) is not None and not str(statuses.get(metric) or "").endswith(
                "_artifact_snippet"
            ):
                errors.append(f"{metric}: artifact-snippet value lacks column-level tier status")
        for metric in CLASS_METRICS:
            expected = "not_applicable" if language == "c" else "exact_full_source_class_binding_required"
            if row.get(metric) is not None or statuses.get(metric) != expected:
                errors.append(f"{metric}: artifact-snippet tier must not claim class coverage")
    elif any(row.get(field) is not None for field in snippet_fields):
        errors.append("non-artifact-tier row contains artifact snippet proof")

    parser_status = row.get("parser_status")
    if parser_status == "parsed_with_recovery":
        file_parser_metrics = FILE_METRICS - {"file_countline", "file_countlineblank"}
        for metric in file_parser_metrics:
            if row.get(metric) is not None and statuses.get(metric) != "parsed_with_recovery":
                errors.append(
                    f"{metric}: recovered root parser-derived file value must be parsed_with_recovery"
                )
        diagnostics = row.get("diagnostics") or {}
        if not isinstance(diagnostics, dict):
            errors.append("diagnostics is not an object")
        else:
            entity_scope_status = diagnostics.get("entity_scope_parse_status")
            if matched and entity_scope_status not in {"ok", "parsed_with_recovery"}:
                errors.append("recovered matched entity lacks scope parse status")
            if entity_scope_status == "parsed_with_recovery":
                for metric in FUNCTION_METRICS - PROJECT_FUNCTION_METRICS - PYTHON_ONLY_METRICS:
                    if row.get(metric) is not None and statuses.get(metric) != "parsed_with_recovery":
                        errors.append(
                            f"{metric}: recovered entity-scope value must be parsed_with_recovery"
                        )
            class_scope_status = diagnostics.get("class_scope_parse_status")
            if class_scope_status == "parsed_with_recovery":
                for metric in CLASS_METRICS - PROJECT_CLASS_METRICS:
                    if row.get(metric) is not None and statuses.get(metric) != "parsed_with_recovery":
                        errors.append(
                            f"{metric}: recovered class-scope value must be parsed_with_recovery"
                        )

    for metric in PROJECT_FUNCTION_METRICS | PROJECT_CLASS_METRICS:
        status = statuses.get(metric)
        if status == "project_index_required" and row.get(metric) is not None:
            errors.append(f"{metric}: within-file pass populated a project-index metric")
    component_status = statuses.get("product_componentreuse")
    expected_component_status = (
        ("project_index_required" if exact_full_source else "exact_full_source_binding_required")
        if language in {"c", "cpp", "java", "python"} else None
    )
    if expected_component_status and component_status != expected_component_status:
        errors.append(
            "product_componentreuse: expected "
            f"{expected_component_status} for {language}, got {component_status}"
        )

    for prefix in ("product", "file"):
        path = row.get(f"{prefix}_countpath")
        path_log = row.get(f"{prefix}_countpathlog")
        if path is not None:
            if not isinstance(path, int) or path < 1:
                errors.append(f"{prefix}_countpath: expected positive integer")
            elif path_log != half_up_log10(path):
                errors.append(f"{prefix}_countpathlog: inconsistent with base-10 half-up formula")

    for prefix in ("product", "file"):
        total = row.get(f"{prefix}_countstmt")
        declared = row.get(f"{prefix}_countstmtdecl")
        executable = row.get(f"{prefix}_countstmtexe")
        if None not in {total, declared, executable}:
            if not (max(declared, executable) <= total <= declared + executable):
                errors.append(f"{prefix}: statement union bounds violated")

    loc = row.get("product_loc")
    total_lines = row.get("product_countline")
    blank = row.get("product_countlineblank")
    if None not in {loc, total_lines} and loc > total_lines:
        errors.append("product_loc exceeds product_countline")
    if None not in {blank, total_lines} and blank > total_lines:
        errors.append("product_countlineblank exceeds product_countline")

    names = {
        "n1": row.get("product_halsteaddistinctoperators"),
        "n2": row.get("product_halsteaddistinctoperands"),
        "N1": row.get("product_halsteadtotaloperators"),
        "N2": row.get("product_halsteadtotaloperands"),
        "vocabulary": row.get("product_halsteadvocabulary"),
        "length": row.get("product_halsteadlength"),
        "volume": row.get("product_halsteadvol"),
        "difficulty": row.get("product_halsteaddifficulty"),
        "effort": row.get("product_halsteadeffort"),
    }
    if all(value is not None for value in names.values()):
        expected_volume = names["length"] * math.log2(names["vocabulary"]) if names["vocabulary"] else 0.0
        expected_difficulty = (names["n1"] / 2.0) * (names["N2"] / names["n2"]) if names["n2"] else 0.0
        if names["vocabulary"] != names["n1"] + names["n2"]:
            errors.append("Halstead vocabulary identity violated")
        if names["length"] != names["N1"] + names["N2"]:
            errors.append("Halstead length identity violated")
        if not close(names["volume"], expected_volume):
            errors.append("Halstead volume identity violated")
        if not close(names["difficulty"], expected_difficulty):
            errors.append("Halstead difficulty identity violated")
        if not close(names["effort"], expected_volume * expected_difficulty):
            errors.append("Halstead effort identity violated")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Shard directories or part-*.jsonl globs")
    parser.add_argument("--report", required=True)
    parser.add_argument(
        "--request-input", action="append", default=[],
        help="Prepared request directory/file/glob; repeat as needed",
    )
    parser.add_argument(
        "--require-source-proof", action="store_true",
        help="Fail unless every output is bound to and re-hashed from one prepared request",
    )
    parser.add_argument("--max-errors", type=int, default=100)
    args = parser.parse_args(argv)
    validate_contract()
    paths = shard_paths(args.inputs)
    if not paths:
        parser.error("no shard files matched")
    seen: set[tuple[str, str]] = set()
    request_files = request_paths(args.request_input)
    if args.require_source_proof and not request_files:
        parser.error("--require-source-proof requires --request-input")
    proofs: dict[tuple[str, str], dict[str, Any]] = {}
    request_duplicate_count = 0
    for request_path in request_files:
        for request in iter_input(request_path):
            side = str(request.get("source_side") or "faulty")
            key = (extraction_request_id(request, side), side)
            if key in proofs:
                request_duplicate_count += 1
                continue
            proofs[key] = source_proof_for_request(request, side)
    duplicate_count = 0
    row_count = 0
    status_counts: Counter[str] = Counter()
    errors: list[dict[str, Any]] = []
    for path, line_no, row in records(paths):
        row_count += 1
        key = (
            str(row.get("extraction_request_id") or row.get("row_id", "")),
            str(row.get("source_side", "faulty")),
        )
        if key in seen:
            duplicate_count += 1
            if len(errors) < args.max_errors:
                errors.append({"path": str(path), "line": line_no, "row_id": str(row.get("row_id", "")), "error": "duplicate extraction_request_id/source_side"})
        seen.add(key)
        for status in row.get("metric_status_map", {}).values():
            status_counts[str(status)] += 1
        for message in validate_row(row):
            if len(errors) < args.max_errors:
                errors.append({"path": str(path), "line": line_no, "row_id": str(row.get("row_id", "")), "error": message})
        proof = proofs.get(key)
        if proof is None and args.require_source_proof:
            if len(errors) < args.max_errors:
                errors.append({
                    "path": str(path), "line": line_no,
                    "row_id": str(row.get("row_id", "")),
                    "error": "output key has no prepared-request source proof",
                })
        elif proof is not None:
            for message in validate_source_proof(row, proof):
                if len(errors) < args.max_errors:
                    errors.append({
                        "path": str(path), "line": line_no,
                        "row_id": str(row.get("row_id", "")), "error": message,
                    })
    missing_output_requests = len(set(proofs) - seen) if proofs else 0
    if args.require_source_proof and missing_output_requests and len(errors) < args.max_errors:
        errors.append({
            "path": "", "line": 0, "row_id": "",
            "error": f"{missing_output_requests} prepared requests lack outputs",
        })
    if request_duplicate_count and len(errors) < args.max_errors:
        errors.append({
            "path": "", "line": 0, "row_id": "",
            "error": f"{request_duplicate_count} duplicate prepared request keys",
        })
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "valid": not errors and duplicate_count == 0 and request_duplicate_count == 0,
        "row_count": row_count,
        "unique_row_side_count": len(seen),
        "duplicate_count": duplicate_count,
        "request_file_count": len(request_files),
        "request_count": len(proofs),
        "request_duplicate_count": request_duplicate_count,
        "missing_output_request_count": missing_output_requests,
        "source_proof_required": bool(args.require_source_proof),
        "source_proof_complete": bool(
            proofs and not request_duplicate_count and not missing_output_requests
            and len(seen) == len(proofs)
        ),
        "error_count_retained": len(errors),
        "errors": errors,
        "status_counts": dict(sorted(status_counts.items())),
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
        "request_inputs": [
            {"path": str(path), "sha256": sha256_file(path)} for path in request_files
        ],
    }
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "valid": report["valid"], "rows": row_count, "errors": len(errors)}, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
