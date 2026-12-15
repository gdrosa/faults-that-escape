#!/usr/bin/env python3
"""Validate revision-scoped project metric shards and explicit status rules."""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from project_source_index import CLASS_PROJECT_METRICS, PROJECT_METRICS
from custom_static_metrics import sha256_file


VALUE_STATUSES = {"ok_exact_revision", "resolved_lower_bound"}
NULL_STATUSES = {
    "repository_unavailable", "revision_unresolved", "tree_unavailable",
    "missing_blob_prerequisite", "blob_unavailable", "parser_error",
    "target_file_not_in_revision", "entity_not_found", "ambiguous_entity",
    "target_source_unavailable",
    "not_applicable", "ambiguous_class_declaration",
    "class_declaration_not_in_file", "extractor_internal_error", "partial_index",
    "canonical_source_not_full_file", "canonical_source_binding_invalid",
    "canonical_entity_binding_mismatch", "canonical_entity_binding_ambiguous",
}


def paths_from(values: Sequence[str]) -> list[Path]:
    result: set[Path] = set()
    for value in values:
        path = Path(value)
        if path.is_dir():
            result.update(path.glob("part-*.jsonl"))
        else:
            result.update(Path(item) for item in glob.glob(value))
    return sorted(path.resolve() for path in result)


def validate_row(row: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    statuses = row.get("project_metric_status_map")
    if not isinstance(statuses, dict):
        return ["project_metric_status_map is not an object"]
    if set(statuses) != PROJECT_METRICS:
        errors.append(f"status keys differ: missing={sorted(PROJECT_METRICS-set(statuses))}, extra={sorted(set(statuses)-PROJECT_METRICS)}")
    for metric in PROJECT_METRICS:
        if metric not in row:
            errors.append(f"missing metric column {metric}")
            continue
        status = statuses.get(metric)
        value = row.get(metric)
        if value is None and status in VALUE_STATUSES:
            errors.append(f"{metric}: null with value status {status}")
        if value is not None and status in NULL_STATUSES:
            errors.append(f"{metric}: value with null status {status}")
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            errors.append(f"{metric}: expected nonnegative integer")
        if status == "extractor_internal_error":
            errors.append(f"{metric}: extractor_internal_error")
    # Exact revision-scoped values require an exhaustive source tree. Keep
    # incomplete runs as explicit lower-bound audit artifacts, but never let a
    # missing coverage proof pass under the exact status literal.
    if any(status == "ok_exact_revision" for status in statuses.values()):
        diagnostics = row.get("project_index_diagnostics")
        if not isinstance(diagnostics, dict):
            errors.append("exact project metric lacks project_index_diagnostics")
        elif diagnostics.get("source_coverage_complete") is not True:
            errors.append("exact project metric lacks complete source coverage")
        if row.get("canonical_source_binding_sha256"):
            if diagnostics.get("temporal_index_valid") is not True:
                errors.append("canonical exact project metric lacks valid temporal index")
            discovery_reasons = diagnostics.get("discovery_incomplete_reasons")
            try:
                discovery_reasons_empty = (
                    discovery_reasons is None or len(discovery_reasons) == 0
                )
            except TypeError:
                discovery_reasons_empty = False
            if not discovery_reasons_empty:
                errors.append("canonical exact project metric retains discovery gaps")
            if row.get("project_index_status") != "targeted_index":
                errors.append("canonical exact project metric did not use complete targeted index")
    component_value = row.get("product_componentreuse")
    component_status = statuses.get("product_componentreuse")
    if component_value is not None and component_status not in VALUE_STATUSES:
        errors.append("product_componentreuse value lacks exact/lower-bound status")
    if row.get("matched_enclosing_class_qualified_name") in {None, ""} and all(
        statuses.get(metric) == "not_applicable" for metric in CLASS_PROJECT_METRICS
    ):
        for metric in CLASS_PROJECT_METRICS:
            if row.get(metric) is not None:
                errors.append(f"{metric}: not_applicable value must be null")
    resolved = row.get("resolved_revision")
    if resolved is not None and not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", str(resolved)):
        errors.append("resolved_revision is not a full lowercase commit SHA")
    if not row.get("extraction_request_id"):
        errors.append("missing extraction_request_id")
    matched = row.get("entity_match_status") == "matched_exact"
    provenance_fields = (
        "matched_entity_path", "matched_entity_blob_sha",
        "matched_entity_start_line", "matched_entity_end_line",
        "matched_entity_start_byte", "matched_entity_end_byte",
        "matched_entity_source_sha256", "source_input_locator",
        "source_git_blob_sha", "source_sha256", "source_size_bytes",
    )
    if matched:
        if any(row.get(field) in {None, ""} for field in provenance_fields):
            errors.append("matched_exact row lacks repository entity provenance")
        else:
            blob = row.get("matched_entity_blob_sha")
            if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", str(blob)):
                errors.append("matched_entity_blob_sha is not a full lowercase Git blob SHA")
            if row.get("source_git_blob_sha") != blob:
                errors.append("source_git_blob_sha differs from matched_entity_blob_sha")
            for field in ("source_sha256", "matched_entity_source_sha256"):
                if not re.fullmatch(r"[0-9a-f]{64}", str(row.get(field))):
                    errors.append(f"{field} is not a lowercase SHA-256")
            start_line, end_line = row["matched_entity_start_line"], row["matched_entity_end_line"]
            start_byte, end_byte = row["matched_entity_start_byte"], row["matched_entity_end_byte"]
            if not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in (start_line, end_line, start_byte, end_byte)
            ):
                errors.append("matched entity span values must be integers")
            elif not (1 <= start_line <= end_line and 0 <= start_byte < end_byte):
                errors.append("matched entity span is invalid")
            source_size = row.get("source_size_bytes")
            if not isinstance(source_size, int) or isinstance(source_size, bool) or source_size <= 0:
                errors.append("source_size_bytes must be a positive integer")
            elif end_byte > source_size:
                errors.append("matched entity byte span exceeds source_size_bytes")
            if row.get("canonical_source_binding_sha256"):
                if row.get("canonical_binding_match_status") != "matched_exact_file_entity_identity":
                    errors.append("matched canonical row lacks exact binding match status")
                expected_path = (
                    row.get("canonical_source_retrieved_resolved_path")
                    or row.get("canonical_source_requested_path")
                )
                if row.get("matched_entity_path") != expected_path:
                    errors.append("matched_entity_path differs from canonical binding")
                comparisons = {
                    "matched_entity_blob_sha": "canonical_source_retrieved_blob_oid",
                    "source_sha256": "canonical_source_sha256",
                    "source_size_bytes": "canonical_source_size_bytes",
                    "matched_entity_start_line": "canonical_matched_entity_start_line",
                    "matched_entity_end_line": "canonical_matched_entity_end_line",
                    "matched_entity_start_byte": "canonical_matched_entity_start_byte",
                    "matched_entity_end_byte": "canonical_matched_entity_end_byte",
                    "matched_entity_source_sha256": "canonical_matched_entity_source_sha256",
                }
                for actual, expected in comparisons.items():
                    if row.get(actual) != row.get(expected):
                        errors.append(f"{actual} differs from canonical binding")
    elif any(row.get(field) not in {None, ""} for field in provenance_fields):
        errors.append("unmatched row contains matched repository entity provenance")
    if row.get("canonical_source_binding_sha256"):
        if row.get("extraction_request_id") != row.get(
            "canonical_source_selected_extraction_request_id"
        ):
            errors.append("project extraction ID differs from canonical selected extraction ID")
        eligibility = row.get("canonical_project_eligibility_status")
        if eligibility == "eligible_exact_canonical_file" and not matched:
            if row.get("entity_match_status") not in {
                "canonical_entity_binding_mismatch",
                "canonical_entity_binding_ambiguous", "target_file_not_in_revision",
                "target_source_unavailable",
            }:
                errors.append("eligible canonical row has unexplained entity mismatch")
        elif eligibility != "eligible_exact_canonical_file":
            if matched or row.get("entity_match_status") != eligibility:
                errors.append("canonical terminal row was not preserved as explicit null")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--report", required=True)
    parser.add_argument("--max-errors", type=int, default=100)
    args = parser.parse_args(argv)
    paths = paths_from(args.inputs)
    if not paths:
        parser.error("no project shards matched")
    seen: set[tuple[str, str]] = set()
    errors: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    rows = duplicates = 0
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                rows += 1
                row = json.loads(line)
                key = (str(row.get("extraction_request_id", "")), str(row.get("source_side", "faulty")))
                if key in seen:
                    duplicates += 1
                    if len(errors) < args.max_errors:
                        errors.append({"path": str(path), "line": line_no, "row_id": row.get("row_id"), "error": "duplicate extraction_request_id/source_side"})
                seen.add(key)
                status_counts.update(map(str, row.get("project_metric_status_map", {}).values()))
                for message in validate_row(row):
                    if len(errors) < args.max_errors:
                        errors.append({"path": str(path), "line": line_no, "row_id": row.get("row_id"), "error": message})
    report = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "valid": not errors and duplicates == 0, "row_count": rows,
        "unique_request_side_count": len(seen), "duplicate_count": duplicates,
        "error_count_retained": len(errors), "errors": errors,
        "status_counts": dict(sorted(status_counts.items())),
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
    }
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "valid": report["valid"], "rows": rows, "errors": len(errors)}, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
