#!/usr/bin/env python3
"""Canonical selected-source identity shared by selector and project metrics.

The source selector and the revision-scoped project extractor are separate
stages.  A qualified name alone is not a safe join between them: overloads and
duplicate declarations can share names.  This module defines the immutable
file/entity binding that the selector copies into every selected project
request and that every downstream stage revalidates.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping


BINDING_SCHEMA_VERSION = 1
ELIGIBLE_STATUS = "eligible_exact_canonical_file"
TERMINAL_NON_FILE_STATUS = "canonical_source_not_full_file"
TERMINAL_INVALID_STATUS = "canonical_source_binding_invalid"

# These values, and no mutable diagnostics, form the signed binding payload.
BINDING_PAYLOAD_FIELDS = (
    "canonical_source_binding_schema_version",
    "canonical_source_side",
    "canonical_source_row_id",
    "canonical_source_selected_extraction_request_id",
    "canonical_source_selection_status",
    "canonical_project_eligibility_status",
    "canonical_source_scope",
    "canonical_source_retrieval_status",
    "canonical_source_input_locator",
    "canonical_source_sha256",
    "canonical_source_size_bytes",
    "canonical_source_requested_path",
    "canonical_source_requested_revision",
    "canonical_source_retrieved_resolved_path",
    "canonical_source_retrieved_resolved_revision",
    "canonical_source_retrieved_blob_oid",
    "canonical_entity_match_status",
    "canonical_entity_match_evidence",
    "canonical_matched_entity_qualified_name",
    "canonical_matched_enclosing_class_qualified_name",
    "canonical_matched_entity_start_line",
    "canonical_matched_entity_end_line",
    "canonical_matched_entity_start_byte",
    "canonical_matched_entity_end_byte",
    "canonical_matched_entity_source_sha256",
)
INTEGER_PAYLOAD_FIELDS = {
    "canonical_source_binding_schema_version",
    "canonical_source_size_bytes",
    "canonical_matched_entity_start_line",
    "canonical_matched_entity_end_line",
    "canonical_matched_entity_start_byte",
    "canonical_matched_entity_end_byte",
}


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if bool(value != value):  # NaN/NaT without importing pandas.
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null", "<na>"} else text


def optional_integer(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def requested_path(request: Mapping[str, Any], side: str) -> str:
    fields = (
        ("fixed_candidate_path", "fixed_path", "candidate_path", "path")
        if side == "fixed" else
        ("candidate_path", "path_at_observation", "path")
    )
    for field in fields:
        value = clean(request.get(field))
        if value:
            return value.replace("\\", "/").lstrip("./")
    return ""


def requested_revision(request: Mapping[str, Any], side: str) -> str:
    fields = (
        ("fixed_revision", "fixed_commit", "fixing_commit_sha")
        if side == "fixed" else
        ("faulty_revision", "observation_commit")
    )
    for field in fields:
        value = clean(request.get(field))
        if value:
            return value
    return ""


def eligibility_status(selected: Mapping[str, Any]) -> str:
    if clean(selected.get("source_scope")) != "full_file":
        return TERMINAL_NON_FILE_STATUS
    source_sha = clean(selected.get("source_sha256"))
    entity_sha = clean(selected.get("matched_entity_source_sha256"))
    source_size = optional_integer(selected.get("source_size_bytes"))
    start_line = optional_integer(selected.get("matched_entity_start_line"))
    end_line = optional_integer(selected.get("matched_entity_end_line"))
    start_byte = optional_integer(selected.get("matched_entity_start_byte"))
    end_byte = optional_integer(selected.get("matched_entity_end_byte"))
    valid = (
        clean(selected.get("entity_match_status")) == "matched_exact"
        and bool(clean(selected.get("source_input_locator")))
        and bool(re.fullmatch(r"[0-9a-f]{64}", source_sha))
        and bool(re.fullmatch(r"[0-9a-f]{64}", entity_sha))
        and source_size is not None and source_size > 0
        and start_line is not None and end_line is not None
        and 1 <= start_line <= end_line
        and start_byte is not None and end_byte is not None
        and 0 <= start_byte < end_byte <= source_size
    )
    return ELIGIBLE_STATUS if valid else TERMINAL_INVALID_STATUS


def binding_from_selection(
    selected: Mapping[str, Any], request: Mapping[str, Any], side: str,
) -> dict[str, Any]:
    """Build canonical binding columns for one uniquely selected candidate."""
    selected_id = clean(selected.get("extraction_request_id"))
    request_id = clean(request.get("extraction_request_id"))
    if not selected_id or selected_id != request_id:
        raise ValueError("selected static row/request extraction identity differs")
    row_id = clean(selected.get("row_id"))
    if not row_id or row_id != clean(request.get("row_id")):
        raise ValueError("selected static row/request canonical row identity differs")
    if clean(selected.get("source_side")) != side or clean(request.get("source_side")) != side:
        raise ValueError("selected static row/request source side differs")

    result: dict[str, Any] = {
        "canonical_source_binding_schema_version": BINDING_SCHEMA_VERSION,
        "canonical_source_side": side,
        "canonical_source_row_id": row_id,
        "canonical_source_selected_extraction_request_id": selected_id,
        "canonical_source_selection_status": "selected_unique_exact",
        "canonical_project_eligibility_status": eligibility_status(selected),
        "canonical_source_scope": clean(selected.get("source_scope")) or None,
        "canonical_source_retrieval_status": clean(selected.get("source_retrieval_status")) or None,
        "canonical_source_input_locator": clean(selected.get("source_input_locator")) or None,
        "canonical_source_sha256": clean(selected.get("source_sha256")) or None,
        "canonical_source_size_bytes": optional_integer(selected.get("source_size_bytes")),
        "canonical_source_requested_path": requested_path(request, side) or None,
        "canonical_source_requested_revision": requested_revision(request, side) or None,
        "canonical_source_retrieved_resolved_path": clean(request.get("retrieved_resolved_path")) or None,
        "canonical_source_retrieved_resolved_revision": clean(request.get("retrieved_resolved_revision")) or None,
        "canonical_source_retrieved_blob_oid": clean(request.get("retrieved_blob_oid")).lower() or None,
        "canonical_entity_match_status": clean(selected.get("entity_match_status")) or None,
        "canonical_entity_match_evidence": clean(selected.get("entity_match_evidence")) or None,
        "canonical_matched_entity_qualified_name": clean(selected.get("matched_entity_qualified_name")) or None,
        "canonical_matched_enclosing_class_qualified_name": clean(selected.get("matched_enclosing_class_qualified_name")) or None,
        "canonical_matched_entity_start_line": optional_integer(selected.get("matched_entity_start_line")),
        "canonical_matched_entity_end_line": optional_integer(selected.get("matched_entity_end_line")),
        "canonical_matched_entity_start_byte": optional_integer(selected.get("matched_entity_start_byte")),
        "canonical_matched_entity_end_byte": optional_integer(selected.get("matched_entity_end_byte")),
        "canonical_matched_entity_source_sha256": clean(selected.get("matched_entity_source_sha256")) or None,
    }
    result["canonical_source_binding_sha256"] = binding_sha256(result)
    return result


def binding_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    # Parquet round-trips nullable strings as empty strings after fillna and
    # nullable integers as NumPy/float scalars.  Normalize the signed payload
    # to semantic JSON types so serialization format cannot alter identity.
    result: dict[str, Any] = {}
    for field in BINDING_PAYLOAD_FIELDS:
        if field in INTEGER_PAYLOAD_FIELDS:
            result[field] = optional_integer(row.get(field))
        else:
            value = clean(row.get(field))
            result[field] = value or None
    return result


def binding_sha256(row: Mapping[str, Any]) -> str:
    payload = json.dumps(
        binding_payload(row), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_binding(row: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if optional_integer(row.get("canonical_source_binding_schema_version")) != BINDING_SCHEMA_VERSION:
        errors.append("canonical binding schema version differs")
    side = clean(row.get("canonical_source_side"))
    if side not in {"faulty", "fixed"}:
        errors.append("canonical binding side is invalid")
    if clean(row.get("source_side")) != side:
        errors.append("request source side differs from canonical binding")
    if clean(row.get("row_id")) != clean(row.get("canonical_source_row_id")):
        errors.append("request row_id differs from canonical binding")
    request_id = clean(row.get("extraction_request_id"))
    if request_id != clean(row.get("canonical_source_selected_extraction_request_id")):
        errors.append("request extraction ID differs from selected canonical source")
    if clean(row.get("canonical_source_selection_status")) != "selected_unique_exact":
        errors.append("canonical source was not selected_unique_exact")
    eligibility = clean(row.get("canonical_project_eligibility_status"))
    if eligibility not in {ELIGIBLE_STATUS, TERMINAL_NON_FILE_STATUS, TERMINAL_INVALID_STATUS}:
        errors.append("canonical project eligibility status is invalid")
    expected = clean(row.get("canonical_source_binding_sha256"))
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        errors.append("canonical source binding SHA-256 is invalid")
    else:
        try:
            observed = binding_sha256(row)
        except (TypeError, ValueError):
            errors.append("canonical source binding payload is not serializable")
        else:
            if observed != expected:
                errors.append("canonical source binding SHA-256 differs")
    if eligibility == ELIGIBLE_STATUS:
        # Reconstruct the subset used by eligibility_status under unprefixed
        # names and verify that the selector did not claim eligibility loosely.
        selected_view = {
            "source_scope": row.get("canonical_source_scope"),
            "source_input_locator": row.get("canonical_source_input_locator"),
            "source_sha256": row.get("canonical_source_sha256"),
            "source_size_bytes": row.get("canonical_source_size_bytes"),
            "entity_match_status": row.get("canonical_entity_match_status"),
            "matched_entity_start_line": row.get("canonical_matched_entity_start_line"),
            "matched_entity_end_line": row.get("canonical_matched_entity_end_line"),
            "matched_entity_start_byte": row.get("canonical_matched_entity_start_byte"),
            "matched_entity_end_byte": row.get("canonical_matched_entity_end_byte"),
            "matched_entity_source_sha256": row.get("canonical_matched_entity_source_sha256"),
        }
        if eligibility_status(selected_view) != ELIGIBLE_STATUS:
            errors.append("eligible canonical source binding lacks exact file/entity proof")
        if not clean(row.get("canonical_source_requested_path")):
            errors.append("eligible canonical source binding lacks requested path")
        if not clean(row.get("canonical_source_requested_revision")):
            errors.append("eligible canonical source binding lacks requested revision")
    return errors
