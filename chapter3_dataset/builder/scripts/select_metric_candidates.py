#!/usr/bin/env python3
"""Select one source-metric candidate per canonical row and source side.

An exact, full-source entity with explicit downstream eligibility always has
precedence and is the only tier allowed to emit a project request.  When no
such candidate exists, exactly one reviewed artifact-snippet or identifier-only
candidate may be retained as an explicitly ineligible static sensitivity row.
Ambiguity at the highest populated tier yields a null canonical row. Candidate
rank, path order, and input order are never tie-breakers.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from custom_static_metrics import (
    CLASS_METRICS, EXPERIMENT, FILE_METRICS, FUNCTION_METRICS,
    PYTHON_ONLY_METRICS, family_statuses, sha256_file,
)
from parquet_bigint import coerce_bigint_columns
from validate_static_metric_shards import validate_row as validate_static_row
from source_metric_provenance import (
    SourceProvenanceError,
    validate_selection_inputs,
)
from canonical_source_binding import (
    BINDING_PAYLOAD_FIELDS,
    binding_from_selection,
)


SCRIPT = Path(__file__).resolve()
LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
ALL_METRICS = FUNCTION_METRICS | FILE_METRICS | CLASS_METRICS
EXACT_ENTITY_STATUS = "matched_exact"
EXACT_DOWNSTREAM_STATUS = "eligible_exact_full_source_entity"
ARTIFACT_ENTITY_STATUS = "artifact_snippet_metrics_only"
ARTIFACT_FUNCTION_TIER = "artifact_snippet_function_only"
ARTIFACT_DOWNSTREAM_STATUS = "ineligible_artifact_snippet_function_only"
IDENTIFIER_ENTITY_STATUS = "matched_identifier_only_code_conflict"
IDENTIFIER_FUNCTION_TIER = "identifier_only_source_sensitivity"
IDENTIFIER_CLASS_TIER = "identifier_only_source_sensitivity"
IDENTIFIER_DOWNSTREAM_STATUS = "ineligible_identifier_only_code_conflict"


def selection_tier(row: dict[str, Any]) -> str | None:
    """Return the reviewed selection tier, rejecting stale partial schemas."""
    entity_status = str(row.get("entity_match_status") or "")
    downstream = str(row.get("exact_entity_downstream_eligibility") or "")
    if (
        entity_status == EXACT_ENTITY_STATUS
        and str(row.get("source_scope") or "") == "full_file"
        and downstream == EXACT_DOWNSTREAM_STATUS
    ):
        return "exact"
    if (
        entity_status == ARTIFACT_ENTITY_STATUS
        and row.get("function_metric_evidence_tier") == ARTIFACT_FUNCTION_TIER
        and downstream == ARTIFACT_DOWNSTREAM_STATUS
    ):
        return "artifact_snippet"
    if (
        entity_status == IDENTIFIER_ENTITY_STATUS
        and row.get("function_metric_evidence_tier") == IDENTIFIER_FUNCTION_TIER
        and row.get("class_metric_evidence_tier") == IDENTIFIER_CLASS_TIER
        and downstream == IDENTIFIER_DOWNSTREAM_STATUS
    ):
        return "identifier_only"
    return None


def atomic_parquet(frame: pd.DataFrame, path: Path) -> dict[str, int]:
    """Write ``frame`` atomically; returns any out-of-int64 float64 coercion."""
    coercions = coerce_bigint_columns(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp.parquet", dir=path.parent)
    os.close(fd)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise
    return coercions


def parquet_paths(values: Sequence[str]) -> list[Path]:
    result: set[Path] = set()
    for value in values:
        path = Path(value)
        if path.is_dir():
            result.update(path.glob("shard-*-of-*.parquet"))
        else:
            result.update(Path(item) for item in glob.glob(value))
    return sorted(path.resolve() for path in result)


def metric_paths(values: Sequence[str]) -> list[Path]:
    result: set[Path] = set()
    for value in values:
        path = Path(value)
        if path.is_dir():
            result.update(path.glob("part-*.jsonl"))
            result.update(path.glob("part-*.parquet"))
        else:
            result.update(Path(item) for item in glob.glob(value))
    return sorted(path.resolve() for path in result)


def read_metrics(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        if path.suffix == ".parquet":
            rows.extend(pd.read_parquet(path).to_dict(orient="records"))
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(f"{path}:{line_no}: expected JSON object")
                    rows.append(value)
    return rows


def null_canonical_row(ledger_row: dict[str, Any], side: str, status: str) -> dict[str, Any]:
    language = str(ledger_row.get("language") or "")
    statuses = {metric: status for metric in ALL_METRICS}
    if language != "python":
        for metric in PYTHON_ONLY_METRICS:
            statuses[metric] = "not_applicable"
    if language == "c":
        for metric in CLASS_METRICS:
            statuses[metric] = "not_applicable"
    return {
        "row_id": str(ledger_row["row_id"]), "source_side": side,
        "language": language, "extraction_request_id": None,
        **{metric: None for metric in ALL_METRICS},
        "metric_status_map": statuses, "family_status_map": family_statuses(statuses),
        "parser_status": status, "entity_match_status": status,
        "entity_match_evidence": None, "matched_entity_qualified_name": None,
        "matched_enclosing_class_qualified_name": None,
        "source_retrieval_status": status, "source_input_locator": None,
        "source_sha256": None, "source_size_bytes": None,
        "matched_entity_start_line": None, "matched_entity_end_line": None,
        "matched_entity_start_byte": None, "matched_entity_end_byte": None,
        "matched_entity_source_sha256": None,
        "exact_entity_downstream_eligibility": None,
        "function_metric_evidence_tier": None,
        "file_metric_evidence_tier": None,
        "class_metric_evidence_tier": None,
        "diagnostics": {"candidate_selection_status": status},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--request-shards", nargs="+", required=True)
    parser.add_argument("--metric-shards", nargs="+", required=True)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-requests-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline-partition-manifest", type=Path)
    parser.add_argument("--recovery-manifest", type=Path)
    parser.add_argument("--require-provenance-chain", action="store_true")
    parser.add_argument("--include-nonextractable", action="store_true")
    args = parser.parse_args(argv)

    ledger = pd.read_parquet(args.ledger).fillna("")
    if not args.include_nonextractable:
        ledger = ledger[ledger.included_in_extractable_universe.astype(bool)].copy()
    if ledger.row_id.duplicated().any():
        raise ValueError("ledger row_id is not unique")
    request_paths = parquet_paths(args.request_shards)
    if not request_paths:
        parser.error("no prepared request shards matched")
    requests = pd.concat([pd.read_parquet(path) for path in request_paths], ignore_index=True).fillna("")
    if set(requests.source_side.unique()) != {args.source_side}:
        raise ValueError("prepared request side differs from --source-side")
    if requests.duplicated(["extraction_request_id", "source_side"]).any():
        raise ValueError("prepared requests duplicate extraction_request_id/source_side")
    output_paths = metric_paths(args.metric_shards)
    if not output_paths:
        parser.error("no source metric shards matched")
    if args.recovery_manifest is not None and args.baseline_partition_manifest is None:
        parser.error("--recovery-manifest requires --baseline-partition-manifest")
    if args.require_provenance_chain and (
        args.baseline_partition_manifest is None or args.recovery_manifest is None
    ):
        parser.error(
            "--require-provenance-chain requires complete baseline and recovery manifests"
        )
    provenance: dict[str, Any] | None = None
    if args.baseline_partition_manifest is not None:
        try:
            provenance = validate_selection_inputs(
                source_side=args.source_side,
                request_paths=request_paths,
                metric_paths=output_paths,
                baseline_partition_manifest=args.baseline_partition_manifest.resolve(),
                recovery_manifest=(
                    args.recovery_manifest.resolve()
                    if args.recovery_manifest is not None else None
                ),
            )
        except SourceProvenanceError as exc:
            parser.error(f"source metric provenance validation failed: {exc}")
    metric_rows = read_metrics(output_paths)
    seen: set[tuple[str, str]] = set()
    metrics_by_row: dict[str, list[dict[str, Any]]] = {}
    for row in metric_rows:
        key = (str(row.get("extraction_request_id") or ""), str(row.get("source_side") or "faulty"))
        if key in seen:
            raise ValueError(f"duplicate metric output key {key}")
        seen.add(key)
        if key[1] != args.source_side:
            raise ValueError(f"metric output side {key[1]} differs from {args.source_side}")
        metrics_by_row.setdefault(str(row.get("row_id") or ""), []).append(row)
    request_by_id = {
        str(row["extraction_request_id"]): row
        for row in requests.to_dict(orient="records")
    }
    unknown_outputs = sorted(
        key[0] for key in seen if key[0] not in request_by_id
    )
    if unknown_outputs:
        raise ValueError(f"metric outputs absent from prepared requests: {unknown_outputs[:10]}")
    output_ids = {key[0] for key in seen}
    missing_outputs = sorted(set(request_by_id) - output_ids)
    if missing_outputs:
        raise ValueError(
            f"metric extraction is incomplete: {len(missing_outputs)} prepared requests "
            f"lack output; sample={missing_outputs[:10]}"
        )
    output_validation_errors: list[dict[str, Any]] = []
    for row in metric_rows:
        errors = validate_static_row(row)
        if errors:
            output_validation_errors.extend({
                "extraction_request_id": row.get("extraction_request_id"), "error": error,
            } for error in errors)
    if output_validation_errors:
        raise ValueError(
            "source metric outputs fail validation; sample="
            + json.dumps(output_validation_errors[:10], sort_keys=True)
        )

    canonical: list[dict[str, Any]] = []
    project_requests: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for ledger_row in ledger.to_dict(orient="records"):
        row_id = str(ledger_row["row_id"])
        candidates = metrics_by_row.get(row_id, [])
        tiers = {
            name: [row for row in candidates if selection_tier(row) == name]
            for name in ("exact", "artifact_snippet", "identifier_only")
        }
        exact = tiers["exact"]
        artifact = tiers["artifact_snippet"]
        identifier_only = tiers["identifier_only"]
        if len(exact) == 1:
            selected = dict(exact[0])
            selected_id = str(selected["extraction_request_id"])
            selected["selection_status"] = "selected_unique_exact"
            selected["selected_extraction_request_id"] = selected_id
            selected["candidate_output_count"] = len(candidates)
            selected["candidate_exact_match_count"] = 1
            canonical.append(selected)
            project = dict(request_by_id[selected_id])
            project.update(binding_from_selection(selected, project, args.source_side))
            project["matched_entity_qualified_name"] = selected.get("matched_entity_qualified_name")
            project["matched_enclosing_class_qualified_name"] = selected.get("matched_enclosing_class_qualified_name")
            project["entity_qualified_name"] = selected.get("matched_entity_qualified_name")
            project["enclosing_class_qualified_name"] = selected.get("matched_enclosing_class_qualified_name")
            if args.source_side == "fixed":
                project["fixed_entity_qualified_name"] = selected.get("matched_entity_qualified_name")
                project["fixed_class_name"] = selected.get("matched_enclosing_class_qualified_name") or project.get("fixed_class_name", "")
            project_requests.append(project)
            selection_status = "selected_unique_exact"
        else:
            sensitivity: dict[str, Any] | None = None
            if len(exact) > 1:
                selection_status = "candidate_selection_multiple_exact_matches"
            elif len(artifact) == 1:
                sensitivity = artifact[0]
                selection_status = "selected_unique_artifact_snippet_metrics_only"
            elif len(artifact) > 1:
                selection_status = (
                    "candidate_selection_multiple_artifact_snippet_metrics_only"
                )
            elif len(identifier_only) == 1:
                sensitivity = identifier_only[0]
                selection_status = "selected_unique_identifier_only_code_conflict"
            elif len(identifier_only) > 1:
                selection_status = (
                    "candidate_selection_multiple_identifier_only_code_conflict"
                )
            else:
                selection_status = (
                    "candidate_output_missing" if not candidates
                    else "candidate_selection_no_exact_match"
                )
            if sensitivity is not None:
                selected = dict(sensitivity)
                selected_id = str(selected["extraction_request_id"])
            else:
                selected_id = ""
                selected = null_canonical_row(
                    ledger_row, args.source_side, selection_status,
                )
            selected["selection_status"] = selection_status
            selected["selected_extraction_request_id"] = selected_id or None
            selected["candidate_output_count"] = len(candidates)
            selected["candidate_exact_match_count"] = len(exact)
            canonical.append(selected)
        selected["candidate_artifact_snippet_match_count"] = len(artifact)
        selected["candidate_identifier_only_match_count"] = len(identifier_only)
        audit.append({
            "row_id": row_id, "source_side": args.source_side,
            "selection_status": selection_status,
            "candidate_output_count": len(candidates),
            "candidate_exact_match_count": len(exact),
            "candidate_artifact_snippet_match_count": len(artifact),
            "candidate_identifier_only_match_count": len(identifier_only),
            "selected_extraction_request_id": selected_id,
            "exact_extraction_request_ids_json": json.dumps(
                sorted(str(row.get("extraction_request_id") or "") for row in exact)
            ),
            "artifact_snippet_extraction_request_ids_json": json.dumps(
                sorted(str(row.get("extraction_request_id") or "") for row in artifact)
            ),
            "identifier_only_extraction_request_ids_json": json.dumps(
                sorted(
                    str(row.get("extraction_request_id") or "")
                    for row in identifier_only
                )
            ),
            "candidate_entity_status_counts_json": json.dumps(
                pd.Series([str(row.get("entity_match_status")) for row in candidates]).value_counts().sort_index().to_dict(),
                sort_keys=True,
            ),
        })

    canonical_frame = pd.DataFrame(canonical)
    # Keep the full reviewed output schema even when every row for a particular
    # provenance tier is null. This prevents a null population from silently
    # dropping evidence columns needed to interpret sensitivity rows elsewhere.
    for column in sorted({key for row in metric_rows for key in row}):
        if column not in canonical_frame:
            canonical_frame[column] = None
    audit_frame = pd.DataFrame(audit)
    project_frame = pd.DataFrame(project_requests)
    if project_frame.empty:
        project_frame = requests.iloc[0:0].copy()
        for column in (
            "matched_entity_qualified_name", "matched_enclosing_class_qualified_name",
            "entity_qualified_name", "enclosing_class_qualified_name",
            *BINDING_PAYLOAD_FIELDS, "canonical_source_binding_sha256",
        ):
            if column not in project_frame:
                project_frame[column] = pd.Series(dtype="object")
    if len(canonical_frame) != len(ledger) or canonical_frame.row_id.nunique() != len(ledger):
        raise AssertionError("canonical selection cardinality/uniqueness violated")
    if canonical_frame.duplicated(["row_id", "source_side"]).any():
        raise AssertionError("canonical selection duplicates row_id/source_side")
    if not project_frame.empty and project_frame.duplicated(["row_id", "source_side"]).any():
        raise AssertionError("project request duplicates row_id/source_side")
    bigint_coercions = {
        "canonical": atomic_parquet(canonical_frame, args.output.resolve()),
        "project_requests": atomic_parquet(
            project_frame, args.project_requests_output.resolve()
        ),
        "audit": atomic_parquet(audit_frame, args.audit_output.resolve()),
    }
    manifest = {
        "schema_version": 3, "engine": "select_metric_candidates",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_side": args.source_side,
        "complete": True,
        "selection_rule": (
            "precedence exact eligible full-source entity > artifact-snippet "
            "function-only > identifier-only code-conflict; exactly one at the "
            "highest populated tier; no order/rank tie-break"
        ),
        "project_request_identity_rule": (
            "only selected_unique_exact with matched_exact, full_file, and "
            "eligible_exact_full_source_entity; selected extraction ID plus canonical "
            "file SHA/size and exact entity line/byte span/SHA-256"
        ),
        # NPATH is arbitrary precision by contract and exceeds int64; the Parquet
        # views hold float64 while the exact integers stay in the hash-frozen
        # JSONL extraction shards.
        "parquet_bigint_float64_coercions": bigint_coercions,
        "canonical_rows": len(canonical_frame), "project_request_rows": len(project_frame),
        "prepared_request_rows": len(requests), "metric_output_rows": len(metric_rows),
        "missing_metric_output_rows": 0, "duplicate_metric_output_rows": 0,
        "selection_status_counts": canonical_frame.selection_status.value_counts().sort_index().to_dict(),
        "inputs": {
            "ledger": {"path": str(args.ledger.resolve()), "sha256": sha256_file(args.ledger.resolve())},
            "requests": [{"path": str(path), "sha256": sha256_file(path)} for path in request_paths],
            "metrics": [{"path": str(path), "sha256": sha256_file(path)} for path in output_paths],
        },
        "source_metric_provenance": provenance,
        "outputs": {
            "canonical_source_metrics": {"path": str(args.output.resolve()), "sha256": sha256_file(args.output.resolve())},
            "project_requests": {"path": str(args.project_requests_output.resolve()), "sha256": sha256_file(args.project_requests_output.resolve())},
            "selection_audit": {"path": str(args.audit_output.resolve()), "sha256": sha256_file(args.audit_output.resolve())},
        },
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "implementation": {"path": str(SCRIPT), "sha256": sha256_file(SCRIPT)},
        "invariants": {
            "one_canonical_row_per_ledger_row": True,
            "unique_row_id_source_side": True,
            "project_requests_only_for_unique_exact_selection": True,
            "project_requests_bind_selected_extraction_id": True,
            "project_requests_bind_exact_file_and_entity_identity": True,
            "project_requests_require_exact_full_source_downstream_eligibility": True,
            "nonexact_static_sensitivity_rows_never_emit_project_requests": True,
            "nonexact_tier_precedence_is_artifact_snippet_before_identifier_only": True,
            "candidate_rank_not_used": True,
            "reviewed_custom_source_provenance_verified": bool(
                provenance and provenance.get("verified") is True
            ),
            "released_numeric_metrics_used": (
                False if provenance and provenance.get("verified") is True else None
            ),
            "understand_used": (
                False if provenance and provenance.get("verified") is True else None
            ),
        },
    }
    args.manifest.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.manifest.resolve().write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(args.manifest.resolve()), "canonical_rows": len(canonical_frame),
        "project_requests": len(project_frame), "selection_status_counts": manifest["selection_status_counts"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
