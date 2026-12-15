#!/usr/bin/env python3
"""Consolidate project-index shards with a strict completeness manifest."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from custom_static_metrics import EXPERIMENT, sha256_file
from project_source_index import (
    ENGINE_VERSION, PROJECT_METRICS, run_signature,
    validate_source_coverage_manifest, validate_temporal_index_manifest,
    validate_canonical_project_requests,
)
from canonical_source_binding import ELIGIBLE_STATUS
from project_source_coverage import validate_partition_contract
from validate_project_metric_shards import validate_row
from repository_access_lock import hold_project_pipeline_guards


SCRIPT = Path(__file__).resolve()
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"


def paths_from(values: Sequence[str]) -> list[Path]:
    result: set[Path] = set()
    for value in values:
        path = Path(value)
        if path.is_dir():
            result.update(path.glob("part-*.jsonl"))
            result.update(path.glob("part-*.parquet"))
        else:
            result.update(Path(item) for item in glob.glob(value))
    return sorted(path.resolve() for path in result)


def read_outputs(paths: Sequence[Path]) -> list[tuple[Path, dict[str, Any]]]:
    rows: list[tuple[Path, dict[str, Any]]] = []
    for path in paths:
        if path.suffix == ".parquet":
            rows.extend(
                (path, row) for row in pd.read_parquet(path).to_dict(orient="records")
            )
            continue
        with path.open("r", encoding="utf-8") as handle:
            rows.extend((path, json.loads(line)) for line in handle if line.strip())
    return rows


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def strict_partition_signatures(
    *, requests: Path, request_dir: Path, partition_manifest: Path,
    repository_status: Path, source_side: str, source_coverage_manifest: Path,
    temporal_index_manifest: Path, targeted_max_query_matches: int,
    targeted_max_iterations: int,
) -> tuple[dict[tuple[int, int], str], dict[str, Any]]:
    """Recompute the current worker signature for every frozen partition."""
    validation = validate_partition_contract(
        canonical_requests=requests, partition_manifest=partition_manifest,
        request_dir=request_dir, source_side=source_side,
    )
    if validation.get("valid") is not True:
        raise ValueError(
            "invalid project request partitions: "
            + "; ".join(validation.get("errors", [])[:20])
        )
    manifest = json.loads(partition_manifest.read_text(encoding="utf-8"))
    signatures: dict[tuple[int, int], str] = {}
    total = int(manifest.get("shard_count", -1))
    for item in manifest.get("shards", []):
        shard = int(item.get("shard", -1))
        path = Path(str(item.get("path", ""))).resolve()
        signature = run_signature(
            path, repository_status, source_side, False, "targeted",
            targeted_max_query_matches, targeted_max_iterations, True,
            source_coverage_manifest, temporal_index_manifest,
        )
        signatures[(shard, total)] = canonical_digest(signature)
    if len(signatures) != total or sorted(key[0] for key in signatures) != list(range(total)):
        raise ValueError("partition manifest does not define every worker signature")
    return signatures, validation


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp.parquet", dir=path.parent)
    os.close(fd)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--project-shards", nargs="+", required=True)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--require-complete-source-coverage", action="store_true")
    parser.add_argument("--source-coverage-manifest", type=Path)
    parser.add_argument("--require-temporal-index", action="store_true")
    parser.add_argument("--temporal-index-manifest", type=Path)
    parser.add_argument("--request-dir", type=Path)
    parser.add_argument("--partition-manifest", type=Path)
    parser.add_argument("--targeted-max-query-matches", type=int, default=5000)
    parser.add_argument("--targeted-max-iterations", type=int, default=8)
    parser.add_argument(
        "--repository-status", type=Path,
        default=EXPERIMENT / "data/interim/repository_materialization_status.parquet",
    )
    args = parser.parse_args(argv)
    if args.targeted_max_query_matches < 1 or args.targeted_max_iterations < 1:
        parser.error("targeted query limits must be positive")
    coverage_manifest_path: Path | None = None
    temporal_manifest_path: Path | None = None
    if args.require_complete_source_coverage:
        if args.source_coverage_manifest is None or not args.source_coverage_manifest.is_file():
            parser.error(
                "--require-complete-source-coverage requires --source-coverage-manifest"
            )
        coverage_manifest_path = args.source_coverage_manifest.resolve()
        validate_source_coverage_manifest(
            coverage_manifest_path, input_path=args.requests.resolve(),
            repository_status=args.repository_status.resolve(), source_side=args.source_side,
        )
    if args.require_temporal_index:
        if coverage_manifest_path is None:
            parser.error("--require-temporal-index requires complete source coverage")
        if args.temporal_index_manifest is None or not args.temporal_index_manifest.is_file():
            parser.error("--require-temporal-index requires --temporal-index-manifest")
        temporal_manifest_path = args.temporal_index_manifest.resolve()
        validate_temporal_index_manifest(
            temporal_manifest_path, input_path=args.requests.resolve(),
            source_coverage_manifest=coverage_manifest_path,
            source_side=args.source_side,
        )
    strict_signatures: dict[tuple[int, int], str] = {}
    partition_validation: dict[str, Any] | None = None
    if args.require_temporal_index:
        if args.request_dir is None or args.partition_manifest is None:
            parser.error(
                "strict temporal consolidation requires --request-dir and "
                "--partition-manifest"
            )
        assert coverage_manifest_path is not None
        assert temporal_manifest_path is not None
        strict_signatures, partition_validation = strict_partition_signatures(
            requests=args.requests.resolve(), request_dir=args.request_dir.resolve(),
            partition_manifest=args.partition_manifest.resolve(),
            repository_status=args.repository_status.resolve(),
            source_side=args.source_side,
            source_coverage_manifest=coverage_manifest_path,
            temporal_index_manifest=temporal_manifest_path,
            targeted_max_query_matches=args.targeted_max_query_matches,
            targeted_max_iterations=args.targeted_max_iterations,
        )
    requests = pd.read_parquet(args.requests).fillna("")
    required_request = {"row_id", "source_side", "extraction_request_id"}
    missing_columns = sorted(required_request - set(requests.columns))
    if missing_columns:
        raise ValueError(f"project request table lacks columns: {missing_columns}")
    if set(requests.source_side.unique()) - {args.source_side}:
        raise ValueError("project request source side mismatch")
    if requests.duplicated(["row_id", "source_side"]).any():
        raise ValueError("project requests duplicate row_id/source_side")
    if requests.duplicated(["extraction_request_id", "source_side"]).any():
        raise ValueError("project requests duplicate extraction_request_id/source_side")
    if args.require_temporal_index:
        request_binding_errors = validate_canonical_project_requests(
            requests.to_dict(orient="records"), source_side=args.source_side,
        )
        if request_binding_errors:
            raise ValueError(
                "canonical project request bindings invalid: "
                + json.dumps(request_binding_errors[:10], sort_keys=True)
            )
    request_by_id = {
        str(row["extraction_request_id"]): row
        for row in requests.to_dict(orient="records")
    }
    paths = paths_from(args.project_shards)
    if not paths and len(requests):
        parser.error("no project output shards matched")
    outputs = read_outputs(paths)
    request_ids = set(map(str, requests.extraction_request_id))
    seen: set[tuple[str, str]] = set()
    duplicates = 0
    validation_errors: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    coverage_incomplete_output_rows = 0
    temporal_incomplete_output_rows = 0
    signature_errors = 0
    output_partition_pattern = re.compile(r"shard-(\d+)-of-(\d+)$")
    for output_path, row in outputs:
        request_id = str(row.get("extraction_request_id") or "")
        side = str(row.get("source_side") or "faulty")
        key = (request_id, side)
        if key in seen:
            duplicates += 1
        seen.add(key)
        if request_id not in request_ids or side != args.source_side:
            validation_errors.append({"request_id": request_id, "error": "output_not_in_request_table_or_wrong_side"})
            continue
        errors = validate_row(row)
        if errors:
            validation_errors.extend({"request_id": request_id, "error": error} for error in errors)
        status_counts.update(map(str, row.get("project_metric_status_map", {}).values()))
        request = request_by_id.get(request_id, {})
        canonical_columns = [
            "canonical_source_binding_sha256",
            "canonical_source_selected_extraction_request_id",
            "canonical_project_eligibility_status",
            "canonical_source_requested_path",
            "canonical_source_requested_revision",
            "canonical_source_retrieved_resolved_path",
            "canonical_source_retrieved_resolved_revision",
            "canonical_source_retrieved_blob_oid",
            "canonical_source_sha256", "canonical_source_size_bytes",
            "canonical_matched_entity_start_line", "canonical_matched_entity_end_line",
            "canonical_matched_entity_start_byte", "canonical_matched_entity_end_byte",
            "canonical_matched_entity_source_sha256",
        ]
        for column in canonical_columns:
            expected = request.get(column)
            observed = row.get(column)
            if pd.isna(expected):
                expected = None
            if pd.isna(observed):
                observed = None
            if observed != expected:
                validation_errors.append({
                    "request_id": request_id,
                    "error": f"project output {column} differs from canonical request",
                })
        eligible = request.get("canonical_project_eligibility_status") == ELIGIBLE_STATUS
        if args.require_complete_source_coverage and eligible:
            diagnostics = row.get("project_index_diagnostics", {})
            if not isinstance(diagnostics, dict) or diagnostics.get(
                "source_coverage_complete"
            ) is not True:
                coverage_incomplete_output_rows += 1
        if args.require_temporal_index and eligible:
            diagnostics = row.get("project_index_diagnostics", {})
            if not isinstance(diagnostics, dict) or diagnostics.get(
                "temporal_index_valid"
            ) is not True:
                temporal_incomplete_output_rows += 1
            match = output_partition_pattern.fullmatch(output_path.parent.name)
            expected_signature = (
                strict_signatures.get((int(match.group(1)), int(match.group(2))))
                if match else None
            )
            if (
                expected_signature is None
                or str(row.get("project_run_signature_sha256") or "")
                != expected_signature
                or str(row.get("project_index_engine_version") or "") != ENGINE_VERSION
            ):
                signature_errors += 1
                validation_errors.append({
                    "request_id": request_id,
                    "error": "project worker signature/current engine mismatch",
                    "part": str(output_path),
                })
        elif args.require_temporal_index:
            # Terminal rows still originate from a signed worker/partition;
            # they merely require no repository temporal snapshot.
            match = output_partition_pattern.fullmatch(output_path.parent.name)
            expected_signature = (
                strict_signatures.get((int(match.group(1)), int(match.group(2))))
                if match else None
            )
            if (
                expected_signature is None
                or str(row.get("project_run_signature_sha256") or "")
                != expected_signature
                or str(row.get("project_index_engine_version") or "") != ENGINE_VERSION
            ):
                signature_errors += 1
                validation_errors.append({
                    "request_id": request_id,
                    "error": "terminal project worker signature/current engine mismatch",
                    "part": str(output_path),
                })
        kept.append(dict(row))
    output_ids = {str(row.get("extraction_request_id") or "") for row in kept}
    missing_ids = sorted(request_ids - output_ids)
    unexpected_ids = sorted(output_ids - request_ids)
    frame = pd.DataFrame(kept)
    row_side_duplicates = int(frame.duplicated(["row_id", "source_side"]).sum()) if not frame.empty else 0
    complete = (
        not missing_ids and not unexpected_ids and duplicates == 0
        and row_side_duplicates == 0 and not validation_errors
        and len(kept) == len(requests)
        and coverage_incomplete_output_rows == 0
        and temporal_incomplete_output_rows == 0
    )
    # Write even incomplete output for audit, but the manifest prevents it from
    # being accepted by the final assembler.
    atomic_parquet(frame, args.output.resolve())
    manifest = {
        "schema_version": 2, "engine": "consolidate_project_metrics",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_side": args.source_side, "complete": complete,
        "request_rows": len(requests), "output_rows": len(kept),
        "unique_row_side_count": (
            int(frame.drop_duplicates(["row_id", "source_side"]).shape[0]) if not frame.empty else 0
        ),
        "missing_request_rows": len(missing_ids),
        "unexpected_output_rows": len(unexpected_ids),
        "duplicate_extraction_request_side_count": duplicates,
        "duplicate_row_side_count": row_side_duplicates,
        "validation_error_count": len(validation_errors),
        "complete_source_coverage_required": bool(args.require_complete_source_coverage),
        "source_coverage_incomplete_output_rows": coverage_incomplete_output_rows,
        "complete_temporal_index_required": bool(args.require_temporal_index),
        "temporal_index_incomplete_output_rows": temporal_incomplete_output_rows,
        "worker_signature_error_rows": signature_errors,
        "strict_worker_signature_required": bool(args.require_temporal_index),
        "validation_errors_sample": validation_errors[:100],
        "missing_extraction_request_ids_sample": missing_ids[:100],
        "unexpected_extraction_request_ids_sample": unexpected_ids[:100],
        "status_counts": dict(sorted(status_counts.items())),
        "project_metric_status_keys": sorted(PROJECT_METRICS),
        "canonical_terminal_request_rows": int(
            requests.canonical_project_eligibility_status.ne(ELIGIBLE_STATUS).sum()
            if "canonical_project_eligibility_status" in requests else 0
        ),
        "inputs": {
            "requests": {"path": str(args.requests.resolve()), "sha256": sha256_file(args.requests.resolve())},
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
            "partition_manifest": (
                {"path": str(args.partition_manifest.resolve()),
                 "sha256": sha256_file(args.partition_manifest.resolve())}
                if args.partition_manifest else None
            ),
        },
        "partition_validation": partition_validation,
        "worker_signature_proof": {
            "engine_version": ENGINE_VERSION,
            "expected_partition_signature_count": len(strict_signatures),
            "row_signature_error_count": signature_errors,
            "algorithm": "current run_signature recomputed from frozen request shard and strict proofs",
        },
        "output": {"path": str(args.output.resolve()), "sha256": sha256_file(args.output.resolve())},
        "source_coverage_manifest": (
            {"path": str(coverage_manifest_path), "sha256": sha256_file(coverage_manifest_path)}
            if coverage_manifest_path else None
        ),
        "temporal_index_manifest": (
            {"path": str(temporal_manifest_path), "sha256": sha256_file(temporal_manifest_path)}
            if temporal_manifest_path else None
        ),
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "implementation": {"path": str(SCRIPT), "sha256": sha256_file(SCRIPT)},
        "project_engine": {
            "path": str(Path(__file__).with_name("project_source_index.py")),
            "sha256": sha256_file(Path(__file__).with_name("project_source_index.py")),
            "engine_version": ENGINE_VERSION,
        },
        "validator": {
            "path": str(Path(__file__).with_name("validate_project_metric_shards.py")),
            "sha256": sha256_file(Path(__file__).with_name("validate_project_metric_shards.py")),
        },
        "invariants": {
            "output_rows_bind_exact_canonical_request_identity": not validation_errors,
            "eligible_rows_require_complete_source_and_temporal_proofs": True,
            "terminal_rows_are_explicit_nulls_with_signed_worker_identity": True,
        },
    }
    args.manifest.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.manifest.resolve().write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(args.manifest.resolve()), "complete": complete,
        "request_rows": len(requests), "output_rows": len(kept),
        "missing_request_rows": len(missing_ids), "validation_errors": len(validation_errors),
    }, indent=2, sort_keys=True))
    return 0 if complete else 1


if __name__ == "__main__":
    with hold_project_pipeline_guards("--require-temporal-index" in os.sys.argv):
        raise SystemExit(main())
