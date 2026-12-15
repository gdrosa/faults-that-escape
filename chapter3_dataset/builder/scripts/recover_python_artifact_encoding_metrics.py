#!/usr/bin/env python3
"""Derive exact Python metric candidates from reversible artifact encoding.

This post-run stage never mutates prepared requests, baseline metric shards, or
the frozen extractor.  It audits only non-exact Python baseline candidates,
reverses one provable RFC-4180 quote-doubling layer, requires exact source
identity plus exact declaration name/scope and a unique exact token/AST match,
then reruns the frozen extractor in memory with the decoded snippet.  Sparse
derived rows and a separate complete overlay are emitted.  The ordinary
candidate selector consumes the overlay, so it still applies its exactly-one
``matched_exact`` rule with no rank/order tie-breaker.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from audit_python_artifact_encoding_recovery import (
    NORMALIZATION_ID,
    SOURCE_CACHE_MAX_ENTRIES,
    SCRIPT as AUDIT_ENGINE,
    audit_candidate,
    expand_paths,
    metric_records,
    request_records,
    request_source_group_key,
    reversible_quote_undouble,
)
from custom_static_metrics import (
    EXPERIMENT,
    SCRIPT as STATIC_ENGINE,
    decode_python_entity,
    extract_record,
    sha256_bytes,
    sha256_file,
    source_material_for_record,
)
from parquet_bigint import coerce_bigint_columns
from validate_static_metric_shards import validate_row as validate_static_row


SCRIPT = Path(__file__).resolve()
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
PAPER_CONTRACT = EXPERIMENT / "config/paper_metric_union.yaml"
SEMANTICS = EXPERIMENT / "config/source_metric_semantics.yaml"
ENGINE_VERSION = "1.1.0"
DEFAULT_ELIGIBLE = {
    "ambiguous_entity", "entity_not_found", "entity_evidence_conflict",
}
# Recovery routes whose decoded snippet is provably not byte-identical to the
# authoritative entity, so the frozen extractor must be rerun with the exact
# audited source slice rather than the decoded snippet itself.
AUTHORITATIVE_SLICE_RECOVERY_MODES = {
    "exact_prefix_of_authoritative_entity",
    "exact_python_ast_docstring_cleandoc",
}


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp.parquet", dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_text)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(
                    dict(row), sort_keys=True, ensure_ascii=False, allow_nan=False,
                ) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {"path": str(path), "rows": len(rows), "sha256": sha256_file(path)}


def prepared_request_ids(paths: Sequence[Path], source_side: str) -> set[str]:
    result: set[str] = set()
    for path in paths:
        frame = pd.read_parquet(
            path, columns=["extraction_request_id", "source_side"],
        ).fillna("")
        if set(frame.source_side.astype(str)) - {source_side}:
            raise ValueError(f"request side mismatch: {path}")
        values = frame.extraction_request_id.astype(str)
        duplicates = set(values) & result
        if values.duplicated().any() or duplicates:
            raise ValueError(
                f"prepared request IDs are not unique; sample={sorted(duplicates)[:5]}"
            )
        result.update(values)
    return result


def validate_baseline_partition_proof(
    path: Path, *, source_side: str, request_paths: Sequence[Path],
    metric_paths: Sequence[Path],
) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if value.get("engine") != "run_static_metric_partitions":
        errors.append("baseline partition engine mismatch")
    if value.get("source_side") != source_side:
        errors.append("baseline partition source side mismatch")
    if value.get("complete") is not True or value.get("full_pass") is not True:
        errors.append("baseline partition run is not a complete full pass")
    if int(value.get("failed_partition_count", -1)) != 0:
        errors.append("baseline partition manifest retains failures")
    if int(value.get("all_partition_count", -1)) != len(request_paths):
        errors.append("baseline partition/request shard cardinality mismatch")
    expected_requests = {
        (Path(str(item.get("input", {}).get("path", ""))).resolve(),
         str(item.get("input", {}).get("sha256", "")))
        for item in value.get("results", [])
    }
    observed_requests = {
        (item.resolve(), sha256_file(item)) for item in request_paths
    }
    if expected_requests != observed_requests:
        errors.append("baseline partition inputs/hashes differ from prepared requests")

    declared_outputs: dict[Path, dict[str, Any]] = {}
    engine_manifests: list[dict[str, Any]] = []
    for result in value.get("results", []):
        output_dir = Path(str(result.get("output_dir", "")))
        for manifest_path in sorted(output_dir.glob("run-*.manifest.json")):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("engine") != "custom_static_metrics":
                errors.append(f"unexpected baseline worker manifest: {manifest_path}")
                continue
            if manifest.get("source_side") != source_side:
                errors.append(f"worker source side mismatch: {manifest_path}")
            implementation = manifest.get("implementation", {})
            if implementation.get(str(STATIC_ENGINE)) != sha256_file(STATIC_ENGINE):
                errors.append(f"frozen extractor hash mismatch: {manifest_path}")
            for item in manifest.get("generated_shards", []):
                output_path = Path(str(item.get("path", ""))).resolve()
                previous = declared_outputs.get(output_path)
                if previous is not None and previous != item:
                    errors.append(f"conflicting worker output declaration: {output_path}")
                declared_outputs[output_path] = item
            engine_manifests.append({
                "path": str(manifest_path.resolve()),
                "sha256": sha256_file(manifest_path),
            })
    observed_output_set = {item.resolve() for item in metric_paths}
    if set(declared_outputs) != observed_output_set:
        missing = sorted(str(item) for item in observed_output_set - set(declared_outputs))
        extra = sorted(str(item) for item in set(declared_outputs) - observed_output_set)
        errors.append(
            f"baseline worker output set mismatch; undeclared={missing[:3]}, absent={extra[:3]}"
        )
    for output_path, item in declared_outputs.items():
        if (
            not output_path.is_file()
            or sha256_file(output_path) != item.get("sha256")
        ):
            errors.append(f"baseline output missing or changed: {output_path}")
    implementations = value.get("implementations", {})
    if implementations.get(str(STATIC_ENGINE)) != sha256_file(STATIC_ENGINE):
        errors.append("partition proof frozen extractor hash mismatch")
    if errors:
        raise ValueError("invalid baseline partition proof: " + "; ".join(errors[:20]))
    return {
        "path": str(path.resolve()), "sha256": sha256_file(path),
        "worker_manifests": engine_manifests,
    }


def exact_recovery_metric(
    audit: Mapping[str, Any], request: Mapping[str, Any], baseline: Mapping[str, Any],
    source_side: str,
) -> dict[str, Any]:
    snippet_column = "fixed_code" if source_side == "fixed" else "faulty_code"
    decoded, status = reversible_quote_undouble(str(request.get(snippet_column) or ""))
    if decoded is None or status != "reversible_quote_undoubling_roundtrip":
        raise AssertionError("accepted audit no longer has reversible normalization")
    derived_request = dict(request)
    if audit.get("recovery_mode") in AUTHORITATIVE_SLICE_RECOVERY_MODES:
        material = source_material_for_record(request, source_side, "python")
        start = int(audit["recovered_entity_start_byte"])
        end = int(audit["recovered_entity_end_byte"])
        if material.scope != "full_file" or not (0 <= start < end <= len(material.raw_bytes)):
            raise AssertionError("recovery entity span is outside exact source")
        # These routes prove one exact authoritative entity from a snippet that is
        # deliberately not byte-identical to it (a long exact prefix, or a body
        # equal up to docstring re-indentation).  The frozen extractor is rerun
        # with that exact source slice so its ordinary strict matcher
        # independently proves the resulting binding; the audit's exact proof
        # still decides acceptance and every identity/span/hash check below
        # still compares the extractor's output against the audited entity.
        derived_request[snippet_column] = decode_python_entity(
            material.raw_bytes[start:end], material.encoding,
        )
    else:
        derived_request[snippet_column] = decoded
    derived = extract_record(derived_request, source_side)
    if derived.get("entity_match_status") != "matched_exact":
        raise AssertionError(
            "strict recovery proof and frozen extractor disagree: "
            + str(derived.get("entity_match_status"))
        )
    expected = {
        "source_input_locator": audit.get("source_input_locator"),
        "source_sha256": audit.get("source_sha256"),
        "matched_entity_qualified_name": audit.get("recovered_entity_qualified_name"),
        "matched_enclosing_class_qualified_name": audit.get(
            "recovered_enclosing_class_qualified_name"
        ) or "",
        "matched_entity_start_line": audit.get("recovered_entity_start_line"),
        "matched_entity_end_line": audit.get("recovered_entity_end_line"),
        "matched_entity_start_byte": audit.get("recovered_entity_start_byte"),
        "matched_entity_end_byte": audit.get("recovered_entity_end_byte"),
    }
    for field, expected_value in expected.items():
        observed = derived.get(field)
        if field == "matched_enclosing_class_qualified_name":
            observed = observed or ""
        if observed != expected_value:
            raise AssertionError(
                f"recovered metric identity mismatch for {field}: "
                f"{observed!r} != {expected_value!r}"
            )
    material = source_material_for_record(request, source_side, "python")
    scope = material.scope
    source_bytes = material.raw_bytes
    start = int(derived["matched_entity_start_byte"])
    end = int(derived["matched_entity_end_byte"])
    if scope != "full_file" or not (0 <= start < end <= len(source_bytes)):
        raise AssertionError("recovered entity span is not within exact full source")
    entity_hash = sha256_bytes(source_bytes[start:end])
    if derived.get("matched_entity_source_sha256") != entity_hash:
        raise AssertionError("frozen extractor entity hash does not match exact source span")
    diagnostics = dict(derived.get("diagnostics") or {})
    diagnostics["artifact_encoding_recovery"] = {
        "normalization_id": NORMALIZATION_ID,
        "normalization_status": status,
        "baseline_entity_match_status": baseline.get("entity_match_status"),
        "baseline_entity_match_evidence": baseline.get("entity_match_evidence"),
        "raw_snippet_sha256": audit.get("raw_snippet_sha256"),
        "decoded_snippet_sha256": audit.get("decoded_snippet_sha256"),
        "strict_recovery_evidence": audit.get("recovery_evidence"),
        "source_identity_bound": True,
        "requested_name_scope_bound": True,
        "unique_exact_entity_bound": True,
        "artifact_snippet_complete_entity": (
            audit.get("recovery_mode") != "exact_prefix_of_authoritative_entity"
        ),
    }
    derived.update({
        "diagnostics": diagnostics,
        "metric_derivation": "python_artifact_encoding_recovery",
        "metric_derivation_engine_version": ENGINE_VERSION,
        "normalization_id": NORMALIZATION_ID,
        "normalization_status": status,
        "baseline_entity_match_status": baseline.get("entity_match_status"),
        "baseline_entity_match_evidence": baseline.get("entity_match_evidence"),
        "raw_snippet_sha256": audit.get("raw_snippet_sha256"),
        "decoded_snippet_sha256": audit.get("decoded_snippet_sha256"),
        "recovery_evidence": audit.get("recovery_evidence"),
        "recovered_entity_source_sha256": entity_hash,
    })
    errors = validate_static_row(derived)
    if errors:
        raise AssertionError(f"derived static row failed validation: {errors}")
    return derived


_WORKER_SOURCE_CACHE: dict[tuple[str, str], tuple[list[Any] | None, str]] = {}


def _audit_one(item: tuple[Mapping[str, Any], Mapping[str, Any], str]) -> dict[str, Any]:
    baseline, request, source_side = item
    return audit_candidate(baseline, request, source_side, _WORKER_SOURCE_CACHE)


def run_audits(
    eligible: Sequence[Mapping[str, Any]], requests: Mapping[str, Mapping[str, Any]],
    source_side: str, workers: int,
) -> list[dict[str, Any]]:
    """Audit every eligible candidate, preserving the caller's exact order.

    ``audit_candidate`` is a pure function of its candidate plus a bounded
    parse memo, so distributing contiguous chunks over processes changes only
    which worker holds which memo.  ``eligible`` is already sorted by source
    group, so contiguous chunks keep the memo hit rate a single process had.
    """
    items = [
        (baseline, requests[str(baseline["extraction_request_id"])], source_side)
        for baseline in eligible
    ]
    if workers <= 1 or len(items) < 2:
        return [_audit_one(item) for item in items]
    # Chunks stay large enough for parse-memo locality, small enough to balance.
    chunk_size = max(1, len(items) // (workers * 8))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_audit_one, items, chunksize=chunk_size))


def select_unique_recovery_audits(
    audits: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Accept one recovered candidate per canonical row or accept none."""
    recovered_by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for audit in audits:
        if audit.get("recovery_status") == "recovered_unique_exact":
            recovered_by_row[str(audit.get("row_id") or "")].append(audit)
    accepted: list[dict[str, Any]] = []
    for records in recovered_by_row.values():
        if len(records) == 1:
            accepted.append(records[0])
        else:
            for record in records:
                record["recovery_status"] = "canonical_duplicate_recovered_exact"
                record["canonical_recovered_exact_candidate_count"] = len(records)
    return accepted


def write_overlay(
    metric_paths: Sequence[Path], replacements: Mapping[tuple[str, str], Mapping[str, Any]],
    output_dir: Path, *, chunk_rows: int, overwrite: bool,
) -> tuple[list[dict[str, Any]], int]:
    existing = list(output_dir.glob("part-*.jsonl")) if output_dir.is_dir() else []
    if existing and not overwrite:
        raise RuntimeError(f"overlay directory is nonempty: {output_dir}")
    if overwrite:
        for path in existing:
            path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    buffer: list[Mapping[str, Any]] = []
    output_index = replaced = 0
    for baseline in metric_records(metric_paths):
        key = (
            str(baseline.get("extraction_request_id") or ""),
            str(baseline.get("source_side") or "faulty"),
        )
        row = replacements.get(key, baseline)
        replaced += int(key in replacements)
        buffer.append(row)
        if len(buffer) >= chunk_rows:
            path = output_dir / f"part-{output_index:06d}.jsonl"
            records.append(atomic_jsonl(path, buffer))
            output_index += 1
            buffer = []
    if buffer:
        path = output_dir / f"part-{output_index:06d}.jsonl"
        records.append(atomic_jsonl(path, buffer))
    return records, replaced


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-shards", nargs="+", required=True)
    parser.add_argument("--metric-shards", nargs="+", required=True)
    parser.add_argument("--baseline-partition-manifest", type=Path, required=True)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--derived-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--overlay-output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--eligible-status", action="append", default=[])
    parser.add_argument("--overlay-chunk-rows", type=int, default=10000)
    parser.add_argument(
        "--audit-workers", type=int, default=1,
        help="Processes used for the pure per-candidate audit (default: 1)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.overlay_chunk_rows < 1:
        parser.error("--overlay-chunk-rows must be positive")
    request_paths = expand_paths(args.request_shards, ".parquet")
    metric_paths = expand_paths(args.metric_shards, ".jsonl")
    metric_paths += [
        path for path in expand_paths(args.metric_shards, ".parquet")
        if path not in metric_paths
    ]
    if not request_paths or not metric_paths:
        parser.error("no request or metric shards matched")
    baseline_proof = validate_baseline_partition_proof(
        args.baseline_partition_manifest.resolve(), source_side=args.source_side,
        request_paths=request_paths, metric_paths=metric_paths,
    )
    request_ids = prepared_request_ids(request_paths, args.source_side)
    eligible_statuses = set(args.eligible_status or sorted(DEFAULT_ELIGIBLE))
    seen: set[tuple[str, str]] = set()
    exact_rows: set[str] = set()
    eligible: list[dict[str, Any]] = []
    baseline_counts: Counter[str] = Counter()
    baseline_hashes = {path: sha256_file(path) for path in metric_paths}
    for row in metric_records(metric_paths):
        key = (
            str(row.get("extraction_request_id") or ""),
            str(row.get("source_side") or "faulty"),
        )
        if key in seen:
            raise ValueError(f"baseline metric output key duplicated: {key}")
        seen.add(key)
        if key[1] != args.source_side:
            raise ValueError("baseline metric output source side mismatch")
        errors = validate_static_row(row)
        if errors:
            raise ValueError(f"baseline metric row invalid for {key}: {errors}")
        language = str(row.get("language") or "").lower()
        status = str(row.get("entity_match_status") or "")
        baseline_counts[f"{language}:{status}"] += 1
        if status == "matched_exact":
            exact_rows.add(str(row.get("row_id") or ""))
        if language == "python" and status in eligible_statuses:
            eligible.append(row)
    output_ids = {key[0] for key in seen}
    if output_ids != request_ids:
        raise ValueError(
            f"baseline/request identity set mismatch: missing={len(request_ids-output_ids)}, "
            f"unexpected={len(output_ids-request_ids)}"
        )

    eligible = [
        row for row in eligible if str(row.get("row_id") or "") not in exact_rows
    ]
    needed = {str(row["extraction_request_id"]) for row in eligible}
    requests = request_records(request_paths, needed)
    if set(requests) != needed:
        raise ValueError(f"eligible outputs lack {len(needed-set(requests))} prepared requests")
    eligible.sort(key=lambda baseline: request_source_group_key(
        requests[str(baseline["extraction_request_id"])], args.source_side,
        str(baseline["extraction_request_id"]),
    ))
    baseline_by_request: dict[str, dict[str, Any]] = {
        str(baseline["extraction_request_id"]): baseline for baseline in eligible
    }
    audits = run_audits(eligible, requests, args.source_side, args.audit_workers)
    accepted_audits = select_unique_recovery_audits(audits)
    derived_rows: list[dict[str, Any]] = []
    for audit in accepted_audits:
        request_id = str(audit["parent_extraction_request_id"])
        derived_rows.append(exact_recovery_metric(
            audit, requests[request_id], baseline_by_request[request_id],
            args.source_side,
        ))
    replacement_map = {
        (str(row["extraction_request_id"]), args.source_side): row
        for row in derived_rows
    }
    if len(replacement_map) != len(derived_rows):
        raise AssertionError("derived recovery output keys are not unique")
    if set(str(row["row_id"]) for row in derived_rows) & exact_rows:
        raise AssertionError("recovery attempted to replace a row with an existing exact candidate")

    derived_frame = pd.DataFrame(derived_rows)
    if derived_frame.empty:
        derived_frame = pd.DataFrame(columns=[
            "row_id", "extraction_request_id", "source_side", "language",
            "entity_match_status", "metric_derivation", "normalization_id",
        ])
    bigint_coercions = {
        "derived_candidates": coerce_bigint_columns(derived_frame),
    }
    atomic_parquet(args.derived_output.resolve(), derived_frame)
    audit_frame = pd.DataFrame(audits)
    if audit_frame.empty:
        audit_frame = pd.DataFrame(columns=[
            "row_id", "source_side", "parent_extraction_request_id",
            "recovery_status", "normalization_id",
        ])
    bigint_coercions["audit"] = coerce_bigint_columns(audit_frame)
    atomic_parquet(args.audit_output.resolve(), audit_frame)
    overlay_records, replaced = write_overlay(
        metric_paths, replacement_map, args.overlay_output_dir.resolve(),
        chunk_rows=args.overlay_chunk_rows, overwrite=args.overwrite,
    )
    if replaced != len(derived_rows) or sum(item["rows"] for item in overlay_records) != len(seen):
        raise AssertionError("overlay replacement/cardinality invariant failed")
    changed_baselines = [
        str(path) for path, digest in baseline_hashes.items()
        if sha256_file(path) != digest
    ]
    if changed_baselines:
        raise AssertionError(f"baseline metric files changed: {changed_baselines[:5]}")

    recovery_counts = Counter(str(item.get("recovery_status") or "") for item in audits)
    manifest = {
        "schema_version": 1,
        "engine": "recover_python_artifact_encoding_metrics",
        "engine_version": ENGINE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": True,
        "source_side": args.source_side,
        "normalization_id": NORMALIZATION_ID,
        "eligible_baseline_statuses": sorted(eligible_statuses),
        "baseline_metric_rows": len(seen),
        "baseline_exact_canonical_rows": len(exact_rows),
        "eligible_python_candidate_rows_without_other_exact": len(eligible),
        "derived_unique_exact_candidate_rows": len(derived_rows),
        "derived_unique_exact_canonical_rows": len({str(row["row_id"]) for row in derived_rows}),
        "post_overlay_exact_canonical_rows": len(
            exact_rows | {str(row["row_id"]) for row in derived_rows}
        ),
        "recovery_status_counts": dict(sorted(recovery_counts.items())),
        # NPATH is arbitrary precision by contract and exceeds int64; the derived
        # Parquet views hold float64 while the exact integers stay in the
        # hash-frozen JSONL baseline shards.
        "parquet_bigint_float64_coercions": bigint_coercions,
        "audit_workers": args.audit_workers,
        "source_candidate_cache_max_entries": SOURCE_CACHE_MAX_ENTRIES,
        "baseline_status_counts": dict(sorted(baseline_counts.items())),
        "overlay_metric_rows": sum(item["rows"] for item in overlay_records),
        "overlay_replaced_rows": replaced,
        "selection_contract": (
            "Run select_metric_candidates.py against overlay_output only. The "
            "selector's unchanged exactly-one matched_exact policy remains authoritative."
        ),
        "policy": (
            "Python only; no row with any baseline matched_exact candidate is eligible. "
            "Reverse one CSV quote-doubling layer only with a byte-identical redoubling "
            "proof. Require unchanged full-source locator+SHA256, exact case-sensitive "
            "requested name and optional exact namespace/class suffix reconciliation, and "
            "one exact token/body or AST entity, or one sufficiently long exact authoritative-"
            "entity prefix, in the source. Prefix recovery reruns the strict extractor against "
            "the exact hash-bound authoritative source slice. If multiple path candidates "
            "recover, accept none. Never use rank, order, proximity, or fuzzy similarity."
        ),
        "inputs": {
            "baseline_partition_manifest": baseline_proof,
            "request_shards": [
                {"path": str(path), "sha256": sha256_file(path)}
                for path in request_paths
            ],
            "baseline_metric_shards": [
                {"path": str(path), "sha256": baseline_hashes[path]}
                for path in metric_paths
            ],
        },
        "outputs": {
            "derived_candidates": {
                "path": str(args.derived_output.resolve()),
                "sha256": sha256_file(args.derived_output.resolve()),
                "rows": len(derived_rows),
            },
            "audit": {
                "path": str(args.audit_output.resolve()),
                "sha256": sha256_file(args.audit_output.resolve()),
                "rows": len(audits),
            },
            "overlay_metric_shards": overlay_records,
        },
        "implementation": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(AUDIT_ENGINE): sha256_file(AUDIT_ENGINE),
            str(STATIC_ENGINE): sha256_file(STATIC_ENGINE),
        },
        "contracts": {
            str(CONTRACT): sha256_file(CONTRACT),
            str(PAPER_CONTRACT): sha256_file(PAPER_CONTRACT),
            str(SEMANTICS): sha256_file(SEMANTICS),
        },
        "invariants": {
            "baseline_metric_files_unchanged": True,
            "overlay_key_set_equals_baseline_key_set": True,
            "overlay_row_count_equals_baseline_row_count": True,
            "derived_outputs_are_python_only": all(
                row.get("language") == "python" for row in derived_rows
            ),
            "derived_rows_had_no_other_baseline_exact_candidate": True,
            "at_most_one_derived_exact_candidate_per_canonical_row": (
                len({str(row["row_id"]) for row in derived_rows}) == len(derived_rows)
            ),
            "source_locator_and_sha256_bound": True,
            "exact_name_scope_and_unique_entity_bound": True,
            "candidate_rank_or_order_used": False,
            "java_cpp_recovery_attempted": False,
        },
    }
    atomic_json(args.manifest.resolve(), manifest)
    print(json.dumps({
        "manifest": str(args.manifest.resolve()),
        "complete": True,
        "baseline_metric_rows": len(seen),
        "eligible_python_candidate_rows": len(eligible),
        "derived_unique_exact_candidate_rows": len(derived_rows),
        "recovery_status_counts": dict(sorted(recovery_counts.items())),
        "overlay_metric_rows": manifest["overlay_metric_rows"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
