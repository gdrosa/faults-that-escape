#!/usr/bin/env python3
"""Fail-closed validation and atomic publication of process-metric shards."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from process_metrics import (
    DEFAULT_LEDGER,
    DEFAULT_METRIC_CONTRACT,
    DEFAULT_SEMANTICS,
    ENTITY_LINEAGE_POLICY,
    EXTRACTOR_ID,
    EXTRACTOR_VERSION,
    FILE_RENAME_POLICY,
    HISTORY_SCOPE_POLICY,
    MERGE_POLICY,
    PROCESS_METRICS,
    SCRIPT as ENGINE,
    SOURCE_BYTES_POLICY,
    TMS_POLICY,
    canonical_json,
    checkpoint_group_id,
    load_entity_map,
    path_group_id,
    sha256_file,
)


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_SHARDS = EXPERIMENT / "data/interim/process_metrics"
DEFAULT_ENTITY_MAP = EXPERIMENT / "data/processed/canonical_source_metrics_faulty.parquet"
DEFAULT_ENTITY_MANIFEST = EXPERIMENT / "manifests/canonical_source_metrics_faulty.json"
DEFAULT_PREFLIGHT = EXPERIMENT / "results/coverage/final_dataset_assembly_preflight.json"
DEFAULT_OUTPUT = EXPERIMENT / "data/processed/canonical_process_metrics.parquet"
DEFAULT_MANIFEST = EXPERIMENT / "manifests/canonical_process_metrics.json"
EXPECTED_ROWS = 289_839
SHARD_RE = re.compile(r"shard-(\d{5})-of-(\d{5})\.parquet$")
SUCCESS_STATUSES = {
    "ok", "ok_statement_metric_unavailable", "ok_author_metrics_unavailable",
}
INTEGRITY_FAILURE_STATUSES = {
    "extractor_exception", "entity_map_validation_failed", "history_blob_fetch_failed",
}
COUNT_METRICS = {
    "process_fix_commits", "process_total_modified_statements", "process_total_commits",
    "process_commits_count", "process_total_commit_churn", "process_commit_churn_added",
    "process_commit_churn_deleted", "process_change_pattern_count",
    "process_method_churn_added", "process_method_churn_deleted",
    "process_total_method_churn", "process_distinct_authors",
    "process_distinct_commit_names", "process_total_codechurn",
    "process_max_codechurn", "process_max_commit_loc_changes",
    "process_max_method_loc_changes",
}


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def stable_id_hash(values: Iterable[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(values)) + "\n").encode("utf-8")).hexdigest()


def path_matches(value: Any, expected: Path) -> bool:
    if not value:
        return False
    path = Path(str(value))
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([EXPERIMENT / path, EXPERIMENT.parent.parent.parent / path])
    return any(candidate.resolve() == expected.resolve() for candidate in candidates)


def iter_mappings(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from iter_mappings(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_mappings(child)


def artifact_descriptor(manifest: Mapping[str, Any], target: Path) -> Mapping[str, Any] | None:
    for item in iter_mappings(manifest):
        if path_matches(item.get("path"), target):
            return item
        for key in ("output_parquet", "output", "artifact"):
            if path_matches(item.get(key), target):
                return item
    return None


def validate_entity_map(path: Path, manifest_path: Path, expected_ids: set[str]) -> dict[str, Any]:
    if not path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("canonical faulty entity map and its manifest are required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise RuntimeError("canonical faulty entity-map manifest is not complete")
    descriptor = artifact_descriptor(manifest, path)
    if descriptor is None:
        raise RuntimeError("entity-map manifest does not identify the canonical Parquet")
    observed_hash = sha256_file(path)
    declared_hash = clean(
        descriptor.get("sha256") or descriptor.get("output_parquet_sha256")
        or descriptor.get("output_sha256")
    )
    if declared_hash != observed_hash:
        raise RuntimeError("canonical faulty entity-map hash differs from its manifest")
    frame = pd.read_parquet(path, columns=["row_id", "source_side", "selection_status"])
    frame = frame[frame.source_side.astype(str) == "faulty"]
    ids = frame.row_id.astype(str)
    if ids.duplicated().any() or set(ids) != expected_ids:
        raise RuntimeError("canonical faulty entity map is not a one-to-one dense ledger join")
    if descriptor.get("rows") is not None and int(descriptor["rows"]) != len(frame):
        raise RuntimeError("entity-map manifest row count differs from canonical Parquet")
    selected_entities, loaded_hash = load_entity_map(path)
    if loaded_hash != observed_hash:
        raise RuntimeError("entity-map structural validator observed a different hash")
    selected_count = int(
        (frame.selection_status.astype(str) == "selected_unique_exact").sum()
    )
    if len(selected_entities) != selected_count:
        raise RuntimeError("entity-map selected rows failed exact structural validation")
    return {
        "path": str(path), "sha256": observed_hash, "rows": len(frame),
        "manifest_path": str(manifest_path), "manifest_sha256": sha256_file(manifest_path),
        "selected_unique_exact_rows": selected_count,
        "selected_rows_structurally_validated": True,
    }


def required_process_columns(preflight_path: Path) -> set[str]:
    value = json.loads(preflight_path.read_text(encoding="utf-8"))
    matches = [
        item for item in value.get("blocked_artifacts", []) if item.get("role") == "process"
    ]
    if len(matches) != 1:
        raise RuntimeError("assembly preflight does not contain one frozen process schema")
    columns = set(map(str, matches[0].get("required_columns", [])))
    if set(PROCESS_METRICS) - columns or "row_id" not in columns:
        raise RuntimeError("frozen process schema does not contain the 25-metric contract")
    return columns


def discover_shards(directory: Path, count: int) -> list[tuple[int, Path, Path]]:
    found: dict[int, tuple[Path, Path]] = {}
    for path in sorted(directory.glob("shard-*-of-*.parquet")):
        match = SHARD_RE.fullmatch(path.name)
        if not match or int(match.group(2)) != count:
            continue
        index = int(match.group(1))
        manifest = path.with_name(path.stem + ".manifest.json")
        if index in found:
            raise RuntimeError(f"duplicate process shard index {index}")
        found[index] = (path.resolve(), manifest.resolve())
    if sorted(found) != list(range(count)):
        missing = sorted(set(range(count)) - set(found))
        raise RuntimeError(f"process shard set is incomplete; missing={missing}")
    return [(index, *found[index]) for index in range(count)]


def parse_status_map(value: Any, row_id: str) -> dict[str, str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"row {row_id}: invalid process_metric_status_map JSON") from exc
    if not isinstance(value, Mapping) or set(value) != set(PROCESS_METRICS):
        raise RuntimeError(f"row {row_id}: process metric status keys differ from the 25-metric union")
    result = {str(key): clean(status) for key, status in value.items()}
    if any(not status for status in result.values()):
        raise RuntimeError(f"row {row_id}: empty process metric status")
    return result


def is_null(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def close(left: Any, right: Any) -> bool:
    return math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-10)


def validate_metric_row(row: Mapping[str, Any], entity_hash: str) -> tuple[str, Counter[str]]:
    row_id = clean(row.get("row_id"))
    status = clean(row.get("process_status"))
    statuses = parse_status_map(row.get("process_metric_status_map"), row_id)
    if clean(row.get("process_entity_map_sha256")) != entity_hash:
        raise RuntimeError(f"row {row_id}: entity-map provenance hash differs")
    if clean(row.get("process_history_mode")) != "path-replay":
        raise RuntimeError(f"row {row_id}: production history mode is not path-replay")
    if clean(row.get("process_extractor_id")) != EXTRACTOR_ID:
        raise RuntimeError(f"row {row_id}: extractor id differs")
    if clean(row.get("process_extractor_version")) != EXTRACTOR_VERSION:
        raise RuntimeError(f"row {row_id}: extractor version differs")
    if clean(row.get("process_extractor_script_sha256")) != sha256_file(ENGINE):
        raise RuntimeError(f"row {row_id}: extractor script provenance differs")
    if clean(row.get("process_metric_contract_sha256")) != sha256_file(
        DEFAULT_METRIC_CONTRACT
    ):
        raise RuntimeError(f"row {row_id}: metric-contract provenance differs")
    if not re.fullmatch(
        r"[0-9a-f]{32}", clean(row.get("process_checkpoint_group_id"))
    ):
        raise RuntimeError(f"row {row_id}: checkpoint transaction binding is invalid")
    if clean(row.get("process_semantics_sha256")) != sha256_file(DEFAULT_SEMANTICS):
        raise RuntimeError(f"row {row_id}: semantics provenance differs")
    frozen_provenance = {
        "process_history_scope_policy": HISTORY_SCOPE_POLICY,
        "process_merge_policy": MERGE_POLICY,
        "process_entity_lineage_policy": ENTITY_LINEAGE_POLICY,
        "process_file_rename_policy": FILE_RENAME_POLICY,
        "process_source_bytes_policy": SOURCE_BYTES_POLICY,
        "process_tms_policy": TMS_POLICY,
        "process_bug_classifier_version": "bug-message-v1",
    }
    for field, expected in frozen_provenance.items():
        if clean(row.get(field)) != expected:
            raise RuntimeError(f"row {row_id}: {field} provenance differs")
    if status in INTEGRITY_FAILURE_STATUSES:
        raise RuntimeError(f"row {row_id}: retryable/integrity process status {status}")
    if not status:
        raise RuntimeError(f"row {row_id}: empty process status")
    for metric in PROCESS_METRICS:
        value, metric_status = row.get(metric), statuses[metric]
        if is_null(value):
            if metric_status == "ok":
                raise RuntimeError(f"row {row_id}: {metric} is null with ok status")
        else:
            if metric_status != "ok":
                raise RuntimeError(f"row {row_id}: {metric} has a value with {metric_status} status")
            if isinstance(value, (int, float)) and not math.isfinite(float(value)):
                raise RuntimeError(f"row {row_id}: {metric} is non-finite")
            if metric in COUNT_METRICS and float(value) < 0:
                raise RuntimeError(f"row {row_id}: {metric} is negative")
    released_acca = row.get("process_avg_code_churn_per_author_released")
    released_acca_status = clean(
        row.get("process_avg_code_churn_per_author_released_status")
    )
    if not released_acca_status:
        raise RuntimeError(f"row {row_id}: released ACCA sensitivity status is empty")
    if status in SUCCESS_STATUSES:
        if not clean(row.get("process_observation_commit")):
            raise RuntimeError(f"row {row_id}: successful process row lacks observation commit")
        if not clean(row.get("process_entity_match_method")):
            raise RuntimeError(f"row {row_id}: successful process row lacks entity match evidence")
        required = [metric for metric in PROCESS_METRICS if statuses[metric] == "ok"]
        if any(is_null(row.get(metric)) for metric in required):
            raise RuntimeError(f"row {row_id}: successful row has missing authoritative metrics")
        if not 0 <= float(row["process_bug_density"]) <= 1:
            raise RuntimeError(f"row {row_id}: bug density is outside [0,1]")
        equalities = (
            ("process_total_commits", "process_commits_count"),
            ("process_total_commits", "process_distinct_commit_names"),
            ("process_total_codechurn", "process_total_method_churn"),
            ("process_avg_codechurn", "process_avg_method_loc_changes"),
            ("process_max_codechurn", "process_max_method_loc_changes"),
        )
        if any(not close(row[left], row[right]) for left, right in equalities):
            raise RuntimeError(f"row {row_id}: compatibility alias invariant failed")
        if not close(
            row["process_total_method_churn"],
            row["process_method_churn_added"] + row["process_method_churn_deleted"],
        ):
            raise RuntimeError(f"row {row_id}: method churn sum invariant failed")
        if not close(
            row["process_total_commit_churn"],
            row["process_commit_churn_added"] + row["process_commit_churn_deleted"],
        ):
            raise RuntimeError(f"row {row_id}: commit churn sum invariant failed")
        if is_null(released_acca) or released_acca_status != "ok":
            raise RuntimeError(f"row {row_id}: successful row lacks released ACCA sensitivity")
        if not close(
            released_acca,
            row["process_total_commit_churn"] / row["process_total_commits"],
        ):
            raise RuntimeError(f"row {row_id}: released ACCA sensitivity formula differs")
    elif any(not is_null(row.get(metric)) for metric in PROCESS_METRICS):
        raise RuntimeError(f"row {row_id}: failed process row contains partial metric values")
    elif not is_null(released_acca):
        raise RuntimeError(f"row {row_id}: failed process row contains released ACCA sensitivity")
    return status, Counter(statuses.values())


def validate_shard_manifest(
    index: int, parquet: Path, manifest_path: Path, *, shard_count: int,
    ledger_hash: str, entity_hash: str, required_columns: set[str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing shard manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "complete": True, "extractor_id": EXTRACTOR_ID,
        "extractor_version": EXTRACTOR_VERSION, "history_mode": "path-replay",
        "shard_index": index, "shard_count": shard_count,
        "ledger_sha256": ledger_hash, "entity_map_sha256": entity_hash,
        "script_sha256": sha256_file(ENGINE),
        "semantics_sha256": sha256_file(DEFAULT_SEMANTICS),
        "metric_contract_sha256": sha256_file(DEFAULT_METRIC_CONTRACT),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"shard {index}: manifest {key} differs: {manifest.get(key)!r}")
    invariants = manifest.get("invariants", {})
    if invariants.get("understand_used") is not False:
        raise RuntimeError(f"shard {index}: Understand exclusion is not attested")
    if invariants.get("released_numeric_metrics_used") is not False:
        raise RuntimeError(f"shard {index}: released-number exclusion is not attested")
    if sha256_file(parquet) != clean(manifest.get("output_parquet_sha256")):
        raise RuntimeError(f"shard {index}: Parquet hash differs from manifest")
    frame = pd.read_parquet(parquet)
    if len(frame) != int(manifest.get("rows", -1)):
        raise RuntimeError(f"shard {index}: Parquet row count differs from manifest")
    missing = required_columns - set(frame.columns)
    if missing:
        raise RuntimeError(f"shard {index}: missing frozen columns {sorted(missing)}")
    if frame.row_id.astype(str).duplicated().any():
        raise RuntimeError(f"shard {index}: duplicate row IDs")
    ids = set(frame.row_id.astype(str))
    if manifest.get("selected_row_ids_sha256") != stable_id_hash(ids):
        raise RuntimeError(f"shard {index}: selected row-ID fingerprint differs")
    return manifest, frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--entity-map", type=Path, default=DEFAULT_ENTITY_MAP)
    parser.add_argument("--entity-map-manifest", type=Path, default=DEFAULT_ENTITY_MANIFEST)
    parser.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARDS)
    parser.add_argument("--shard-count", type=int, default=64)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.shard_count < 1 or args.expected_rows < 1:
        raise SystemExit("shard count and expected rows must be positive")
    ledger = args.ledger.resolve()
    ledger_frame = pd.read_parquet(
        ledger,
        columns=["row_id", "included_in_extractable_universe", "repo_slug", "path", "language"],
    )
    ledger_frame = ledger_frame[ledger_frame.included_in_extractable_universe.astype(bool)].copy()
    ledger_ids = ledger_frame.row_id.astype(str)
    if len(ledger_frame) != args.expected_rows or ledger_ids.duplicated().any():
        raise RuntimeError("included ledger is not the expected unique dense process population")
    expected_ids = set(ledger_ids)
    expected_shards = {
        str(row.row_id): int(path_group_id(row._asdict())[:16], 16) % args.shard_count
        for row in ledger_frame.itertuples(index=False)
    }
    ledger_hash = sha256_file(ledger)
    required = required_process_columns(args.preflight.resolve())
    entity = validate_entity_map(
        args.entity_map.resolve(), args.entity_map_manifest.resolve(), expected_ids
    )
    selected_entities, selected_entity_hash = load_entity_map(args.entity_map.resolve())
    if selected_entity_hash != entity["sha256"]:
        raise RuntimeError("entity map changed between structural validation and consolidation")
    shards = discover_shards(args.shard_dir.resolve(), args.shard_count)
    frames: list[pd.DataFrame] = []
    shard_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    status_counts: Counter[str] = Counter()
    metric_status_counts: Counter[str] = Counter()
    semantics_hashes: set[str] = set()
    for index, parquet, shard_manifest in shards:
        manifest, frame = validate_shard_manifest(
            index, parquet, shard_manifest, shard_count=args.shard_count,
            ledger_hash=ledger_hash, entity_hash=entity["sha256"], required_columns=required,
        )
        ids = set(frame.row_id.astype(str))
        overlap = seen & ids
        if overlap:
            raise RuntimeError(f"cross-shard duplicate row IDs: {sorted(overlap)[:5]}")
        misplaced = [row_id for row_id in ids if expected_shards.get(row_id) != index]
        if misplaced:
            raise RuntimeError(f"shard {index}: row IDs violate path-key assignment: {misplaced[:5]}")
        seen.update(ids)
        semantics_hashes.add(clean(manifest.get("semantics_sha256")))
        for row in frame.to_dict(orient="records"):
            status, metric_counts = validate_metric_row(row, entity["sha256"])
            mapped = selected_entities.get(clean(row.get("row_id")))
            map_signature = (
                canonical_json(dataclasses.asdict(mapped))
                if mapped is not None else "entity_map_not_exact"
            )
            expected_group = checkpoint_group_id(
                clean(row.get("process_request_id")), map_signature
            )
            if clean(row.get("process_checkpoint_group_id")) != expected_group:
                raise RuntimeError(
                    f"row {clean(row.get('row_id'))}: checkpoint transaction binding differs"
                )
            status_counts[status] += 1
            metric_status_counts.update(metric_counts)
        frames.append(frame)
        shard_records.append({
            "index": index, "rows": len(frame), "path": str(parquet),
            "sha256": sha256_file(parquet), "manifest_path": str(shard_manifest),
            "manifest_sha256": sha256_file(shard_manifest),
            "selected_row_ids_sha256": manifest["selected_row_ids_sha256"],
        })
    if seen != expected_ids:
        raise RuntimeError(
            f"canonical process coverage differs: missing={len(expected_ids-seen)}, extra={len(seen-expected_ids)}"
        )
    if semantics_hashes != {sha256_file(DEFAULT_SEMANTICS)}:
        raise RuntimeError("process shards do not bind the exact current semantics hash")
    combined = pd.concat(frames, ignore_index=True)
    if len(combined) != args.expected_rows or combined.row_id.astype(str).duplicated().any():
        raise RuntimeError("combined process table is not an exact dense row join")
    combined = combined.sort_values("row_id", kind="stable").reset_index(drop=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.{os.getpid()}.tmp")
    try:
        combined.to_parquet(temporary, index=False, compression="zstd")
        if len(pd.read_parquet(temporary, columns=["row_id"])) != args.expected_rows:
            raise RuntimeError("temporary canonical process Parquet failed row-count verification")
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    output_hash = sha256_file(output)
    manifest = {
        "schema_version": 1,
        "engine": "consolidate_process_metrics",
        "stage": "canonical_process_metrics",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "complete": True,
        "expected_rows": args.expected_rows,
        "counts": {
            "rows": len(combined), "unique_row_ids": len(seen),
            "shards": len(shards), "status_counts": dict(sorted(status_counts.items())),
            "metric_status_counts": dict(sorted(metric_status_counts.items())),
        },
        "inputs": {
            "ledger": {"path": str(ledger), "sha256": ledger_hash, "rows": len(ledger_frame)},
            "entity_map": entity,
            "assembly_preflight": {
                "path": str(args.preflight.resolve()), "sha256": sha256_file(args.preflight.resolve()),
            },
            "shards": shard_records,
        },
        "contracts": {
            "process_metric_count": len(PROCESS_METRICS),
            "required_column_count": len(required),
            "semantics_sha256": next(iter(semantics_hashes)),
            "metric_contract_sha256": sha256_file(DEFAULT_METRIC_CONTRACT),
            "semantic_policies": {
                "history_scope": HISTORY_SCOPE_POLICY,
                "merge": MERGE_POLICY,
                "entity_lineage": ENTITY_LINEAGE_POLICY,
                "file_rename": FILE_RENAME_POLICY,
                "source_bytes": SOURCE_BYTES_POLICY,
                "tms": TMS_POLICY,
                "bug_classifier": "bug-message-v1",
            },
        },
        "implementations": {
            "consolidator": {"path": str(SCRIPT), "sha256": sha256_file(SCRIPT)},
            "extractor": {"path": str(ENGINE), "sha256": sha256_file(ENGINE)},
        },
        "outputs": {
            "canonical_process_metrics": {
                "path": str(output), "sha256": output_hash, "rows": len(combined),
                "columns": list(combined.columns),
                "row_ids_sha256": stable_id_hash(seen),
            }
        },
        "invariants": {
            "exact_expected_row_ids_once": True,
            "path_key_shard_assignment_verified": True,
            "all_25_metric_statuses_explicit": True,
            "null_value_status_consistency_verified": True,
            "algebraic_metric_invariants_verified": True,
            "entity_map_hash_bound_on_every_row": True,
            "checkpoint_transactions_recomputed_from_request_and_entity_map": True,
            "entity_map_manifest_complete_and_hash_verified": True,
            "history_mode_path_replay_only": True,
            "frozen_semantic_policy_columns_verified_on_every_row": True,
            "cross_cutoff_derivation_disabled": True,
            "canonical_name_snippet_fallback_forbidden": True,
            "integrity_failure_statuses_absent": True,
            "understand_used": False,
            "released_numeric_metrics_used": False,
        },
    }
    atomic_json(args.manifest.resolve(), manifest)
    print(json.dumps({
        "complete": True, "rows": len(combined), "output": str(output),
        "output_sha256": output_hash, "manifest": str(args.manifest.resolve()),
        "status_counts": dict(sorted(status_counts.items())),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
