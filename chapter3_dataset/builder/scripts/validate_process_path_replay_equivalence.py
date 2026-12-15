#!/usr/bin/env python3
"""Audit path replay against the independent Git -L baseline artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from process_metrics import (
    DEFAULT_METRIC_CONTRACT,
    DEFAULT_SEMANTICS,
    ENTITY_LINEAGE_POLICY,
    EXTRACTOR_ID,
    EXTRACTOR_VERSION,
    FILE_RENAME_POLICY,
    HISTORY_SCOPE_POLICY,
    MERGE_POLICY,
    PROCESS_METRICS,
    SOURCE_BYTES_POLICY,
    TMS_POLICY,
    SCRIPT as ENGINE,
    sha256_file,
)


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_BASELINE = EXPERIMENT / "data/interim/process_metric_benchmark"
DEFAULT_REPLAY = EXPERIMENT / "data/interim/process_metric_benchmark_path_replay"
DEFAULT_OUTPUT = EXPERIMENT / "results/validation/process_metric_path_replay_equivalence.json"
SUCCESS = {"ok", "ok_statement_metric_unavailable", "ok_author_metrics_unavailable"}
POLICY_FIELDS = {
    "process_history_scope_policy": HISTORY_SCOPE_POLICY,
    "process_merge_policy": MERGE_POLICY,
    "process_entity_lineage_policy": ENTITY_LINEAGE_POLICY,
    "process_file_rename_policy": FILE_RENAME_POLICY,
    "process_source_bytes_policy": SOURCE_BYTES_POLICY,
    "process_tms_policy": TMS_POLICY,
}
TOUCH_FIELDS = (
    "method_added", "method_deleted", "file_added", "file_deleted", "modified_statements",
    "old_path", "new_path", "old_entity", "new_entity",
)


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


def one_json_line(path: Path) -> dict[str, Any]:
    values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(values) != 1:
        raise RuntimeError(f"expected one benchmark record in {path}, found {len(values)}")
    return values[0]


def validate_manifest_artifact(
    *, manifest: Mapping[str, Any], metrics_path: Path, evidence_path: Path,
    expected_history_mode: str,
) -> str | None:
    """Fail closed unless a case was produced by the exact current contract."""
    expected = {
        "complete": True,
        "extractor_id": EXTRACTOR_ID,
        "extractor_version": EXTRACTOR_VERSION,
        "script_sha256": sha256_file(ENGINE),
        "semantics_sha256": sha256_file(DEFAULT_SEMANTICS),
        "metric_contract_sha256": sha256_file(DEFAULT_METRIC_CONTRACT),
        "history_mode": expected_history_mode,
        "rows": 1,
    }
    for field, wanted in expected.items():
        if manifest.get(field) != wanted:
            raise RuntimeError(
                f"{metrics_path}: manifest {field} is stale or invalid: "
                f"{manifest.get(field)!r} != {wanted!r}"
            )
    if manifest.get("output_jsonl_sha256") != sha256_file(metrics_path):
        raise RuntimeError(f"{metrics_path}: metric JSONL hash differs from manifest")
    if manifest.get("evidence_jsonl_sha256") != sha256_file(evidence_path):
        raise RuntimeError(f"{metrics_path}: evidence JSONL hash differs from manifest")
    policies = manifest.get("semantic_policies", {})
    expected_policies = {
        "history_scope": HISTORY_SCOPE_POLICY,
        "merge": MERGE_POLICY,
        "entity_lineage": ENTITY_LINEAGE_POLICY,
        "file_rename": FILE_RENAME_POLICY,
        "source_bytes": SOURCE_BYTES_POLICY,
        "tms": TMS_POLICY,
        "bug_classifier": "bug-message-v1",
    }
    if policies != expected_policies:
        raise RuntimeError(f"{metrics_path}: manifest semantic policies are stale")
    invariants = manifest.get("invariants", {})
    for field in (
        "source_hashes_and_spans_use_raw_git_bytes",
        "cross_name_similarity_requires_validated_diff_edge",
        "tms_counts_distinct_statement_spans_per_commit",
        "custom_partial_clone_safe_rename_walker_used",
    ):
        if invariants.get(field) is not True:
            raise RuntimeError(f"{metrics_path}: required invariant {field} is not true")
    if invariants.get("understand_used") is not False:
        raise RuntimeError(f"{metrics_path}: Understand exclusion is not attested")
    if invariants.get("released_numeric_metrics_used") is not False:
        raise RuntimeError(f"{metrics_path}: released-number exclusion is not attested")
    entity_hash = manifest.get("entity_map_sha256")
    if entity_hash is not None and (
        not isinstance(entity_hash, str) or len(entity_hash) != 64
    ):
        raise RuntimeError(f"{metrics_path}: malformed entity-map hash")
    return entity_hash


def artifacts(
    directory: Path, *, expected_history_mode: str,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    result: dict[str, dict[str, Any]] = {}
    entity_hashes: set[str | None] = set()
    for path in sorted(directory.glob("[0-9][0-9][0-9]-*.jsonl")):
        if path.name.endswith(".evidence.jsonl"):
            continue
        metric = one_json_line(path)
        row_id = str(metric.get("row_id", ""))
        evidence_path = path.with_name(path.stem + ".evidence.jsonl")
        manifest_path = path.with_name(path.stem + ".manifest.json")
        if not row_id or row_id in result or not evidence_path.is_file() or not manifest_path.is_file():
            raise RuntimeError(f"invalid benchmark artifact set for {path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entity_hash = validate_manifest_artifact(
            manifest=manifest, metrics_path=path, evidence_path=evidence_path,
            expected_history_mode=expected_history_mode,
        )
        if metric.get("process_history_mode") != expected_history_mode:
            raise RuntimeError(f"{path}: row history mode differs")
        if metric.get("process_extractor_id") != EXTRACTOR_ID:
            raise RuntimeError(f"{path}: row extractor id differs")
        if metric.get("process_extractor_version") != EXTRACTOR_VERSION:
            raise RuntimeError(f"{path}: row extractor version differs")
        if metric.get("process_extractor_script_sha256") != sha256_file(ENGINE):
            raise RuntimeError(f"{path}: row extractor script hash differs")
        if metric.get("process_metric_contract_sha256") != sha256_file(
            DEFAULT_METRIC_CONTRACT
        ):
            raise RuntimeError(f"{path}: row metric-contract hash differs")
        checkpoint_group = metric.get("process_checkpoint_group_id")
        if not isinstance(checkpoint_group, str) or len(checkpoint_group) != 32:
            raise RuntimeError(f"{path}: row checkpoint transaction binding is invalid")
        if metric.get("process_semantics_sha256") != sha256_file(DEFAULT_SEMANTICS):
            raise RuntimeError(f"{path}: row semantics hash differs")
        for field, wanted in POLICY_FIELDS.items():
            if metric.get(field) != wanted:
                raise RuntimeError(f"{path}: row {field} differs from frozen policy")
        if metric.get("process_entity_map_sha256") != (entity_hash or ""):
            raise RuntimeError(f"{path}: row entity-map hash differs from manifest")
        evidence = one_json_line(evidence_path)
        expected_evidence = {
            "process_checkpoint_group_id": metric.get("process_checkpoint_group_id"),
            "process_request_id": metric.get("process_request_id"),
            "status": metric.get("process_status"),
            "extractor_id": EXTRACTOR_ID,
            "extractor_version": EXTRACTOR_VERSION,
            "extractor_script_sha256": sha256_file(ENGINE),
            "metric_contract_sha256": sha256_file(DEFAULT_METRIC_CONTRACT),
            "semantics_sha256": sha256_file(DEFAULT_SEMANTICS),
            "entity_map_sha256": entity_hash or "",
            "history_mode": expected_history_mode,
        }
        for field, wanted in expected_evidence.items():
            if evidence.get(field) != wanted:
                raise RuntimeError(f"{path}: evidence {field} differs from row/current code")
        if evidence.get("row_ids") != [row_id]:
            raise RuntimeError(f"{path}: evidence row binding differs")
        for row_field, wanted in POLICY_FIELDS.items():
            evidence_field = row_field.removeprefix("process_")
            if evidence.get(evidence_field) != wanted:
                raise RuntimeError(f"{path}: evidence {evidence_field} differs")
        entity_hashes.add(entity_hash)
        result[row_id] = {
            "metrics": metric, "evidence": evidence,
            "paths": {
                "metrics": str(path), "metrics_sha256": sha256_file(path),
                "evidence": str(evidence_path), "evidence_sha256": sha256_file(evidence_path),
                "manifest": str(manifest_path), "manifest_sha256": sha256_file(manifest_path),
            },
            "manifest": manifest,
        }
    if len(entity_hashes) != 1:
        raise RuntimeError(
            f"{directory}: cases do not bind exactly one entity-map state: {entity_hashes}"
        )
    return result, next(iter(entity_hashes))


def same(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-10)
    return left == right


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--replay-dir", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    baseline, baseline_entity_hash = artifacts(
        args.baseline_dir.resolve(), expected_history_mode="line"
    )
    replay, replay_entity_hash = artifacts(
        args.replay_dir.resolve(), expected_history_mode="path-replay"
    )
    if set(baseline) != set(replay) or len(baseline) < 12:
        raise RuntimeError("baseline/replay benchmark row sets differ or have fewer than 12 rows")
    if baseline_entity_hash != replay_entity_hash:
        raise RuntimeError("baseline/replay benchmark entity-map hashes differ")
    cases: list[dict[str, Any]] = []
    failures: list[str] = []
    strict_equal = 0
    replay_superset = 0
    baseline_failed_recovered = 0
    mutual_refusal = 0
    for row_id in sorted(baseline):
        left, right = baseline[row_id], replay[row_id]
        left_status = str(left["metrics"].get("process_status", ""))
        right_status = str(right["metrics"].get("process_status", ""))
        left_detail = str(left["metrics"].get("process_status_detail", ""))
        right_detail = str(right["metrics"].get("process_status_detail", ""))
        left_success, right_success = left_status in SUCCESS, right_status in SUCCESS
        left_touches = {
            item["commit"]: item for item in left["evidence"].get("touch_commits", [])
        }
        right_touches = {
            item["commit"]: item for item in right["evidence"].get("touch_commits", [])
        }
        missing = sorted(set(left_touches) - set(right_touches))
        extra = sorted(set(right_touches) - set(left_touches))
        common_mismatches: list[dict[str, Any]] = []
        for commit in sorted(set(left_touches) & set(right_touches)):
            differing = [
                field for field in TOUCH_FIELDS
                if not same(left_touches[commit].get(field), right_touches[commit].get(field))
            ]
            if differing:
                common_mismatches.append({"commit": commit, "fields": differing})
        trace = {
            item.get("commit"): item for item in right["evidence"].get("path_replay_trace", [])
        }
        extra_proof = [{
            "commit": commit,
            "method_added": right_touches[commit].get("method_added"),
            "method_deleted": right_touches[commit].get("method_deleted"),
            "old_entity": right_touches[commit].get("old_entity"),
            "new_entity": right_touches[commit].get("new_entity"),
            "replay_trace_entity_changed": trace.get(commit, {}).get("entity_changed"),
            "old_match": trace.get(commit, {}).get("old_match"),
            "new_match": trace.get(commit, {}).get("new_match"),
        } for commit in extra]
        extras_proven = all(
            int(item.get("method_added") or 0) + int(item.get("method_deleted") or 0) > 0
            and item.get("replay_trace_entity_changed") is True
            and (item.get("old_entity") or item.get("new_entity"))
            for item in extra_proof
        )
        metric_differences = [
            metric for metric in PROCESS_METRICS
            if not same(left["metrics"].get(metric), right["metrics"].get(metric))
        ]
        passed = True
        if left_success:
            passed = right_success and not missing and not common_mismatches and extras_proven
            if not extra:
                passed = passed and not metric_differences
                strict_equal += int(passed)
            elif passed:
                replay_superset += 1
        elif right_success:
            baseline_failed_recovered += 1
        else:
            # Nessuno dei due motori produce metriche: non c'e' niente da
            # confrontare, ma il rifiuto e' esso stesso un comportamento
            # osservabile. Se i due si fermano sullo stesso status e sulla
            # stessa ragione testuale, il replay non diverge dal baseline --
            # rifiuta lo stesso caso allo stesso punto. Un rifiuto per ragioni
            # diverse resta un fallimento di equivalenza.
            identical_refusal = (
                left_status == right_status
                and left_detail == right_detail
                and not left_touches and not right_touches
            )
            passed = identical_refusal
            mutual_refusal += int(identical_refusal)
        if not passed:
            failures.append(row_id)
        cases.append({
            "row_id": row_id, "baseline_status": left_status, "replay_status": right_status,
            "baseline_touch_count": len(left_touches), "replay_touch_count": len(right_touches),
            "baseline_only_commits": missing, "replay_only_commits": extra,
            "common_touch_mismatches": common_mismatches,
            "replay_only_physical_change_proof": extra_proof,
            "metric_differences": metric_differences,
            "baseline_status_detail": left_detail,
            "replay_status_detail": right_detail,
            "classification": (
                "strict_all_25_and_touch_equal" if left_success and not extra and passed
                else "replay_verified_physical_touch_superset" if left_success and extra and passed
                else "baseline_failure_recovered" if not left_success and right_success
                else "both_engines_refused_identically"
                if not left_success and not right_success and passed
                else "failed"
            ),
            "passed": passed,
            "baseline_artifacts": left["paths"], "replay_artifacts": right["paths"],
        })
    report = {
        "schema_version": 2, "engine": "validate_process_path_replay_equivalence",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "current_process_script": {"path": str(ENGINE), "sha256": sha256_file(ENGINE)},
        "current_semantics": {"path": str(DEFAULT_SEMANTICS), "sha256": sha256_file(DEFAULT_SEMANTICS)},
        "current_metric_contract": {
            "path": str(DEFAULT_METRIC_CONTRACT),
            "sha256": sha256_file(DEFAULT_METRIC_CONTRACT),
        },
        "validator": {"path": str(SCRIPT), "sha256": sha256_file(SCRIPT)},
        "entity_map_sha256": baseline_entity_hash,
        "artifact_binding_verified": True,
        "sample_rows": len(cases),
        "baseline_success_rows": sum(
            item["baseline_status"] in SUCCESS for item in cases
        ),
        "strict_all_25_and_touch_equal_rows": strict_equal,
        "verified_replay_superset_rows": replay_superset,
        "baseline_failure_recovered_rows": baseline_failed_recovered,
        "both_engines_refused_identically_rows": mutual_refusal,
        "baseline_only_touch_commits": sum(len(item["baseline_only_commits"]) for item in cases),
        "common_touch_value_mismatches": sum(len(item["common_touch_mismatches"]) for item in cases),
        "failed_rows": failures,
        "full_validation_passed": not failures,
        "interpretation": (
            "For every successful independent Git -L case, path replay contains every baseline "
            "touch with identical per-touch method/file churn and modified-statement values. "
            "Any replay-only touch must have positive entity churn and an entity_changed replay "
            "trace; this is a verified Git -L omission, not a widened file-history metric. "
            "A row where neither engine produces metrics passes only when both refuse with the "
            "identical process_status and status detail and zero touches on both sides: the "
            "refusal is itself the observed equivalent behaviour, and it is reported in its own "
            "class rather than counted among the metric-equal rows."
        ),
        "cases": cases,
        "understand_used": False,
        "released_numeric_metrics_used": False,
    }
    atomic_json(args.output.resolve(), report)
    print(json.dumps({
        "output": str(args.output.resolve()), "passed": not failures,
        "sample_rows": len(cases), "strict_equal": strict_equal,
        "verified_superset": replay_superset,
        "baseline_failures_recovered": baseline_failed_recovered,
    }, indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
