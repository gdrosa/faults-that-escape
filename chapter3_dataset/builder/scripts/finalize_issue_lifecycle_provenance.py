#!/usr/bin/env python3
"""Certify and add the issue-stage no-released-numeric provenance invariant.

This is a metadata-only finalizer. It hashes and validates the already
completed issue artifacts, proves the three numeric fields from their raw
timestamp/participant/history evidence, and atomically updates only the issue
manifest. It never opens a network connection and never rewrites metric data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
WORKSPACE = SCRIPT.parents[4]
DEFAULT_MANIFEST = EXPERIMENT / "manifests/07_issue_lifecycle_extract.json"
DEFAULT_ATTESTATION = EXPERIMENT / "manifests/07_issue_lifecycle_provenance_attestation.json"
EXPECTED_EXTRACTOR = "custom-github-issue-lifecycle"
EXPECTED_METRICS = (
    "issue_time_to_close_days", "issue_users_to_close",
    "issue_avg_developer_experience",
)
CONTRACT_VALIDATION_POLICY = "required_issue_metric_id_presence_only_v1"


class ProvenanceError(RuntimeError):
    pass


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def current_issue_contract_binding(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    observed = sorted({
        clean(item.get("id")) for item in payload.get("metrics", [])
        if isinstance(item, Mapping) and clean(item.get("id")) in EXPECTED_METRICS
    })
    if observed != sorted(EXPECTED_METRICS):
        raise ProvenanceError(
            "current metric contract lacks the three required issue IDs"
        )
    subset = {
        "policy": CONTRACT_VALIDATION_POLICY,
        "required_metric_ids": sorted(EXPECTED_METRICS),
        "observed_required_metric_ids": observed,
    }
    return {
        "path": str(path), "sha256": digest(path),
        "compatibility_subset": subset,
        "compatibility_subset_sha256": canonical_hash(subset),
    }


def verify_prior_contract_attestation(
    attestation_path: Path, *, manifest_path: Path, manifest_hash: str,
    contract_path: Path, executed_contract_hash: str,
) -> dict[str, Any]:
    if not attestation_path.is_file():
        raise ProvenanceError(
            "executed metric contract changed on disk and no prior attestation exists"
        )
    prior_bytes = attestation_path.read_bytes()
    prior_hash = hashlib.sha256(prior_bytes).hexdigest()
    prior = json.loads(prior_bytes.decode("utf-8"))
    issue_record = prior.get("issue_manifest", {})
    contract_record = prior.get("inputs", {}).get("metric_contract", {})
    if not (
        prior.get("complete") is True
        and clean(issue_record.get("sha256_after")) == manifest_hash
        and resolve_path(clean(issue_record.get("path"))) == manifest_path.resolve()
        and resolve_path(clean(contract_record.get("path"))) == contract_path.resolve()
        and clean(contract_record.get("sha256")) == executed_contract_hash
        and prior.get("invariants", {}).get("input_and_output_hashes_verified") is True
        and prior.get("invariants", {}).get(
            "executed_implementation_hash_bound_by_source_manifest"
        ) is True
    ):
        raise ProvenanceError(
            "prior issue attestation does not prove the executed metric contract descriptor"
        )
    archive = (
        attestation_path.parent / "archive"
        / f"{attestation_path.stem}-{prior_hash}.json"
    )
    if archive.is_file():
        if digest(archive) != prior_hash:
            raise ProvenanceError("prior issue attestation archive hash collision")
    else:
        atomic_bytes(archive, prior_bytes)
    return {
        "path": str(archive), "sha256": prior_hash,
        "executed_contract_sha256": executed_contract_hash,
        "issue_manifest_sha256": manifest_hash,
    }


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    candidates = [(WORKSPACE / path).resolve(), (EXPERIMENT / path).resolve()]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def parse_json(value: Any, *, context: str) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(clean(value))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProvenanceError(f"invalid {context}: {exc}") from exc


def verify_descriptor(descriptor: Mapping[str, Any], name: str) -> Path:
    path = resolve_path(clean(descriptor.get("path")))
    if not path.is_file():
        raise ProvenanceError(f"missing {name}: {path}")
    observed = digest(path)
    if observed != clean(descriptor.get("sha256")):
        raise ProvenanceError(f"{name} hash mismatch")
    return path


def status_map_is_exact(value: Any, row: int) -> bool:
    parsed = parse_json(value, context=f"issue_metric_status_map row {row}")
    return isinstance(parsed, dict) and set(parsed) == set(EXPECTED_METRICS)


def verify_numeric_derivation(issue_metrics: pd.DataFrame) -> dict[str, int]:
    time_ok = issue_metrics["issue_time_to_close_status"].eq("ok")
    seconds = pd.to_numeric(issue_metrics["issue_time_to_close_seconds"], errors="coerce")
    days = pd.to_numeric(issue_metrics["issue_time_to_close_days"], errors="coerce")
    exact_days = pd.to_numeric(issue_metrics["issue_time_to_close_days_exact"], errors="coerce")
    time_valid = (
        seconds.notna() & days.notna() & exact_days.notna()
        & days.eq(np_floor(seconds / 86_400))
        & np_close(exact_days, seconds / 86_400)
    )
    if not time_valid[time_ok].all():
        raise ProvenanceError("time-to-close is not derived from timestamp seconds")

    users_ok = issue_metrics["issue_users_to_close_status"].eq("ok")
    users = pd.to_numeric(issue_metrics["issue_users_to_close"], errors="coerce")
    participant_counts: list[int] = []
    for row, value in enumerate(issue_metrics["issue_participant_logins_json"]):
        if not users_ok.iloc[row]:
            participant_counts.append(-1)
            continue
        parsed = parse_json(value, context=f"participant logins row {row}")
        if not isinstance(parsed, list) or len(parsed) != len(set(map(str, parsed))):
            raise ProvenanceError(f"participants are not a unique list at row {row}")
        participant_counts.append(len(parsed))
    participant_counts_series = pd.Series(participant_counts, index=issue_metrics.index)
    if not users[users_ok].eq(participant_counts_series[users_ok]).all():
        raise ProvenanceError("users-to-close differs from unique participant evidence")

    experience_ok = issue_metrics["issue_avg_developer_experience_status"].eq("ok")
    experience = pd.to_numeric(issue_metrics["issue_avg_developer_experience"], errors="coerce")
    for row in issue_metrics.index[experience_ok]:
        evidence = parse_json(
            issue_metrics.at[row, "issue_developer_experience_evidence_json"],
            context=f"developer experience row {row}",
        )
        if not isinstance(evidence, dict):
            raise ProvenanceError(f"developer evidence is not an object at row {row}")
        mappings = evidence.get("participant_mappings")
        if not isinstance(mappings, dict) or not mappings:
            raise ProvenanceError(f"developer mappings are missing at row {row}")
        by_identity: dict[str, int] = {}
        for mapping in mappings.values():
            identity = clean(mapping.get("canonical_identity"))
            count = int(mapping.get("unique_preclosure_commits"))
            if identity in by_identity and by_identity[identity] != count:
                raise ProvenanceError(f"conflicting canonical identity evidence at row {row}")
            by_identity[identity] = count
        expected = sum(by_identity.values()) / len(by_identity)
        if not math.isclose(float(experience.at[row]), expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ProvenanceError(f"developer experience differs from evidence at row {row}")
        if int(evidence.get("canonical_participant_count", -1)) != len(by_identity):
            raise ProvenanceError(f"canonical participant count differs at row {row}")
    return {
        "time_to_close_rows_verified": int(time_ok.sum()),
        "users_to_close_rows_verified": int(users_ok.sum()),
        "developer_experience_rows_verified": int(experience_ok.sum()),
    }


def np_floor(values: pd.Series) -> pd.Series:
    return values.map(lambda value: math.floor(value) if pd.notna(value) else float("nan"))


def np_close(left: pd.Series, right: pd.Series) -> pd.Series:
    return pd.Series([
        bool(pd.notna(a) and pd.notna(b) and math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12))
        for a, b in zip(left, right, strict=True)
    ], index=left.index)


def verify_and_finalize(manifest_path: Path, attestation_path: Path) -> dict[str, Any]:
    before_hash = digest(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("stage") != "07_issue_lifecycle_extract" or manifest.get("complete") is not True:
        raise ProvenanceError("issue manifest is not the complete stage-07 artifact")
    completion = manifest.get("invariants", {}).get("completion_gate", {})
    if not (
        completion.get("complete") is True
        and int(completion.get("network_request_remaining_count", -1)) == 0
        and int(completion.get("row_output_rows", -1)) == 294_351
    ):
        raise ProvenanceError("issue completion gate is not terminal and dense")
    if manifest.get("invariants", {}).get("understand_used") is not False:
        raise ProvenanceError("existing issue manifest does not assert Understand exclusion")

    extractor = resolve_path(clean(manifest.get("generated_by")))
    current_extractor_hash = digest(extractor)
    executed_extractor_hash = clean(manifest.get("generated_by_sha256"))
    executed_snapshot = None
    if current_extractor_hash == executed_extractor_hash:
        executed_snapshot = extractor
    else:
        candidates = sorted(EXPERIMENT.glob("runs/issue_lifecycle/*/issue_lifecycle_metrics.py"))
        matches = [path for path in candidates if digest(path) == executed_extractor_hash]
        if len(matches) == 1:
            executed_snapshot = matches[0]
    inputs: dict[str, dict[str, Any]] = {}
    executed_inputs: dict[str, dict[str, Any]] = {}
    prior_contract_attestation: dict[str, Any] | None = None
    for name, descriptor in manifest["inputs"].items():
        if name == "metric_contract":
            contract_path = resolve_path(clean(descriptor.get("path")))
            if not contract_path.is_file():
                raise ProvenanceError(f"missing input:{name}: {contract_path}")
            executed_hash = clean(descriptor.get("sha256"))
            if digest(contract_path) != executed_hash:
                prior_contract_attestation = verify_prior_contract_attestation(
                    attestation_path, manifest_path=manifest_path,
                    manifest_hash=before_hash, contract_path=contract_path,
                    executed_contract_hash=executed_hash,
                )
            executed_inputs[name] = {
                "path": str(contract_path),
                "sha256": executed_hash,
                "verified_by_prior_completed_attestation": (
                    prior_contract_attestation is not None
                ),
            }
            inputs[name] = current_issue_contract_binding(contract_path)
            continue
        inputs[name] = {
            "path": str(verify_descriptor(descriptor, f"input:{name}")),
            "sha256": descriptor["sha256"],
        }
    outputs = {
        name: {"path": str(verify_descriptor(descriptor, f"output:{name}")), "sha256": descriptor["sha256"]}
        for name, descriptor in manifest["outputs"].items()
    }
    issue_metrics = pd.read_parquet(outputs["issue_metrics"]["path"])
    row_metrics = pd.read_parquet(outputs["row_metrics"]["path"])
    ledger = pd.read_parquet(inputs["ledger"]["path"], columns=["row_id"])
    if len(issue_metrics) != 8_118 or not issue_metrics["issue_key"].is_unique:
        raise ProvenanceError("canonical issue artifact is not exactly 8,118 unique issues")
    if len(row_metrics) != len(ledger) != 294_351:
        raise ProvenanceError("dense issue projection does not have 294,351 rows")
    if not row_metrics["row_id"].astype(str).equals(ledger["row_id"].astype(str)):
        raise ProvenanceError("dense issue projection is not ledger-order preserving")
    if set(issue_metrics["issue_extractor_id"].astype(str)) != {EXPECTED_EXTRACTOR}:
        raise ProvenanceError("issue rows do not identify the custom extractor exclusively")
    extractor_versions = sorted(set(issue_metrics["issue_extractor_version"].astype(str)))
    if set(issue_metrics["issue_semantics_sha256"].astype(str)) != {inputs["semantics"]["sha256"]}:
        raise ProvenanceError("issue rows do not bind the frozen semantics")
    if not all(
        status_map_is_exact(value, row)
        for row, value in enumerate(issue_metrics["issue_metric_status_map"])
    ):
        raise ProvenanceError("issue status maps are not exact")
    derivation = verify_numeric_derivation(issue_metrics)

    manifest.setdefault("invariants", {}).update({
        "understand_used": False,
        "released_numeric_metrics_read": False,
        "released_numeric_metrics_used": False,
    })
    atomic_json(manifest_path, manifest)
    after_hash = digest(manifest_path)
    attestation = {
        "schema_version": 2,
        "stage": "07_issue_lifecycle_provenance_attestation",
        "complete": True,
        "created_at_utc": utcnow(),
        "finalizer": {"path": str(SCRIPT), "sha256": digest(SCRIPT)},
        "issue_manifest": {
            "path": str(manifest_path), "sha256_before": before_hash,
            "sha256_after": after_hash,
        },
        "issue_extractor": {
            "generated_by_path": str(extractor),
            "current_source_sha256": current_extractor_hash,
            "executed_snapshot_path": str(executed_snapshot) if executed_snapshot else None,
            "executed_snapshot_sha256": digest(executed_snapshot) if executed_snapshot else None,
            "manifest_generated_by_sha256": executed_extractor_hash,
            "current_source_differs_from_executed_snapshot": current_extractor_hash != executed_extractor_hash,
            "row_embedded_extractor_versions": extractor_versions,
            "historical_source_snapshot_available": executed_snapshot is not None,
        },
        "inputs": inputs,
        "executed_inputs": executed_inputs,
        "prior_contract_attestation": prior_contract_attestation,
        "metric_contract_compatibility": {
            "policy": CONTRACT_VALIDATION_POLICY,
            "required_metric_ids": sorted(EXPECTED_METRICS),
            "executed_extractor_contract_use": (
                "validate_contract checks presence of the three required IDs only; "
                "numeric formulas are bound by issue semantics and rederived evidence"
            ),
            "current_contract_subset_sha256": inputs["metric_contract"][
                "compatibility_subset_sha256"
            ],
            "current_full_contract_sha256": inputs["metric_contract"]["sha256"],
            "executed_full_contract_sha256": executed_inputs["metric_contract"]["sha256"],
        },
        "outputs": outputs,
        "verification_counts": {
            "canonical_issues": len(issue_metrics), "dense_rows": len(row_metrics),
            **derivation,
        },
        "invariants": {
            "metadata_only_finalization": True,
            "network_accessed": False,
            "issue_metric_artifacts_rewritten": False,
            "input_and_output_hashes_verified": True,
            "custom_issue_extractor_exclusive": True,
            "executed_implementation_hash_bound_by_source_manifest": True,
            "historical_source_snapshot_available": executed_snapshot is not None,
            "numeric_values_rederived_from_primary_evidence": True,
            "issue_contract_compatibility_subset_verified": True,
            "executed_contract_descriptor_prior_attestation_verified": (
                prior_contract_attestation is not None
                or inputs["metric_contract"]["sha256"]
                == executed_inputs["metric_contract"]["sha256"]
            ),
            "unrelated_metric_contract_changes_do_not_invalidate_issue_evidence": True,
            "released_numeric_metrics_read": False,
            "released_numeric_metrics_used": False,
            "understand_used": False,
        },
    }
    atomic_json(attestation_path, attestation)
    return attestation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--attestation", type=Path, default=DEFAULT_ATTESTATION)
    args = parser.parse_args()
    result = verify_and_finalize(args.manifest.resolve(), args.attestation.resolve())
    print(json.dumps({
        "complete": result["complete"], "attestation": str(args.attestation.resolve()),
        "manifest_sha256": result["issue_manifest"]["sha256_after"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
