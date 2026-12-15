from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import process_metrics as pm  # noqa: E402
import benchmark_process_path_batches as path_benchmark  # noqa: E402
import run_process_metric_shards as runner  # noqa: E402
import validate_process_path_replay_equivalence as equivalence  # noqa: E402


def test_run_state_refuses_silent_checkpoint_provenance_drift(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    fingerprint = {
        "schema_version": 1, "ledger": {"sha256": "a" * 64},
        "implementations": {"extractor": "b" * 64},
    }
    runner.load_or_create_state(path, fingerprint, restart=False)
    runner.load_or_create_state(path, fingerprint, restart=False)
    changed = {**fingerprint, "ledger": {"sha256": "c" * 64}}
    with pytest.raises(RuntimeError, match="different code/input provenance"):
        runner.load_or_create_state(path, changed, restart=False)


def test_benchmark_gate_binds_code_inputs_and_worker_count(tmp_path: Path) -> None:
    ledger_hash, entity_hash = "a" * 64, "b" * 64
    report = {
        "schema_version": 2,
        "engine": "benchmark_process_path_batches", "full_launch_recommended": True,
        "history_mode": "path-replay", "expected_dense_rows": 4,
        "ledger_sha256": ledger_hash, "entity_map_sha256": entity_hash,
        "process_script_sha256": pm.sha256_file(pm.SCRIPT),
        "semantics_sha256": pm.sha256_file(pm.DEFAULT_SEMANTICS),
        "metric_contract_sha256": pm.sha256_file(pm.DEFAULT_METRIC_CONTRACT),
        "benchmark_script_sha256": pm.sha256_file(runner.BENCHMARK_ENGINE),
        "understand_used": False, "released_numeric_metrics_used": False,
        "projected_shards": 64, "history_cache_initially_empty": True,
        "sample_extraction_manifest_current": True,
        "allowed_outer_workers": [4, 6],
        "sample_completed": 12,
        "production_thresholds": {
            "runtime": {"observed": 1.0, "limit": 2.0, "passed": True},
        },
    }
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(report))
    assert runner.benchmark_approval(
        path, ledger_hash=ledger_hash, entity_hash=entity_hash,
        expected_rows=4, max_workers=6,
    )["full_launch_recommended"] is True
    with pytest.raises(RuntimeError, match="worker count"):
        runner.benchmark_approval(
            path, ledger_hash=ledger_hash, entity_hash=entity_hash,
            expected_rows=4, max_workers=8,
        )


def test_path_benchmark_sample_covers_every_language_cutoff_stratum() -> None:
    records = []
    for language in ("cpp", "java", "python"):
        for count in (1, 2, 6, 21):
            for duplicate in range(2):
                group_id = f"{language}-{count}-{duplicate}"
                records.append({
                    "process_path_group_id": group_id, "language": language,
                    "repo_slug": f"owner/{language}-{duplicate}",
                    "path": f"src/{group_id}", "rows": count,
                    "unique_requests": count, "unique_observations": count,
                    "observation_bin": path_benchmark.observation_bin(count),
                    "repo_path_count": duplicate + 1,
                    "stable_score": path_benchmark.stable_score(group_id),
                })
    selected = path_benchmark.choose_sample(pd.DataFrame(records), 8)
    counts = selected.groupby(["language", "observation_bin"]).size()
    assert len(selected) == 24
    assert set(counts.index) == {
        (language, bucket)
        for language in ("cpp", "java", "python")
        for bucket in (
            "single_cutoff", "two_to_five_cutoffs", "six_to_twenty_cutoffs",
            "twenty_one_or_more_cutoffs",
        )
    }
    assert set(counts.tolist()) == {2}


def test_source_lock_gate_detects_active_writer(tmp_path: Path) -> None:
    import fcntl

    path = tmp_path / "source.lock"
    path.write_text("")
    with path.open("r") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="still active"):
            runner.assert_lock_idle(path)


def test_process_cli_requires_exclusive_repository_lease(tmp_path: Path) -> None:
    import repository_access_lock as access

    lock = tmp_path / "repositories.lock"
    with access.acquire_repository_access("shared", lock, timeout_seconds=0):
        with pytest.raises(access.RepositoryAccessBusy):
            pm.main([
                "--repository-access-lock", str(lock),
                "--repository-lock-timeout-seconds", "0",
            ])


def test_equivalence_artifacts_require_current_hashes_policies_and_entity_map(
    tmp_path: Path,
) -> None:
    metrics = tmp_path / "001-row.jsonl"
    evidence = tmp_path / "001-row.evidence.jsonl"
    manifest = tmp_path / "001-row.manifest.json"
    row = {
        "row_id": "row", "process_history_mode": "line",
        "process_extractor_id": pm.EXTRACTOR_ID,
        "process_extractor_version": pm.EXTRACTOR_VERSION,
        "process_checkpoint_group_id": "c" * 32,
        "process_extractor_script_sha256": pm.sha256_file(pm.SCRIPT),
        "process_metric_contract_sha256": pm.sha256_file(pm.DEFAULT_METRIC_CONTRACT),
        "process_semantics_sha256": pm.sha256_file(pm.DEFAULT_SEMANTICS),
        "process_entity_map_sha256": "a" * 64,
        "process_history_scope_policy": pm.HISTORY_SCOPE_POLICY,
        "process_merge_policy": pm.MERGE_POLICY,
        "process_entity_lineage_policy": pm.ENTITY_LINEAGE_POLICY,
        "process_file_rename_policy": pm.FILE_RENAME_POLICY,
        "process_source_bytes_policy": pm.SOURCE_BYTES_POLICY,
        "process_tms_policy": pm.TMS_POLICY,
    }
    metrics.write_text(json.dumps(row) + "\n", encoding="utf-8")
    evidence.write_text(json.dumps({
        "process_checkpoint_group_id": "c" * 32,
        "process_request_id": None, "status": None, "row_ids": ["row"],
        "extractor_id": pm.EXTRACTOR_ID,
        "extractor_version": pm.EXTRACTOR_VERSION,
        "extractor_script_sha256": pm.sha256_file(pm.SCRIPT),
        "metric_contract_sha256": pm.sha256_file(pm.DEFAULT_METRIC_CONTRACT),
        "semantics_sha256": pm.sha256_file(pm.DEFAULT_SEMANTICS),
        "entity_map_sha256": "a" * 64, "history_mode": "line",
        "history_scope_policy": pm.HISTORY_SCOPE_POLICY,
        "merge_policy": pm.MERGE_POLICY,
        "entity_lineage_policy": pm.ENTITY_LINEAGE_POLICY,
        "file_rename_policy": pm.FILE_RENAME_POLICY,
        "source_bytes_policy": pm.SOURCE_BYTES_POLICY,
        "tms_policy": pm.TMS_POLICY,
    }) + "\n", encoding="utf-8")
    value = {
        "complete": True, "extractor_id": pm.EXTRACTOR_ID,
        "extractor_version": pm.EXTRACTOR_VERSION,
        "script_sha256": pm.sha256_file(pm.SCRIPT),
        "semantics_sha256": pm.sha256_file(pm.DEFAULT_SEMANTICS),
        "metric_contract_sha256": pm.sha256_file(pm.DEFAULT_METRIC_CONTRACT),
        "history_mode": "line", "rows": 1, "entity_map_sha256": "a" * 64,
        "output_jsonl_sha256": pm.sha256_file(metrics),
        "evidence_jsonl_sha256": pm.sha256_file(evidence),
        "semantic_policies": {
            "history_scope": pm.HISTORY_SCOPE_POLICY, "merge": pm.MERGE_POLICY,
            "entity_lineage": pm.ENTITY_LINEAGE_POLICY,
            "file_rename": pm.FILE_RENAME_POLICY,
            "source_bytes": pm.SOURCE_BYTES_POLICY, "tms": pm.TMS_POLICY,
            "bug_classifier": "bug-message-v1",
        },
        "invariants": {
            "source_hashes_and_spans_use_raw_git_bytes": True,
            "cross_name_similarity_requires_validated_diff_edge": True,
            "tms_counts_distinct_statement_spans_per_commit": True,
            "custom_partial_clone_safe_rename_walker_used": True,
            "understand_used": False, "released_numeric_metrics_used": False,
        },
    }
    manifest.write_text(json.dumps(value), encoding="utf-8")
    records, entity_hash = equivalence.artifacts(
        tmp_path, expected_history_mode="line"
    )
    assert set(records) == {"row"}
    assert entity_hash == "a" * 64

    value["script_sha256"] = "b" * 64
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(RuntimeError, match="stale or invalid"):
        equivalence.artifacts(tmp_path, expected_history_mode="line")
