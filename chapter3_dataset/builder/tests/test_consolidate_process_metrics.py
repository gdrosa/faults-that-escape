from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import consolidate_process_metrics as cpm  # noqa: E402
import process_metrics as pm  # noqa: E402


def metric_values() -> dict[str, float | int]:
    return {
        "process_age_days": 2,
        "process_bug_density": 1.0,
        "process_fix_commits": 1,
        "process_avg_codechurn": 3.0,
        "process_max_codechurn": 3,
        "process_total_codechurn": 3,
        "process_total_modified_statements": 1,
        "process_total_commits": 1,
        "process_commits_count": 1,
        "process_max_commit_loc_changes": 5,
        "process_avg_commit_loc_changes": 5.0,
        "process_total_commit_churn": 5,
        "process_commit_churn_added": 4,
        "process_commit_churn_deleted": 1,
        "process_change_pattern_count": 1,
        "process_method_churn_added": 2,
        "process_method_churn_deleted": 1,
        "process_total_method_churn": 3,
        "process_avg_method_loc_changes": 3.0,
        "process_max_method_loc_changes": 3,
        "process_distinct_authors": 1,
        "process_avg_developer_experience": 0.5,
        "process_distinct_commit_names": 1,
        "process_avg_commits_per_author": 1.0,
        "process_avg_code_churn_per_author": 3.0,
    }


def result_row(row_id: str, path: str, entity_hash: str, semantics_hash: str) -> dict[str, object]:
    mapped = pm.AuthoritativeEntity(
        row_id=row_id, source_sha256="a" * 64, source_size_bytes=20,
        qualified_name="target", enclosing_class="", start_line=1, end_line=1,
        start_byte=0, end_byte=10, entity_source_sha256="b" * 64,
        selection_status="selected_unique_exact",
    )
    process_request = row_id + "-request"
    return {
        "row_id": row_id,
        "process_request_id": process_request,
        "process_status": "ok",
        "process_status_detail": "complete entity history at observation cutoff",
        "process_extractor_id": pm.EXTRACTOR_ID,
        "process_extractor_version": pm.EXTRACTOR_VERSION,
        "process_checkpoint_group_id": pm.checkpoint_group_id(
            process_request, pm.canonical_json(dataclasses.asdict(mapped))
        ),
        "process_extractor_script_sha256": pm.sha256_file(pm.SCRIPT),
        "process_metric_contract_sha256": pm.sha256_file(pm.DEFAULT_METRIC_CONTRACT),
        "process_semantics_sha256": semantics_hash,
        "process_observation_commit": "a" * 40,
        "process_observation_time_utc": "2024-01-03T00:00:00+00:00",
        "process_first_touch_commit": "b" * 40,
        "process_first_touch_time_utc": "2024-01-01T00:00:00+00:00",
        "process_last_touch_commit": "a" * 40,
        "process_last_touch_time_utc": "2024-01-03T00:00:00+00:00",
        "process_entity_match_method": "authoritative_static_span_hash_validated",
        "process_entity_qualified_name": "C.f",
        "process_path_at_observation": path,
        "process_faulty_revision_kind": "explicit_sha",
        "process_entity_map_sha256": entity_hash,
        "process_history_mode": "path-replay",
        "process_history_scope_policy": pm.HISTORY_SCOPE_POLICY,
        "process_merge_policy": pm.MERGE_POLICY,
        "process_entity_lineage_policy": pm.ENTITY_LINEAGE_POLICY,
        "process_file_rename_policy": pm.FILE_RENAME_POLICY,
        "process_source_bytes_policy": pm.SOURCE_BYTES_POLICY,
        "process_tms_policy": pm.TMS_POLICY,
        "process_bug_classifier_version": "bug-message-v1",
        "process_avg_code_churn_per_author_released": 5.0,
        "process_avg_code_churn_per_author_released_status": "ok",
        "process_metric_status_map": json.dumps({metric: "ok" for metric in pm.PROCESS_METRICS}),
        **metric_values(),
    }


def write_fixture(tmp_path: Path, *, corrupt_status: bool = False) -> dict[str, Path]:
    shard_count = 2
    records: list[dict[str, object]] = []
    wanted = {0: 0, 1: 0}
    number = 0
    while min(wanted.values()) < 2:
        path = f"src/f{number}.py"
        row_id = f"row-{number}"
        shard = int(pm.path_group_id({
            "repo_slug": "owner/repo", "path": path, "language": "python",
        })[:16], 16) % shard_count
        if wanted[shard] < 2:
            records.append({
                "row_id": row_id, "included_in_extractable_universe": True,
                "repo_slug": "owner/repo", "path": path, "language": "python",
            })
            wanted[shard] += 1
        number += 1
    ledger = tmp_path / "ledger.parquet"
    pd.DataFrame(records).to_parquet(ledger, index=False)

    entity = tmp_path / "entity.parquet"
    pd.DataFrame({
        "row_id": [row["row_id"] for row in records],
        "source_side": ["faulty"] * len(records),
        "selection_status": ["selected_unique_exact"] * len(records),
        "source_sha256": ["a" * 64] * len(records),
        "source_size_bytes": [20] * len(records),
        "matched_entity_qualified_name": ["target"] * len(records),
        "matched_enclosing_class_qualified_name": [""] * len(records),
        "matched_entity_start_line": [1] * len(records),
        "matched_entity_end_line": [1] * len(records),
        "matched_entity_start_byte": [0] * len(records),
        "matched_entity_end_byte": [10] * len(records),
        "matched_entity_source_sha256": ["b" * 64] * len(records),
    }).to_parquet(entity, index=False)
    entity_manifest = tmp_path / "entity.json"
    entity_manifest.write_text(json.dumps({
        "complete": True,
        "outputs": {"canonical": {
            "path": str(entity), "sha256": pm.sha256_file(entity), "rows": len(records),
        }},
    }))
    entity_hash = pm.sha256_file(entity)
    semantics_hash = pm.sha256_file(pm.DEFAULT_SEMANTICS)
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    ledger_hash = pm.sha256_file(ledger)
    required = set(json.loads(cpm.DEFAULT_PREFLIGHT.read_text())["blocked_artifacts"][6]["required_columns"])
    for index in range(shard_count):
        members = []
        for source in records:
            assigned = int(pm.path_group_id(source)[:16], 16) % shard_count
            if assigned == index:
                members.append(result_row(str(source["row_id"]), str(source["path"]), entity_hash, semantics_hash))
        if corrupt_status and index == 1:
            members[0]["process_metric_status_map"] = json.dumps({
                metric: ("statement_parse_incomplete" if metric == "process_age_days" else "ok")
                for metric in pm.PROCESS_METRICS
            })
        frame = pd.DataFrame(members)
        assert required <= set(frame.columns)
        parquet = shard_dir / f"shard-{index:05d}-of-{shard_count:05d}.parquet"
        frame.to_parquet(parquet, index=False)
        ids = set(frame.row_id.astype(str))
        manifest = {
            "complete": True, "extractor_id": pm.EXTRACTOR_ID,
            "extractor_version": pm.EXTRACTOR_VERSION, "history_mode": "path-replay",
            "shard_index": index, "shard_count": shard_count,
            "ledger_sha256": ledger_hash, "entity_map_sha256": entity_hash,
            "script_sha256": pm.sha256_file(pm.SCRIPT), "semantics_sha256": semantics_hash,
            "metric_contract_sha256": pm.sha256_file(pm.DEFAULT_METRIC_CONTRACT),
            "output_parquet_sha256": pm.sha256_file(parquet), "rows": len(frame),
            "selected_row_ids_sha256": cpm.stable_id_hash(ids),
            "invariants": {
                "understand_used": False, "released_numeric_metrics_used": False,
            },
        }
        parquet.with_name(parquet.stem + ".manifest.json").write_text(json.dumps(manifest))
    preflight = tmp_path / "preflight.json"
    preflight.write_text(json.dumps({
        "blocked_artifacts": [{
            "role": "process", "required_columns": sorted(required),
        }],
    }))
    return {
        "ledger": ledger, "entity": entity, "entity_manifest": entity_manifest,
        "shards": shard_dir, "preflight": preflight,
    }


def test_consolidator_publishes_exact_dense_atomic_table(tmp_path: Path) -> None:
    fixture = write_fixture(tmp_path)
    output, manifest = tmp_path / "canonical.parquet", tmp_path / "canonical.json"
    assert cpm.main([
        "--ledger", str(fixture["ledger"]), "--entity-map", str(fixture["entity"]),
        "--entity-map-manifest", str(fixture["entity_manifest"]),
        "--shard-dir", str(fixture["shards"]), "--shard-count", "2",
        "--preflight", str(fixture["preflight"]), "--expected-rows", "4",
        "--output", str(output), "--manifest", str(manifest),
    ]) == 0
    frame = pd.read_parquet(output)
    value = json.loads(manifest.read_text())
    assert len(frame) == frame.row_id.nunique() == 4
    assert value["complete"] is True
    assert value["outputs"]["canonical_process_metrics"]["sha256"] == pm.sha256_file(output)
    assert value["invariants"]["understand_used"] is False
    assert value["invariants"]["released_numeric_metrics_used"] is False
    assert all(
        enabled for name, enabled in value["invariants"].items()
        if name not in {"understand_used", "released_numeric_metrics_used"}
    )


def test_consolidator_fails_before_publish_on_metric_status_mismatch(tmp_path: Path) -> None:
    fixture = write_fixture(tmp_path, corrupt_status=True)
    output, manifest = tmp_path / "canonical.parquet", tmp_path / "canonical.json"
    with pytest.raises(RuntimeError, match="has a value with"):
        cpm.main([
            "--ledger", str(fixture["ledger"]), "--entity-map", str(fixture["entity"]),
            "--entity-map-manifest", str(fixture["entity_manifest"]),
            "--shard-dir", str(fixture["shards"]), "--shard-count", "2",
            "--preflight", str(fixture["preflight"]), "--expected-rows", "4",
            "--output", str(output), "--manifest", str(manifest),
        ])
    assert not output.exists()
    assert not manifest.exists()


def test_metric_row_rejects_entity_map_provenance_drift() -> None:
    row = result_row("row", "f.py", "a" * 64, "b" * 64)
    with pytest.raises(RuntimeError, match="entity-map provenance"):
        cpm.validate_metric_row(row, "c" * 64)
