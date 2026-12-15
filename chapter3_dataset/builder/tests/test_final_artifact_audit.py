from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import final_artifact_audit as audit  # noqa: E402


def test_incomplete_structural_gate_never_opens_parquet(
    tmp_path: Path, monkeypatch,
) -> None:
    missing = tmp_path / "08_final_dataset_assembly.json"
    monkeypatch.setattr(audit, "ASSEMBLY_MANIFEST", missing)

    def forbidden_open(*_args, **_kwargs):
        raise AssertionError("Parquet was opened before the structural completion gate")

    monkeypatch.setattr(audit.pq, "ParquetFile", forbidden_open)
    report = audit.audit()

    assert report["status"] == "blocked"
    assert report["valid"] is False
    assert report["structural_gate_passed"] is False
    assert report["partial_parquets_opened"] is False
    assert report["deep_audit"]["started"] is False


def test_metric_union_inventory_is_the_frozen_complete_union() -> None:
    findings = audit.Findings()
    inventory = audit.metric_inventory(audit.load_yaml(audit.METRIC_UNION), findings)

    assert findings.total == 0
    assert inventory["counts"] == audit.EXPECTED_METRIC_COUNTS
    assert len(inventory["ids"]) == 89
    assert len(inventory["repair"]) == 23


def test_superseded_path_is_rejected_only_when_authoritative(tmp_path: Path) -> None:
    forbidden = tmp_path / "data/attempts/static_source_old/output.parquet"
    document = {"inputs": {"source": {"path": str(forbidden)}}}
    findings = audit.Findings()

    summary = audit.stale_path_audit(
        [("assembly", document, tmp_path / "assembly.json")], findings,
    )

    assert summary["inspected_path_count"] == 1
    assert findings.failed["superseded_authoritative_input"] == 1
