from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import finalize_issue_lifecycle_provenance as finalizer  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_numeric_derivation_accepts_primary_evidence_only() -> None:
    frame = pd.DataFrame([{
        "issue_time_to_close_status": "ok",
        "issue_time_to_close_seconds": 172_801,
        "issue_time_to_close_days": 2,
        "issue_time_to_close_days_exact": 172_801 / 86_400,
        "issue_users_to_close_status": "ok",
        "issue_users_to_close": 2,
        "issue_participant_logins_json": '["alice","bob"]',
        "issue_avg_developer_experience_status": "ok",
        "issue_avg_developer_experience": 3.0,
        "issue_developer_experience_evidence_json": json.dumps({
            "canonical_participant_count": 2,
            "participant_mappings": {
                "alice": {"canonical_identity": "email:a", "unique_preclosure_commits": 2},
                "bob": {"canonical_identity": "email:b", "unique_preclosure_commits": 4},
            },
        }),
    }])
    assert finalizer.verify_numeric_derivation(frame) == {
        "time_to_close_rows_verified": 1,
        "users_to_close_rows_verified": 1,
        "developer_experience_rows_verified": 1,
    }


def test_numeric_derivation_rejects_legacy_or_mismatched_value() -> None:
    frame = pd.DataFrame([{
        "issue_time_to_close_status": "ok",
        "issue_time_to_close_seconds": 86_400,
        "issue_time_to_close_days": 99,
        "issue_time_to_close_days_exact": 1.0,
        "issue_users_to_close_status": "issue_open",
        "issue_users_to_close": None,
        "issue_participant_logins_json": None,
        "issue_avg_developer_experience_status": "issue_open",
        "issue_avg_developer_experience": None,
        "issue_developer_experience_evidence_json": None,
    }])
    with pytest.raises(finalizer.ProvenanceError, match="time-to-close"):
        finalizer.verify_numeric_derivation(frame)


def test_descriptor_hash_is_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"primary evidence")
    monkeypatch.setattr(finalizer, "WORKSPACE", tmp_path)
    assert finalizer.verify_descriptor({
        "path": str(artifact), "sha256": digest(artifact),
    }, "fixture") == artifact
    with pytest.raises(finalizer.ProvenanceError, match="hash mismatch"):
        finalizer.verify_descriptor({
            "path": str(artifact), "sha256": "0" * 64,
        }, "fixture")


def test_status_map_requires_the_exact_three_issue_metrics() -> None:
    exact = json.dumps({metric: "ok" for metric in finalizer.EXPECTED_METRICS})
    assert finalizer.status_map_is_exact(exact, 0)
    assert not finalizer.status_map_is_exact('{"issue_time_to_close_days":"ok"}', 0)

