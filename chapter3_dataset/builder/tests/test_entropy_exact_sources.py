from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml


EXPERIMENT = Path(__file__).resolve().parents[1]
SCRIPTS = EXPERIMENT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import entropy_metrics_exact_sources as exact  # noqa: E402


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def source_row(
    row_id: str, side: str, language: str, path: Path,
    *, selection: str = "selected_unique_exact", scope: str = "full_file",
) -> dict[str, object]:
    raw = path.read_bytes()
    return {
        "row_id": row_id, "source_side": side, "language": language,
        "selection_status": selection, "source_scope": scope,
        "source_input_locator": str(path), "source_sha256": digest_bytes(raw),
        "source_size_bytes": len(raw), "entity_match_status": "matched_exact",
        "matched_entity_start_byte": 0, "matched_entity_end_byte": len(raw),
        "matched_entity_source_sha256": digest_bytes(raw),
    }


def test_exact_entity_requires_hash_verified_full_file_span(tmp_path: Path) -> None:
    source = tmp_path / "entity.py"
    source.write_bytes(b"# coding: latin-1\ndef saluer(nom):\n    return 'ol\xe1 ' + nom\n")
    row = source_row("r1", "faulty", "python", source)
    entity = exact.exact_entity_from_row(
        row, language="python", canonical_success_status="selected_unique_exact",
    )
    assert entity.status == "ok_exact_entity_source"
    assert entity.entity_sha256 == digest_bytes(source.read_bytes())
    assert any("saluer" in line for line in entity.lines)
    assert any("<STR>" in line for line in entity.lines)

    mismatch = exact.exact_entity_from_row(
        {**row, "matched_entity_source_sha256": "0" * 64},
        language="python", canonical_success_status="selected_unique_exact",
    )
    assert mismatch.status == "canonical_entity_sha256_mismatch"
    snippet = exact.exact_entity_from_row(
        {**row, "source_scope": "entity_snippet"},
        language="python", canonical_success_status="selected_unique_exact",
    )
    assert snippet.status == "canonical_source_not_full_file"


def test_fold_assignment_is_hash_frozen_and_repository_disjoint(tmp_path: Path) -> None:
    path = tmp_path / "folds.parquet"
    frame = pd.DataFrame([
        {"row_id": "r1", "language": "python", "repo_slug": "a/a", "entropy_fold": 0},
        {"row_id": "r2", "language": "python", "repo_slug": "b/b", "entropy_fold": 1},
    ])
    frame.to_parquet(path, index=False)
    observed = exact.validate_fold_assignments(
        path, expected_hash=exact.sha256_file(path), folds=2,
    )
    assert observed["row_id"].tolist() == ["r1", "r2"]

    frame.loc[1, "repo_slug"] = "a/a"
    frame.to_parquet(path, index=False)
    try:
        exact.validate_fold_assignments(
            path, expected_hash=exact.sha256_file(path), folds=2,
        )
    except ValueError as error:
        assert "repository crosses" in str(error)
    else:
        raise AssertionError("repository leakage must be rejected")


def write_selector_manifest(path: Path, source: Path, side: str, rows: int) -> None:
    path.write_text(json.dumps({
        "engine": "select_metric_candidates", "complete": True,
        "source_side": side, "canonical_rows": rows,
        "outputs": {"canonical_source_metrics": {
            "path": str(source), "sha256": exact.sha256_file(source),
        }},
        "invariants": {
            "one_canonical_row_per_ledger_row": True,
            "unique_row_id_source_side": True,
            "project_requests_only_for_unique_exact_selection": True,
            "candidate_rank_not_used": True,
        },
    }), encoding="utf-8")


def test_prepare_only_cli_never_reads_ledger_snippets(tmp_path: Path) -> None:
    rows_by_side: dict[str, list[dict[str, object]]] = {"faulty": [], "fixed": []}
    assignments: list[dict[str, object]] = []
    for language, suffix, source_text in (
        ("cpp", ".cpp", "int f(){ return 1; }\n"),
        ("java", ".java", "class A { int f(){ return 1; } }\n"),
        ("python", ".py", "def f():\n    return 1\n"),
    ):
        for fold in range(2):
            row_id = f"{language}-{fold}"
            assignments.append({
                "row_id": row_id, "language": language,
                "repo_slug": f"example/{language}-{fold}", "entropy_fold": fold,
            })
            for side in ("faulty", "fixed"):
                source = tmp_path / "sources" / side / f"{row_id}{suffix}"
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text(source_text, encoding="utf-8")
                rows_by_side[side].append(source_row(row_id, side, language, source))

    source_paths: dict[str, Path] = {}
    manifest_paths: dict[str, Path] = {}
    for side in ("faulty", "fixed"):
        source_paths[side] = tmp_path / f"canonical-{side}.parquet"
        pd.DataFrame(rows_by_side[side]).to_parquet(source_paths[side], index=False)
        manifest_paths[side] = tmp_path / f"canonical-{side}.json"
        write_selector_manifest(
            manifest_paths[side], source_paths[side], side, len(rows_by_side[side]),
        )
    folds = tmp_path / "folds.parquet"
    pd.DataFrame(assignments).to_parquet(folds, index=False)
    semantics = tmp_path / "entropy.yaml"
    semantics.write_text(yaml.safe_dump({
        "protocol": {
            "model_family": "modified_kneser_ney_kenlm", "order": 5,
            "folds": 2, "seed": 42, "split_unit": "canonical_repository",
            "model_partition": "language", "training_side": "fixed",
            "percentile": 90.0,
        },
    }), encoding="utf-8")
    pipeline = tmp_path / "pipeline.yaml"
    pipeline.write_text(yaml.safe_dump({
        "selection": {"canonical_success_status": "selected_unique_exact"},
    }), encoding="utf-8")
    assembly = tmp_path / "assembly.yaml"
    assembly.write_text(yaml.safe_dump({
        "experiment_root": str(tmp_path),
        "inputs": {"entropy": {
            "fold_assignments": str(folds),
            "fold_assignments_sha256": exact.sha256_file(folds),
        }},
    }), encoding="utf-8")
    work = tmp_path / "work"
    completed = subprocess.run([
        sys.executable, str(SCRIPTS / "entropy_metrics_exact_sources.py"),
        "--faulty-source", str(source_paths["faulty"]),
        "--fixed-source", str(source_paths["fixed"]),
        "--faulty-manifest", str(manifest_paths["faulty"]),
        "--fixed-manifest", str(manifest_paths["fixed"]),
        "--fold-assignments", str(folds), "--semantics", str(semantics),
        "--pipeline-contract", str(pipeline), "--assembly-config", str(assembly),
        "--work-dir", str(work), "--prepare-only",
    ], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    preflight = json.loads((work / "preflight.json").read_text(encoding="utf-8"))
    assert preflight["invariants"]["ledger_snippet_artifact_read"] is False
    assert preflight["invariants"]["interim_snippet_models_read"] is False
    for language in ("cpp", "java", "python"):
        prepared = pd.read_parquet(work / "prepared" / f"{language}.parquet")
        assert set(prepared["faulty_source_status"]) == {"ok_exact_entity_source"}
        assert set(prepared["fixed_source_status"]) == {"ok_exact_entity_source"}
        assert prepared["faulty_lines"].map(len).gt(0).all()


def test_fold_identity_binds_prepared_exact_sources() -> None:
    common = {
        "runtime_info": {"query": {"sha256": "a" * 64}},
        "language": "python", "fold": 0,
        "parameters": {"order": 5, "percentile": 90.0},
        "test_row_ids": ["r1"],
    }
    first = exact.fold_identity(
        preparation_identity_value="b" * 64, prepared_sha256="c" * 64,
        **common,
    )
    second = exact.fold_identity(
        preparation_identity_value="b" * 64, prepared_sha256="d" * 64,
        **common,
    )
    assert first != second


def test_partial_language_run_cannot_publish_canonical_targets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="partial --language"):
        exact.validate_publication_targets(
            candidate_run=True, prepare_only=False,
            output=exact.DEFAULT_OUTPUT, manifest=tmp_path / "candidate.json",
        )
    with pytest.raises(ValueError, match="partial --language"):
        exact.validate_publication_targets(
            candidate_run=True, prepare_only=False,
            output=tmp_path / "candidate.parquet", manifest=exact.DEFAULT_MANIFEST,
        )
    exact.validate_publication_targets(
        candidate_run=True, prepare_only=False,
        output=tmp_path / "candidate.parquet", manifest=tmp_path / "candidate.json",
    )
    exact.validate_publication_targets(
        candidate_run=True, prepare_only=True,
        output=exact.DEFAULT_OUTPUT, manifest=exact.DEFAULT_MANIFEST,
    )
