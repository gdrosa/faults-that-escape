from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


EXPERIMENT = Path(__file__).resolve().parents[1]
SCRIPTS = EXPERIMENT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import benchmark_static_partitions as benchmark  # noqa: E402
import run_static_metric_partitions as runner  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approved_report(request_path: Path, source_side: str = "faulty") -> dict:
    return {
        "engine": "benchmark_static_partitions",
        "bounded_benchmark_only": True,
        "source_side": source_side,
        "full_launch_recommended": True,
        "grammar_smoke": {
            "valid": True,
            "source_proof_complete": True,
            "languages": ["c", "cpp", "java", "python"],
        },
        "contracts": {
            str(runner.CONTRACT): digest(runner.CONTRACT),
            str(runner.PAPER_CONTRACT): digest(runner.PAPER_CONTRACT),
            str(runner.SEMANTICS_PATH): digest(runner.SEMANTICS_PATH),
        },
        "implementations": {
            str(runner.BENCHMARK): digest(runner.BENCHMARK),
            str(runner.SCRIPT): digest(runner.SCRIPT),
            str(runner.ENGINE): digest(runner.ENGINE),
            str(runner.VALIDATOR): digest(runner.VALIDATOR),
        },
        "inputs": [{"path": str(request_path.resolve()), "sha256": digest(request_path)}],
        "end_to_end_scaling": [{
            "validation_exit_code": 0,
            "validation": {"valid": True, "source_proof_complete": True},
        }],
    }


def test_four_language_grammar_smoke_includes_c_for_both_sides() -> None:
    for side, source_column in (
        ("faulty", "source_text"), ("fixed", "fixed_full_source"),
    ):
        rows = benchmark.grammar_smoke_rows(side)
        assert rows.language.tolist() == ["c", "cpp", "java", "python"]
        assert rows.source_side.eq(side).all()
        assert rows[source_column].astype(str).str.len().gt(0).all()


def test_full_pass_benchmark_is_bound_to_current_inputs_contracts_and_tools(
    tmp_path: Path,
) -> None:
    request = tmp_path / "shard-000-of-001.parquet"
    request.write_bytes(b"reviewed-request-fixture")
    report = tmp_path / "benchmark.json"
    value = approved_report(request)
    report.write_text(json.dumps(value), encoding="utf-8")
    approved, errors = runner.benchmark_approved(
        report, source_side="faulty", request_items=[(0, 1, request)],
    )
    assert approved is True
    assert errors == []

    value["contracts"][str(runner.SEMANTICS_PATH)] = "0" * 64
    report.write_text(json.dumps(value), encoding="utf-8")
    approved, errors = runner.benchmark_approved(
        report, source_side="faulty", request_items=[(0, 1, request)],
    )
    assert approved is False
    assert "benchmark contract hashes differ" in " ".join(errors)


def test_full_pass_cli_rejects_legacy_boolean_only_benchmark(tmp_path: Path) -> None:
    request_dir = tmp_path / "requests"
    request_dir.mkdir()
    pd.DataFrame([{
        "row_id": "one", "extraction_request_id": "one",
        "source_side": "faulty", "language": "c",
        "source_scope": "full_file", "source_text": "int target(){return 0;}",
        "function_name": "target",
    }]).to_parquet(request_dir / "shard-000-of-001.parquet", index=False)
    legacy = tmp_path / "legacy-benchmark.json"
    legacy.write_text(json.dumps({"full_launch_recommended": True}), encoding="utf-8")
    completed = subprocess.run([
        sys.executable, str(runner.SCRIPT),
        "--input-dir", str(request_dir),
        "--output-root", str(tmp_path / "outputs"),
        "--source-side", "faulty", "--full-pass",
        "--benchmark-report", str(legacy),
    ], capture_output=True, text=True)
    assert completed.returncode != 0
    assert "benchmark gate failed" in completed.stderr


def test_prepared_request_parquet_is_byte_deterministic_across_hash_seeds(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target.py"
    source.write_text("def target():\n    return 1\n", encoding="utf-8")
    ledger = pd.DataFrame([{
        "row_id": "row-a", "source_corpus": "fixture", "language": "python",
        "included_in_extractable_universe": True,
        "repo_url": "https://github.com/example/repo",
        "repo_slug": "example/repo", "fixing_commit_sha": "f" * 40,
        "faulty_revision": "a" * 40, "faulty_revision_kind": "explicit",
        "path": "target.py", "function_name": "target", "class_name": "",
        "faulty_code": "def target():\n    return 1\n", "fixed_code": "",
    }]).fillna("")
    mapping = pd.DataFrame([{
        "row_id": "row-a", "source_request_id": "request-a",
        "candidate_rank": 1, "candidate_count": 1,
        "candidate_path": "target.py",
        "candidate_path_provenance": "fixture",
    }])
    status = pd.DataFrame([{
        "source_request_id": "request-a", "status": "downloaded",
        "cache_path": str(source), "sha256": digest(source),
        "resolved_path": "target.py", "resolved_revision": "a" * 40,
        "blob_oid": "b" * 40, "repo_cache_path": "", "error_code": "",
    }])
    ledger_path = tmp_path / "ledger.parquet"
    mapping_path = tmp_path / "mapping.parquet"
    status_path = tmp_path / "status.parquet"
    ledger.to_parquet(ledger_path, index=False)
    mapping.to_parquet(mapping_path, index=False)
    status.to_parquet(status_path, index=False)

    observed: list[list[tuple[str, str]]] = []
    for seed in ("1", "8675309"):
        output = tmp_path / f"requests-{seed}" / "shards"
        environment = dict(os.environ)
        environment["PYTHONHASHSEED"] = seed
        subprocess.run([
            sys.executable, str(SCRIPTS / "prepare_metric_requests.py"),
            "--ledger", str(ledger_path), "--row-candidates", str(mapping_path),
            "--download-status", str(status_path), "--source-side", "faulty",
            "--output-dir", str(output), "--shard-count", "1",
        ], check=True, capture_output=True, text=True, env=environment)
        observed.append([
            (path.name, digest(path))
            for path in sorted(output.glob("shard-*.parquet"))
        ])
    assert observed[0] == observed[1]
