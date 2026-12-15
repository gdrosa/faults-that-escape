from __future__ import annotations

import json
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


EXPERIMENT = Path(__file__).resolve().parents[1]
SCRIPTS = EXPERIMENT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import audit_python_artifact_encoding_recovery as recovery_audit  # noqa: E402
from custom_static_metrics import (  # noqa: E402
    CONTRACT_PATH, ENGINE_VERSION, SEMANTICS_PATH, extract_record,
    input_column_names, source_input_control_audit,
)
from project_source_index import PROJECT_METRICS  # noqa: E402
from prepare_metric_requests import (  # noqa: E402
    fixed_retrieval_requests,
    fixed_side_candidates,
    prepare_side,
)
from audit_python_artifact_encoding_recovery import (  # noqa: E402
    audit_candidate,
    exact_name_scope_match,
    python_ast_fingerprint,
    reversible_quote_undouble,
)
from custom_static_metrics import python_candidates  # noqa: E402
from recover_python_artifact_encoding_metrics import (  # noqa: E402
    exact_recovery_metric,
    select_unique_recovery_audits,
)
from source_metric_provenance import (  # noqa: E402
    SourceProvenanceError, validate_selector_manifest_chain,
)
from canonical_source_binding import (  # noqa: E402
    ELIGIBLE_STATUS, binding_sha256, validate_binding,
)


def test_python_artifact_quote_recovery_is_roundtrip_exact() -> None:
    encoded = 'def target():\n    return ""value""\n'
    decoded, status = reversible_quote_undouble(encoded)
    assert status == "reversible_quote_undoubling_roundtrip"
    assert decoded == 'def target():\n    return "value"\n'
    assert decoded.replace('"', '""') == encoded
    assert reversible_quote_undouble('def target():\n    return "value"\n')[0] is None


def test_python_recovery_ast_only_canonicalizes_docstring_indentation() -> None:
    left = __import__("ast").parse(
        'def target():\n    """Line one.\n\n    Line two.\n    """\n    return 1\n'
    ).body[0]
    right = __import__("ast").parse(
        'def target():\n    """Line one.\n\n        Line two.\n    """\n    return 1\n'
    ).body[0]
    changed = __import__("ast").parse(
        'def target():\n    """Line one.\n\n        Line two.\n    """\n    return 2\n'
    ).body[0]
    assert python_ast_fingerprint(left) == python_ast_fingerprint(right)
    assert python_ast_fingerprint(left) != python_ast_fingerprint(changed)


def test_python_recovery_name_scope_is_exact_and_source_identity_is_bound(
    tmp_path: Path,
) -> None:
    source_text = (
        'class TargetClass:\n'
        '    def target(self):\n'
        '        return "value"\n'
    )
    tree = __import__("ast").parse(source_text)
    candidate = python_candidates(tree, source_text)[0]
    assert exact_name_scope_match(
        candidate, simple="target", qualified="pkg.TargetClass.target",
        enclosing_class="pkg.TargetClass",
    )
    assert not exact_name_scope_match(
        candidate, simple="Target", qualified="pkg.TargetClass.target",
        enclosing_class="pkg.TargetClass",
    )
    assert not exact_name_scope_match(
        candidate, simple="target", qualified="pkg.Other.target",
        enclosing_class="pkg.Other",
    )

    source = tmp_path / "sample.py"
    source.write_text(source_text, encoding="utf-8")
    request = {
        "row_id": "bound", "language": "python", "function_name": "target",
        "class_name": "TargetClass", "candidate_path": "sample.py",
        "cache_path": str(source), "source_scope": "full_file",
        "faulty_code": 'def target(self):\n        return ""value""\n',
    }
    baseline = extract_record(request, "faulty")
    baseline["extraction_request_id"] = "bound-request"
    # Even otherwise exact recovery evidence is rejected if it is not bound to
    # the exact baseline source locator/hash.
    changed = dict(baseline)
    changed["source_sha256"] = "0" * 64
    audit = audit_candidate(changed, request, "faulty", {})
    assert audit["recovery_status"] == "source_hash_changed_since_baseline"


def test_python_recovery_candidate_cache_is_bounded_without_changing_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recovery_audit, "SOURCE_CACHE_MAX_ENTRIES", 1)
    cache: dict = {}
    for ordinal, value in enumerate(("one", "two"), 1):
        source = tmp_path / f"sample-{ordinal}.py"
        source.write_text(
            f'class Target:\n    def target(self):\n        return "{value}"\n',
            encoding="utf-8",
        )
        request = {
            "row_id": f"bounded-{ordinal}", "language": "python",
            "function_name": "target", "class_name": "Target",
            "candidate_path": source.name, "cache_path": str(source),
            "source_scope": "full_file",
            "faulty_code": f'def target(self):\n        return ""{value}""\n',
        }
        baseline = extract_record(request, "faulty")
        baseline["extraction_request_id"] = f"bounded-request-{ordinal}"
        recovered = audit_candidate(baseline, request, "faulty", cache)
        assert recovered["recovery_status"] == "recovered_unique_exact"
        assert len(cache) <= 1


def test_python_recovery_accepts_only_unique_long_exact_entity_prefix(
    tmp_path: Path,
) -> None:
    source_text = (
        "class Target:\n"
        "    def target(self, value):\n"
        '        label = "prefix recovery marker"\n'
        "        total = value + 1\n"
        "        if total > 2:\n"
        "            total += 3\n"
        "        result = total * 4\n"
        "        def nested():\n"
        "            return result\n"
        "        return nested()\n"
    )
    source = tmp_path / "prefix.py"
    source.write_text(source_text, encoding="utf-8")
    decoded_prefix = (
        "def target(self, value):\n"
        '        label = "prefix recovery marker"\n'
        "        total = value + 1\n"
        "        if total > 2:\n"
        "            total += 3\n"
        "        result = total * 4\n"
    )
    encoded_prefix = decoded_prefix.replace('"', '""')
    request = {
        "row_id": "prefix", "language": "python", "function_name": "target",
        "class_name": "Target", "cache_path": str(source),
        "candidate_path": "prefix.py", "source_scope": "full_file",
        "faulty_code": encoded_prefix,
    }
    baseline = extract_record(request, "faulty")
    baseline["extraction_request_id"] = "prefix-request"
    audit = audit_candidate(baseline, request, "faulty", {})
    assert audit["recovery_status"] == "recovered_unique_exact"
    assert audit["recovery_mode"] == "exact_prefix_of_authoritative_entity"
    assert audit["exact_prefix_candidate_count"] == 1
    assert audit["prefix_token_count"] >= recovery_audit.PREFIX_MIN_TOKENS
    assert audit["prefix_nonspace_character_count"] >= recovery_audit.PREFIX_MIN_NONSPACE_CHARACTERS
    derived = exact_recovery_metric(audit, request, baseline, "faulty")
    assert derived["entity_match_status"] == "matched_exact"
    assert derived["recovery_evidence"].endswith(
        "exact_prefix_of_authoritative_entity+requested_name"
    )
    assert derived["diagnostics"]["artifact_encoding_recovery"][
        "artifact_snippet_complete_entity"
    ] is False

    short_request = dict(request)
    short_request["faulty_code"] = 'def target(self, value):\n        label = ""x""\n'
    short_audit = audit_candidate(baseline, short_request, "faulty", {})
    assert short_audit["recovery_status"] != "recovered_unique_exact"


def test_python_prefix_recovery_rejects_duplicate_exact_prefixes(tmp_path: Path) -> None:
    method = (
        "    def target(self, value):\n"
        '        label = "duplicate prefix marker"\n'
        "        total = value + 1\n"
        "        if total > 2:\n"
        "            total += 3\n"
        "        result = total * 4\n"
        "        def nested():\n"
        "            return result\n"
        "        return nested()\n"
    )
    source = tmp_path / "duplicates.py"
    source.write_text("class A:\n" + method + "\nclass B:\n" + method, encoding="utf-8")
    prefix = method.strip().split("        def nested", 1)[0] + "\n"
    request = {
        "row_id": "prefix-duplicate", "language": "python",
        "function_name": "target", "cache_path": str(source),
        "candidate_path": "duplicates.py", "source_scope": "full_file",
        "faulty_code": prefix.replace('"', '""'),
    }
    baseline = extract_record(request, "faulty")
    baseline["extraction_request_id"] = "prefix-duplicate-request"
    audit = audit_candidate(baseline, request, "faulty", {})
    assert audit["recovery_status"] == "duplicate_exact_prefix_candidates"
    assert audit["exact_prefix_candidate_count"] == 2


def test_python_recovery_never_breaks_canonical_candidate_ties() -> None:
    audits = [
        {
            "row_id": "same-row", "parent_extraction_request_id": "candidate-a",
            "recovery_status": "recovered_unique_exact",
        },
        {
            "row_id": "same-row", "parent_extraction_request_id": "candidate-b",
            "recovery_status": "recovered_unique_exact",
        },
    ]
    assert select_unique_recovery_audits(audits) == []
    assert {row["recovery_status"] for row in audits} == {
        "canonical_duplicate_recovered_exact"
    }
    assert {row["canonical_recovered_exact_candidate_count"] for row in audits} == {2}


def test_strict_python_recovery_emits_sparse_overlay_without_touching_baseline(
    tmp_path: Path,
) -> None:
    source = tmp_path / "sample.py"
    source.write_text(
        'class First:\n'
        '    def target(self):\n'
        '        return "value"\n\n'
        'class Second:\n'
        '    def target(self):\n'
        '        return "other"\n',
        encoding="utf-8",
    )
    request = {
        "row_id": "encoded", "source_side": "faulty",
        "extraction_request_id": "encoded-request", "language": "python",
        "repo_slug": "fixtures/encoded", "faulty_revision": "a" * 40,
        "path": "sample.py", "candidate_path": "sample.py",
        "cache_path": str(source), "source_scope": "full_file",
        "function_name": "target", "class_name": "",
        "faulty_code": 'def target(self):\n        return ""value""\n',
    }
    request_dir = tmp_path / "requests"
    request_dir.mkdir()
    request_path = request_dir / "shard-000-of-001.parquet"
    pd.DataFrame([request]).to_parquet(request_path, index=False)
    baseline = extract_record(request, "faulty")
    assert baseline["entity_match_status"] == "entity_evidence_conflict"
    output_dir = tmp_path / "baseline" / "shard-000-of-001"
    output_dir.mkdir(parents=True)
    output_path = output_dir / "part-000000.jsonl"
    output_path.write_text(json.dumps(baseline, sort_keys=True) + "\n", encoding="utf-8")
    baseline_hash = hashlib.sha256(output_path.read_bytes()).hexdigest()
    engine_manifest = output_dir / "run-fixture.manifest.json"
    engine_manifest.write_text(json.dumps({
        "engine": "custom_static_metrics", "source_side": "faulty",
        "engine_version": ENGINE_VERSION, "rows_internal_error": 0,
        "input": {
            "path": str(request_path.resolve()),
            "sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        },
        "contracts": {
            str(CONTRACT_PATH): hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest(),
            str(SEMANTICS_PATH): hashlib.sha256(SEMANTICS_PATH.read_bytes()).hexdigest(),
        },
        "forbidden_inputs": [
            "Understand executable", "Understand database",
            "released source-metric values",
        ],
        "input_controls": {
            **source_input_control_audit(),
            "input_columns": input_column_names(request_path),
            "forbidden_numeric_input_columns_found": [],
            "released_numeric_metrics_read": False,
        },
        "implementation": {
            str(SCRIPTS / "custom_static_metrics.py"):
                hashlib.sha256((SCRIPTS / "custom_static_metrics.py").read_bytes()).hexdigest(),
        },
        "generated_shards": [{
            "path": str(output_path.resolve()), "rows": 1, "sha256": baseline_hash,
        }],
    }), encoding="utf-8")
    partition_manifest = tmp_path / "baseline-partitions.json"
    partition_manifest.write_text(json.dumps({
        "engine": "run_static_metric_partitions", "source_side": "faulty",
        "complete": True, "full_pass": True, "failed_partition_count": 0,
        "all_partition_count": 1,
        "contract": {
            "path": str(EXPERIMENT / "config/metric_pipeline_artifacts.yaml"),
            "sha256": hashlib.sha256(
                (EXPERIMENT / "config/metric_pipeline_artifacts.yaml").read_bytes()
            ).hexdigest(),
        },
        "results": [{
            "input": {
                "path": str(request_path.resolve()),
                "sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
            },
            "exit_code": 0,
            "output_dir": str(output_dir.resolve()),
        }],
        "implementations": {
            str(SCRIPTS / "custom_static_metrics.py"):
                hashlib.sha256((SCRIPTS / "custom_static_metrics.py").read_bytes()).hexdigest(),
            str(SCRIPTS / "run_static_metric_partitions.py"):
                hashlib.sha256((SCRIPTS / "run_static_metric_partitions.py").read_bytes()).hexdigest(),
        },
    }), encoding="utf-8")
    derived = tmp_path / "derived.parquet"
    audit = tmp_path / "audit.parquet"
    overlay = tmp_path / "overlay"
    recovery_manifest = tmp_path / "recovery.json"
    completed = subprocess.run([
        sys.executable, str(SCRIPTS / "recover_python_artifact_encoding_metrics.py"),
        "--request-shards", str(request_dir),
        "--metric-shards", str(tmp_path / "baseline"),
        "--baseline-partition-manifest", str(partition_manifest),
        "--source-side", "faulty", "--derived-output", str(derived),
        "--audit-output", str(audit), "--overlay-output-dir", str(overlay),
        "--manifest", str(recovery_manifest),
    ], check=True, capture_output=True, text=True)
    summary = json.loads(completed.stdout)
    assert summary["derived_unique_exact_candidate_rows"] == 1
    assert hashlib.sha256(output_path.read_bytes()).hexdigest() == baseline_hash
    derived_frame = pd.read_parquet(derived)
    assert derived_frame.loc[0, "entity_match_status"] == "matched_exact"
    assert derived_frame.loc[0, "matched_entity_qualified_name"] == "First.target"
    assert derived_frame.loc[0, "metric_derivation"] == "python_artifact_encoding_recovery"
    audit_frame = pd.read_parquet(audit)
    assert audit_frame.loc[0, "recovery_status"] == "recovered_unique_exact"
    recovery = json.loads(recovery_manifest.read_text(encoding="utf-8"))
    assert recovery["complete"] is True
    assert recovery["invariants"]["baseline_metric_files_unchanged"] is True
    assert recovery["invariants"]["candidate_rank_or_order_used"] is False

    ledger = tmp_path / "ledger.parquet"
    pd.DataFrame([{
        **request, "source_corpus": "fixture",
        "included_in_extractable_universe": True,
    }]).to_parquet(ledger, index=False)
    canonical = tmp_path / "canonical.parquet"
    project = tmp_path / "project.parquet"
    selection_audit = tmp_path / "selection-audit.parquet"
    selection_manifest = tmp_path / "selection.json"
    subprocess.run([
        sys.executable, str(SCRIPTS / "select_metric_candidates.py"),
        "--ledger", str(ledger), "--request-shards", str(request_dir),
        "--metric-shards", str(overlay), "--source-side", "faulty",
        "--baseline-partition-manifest", str(partition_manifest),
        "--recovery-manifest", str(recovery_manifest),
        "--require-provenance-chain",
        "--output", str(canonical), "--project-requests-output", str(project),
        "--audit-output", str(selection_audit), "--manifest", str(selection_manifest),
    ], check=True, capture_output=True, text=True)
    selected = pd.read_parquet(canonical)
    assert selected.loc[0, "selection_status"] == "selected_unique_exact"
    assert selected.loc[0, "metric_derivation"] == "python_artifact_encoding_recovery"
    selection = json.loads(selection_manifest.read_text(encoding="utf-8"))
    assert selection["source_metric_provenance"]["verified"] is True
    assert selection["invariants"]["understand_used"] is False
    validate_selector_manifest_chain(
        selection_manifest, source_side="faulty",
        expected_baseline_manifest=partition_manifest,
        expected_recovery_manifest=recovery_manifest,
    )

    # A schema-compatible output cannot retain its reviewed-custom claim after
    # any worker provenance is made stale.
    worker = json.loads(engine_manifest.read_text(encoding="utf-8"))
    worker["engine_version"] = "stale-engine"
    engine_manifest.write_text(json.dumps(worker), encoding="utf-8")
    with pytest.raises(SourceProvenanceError, match="engine_version"):
        validate_selector_manifest_chain(
            selection_manifest, source_side="faulty",
            expected_baseline_manifest=partition_manifest,
            expected_recovery_manifest=recovery_manifest,
        )


def test_prepare_hash_shards_and_exact_candidate_selection(tmp_path: Path) -> None:
    source_good = tmp_path / "good.py"
    source_bad = tmp_path / "bad.py"
    source_good.write_text("def target():\n    return 1\n", encoding="utf-8")
    source_bad.write_text("def other():\n    return 2\n", encoding="utf-8")
    ledger = pd.DataFrame([
        {
            "row_id": "row-a", "source_corpus": "fixture", "language": "python",
            "included_in_extractable_universe": True,
            "repo_url": "https://github.com/example/repo", "repo_slug": "example/repo",
            "fixing_commit_sha": "f" * 40, "faulty_revision": "a" * 40,
            "faulty_revision_kind": "explicit", "path": "",
            "function_name": "target", "class_name": "",
            "faulty_code": "def target():\n    return 1\n", "fixed_code": "",
        },
        {
            "row_id": "row-b", "source_corpus": "fixture", "language": "java",
            "included_in_extractable_universe": True,
            "repo_url": "", "repo_slug": "", "fixing_commit_sha": "",
            "faulty_revision": "", "faulty_revision_kind": "", "path": "",
            "function_name": "missing", "class_name": "",
            "faulty_code": "", "fixed_code": "",
        },
    ]).fillna("")
    mapping = pd.DataFrame([
        {
            "row_id": "row-a", "source_request_id": "request-good",
            "candidate_rank": 1, "candidate_count": 2,
            "candidate_path": "good.py", "candidate_path_provenance": "fixture",
        },
        {
            "row_id": "row-a", "source_request_id": "request-bad",
            "candidate_rank": 2, "candidate_count": 2,
            "candidate_path": "bad.py", "candidate_path_provenance": "fixture",
        },
    ])
    status = pd.DataFrame([
        {
            "source_request_id": "request-good", "status": "downloaded",
            "cache_path": str(source_good), "sha256": "1" * 64,
            "resolved_path": "good.py", "resolved_revision": "a" * 40,
            "blob_oid": "1" * 40, "repo_cache_path": "", "error_code": "",
        },
        {
            "source_request_id": "request-bad", "status": "downloaded",
            "cache_path": str(source_bad), "sha256": "2" * 64,
            "resolved_path": "bad.py", "resolved_revision": "a" * 40,
            "blob_oid": "2" * 40, "repo_cache_path": "", "error_code": "",
        },
    ])
    ledger_path = tmp_path / "ledger.parquet"
    mapping_path = tmp_path / "mapping.parquet"
    status_path = tmp_path / "status.parquet"
    ledger.to_parquet(ledger_path, index=False)
    mapping.to_parquet(mapping_path, index=False)
    status.to_parquet(status_path, index=False)
    request_dir = tmp_path / "requests" / "shards"
    prepared = subprocess.run([
        sys.executable, str(SCRIPTS / "prepare_metric_requests.py"),
        "--ledger", str(ledger_path), "--row-candidates", str(mapping_path),
        "--download-status", str(status_path), "--source-side", "faulty",
        "--output-dir", str(request_dir), "--shard-count", "4",
    ], check=True, capture_output=True, text=True)
    assert json.loads(prepared.stdout)["candidate_rows"] == 3
    request_parts = sorted(request_dir.glob("shard-*.parquet"))
    requests = pd.concat([pd.read_parquet(path) for path in request_parts], ignore_index=True)
    assert requests.extraction_request_id.nunique() == 3
    assert requests.row_id.nunique() == 2

    outputs = [extract_record(row, "faulty") for row in requests.to_dict(orient="records")]
    output_path = tmp_path / "parts" / "part-000000.jsonl"
    output_path.parent.mkdir()
    output_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in outputs),
        encoding="utf-8",
    )
    canonical_path = tmp_path / "canonical.parquet"
    project_path = tmp_path / "project.parquet"
    audit_path = tmp_path / "audit.parquet"
    manifest_path = tmp_path / "selection.json"
    selected = subprocess.run([
        sys.executable, str(SCRIPTS / "select_metric_candidates.py"),
        "--ledger", str(ledger_path), "--request-shards", str(request_dir),
        "--metric-shards", str(output_path), "--source-side", "faulty",
        "--output", str(canonical_path),
        "--project-requests-output", str(project_path),
        "--audit-output", str(audit_path), "--manifest", str(manifest_path),
    ], check=True, capture_output=True, text=True)
    summary = json.loads(selected.stdout)
    assert summary["canonical_rows"] == 2
    assert summary["project_requests"] == 1
    canonical = pd.read_parquet(canonical_path)
    assert canonical.row_id.nunique() == 2
    row_a = canonical.set_index("row_id").loc["row-a"]
    row_b = canonical.set_index("row_id").loc["row-b"]
    assert row_a.selection_status == "selected_unique_exact"
    assert row_a.matched_entity_qualified_name == "target"
    assert row_b.selection_status == "candidate_selection_no_exact_match"
    project = pd.read_parquet(project_path)
    assert project.row_id.tolist() == ["row-a"]
    binding = project.iloc[0].to_dict()
    assert binding["canonical_source_selected_extraction_request_id"] == binding["extraction_request_id"]
    assert binding["canonical_source_requested_path"] == "good.py"
    assert binding["canonical_source_requested_revision"] == "a" * 40
    assert binding["canonical_source_sha256"] == row_a.source_sha256
    assert binding["canonical_matched_entity_start_byte"] == row_a.matched_entity_start_byte
    assert binding["canonical_matched_entity_end_byte"] == row_a.matched_entity_end_byte
    assert binding["canonical_matched_entity_source_sha256"] == row_a.matched_entity_source_sha256
    assert binding["canonical_project_eligibility_status"] == ELIGIBLE_STATUS
    assert binding["canonical_source_binding_sha256"] == binding_sha256(binding)
    assert validate_binding(binding) == []

    tampered = dict(binding)
    tampered["canonical_matched_entity_start_byte"] += 1
    assert "canonical source binding SHA-256 differs" in validate_binding(tampered)


def test_non_full_file_exact_match_never_emits_project_request(tmp_path: Path) -> None:
    request = {
        "row_id": "snippet", "source_side": "faulty",
        "extraction_request_id": "snippet-request", "language": "python",
        "source_scope": "entity_snippet", "faulty_code": "def f():\n    return 1\n",
        "function_name": "f", "repo_slug": "example/repo",
        "candidate_path": "old.py", "faulty_revision": "a" * 40,
    }
    metric = extract_record(request, "faulty")
    assert metric["entity_match_status"] == "matched_exact"
    ledger = tmp_path / "ledger.parquet"
    pd.DataFrame([{**request, "included_in_extractable_universe": True}]).to_parquet(ledger, index=False)
    requests = tmp_path / "requests"
    metrics = tmp_path / "metrics"
    requests.mkdir()
    metrics.mkdir()
    pd.DataFrame([request]).to_parquet(requests / "shard-000-of-001.parquet", index=False)
    (metrics / "part-000000.jsonl").write_text(json.dumps(metric) + "\n", encoding="utf-8")
    project = tmp_path / "project.parquet"
    subprocess.run([
        sys.executable, str(SCRIPTS / "select_metric_candidates.py"),
        "--ledger", str(ledger), "--request-shards", str(requests),
        "--metric-shards", str(metrics), "--source-side", "faulty",
        "--output", str(tmp_path / "canonical.parquet"),
        "--project-requests-output", str(project),
        "--audit-output", str(tmp_path / "audit.parquet"),
        "--manifest", str(tmp_path / "selection.json"),
    ], check=True, capture_output=True, text=True)
    canonical = pd.read_parquet(tmp_path / "canonical.parquet").iloc[0]
    assert canonical["selection_status"] == "candidate_selection_no_exact_match"
    assert canonical["candidate_exact_match_count"] == 0
    assert len(pd.read_parquet(project)) == 0


def test_multiple_exact_candidates_are_not_rank_selected(tmp_path: Path) -> None:
    ledger = pd.DataFrame([{
        "row_id": "row-a", "language": "python",
        "included_in_extractable_universe": True,
    }]).fillna("")
    ledger_path = tmp_path / "ledger.parquet"
    ledger.to_parquet(ledger_path, index=False)
    requests = pd.DataFrame([
        {
            "row_id": "row-a", "source_side": "faulty", "extraction_request_id": "a",
            "candidate_rank": 1, "language": "python", "source_scope": "full_file",
            "source_text": "def target():\n    return 1\n", "function_name": "target",
        },
        {
            "row_id": "row-a", "source_side": "faulty", "extraction_request_id": "b",
            "candidate_rank": 2, "language": "python", "source_scope": "full_file",
            "source_text": "def target():\n    return 2\n", "function_name": "target",
        },
    ]).fillna("")
    request_dir = tmp_path / "requests"
    request_dir.mkdir()
    requests.to_parquet(request_dir / "shard-000-of-001.parquet", index=False)
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    rows = [extract_record(row, "faulty") for row in requests.to_dict(orient="records")]
    (output_dir / "part-000000.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    canonical_path = tmp_path / "canonical.parquet"
    project_path = tmp_path / "project.parquet"
    subprocess.run([
        sys.executable, str(SCRIPTS / "select_metric_candidates.py"),
        "--ledger", str(ledger_path), "--request-shards", str(request_dir),
        "--metric-shards", str(output_dir), "--source-side", "faulty",
        "--output", str(canonical_path), "--project-requests-output", str(project_path),
        "--audit-output", str(tmp_path / "audit.parquet"),
        "--manifest", str(tmp_path / "manifest.json"),
    ], check=True, capture_output=True, text=True)
    canonical = pd.read_parquet(canonical_path)
    assert canonical.loc[0, "selection_status"] == "candidate_selection_multiple_exact_matches"
    assert canonical.loc[0, "selected_extraction_request_id"] in {None, ""}
    assert len(pd.read_parquet(project_path)) == 0


def test_selector_retains_unique_nonexact_static_tiers_without_project_request(
    tmp_path: Path,
) -> None:
    requests = [
        {
            "row_id": "row-artifact", "source_side": "faulty",
            "extraction_request_id": "artifact", "language": "java",
            "source_scope": "full_file", "repo_slug": "example/repo",
            "faulty_revision": "a" * 40,
            "source_text": (
                "class A { public int same() { return 1; } } "
                "class B { public int same() { return 1; } }"
            ),
            "function_name": "same",
            "faulty_code": "public int same() { return 1; }",
        },
        {
            "row_id": "row-identifier", "source_side": "faulty",
            "extraction_request_id": "identifier", "language": "java",
            "source_scope": "full_file", "repo_slug": "example/repo",
            "faulty_revision": "b" * 40,
            "source_text": (
                'class A { public String same() { return "a b//literal"; } }'
            ),
            "function_name": "same", "class_name": "A",
            "faulty_code": 'publicStringsame(){return"ab//literal";}',
        },
    ]
    metric_rows = [extract_record(row, "faulty") for row in requests]
    assert metric_rows[0]["entity_match_status"] == "artifact_snippet_metrics_only"
    assert metric_rows[1]["entity_match_status"] == (
        "matched_identifier_only_code_conflict"
    )
    ledger = tmp_path / "ledger.parquet"
    pd.DataFrame([
        {**row, "included_in_extractable_universe": True} for row in requests
    ]).to_parquet(ledger, index=False)
    request_dir = tmp_path / "requests"
    metric_dir = tmp_path / "metrics"
    request_dir.mkdir()
    metric_dir.mkdir()
    pd.DataFrame(requests).fillna("").to_parquet(
        request_dir / "shard-000-of-001.parquet", index=False,
    )
    (metric_dir / "part-000000.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in metric_rows), encoding="utf-8",
    )
    canonical_path = tmp_path / "canonical.parquet"
    project_path = tmp_path / "project.parquet"
    subprocess.run([
        sys.executable, str(SCRIPTS / "select_metric_candidates.py"),
        "--ledger", str(ledger), "--request-shards", str(request_dir),
        "--metric-shards", str(metric_dir), "--source-side", "faulty",
        "--output", str(canonical_path),
        "--project-requests-output", str(project_path),
        "--audit-output", str(tmp_path / "audit.parquet"),
        "--manifest", str(tmp_path / "manifest.json"),
    ], check=True, capture_output=True, text=True)
    canonical = pd.read_parquet(canonical_path).set_index("row_id")
    artifact = canonical.loc["row-artifact"]
    assert artifact["selection_status"] == (
        "selected_unique_artifact_snippet_metrics_only"
    )
    assert artifact["product_cyclomatic"] == 1
    assert artifact["metric_status_map"]["product_cyclomatic"] == (
        "ok_artifact_snippet"
    )
    assert artifact["artifact_snippet_entity_source_sha256"]
    identifier = canonical.loc["row-identifier"]
    assert identifier["selection_status"] == (
        "selected_unique_identifier_only_code_conflict"
    )
    assert identifier["metric_status_map"]["product_cyclomatic"] == (
        "ok_identifier_only_code_conflict"
    )
    assert identifier["evidence_entity_source_sha256"]
    assert pd.isna(identifier["matched_entity_source_sha256"])
    assert len(pd.read_parquet(project_path)) == 0


def test_selector_exact_tier_precedes_nonexact_and_nonexact_ambiguity_is_null(
    tmp_path: Path,
) -> None:
    exact_request = {
        "row_id": "precedence", "source_side": "faulty",
        "extraction_request_id": "exact", "language": "java",
        "source_scope": "full_file", "repo_slug": "example/repo",
        "faulty_revision": "a" * 40,
        "source_text": "class A { int target() { return 1; } }",
        "function_name": "target", "class_name": "A",
        "faulty_code": "int target() { return 1; }",
    }
    artifact_request = {
        **exact_request,
        "extraction_request_id": "artifact",
        "source_text": (
            "class A { int target() { return 1; } } "
            "class B { int target() { return 1; } }"
        ),
        "class_name": "",
    }
    ambiguous = [
        {
            **artifact_request, "row_id": "ambiguous", "extraction_request_id": name,
        }
        for name in ("artifact-a", "artifact-b")
    ]
    requests = [exact_request, artifact_request, *ambiguous]
    metric_rows = [extract_record(row, "faulty") for row in requests]
    ledger = tmp_path / "ledger.parquet"
    pd.DataFrame([
        {**exact_request, "included_in_extractable_universe": True},
        {**ambiguous[0], "included_in_extractable_universe": True},
    ]).drop_duplicates("row_id").to_parquet(ledger, index=False)
    request_dir = tmp_path / "requests"
    metric_dir = tmp_path / "metrics"
    request_dir.mkdir()
    metric_dir.mkdir()
    pd.DataFrame(requests).fillna("").to_parquet(
        request_dir / "shard-000-of-001.parquet", index=False,
    )
    (metric_dir / "part-000000.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in metric_rows), encoding="utf-8",
    )
    canonical_path = tmp_path / "canonical.parquet"
    project_path = tmp_path / "project.parquet"
    subprocess.run([
        sys.executable, str(SCRIPTS / "select_metric_candidates.py"),
        "--ledger", str(ledger), "--request-shards", str(request_dir),
        "--metric-shards", str(metric_dir), "--source-side", "faulty",
        "--output", str(canonical_path),
        "--project-requests-output", str(project_path),
        "--audit-output", str(tmp_path / "audit.parquet"),
        "--manifest", str(tmp_path / "manifest.json"),
    ], check=True, capture_output=True, text=True)
    canonical = pd.read_parquet(canonical_path).set_index("row_id")
    assert canonical.at["precedence", "selection_status"] == "selected_unique_exact"
    assert canonical.at["precedence", "selected_extraction_request_id"] == "exact"
    assert canonical.at["ambiguous", "selection_status"] == (
        "candidate_selection_multiple_artifact_snippet_metrics_only"
    )
    assert pd.isna(canonical.at["ambiguous", "product_cyclomatic"])
    assert pd.read_parquet(project_path)["row_id"].tolist() == ["precedence"]


def test_project_requests_partition_by_repository(tmp_path: Path) -> None:
    requests = pd.DataFrame([
        {
            "row_id": "a-1", "source_side": "faulty", "extraction_request_id": "request-a-1",
            "repo_slug": "Example/A", "faulty_revision": "1" * 40, "language": "python",
        },
        {
            "row_id": "a-2", "source_side": "faulty", "extraction_request_id": "request-a-2",
            "repo_slug": "example/a", "faulty_revision": "2" * 40, "language": "python",
        },
        {
            "row_id": "b-1", "source_side": "faulty", "extraction_request_id": "request-b-1",
            "repo_slug": "example/b", "faulty_revision": "3" * 40, "language": "java",
        },
        {
            "row_id": "missing", "source_side": "faulty", "extraction_request_id": "request-missing",
            "repo_slug": "", "faulty_revision": "", "language": "cpp",
        },
    ]).fillna("")
    request_path = tmp_path / "project_requests.parquet"
    requests.to_parquet(request_path, index=False)
    output_dir = tmp_path / "project_request_shards"
    completed = subprocess.run([
        sys.executable, str(SCRIPTS / "partition_project_requests.py"),
        "--requests", str(request_path), "--source-side", "faulty",
        "--output-dir", str(output_dir), "--shard-count", "4",
    ], check=True, capture_output=True, text=True)
    summary = json.loads(completed.stdout)
    assert summary["complete"] is True
    parts = sorted(output_dir.glob("shard-*-of-*.parquet"))
    assert len(parts) == 4
    observed: dict[str, set[str]] = {}
    total = 0
    for path in parts:
        frame = pd.read_parquet(path)
        total += len(frame)
        for slug in frame.repo_slug.astype(str).str.lower():
            if slug:
                observed.setdefault(slug, set()).add(path.name)
    assert total == len(requests)
    assert observed["example/a"] and len(observed["example/a"]) == 1
    manifest = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
    assert manifest["split_repository_count"] == 0


def test_static_partition_runner_reads_one_prepared_shard_per_worker(tmp_path: Path) -> None:
    request_dir = tmp_path / "requests"
    request_dir.mkdir()
    rows = [
        {
            "row_id": f"row-{index}", "extraction_request_id": f"request-{index}",
            "source_side": "faulty", "language": "python", "function_name": "target",
            "source_text": "def target():\n    return 1\n", "source_scope": "full_file",
        }
        for index in range(2)
    ]
    for index, row in enumerate(rows):
        pd.DataFrame([row]).to_parquet(
            request_dir / f"shard-{index:03d}-of-002.parquet", index=False,
        )
    output_root = tmp_path / "outputs"
    completed = subprocess.run([
        sys.executable, str(SCRIPTS / "run_static_metric_partitions.py"),
        "--input-dir", str(request_dir), "--output-root", str(output_root),
        "--source-side", "faulty", "--limit-partitions", "1", "--max-workers", "1",
    ], check=True, capture_output=True, text=True)
    summary = json.loads(completed.stdout)
    assert summary["successful_partitions"] == 1
    assert (output_root / "shard-000-of-002" / "part-000000.jsonl").is_file()
    assert not (output_root / "shard-001-of-002").exists()
    manifest = json.loads((output_root / "partition_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["candidate_run"] is True
    assert manifest["complete"] is False


def test_project_override_consolidator_complete_manifest(tmp_path: Path) -> None:
    requests = pd.DataFrame([{
        "row_id": "row-a", "source_side": "faulty",
        "extraction_request_id": "request-a", "repo_slug": "example/repo",
    }])
    request_path = tmp_path / "project_requests.parquet"
    requests.to_parquet(request_path, index=False)
    row = {
        "row_id": "row-a", "source_side": "faulty", "extraction_request_id": "request-a",
        "repo_slug": "example/repo", "requested_revision": "a" * 40,
        "resolved_revision": "a" * 40, "entity_match_status": "matched_exact",
        **{metric: 0 for metric in PROJECT_METRICS},
        "project_metric_status_map": {metric: "ok_exact_revision" for metric in PROJECT_METRICS},
        "matched_entity_qualified_name": "sample.target",
        "matched_enclosing_class_qualified_name": None,
        "matched_entity_path": "sample.py", "matched_entity_blob_sha": "b" * 40,
        "matched_entity_start_line": 1, "matched_entity_end_line": 2,
        "matched_entity_start_byte": 0, "matched_entity_end_byte": 26,
        "matched_entity_source_sha256": "c" * 64,
        "source_input_locator": "git:example/repo@" + "a" * 40 + ":sample.py",
        "source_git_blob_sha": "b" * 40, "source_sha256": "d" * 64,
            "source_size_bytes": 26, "project_index_diagnostics": {
                "fixture": True, "source_coverage_complete": True,
            },
    }
    shard_dir = tmp_path / "project_outputs"
    shard_dir.mkdir()
    (shard_dir / "part-000000.jsonl").write_text(
        json.dumps(row, sort_keys=True) + "\n", encoding="utf-8",
    )
    output_path = tmp_path / "canonical_project.parquet"
    manifest_path = tmp_path / "canonical_project.json"
    completed = subprocess.run([
        sys.executable, str(SCRIPTS / "consolidate_project_metrics.py"),
        "--requests", str(request_path), "--project-shards", str(shard_dir),
        "--source-side", "faulty", "--output", str(output_path),
        "--manifest", str(manifest_path),
    ], check=True, capture_output=True, text=True)
    assert json.loads(completed.stdout)["complete"] is True
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    assert manifest["request_rows"] == manifest["output_rows"] == 1
    assert manifest["missing_request_rows"] == 0
    assert manifest["duplicate_row_side_count"] == 0
    output = pd.read_parquet(output_path)
    assert output.loc[0, "extraction_request_id"] == "request-a"


def test_fixed_rename_prefers_recorded_fix_path_and_preserves_faulty_fallback(
    tmp_path: Path,
) -> None:
    fixed_source = tmp_path / "new.py"
    fixed_source.write_text("def target():\n    return 2\n", encoding="utf-8")
    ledger = pd.DataFrame([{
        "row_id": "renamed", "source_corpus": "fixture", "language": "python",
        "included_in_extractable_universe": True,
        "repo_url": "https://github.com/example/repo", "repo_slug": "example/repo",
        "fixing_commit_sha": "f" * 40, "faulty_revision": "a" * 40,
        # The fixing-revision recorded path differs from the recovered faulty path.
        "path": "new.py", "function_name": "target", "class_name": "",
        "faulty_code": "def target():\n    return 1\n",
        "fixed_code": "def target():\n    return 2\n",
    }]).fillna("")
    mapping = pd.DataFrame([{
        "row_id": "renamed", "source_request_id": "faulty-old-request",
        "candidate_rank": 1, "candidate_count": 1, "candidate_path": "old.py",
        "candidate_path_provenance": "historical_recovery",
    }])
    candidates = fixed_side_candidates(ledger, mapping)
    assert candidates.candidate_path.tolist() == ["new.py", "old.py"]
    assert candidates.candidate_path_provenance.tolist() == [
        "recorded_fixed_revision_path", "faulty_revision_candidate_path_fallback",
    ]
    assert json.loads(candidates.loc[1, "faulty_source_request_ids_json"]) == [
        "faulty-old-request"
    ]
    retrieval = fixed_retrieval_requests(candidates)
    assert set(retrieval.path) == {"new.py", "old.py"}
    new_request_id = retrieval.set_index("path").loc["new.py", "source_request_id"]
    old_request_id = retrieval.set_index("path").loc["old.py", "source_request_id"]
    status = pd.DataFrame([
        {
            "source_request_id": new_request_id, "status": "repository_blob_written",
            "cache_path": str(fixed_source), "sha256": "1" * 64,
            "resolved_path": "new.py", "resolved_revision": "f" * 40,
            "blob_oid": "2" * 40, "repo_cache_path": "", "error_code": "",
        },
        {
            "source_request_id": old_request_id, "status": "path_not_found",
            "cache_path": "", "sha256": "", "resolved_path": "",
            "resolved_revision": "f" * 40, "blob_oid": "",
            "repo_cache_path": "", "error_code": "path_not_found",
        },
    ])
    prepared = prepare_side(candidates, status, "fixed")
    by_requested = prepared.set_index("candidate_requested_path")
    assert by_requested.loc["new.py", "source_scope"] == "full_file"
    assert by_requested.loc["new.py", "fixed_cache_path"] == str(fixed_source)
    assert by_requested.loc["old.py", "candidate_preparation_status"] == "source_unavailable"
    # The path-independent fixed snippet is not duplicated onto the failed old path.
    assert by_requested.loc["old.py", "fixed_code"] == ""
    outputs = [extract_record(row, "fixed") for row in prepared.to_dict(orient="records")]
    exact = [row for row in outputs if row["entity_match_status"] == "matched_exact"]
    assert len(exact) == 1
    assert exact[0]["source_input_locator"] == str(fixed_source.resolve())
