from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


EXPERIMENT = Path(__file__).resolve().parents[1]
SCRIPTS = EXPERIMENT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from project_source_index import (  # noqa: E402
    PROJECT_METRICS,
    build_revision_index,
    build_targeted_revision_index,
    locally_available_tree_blobs,
    project_metrics_for_row,
    tree_entries,
    sha256_bytes,
    validate_source_coverage_manifest,
    validate_temporal_index_manifest,
)
from project_source_coverage import fetch_repository  # noqa: E402
from build_project_temporal_index import build_one_index, sha256_lines  # noqa: E402
from project_blob_union_inventory import build_repository_inventory  # noqa: E402
from custom_static_metrics import extract_record  # noqa: E402
from canonical_source_binding import binding_from_selection  # noqa: E402


def git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *arguments], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    return result.stdout.strip()


def create_repo(tmp_path: Path, name: str, files: dict[str, str]) -> tuple[Path, str]:
    repo = tmp_path / name
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "metrics@example.invalid")
    git(repo, "config", "user.name", "Metric Fixture")
    for relative, content in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "fixture")
    return repo, git(repo, "rev-parse", "HEAD")


def test_disk_backed_cross_side_merkle_blob_union_is_exact_and_resumable(
    tmp_path: Path,
) -> None:
    repo, faulty_revision = create_repo(tmp_path, "merkle-union", {
        "src/target.py": "def target():\n    return 1\n",
        "src/caller.py": "from target import target\ndef caller():\n    return target()\n",
        "README.md": "not a source metric input\n",
    })
    # Only src changes. The repository root is new, while Git reuses immutable
    # blobs and any unchanged subtrees/objects across the two snapshots.
    (repo / "src" / "other.py").write_text(
        "def other():\n    return 2\n", encoding="utf-8",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "fixed")
    fixed_revision = git(repo, "rev-parse", "HEAD")
    output = tmp_path / "blob-union"
    job = {
        "repo_slug": "fixtures/merkle-union",
        "repo_cache_path": str(repo),
        "revisions": {
            "python": {
                "faulty": [faulty_revision],
                "fixed": [fixed_revision],
            },
        },
        "output_dir": str(output),
        "fetch_missing": False,
        "tree_batch_size": 2,
        "availability_batch_size": 2,
        "fetch_batch_size": 2,
        "fetch_timeout_seconds": 30,
    }
    first = build_repository_inventory(job)
    assert first["complete"] is True
    assert first["request_revision_count"] == 2
    assert first["distinct_resolved_revision_count"] == 2
    assert first["final_availability"]["unique_required_blob_oids"] == 3
    assert first["final_availability"]["missing_blob_oids"] == 0
    assert first["reachable_unique_tree_objects"] == 4
    assert first["tree_objects_parsed_now"] == 4

    second = build_repository_inventory(job)
    assert second["complete"] is True
    assert second["tree_objects_parsed_now"] == 0
    assert second["tree_objects_reused"] == 4
    assert second["required_blob_digest"] == first["required_blob_digest"]
    assert second["request_digest"] == first["request_digest"]

    connection = __import__("sqlite3").connect(first["database"]["path"])
    try:
        sides = connection.execute(
            "SELECT source_side, COUNT(*) FROM request_revisions GROUP BY source_side"
        ).fetchall()
        blobs = connection.execute(
            "SELECT COUNT(*) FROM required_source_blobs WHERE language='python'"
        ).fetchone()[0]
    finally:
        connection.close()
    assert sides == [("faulty", 1), ("fixed", 1)]
    assert blobs == 3


def test_bulk_promisor_fetch_materializes_deduplicated_source_blobs(tmp_path: Path) -> None:
    origin, revision = create_repo(tmp_path, "promisor-origin", {
        "target.py": "def target():\n    return 1\n",
        "caller.py": "from target import target\ndef caller():\n    return target()\n",
    })
    git(origin, "config", "uploadpack.allowFilter", "true")
    receiver = tmp_path / "receiver.git"
    subprocess.run([
        "git", "clone", "-q", "--bare", "--filter=blob:none",
        origin.as_uri(), str(receiver),
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    entries, status = tree_entries(receiver, revision, "python", False)
    assert status == "ok"
    available_before, _ = locally_available_tree_blobs(receiver, entries)
    missing = {entry["blob_sha"] for entry in entries} - available_before
    assert len(missing) == 2
    fetched = fetch_repository(
        "fixtures/promisor", str(receiver), missing,
        batch_size=16, timeout=30,
    )
    assert fetched["failed_fetch_batch_count"] == 0
    available_after, _ = locally_available_tree_blobs(receiver, entries)
    assert missing <= available_after


def test_complete_targeted_source_coverage_can_produce_exact_statuses(tmp_path: Path) -> None:
    repo, revision = create_repo(tmp_path, "targeted-exact", {
        "target.py": "def target():\n    return 1\n",
        "caller.py": "from target import target\ndef caller():\n    return target()\n",
    })
    row = {
        "row_id": "targeted-exact", "language": "python",
        "repo_slug": "fixtures/targeted-exact", "faulty_revision": revision,
        "path": "target.py", "candidate_path": "target.py",
        "function_name": "target",
    }
    outcome = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/targeted-exact",
        requested_revision=revision, language="python", rows=[row],
        cache=tmp_path / "cache", require_complete_source_coverage=True,
    )
    assert outcome.status == "targeted_index"
    assert outcome.diagnostics["source_coverage_complete"] is True
    assert outcome.diagnostics["discovery_incomplete_reasons"] == []
    result = project_metrics_for_row(row, outcome)
    assert result["entity_match_status"] == "matched_exact"
    assert result["product_fan_in"] == 1
    assert result["product_fan_out"] == 0
    assert result["product_componentreuse"] == 1
    assert result["project_metric_status_map"]["product_fan_in"] == "ok_exact_revision"
    assert result["project_metric_status_map"]["product_fan_out"] == "ok_exact_revision"
    assert result["project_metric_status_map"]["product_componentreuse"] == "ok_exact_revision"


def test_temporal_index_parses_union_blob_once_and_composes_unicode_revision(
    tmp_path: Path,
) -> None:
    repo, first_revision = create_repo(tmp_path, "temporal", {
        "target.py": "def café():\n    return 1\n",
        "caller.py": "from target import café\ndef caller():\n    return café()\n",
    })
    (repo / "other.py").write_text("def other():\n    return 2\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "second")
    second_revision = git(repo, "rev-parse", "HEAD")
    revisions = []
    union: set[str] = set()
    for revision in (first_revision, second_revision):
        entries, status = tree_entries(repo, revision, "python", False)
        assert status == "ok"
        oids = sorted({item["blob_sha"] for item in entries})
        union.update(oids)
        revisions.append({
            "resolved_revision": revision,
            "tree_digest": sha256_bytes(
                "\n".join(
                    f"{item['path']}\t{item['blob_sha']}" for item in entries
                ).encode("utf-8")
            ),
            "source_path_count": len(entries),
            "unique_blob_count": len(oids),
            "blob_set_digest": sha256_lines(oids),
        })
    assert sum(item["source_path_count"] for item in revisions) == 5
    assert len(union) == 3
    cache = tmp_path / "cache"
    temporal_output = tmp_path / "temporal-output"
    job = {
        "repo_slug": "fixtures/temporal", "language": "python",
        "repo_cache_path": str(repo), "blob_oids": sorted(union),
        "revisions": revisions, "cache_dir": str(cache),
        "output_dir": str(temporal_output),
    }
    built = build_one_index(job)
    assert built["unique_blob_count"] == 3
    assert built["parser_fact_cache_misses"] == 3
    assert built["cache_hit"] is False
    resumed = build_one_index(job)
    assert resumed["cache_hit"] is True

    row = {
        "row_id": "temporal-unicode", "language": "python",
        "repo_slug": "fixtures/temporal", "faulty_revision": first_revision,
        "path": "target.py", "candidate_path": "target.py",
        "function_name": "café",
    }
    outcome = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/temporal",
        requested_revision=first_revision, language="python", rows=[row],
        cache=cache, require_complete_source_coverage=True,
        temporal_database_path=Path(built["database"]["path"]),
        require_temporal_index=True,
    )
    assert outcome.status == "targeted_index"
    assert outcome.diagnostics["temporal_index_valid"] is True
    assert outcome.diagnostics["query_scan_blob_count"] == 0
    result = project_metrics_for_row(row, outcome)
    assert result["entity_match_status"] == "matched_exact"
    assert result["product_fan_in"] == 1
    assert result["project_metric_status_map"]["product_fan_in"] == "ok_exact_revision"


def test_complete_source_coverage_manifest_gates_project_cli(tmp_path: Path) -> None:
    origin, revision = create_repo(tmp_path, "coverage-origin", {
        "target.py": "def target():\n    return 1\n",
        "caller.py": "from target import target\ndef caller():\n    return target()\n",
    })
    git(origin, "config", "uploadpack.allowFilter", "true")
    receiver = tmp_path / "coverage-receiver.git"
    subprocess.run([
        "git", "clone", "-q", "--bare", "--filter=blob:none",
        origin.as_uri(), str(receiver),
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    repository_status = tmp_path / "repository_status.parquet"
    pd.DataFrame([{
        "repo_slug": "fixtures/coverage", "repo_cache_path": str(receiver),
        "status": "cloned",
    }]).to_parquet(repository_status, index=False)
    requests_path = tmp_path / "project_requests.parquet"
    request = {
        "row_id": "coverage", "source_side": "faulty",
        "extraction_request_id": "coverage-request",
        "language": "python", "repo_slug": "fixtures/coverage",
        "faulty_revision": revision, "candidate_path": "target.py",
        "path": "target.py", "function_name": "target",
        "source_scope": "full_file", "cache_path": str(origin / "target.py"),
        "retrieval_status": "downloaded", "retrieved_resolved_path": "target.py",
        "retrieved_resolved_revision": revision,
        "retrieved_blob_oid": git(origin, "rev-parse", f"{revision}:target.py"),
    }
    selected_source = extract_record(request, "faulty")
    assert selected_source["entity_match_status"] == "matched_exact"
    request.update(binding_from_selection(selected_source, request, "faulty"))
    terminal_request = {
        "row_id": "coverage-terminal", "source_side": "faulty",
        "extraction_request_id": "coverage-terminal-request",
        "language": "python", "repo_slug": "fixtures/unavailable-terminal",
        "faulty_revision": "", "candidate_path": "", "path": "",
        "function_name": "target",
    }
    terminal_source = dict(selected_source)
    terminal_source.update({
        "row_id": terminal_request["row_id"],
        "source_side": "faulty",
        "extraction_request_id": terminal_request["extraction_request_id"],
        "source_scope": "snippet",
        "source_input_locator": "embedded:terminal",
    })
    terminal_request.update(binding_from_selection(
        terminal_source, terminal_request, "faulty",
    ))
    assert terminal_request["canonical_project_eligibility_status"] == (
        "canonical_source_not_full_file"
    )
    pd.DataFrame([request, terminal_request]).to_parquet(requests_path, index=False)
    request_dir = tmp_path / "request-shards"
    partition_manifest = tmp_path / "partition-manifest.json"
    subprocess.run([
        sys.executable, str(SCRIPTS / "partition_project_requests.py"),
        "--requests", str(requests_path), "--source-side", "faulty",
        "--output-dir", str(request_dir), "--shard-count", "1",
        "--manifest", str(partition_manifest),
    ], check=True, capture_output=True, text=True)
    coverage_manifest = tmp_path / "coverage-manifest.json"
    coverage_output = tmp_path / "coverage-output"
    completed = subprocess.run([
        sys.executable, str(SCRIPTS / "project_source_coverage.py"),
        "--request-dir", str(request_dir),
        "--canonical-project-requests", str(requests_path),
        "--partition-manifest", str(partition_manifest),
        "--repository-status", str(repository_status),
        "--cache-dir", str(tmp_path / "cache"), "--source-side", "faulty",
        "--output-dir", str(coverage_output),
        "--manifest", str(coverage_manifest),
        "--fetch-missing", "--full-pass",
    ], check=True, capture_output=True, text=True)
    summary = json.loads(completed.stdout)
    assert summary["complete"] is True
    manifest = json.loads(coverage_manifest.read_text(encoding="utf-8"))
    assert manifest["source_coverage_complete"] is True
    assert manifest["final_missing_source_blob_path_occurrences"] == 0

    temporal_manifest = tmp_path / "temporal-manifest.json"
    temporal_output = tmp_path / "temporal-output"
    temporal = subprocess.run([
        sys.executable, str(SCRIPTS / "build_project_temporal_index.py"),
        "--request-dir", str(request_dir),
        "--canonical-project-requests", str(requests_path),
        "--partition-manifest", str(partition_manifest),
        "--source-coverage-manifest", str(coverage_manifest),
        "--repository-status", str(repository_status),
        "--cache-dir", str(tmp_path / "cache"), "--source-side", "faulty",
        "--output-dir", str(temporal_output),
        "--manifest", str(temporal_manifest), "--full-pass",
    ], check=True, capture_output=True, text=True)
    temporal_summary = json.loads(temporal.stdout)
    assert temporal_summary["complete"] is True
    assert temporal_summary["failures"] == 0

    project_output = tmp_path / "project-output"
    project = subprocess.run([
        sys.executable, str(SCRIPTS / "project_source_index.py"),
        "--input", str(request_dir / "shard-000-of-001.parquet"),
        "--repository-status", str(repository_status),
        "--cache-dir", str(tmp_path / "cache"),
        "--output-dir", str(project_output), "--source-side", "faulty",
        "--index-mode", "targeted", "--full-pass", "--no-resume",
        "--require-complete-source-coverage",
        "--source-coverage-manifest", str(coverage_manifest),
        "--require-temporal-index",
        "--temporal-index-manifest", str(temporal_manifest),
    ], check=True, capture_output=True, text=True)
    assert json.loads(project.stdout)["rows_internal_error"] == 0
    output_rows = []
    for path in project_output.glob("part-*.jsonl"):
        output_rows.extend(json.loads(line) for line in path.open() if line.strip())
    assert len(output_rows) == 2
    by_row = {row["row_id"]: row for row in output_rows}
    exact = by_row["coverage"]
    assert exact["project_index_diagnostics"]["source_coverage_complete"] is True
    assert exact["project_index_diagnostics"]["temporal_index_valid"] is True
    assert exact["project_metric_status_map"]["product_fan_in"] == "ok_exact_revision"
    terminal = by_row["coverage-terminal"]
    assert terminal["entity_match_status"] == "canonical_source_not_full_file"
    assert terminal["canonical_binding_match_status"] == "canonical_source_not_full_file"
    assert set(terminal["project_metric_status_map"].values()) == {
        "canonical_source_not_full_file"
    }
    assert all(terminal[metric] is None for metric in PROJECT_METRICS)

    bad_coverage = tmp_path / "coverage-manifest-terminal-count-tampered.json"
    bad_coverage_value = dict(manifest)
    bad_coverage_value["canonical_terminal_prerequisite_rows"] = 0
    bad_coverage.write_text(json.dumps(bad_coverage_value), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical terminal row count differs"):
        validate_source_coverage_manifest(
            bad_coverage,
            input_path=request_dir / "shard-000-of-001.parquet",
            repository_status=repository_status,
            source_side="faulty",
        )

    bad_temporal = tmp_path / "temporal-manifest-terminal-count-tampered.json"
    bad_temporal_value = json.loads(temporal_manifest.read_text(encoding="utf-8"))
    bad_temporal_value["canonical_terminal_status_counts"] = {}
    bad_temporal.write_text(json.dumps(bad_temporal_value), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical terminal statuses differ"):
        validate_temporal_index_manifest(
            bad_temporal,
            input_path=request_dir / "shard-000-of-001.parquet",
            source_coverage_manifest=coverage_manifest,
            source_side="faulty",
        )


def test_local_blob_membership_follows_alternate_object_directories(
    tmp_path: Path,
) -> None:
    origin, revision = create_repo(tmp_path, "alternate-origin", {
        "target.py": "def target():\n    return 1\n",
    })
    shared = tmp_path / "alternate-shared"
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(origin), str(shared)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    entries, status = tree_entries(shared, revision, "python", False)
    assert status == "ok"
    available, diagnostics = locally_available_tree_blobs(shared, entries)
    assert available == {entry["blob_sha"] for entry in entries}
    assert diagnostics["alternate_object_directory_count"] >= 1
    assert diagnostics["alternate_object_directory_diagnostics"] == []


def test_non_utf8_git_source_path_fails_closed_without_replacement_collision(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "non-utf8-path"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "metrics@example.invalid")
    git(repo, "config", "user.name", "Metric Fixture")
    raw_path = os.fsencode(repo) + b"/bad-\xff.py"
    descriptor = os.open(raw_path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        os.write(descriptor, b"def target():\n    return 1\n")
    finally:
        os.close(descriptor)
    subprocess.run(
        ["git", "-C", str(repo), "add", "--all"], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    git(repo, "commit", "-q", "-m", "non-utf8")
    revision = git(repo, "rev-parse", "HEAD")
    entries, status = tree_entries(repo, revision, "python", False)
    assert entries == []
    assert status == "tree_unavailable"


PYTHON_FILES = {
    "base.py": """class Base:
    def inherited(self, value):
        return value

class Helper:
    def act(self, value):
        return value
""",
    "worker.py": """from base import Base, Helper

class Worker(Base):
    def __init__(self):
        self.helper = Helper()

    def target(self, helper: Helper, value):
        return helper.act(value)

class Child(Worker):
    pass
""",
    "caller.py": """from worker import Worker

def invoke(worker: Worker, helper, value):
    return worker.target(helper, value)
""",
}

JAVA_FILES = {
    "src/demo/Base.java": """package demo;
class Base { int inherited(int value) { return value; } }
""",
    "src/demo/Helper.java": """package demo;
class Helper { int act(int value) { return value; } }
""",
    "src/demo/Worker.java": """package demo;
class Worker extends Base {
    int target(Helper helper, int value) { return helper.act(value); }
}
""",
    "src/demo/Child.java": """package demo;
class Child extends Worker { }
""",
    "src/demo/Caller.java": """package demo;
class Caller {
    int invoke(Worker worker, Helper helper, int value) {
        return worker.target(helper, value);
    }
}
""",
}

CPP_FILES = {
    "include/base.hpp": """namespace demo {
class Base { public: int inherited(int value) { return value; } };
class Helper { public: int act(int value) { return value; } };
}
""",
    "src/worker.cpp": """namespace demo {
class Worker : public Base {
public:
    int target(int value) {
        Helper helper;
        return helper.act(value);
    }
};
class Child : public Worker {};
int invoke(Worker &worker, int value) { return worker.target(value); }
}
""",
}


@pytest.mark.parametrize(
    ("language", "files", "path", "function_name", "class_name", "qualified", "method_all"),
    [
        ("python", PYTHON_FILES, "worker.py", "target", "Worker", "worker.Worker.target", 3),
        ("java", JAVA_FILES, "src/demo/Worker.java", "target", "Worker", "demo.Worker.target", 2),
        ("cpp", CPP_FILES, "src/worker.cpp", "target", "Worker", "demo.Worker.target", 2),
    ],
)
def test_exact_cross_file_metrics(
    tmp_path: Path, language: str, files: dict[str, str], path: str,
    function_name: str, class_name: str, qualified: str, method_all: int,
) -> None:
    repo, revision = create_repo(tmp_path, f"repo-{language}", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug=f"fixtures/{language}",
        requested_revision=revision, language=language,
        cache=tmp_path / "cache",
    )
    assert outcome.status == "ok"
    row = {
        "row_id": f"row-{language}", "language": language,
        "repo_slug": f"fixtures/{language}", "faulty_revision": revision,
        "path": path, "function_name": function_name, "class_name": class_name,
    }
    result = project_metrics_for_row(row, outcome)
    assert result["entity_match_status"] == "matched_exact"
    assert result["project_index_diagnostics"]["matched_entity_qualified_name"] == qualified
    assert result["matched_entity_path"] == path
    assert len(result["matched_entity_blob_sha"]) == 40
    assert result["matched_entity_start_line"] <= result["matched_entity_end_line"]
    assert result["matched_entity_start_byte"] < result["matched_entity_end_byte"]
    assert len(result["matched_entity_source_sha256"]) == 64
    assert len(result["source_sha256"]) == 64
    assert result["source_git_blob_sha"] == result["matched_entity_blob_sha"]
    assert result["product_fan_out"] == 1
    assert result["product_fan_in"] == 1
    assert result["class_countclassderived"] == 1
    assert result["class_maxinheritancetree"] == 1
    assert result["class_countdeclmethodall"] == method_all
    assert result["class_countclasscoupled"] == 1
    assert result["product_componentreuse"] == 1
    assert result["project_metric_status_map"]["product_componentreuse"] == "ok_exact_revision"
    assert set(result["project_metric_status_map"]) == PROJECT_METRICS
    assert outcome.diagnostics["tree_files"] == len(files)


def test_canonical_binding_selects_exact_java_overload_not_name_fallback(
    tmp_path: Path,
) -> None:
    source = """class Example {
    int helperInt() { return 1; }
    int helperString() { return 2; }
    int target(int value) { return helperInt(); }
    int target(String value) { return helperString(); }
}
"""
    repo, revision = create_repo(tmp_path, "canonical-overload", {"Example.java": source})
    request = {
        "row_id": "overload", "source_side": "faulty",
        "extraction_request_id": "overload-request", "language": "java",
        "repo_slug": "fixtures/overload", "faulty_revision": revision,
        "candidate_path": "Example.java", "path": "Example.java",
        "function_name": "target", "class_name": "Example",
        "faulty_code": "int target(String value) { return helperString(); }",
        "source_scope": "full_file", "cache_path": str(repo / "Example.java"),
        "retrieval_status": "downloaded", "retrieved_resolved_path": "Example.java",
        "retrieved_resolved_revision": revision,
        "retrieved_blob_oid": git(repo, "rev-parse", f"{revision}:Example.java"),
    }
    selected = extract_record(request, "faulty")
    assert selected["entity_match_status"] == "matched_exact"
    request.update(binding_from_selection(selected, request, "faulty"))
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/overload", requested_revision=revision,
        language="java", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row(request, outcome)
    assert result["entity_match_status"] == "matched_exact"
    assert result["canonical_binding_match_status"] == "matched_exact_file_entity_identity"
    assert result["matched_entity_start_byte"] == selected["matched_entity_start_byte"]
    assert result["matched_entity_end_byte"] == selected["matched_entity_end_byte"]
    assert result["matched_entity_source_sha256"] == selected["matched_entity_source_sha256"]
    assert result["product_fan_out"] == 1

    tampered = dict(request)
    tampered["canonical_matched_entity_start_byte"] += 1
    rejected = project_metrics_for_row(tampered, outcome)
    assert rejected["entity_match_status"] == "canonical_source_binding_invalid"
    assert all(rejected[metric] is None for metric in PROJECT_METRICS)


def test_cbo_counts_data_member_use_and_excludes_transitive_bases_and_nested(
    tmp_path: Path,
) -> None:
    source = """class Base0:
    X = 1
class Base1(Base0):
    pass
class External:
    CONST = 2
class Target(Base1):
    class Inner:
        X = 3
    def target(self, ext: External):
        return ext.value + External.CONST + Base0.X + Target.Inner.X
"""
    repo, revision = create_repo(tmp_path, "cbo-members", {"model.py": source})
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/cbo-members", requested_revision=revision,
        language="python", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "cbo", "language": "python", "repo_slug": "fixtures/cbo-members",
        "faulty_revision": revision, "path": "model.py", "function_name": "target",
        "class_name": "Target",
    }, outcome)
    assert result["class_countclasscoupled"] == 1
    assert result["project_metric_status_map"]["class_countclasscoupled"] == "ok_exact_revision"
    coverage = result["project_index_diagnostics"]["coupling_resolution_coverage"]
    assert coverage["data_member_use_site_count"] >= 4
    assert coverage["excluded_transitive_base_class_count"] == 2
    assert coverage["excluded_transitive_nested_class_count"] == 1
    assert coverage["resolution_complete"] == 1


def test_cbo_unresolved_base_exclusion_is_explicit_lower_bound(tmp_path: Path) -> None:
    source = """class Helper:
    def act(self):
        return 1
class Target(MissingExternalBase):
    def target(self, helper: Helper):
        return helper.act()
"""
    repo, revision = create_repo(tmp_path, "cbo-unresolved-base", {"model.py": source})
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/cbo-unresolved-base",
        requested_revision=revision, language="python", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "cbo-unresolved-base", "language": "python",
        "repo_slug": "fixtures/cbo-unresolved-base", "faulty_revision": revision,
        "path": "model.py", "function_name": "target", "class_name": "Target",
    }, outcome)
    assert result["class_countclasscoupled"] == 1
    assert result["project_metric_status_map"]["class_countclasscoupled"] == (
        "resolved_lower_bound"
    )
    coverage = result["project_index_diagnostics"]["coupling_resolution_coverage"]
    assert coverage["ancestor_resolution_incomplete"] == 1
    assert coverage["resolution_complete"] == 0
    assert "transitive_base_resolution:incomplete" in coverage[
        "unresolved_reference_sample"
    ]


def test_python_temporal_identifier_discovery_honors_pep263_encoding(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "latin1"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "metrics@example.invalid")
    git(repo, "config", "user.name", "Metric Fixture")
    (repo / "target.py").write_bytes(
        b"# coding: latin-1\ndef ol\xe1():\n    return 1\n"
    )
    (repo / "caller.py").write_bytes(
        b"# coding: latin-1\nfrom target import ol\xe1\ndef caller():\n    return ol\xe1()\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "latin1")
    revision = git(repo, "rev-parse", "HEAD")
    row = {
        "row_id": "latin1", "language": "python", "repo_slug": "fixtures/latin1",
        "faulty_revision": revision, "path": "target.py", "function_name": "olá",
    }
    outcome = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/latin1", requested_revision=revision,
        language="python", rows=[row], cache=tmp_path / "cache",
    )
    result = project_metrics_for_row(row, outcome)
    assert result["product_fan_in"] == 1
    assert outcome.diagnostics["parsed_files"] == 2


def test_strict_targeted_discovery_never_truncates_high_cardinality_query(
    tmp_path: Path,
) -> None:
    files = {"target.py": "def target():\n    return 1\n"}
    files.update({
        f"caller_{index}.py": (
            "from target import target\n"
            f"def caller_{index}():\n    return target()\n"
        )
        for index in range(12)
    })
    repo, revision = create_repo(tmp_path, "high-cardinality", files)
    row = {
        "row_id": "high-cardinality", "language": "python",
        "repo_slug": "fixtures/high-cardinality", "faulty_revision": revision,
        "path": "target.py", "function_name": "target",
    }
    outcome = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/high-cardinality",
        requested_revision=revision, language="python", rows=[row],
        cache=tmp_path / "cache", max_query_matches=1, max_iterations=1,
        require_complete_source_coverage=True, require_temporal_index=True,
    )
    assert outcome.diagnostics["query_match_limit"] == {}
    assert outcome.diagnostics["strict_query_limits_disabled"] is True
    assert outcome.diagnostics["query_fixed_point_converged"] is True
    assert outcome.diagnostics["parsed_files"] == len(files)
    assert "query_iteration_limit" not in outcome.diagnostics["discovery_incomplete_reasons"]


def test_last_allowed_query_iteration_can_converge_without_false_limit(
    tmp_path: Path,
) -> None:
    repo, revision = create_repo(
        tmp_path, "one-iteration", {"target.py": "def target():\n    return 1\n"},
    )
    row = {
        "row_id": "one", "language": "python", "repo_slug": "fixtures/one",
        "faulty_revision": revision, "path": "target.py", "function_name": "target",
    }
    outcome = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/one", requested_revision=revision,
        language="python", rows=[row], cache=tmp_path / "cache",
        max_iterations=1,
    )
    assert outcome.diagnostics["query_fixed_point_converged"] is True
    assert "query_iteration_limit" not in outcome.diagnostics["discovery_incomplete_reasons"]


def test_ambiguous_call_is_lower_bound_not_first_candidate(tmp_path: Path) -> None:
    files = {
        "a.py": "def duplicate():\n    return 1\n",
        "b.py": "def duplicate():\n    return 2\n",
        "target.py": "def target():\n    return duplicate()\n",
    }
    repo, revision = create_repo(tmp_path, "ambiguous", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/ambiguous", requested_revision=revision,
        language="python", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "ambiguous-target", "language": "python",
        "repo_slug": "fixtures/ambiguous", "faulty_revision": revision,
        "path": "target.py", "function_name": "target",
    }, outcome)
    assert result["product_fan_out"] == 0
    assert result["project_metric_status_map"]["product_fan_out"] == "resolved_lower_bound"
    assert result["project_index_diagnostics"]["fan_out_ambiguous_calls"] == 1


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_componentreuse_counts_sites_while_fanin_counts_callers(
    tmp_path: Path, language: str,
) -> None:
    suffix = "c" if language == "c" else "cpp"
    files = {
        f"target.{suffix}": "int target() { return 1; }\n",
        f"caller.{suffix}": """int target();
int caller() { return target() + target(); }
""",
    }
    repo, revision = create_repo(tmp_path, f"{language}-component-reuse", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug=f"fixtures/{language}-component-reuse",
        requested_revision=revision, language=language, cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": f"{language}-component-target", "language": language,
        "repo_slug": f"fixtures/{language}-component-reuse", "faulty_revision": revision,
        "path": f"target.{suffix}", "function_name": "target",
    }, outcome)
    assert result["product_fan_in"] == 1
    assert result["product_componentreuse"] == 2
    assert result["project_metric_status_map"]["product_componentreuse"] == "ok_exact_revision"
    assert result["project_index_diagnostics"]["componentreuse_typedby_policy"] == "not_applicable_to_function_target"


def test_componentreuse_ambiguous_incoming_site_is_lower_bound(tmp_path: Path) -> None:
    files = {
        "a.cpp": "namespace a { int target() { return 1; } }\n",
        "b.cpp": "namespace b { int target() { return 2; } }\n",
        "caller.cpp": "int caller() { return target(); }\n",
    }
    repo, revision = create_repo(tmp_path, "component-reuse-ambiguous", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/component-reuse-ambiguous",
        requested_revision=revision, language="cpp", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "component-reuse-ambiguous-a", "language": "cpp",
        "repo_slug": "fixtures/component-reuse-ambiguous", "faulty_revision": revision,
        "path": "a.cpp", "function_name": "a.target",
    }, outcome)
    assert result["product_componentreuse"] == 0
    assert result["project_metric_status_map"]["product_componentreuse"] == "resolved_lower_bound"
    assert result["project_index_diagnostics"]["componentreuse_ambiguous_call_reference_sites"] == 1


@pytest.mark.parametrize(
    ("language", "files", "target_path", "caller_path"),
    [
        (
            "python",
            {
                "target.py": "def target():\n    return 1\n",
                "caller.py": "from target import target\ndef caller():\n    return target() + target()\n",
            },
            "target.py", "caller.py",
        ),
        (
            "java",
            {
                "demo/Target.java": "package demo; class Target { static int target() { return 1; } }\n",
                "demo/Caller.java": "package demo; class Caller { int caller() { return Target.target() + Target.target(); } }\n",
            },
            "demo/Target.java", "demo/Caller.java",
        ),
    ],
)
def test_componentreuse_repeated_sites_for_java_and_python(
    tmp_path: Path, language: str, files: dict[str, str],
    target_path: str, caller_path: str,
) -> None:
    repo, revision = create_repo(tmp_path, f"{language}-component-reuse", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug=f"fixtures/{language}-component-reuse",
        requested_revision=revision, language=language, cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": f"{language}-component-target", "language": language,
        "repo_slug": f"fixtures/{language}-component-reuse", "faulty_revision": revision,
        "path": target_path, "function_name": "target", "class_name": "Target" if language == "java" else "",
    }, outcome)
    assert result["product_fan_in"] == 1
    assert result["product_componentreuse"] == 2
    assert result["project_metric_status_map"]["product_componentreuse"] == "ok_exact_revision"


def test_ambiguous_receiver_type_does_not_select_sole_matching_member(tmp_path: Path) -> None:
    files = {
        "a.py": "class Helper:\n    def act(self):\n        return 1\n",
        "b.py": "class Helper:\n    pass\n",
        "target.py": "def target(helper: Helper):\n    return helper.act()\n",
    }
    repo, revision = create_repo(tmp_path, "ambiguous-receiver", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/ambiguous-receiver",
        requested_revision=revision, language="python", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "ambiguous-receiver-target", "language": "python",
        "repo_slug": "fixtures/ambiguous-receiver", "faulty_revision": revision,
        "path": "target.py", "function_name": "target",
    }, outcome)
    assert result["product_fan_out"] == 0
    assert result["project_metric_status_map"]["product_fan_out"] == "resolved_lower_bound"
    assert result["project_index_diagnostics"]["fan_out_ambiguous_calls"] == 1


def test_tree_sitter_recovery_marks_project_counts_lower_bound(tmp_path: Path) -> None:
    files = {
        "Target.java": "class Target { int target() { return 1; } }\n",
        "Broken.java": "class Broken { void nope( {\n",
    }
    repo, revision = create_repo(tmp_path, "recovery", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/recovery", requested_revision=revision,
        language="java", cache=tmp_path / "cache",
    )
    assert outcome.status == "partial_index"
    assert outcome.diagnostics["parse_status_counts"]["parsed_with_recovery"] == 1
    result = project_metrics_for_row({
        "row_id": "recovery-target", "language": "java",
        "repo_slug": "fixtures/recovery", "faulty_revision": revision,
        "path": "Target.java", "function_name": "target", "class_name": "Target",
    }, outcome)
    assert result["product_fan_in"] == 0
    assert result["project_metric_status_map"]["product_fan_in"] == "resolved_lower_bound"
    assert result["project_metric_status_map"]["class_countclassderived"] == "resolved_lower_bound"


def test_fixed_side_uses_fixed_revision_path_and_snippet(tmp_path: Path) -> None:
    source = """class A:
    def choose(self):
        return 1

class B:
    def choose(self):
        return 2
"""
    repo, revision = create_repo(tmp_path, "fixed-side", {"new.py": source})
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/fixed-side", requested_revision=revision,
        language="python", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "fixed-side-project", "language": "python",
        "repo_slug": "fixtures/fixed-side", "faulty_revision": "deadbeef",
        "fixing_commit_sha": revision, "path": "old.py", "fixed_path": "new.py",
        "function_name": "choose", "fixed_function_name": "choose",
        "fixed_code": "def choose(self):\n    return 2\n",
    }, outcome, "fixed")
    assert result["source_side"] == "fixed"
    assert result["requested_revision"] == revision
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_qualified_name"] == "new.B.choose"
    assert result["matched_enclosing_class_qualified_name"] == "new.B"


def test_nested_python_function_is_not_counted_as_declared_method(tmp_path: Path) -> None:
    source = """class Worker:
    def target(self):
        def local():
            return 1
        return local()
"""
    repo, revision = create_repo(tmp_path, "nested-python", {"worker.py": source})
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/nested-python", requested_revision=revision,
        language="python", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "nested-python-target", "language": "python",
        "repo_slug": "fixtures/nested-python", "faulty_revision": revision,
        "path": "worker.py", "function_name": "target", "class_name": "Worker",
    }, outcome)
    assert result["class_countdeclmethodall"] == 1
    assert result["product_fan_out"] == 1


def test_cpp_out_of_class_definition_links_header_method(tmp_path: Path) -> None:
    files = {
        "include/model.hpp": """namespace demo {
class Base { public: int inherited(int value); };
class Worker : public Base { public: int target(int value); };
}
""",
        "src/model.cpp": """#include \"../include/model.hpp\"
int demo::Base::inherited(int value) { return value; }
int demo::Worker::target(int value) { return inherited(value); }
""",
    }
    repo, revision = create_repo(tmp_path, "cpp-out-of-class", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/cpp-out-of-class",
        requested_revision=revision, language="cpp", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "cpp-out-of-class-target", "language": "cpp",
        "repo_slug": "fixtures/cpp-out-of-class", "faulty_revision": revision,
        "path": "src/model.cpp", "function_name": "target", "class_name": "Worker",
    }, outcome)
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_qualified_name"] == "demo.Worker.target"
    assert result["matched_enclosing_class_qualified_name"] == "demo.Worker"
    assert result["class_countdeclmethodall"] == 2
    assert result["product_fan_out"] == 1


def test_java_qualified_generic_and_interface_bases_resolve_exactly(tmp_path: Path) -> None:
    files = {
        "src/pkg/Base.java": """package pkg;
class Base<T> { int inherited(int value) { return value; } }
""",
        "src/api/Marker.java": """package api;
interface Marker { int mark(int value); }
""",
        "src/demo/Child.java": """package demo;
import api.Marker;
class Child extends pkg.Base<String> implements Marker {
    int target() { return 1; }
}
""",
    }
    repo, revision = create_repo(tmp_path, "java-generic-bases", files)
    outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/java-generic-bases",
        requested_revision=revision, language="java", cache=tmp_path / "cache",
    )
    result = project_metrics_for_row({
        "row_id": "java-generic-child", "language": "java",
        "repo_slug": "fixtures/java-generic-bases", "faulty_revision": revision,
        "path": "src/demo/Child.java", "function_name": "target", "class_name": "Child",
    }, outcome)
    assert result["class_maxinheritancetree"] == 1
    assert result["class_countdeclmethodall"] == 3
    assert result["class_countclasscoupled"] == 0
    assert result["project_metric_status_map"]["class_maxinheritancetree"] == "ok_exact_revision"
    assert result["project_metric_status_map"]["class_countdeclmethodall"] == "ok_exact_revision"
    assert result["project_metric_status_map"]["class_countclasscoupled"] == "ok_exact_revision"


def test_revision_is_exact_and_blob_cache_is_reused(tmp_path: Path) -> None:
    repo, first = create_repo(tmp_path, "history", {
        "target.py": "def target():\n    return 1\n",
        "caller.py": "from target import target\ndef caller():\n    return target()\n",
    })
    cache = tmp_path / "cache"
    first_outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/history", requested_revision=first,
        language="python", cache=cache,
    )
    (repo / "caller.py").write_text("def caller():\n    return 0\n", encoding="utf-8")
    git(repo, "add", "caller.py")
    git(repo, "commit", "-q", "-m", "remove call")
    second = git(repo, "rev-parse", "HEAD")
    second_outcome = build_revision_index(
        repo_path=repo, repo_slug="fixtures/history", requested_revision=second,
        language="python", cache=cache,
    )
    row = {
        "row_id": "history-target", "language": "python",
        "repo_slug": "fixtures/history", "path": "target.py", "function_name": "target",
    }
    first_result = project_metrics_for_row({**row, "faulty_revision": first}, first_outcome)
    second_result = project_metrics_for_row({**row, "faulty_revision": second}, second_outcome)
    assert first_result["product_fan_in"] == 1
    assert second_result["product_fan_in"] == 0
    assert second_outcome.diagnostics["blob_cache_hits"] >= 1
    assert first_outcome.resolved_revision == first
    assert second_outcome.resolved_revision == second


def test_targeted_index_parses_only_discovered_files_and_reuses_query_cache(
    tmp_path: Path,
) -> None:
    files = {
        "target.py": "from helper import helper\ndef target():\n    return helper()\n",
        "helper.py": "def helper():\n    return 1\n",
        "caller.py": "from target import target\ndef caller():\n    return target()\n",
        **{
            f"unrelated_{index}.py": f"def unrelated_{index}():\n    return {index}\n"
            for index in range(30)
        },
    }
    repo, revision = create_repo(tmp_path, "targeted-subset", files)
    row = {
        "row_id": "targeted-row", "language": "python",
        "repo_slug": "fixtures/targeted-subset", "faulty_revision": revision,
        "path": "target.py", "function_name": "target",
    }
    cache = tmp_path / "cache"
    first = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/targeted-subset",
        requested_revision=revision, language="python", rows=[row], cache=cache,
    )
    assert first.index is not None
    assert first.diagnostics["tree_files"] == len(files)
    assert first.diagnostics["parsed_files"] == 3
    result = project_metrics_for_row(row, first)
    assert result["product_fan_in"] == 1
    assert result["product_fan_out"] == 1
    assert result["project_metric_status_map"]["product_fan_in"] == "resolved_lower_bound"
    second = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/targeted-subset",
        requested_revision=revision, language="python", rows=[row], cache=cache,
    )
    assert second.diagnostics["query_cache_hits"] == second.diagnostics["query_count"]
    assert second.diagnostics["blob_cache_hits"] == 3


def test_targeted_partial_clone_uses_git_exact_cached_target_and_local_blobs(
    tmp_path: Path,
) -> None:
    target_source = "def target():\n    return 1\n"
    files = {
        "target.py": target_source,
        "caller.py": "from target import target\ndef caller():\n    return target() + target()\n",
        "unavailable.py": "def unavailable():\n    return 0\n",
    }
    repo, revision = create_repo(tmp_path, "partial-clone-cache-fallback", files)
    target_oid = git(repo, "rev-parse", f"{revision}:target.py")
    unavailable_oid = git(repo, "rev-parse", f"{revision}:unavailable.py")
    target_object = repo / ".git" / "objects" / target_oid[:2] / target_oid[2:]
    unavailable_object = repo / ".git" / "objects" / unavailable_oid[:2] / unavailable_oid[2:]
    removed_dir = tmp_path / "removed-objects"
    removed_dir.mkdir()
    target_object.rename(removed_dir / target_oid)
    unavailable_object.rename(removed_dir / unavailable_oid)
    target_cache = tmp_path / "target-cache.py"
    target_cache.write_text(target_source, encoding="utf-8")
    row = {
        "row_id": "partial-target", "language": "python",
        "repo_slug": "fixtures/partial", "faulty_revision": revision,
        "candidate_path": "target.py", "function_name": "target",
        "faulty_code": target_source, "cache_path": str(target_cache),
        "source_scope": "full_file",
    }
    cache = tmp_path / "project-cache"
    first = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/partial", requested_revision=revision,
        language="python", rows=[row], cache=cache,
    )
    assert first.index is not None
    assert first.diagnostics["verified_target_cache_source_files"] == 1
    assert first.diagnostics["unavailable_revision_source_files"] == 1
    assert first.diagnostics["object_availability"]["unavailable_blob_count"] == 2
    assert first.diagnostics["query_status_counts"] == {"ok": 1}
    result = project_metrics_for_row(row, first)
    assert result["entity_match_status"] == "matched_exact"
    assert result["matched_entity_blob_sha"] == target_oid
    assert result["product_fan_in"] == 1
    assert result["product_componentreuse"] == 2
    assert set(result["project_metric_status_map"].values()) >= {"resolved_lower_bound"}
    assert "unavailable_revision_source_blobs" in first.diagnostics["discovery_incomplete_reasons"]
    second = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/partial", requested_revision=revision,
        language="python", rows=[row], cache=cache,
    )
    assert second.diagnostics["query_cache_hits"] == second.diagnostics["query_count"]


def test_target_cache_blob_mismatch_is_rejected(tmp_path: Path) -> None:
    target_source = "def target():\n    return 1\n"
    repo, revision = create_repo(tmp_path, "partial-clone-mismatch", {"target.py": target_source})
    target_oid = git(repo, "rev-parse", f"{revision}:target.py")
    target_object = repo / ".git" / "objects" / target_oid[:2] / target_oid[2:]
    removed = tmp_path / target_oid
    target_object.rename(removed)
    wrong_cache = tmp_path / "wrong.py"
    wrong_cache.write_text("def target():\n    return 999\n", encoding="utf-8")
    row = {
        "row_id": "mismatch", "language": "python", "repo_slug": "fixtures/mismatch",
        "faulty_revision": revision, "candidate_path": "target.py",
        "function_name": "target", "cache_path": str(wrong_cache), "source_scope": "full_file",
    }
    outcome = build_targeted_revision_index(
        repo_path=repo, repo_slug="fixtures/mismatch", requested_revision=revision,
        language="python", rows=[row], cache=tmp_path / "cache",
    )
    assert outcome.diagnostics["verified_target_cache_source_files"] == 0
    assert outcome.diagnostics["target_source_overrides"]["target_cache_status_counts"] == {
        "git_blob_oid_mismatch": 1
    }
    result = project_metrics_for_row(row, outcome)
    assert result["entity_match_status"] == "target_source_unavailable"
    assert all(value is None for value in (result[metric] for metric in PROJECT_METRICS))


def test_cli_manifest_and_resume(tmp_path: Path) -> None:
    repo, revision = create_repo(tmp_path, "cli-python", PYTHON_FILES)
    request = {
        "row_id": "cli-row", "language": "python", "repo_slug": "fixtures/cli",
        "faulty_revision": revision, "path": "worker.py",
        "function_name": "target", "class_name": "Worker",
    }
    input_path = tmp_path / "requests.jsonl"
    input_path.write_text(json.dumps(request) + "\n", encoding="utf-8")
    status_path = tmp_path / "repositories.parquet"
    pd.DataFrame([{
        "repo_slug": "fixtures/cli", "status": "cloned",
        "repo_cache_path": str(repo),
    }]).to_parquet(status_path, index=False)
    output_dir = tmp_path / "output"
    command = [
        sys.executable, str(SCRIPTS / "project_source_index.py"),
        "--input", str(input_path), "--repository-status", str(status_path),
        "--cache-dir", str(tmp_path / "cache"), "--output-dir", str(output_dir),
        "--limit-revisions", "1",
    ]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    summary = json.loads(first.stdout)
    assert summary["rows_processed"] == 1
    manifest = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
    assert manifest["componentreuse_policy"] == "cross_language_incoming_resolved_call_reference_sites"
    assert manifest["signature"]["allow_promisor_fetch"] is False
    validation_report = tmp_path / "project_validation.json"
    validation = subprocess.run([
        sys.executable, str(SCRIPTS / "validate_project_metric_shards.py"),
        str(output_dir), "--report", str(validation_report),
    ], check=True, capture_output=True, text=True)
    assert json.loads(validation.stdout)["valid"] is True
    second = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(second.stdout)["rows_skipped_completed"] == 1
