from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import resolve_sources_from_repositories as resolver  # noqa: E402


def git(
    directory: Path,
    *arguments: str,
    environment: dict[str, str] | None = None,
) -> str:
    result = subprocess.run(
        ["git", "-C", str(directory), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        text=True,
    )
    return result.stdout.strip()


def commit(directory: Path, message: str, timestamp: str) -> str:
    git(directory, "add", "-A")
    environment = os.environ.copy()
    environment.update(
        {
            "GIT_AUTHOR_NAME": "Resolver Test",
            "GIT_AUTHOR_EMAIL": "resolver@example.com",
            "GIT_COMMITTER_NAME": "Resolver Test",
            "GIT_COMMITTER_EMAIL": "resolver@example.com",
            "GIT_AUTHOR_DATE": timestamp,
            "GIT_COMMITTER_DATE": timestamp,
        }
    )
    git(directory, "commit", "-m", message, environment=environment)
    return git(directory, "rev-parse", "HEAD")


@pytest.fixture()
def source_fixture(tmp_path: Path) -> dict[str, object]:
    work = tmp_path / "work"
    work.mkdir()
    git(work, "init", "-b", "main")
    git(work, "config", "user.name", "Resolver Test")
    git(work, "config", "user.email", "resolver@example.com")
    source_directory = work / "src"
    source_directory.mkdir()
    old_path = source_directory / "old.py"
    old_bytes = (
        b"def target(value):\n"
        b"    first = value + 1\n"
        b"    second = first * 2\n"
        b"    third = second - 3\n"
        b"    fourth = third + 4\n"
        b"    fifth = fourth * 5\n"
        b"    sixth = fifth - 6\n"
        b"    seventh = sixth + 7\n"
        b"    eighth = seventh * 8\n"
        b"    ninth = eighth - 9\n"
        b"    return ninth\n"
    )
    old_path.write_bytes(old_bytes)
    notes = work / "notes"
    notes.mkdir()
    (notes / "old.txt").write_text(
        "alpha beta gamma delta epsilon\n" * 20, encoding="utf-8"
    )
    first = commit(work, "add old path", "2024-01-01T00:00:00+00:00")

    git(work, "mv", "src/old.py", "src/new.py")
    new_bytes = old_bytes.replace(b"first = value + 1", b"first = value + 2")
    (source_directory / "new.py").write_bytes(new_bytes)
    (notes / "old.txt").unlink()
    (notes / "new.txt").write_text(
        "one two three four five six seven\n" * 20, encoding="utf-8"
    )
    second = commit(work, "rename and adjust source", "2024-01-02T00:00:00+00:00")

    git(work, "rm", "src/new.py")
    # A future HEAD attribute blob is intentionally absent from the partial
    # clone. Rename detection at the earlier fixing edge must compare raw blobs
    # without trying to lazy-fetch this unrelated object.
    (work / ".gitattributes").write_text("*.py diff=python\n", encoding="utf-8")
    third = commit(work, "delete source after fix", "2024-01-03T00:00:00+00:00")

    origin = tmp_path / "origin.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(origin)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    git(origin, "config", "uploadpack.allowFilter", "true")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(origin, "config", "uploadpack.allowReachableSHA1InWant", "true")

    repository_cache = tmp_path / "repositories"
    repository_cache.mkdir()
    partial = repository_cache / "synthetic__repo.git"
    subprocess.run(
        [
            "git", "clone", "--bare", "--filter=blob:none", "--no-tags",
            f"file://{origin}", str(partial),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert git(partial, "config", "--get", "remote.origin.promisor") == "true"
    return {
        "tmp": tmp_path,
        "work": work,
        "origin": origin,
        "repository_cache": repository_cache,
        "partial": partial,
        "first": first,
        "second": second,
        "third": third,
        "old_bytes": old_bytes,
        "new_bytes": new_bytes,
    }


def request(
    request_id: str,
    faulty_revision: str,
    fixing_commit: str,
    path: str,
) -> dict[str, object]:
    return {
        "source_request_id": request_id,
        "language": "python",
        "repo_url": "https://github.com/synthetic/repo",
        "repo_slug": "synthetic/repo",
        "fixing_commit_sha": fixing_commit,
        "faulty_revision": faulty_revision,
        "faulty_revision_kind": "synthetic_test",
        "path": path,
    }


def test_bulk_repository_resolution_is_exact_resumable_and_rename_safe(
    source_fixture: dict[str, object],
) -> None:
    root = Path(source_fixture["tmp"])
    requests = pd.DataFrame(
        [
            request("direct-parent", f"{source_fixture['third']}^", str(source_fixture["third"]), "src/new.py"),
            request("rename-recovery", str(source_fixture["first"]), str(source_fixture["second"]), "src/new.py"),
            request("missing-terminal", str(source_fixture["first"]), str(source_fixture["second"]), "src/missing.py"),
        ]
    )
    request_path = root / "requests.parquet"
    requests.to_parquet(request_path, index=False)
    repo_status_path = root / "repositories.parquet"
    pd.DataFrame(
        [
            {
                "repo_slug": "synthetic/repo",
                "repo_url": "https://github.com/synthetic/repo",
                "status": "cloned",
                "repo_cache_path": str(Path(source_fixture["partial"])),
            }
        ]
    ).to_parquet(repo_status_path, index=False)

    source_cache = root / "source_files"
    direct_destination = resolver.source_cache_path(source_cache, requests.iloc[0].to_dict())
    direct_destination.parent.mkdir(parents=True)
    direct_destination.write_bytes(bytes(source_fixture["new_bytes"]))
    original_mtime = direct_destination.stat().st_mtime_ns
    events_path = root / "events.jsonl"
    old_event = {
        **requests.iloc[0].to_dict(),
        "status": "downloaded",
        "bytes": len(source_fixture["new_bytes"]),
        "sha256": hashlib.sha256(source_fixture["new_bytes"]).hexdigest(),
        "cache_path": str(direct_destination),
    }
    events_path.write_text(json.dumps(old_event) + "\n", encoding="utf-8")
    status_path = root / "status.parquet"
    manifest_path = root / "manifest.json"
    lock_path = root / "resolver.lock"
    arguments = [
        "--input", str(request_path),
        "--repository-status", str(repo_status_path),
        "--repository-cache", str(source_fixture["repository_cache"]),
        "--source-cache", str(source_cache),
        "--events", str(events_path),
        "--status", str(status_path),
        "--manifest", str(manifest_path),
        "--lock", str(lock_path),
        "--repo-slug", "synthetic/repo",
        "--fetch-batch-size", "16",
        "--read-batch-bytes", "1048576",
    ]
    assert resolver.main(arguments) == 0

    status = pd.read_parquet(status_path).set_index("source_request_id")
    direct = status.loc["direct-parent"]
    assert direct.status == "repository_verified_existing_cache"
    assert direct.resolved_revision == source_fixture["second"]
    assert direct.resolved_path == "src/new.py"
    assert direct.path_resolution == "direct_historical_path"
    assert direct_destination.read_bytes() == source_fixture["new_bytes"]
    assert direct_destination.stat().st_mtime_ns == original_mtime

    renamed = status.loc["rename-recovery"]
    assert renamed.status == "repository_blob_written"
    assert renamed.resolved_revision == source_fixture["first"]
    assert renamed.resolved_path == "src/old.py"
    assert renamed.path_resolution == "first_parent_rename_recovery"
    renamed_path = resolver.event_cache_path(renamed.cache_path)
    assert renamed_path.read_bytes() == source_fixture["old_bytes"]
    steps = json.loads(renamed.recovery_steps_json)
    assert steps[-1]["new_path"] == "src/new.py"
    assert steps[-1]["old_path"] == "src/old.py"
    assert steps[-1]["method"] == "git_similarity_rename_50pct"

    missing = status.loc["missing-terminal"]
    assert missing.status == "historical_path_not_found"
    assert bool(missing.terminal) is True
    assert bool(missing.retryable) is False
    assert missing.error_code == "no_safe_rename_edge"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    batches = manifest["repository_stats"]["synthetic/repo"]["fetch_batches"]
    assert batches
    assert all(batch["requested_objects"] <= 16 for batch in batches)
    assert all(batch["returncode"] == 0 for batch in batches)
    assert manifest["invariants"]["git_no_lazy_fetch"] is True
    assert manifest["invariants"]["missing_objects_fetched_with_git_fetch_stdin"] is True

    event_count = len(events_path.read_text(encoding="utf-8").splitlines())
    assert resolver.main(arguments) == 0
    assert len(events_path.read_text(encoding="utf-8").splitlines()) == event_count


def test_path_and_revision_validation_rejects_unsafe_values(source_fixture: dict[str, object]) -> None:
    repository = resolver.GitRepository(Path(source_fixture["partial"]))
    unsafe_path = request(
        "unsafe-path", str(source_fixture["first"]), str(source_fixture["second"]), "../secret.py"
    )
    outcome = resolver.plan_request(
        repository, unsafe_path, max_rename_walk=8, max_rename_candidates=8
    )
    assert isinstance(outcome, resolver.PlanError)
    assert outcome.status == "unsafe_path"
    unsafe_revision = request(
        "unsafe-revision", "HEAD;touch-pwned", str(source_fixture["second"]), "src/new.py"
    )
    outcome = resolver.plan_request(
        repository, unsafe_revision, max_rename_walk=8, max_rename_candidates=8
    )
    assert isinstance(outcome, resolver.PlanError)
    assert outcome.status == "invalid_revision"


def test_fixed_observation_recovers_forward_rename_and_terminalizes_exact_deletion(
    source_fixture: dict[str, object],
) -> None:
    repository = resolver.GitRepository(Path(source_fixture["origin"]))
    renamed = request(
        "fixed-forward-rename", str(source_fixture["second"]),
        str(source_fixture["second"]), "src/old.py",
    )
    outcome = resolver.plan_request(
        repository, renamed, max_rename_walk=4096, max_rename_candidates=4096
    )
    assert isinstance(outcome, resolver.SourcePlan)
    assert outcome.resolved_revision == source_fixture["second"]
    assert outcome.resolved_path == "src/new.py"
    assert outcome.path_resolution == "fixing_edge_forward_rename_recovery"
    assert outcome.recovery_steps[-1]["method"] == "git_similarity_forward_rename_50pct"

    deleted = request(
        "fixed-deletion", str(source_fixture["third"]),
        str(source_fixture["third"]), "src/new.py",
    )
    outcome = resolver.plan_request(
        repository, deleted, max_rename_walk=4096, max_rename_candidates=4096
    )
    assert isinstance(outcome, resolver.PlanError)
    assert outcome.status == "historical_path_not_found"
    assert outcome.error_code == "source_deleted_at_observation"
    assert outcome.terminal is True


def test_terminal_materialization_failure_is_auditable_and_idempotent(
    source_fixture: dict[str, object],
) -> None:
    root = Path(source_fixture["tmp"])
    request_path = root / "failed-requests.parquet"
    pd.DataFrame([
        request(
            "unavailable-source", str(source_fixture["first"]),
            str(source_fixture["second"]), "src/old.py",
        )
    ]).to_parquet(request_path, index=False)
    repository_status = root / "failed-repository-status.parquet"
    pd.DataFrame([{
        "repo_slug": "synthetic/repo", "status": "clone_failed",
        "error": "synthetic terminal clone failure",
    }]).to_parquet(repository_status, index=False)
    events = root / "failed-events.jsonl"
    status = root / "failed-status.parquet"
    manifest = root / "failed-manifest.json"
    arguments = [
        "--input", str(request_path), "--repository-status", str(repository_status),
        "--repository-cache", str(source_fixture["repository_cache"]),
        "--source-cache", str(root / "failed-source-cache"),
        "--events", str(events), "--status", str(status),
        "--manifest", str(manifest), "--lock", str(root / "failed.lock"),
        "--repo-slug", "synthetic/repo",
    ]
    assert resolver.main(arguments) == 0
    row = pd.read_parquet(status).iloc[0]
    assert row.status == "repository_materialization_failed"
    assert row.error_code == "repository_materialization_clone_failed"
    assert bool(row.terminal) is True
    assert bool(row.retryable) is False
    lines = events.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert resolver.main(arguments) == 0
    assert events.read_text(encoding="utf-8").splitlines() == lines


def test_repository_exception_is_retryable_and_recovers_on_resume(
    source_fixture: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(source_fixture["tmp"])
    request_path = root / "retry-requests.parquet"
    pd.DataFrame([
        request(
            "retry-source", str(source_fixture["first"]),
            str(source_fixture["second"]), "src/old.py",
        )
    ]).to_parquet(request_path, index=False)
    repository_status = root / "retry-repository-status.parquet"
    pd.DataFrame([{
        "repo_slug": "synthetic/repo", "status": "cloned",
        "repo_cache_path": str(source_fixture["partial"]),
    }]).to_parquet(repository_status, index=False)
    events = root / "retry-events.jsonl"
    status = root / "retry-status.parquet"
    arguments = [
        "--input", str(request_path), "--repository-status", str(repository_status),
        "--repository-cache", str(source_fixture["repository_cache"]),
        "--source-cache", str(root / "retry-source-cache"),
        "--events", str(events), "--status", str(status),
        "--manifest", str(root / "retry-manifest.json"),
        "--lock", str(root / "retry.lock"), "--repo-slug", "synthetic/repo",
    ]
    original = resolver.process_repository

    def fail_attempt(*args: object, **kwargs: object):
        raise resolver.GitFailure("synthetic transient repository failure")

    monkeypatch.setattr(resolver, "process_repository", fail_attempt)
    assert resolver.main(arguments) == 0
    failed = pd.read_parquet(status).iloc[0]
    assert failed.status == "repository_resolver_failed"
    assert failed.error_code == "repository_processing_exception"
    assert bool(failed.terminal) is False
    assert bool(failed.retryable) is True

    monkeypatch.setattr(resolver, "process_repository", original)
    assert resolver.main(arguments) == 0
    recovered = pd.read_parquet(status).iloc[0]
    assert recovered.status == "repository_blob_written"
    assert resolver.event_cache_path(recovered.cache_path).read_bytes() == source_fixture["old_bytes"]
    assert len(events.read_text(encoding="utf-8").splitlines()) == 2


def test_compaction_normalizes_legacy_null_and_new_boolean_statuses(tmp_path: Path) -> None:
    requests = pd.DataFrame([
        request("legacy-null", "a" * 40, "b" * 40, "src/a.py"),
        request("new-bool", "c" * 40, "d" * 40, "src/b.py"),
    ])
    state = {
        "legacy-null": {
            **requests.iloc[0].to_dict(), "status": "failed",
            "terminal": "", "retryable": "", "attempts": "1", "bytes": "0",
            "http_status": "404",
        },
        "new-bool": {
            **requests.iloc[1].to_dict(), "status": "repository_resolver_failed",
            "terminal": False, "retryable": True, "attempts": 0, "bytes": 0,
            "http_status": 0,
        },
    }
    destination = tmp_path / "mixed-status.parquet"
    compact = resolver.compact_status(requests, state, destination)
    loaded = pd.read_parquet(destination).set_index("source_request_id")
    assert compact.retryable.dtype == bool
    assert compact.terminal.dtype == bool
    assert bool(loaded.loc["legacy-null", "retryable"]) is False
    assert bool(loaded.loc["new-bool", "retryable"]) is True
    assert loaded.attempts.dtype.kind in {"i", "u"}
