from __future__ import annotations

import json
import hashlib
import dataclasses
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import process_metrics as pm  # noqa: E402


def run_git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    return result.stdout.strip()


def commit(repo: Path, message: str, date: str, name: str, email: str) -> str:
    run_git(repo, "add", "-A")
    environment = os.environ.copy()
    environment.update(
        {
            "GIT_AUTHOR_NAME": name,
            "GIT_AUTHOR_EMAIL": email,
            "GIT_COMMITTER_NAME": name,
            "GIT_COMMITTER_EMAIL": email,
            "GIT_AUTHOR_DATE": date,
            "GIT_COMMITTER_DATE": date,
        }
    )
    run_git(repo, "commit", "-m", message, env=environment)
    return run_git(repo, "rev-parse", "HEAD")


def test_union_contract_contains_exact_process_metric_set() -> None:
    pm.validate_metric_contract(pm.DEFAULT_METRIC_CONTRACT)
    assert len(pm.PROCESS_METRICS) == 25
    assert len(set(pm.PROCESS_METRICS)) == 25


def test_physical_line_unit_splits_only_lf_and_preserves_other_raw_separators() -> None:
    assert pm.split_physical_lines("a\vb\fc\u0085d\r\ne\n") == [
        "a\vb\fc\u0085d\r", "e",
    ]
    added, deleted, _ = pm.line_diff("a\vb\n", "a\vc\n")
    assert (added, deleted) == (1, 1)


def test_published_formula_audit_covers_all_25_metrics_once() -> None:
    audit = (
        pm.EXPERIMENT / "results/validation/process_metric_formula_audit_20260813.md"
    ).read_text(encoding="utf-8")
    audited = re.findall(r"^\| `(process_[a-z0-9_]+)` \|", audit, flags=re.MULTILINE)
    assert len(audited) == 25
    assert set(audited) == set(pm.PROCESS_METRICS)


@pytest.fixture()
def history_repo(tmp_path: Path) -> dict[str, object]:
    work = tmp_path / "work"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Test User")
    run_git(work, "config", "user.email", "test@example.com")
    source = work / "src"
    source.mkdir()
    old_path = source / "old.py"
    old_path.write_text(
        "def target(x):\n"
        "    y = x + 1\n"
        "    return y\n",
        encoding="utf-8",
    )
    (work / ".mailmap").write_text(
        "Alice Canon <alice@example.com> <alice-old@example.com>\n"
        "Alice Canon <alice@example.com> <alice-new@example.com>\n",
        encoding="utf-8",
    )
    first = commit(
        work, "initial implementation", "2024-01-01T00:00:00+00:00",
        "Alice Old", "alice-old@example.com",
    )
    old_path.write_text(
        "def target(x):\n"
        "    y = x + 2\n"
        "    return y\n",
        encoding="utf-8",
    )
    second = commit(
        work, "fix target bug", "2024-01-03T00:00:00+00:00",
        "Alice New", "alice-new@example.com",
    )
    run_git(work, "mv", "src/old.py", "src/new.py")
    observation_source = (
        "def target(x):\n"
        "    y = x + 2\n"
        "    if y > 5:\n"
        "        y -= 1\n"
        "    return y\n"
    )
    (source / "new.py").write_text(observation_source, encoding="utf-8")
    observation = commit(
        work, "rename module and adjust target", "2024-02-01T00:00:00+00:00",
        "Bob", "bob@example.com",
    )
    (source / "new.py").write_text(
        observation_source.replace("    return y\n", "    y += 100\n    return y\n"),
        encoding="utf-8",
    )
    future = commit(
        work, "fix future bug", "2024-03-01T00:00:00+00:00",
        "Future Author", "future@example.com",
    )
    bare = tmp_path / "repo.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    return {
        "work": work,
        "bare": bare,
        "first": first,
        "second": second,
        "observation": observation,
        "future": future,
        "source": observation_source,
    }


@pytest.mark.parametrize(
    ("language", "path", "source", "function_name", "class_name", "expected"),
    [
        (
            "c", "sample.c", "int add(int a, int b) {\n  return a + b;\n}\n",
            "add", "", "add",
        ),
        (
            "cpp", "sample.cpp",
            "class Box { public: int size() const; };\nint Box::size() const { return 1; }\n",
            "Box::size()", "Box", "size",
        ),
        (
            "java", "Box.java",
            "class Box {\n  int size() {\n    return 1;\n  }\n}\n",
            "Box.size()", "Box", "size",
        ),
        (
            "python", "sample.py",
            "class Box:\n    def size(self):\n        return 1\n",
            "Box.size", "Box", "size",
        ),
    ],
)
def test_entity_locator_supports_all_languages(
    language: str,
    path: str,
    source: str,
    function_name: str,
    class_name: str,
    expected: str,
) -> None:
    candidates, _ = pm.entity_candidates(source, language, path)
    candidate, method = pm.select_observation_candidate(
        candidates, function_name, class_name, ""
    )
    assert candidate is not None, (method, candidates)
    assert candidate.name == expected
    assert candidate.start_line <= candidate.end_line


def test_cutoff_churn_mailmap_and_rename_on_bare_repo(history_repo: dict[str, object]) -> None:
    observation = str(history_repo["observation"])
    row = {
        "row_id": "synthetic-row",
        "repo_slug": "synthetic/repo",
        "faulty_revision": observation,
        "faulty_revision_kind": "explicit_faulty_sha",
        "path": "src/new.py",
        "function_name": "target",
        "class_name": "",
        "language": "python",
        "faulty_code": str(history_repo["source"]),
        "faulty_code_sha256": "",
    }
    analyzer = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS)
    )
    result, evidence = analyzer.analyze(row)
    assert result["process_status"] == "ok"
    assert result["process_observation_commit"] == observation
    assert result["process_total_commits"] == 3
    assert result["process_commits_count"] == 3
    assert result["process_distinct_commit_names"] == 3
    assert result["process_fix_commits"] == 1
    assert result["process_bug_density"] == pytest.approx(1 / 3)
    assert result["process_age_days"] == 31
    assert result["process_change_pattern_count"] == 2
    assert result["process_method_churn_added"] == 6
    assert result["process_method_churn_deleted"] == 1
    assert result["process_total_method_churn"] == 7
    assert result["process_total_codechurn"] == 7
    assert result["process_avg_codechurn"] == pytest.approx(7 / 3)
    assert result["process_max_codechurn"] == 3
    assert result["process_commit_churn_added"] == 6
    assert result["process_commit_churn_deleted"] == 1
    assert result["process_total_modified_statements"] == 5
    assert result["process_distinct_authors"] == 2
    assert result["process_avg_commits_per_author"] == pytest.approx(1.5)
    assert result["process_avg_code_churn_per_author"] == pytest.approx(3.5)
    assert result["process_avg_code_churn_per_author_released"] == pytest.approx(7 / 3)
    assert result["process_avg_code_churn_per_author_released_status"] == "ok"
    assert result["process_avg_developer_experience"] == pytest.approx(0.4545)
    touch_shas = {item["commit"] for item in evidence["touch_commits"]}
    assert touch_shas == {
        history_repo["first"], history_repo["second"], history_repo["observation"]
    }
    assert history_repo["future"] not in touch_shas
    assert any(
        item["status"] == "file_rename_edge_validated"
        for item in evidence["rename_segments"]
    )
    assert any(
        str(item.get("old_match", "")).startswith("validated_file_rename_edge:")
        for item in evidence["path_replay_trace"]
    )
    alice_identities = {
        item["identity"] for raw, item in evidence["author_aliases"].items() if raw.startswith("Alice")
    }
    assert alice_identities == {"email:alice@example.com"}


def test_path_replay_matches_line_history_on_rename_fixture(
    history_repo: dict[str, object],
) -> None:
    row = {
        "row_id": "replay-row", "repo_slug": "synthetic/repo",
        "faulty_revision": history_repo["observation"],
        "faulty_revision_kind": "explicit_faulty_sha", "path": "src/new.py",
        "function_name": "target", "class_name": "", "language": "python",
        "faulty_code": history_repo["source"], "faulty_code_sha256": "",
    }
    baseline, baseline_evidence = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS),
        history_mode="line",
    ).analyze(row)
    replay, replay_evidence = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS),
        history_mode="path-replay",
    ).analyze(row)
    assert replay["process_status"] == baseline["process_status"] == "ok", (
        replay["process_status_detail"], replay_evidence
    )
    assert {metric: replay[metric] for metric in pm.PROCESS_METRICS} == {
        metric: baseline[metric] for metric in pm.PROCESS_METRICS
    }, (replay_evidence["touch_commits"], baseline_evidence["touch_commits"],
        replay_evidence.get("path_replay_trace"))
    assert [item["commit"] for item in replay_evidence["touch_commits"]] == [
        item["commit"] for item in baseline_evidence["touch_commits"]
    ]
    assert history_repo["future"] not in {
        item["commit"] for item in replay_evidence["touch_commits"]
    }


def test_path_replay_stops_at_reintroduction_and_skips_unrelated_file_edits(
    tmp_path: Path,
) -> None:
    work = tmp_path / "reintroduced"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Test User")
    run_git(work, "config", "user.email", "test@example.com")
    source = work / "sample.py"

    def write_and_commit(text: str, message: str, day: int) -> str:
        source.write_text(text, encoding="utf-8")
        return commit(
            work, message, f"2024-01-{day:02d}T00:00:00+00:00",
            "Test User", "test@example.com",
        )

    old_add = write_and_commit(
        "def helper():\n    return 1\n\ndef target():\n    return 10\n",
        "old target incarnation", 1,
    )
    write_and_commit("def helper():\n    return 1\n", "remove old target", 2)
    unrelated_before = write_and_commit(
        "def helper():\n    return 2\n", "unrelated helper edit", 3,
    )
    reintroduced = write_and_commit(
        "def helper():\n    return 2\n\ndef target():\n    return 20\n",
        "new target incarnation", 4,
    )
    observation = write_and_commit(
        "def helper():\n    return 3\n\ndef target():\n    return 20\n",
        "unrelated edit after target", 5,
    )
    bare = tmp_path / "reintroduced.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    row = {
        "row_id": "reintroduced-row", "repo_slug": "synthetic/reintroduced",
        "faulty_revision": observation, "path": "sample.py",
        "function_name": "target", "class_name": "", "language": "python",
        "faulty_code": "def target():\n    return 20\n", "faulty_code_sha256": "",
    }
    baseline, baseline_evidence = pm.ProcessAnalyzer(
        bare, pm.sha256_file(pm.DEFAULT_SEMANTICS), history_mode="line",
    ).analyze(row)
    replay, replay_evidence = pm.ProcessAnalyzer(
        bare, pm.sha256_file(pm.DEFAULT_SEMANTICS), history_mode="path-replay",
    ).analyze(row)
    assert replay["process_status"] == baseline["process_status"] == "ok", (
        replay["process_status_detail"], replay_evidence
    )
    assert replay["process_total_commits"] == baseline["process_total_commits"] == 1, (
        replay["process_total_commits"], baseline["process_total_commits"],
        replay_evidence.get("path_replay_trace"),
        [item["commit"] for item in baseline_evidence["touch_commits"]],
    )
    assert {item["commit"] for item in replay_evidence["touch_commits"]} == {
        reintroduced
    }
    assert old_add not in {item["commit"] for item in replay_evidence["touch_commits"]}
    assert unrelated_before not in {
        item["commit"] for item in replay_evidence["touch_commits"]
    }


def test_path_replay_and_line_history_agree_across_a_clean_merge(
    tmp_path: Path,
) -> None:
    work = tmp_path / "merge"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Test User")
    run_git(work, "config", "user.email", "test@example.com")
    source = work / "sample.py"
    source.write_text("def target():\n    return 1\n", encoding="utf-8")
    first = commit(
        work, "initial", "2024-01-01T00:00:00+00:00", "Test", "test@example.com"
    )
    run_git(work, "switch", "-c", "feature")
    source.write_text("def target():\n    return 2\n", encoding="utf-8")
    feature = commit(
        work, "feature change", "2024-01-02T00:00:00+00:00", "Test", "test@example.com"
    )
    run_git(work, "switch", "main")
    source.write_text("x = 1\n\ndef target():\n    return 1\n", encoding="utf-8")
    commit(
        work, "unrelated main edit", "2024-01-03T00:00:00+00:00", "Test", "test@example.com"
    )
    environment = os.environ.copy()
    environment.update({
        "GIT_AUTHOR_DATE": "2024-01-04T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2024-01-04T00:00:00+00:00",
    })
    run_git(work, "merge", "--no-ff", "feature", "-m", "merge feature", env=environment)
    observation = run_git(work, "rev-parse", "HEAD")
    bare = tmp_path / "merge.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    row = {
        "row_id": "merge-row", "repo_slug": "synthetic/merge",
        "faulty_revision": observation, "path": "sample.py",
        "function_name": "target", "class_name": "", "language": "python",
        "faulty_code": "def target():\n    return 2\n", "faulty_code_sha256": "",
    }
    baseline, baseline_evidence = pm.ProcessAnalyzer(
        bare, pm.sha256_file(pm.DEFAULT_SEMANTICS), history_mode="line",
    ).analyze(row)
    replay, replay_evidence = pm.ProcessAnalyzer(
        bare, pm.sha256_file(pm.DEFAULT_SEMANTICS), history_mode="path-replay",
    ).analyze(row)
    assert replay["process_status"] == baseline["process_status"] == "ok", (
        replay["process_status_detail"], replay_evidence,
    )
    assert {metric: replay[metric] for metric in pm.PROCESS_METRICS} == {
        metric: baseline[metric] for metric in pm.PROCESS_METRICS
    }, (replay_evidence["touch_commits"], baseline_evidence["touch_commits"],
        replay_evidence.get("path_replay_trace"))
    assert {item["commit"] for item in replay_evidence["touch_commits"]} == {
        item["commit"] for item in baseline_evidence["touch_commits"]
    } == {first, feature}


def test_exact_observation_and_history_caches_do_not_change_scope(
    history_repo: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_row = {
        "row_id": "cache-a", "repo_slug": "synthetic/repo",
        "faulty_revision": history_repo["observation"], "path": "src/new.py",
        "function_name": "target", "class_name": "", "language": "python",
        "faulty_code": history_repo["source"], "faulty_code_sha256": "",
    }
    second_row = {**first_row, "row_id": "cache-b", "function_name": "another"}
    assert pm.request_id(first_row) != pm.request_id(second_row)
    assert pm.observation_group_id(first_row) == pm.observation_group_id(second_row)

    analyzer = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS)
    )
    parser_calls = 0
    original_parser = pm.entity_candidates

    def counted_parser(content: str, language: str, path: str):
        nonlocal parser_calls
        parser_calls += 1
        return original_parser(content, language, path)

    monkeypatch.setattr(pm, "entity_candidates", counted_parser)
    content = str(history_repo["source"])
    first_candidates = analyzer.candidates(content, "python", "src/new.py")
    second_candidates = analyzer.candidates(content, "python", "src/new.py")
    assert first_candidates == second_candidates
    assert parser_calls == 1

    git_log_l_calls = 0
    original_git = analyzer.repo.git

    def counted_git(*arguments: str, timeout: int = pm.GIT_TIMEOUT_SECONDS) -> str:
        nonlocal git_log_l_calls
        if arguments and arguments[0] == "log" and "-L" in arguments:
            git_log_l_calls += 1
        return original_git(*arguments, timeout=timeout)

    monkeypatch.setattr(analyzer.repo, "git", counted_git)
    revision = str(history_repo["observation"])
    assert analyzer.repo.line_history(revision, "src/new.py", 1, 5)
    assert analyzer.repo.line_history(revision, "src/new.py", 1, 5)
    assert git_log_l_calls == 1
    assert analyzer.repo.line_history(revision, "src/new.py", 2, 5)
    assert git_log_l_calls == 2


def test_observation_blob_is_read_only_after_explicit_history_prefetch(
    history_repo: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyzer = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS),
        history_mode="path-replay",
    )
    row = {
        "row_id": "prefetch-order", "repo_slug": "synthetic/repo",
        "faulty_revision": history_repo["observation"], "path": "src/new.py",
        "function_name": "target", "class_name": "", "language": "python",
        "faulty_code": history_repo["source"], "faulty_code_sha256": "",
    }
    prefetched = False
    original_prefetch = analyzer.prefetch_history_blobs
    original_blobs = analyzer.repo.blobs_by_oid

    def ordered_prefetch(observation: str, paths: list[str]):
        nonlocal prefetched
        value = original_prefetch(observation, paths)
        prefetched = True
        return value

    def guarded_blobs(oids: list[str]):
        assert prefetched, "raw observation bytes were requested before explicit prefetch"
        return original_blobs(oids)

    monkeypatch.setattr(analyzer, "prefetch_history_blobs", ordered_prefetch)
    monkeypatch.setattr(analyzer.repo, "blobs_by_oid", guarded_blobs)
    result, evidence = analyzer.analyze(row)
    assert result["process_status"] == "ok", evidence


def test_persistent_path_history_cache_is_exact_and_recovers_from_truncation(
    history_repo: dict[str, object], tmp_path: Path,
) -> None:
    cache = tmp_path / "path-history-cache"
    revision = str(history_repo["observation"])
    first = pm.GitRepository(
        Path(history_repo["bare"]), cache, "synthetic/repo"
    )
    expected = first.path_history(revision, "src/new.py")
    assert first.path_history_cache_misses == 1
    assert history_repo["future"] not in expected

    second = pm.GitRepository(
        Path(history_repo["bare"]), cache, "synthetic/repo"
    )
    original_git = second.git

    def no_history_recomputation(*arguments: str, timeout: int = pm.GIT_TIMEOUT_SECONDS) -> str:
        if arguments and arguments[0] == "log":
            raise AssertionError("persistent cache miss")
        return original_git(*arguments, timeout=timeout)

    second.git = no_history_recomputation  # type: ignore[method-assign]
    assert second.path_history(revision, "src/new.py") == expected
    assert second.path_history_cache_hits == 1

    cache_record = next(cache.rglob("*.json"))
    cache_record.write_text("{truncated", encoding="utf-8")
    third = pm.GitRepository(
        Path(history_repo["bare"]), cache, "synthetic/repo"
    )
    assert third.path_history(revision, "src/new.py") == expected
    assert third.path_history_cache_misses == 1


def test_exact_cutoff_prime_never_derives_older_raw_history_from_later_cutoff(
    history_repo: dict[str, object], tmp_path: Path,
) -> None:
    analyzer = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS),
        history_mode="path-replay", history_cache_dir=tmp_path / "raw-cache",
        cache_namespace="synthetic/repo",
    )
    stats = analyzer.repo.prime_raw_path_histories(
        [str(history_repo["observation"]), str(history_repo["future"])],
        "src/new.py",
    )
    assert stats["observations"] == 2
    assert stats["exact_cutoffs"] == 2
    assert "maximal_cutoffs" not in stats
    assert stats["derived"] == 0
    assert stats["cross_cutoff_derivation_disabled"] is True
    older = analyzer.repo.raw_path_history(
        str(history_repo["observation"]), "src/new.py"
    )
    newer = analyzer.repo.raw_path_history(
        str(history_repo["future"]), "src/new.py"
    )
    assert history_repo["future"] not in {item.info.sha for item in older}
    assert history_repo["future"] in {item.info.sha for item in newer}
    assert (tmp_path / "raw-cache" / "raw-v7").is_dir()

    fresh = pm.GitRepository(
        Path(history_repo["bare"]), tmp_path / "raw-cache", "synthetic/repo"
    )
    original_git_bytes = fresh.git_bytes

    def no_raw_log(*arguments: str, timeout: int = pm.GIT_TIMEOUT_SECONDS) -> bytes:
        if arguments and arguments[0] == "log":
            raise AssertionError("persistent raw history cache miss")
        return original_git_bytes(*arguments, timeout=timeout)

    fresh.git_bytes = no_raw_log  # type: ignore[method-assign]
    assert fresh.raw_path_history(
        str(history_repo["future"]), "src/new.py"
    ) == newer

    # A syntactically valid cache edit is not authoritative without the signed
    # canonical payload hash.
    future_cache = next(
        path for path in (tmp_path / "raw-cache" / "raw-v7").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8"))["revision"]
        == str(history_repo["future"])
    )
    tampered = json.loads(future_cache.read_text(encoding="utf-8"))
    tampered["records"][0]["file_added"] += 1
    future_cache.write_text(json.dumps(tampered), encoding="utf-8")
    repaired = pm.GitRepository(
        Path(history_repo["bare"]), tmp_path / "raw-cache", "synthetic/repo"
    )
    assert repaired.raw_path_history(
        str(history_repo["future"]), "src/new.py"
    ) == newer
    assert repaired.path_history_cache_misses == 1


def test_production_path_queries_request_full_reachable_dag(
    history_repo: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = pm.GitRepository(Path(history_repo["bare"]))
    original_git, original_git_bytes = repository.git, repository.git_bytes
    raw_checked = rename_checked = False

    def guarded_git_bytes(*arguments: str, timeout: int = pm.GIT_TIMEOUT_SECONDS) -> bytes:
        nonlocal raw_checked
        if arguments and arguments[0] == "log" and "--raw" in arguments:
            assert "--full-history" in arguments
            assert "--topo-order" in arguments
            raw_checked = True
        return original_git_bytes(*arguments, timeout=timeout)

    def guarded_git(*arguments: str, timeout: int = pm.GIT_TIMEOUT_SECONDS) -> str:
        nonlocal rename_checked
        if arguments and arguments[0] == "log" and any(
            "PROCESS_RENAME_WALK" in value for value in arguments
        ):
            assert "--full-history" in arguments
            rename_checked = True
        return original_git(*arguments, timeout=timeout)

    monkeypatch.setattr(repository, "git_bytes", guarded_git_bytes)
    monkeypatch.setattr(repository, "git", guarded_git)
    revision = str(history_repo["observation"])
    assert repository.raw_path_history(revision, "src/new.py")
    assert repository.path_segment_commits(revision, "src/new.py")
    assert raw_checked and rename_checked


def test_authoritative_entity_map_validates_blob_span_and_hash(
    history_repo: dict[str, object], tmp_path: Path,
) -> None:
    source = str(history_repo["source"])
    source_bytes = source.encode("utf-8")
    row_id = "mapped-row"
    entity_map_path = tmp_path / "entity-map.parquet"
    pd.DataFrame([{
        "row_id": row_id, "source_side": "faulty",
        "selection_status": "selected_unique_exact",
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_size_bytes": len(source_bytes),
        "matched_entity_qualified_name": "target",
        "matched_enclosing_class_qualified_name": "",
        "matched_entity_start_line": 1,
        "matched_entity_end_line": 5,
        "matched_entity_start_byte": 0,
        "matched_entity_end_byte": len(source_bytes),
        "matched_entity_source_sha256": hashlib.sha256(source_bytes).hexdigest(),
    }]).to_parquet(entity_map_path, index=False)
    entity_map, entity_map_hash = pm.load_entity_map(entity_map_path)
    row = {
        "row_id": row_id, "repo_slug": "synthetic/repo",
        "faulty_revision": history_repo["observation"], "path": "src/new.py",
        "function_name": "wrong-name-that-must-not-be-used", "class_name": "",
        "language": "python", "faulty_code": "",
        "faulty_code_sha256": "",
    }
    analyzer = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS),
        entity_map, entity_map_hash,
    )
    result, evidence = analyzer.analyze(row)
    assert result["process_status"] == "ok"
    assert result["process_entity_match_method"] == "authoritative_static_span_hash_validated"
    assert result["process_entity_map_sha256"] == entity_map_hash
    assert evidence["entity_map_row_used"] is True

    bad_entity = dataclasses.replace(entity_map[row_id], entity_source_sha256="0" * 64)
    analyzer = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS),
        {row_id: bad_entity}, entity_map_hash,
    )
    result, _ = analyzer.analyze(row)
    assert result["process_status"] == "entity_map_validation_failed"
    assert all(result[metric] is None for metric in pm.PROCESS_METRICS)


def test_raw_non_utf8_git_bytes_round_trip_and_seed_authoritative_history(
    tmp_path: Path,
) -> None:
    work = tmp_path / "raw-bytes"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Raw Bytes")
    run_git(work, "config", "user.email", "raw@example.com")
    raw = b"int target(void) {\n  return 1; /* \xff */\n}\n"
    (work / "sample.c").write_bytes(raw)
    observation = commit(
        work, "initial raw source", "2024-01-01T00:00:00+00:00",
        "Raw Bytes", "raw@example.com",
    )
    bare = tmp_path / "raw-bytes.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    repository = pm.GitRepository(bare)
    assert repository.blob_bytes(observation, "sample.c") == raw
    assert pm.encode_source_text(pm.decode_source_bytes(raw)) == raw

    entity_end = raw.rindex(b"}") + 1
    entity_map_path = tmp_path / "raw-entity-map.parquet"
    pd.DataFrame([{
        "row_id": "raw-row", "source_side": "faulty",
        "selection_status": "selected_unique_exact",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_size_bytes": len(raw),
        "matched_entity_qualified_name": "target",
        "matched_enclosing_class_qualified_name": "",
        "matched_entity_start_line": 1, "matched_entity_end_line": 3,
        "matched_entity_start_byte": 0, "matched_entity_end_byte": entity_end,
        "matched_entity_source_sha256": hashlib.sha256(raw[:entity_end]).hexdigest(),
    }]).to_parquet(entity_map_path, index=False)
    entity_map, entity_hash = pm.load_entity_map(entity_map_path)
    result, evidence = pm.ProcessAnalyzer(
        bare, pm.sha256_file(pm.DEFAULT_SEMANTICS), entity_map, entity_hash,
    ).analyze({
        "row_id": "raw-row", "repo_slug": "synthetic/raw",
        "faulty_revision": observation, "path": "sample.c",
        "function_name": "wrong", "class_name": "", "language": "c",
        "faulty_code": "", "faulty_code_sha256": "",
    })
    assert result["process_status"] in {
        "ok", "ok_statement_metric_unavailable",
    }, (result["process_status_detail"], evidence)
    assert result["process_entity_match_method"] == "authoritative_static_span_hash_validated"
    assert result["process_source_bytes_policy"] == pm.SOURCE_BYTES_POLICY
    assert evidence["source_bytes_policy"] == pm.SOURCE_BYTES_POLICY


def test_canonical_entity_map_forbids_name_fallback_for_non_exact_row(
    history_repo: dict[str, object], tmp_path: Path,
) -> None:
    path = tmp_path / "non-exact-map.parquet"
    pd.DataFrame([{
        "row_id": "non-exact", "source_side": "faulty",
        "selection_status": "ambiguous_multiple_exact",
        "source_sha256": "", "source_size_bytes": None,
        "matched_entity_qualified_name": "",
        "matched_enclosing_class_qualified_name": "",
        "matched_entity_start_line": None, "matched_entity_end_line": None,
        "matched_entity_start_byte": None, "matched_entity_end_byte": None,
        "matched_entity_source_sha256": "",
    }]).to_parquet(path, index=False)
    entity_map, entity_hash = pm.load_entity_map(path)
    assert entity_map == {} and entity_hash == pm.sha256_file(path)
    result, evidence = pm.ProcessAnalyzer(
        Path(history_repo["bare"]), pm.sha256_file(pm.DEFAULT_SEMANTICS),
        entity_map, entity_hash,
    ).analyze({
        "row_id": "non-exact", "repo_slug": "synthetic/repo",
        "faulty_revision": history_repo["observation"], "path": "src/new.py",
        "function_name": "target", "class_name": "", "language": "python",
        "faulty_code": history_repo["source"], "faulty_code_sha256": "",
    })
    assert result["process_status"] == "entity_map_not_exact"
    assert all(result[metric] is None for metric in pm.PROCESS_METRICS)
    assert evidence["entity_map_row_used"] is False


def test_cross_name_similarity_is_confined_to_validated_diff_edge() -> None:
    old = pm.EntityCandidate(
        "old_name", "C.old_name", "function", 10, 12,
        "int old_name() {\n return 1;\n}", (), True, "fixture",
    )
    unrelated = pm.EntityCandidate(
        "different", "C.different", "function", 20, 22,
        "int old_name() {\n return 1;\n}", (), True, "fixture",
    )
    selected, method = pm.select_history_candidate(
        [unrelated], {old.name, old.qualified_name}, [old.snippet]
    )
    assert selected is None and method == "not_found"
    selected, method = pm.select_replay_predecessor_candidate(
        [unrelated], old, (20, 22)
    )
    assert selected == unrelated
    assert method.startswith("validated_entity_rename:")


def test_same_simple_name_in_different_class_requires_validated_edge() -> None:
    tracked = pm.EntityCandidate(
        "render", "NewView.render", "function", 20, 22,
        "int render() {\n return 1;\n}", (), True, "fixture",
    )
    old_class = dataclasses.replace(
        tracked, qualified_name="OldView.render", start_line=10, end_line=12,
    )
    current, method = pm.select_replay_current_candidate([old_class], tracked)
    assert current is None and method == "identity_not_found"
    predecessor, method = pm.select_replay_predecessor_candidate(
        [old_class], tracked, (10, 12)
    )
    assert predecessor == old_class
    assert method.startswith("validated_entity_rename:")

    identical_body_in_other_class = (
        "class OldView:\n"
        "    def render(self):\n"
        "        return 1\n"
    )
    assert pm.relocate_candidate_exact(tracked, identical_body_in_other_class) is None


def test_mapped_slice_never_fabricates_missing_lexical_qualification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracked = pm.EntityCandidate(
        "render", "View.render", "function", 20, 22,
        "int render() {\n return 2;\n}", (), True, "fixture",
    )
    context_free = dataclasses.replace(
        tracked, qualified_name="render", start_line=1, end_line=3,
        snippet="int render() {\n return 1;\n}",
    )
    monkeypatch.setattr(
        pm, "entity_candidates", lambda content, language, path: ([context_free], True)
    )
    selected, parse_ok, method = pm.candidate_from_mapped_slice(
        "prefix\nint render() {\n return 1;\n}\nsuffix", (2, 4), tracked,
        "java", "View.java",
    )
    assert parse_ok is True
    assert selected.qualified_name == "render"
    assert "validated_entity_rename:" in method


def test_mapped_slice_recovers_same_identity_across_preprocessor_parse_error() -> None:
    tracked = pm.EntityCandidate(
        "serve", "serve", "function", 30, 37,
        "void serve()\n{\n#if FLAG\n  work();\n#else\n  other();\n#endif\n}",
        (), True, "fixture",
    )
    # Both conditional branches open a syntactic block but share one close,
    # which deliberately makes an isolated tree-sitter slice incomplete.
    old = (
        "void serve()\n{\n#if FLAG\n  while (ready()) {\n#else\n"
        "  while (other()) {\n#endif\n    work();\n  }\n}\n"
    )
    selected, parse_ok, method = pm.candidate_from_mapped_slice(
        old, (1, 10), tracked, "cpp", "net.cc",
    )
    assert selected is not None
    assert selected.qualified_name == "serve"
    assert selected.parser == "mapped-declaration-lexical-recovery"
    assert parse_ok is False
    assert method == "mapped_slice_qualified_name"


def test_mapped_slice_stops_at_unvalidated_cross_name_lifetime_boundary() -> None:
    tracked = pm.EntityCandidate(
        "new_name", "new_name", "function", 20, 22,
        "void new_name() {\n  return;\n}", (), True, "fixture",
    )
    old = "static\nold_unrelated(arg)\n  int arg;\n{\n  consume(arg);\n}\n"
    selected, parse_ok, method = pm.candidate_from_mapped_slice(
        old, (1, 6), tracked, "c", "legacy.c",
    )
    assert selected is None
    assert "mapped_lifetime_start" in method
    assert "validated_entity_rename" not in method


def test_tms_counts_each_distinct_statement_once_per_commit() -> None:
    old = pm.EntityCandidate(
        "f", "f", "function", 1, 4, "a\nb\nc\nd",
        ((1, 3), (4, 4)), True, "fixture",
    )
    new = dataclasses.replace(old, snippet="A\nb\nC\nD")
    # The first statement overlaps two separate opcodes but contributes one.
    opcodes = [
        ("replace", 0, 1, 0, 1), ("equal", 1, 2, 1, 2),
        ("replace", 2, 3, 2, 3), ("replace", 3, 4, 3, 4),
    ]
    assert pm.modified_statement_count(old, new, opcodes) == 2
    only_first = opcodes[:3]
    assert pm.modified_statement_count(old, new, only_first) == 1


def test_merge_conflict_resolution_is_counted_against_first_parent(
    tmp_path: Path,
) -> None:
    work = tmp_path / "merge-resolution"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Merge User")
    run_git(work, "config", "user.email", "merge@example.com")
    source = work / "sample.py"
    source.write_text("def target():\n    return 1\n", encoding="utf-8")
    first = commit(work, "initial", "2024-01-01T00:00:00+00:00", "Merge", "merge@example.com")
    run_git(work, "switch", "-c", "feature")
    source.write_text("def target():\n    return 2\n", encoding="utf-8")
    feature = commit(work, "feature edit", "2024-01-02T00:00:00+00:00", "Merge", "merge@example.com")
    run_git(work, "switch", "main")
    source.write_text("def target():\n    return 3\n", encoding="utf-8")
    main_edit = commit(work, "main edit", "2024-01-03T00:00:00+00:00", "Merge", "merge@example.com")
    environment = os.environ.copy()
    environment.update({
        "GIT_AUTHOR_DATE": "2024-01-04T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2024-01-04T00:00:00+00:00",
    })
    merge = subprocess.run(
        ["git", "-C", str(work), "merge", "--no-ff", "feature", "-m", "merge feature"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment,
    )
    assert merge.returncode != 0
    source.write_text("def target():\n    return 4\n", encoding="utf-8")
    merge_sha = commit(
        work, "resolve merge", "2024-01-04T00:00:00+00:00", "Merge", "merge@example.com"
    )
    assert len(run_git(work, "show", "-s", "--format=%P", merge_sha).split()) == 2
    bare = tmp_path / "merge-resolution.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    result, evidence = pm.ProcessAnalyzer(
        bare, pm.sha256_file(pm.DEFAULT_SEMANTICS), history_mode="path-replay",
    ).analyze({
        "row_id": "merge-resolution", "repo_slug": "synthetic/merge-resolution",
        "faulty_revision": merge_sha, "path": "sample.py", "function_name": "target",
        "class_name": "", "language": "python",
        "faulty_code": "def target():\n    return 4\n", "faulty_code_sha256": "",
    })
    assert result["process_status"] == "ok", (result["process_status_detail"], evidence)
    touches = {item["commit"]: item for item in evidence["touch_commits"]}
    assert {first, feature, main_edit, merge_sha} <= set(touches)
    assert touches[merge_sha]["parents"] == run_git(
        work, "show", "-s", "--format=%P", merge_sha
    ).split()
    assert touches[merge_sha]["method_added"] == 1
    assert touches[merge_sha]["method_deleted"] == 1
    assert touches[merge_sha]["file_added"] == 1
    assert touches[merge_sha]["file_deleted"] == 1
    assert result["process_merge_policy"] == pm.MERGE_POLICY


def test_side_parent_file_rename_merge_is_transparent_and_branch_edge_is_used(
    tmp_path: Path,
) -> None:
    work = tmp_path / "side-parent-rename"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Merge User")
    run_git(work, "config", "user.email", "merge@example.com")
    (work / "old.py").write_text("def target():\n    return 1\n", encoding="utf-8")
    base = commit(work, "initial", "2024-01-01T00:00:00+00:00", "Merge", "merge@example.com")
    run_git(work, "switch", "-c", "feature")
    run_git(work, "mv", "old.py", "new.py")
    current = "def target():\n    return 2\n"
    (work / "new.py").write_text(current, encoding="utf-8")
    feature = commit(
        work, "rename and edit target", "2024-01-02T00:00:00+00:00",
        "Merge", "merge@example.com",
    )
    run_git(work, "switch", "main")
    (work / "README").write_text("main\n", encoding="utf-8")
    commit(work, "main documentation", "2024-01-03T00:00:00+00:00", "Merge", "merge@example.com")
    environment = os.environ.copy()
    environment.update({
        "GIT_AUTHOR_DATE": "2024-01-04T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2024-01-04T00:00:00+00:00",
    })
    run_git(work, "merge", "--no-ff", "feature", "-m", "merge rename", env=environment)
    observation = run_git(work, "rev-parse", "HEAD")
    bare = tmp_path / "side-parent-rename.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    result, evidence = pm.ProcessAnalyzer(
        bare, pm.sha256_file(pm.DEFAULT_SEMANTICS), history_mode="path-replay",
    ).analyze({
        "row_id": "side-parent-rename", "repo_slug": "synthetic/side-parent-rename",
        "faulty_revision": observation, "path": "new.py", "function_name": "target",
        "class_name": "", "language": "python", "faulty_code": current,
        "faulty_code_sha256": "",
    })
    assert result["process_status"] == "ok", (result["process_status_detail"], evidence)
    touches = {item["commit"] for item in evidence["touch_commits"]}
    assert touches == {base, feature}
    assert observation not in touches
    assert [item["commit"] for item in evidence["rename_segments"]] == [feature]


def test_branched_file_rename_lineage_fails_closed(tmp_path: Path) -> None:
    work = tmp_path / "branched-rename"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Rename User")
    run_git(work, "config", "user.email", "rename@example.com")
    body = "def target():\n    return 1\n"
    (work / "a.py").write_text(body, encoding="utf-8")
    (work / "b.py").write_text(body, encoding="utf-8")
    commit(work, "base", "2024-01-01T00:00:00+00:00", "Rename", "rename@example.com")
    run_git(work, "switch", "-c", "left")
    run_git(work, "mv", "a.py", "new.py")
    commit(work, "left rename", "2024-01-02T00:00:00+00:00", "Rename", "rename@example.com")
    run_git(work, "switch", "main")
    run_git(work, "switch", "-c", "right")
    run_git(work, "mv", "b.py", "new.py")
    commit(work, "right rename", "2024-01-03T00:00:00+00:00", "Rename", "rename@example.com")
    merge = subprocess.run(
        ["git", "-C", str(work), "merge", "--no-ff", "left", "-m", "merge renames"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if merge.returncode != 0:
        (work / "new.py").write_text(body, encoding="utf-8")
        commit(work, "resolve rename merge", "2024-01-04T00:00:00+00:00", "Rename", "rename@example.com")
    observation = run_git(work, "rev-parse", "HEAD")
    bare = tmp_path / "branched-rename.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    with pytest.raises(pm.GitError, match="branched rename lineage"):
        pm.GitRepository(bare).rename_chain(observation, "new.py")


def test_custom_rename_walker_never_calls_follow_or_diffcore(
    history_repo: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = pm.GitRepository(Path(history_repo["bare"]))
    original_git, original_git_bytes = repository.git, repository.git_bytes
    ensured: list[tuple[str, ...]] = []

    def guarded_git(*arguments: str, timeout: int = pm.GIT_TIMEOUT_SECONDS) -> str:
        assert "--follow" not in arguments and not any(
            value.startswith("--find-renames") for value in arguments
        )
        return original_git(*arguments, timeout=timeout)

    def guarded_git_bytes(*arguments: str, timeout: int = pm.GIT_TIMEOUT_SECONDS) -> bytes:
        assert "--follow" not in arguments and not any(
            value.startswith("--find-renames") for value in arguments
        )
        return original_git_bytes(*arguments, timeout=timeout)

    monkeypatch.setattr(repository, "git", guarded_git)
    monkeypatch.setattr(repository, "git_bytes", guarded_git_bytes)
    chain = repository.rename_chain(
        str(history_repo["observation"]), "src/new.py",
        lambda values: ensured.append(tuple(values)),
    )
    assert len(chain) == 1
    assert chain[0].walker == pm.FILE_RENAME_POLICY
    assert chain[0].old_path == "src/old.py" and chain[0].new_path == "src/new.py"
    # The fixture edits while renaming, so the bounded content candidate hook is exercised.
    assert ensured and all(values for values in ensured)


def test_simultaneous_file_and_entity_rename_uses_validated_edge_only(
    tmp_path: Path,
) -> None:
    work = tmp_path / "double-rename"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Rename User")
    run_git(work, "config", "user.email", "rename@example.com")
    (work / "old.py").write_text(
        "def old_name(value):\n    result = value + 1\n    return result\n",
        encoding="utf-8",
    )
    first = commit(
        work, "initial", "2024-01-01T00:00:00+00:00",
        "Rename User", "rename@example.com",
    )
    run_git(work, "mv", "old.py", "new.py")
    current = (
        "def new_name(value):\n    result = value + 1\n    return result\n"
    )
    (work / "new.py").write_text(current, encoding="utf-8")
    observation = commit(
        work, "rename file and function", "2024-01-02T00:00:00+00:00",
        "Rename User", "rename@example.com",
    )
    bare = tmp_path / "double-rename.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    result, evidence = pm.ProcessAnalyzer(
        bare, pm.sha256_file(pm.DEFAULT_SEMANTICS), history_mode="path-replay",
    ).analyze({
        "row_id": "double-rename", "repo_slug": "synthetic/double-rename",
        "faulty_revision": observation, "path": "new.py",
        "function_name": "new_name", "class_name": "", "language": "python",
        "faulty_code": current, "faulty_code_sha256": "",
    })
    assert result["process_status"] == "ok", (result["process_status_detail"], evidence)
    assert {item["commit"] for item in evidence["touch_commits"]} == {first, observation}
    rename_trace = next(
        item for item in evidence["path_replay_trace"]
        if item["commit"] == observation
    )
    assert "validated_file_rename_edge:" in rename_trace["old_match"]
    assert "validated_entity_rename:" in rename_trace["old_match"]


def test_cli_checkpoint_resume_and_parquet(history_repo: dict[str, object], tmp_path: Path) -> None:
    row = {
        "row_id": "cli-row",
        "source_corpus": "synthetic",
        "included_in_extractable_universe": True,
        "repo_slug": "synthetic/repo",
        "faulty_revision": history_repo["observation"],
        "faulty_revision_kind": "explicit_faulty_sha",
        "path": "src/new.py",
        "function_name": "target",
        "class_name": "",
        "language": "python",
        "faulty_code": history_repo["source"],
        "faulty_code_sha256": "",
    }
    ledger = tmp_path / "ledger.parquet"
    pd.DataFrame([row]).to_parquet(ledger, index=False)
    repo_map = tmp_path / "repos.yaml"
    repo_map.write_text(
        "repositories:\n  synthetic/repo: " + str(history_repo["bare"]) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "process.jsonl"
    arguments = [
        "--ledger", str(ledger), "--repo-map", str(repo_map), "--output", str(output),
        "--checkpoint-every", "1", "--repository-access-lock", str(tmp_path / "repo.lock"),
    ]
    assert pm.main(arguments) == 0
    assert pm.main(arguments) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["process_status"] == "ok"
    parquet = pd.read_parquet(output.with_suffix(".parquet"))
    assert parquet["row_id"].tolist() == ["cli-row"]
    manifest = json.loads(output.with_name("process.manifest.json").read_text(encoding="utf-8"))
    assert manifest["invariants"]["future_commits_excluded_by_revision_root"] is True
    assert manifest["invariants"]["understand_used"] is False
    assert manifest["invariants"]["repository_object_store_exclusive_lease_held"] is True
    assert manifest["repository_access"]["mode"] == "exclusive"

    # Evidence plus all duplicated metric rows form one recoverable transaction.
    # If a crash leaves only the metric side, the transaction is recomputed.
    evidence = output.with_name("process.evidence.jsonl")
    evidence.write_text("", encoding="utf-8")
    assert pm.main(arguments) == 0
    assert len(output.read_text(encoding="utf-8").splitlines()) == 1
    assert len(evidence.read_text(encoding="utf-8").splitlines()) == 1

    valid = json.loads(output.read_text(encoding="utf-8"))
    corrupt = dict(valid)
    corrupt["process_total_commits"] += 1
    output.write_text(json.dumps(corrupt) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="content hash differs"):
        pm.main(arguments)

    # A syntactically complete checkpoint from other code is never resumed.
    stale = dict(valid)
    stale["process_extractor_script_sha256"] = "0" * 64
    output.write_text(json.dumps(stale) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="stale process_extractor_script_sha256"):
        pm.main(arguments)

    telemetry = tmp_path / "path-batches.jsonl"
    assert pm.main([
        *arguments, "--force", "--path-batch-telemetry", str(telemetry),
    ]) == 0
    batches = [json.loads(line) for line in telemetry.read_text(encoding="utf-8").splitlines()]
    assert len(batches) == 1
    assert batches[0]["rows"] == batches[0]["unique_requests"] == 1
    assert batches[0]["process_status_counts"] == {"ok": 1}
