from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import issue_lifecycle_metrics as ilm  # noqa: E402


class FakeResponse:
    def __init__(self, url: str, body, *, status: int = 200, headers=None):
        self.url = url
        self._body = body
        self.status_code = status
        self.headers = headers or {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, pages: dict[int, list[dict]]):
        self.pages = pages
        self.calls: list[str] = []

    def get(self, url: str, headers, timeout):
        self.calls.append(url)
        page = int(parse_qs(urlsplit(url).query)["page"][0])
        body = self.pages[page]
        response_headers = {}
        if page < max(self.pages):
            next_url = ilm.url_with_page(url.split("?", 1)[0], page + 1, 2)
            response_headers["Link"] = f'<{next_url}>; rel="next"'
        return FakeResponse(url, body, headers=response_headers)


class RateLimitedSession:
    def __init__(self):
        self.calls: list[str] = []

    def get(self, url: str, headers, timeout):
        self.calls.append(url)
        return FakeResponse(
            url, {"message": "rate limited"}, status=403,
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "9999999999"},
        )


class RotatingTokenSession:
    def __init__(self):
        self.authorizations: list[str] = []

    def get(self, url: str, headers, timeout):
        authorization = headers.get("Authorization", "")
        self.authorizations.append(authorization)
        if authorization == "Bearer exhausted-token":
            return FakeResponse(
                url, {"message": "rate limited"}, status=403,
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "9999999999"},
            )
        return FakeResponse(
            url, {"state": "open"}, status=200,
            headers={"X-RateLimit-Limit": "5000", "X-RateLimit-Remaining": "4999"},
        )


class FixedSession:
    def __init__(self, body, *, status: int = 200, headers=None):
        self.body = body
        self.status = status
        self.headers = headers or {"X-RateLimit-Remaining": "4999"}
        self.calls: list[str] = []

    def get(self, url: str, headers, timeout):
        self.calls.append(url)
        return FakeResponse(url, self.body, status=self.status, headers=self.headers)


def run_git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env=env,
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


@pytest.mark.parametrize(
    ("url", "expected_key"),
    [
        ("https://github.com/Owner/Repo/issues/12/?x=1#note", "github:owner/repo#12"),
        ("http://www.github.com/OWNER/repo/pull/12", "github:owner/repo#12"),
        ("https://api.github.com/repos/Owner/Repo/issues/12", "github:owner/repo#12"),
    ],
)
def test_canonical_issue_url(url: str, expected_key: str) -> None:
    ref, status = ilm.parse_issue_url(url)
    assert status == "ok"
    assert ref is not None
    assert ref.issue_key == expected_key
    assert ref.canonical_url == "https://github.com/owner/repo/issues/12"


def test_missing_and_non_github_issue_urls_are_explicit() -> None:
    assert ilm.parse_issue_url("") == (None, "missing_issue_url")
    assert ilm.parse_issue_url("https://example.com/a/b/issues/1") == (None, "invalid_issue_url")
    assert ilm.parse_issue_url("https://github.com/a/b/releases/1") == (None, "invalid_issue_url")


def test_issue_link_conflict_preserves_all_taxonomy_assertions(tmp_path: Path) -> None:
    ledger = pd.DataFrame(
        [
            {
                "row_id": "row-1", "source_corpus": "python_pool", "source_row_number": 1,
                "language": "python", "repo_slug": "Owner/Repo",
                "repo_url": "https://github.com/owner/repo.git", "project": "Repo",
                "fixing_commit_sha": "abc123", "path": "pkg/module.py",
                "function_name": "foo(value)", "issue_url": "",
            }
        ]
    )
    commit_evidence = tmp_path / "commit_evidence.jsonl"
    commit_evidence.write_text(
        json.dumps(
            {
                "repo": "https://github.com/OWNER/REPO", "language": "python",
                "fixing_commit": "abc123", "record_ids": ["evidence-1", "wrong-sha"],
                "issues": [
                    {"repo": "owner/repo", "number": 10, "is_pull_request": False},
                    {"repo": "owner/repo", "number": 11, "is_pull_request": False},
                    {"repo": "owner/repo", "number": 12, "is_pull_request": True},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    evidence_corpus = tmp_path / "evidence.jsonl.gz"
    evidence_records = [
        {
            "record_id": "evidence-1", "language": "python", "project": "repo",
            "fixing_commit": "abc123", "path": "pkg/module.py",
            # Exact signatures differ, but the unique terminal symbol is the same.
            "function_name": "container.foo",
            "prior_annotations": {"source_url": "https://github.com/owner/repo"},
        },
        {
            "record_id": "wrong-sha", "language": "python", "project": "repo",
            "fixing_commit": "different", "path": "pkg/module.py", "function_name": "foo(value)",
            "prior_annotations": {"source_url": "https://github.com/owner/repo"},
        },
    ]
    with gzip.open(evidence_corpus, "wt", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(record) + "\n" for record in evidence_records))

    candidate_rows, unmatched, taxonomy_stats = ilm.taxonomy_issue_candidates(
        ledger, commit_evidence, evidence_corpus
    )
    candidates = pd.DataFrame(candidate_rows, columns=ilm.LINK_CANDIDATE_COLUMNS)
    linkage = ilm.resolve_candidate_links(ledger, candidates)

    assert len(candidates) == 3
    assert set(candidates["candidate_issue_key"]) == {
        "github:owner/repo#10", "github:owner/repo#11", "github:owner/repo#12"
    }
    assert set(candidates["candidate_object_type"]) == {"issue", "pull_request"}
    assert candidates["candidate_resolution_eligible"].tolist() == [True, True, False]
    assert candidates["candidate_match_basis"].str.startswith(
        "matched_relaxed_unique_symbol+"
    ).all()
    assert linkage.loc[0, "issue_link_status"] == "conflicting_issue_links"
    assert linkage.loc[0, "issue_key"] is None
    assert json.loads(linkage.loc[0, "issue_candidate_keys_json"]) == [
        "github:owner/repo#10", "github:owner/repo#11", "github:owner/repo#12"
    ]
    assert taxonomy_stats["commit_evidence_groups_with_issue_candidates"] == 1
    assert taxonomy_stats["referenced_taxonomy_record_ids"] == 2
    assert taxonomy_stats["natural_key_match_counts"]["evidence_fixing_commit_mismatch"] == 1
    assert unmatched[0]["record_id"] == "wrong-sha"


def test_explicit_repository_mismatch_cannot_fall_back_to_same_project() -> None:
    ledger_row = {
        "row_id": "row", "_repo_aliases": {"owner/repo"}, "_project_norm": "repo",
        "_path_norm": "pkg/module.py", "_function_exact": "foo(value)",
        "_function_symbol": "foo", "_natural_key": "only-key",
    }
    evidence = {
        "language": "python", "fixing_commit": "abc123", "project": "Repo",
        "path": "pkg/module.py", "function_name": "foo(value)",
        "prior_annotations": {"source_url": "https://github.com/someone/else"},
    }
    commit_group = {
        "language": "python", "fixing_commit": "abc123", "project": "Repo",
        "repo": "someone/else", "canonical_repo": "", "commit_repo": "",
    }
    matched, status, basis = ilm._ledger_match_rows(
        evidence, commit_group, {("python", "abc123"): [ledger_row]}
    )
    assert matched == []
    assert status == "repository_mismatch"
    assert basis == ""


def test_native_pool_link_columns_keep_strong_and_weak_provenance(tmp_path: Path) -> None:
    source = tmp_path / "pool.csv"
    pd.DataFrame(
        [
            {
                "repo_url": "https://github.com/a/b", "linked_issue_url": "",
                "issue_info": "{'issue_url': 'https://github.com/a/b/issues/7'}",
                "linked_issue_owner_final": "a", "linked_issue_repo_final": "b",
                "linked_issue_number_final": 7, "linked_issue_number": 8,
                "linked_issue_url_source": "commit message",
            }
        ]
    ).to_csv(source, index=False)
    ledger = pd.DataFrame(
        [
            {
                "row_id": "row-native", "source_corpus": "java_pool",
                "source_row_number": 1, "issue_url": "",
            }
        ]
    )
    config = {
        "native_sources": {"java_pool": {"path": str(source)}},
        "native_candidate_fields": {
            "direct_url": "linked_issue_url", "structured_blob": "issue_info",
            "final_components": {
                "owner": "linked_issue_owner_final", "repository": "linked_issue_repo_final",
                "number": "linked_issue_number_final",
            },
            "weak_number": "linked_issue_number", "repository_url": "repo_url",
            "provenance_columns": ["linked_issue_url_source"],
        },
    }

    candidate_rows, errors, source_paths = ilm.native_issue_candidates(ledger, config)
    candidates = pd.DataFrame(candidate_rows, columns=ilm.LINK_CANDIDATE_COLUMNS)
    linkage = ilm.resolve_candidate_links(ledger, candidates)

    assert errors == []
    assert source_paths["java_pool"] == source.resolve()
    assert set(candidates["candidate_source_kind"]) == {
        "native_structured_url", "native_final_components", "native_weak_number"
    }
    assert candidates.loc[
        candidates["candidate_source_kind"].eq("native_weak_number"),
        "candidate_resolution_eligible",
    ].tolist() == [False]
    assert linkage.loc[0, "issue_link_status"] == "ok"
    assert linkage.loc[0, "issue_key"] == "github:a/b#7"
    assert json.loads(linkage.loc[0, "issue_candidate_keys_json"]) == [
        "github:a/b#7", "github:a/b#8"
    ]


def test_pull_url_is_retained_but_not_issue_resolution_eligible() -> None:
    candidate = ilm.issue_candidate(
        row_id="row", source_kind="ledger_issue_url", source_locator="ledger:1",
        raw_url="https://github.com/a/b/pull/3", match_basis="stable_row_id",
        match_key={"row_id": "row"}, resolution_eligible=True,
    )
    assert candidate["candidate_issue_key"] == "github:a/b#3"
    assert candidate["candidate_object_type"] == "pull_request"
    assert candidate["candidate_resolution_eligible"] is False


def test_request_plan_separates_immediate_conditional_and_commit_api_zero() -> None:
    issue_request = {
        "issue_key": "github:a/b#4", "issue_owner": "a", "issue_repository": "b",
        "issue_number": 4,
    }
    closed = complete_snapshot()
    closed.comments = ilm.PaginatedResult(
        "incomplete_cache_miss", [], 0,
        [{"status": "cache_miss", "request_url": ilm.url_with_page(
            "https://api.github.com/repos/a/b/issues/4/comments", 1
        )}],
    )
    closed.timeline = ilm.PaginatedResult(
        "incomplete_cache_miss", [], 0,
        [{"status": "cache_miss", "request_url": ilm.url_with_page(
            "https://api.github.com/repos/a/b/issues/4/timeline", 1
        )}],
    )
    immediate_rows = ilm.issue_request_plan_rows(
        issue_request, ilm.IssueRef("a", "b", 4), closed
    )
    missing = ilm.IssueSnapshot(
        "github:a/b#5",
        ilm.FetchResult("cache_miss", "https://api.github.com/repos/a/b/issues/5"),
        None, ilm.empty_pages("not_requested"), ilm.empty_pages("not_requested"),
    )
    conditional_rows = ilm.issue_request_plan_rows(
        {**issue_request, "issue_key": "github:a/b#5"}, ilm.IssueRef("a", "b", 5), missing
    )
    plan = pd.DataFrame(immediate_rows + conditional_rows)
    summary = ilm.summarize_request_plan(plan)
    assert summary["unique_requests_needed_now_by_endpoint"] == {
        "issue_comments": 1, "issue_main": 1, "issue_timeline": 1,
    }
    assert summary[
        "unique_requests_conditional_on_missing_main_being_closed_by_endpoint"
    ] == {"issue_comments": 1, "issue_timeline": 1}
    assert summary["known_immediate_unique_request_count"] == 3
    assert summary["conditional_unique_request_count"] == 2
    assert summary["conditional_urls_already_present_in_immediate_plan"] == 0
    assert summary["marginal_conditional_unique_request_count"] == 2
    assert summary["unique_request_count_if_every_missing_main_is_closed"] == 5
    assert summary["unique_commit_api_requests"] == 0
    assert summary["additional_pagination_request_count"] is None


def test_cache_is_indexed_by_embedded_url_not_filename(tmp_path: Path) -> None:
    cache = tmp_path / "legacy"
    cache.mkdir()
    requested = "https://api.github.com/repos/Owner/Repo/issues/7"
    body = {"url": requested, "number": 7, "state": "closed"}
    # Deliberately unrelated filename: lookup must use the URL in the envelope.
    (cache / "not-the-url-hash.json").write_text(
        json.dumps({"url": requested, "body": body}), encoding="utf-8"
    )
    index = ilm.CacheIndex([cache])
    result = index.lookup("https://api.github.com/repos/owner/repo/issues/7")
    assert result.status == "cache_hit"
    assert result.body == body
    assert "legacy_envelope" in result.provenance_status
    assert result.source_path.endswith("not-the-url-hash.json")


def test_conflicting_cached_bodies_are_not_selected(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    url = "https://api.github.com/repos/a/b/issues/1"
    (cache / "one.json").write_text(json.dumps({"url": url, "body": {"state": "open"}}))
    (cache / "two.json").write_text(json.dumps({"url": url, "body": {"state": "closed"}}))
    result = ilm.CacheIndex([cache]).lookup(url)
    assert result.status == "cache_conflict"
    assert result.body is None


def test_current_cache_refresh_has_priority_over_different_legacy_body(tmp_path: Path) -> None:
    current = tmp_path / "current"
    legacy = tmp_path / "legacy"
    current.mkdir()
    legacy.mkdir()
    url = "https://api.github.com/repos/a/b/issues/1"
    (legacy / "old.json").write_text(
        json.dumps({"url": url, "body": {"url": url, "state": "open"}}),
        encoding="utf-8",
    )
    body = {"url": url, "state": "closed"}
    (current / "new.json").write_text(
        json.dumps(
            {
                "url": url, "response_url": url, "http_status": 200,
                "headers": {"x-ratelimit-remaining": "1"},
                "retrieved_at_utc": "2026-01-01T00:00:00+00:00",
                "body": body,
            }
        ),
        encoding="utf-8",
    )
    index = ilm.CacheIndex([current, legacy])
    result = index.lookup(url)
    assert result.status == "cache_hit"
    assert result.body == body
    assert result.provenance_status == "complete"
    assert index.conflicting_urls == 0
    assert index.cross_root_changed_urls == 1


def test_online_completion_refreshes_legacy_main_provenance(tmp_path: Path) -> None:
    current = tmp_path / "current"
    legacy = tmp_path / "legacy"
    current.mkdir()
    legacy.mkdir()
    url = "https://api.github.com/repos/a/b/issues/1"
    (legacy / "old.json").write_text(
        json.dumps({"url": url, "body": {"url": url, "state": "closed"}}),
        encoding="utf-8",
    )
    fresh = {"url": url, "state": "closed"}
    session = FixedSession(fresh)
    client = ilm.GitHubClient(
        ilm.CacheIndex([current, legacy]), current, online=True,
        network_limit=1, session=session,
    )
    result = client.get(url, require_complete_provenance=True)
    assert result.status == "network_hit"
    assert result.provenance_status == "complete"
    assert result.http_status == 200
    assert session.calls == [url]
    assert len(list(current.glob("*.json"))) == 1


def test_online_pagination_follows_every_page_and_cache_is_reusable(tmp_path: Path) -> None:
    cache = tmp_path / "new_cache"
    cache.mkdir()
    session = FakeSession(
        {
            1: [{"id": 1}, {"id": 2}],
            2: [{"id": 3}, {"id": 4}],
            3: [{"id": 5}],
        }
    )
    index = ilm.CacheIndex([cache])
    client = ilm.GitHubClient(
        index, cache, online=True, network_limit=3, session=session
    )
    base = "https://api.github.com/repos/a/b/issues/9/comments"
    result = ilm.fetch_paginated(client, base, page_size=2)
    assert result.status == "ok"
    assert [item["id"] for item in result.items] == [1, 2, 3, 4, 5]
    assert result.pages == 3
    assert len(session.calls) == 3
    assert client.budget.used == 3

    # A fresh offline index finds all pages by their embedded request URLs.
    offline = ilm.GitHubClient(ilm.CacheIndex([cache]), cache, online=False)
    replay = ilm.fetch_paginated(offline, base, page_size=2)
    assert replay.status == "ok"
    assert [item["id"] for item in replay.items] == [1, 2, 3, 4, 5]
    assert offline.budget.used == 0


def test_transferred_issue_uses_body_canonical_timeline_endpoint(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    old_main = "https://api.github.com/repos/old/repo/issues/7"
    new_main = "https://api.github.com/repos/new/repo/issues/9"
    bodies = {
        old_main: {
            "url": new_main, "html_url": "https://github.com/new/repo/issues/9",
            "comments_url": f"{new_main}/comments",
            "created_at": "2024-01-01T00:00:00Z",
            "closed_at": "2024-01-02T00:00:00Z",
        },
        ilm.url_with_page(f"{new_main}/comments", 1): [],
        ilm.url_with_page(f"{new_main}/timeline", 1): [],
    }
    for index, (url, body) in enumerate(bodies.items()):
        (cache / f"{index}.json").write_text(
            json.dumps(
                {
                    "url": url, "response_url": url, "http_status": 200,
                    "headers": {}, "retrieved_at_utc": "2026-01-01T00:00:00+00:00",
                    "body": body,
                }
            ),
            encoding="utf-8",
        )
    snapshot = ilm.fetch_issue_snapshot(
        ilm.IssueRef("old", "repo", 7),
        ilm.GitHubClient(ilm.CacheIndex([cache]), cache, online=False),
    )
    assert snapshot.timeline.status == "ok"
    assert snapshot.timeline.sources[0]["request_url"].startswith(
        f"{new_main}/timeline"
    )
    assert snapshot.status == "ok"


def test_rate_limit_response_halts_remaining_batch_without_more_calls(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    session = RateLimitedSession()
    client = ilm.GitHubClient(
        ilm.CacheIndex([cache]), cache, online=True, network_limit=10, session=session
    )
    first = client.get("https://api.github.com/repos/a/b/issues/1")
    second = client.get("https://api.github.com/repos/a/b/issues/2")
    assert first.status == "rate_limited"
    assert second.status == "network_halted_rate_limit"
    assert len(session.calls) == 1
    assert client.budget.used == 1
    assert client.last_rate_headers["x-ratelimit-remaining"] == "0"


def test_token_pool_retires_exhausted_credential_and_retries_within_budget(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    session = RotatingTokenSession()
    client = ilm.GitHubClient(
        ilm.CacheIndex([cache]), cache, online=True, network_limit=2,
        tokens=["exhausted-token", "live-token"], session=session,
    )
    result = client.get("https://api.github.com/repos/a/b/issues/1")
    assert result.status == "network_hit"
    assert session.authorizations == ["Bearer exhausted-token", "Bearer live-token"]
    assert client.budget.used == 2
    assert client.disabled_token_indices == {0}
    assert client.halt_reason == ""
    assert sorted(client.rate_headers_by_token) == ["token-01", "token-02"]


def complete_snapshot() -> ilm.IssueSnapshot:
    issue = {
        "url": "https://api.github.com/repos/a/b/issues/4",
        "html_url": "https://github.com/a/b/issues/4",
        "state": "closed",
        "created_at": "2024-01-01T00:00:00Z",
        "closed_at": "2024-01-02T01:30:00Z",
        "user": {"login": "Author", "type": "User"},
        "closed_by": {"login": "Closer", "type": "User"},
        "assignees": [{"login": "Assignee", "type": "User"}],
    }
    comments = [
        {"created_at": "2024-01-01T03:00:00Z", "user": {"login": "Commenter", "type": "User"}},
        {"created_at": "2024-01-01T04:00:00Z", "user": {"login": "build[bot]", "type": "Bot"}},
        {"created_at": "2024-01-03T00:00:00Z", "user": {"login": "TooLate", "type": "User"}},
    ]
    timeline = [
        {
            "event": "assigned", "created_at": "2024-01-01T01:00:00Z",
            "assignee": {"login": "Assignee", "type": "User"},
            "actor": {"login": "Maintainer", "type": "User"},
        },
        {
            "event": "cross-referenced", "created_at": "2024-01-01T05:00:00Z",
            "actor": {"login": "CrossRef", "type": "User"},
        },
        {
            "event": "connected", "created_at": "2024-01-01T06:00:00Z",
            "actor": {"login": "Connector", "type": "User"},
        },
    ]
    main = ilm.FetchResult(
        status="cache_hit", request_url=issue["url"], body=issue,
        body_sha256="abc", provenance_status="complete",
    )
    return ilm.IssueSnapshot(
        "github:a/b#4", main, issue,
        ilm.PaginatedResult("ok", comments, 1, []),
        ilm.PaginatedResult("ok", timeline, 1, []),
        "https://github.com/a/b/issues/4",
    )


def test_exact_time_and_paper_participant_roles() -> None:
    metric = ilm.base_metric_record(complete_snapshot())
    assert metric["issue_time_to_close_seconds"] == 91_800
    assert metric["issue_time_to_close_days_exact"] == pytest.approx(1.0625)
    assert metric["issue_time_to_close_days"] == 1
    assert metric["issue_time_to_close_status"] == "ok"
    assert metric["issue_users_to_close"] == 6
    assert metric["issue_users_to_close_status"] == "ok"
    assert json.loads(metric["issue_participant_logins_json"]) == [
        "Assignee", "Author", "Closer", "Commenter", "Connector", "CrossRef"
    ]
    assert {item["login"] for item in json.loads(metric["issue_excluded_bots_json"])} == {"build[bot]"}


def test_incomplete_pagination_never_emits_partial_user_count() -> None:
    snapshot = complete_snapshot()
    snapshot.comments.status = "incomplete_cache_miss"
    metric = ilm.base_metric_record(snapshot)
    assert metric["issue_time_to_close_seconds"] == 91_800
    assert metric["issue_users_to_close"] is None
    assert metric["issue_users_to_close_status"] == "incomplete_participant_evidence"


def test_completion_gate_requires_current_main_and_all_retrievable_pages() -> None:
    snapshot = complete_snapshot()
    snapshot.main.http_status = 200
    snapshot.main.retrieved_at_utc = "2026-01-01T00:00:00+00:00"
    metric = ilm.base_metric_record(snapshot)
    metric["issue_avg_developer_experience"] = 2.5
    metric["issue_avg_developer_experience_status"] = "ok"
    complete = ilm.issue_completion_record(snapshot, metric)
    assert complete["issue_completion_complete"] is True
    assert complete["issue_network_request_remaining"] is False

    legacy = complete_snapshot()
    legacy.main.http_status = None
    legacy.main.provenance_status = "legacy_envelope+http_status_missing"
    legacy_metric = ilm.base_metric_record(legacy)
    legacy_metric["issue_avg_developer_experience_status"] = "participant_identity_unresolved"
    incomplete = ilm.issue_completion_record(legacy, legacy_metric)
    assert incomplete["issue_completion_complete"] is False
    assert incomplete["issue_network_request_remaining"] is True


def test_permanent_http_unavailability_is_terminal_not_retryable() -> None:
    snapshot = ilm.IssueSnapshot(
        "github:a/b#404",
        ilm.FetchResult(
            "cached_unavailable", "https://api.github.com/repos/a/b/issues/404",
            http_status=404, provenance_status="complete",
        ),
        None, ilm.empty_pages("not_requested"), ilm.empty_pages("not_requested"),
    )
    metric = ilm.base_metric_record(snapshot)
    completion = ilm.issue_completion_record(snapshot, metric)
    assert completion["issue_completion_class"] == "permanent_main_unavailable"
    assert completion["issue_completion_complete"] is True
    assert completion["issue_network_request_remaining"] is False


def test_nullable_metric_dtypes_preserve_missing_and_legitimate_zero() -> None:
    frame = ilm.metric_dtypes(
        pd.DataFrame(
            {
                "issue_time_to_close_seconds": [None, 0],
                "issue_time_to_close_days": [None, 0],
                "issue_users_to_close": [None, 0],
            }
        )
    )
    assert all(str(frame[column].dtype) == "Int64" for column in frame.columns)
    assert frame.iloc[0].isna().all()
    assert frame.iloc[1].tolist() == [0, 0, 0]


def test_out_of_order_workers_and_many_to_one_join_are_key_safe() -> None:
    requests = pd.DataFrame(
        [
            {"issue_key": "github:a/b#1", "delay": 0.04, "value": 11},
            {"issue_key": "github:a/b#2", "delay": 0.0, "value": 22},
        ]
    )

    def worker(record):
        time.sleep(record["delay"])
        return record["value"]

    collected = ilm.keyed_collect(requests, worker, workers=2)
    assert collected == {"github:a/b#1": 11, "github:a/b#2": 22}

    ledger = pd.DataFrame(
        [
            {"row_id": "row-a", "issue_url": "https://github.com/a/b/issues/1"},
            {"row_id": "row-b", "issue_url": "https://github.com/a/b/issues/2"},
            {"row_id": "row-c", "issue_url": "https://github.com/a/b/issues/1"},
            {"row_id": "row-d", "issue_url": ""},
        ]
    )
    linkage = ilm.build_issue_linkage(ledger)
    issue_metrics = pd.DataFrame(
        [
            {
                "issue_key": "github:a/b#2", "issue_time_to_close_seconds": 22,
                "issue_snapshot_status": "ok", "issue_time_to_close_status": "ok",
                "issue_users_to_close_status": "ok",
                "issue_avg_developer_experience_status": "ok",
            },
            {
                "issue_key": "github:a/b#1", "issue_time_to_close_seconds": 11,
                "issue_snapshot_status": "ok", "issue_time_to_close_status": "ok",
                "issue_users_to_close_status": "ok",
                "issue_avg_developer_experience_status": "ok",
            },
        ]
    )
    merged = ilm.stable_row_merge(ledger, linkage, issue_metrics)
    assert merged["row_id"].tolist() == ["row-a", "row-b", "row-c", "row-d"]
    assert merged["issue_time_to_close_seconds"].tolist()[:3] == [11.0, 22.0, 11.0]
    assert pd.isna(merged.loc[3, "issue_time_to_close_seconds"])
    assert merged.loc[3, "issue_time_to_close_status"] == "missing_issue_url"


def test_conflicted_link_status_is_explicit_in_every_row_metric() -> None:
    ledger = pd.DataFrame([{"row_id": "row-conflict"}])
    linkage = pd.DataFrame(
        [
            {
                "row_id": "row-conflict", "issue_key": None,
                "issue_link_status": "conflicting_issue_links",
            }
        ]
    )
    empty_metrics = pd.DataFrame(
        columns=[
            "issue_key", "issue_snapshot_status", "issue_time_to_close_status",
            "issue_users_to_close_status", "issue_avg_developer_experience_status",
        ]
    )
    merged = ilm.stable_row_merge(ledger, linkage, empty_metrics)
    for column in (
        "issue_snapshot_status", "issue_time_to_close_status",
        "issue_users_to_close_status", "issue_avg_developer_experience_status",
    ):
        assert merged.loc[0, column] == "conflicting_issue_links"


def test_developer_experience_deduplicates_aliases_and_excludes_future(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Test")
    run_git(work, "config", "user.email", "test@example.com")
    (work / "history.txt").write_text("one\n", encoding="utf-8")
    commit(
        work, "alice old", "2024-01-01T00:00:00+00:00",
        "Alice Old", "123+alice-old@users.noreply.github.com",
    )
    (work / ".mailmap").write_text(
        "Alice <alice@example.com> <123+alice-old@users.noreply.github.com>\n",
        encoding="utf-8",
    )
    (work / "history.txt").write_text("one\ntwo\n", encoding="utf-8")
    commit(work, "alice canonical", "2024-01-02T00:00:00+00:00", "Alice", "alice@example.com")
    (work / "history.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    commit(work, "bob", "2024-01-03T00:00:00+00:00", "Bob", "bob@example.com")
    (work / "history.txt").write_text("future\n", encoding="utf-8")
    commit(work, "future alice", "2024-02-01T00:00:00+00:00", "Alice", "alice@example.com")

    bare = tmp_path / "repo.git"
    run_git(tmp_path, "clone", "--bare", str(work), str(bare))
    history = ilm.RepositoryHistory(bare, tmp_path / "history-cache")
    closure = ilm.parse_timestamp("2024-01-04T00:00:00Z")
    value, status, evidence = history.participant_experience(["alice-old", "alice", "bob"], closure)
    assert status == "ok"
    assert value == pytest.approx(1.5)
    assert evidence["participant_mappings"]["alice-old"]["unique_preclosure_commits"] == 2
    assert evidence["participant_mappings"]["alice"]["unique_preclosure_commits"] == 2
    assert evidence["participant_mappings"]["bob"]["unique_preclosure_commits"] == 1
    assert evidence["canonical_participant_count"] == 2
    assert evidence["eligible_repository_commits"] == 3
    assert evidence["repository_history_cache_contract"] == "persistent_hash_bound"

    value, status, evidence = history.participant_experience(["nobody"], closure)
    assert value is None
    assert status == "participant_identity_unresolved"
    assert evidence["unresolved_participants"] == ["nobody"]

    # A second process-like instance reuses a hash-bound persistent author
    # table.  No second `git log --all` traversal is needed.
    replay = ilm.RepositoryHistory(bare, tmp_path / "history-cache")
    original_git = replay._git

    def no_log(*args, **kwargs):
        if args and args[0] == "log":
            raise AssertionError("persistent replay attempted git log")
        return original_git(*args, **kwargs)

    replay._git = no_log
    assert len(replay.commit_frame) == 4
    assert replay.cache_event == "persistent_hit"


def test_repository_history_failure_is_memoized_per_repository(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    run_git(work, "init", "-b", "main")
    run_git(work, "config", "user.name", "Test")
    run_git(work, "config", "user.email", "test@example.com")
    (work / "x").write_text("x", encoding="utf-8")
    commit(work, "one", "2024-01-01T00:00:00+00:00", "Test", "test@example.com")
    history = ilm.RepositoryHistory(work, tmp_path / "cache")
    calls = 0
    original_git = history._git

    def fail_log(*args, **kwargs):
        nonlocal calls
        if args and args[0] == "log":
            calls += 1
            raise RuntimeError("could not fetch object from promisor remote")
        return original_git(*args, **kwargs)

    history._git = fail_log
    for _ in range(2):
        with pytest.raises(ilm.RepositoryHistoryFailure) as error:
            _ = history.commit_frame
        assert error.value.status == "partial_promisor_history"
    assert calls == 1
    assert history.cache_event == "failure_memoized:partial_promisor_history"


def test_canonical_issue_repository_wins_over_old_ledger_alias(tmp_path: Path) -> None:
    root = tmp_path / "repos"
    root.mkdir()
    current = root / "new__repo.git"
    old = root / "old__repo.git"
    for repository in (current, old):
        repository.mkdir()
        run_git(repository, "init", "--bare")
    resolver = ilm.RepositoryResolver(root)
    selected, status = resolver.resolve(
        ilm.IssueRef("new", "repo", 1), json.dumps(["old/repo"])
    )
    assert status == "ok"
    assert selected == current.resolve()


def test_no_token_serialization_audit_does_not_read_artifacts(tmp_path: Path) -> None:
    missing = tmp_path / "large-or-missing.json"
    audit = ilm.credential_serialization_audit([], [missing])
    assert audit["credential_values_absent"] is True
    assert audit["files_scanned"] == 0
    assert audit["bytes_scanned"] == 0
    assert audit["audit_not_applicable_no_credentials_in_memory"] is True
