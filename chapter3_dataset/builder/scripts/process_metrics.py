#!/usr/bin/env python3
"""Leakage-safe, custom Git process metrics for the full population ledger.

This module intentionally does not import or execute Understand or either
released paper calculator.  Product/static extraction is a separate stage.
Every Git query starts at the faulty observation revision, file renames are
continued explicitly, and incomplete history is represented by nulls plus a
machine-readable status rather than fabricated zeros.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import contextlib
import dataclasses
import datetime as dt
import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import threading
import time
import unicodedata
import warnings
from collections import OrderedDict, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
import yaml

from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    acquire_repository_access,
)


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_REPO_ROOT = EXPERIMENT / "cache/repositories"
DEFAULT_HISTORY_CACHE = EXPERIMENT / "cache/process_path_history"
DEFAULT_METRIC_CONTRACT = EXPERIMENT / "config/paper_metric_union.yaml"
DEFAULT_SEMANTICS = EXPERIMENT / "config/process_metric_semantics.yaml"

PROCESS_METRICS = (
    "process_age_days",
    "process_bug_density",
    "process_fix_commits",
    "process_avg_codechurn",
    "process_max_codechurn",
    "process_total_codechurn",
    "process_total_modified_statements",
    "process_total_commits",
    "process_commits_count",
    "process_max_commit_loc_changes",
    "process_avg_commit_loc_changes",
    "process_total_commit_churn",
    "process_commit_churn_added",
    "process_commit_churn_deleted",
    "process_change_pattern_count",
    "process_method_churn_added",
    "process_method_churn_deleted",
    "process_total_method_churn",
    "process_avg_method_loc_changes",
    "process_max_method_loc_changes",
    "process_distinct_authors",
    "process_avg_developer_experience",
    "process_distinct_commit_names",
    "process_avg_commits_per_author",
    "process_avg_code_churn_per_author",
)

SUPPLEMENTAL_PROCESS_FIELDS = (
    "process_avg_code_churn_per_author_released",
)

BUG_RE = re.compile(
    r"\b(?:fix(?:e[ds]?|ing)?|bug(?:s|fix(?:es|ed)?)?|issue|error|crash|problem|"
    r"fail(?:ed|ure|ing)?|defect|patch|correct(?:ed|ion|ive)?)\b",
    re.IGNORECASE,
)
STRONG_BUG_RE = re.compile(
    r"\b(?:bug(?:s|fix(?:es|ed)?)?|issue|error|crash|problem|fail(?:ed|ure|ing)?|defect)\b",
    re.IGNORECASE,
)
REFACTOR_RE = re.compile(
    r"\b(?:refactor(?:ing|ed)?|rename(?:d|s|ing)?|move[ds]?|moving|"
    r"reorgani[sz](?:e|ed|ing|ation)|restructur(?:e|ed|ing)|clean[ -]?up|"
    r"reformat(?:ted|ting)?|rewrite|rewor(?:k|ked|king))\b",
    re.IGNORECASE,
)

EXTRACTOR_ID = "custom-git-entity-history"
EXTRACTOR_VERSION = "2.1.0"
GIT_TIMEOUT_SECONDS = 300
ENTITY_RENAME_MIN_SIMILARITY = 0.60
ENTITY_RENAME_MIN_MARGIN = 0.05
FILE_RENAME_MIN_SIMILARITY = 0.50
FILE_RENAME_MIN_MARGIN = 0.01
FILE_RENAME_MAX_CANDIDATES = 2048
BLOB_CACHE_MAX_BYTES = 64 * 1024 * 1024
BLOB_CACHE_MAX_ENTRIES = 4096
ENTITY_CACHE_MAX_BYTES = 32 * 1024 * 1024
ENTITY_CACHE_MAX_ENTRIES = 2048
LINE_HISTORY_CACHE_MAX_ENTRIES = 2048
RENAME_CACHE_MAX_ENTRIES = 1024
HISTORY_BLOB_FETCH_BATCH_SIZE = 128
EMPTY_TREE_SHA1 = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

HISTORY_SCOPE_POLICY = "exact-observation-cutoff-reachable-dag-no-cross-cutoff-derivation-v2"
MERGE_POLICY = "transparent-if-entity-matches-any-parent-else-first-parent-resolution"
ENTITY_LINEAGE_POLICY = "same-identity-or-validated-rename-edge-fail-closed"
FILE_RENAME_POLICY = "custom-first-parent-raw-tree-dag-unique-similarity-v3"
SOURCE_BYTES_POLICY = "raw-git-bytes-sha256-utf8-surrogateescape-roundtrip"
TMS_POLICY = "distinct-ast-statement-spans-per-commit-v1"


class GitError(RuntimeError):
    """A Git command failed or timed out."""


@dataclasses.dataclass(frozen=True)
class CommitInfo:
    sha: str
    parents: tuple[str, ...]
    committer_time: int
    raw_author_name: str
    raw_author_email: str
    message: str


@dataclasses.dataclass(frozen=True)
class DiffEntry:
    status: str
    old_path: str | None
    new_path: str | None


@dataclasses.dataclass(frozen=True)
class EntityCandidate:
    name: str
    qualified_name: str
    kind: str
    start_line: int
    end_line: int
    snippet: str
    statement_spans: tuple[tuple[int, int], ...]
    statement_parse_ok: bool
    parser: str


@dataclasses.dataclass(frozen=True)
class RenameBoundary:
    commit: str
    parent: str
    old_path: str
    new_path: str
    old_oid: str = ""
    new_oid: str = ""
    similarity: float = 1.0
    runner_up_similarity: float = 0.0
    candidate_count: int = 1
    walker: str = FILE_RENAME_POLICY


@dataclasses.dataclass(frozen=True)
class LineageSegment:
    revision: str
    path: str
    candidate: EntityCandidate


@dataclasses.dataclass(frozen=True)
class AuthoritativeEntity:
    row_id: str
    source_sha256: str
    source_size_bytes: int
    qualified_name: str
    enclosing_class: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    entity_source_sha256: str
    selection_status: str


@dataclasses.dataclass(frozen=True)
class ReplaySeed:
    """One physical entity change found while replaying a file backwards."""

    info: CommitInfo
    entry: DiffEntry
    old_entity: EntityCandidate | None
    new_entity: EntityCandidate
    link_method: str
    old_content: str
    new_content: str
    file_added: int
    file_deleted: int


@dataclasses.dataclass(frozen=True)
class RawPathHistoryRecord:
    """One followed file-history edge with all metadata needed for replay."""

    info: CommitInfo
    entry: DiffEntry
    old_oid: str | None
    new_oid: str | None
    hunks: tuple[tuple[int, int, int, int], ...]
    file_added: int
    file_deleted: int
    merge_parent_oids: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class RawTreeDiffEntry:
    """One first-parent tree edge read without invoking diffcore rename detection."""

    status: str
    old_mode: str
    new_mode: str
    old_oid: str | None
    new_oid: str | None
    old_path: str | None
    new_path: str | None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null", "<na>"} else text


def safe_repo_path(path: str) -> str | None:
    value = path.replace("\\", "/").strip()
    if value.startswith("./"):
        value = value[2:]
    if not value or "\x00" in value or "\n" in value or ":" in value:
        return None
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        return None
    return str(pure)


def validate_revision(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-fA-F]{7,40}(?:\^)?", value))


def normalize_text(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def decode_source_bytes(value: bytes) -> str:
    """Decode source losslessly: surrogate escapes round-trip every Git byte."""

    return value.decode("utf-8", errors="surrogateescape")


def encode_source_text(value: str) -> bytes:
    """Inverse of :func:`decode_source_bytes` for hashing and parser input."""

    return value.encode("utf-8", errors="surrogateescape")


def source_tokens(value: str) -> tuple[str, ...]:
    return tuple(
        re.findall(
            r"[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||::|->|[-+*/%<>{}()[\].,;:=!?&|^~]",
            normalize_text(value),
            flags=re.UNICODE,
        )
    )


def source_similarity(left: str, right: str) -> float:
    a, b = source_tokens(left), source_tokens(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def split_physical_lines(value: str) -> list[str]:
    # Git's textual line unit is LF-delimited. ``str.splitlines()`` also splits
    # form-feed, vertical-tab, NEL, and other Unicode separators, silently
    # changing churn for valid raw source bytes. Preserve every non-LF byte
    # (including CR in CRLF input) and omit only the synthetic empty element
    # after one terminal LF.
    values = value.split("\n")
    if values and values[-1] == "":
        values.pop()
    return values


def line_diff(
    old: str, new: str
) -> tuple[int, int, list[tuple[str, int, int, int, int]]]:
    before, after = split_physical_lines(old), split_physical_lines(new)
    opcodes = list(difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes())
    added = sum(j2 - j1 for tag, _i1, _i2, j1, j2 in opcodes if tag in {"insert", "replace"})
    deleted = sum(i2 - i1 for tag, i1, i2, _j1, _j2 in opcodes if tag in {"delete", "replace"})
    return added, deleted, opcodes


def spans_overlapping(
    spans: Sequence[tuple[int, int]], start_zero: int, end_zero: int
) -> set[tuple[int, int]]:
    if start_zero == end_zero:
        return set()
    first, last = start_zero + 1, end_zero
    return {span for span in spans if span[0] <= last and span[1] >= first}


def modified_statement_count(
    old: EntityCandidate | None,
    new: EntityCandidate | None,
    opcodes: Sequence[tuple[str, int, int, int, int]],
) -> int | None:
    if old is not None and not old.statement_parse_ok:
        return None
    if new is not None and not new.statement_parse_ok:
        return None
    old_spans = () if old is None else tuple(
        (start - old.start_line + 1, end - old.start_line + 1)
        for start, end in old.statement_spans
    )
    new_spans = () if new is None else tuple(
        (start - new.start_line + 1, end - new.start_line + 1)
        for start, end in new.statement_spans
    )
    # A single multi-line AST statement can overlap several diff opcodes.  TMS
    # is a count of distinct statements per commit, not a count of hunk/statement
    # intersections.  Track each parser span once on each side, then use the
    # larger side cardinality so an edited statement is not counted twice as a
    # deletion plus an insertion.
    changed_old: set[tuple[int, int]] = set()
    changed_new: set[tuple[int, int]] = set()
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        changed_old.update(spans_overlapping(old_spans, i1, i2))
        changed_new.update(spans_overlapping(new_spans, j1, j2))
    return max(len(changed_old), len(changed_new))


class GitRepository:
    """Read-only Git CLI facade that works with worktrees and bare clones."""

    def __init__(
        self, path: Path, history_cache_dir: Path | None = None,
        cache_namespace: str = "",
    ):
        self.path = path.resolve()
        self.history_cache_dir = history_cache_dir.resolve() if history_cache_dir else None
        self.cache_namespace = cache_namespace or str(self.path)
        self.path_history_cache_hits = 0
        self.path_history_cache_misses = 0
        self._commit_cache: OrderedDict[str, CommitInfo] = OrderedDict()
        self._blob_cache: OrderedDict[tuple[str, str], tuple[bytes | None, int]] = OrderedDict()
        self._blob_cache_bytes = 0
        self._diff_cache: OrderedDict[
            tuple[str, tuple[str, ...]], tuple[DiffEntry, ...]
        ] = OrderedDict()
        self._revision_cache: dict[str, str] = {}
        self._line_history_cache: OrderedDict[
            tuple[str, str, int, int], tuple[str, ...]
        ] = OrderedDict()
        self._path_history_cache: OrderedDict[tuple[str, str], tuple[str, ...]] = OrderedDict()
        self._raw_path_history_cache: OrderedDict[
            tuple[str, str, str], tuple[RawPathHistoryRecord, ...]
        ] = OrderedDict()
        self._path_topology_cache: OrderedDict[
            tuple[str, str, str], dict[str, tuple[str, ...]]
        ] = OrderedDict()
        self._true_parent_cache: OrderedDict[str, tuple[str, ...]] = OrderedDict()
        self._oid_blob_cache: OrderedDict[str, tuple[bytes, int]] = OrderedDict()
        self._oid_blob_cache_bytes = 0
        self._rename_cache: OrderedDict[tuple[str, str], tuple[RenameBoundary, ...]] = OrderedDict()
        self._raw_tree_diff_cache: OrderedDict[str, tuple[RawTreeDiffEntry, ...]] = OrderedDict()
        self._ancestor_cache: OrderedDict[tuple[str, str], bool] = OrderedDict()
        self._shallow: bool | None = None
        value = self.git("rev-parse", "--git-dir").strip()
        if not value:
            raise GitError(f"not a Git repository: {self.path}")

    def git_bytes(self, *args: str, timeout: int = GIT_TIMEOUT_SECONDS) -> bytes:
        env = os.environ.copy()
        env.update({
            "LC_ALL": "C", "LANG": "C", "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1",
            "GIT_ATTR_SOURCE": EMPTY_TREE_SHA1,
            "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "gc.auto",
            "GIT_CONFIG_VALUE_0": "0",
        })
        try:
            result = subprocess.run(
                ["git", "-C", str(self.path), *args],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitError(f"git timed out: {' '.join(args[:4])}") from exc
        if result.returncode != 0:
            error = result.stderr.decode("utf-8", errors="replace").strip()
            raise GitError(f"git {' '.join(args[:5])}: {error[:1000]}")
        return result.stdout

    def git(self, *args: str, timeout: int = GIT_TIMEOUT_SECONDS) -> str:
        return self.git_bytes(*args, timeout=timeout).decode("utf-8", errors="replace")

    def resolve_commit(self, revision: str) -> str:
        if not validate_revision(revision):
            raise GitError(f"unsafe or invalid revision: {revision!r}")
        if revision in self._revision_cache:
            return self._revision_cache[revision]
        resolved = self.git("rev-parse", "--verify", f"{revision}^{{commit}}").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40,64}", resolved):
            raise GitError(f"revision did not resolve to an object id: {revision!r}")
        self._revision_cache[revision] = resolved
        return resolved

    def resolve_commits(self, revisions: Sequence[str]) -> dict[str, str]:
        ordered = list(dict.fromkeys(revisions))
        if not ordered:
            return {}
        unresolved = [value for value in ordered if value not in self._revision_cache]
        if unresolved:
            for value in unresolved:
                if not validate_revision(value):
                    raise GitError(f"unsafe or invalid revision: {value!r}")
            output = self.git("rev-parse", *[f"{value}^{{commit}}" for value in unresolved])
            values = [line.strip().lower() for line in output.splitlines() if line.strip()]
            if len(values) != len(unresolved) or not all(
                re.fullmatch(r"[0-9a-f]{40,64}", value) for value in values
            ):
                raise GitError("batched revision resolution returned an invalid mapping")
            self._revision_cache.update(zip(unresolved, values, strict=True))
        return {value: self._revision_cache[value] for value in ordered}

    def is_shallow(self) -> bool:
        if self._shallow is None:
            self._shallow = self.git("rev-parse", "--is-shallow-repository").strip().lower() == "true"
        return self._shallow

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        key = (ancestor, descendant)
        if key in self._ancestor_cache:
            value = self._ancestor_cache.pop(key)
            self._ancestor_cache[key] = value
            return value
        value = ancestor == descendant
        if not value:
            value = self.git("merge-base", ancestor, descendant).strip().lower() == ancestor
        self._ancestor_cache[key] = value
        if len(self._ancestor_cache) > 32768:
            self._ancestor_cache.popitem(last=False)
        return value

    def blob_bytes(self, revision: str, path: str) -> bytes | None:
        key = (revision, path)
        if key in self._blob_cache:
            value, _size = self._blob_cache.pop(key)
            self._blob_cache[key] = (value, _size)
            return value
        try:
            raw = self.git_bytes("cat-file", "-p", f"{revision}:{path}")
        except GitError:
            self._blob_cache[key] = (None, 0)
            if len(self._blob_cache) > BLOB_CACHE_MAX_ENTRIES:
                self._blob_cache.popitem(last=False)
            return None
        self._blob_cache[key] = (raw, len(raw))
        self._blob_cache_bytes += len(raw)
        while (
            len(self._blob_cache) > BLOB_CACHE_MAX_ENTRIES
            or self._blob_cache_bytes > BLOB_CACHE_MAX_BYTES
        ):
            _old_key, (_old_value, old_size) = self._blob_cache.popitem(last=False)
            self._blob_cache_bytes -= old_size
        return raw

    def blob(self, revision: str, path: str) -> str | None:
        raw = self.blob_bytes(revision, path)
        return None if raw is None else decode_source_bytes(raw)

    def commit_info(self, sha: str) -> CommitInfo:
        if sha in self._commit_cache:
            value = self._commit_cache.pop(sha)
            self._commit_cache[sha] = value
            return value
        # Read the commit object itself. `git show -s` can still inspect the
        # referenced tree in a partial clone and accidentally request a
        # promised blob; cat-file keeps metadata reads strictly local.
        raw = self.git_bytes("cat-file", "commit", sha).decode(
            "utf-8", errors="replace"
        )
        headers, separator, message = raw.partition("\n\n")
        if not separator:
            raise GitError(f"cannot parse commit object for {sha}")
        parents: list[str] = []
        author_line = ""
        committer_line = ""
        for line in headers.splitlines():
            if line.startswith("parent "):
                parents.append(line[7:].strip().lower())
            elif line.startswith("author "):
                author_line = line[7:]
            elif line.startswith("committer "):
                committer_line = line[10:]
        author_match = re.match(r"^(.*) <([^<>]*)> (-?\d+) [+-]\d{4}$", author_line)
        committer_match = re.match(r"^.* <[^<>]*> (-?\d+) [+-]\d{4}$", committer_line)
        if author_match is None or committer_match is None:
            raise GitError(f"cannot parse author/committer metadata for {sha}")
        info = CommitInfo(
            sha=sha.lower(), parents=tuple(parents),
            committer_time=int(committer_match.group(1)),
            raw_author_name=author_match.group(1).strip(),
            raw_author_email=author_match.group(2).strip(),
            message=message.strip(),
        )
        self._commit_cache[sha] = info
        if len(self._commit_cache) > 32768:
            self._commit_cache.popitem(last=False)
        return info

    def diff_entries(
        self, sha: str, paths: Sequence[str] = (),
    ) -> tuple[DiffEntry, ...]:
        selected_paths = tuple(sorted({
            value for value in paths if safe_repo_path(value) == value
        }))
        key = (sha, selected_paths)
        if key in self._diff_cache:
            value = self._diff_cache.pop(key)
            self._diff_cache[key] = value
            return value
        pathspecs = tuple(f":(literal){value}" for value in selected_paths)
        info = self.commit_info(sha)
        if info.parents:
            raw = self.git_bytes(
                "diff", "--name-status", "-z", "--find-renames=50%",
                info.parents[0], sha, "--", *pathspecs,
            )
        else:
            raw = self.git_bytes(
                "diff-tree", "--root", "--no-commit-id", "-r", "--name-status", "-z",
                "--find-renames=50%", sha, "--", *pathspecs,
            )
        parts = raw.split(b"\x00")
        entries: list[DiffEntry] = []
        index = 0
        while index < len(parts) and parts[index]:
            status = parts[index].decode("ascii", errors="replace")
            index += 1
            if status.startswith(("R", "C")):
                if index + 1 >= len(parts):
                    raise GitError(f"truncated rename entry in {sha}")
                old_path = parts[index].decode("utf-8", errors="surrogateescape")
                new_path = parts[index + 1].decode("utf-8", errors="surrogateescape")
                index += 2
            else:
                if index >= len(parts):
                    raise GitError(f"truncated diff entry in {sha}")
                path = parts[index].decode("utf-8", errors="surrogateescape")
                index += 1
                old_path = None if status.startswith("A") else path
                new_path = None if status.startswith("D") else path
            entries.append(DiffEntry(status=status, old_path=old_path, new_path=new_path))
        result = tuple(entries)
        self._diff_cache[key] = result
        if len(self._diff_cache) > 32768:
            self._diff_cache.popitem(last=False)
        return result

    def line_history(self, revision: str, path: str, start: int, end: int) -> tuple[str, ...]:
        key = (revision, path, start, end)
        if key in self._line_history_cache:
            value = self._line_history_cache.pop(key)
            self._line_history_cache[key] = value
            return value
        marker = "__PROCESS_COMMIT__"
        output = self.git(
            "log", "--no-color", "--no-ext-diff", f"--format={marker}%H",
            "-L", f"{start},{end}:{path}", revision,
            timeout=GIT_TIMEOUT_SECONDS,
        )
        commits = []
        seen: set[str] = set()
        for match in re.finditer(rf"(?m)^{re.escape(marker)}([0-9a-fA-F]{{40,64}})$", output):
            sha = match.group(1).lower()
            if sha not in seen:
                commits.append(sha)
                seen.add(sha)
        if not commits:
            raise GitError(f"git -L returned no commits for {revision}:{path}:{start}-{end}")
        value = tuple(commits)
        self._line_history_cache[key] = value
        if len(self._line_history_cache) > LINE_HISTORY_CACHE_MAX_ENTRIES:
            self._line_history_cache.popitem(last=False)
        return value

    def path_history(self, revision: str, path: str) -> tuple[str, ...]:
        """All commits touching a file lineage, without expensive patch output."""

        key = (revision, path)
        if key in self._path_history_cache:
            value = self._path_history_cache.pop(key)
            self._path_history_cache[key] = value
            return value
        cache_path: Path | None = None
        if self.history_cache_dir is not None:
            cache_key = hashlib.sha256(
                ("path-history-v1\x00" + self.cache_namespace + "\x00"
                 + revision + "\x00" + path).encode("utf-8")
            ).hexdigest()
            cache_path = self.history_cache_dir / cache_key[:2] / f"{cache_key}.json"
            if cache_path.is_file():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    cached_commits = tuple(cached["commits"])
                    if (
                        cached.get("schema_version") == 1
                        and cached.get("namespace") == self.cache_namespace
                        and cached.get("revision") == revision
                        and cached.get("path") == path
                        and cached_commits
                        and all(re.fullmatch(r"[0-9a-f]{40,64}", sha) for sha in cached_commits)
                    ):
                        self.path_history_cache_hits += 1
                        self._path_history_cache[key] = cached_commits
                        return cached_commits
                except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                    # A truncated cache record is never authoritative; recompute
                    # it and atomically replace it below.
                    pass
        self.path_history_cache_misses += 1
        marker = "__PROCESS_COMMIT__"
        output = self.git(
            "log", "--no-color", "--no-ext-diff", "--follow", "--find-renames=50%",
            "--no-patch", f"--format={marker}%H", revision, "--", path,
            timeout=GIT_TIMEOUT_SECONDS,
        )
        commits: list[str] = []
        seen: set[str] = set()
        for match in re.finditer(rf"(?m)^{re.escape(marker)}([0-9a-fA-F]{{40,64}})$", output):
            sha = match.group(1).lower()
            if sha not in seen:
                commits.append(sha)
                seen.add(sha)
        if not commits:
            raise GitError(f"path history returned no commits for {revision}:{path}")
        value = tuple(commits)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            document = {
                "schema_version": 1, "namespace": self.cache_namespace,
                "revision": revision, "path": path, "commits": list(value),
            }
            temporary = cache_path.with_name(
                f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            temporary.write_text(
                json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, cache_path)
        self._path_history_cache[key] = value
        if len(self._path_history_cache) > LINE_HISTORY_CACHE_MAX_ENTRIES:
            self._path_history_cache.popitem(last=False)
        return value

    @staticmethod
    def _parse_raw_history(
        output: bytes, true_parents: Mapping[str, tuple[str, ...]] | None = None,
    ) -> tuple[RawPathHistoryRecord, ...]:
        marker = b"\x00PROCESS_PATH_HISTORY_V1\x00"
        records: list[RawPathHistoryRecord] = []
        for chunk in output.split(marker)[1:]:
            fields = chunk.split(b"\x00", 6)
            if len(fields) != 7:
                raise GitError("truncated raw path-history metadata")
            sha_b, parents_b, time_b, name_b, email_b, message_b, raw = fields
            sha = sha_b.decode("ascii", errors="replace").lower()
            parents = tuple(parents_b.decode("ascii", errors="replace").lower().split())
            if true_parents is not None:
                parents = true_parents.get(sha, parents)
            try:
                committer_time = int(time_b)
            except ValueError as exc:
                raise GitError(f"invalid raw history timestamp for {sha}") from exc
            raw = raw.lstrip(b"\x00\n")
            metadata_b, separator, remainder = raw.partition(b"\x00")
            if not separator or not metadata_b.startswith(b":"):
                if len(parents) > 1:
                    records.append(RawPathHistoryRecord(
                        info=CommitInfo(
                            sha=sha, parents=parents, committer_time=committer_time,
                            raw_author_name=name_b.decode("utf-8", errors="replace").strip(),
                            raw_author_email=email_b.decode("utf-8", errors="replace").strip(),
                            message=message_b.decode("utf-8", errors="replace").strip(),
                        ),
                        entry=DiffEntry("MERGE_PENDING", None, None),
                        old_oid=None, new_oid=None, hunks=(),
                        file_added=0, file_deleted=0,
                    ))
                    continue
                raise GitError(f"raw history record has no diff edge for {sha}")
            metadata = metadata_b[1:].decode("ascii", errors="replace").split()
            if len(metadata) != 5:
                raise GitError(f"invalid raw diff metadata for {sha}: {metadata!r}")
            _old_mode, _new_mode, old_oid, new_oid, status = metadata
            if status.startswith(("R", "C")):
                old_path_b, separator, remainder = remainder.partition(b"\x00")
                new_path_b, separator2, patch = remainder.partition(b"\x00")
                if not separator or not separator2:
                    raise GitError(f"invalid raw rename paths for {sha}")
                old_path = old_path_b.decode("utf-8", errors="surrogateescape")
                new_path = new_path_b.decode("utf-8", errors="surrogateescape")
            else:
                one_path_b, separator, patch = remainder.partition(b"\x00")
                if not separator:
                    raise GitError(f"invalid raw diff path for {sha}")
                one_path = one_path_b.decode("utf-8", errors="surrogateescape")
                old_path = None if status.startswith("A") else one_path
                new_path = None if status.startswith("D") else one_path
            patch_bytes = patch.lstrip(b"\x00\n")
            hunks: list[tuple[int, int, int, int]] = []
            for match in re.finditer(
                rb"(?m)^@@ -(?P<old>\d+)(?:,(?P<old_count>\d+))? "
                rb"\+(?P<new>\d+)(?:,(?P<new_count>\d+))? @@",
                patch_bytes,
            ):
                hunks.append((
                    int(match.group("old")), int(match.group("old_count") or "1"),
                    int(match.group("new")), int(match.group("new_count") or "1"),
                ))
            if not hunks and old_oid != new_oid:
                # Binary diffs cannot be parsed as source and mode-only changes
                # have identical OIDs. Every textual source change needs hunks.
                raise GitError(f"raw source diff has no textual hunks for {sha}")
            zero_oid = set(old_oid) == {"0"}
            zero_new_oid = set(new_oid) == {"0"}
            records.append(RawPathHistoryRecord(
                info=CommitInfo(
                    sha=sha, parents=parents, committer_time=committer_time,
                    raw_author_name=name_b.decode("utf-8", errors="replace").strip(),
                    raw_author_email=email_b.decode("utf-8", errors="replace").strip(),
                    message=message_b.decode("utf-8", errors="replace").strip(),
                ),
                entry=DiffEntry(status=status, old_path=old_path, new_path=new_path),
                old_oid=None if zero_oid else old_oid.lower(),
                new_oid=None if zero_new_oid else new_oid.lower(),
                hunks=tuple(hunks),
                file_added=sum(value[3] for value in hunks),
                file_deleted=sum(value[1] for value in hunks),
            ))
        if not records:
            raise GitError("raw followed path history returned no records")
        return tuple(records)

    def raw_path_history(
        self, revision: str, path: str, exclude_revision: str = "",
    ) -> tuple[RawPathHistoryRecord, ...]:
        """One raw Git stream for a literal path segment.

        Rename segments are stitched explicitly by ``ProcessAnalyzer``. Turning
        rename detection off here avoids Git diffcore requesting arbitrary
        promised candidate blobs and makes runtime proportional to this path.
        """

        key = (revision, path, exclude_revision)
        if key in self._raw_path_history_cache:
            value = self._raw_path_history_cache.pop(key)
            self._raw_path_history_cache[key] = value
            return value
        cache_path: Path | None = None
        if self.history_cache_dir is not None:
            cache_key = hashlib.sha256(
                ("raw-path-history-v9\x00" + self.cache_namespace + "\x00"
                 + revision + "\x00" + exclude_revision + "\x00" + path).encode("utf-8")
            ).hexdigest()
            cache_path = self.history_cache_dir / "raw-v9" / cache_key[:2] / f"{cache_key}.json"
            if cache_path.is_file():
                try:
                    document = json.loads(cache_path.read_text(encoding="utf-8"))
                    signed_payload = {
                        "schema_version": document.get("schema_version"),
                        "namespace": document.get("namespace"),
                        "revision": document.get("revision"),
                        "exclude_revision": document.get("exclude_revision", ""),
                        "path": document.get("path"),
                        "records": document.get("records"),
                    }
                    payload_hash = hashlib.sha256(json.dumps(
                        signed_payload, sort_keys=True, ensure_ascii=True,
                        separators=(",", ":"),
                    ).encode("ascii")).hexdigest()
                    if (
                        document.get("schema_version") == 9
                        and document.get("namespace") == self.cache_namespace
                        and document.get("revision") == revision
                        and document.get("exclude_revision", "") == exclude_revision
                        and document.get("path") == path
                        and document.get("content_sha256") == payload_hash
                    ):
                        loaded = tuple(
                            RawPathHistoryRecord(
                                info=CommitInfo(
                                    **{
                                        **item["info"],
                                        "parents": tuple(item["info"].get("parents", [])),
                                    }
                                ),
                                entry=DiffEntry(**item["entry"]),
                                old_oid=item.get("old_oid"), new_oid=item.get("new_oid"),
                                hunks=tuple(tuple(int(value) for value in hunk)
                                            for hunk in item.get("hunks", [])),
                                file_added=int(item.get("file_added", 0)),
                                file_deleted=int(item.get("file_deleted", 0)),
                                merge_parent_oids=tuple(item.get("merge_parent_oids", [])),
                            )
                            for item in document["records"]
                        )
                        if loaded and all(
                            re.fullmatch(r"[0-9a-f]{40,64}", item.info.sha)
                            for item in loaded
                        ):
                            self.path_history_cache_hits += 1
                            self._raw_path_history_cache[key] = loaded
                            return loaded
                except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                    pass
        self.path_history_cache_misses += 1
        marker_format = (
            "%x00PROCESS_PATH_HISTORY_V1%x00%H%x00%P%x00%ct%x00"
            "%an%x00%ae%x00%B%x00"
        )
        revisions = [revision]
        if exclude_revision:
            revisions.append(f"^{exclude_revision}")
        output = self.git_bytes(
            "log", "--full-history", "--simplify-merges", "--topo-order",
            "--no-color", "--no-ext-diff", "--no-renames", "--parents",
            "--raw", "-z", "-p", "--unified=0", "--no-abbrev",
            f"--format={marker_format}",
            *revisions, "--", path, timeout=max(GIT_TIMEOUT_SECONDS, 1800),
        )
        marker = b"\x00PROCESS_PATH_HISTORY_V1\x00"
        listed = [
            chunk.split(b"\x00", 1)[0].decode("ascii", errors="replace").lower()
            for chunk in output.split(marker)[1:]
        ]
        parsed = self._parse_raw_history(output, self.commit_true_parents(listed))
        enriched: list[RawPathHistoryRecord] = []
        for record in parsed:
            if record.entry.status != "MERGE_PENDING":
                enriched.append(record)
                continue
            parent_oids: list[str] = []
            for parent in record.info.parents:
                try:
                    parent_oids.append(self.blob_oid(parent, path))
                except GitError:
                    parent_oids.append("")
            try:
                new_oid = self.blob_oid(record.info.sha, path)
            except GitError:
                new_oid = ""
            status = (
                "M" if new_oid and any(parent_oids)
                else "A" if new_oid
                else "D" if any(parent_oids)
                else "M"
            )
            enriched.append(dataclasses.replace(
                record,
                entry=DiffEntry(
                    status,
                    path if any(parent_oids) else None,
                    path if new_oid else None,
                ),
                old_oid=parent_oids[0] or None,
                new_oid=new_oid or None,
                merge_parent_oids=tuple(parent_oids),
            ))
        value = tuple(enriched)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            document = {
                "schema_version": 9, "namespace": self.cache_namespace,
                "revision": revision, "exclude_revision": exclude_revision,
                "path": path,
                "records": [{
                    "info": dataclasses.asdict(item.info),
                    "entry": dataclasses.asdict(item.entry),
                    "old_oid": item.old_oid, "new_oid": item.new_oid,
                    "hunks": item.hunks, "file_added": item.file_added,
                    "file_deleted": item.file_deleted,
                    "merge_parent_oids": item.merge_parent_oids,
                } for item in value],
            }
            document["content_sha256"] = hashlib.sha256(json.dumps(
                document, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
            ).encode("ascii")).hexdigest()
            temporary = cache_path.with_name(
                f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            temporary.write_text(
                json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, cache_path)
        self._raw_path_history_cache[key] = value
        if len(self._raw_path_history_cache) > 256:
            self._raw_path_history_cache.popitem(last=False)
        return value

    def commit_true_parents(self, shas: Sequence[str]) -> dict[str, tuple[str, ...]]:
        """Real parent edges for commits listed under path-limited rewriting.

        ``--parents`` is required so ``git log`` lists the same nodes as
        ``git rev-list``, but it rewrites ``%P`` to the simplified parents.
        Merge classification and merge-parent blob resolution need the true
        edges, so they are read back with ``--no-walk`` (no traversal, hence
        no rewriting).
        """

        unresolved = [sha for sha in dict.fromkeys(shas) if sha not in self._true_parent_cache]
        for start in range(0, len(unresolved), 500):
            batch = unresolved[start:start + 500]
            output = self.git(
                "rev-list", "--no-walk", "--parents", *batch,
                timeout=max(GIT_TIMEOUT_SECONDS, 1800),
            )
            for line in output.splitlines():
                values = tuple(value.lower() for value in line.split())
                if not values or not all(
                    re.fullmatch(r"[0-9a-f]{40,64}", value) for value in values
                ):
                    raise GitError(f"invalid true-parent record: {line!r}")
                self._true_parent_cache[values[0]] = values[1:]
        missing = [sha for sha in shas if sha not in self._true_parent_cache]
        if missing:
            raise GitError(f"true parents unresolved for {missing[0]}")
        resolved = {sha: self._true_parent_cache[sha] for sha in shas}
        while len(self._true_parent_cache) > 262144:
            self._true_parent_cache.popitem(last=False)
        return resolved

    def path_history_topology(
        self, revision: str, path: str, exclude_revision: str = "",
    ) -> dict[str, tuple[str, ...]]:
        """Path-limited reachable DAG with Git's rewritten relevant parents."""

        key = (revision, path, exclude_revision)
        cached = self._path_topology_cache.get(key)
        if cached is not None:
            self._path_topology_cache.move_to_end(key)
            return cached
        revisions = [revision]
        if exclude_revision:
            revisions.append(f"^{exclude_revision}")
        output = self.git(
            "rev-list", "--full-history", "--simplify-merges", "--topo-order", "--parents",
            *revisions, "--", path, timeout=max(GIT_TIMEOUT_SECONDS, 1800),
        )
        topology: dict[str, tuple[str, ...]] = {}
        for line in output.splitlines():
            values = tuple(value.lower() for value in line.split())
            if not values or not all(re.fullmatch(r"[0-9a-f]{40,64}", value) for value in values):
                raise GitError(f"invalid path topology record for {revision}:{path}")
            topology[values[0]] = values[1:]
        if not topology:
            raise GitError(f"path topology returned no commits for {revision}:{path}")
        self._path_topology_cache[key] = topology
        if len(self._path_topology_cache) > 256:
            self._path_topology_cache.popitem(last=False)
        return topology

    def prime_raw_path_histories(
        self, revisions: Sequence[str], path: str,
    ) -> dict[str, Any]:
        """Prime only exact-cutoff raw histories.

        Git's path-history simplification is cutoff-sensitive, especially at
        merges and delete/reintroduce boundaries.  Filtering a later cutoff's
        log by graph reachability is therefore not equivalent to executing the
        path query at the earlier cutoff.  Exact duplicate revisions still hit
        the ordinary cache, but no cross-cutoff result is ever derived.
        """

        mapping = self.resolve_commits(revisions)
        observations = list(dict.fromkeys(mapping.values()))
        if not observations:
            return {
                "observations": 0, "exact_cutoffs": 0,
                "derived": 0, "cross_cutoff_derivation_disabled": True,
            }
        for observation in observations:
            self.raw_path_history(observation, path)
        return {
            "observations": len(observations), "exact_cutoffs": len(observations),
            "derived": 0,
            "cross_cutoff_derivation_disabled": True,
        }

    def blob_oid(self, revision: str, path: str) -> str:
        value = self.git("rev-parse", "--verify", f"{revision}:{path}").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40,64}", value):
            raise GitError(f"cannot resolve blob OID for {revision}:{path}")
        return value

    def blobs_by_oid(self, oids: Sequence[str]) -> dict[str, bytes]:
        """Read many already-local blobs through one cat-file batch process."""

        ordered = list(dict.fromkeys(oid.lower() for oid in oids if oid))
        result: dict[str, bytes] = {}
        missing: list[str] = []
        for oid in ordered:
            if oid in self._oid_blob_cache:
                value, size = self._oid_blob_cache.pop(oid)
                self._oid_blob_cache[oid] = (value, size)
                result[oid] = value
            else:
                missing.append(oid)
        if missing:
            # git_bytes does not expose stdin; keep this one bounded batch
            # explicit while retaining the exact same hardened environment.
            env = os.environ.copy()
            env.update({
                "LC_ALL": "C", "LANG": "C", "GIT_OPTIONAL_LOCKS": "0",
                "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1",
                "GIT_ATTR_SOURCE": EMPTY_TREE_SHA1,
                "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "gc.auto",
                "GIT_CONFIG_VALUE_0": "0",
            })
            completed = subprocess.run(
                ["git", "-C", str(self.path), "cat-file", "--batch"],
                input=("\n".join(missing) + "\n").encode("ascii"),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                timeout=max(GIT_TIMEOUT_SECONDS, 1800), check=False,
            )
            if completed.returncode != 0:
                raise GitError(
                    "batched historical blob read failed: "
                    + completed.stderr.decode("utf-8", errors="replace")[-1000:]
                )
            position = 0
            for expected in missing:
                newline = completed.stdout.find(b"\n", position)
                if newline < 0:
                    raise GitError("truncated cat-file batch header")
                header = completed.stdout[position:newline].decode("ascii", errors="replace")
                parts = header.split()
                if len(parts) != 3 or parts[0].lower() != expected or parts[1] != "blob":
                    raise GitError(f"unexpected cat-file batch header: {header!r}")
                size = int(parts[2])
                start, end = newline + 1, newline + 1 + size
                if end >= len(completed.stdout) or completed.stdout[end:end + 1] != b"\n":
                    raise GitError(f"truncated cat-file blob payload for {expected}")
                value = completed.stdout[start:end]
                result[expected] = value
                self._oid_blob_cache[expected] = (value, size)
                self._oid_blob_cache_bytes += size
                position = end + 1
            while (
                len(self._oid_blob_cache) > BLOB_CACHE_MAX_ENTRIES
                or self._oid_blob_cache_bytes > BLOB_CACHE_MAX_BYTES
            ):
                _old_oid, (_old_value, old_size) = self._oid_blob_cache.popitem(last=False)
                self._oid_blob_cache_bytes -= old_size
        return result

    def missing_path_objects(
        self, revision: str, paths: Sequence[str],
    ) -> tuple[str, ...]:
        """List promised objects for tracked paths without fetching them."""

        safe_paths = sorted({value for value in paths if safe_repo_path(value) == value})
        if not safe_paths:
            return ()
        # Stessi flag di traversata di raw_path_history: la semplificazione di
        # default elenca meno commit, quindi meno blob, e in un clone parziale
        # il diff della storia completa finisce per chiedere oggetti mai
        # prefetchati mentre il lazy fetch e' disabilitato.
        output = self.git(
            "rev-list", "--objects", "--missing=print",
            "--full-history", "--simplify-merges", revision, "--", *safe_paths,
            timeout=max(GIT_TIMEOUT_SECONDS, 1800),
        )
        missing = []
        for line in output.splitlines():
            if line.startswith("?"):
                oid = line[1:].split(None, 1)[0].lower()
                if re.fullmatch(r"[0-9a-f]{40,64}", oid):
                    missing.append(oid)
        return tuple(dict.fromkeys(missing))

    @staticmethod
    def _parse_raw_tree_diff(output: bytes) -> tuple[RawTreeDiffEntry, ...]:
        parts = output.split(b"\x00")
        result: list[RawTreeDiffEntry] = []
        index = 0
        while index < len(parts) and parts[index]:
            metadata_b = parts[index]
            index += 1
            if not metadata_b.startswith(b":"):
                raise GitError("raw tree diff contains malformed metadata")
            metadata = metadata_b[1:].decode("ascii", errors="strict").split()
            if len(metadata) != 5:
                raise GitError(f"raw tree diff metadata has {len(metadata)} fields")
            old_mode, new_mode, old_oid, new_oid, status = metadata
            if status.startswith(("R", "C")):
                if index + 1 >= len(parts):
                    raise GitError("raw tree diff contains a truncated rename/copy")
                old_path = parts[index].decode("utf-8", errors="surrogateescape")
                new_path = parts[index + 1].decode("utf-8", errors="surrogateescape")
                index += 2
            else:
                if index >= len(parts):
                    raise GitError("raw tree diff contains a truncated path")
                one_path = parts[index].decode("utf-8", errors="surrogateescape")
                index += 1
                old_path = None if status.startswith("A") else one_path
                new_path = None if status.startswith("D") else one_path
            result.append(RawTreeDiffEntry(
                status=status, old_mode=old_mode, new_mode=new_mode,
                old_oid=None if set(old_oid) == {"0"} else old_oid.lower(),
                new_oid=None if set(new_oid) == {"0"} else new_oid.lower(),
                old_path=old_path, new_path=new_path,
            ))
        return tuple(result)

    def raw_tree_diff(self, sha: str) -> tuple[RawTreeDiffEntry, ...]:
        """Read a commit's first-parent tree edge without diffcore or blob access."""

        if sha in self._raw_tree_diff_cache:
            value = self._raw_tree_diff_cache.pop(sha)
            self._raw_tree_diff_cache[sha] = value
            return value
        info = self.commit_info(sha)
        if not info.parents:
            value: tuple[RawTreeDiffEntry, ...] = ()
        else:
            output = self.git_bytes(
                "diff", "--raw", "-z", "--no-abbrev", "--no-renames",
                info.parents[0], sha, timeout=max(GIT_TIMEOUT_SECONDS, 1800),
            )
            value = self._parse_raw_tree_diff(output)
        self._raw_tree_diff_cache[sha] = value
        if len(self._raw_tree_diff_cache) > RENAME_CACHE_MAX_ENTRIES:
            self._raw_tree_diff_cache.popitem(last=False)
        return value

    def path_segment_commits(self, revision: str, path: str) -> tuple[str, ...]:
        """Commits reachable from ``revision`` that touch one literal path."""

        marker = "PROCESS_RENAME_WALK_V1:"
        output = self.git(
            "log", "--full-history", "--topo-order", "--no-color", "--no-ext-diff",
            "--no-patch",
            f"--format={marker}%H", revision, "--", path,
            timeout=max(GIT_TIMEOUT_SECONDS, 1800),
        )
        values = tuple(
            line[len(marker):].strip().lower()
            for line in output.splitlines() if line.startswith(marker)
        )
        if not values:
            raise GitError(f"rename walker found no path history for {revision}:{path}")
        return values

    def validated_rename_at_addition(
        self, sha: str, current_path: str, ensure_objects: Any | None,
        maximum_candidates: int,
    ) -> RenameBoundary | None:
        """Return one proven first-parent rename, or None for an introduction."""

        info = self.commit_info(sha)
        if not info.parents or len(info.parents) > 1:
            return None
        changes = self.raw_tree_diff(sha)
        target_additions = [
            item for item in changes
            if item.status == "A" and item.new_path == current_path and item.new_oid
        ]
        if not target_additions:
            raise GitError(f"expected one addition for {current_path} at {sha}")
        if len(target_additions) != 1:
            raise GitError(f"multiple additions for {current_path} at {sha}")
        target = target_additions[0]
        additions = [item for item in changes if item.status == "A" and item.new_oid]
        deletions = [item for item in changes if item.status == "D" and item.old_oid]
        if not deletions:
            return None
        exact_old = [item for item in deletions if item.old_oid == target.new_oid]
        exact_new = [item for item in additions if item.new_oid == target.new_oid]
        # Il tetto protegge il ramo per similarita', che legge ogni blob della
        # commit e li confronta a coppie.  Il rinomino a blob identico si decide
        # confrontando OID, costo lineare e nessuna lettura: un movimento di
        # directory con migliaia di file non ha motivo di fallire qui.
        candidate_count = len(additions) + len(deletions)
        if not exact_old:
            if candidate_count > maximum_candidates:
                raise GitError(
                    f"rename edge {sha} has {candidate_count} add/delete candidates; "
                    f"safe limit is {maximum_candidates}"
                )
        if exact_old:
            if len(exact_old) != 1 or len(exact_new) != 1:
                raise GitError(
                    f"exact-blob rename into {current_path} is ambiguous at {sha}"
                )
            chosen = exact_old[0]
            score, runner_up = 1.0, 0.0
        else:
            candidate_oids = [
                item.old_oid for item in deletions if item.old_oid
            ] + [item.new_oid for item in additions if item.new_oid]
            if ensure_objects is not None:
                ensure_objects(candidate_oids)
            raw = self.blobs_by_oid(candidate_oids)
            target_raw = raw.get(target.new_oid or "")
            if target_raw is None:
                raise GitError(f"rename target blob is unavailable at {sha}")
            target_text = decode_source_bytes(target_raw)
            ranked_old = sorted([(
                source_similarity(
                    decode_source_bytes(raw[item.old_oid or ""]), target_text
                ),
                item.old_path or "", item,
            ) for item in deletions if item.old_oid in raw], reverse=True)
            if not ranked_old or ranked_old[0][0] < FILE_RENAME_MIN_SIMILARITY:
                return None
            score = ranked_old[0][0]
            runner_up = ranked_old[1][0] if len(ranked_old) > 1 else 0.0
            if len(ranked_old) > 1 and score - runner_up < FILE_RENAME_MIN_MARGIN:
                raise GitError(
                    f"rename predecessor into {current_path} is ambiguous at {sha}: "
                    f"score={score:.6f}, runner_up={runner_up:.6f}"
                )
            chosen = ranked_old[0][2]
            chosen_raw = raw.get(chosen.old_oid or "")
            if chosen_raw is None:
                raise GitError(f"rename predecessor blob is unavailable at {sha}")
            chosen_text = decode_source_bytes(chosen_raw)
            ranked_new = sorted([(
                source_similarity(
                    chosen_text, decode_source_bytes(raw[item.new_oid or ""])
                ),
                item.new_path or "", item,
            ) for item in additions if item.new_oid in raw], reverse=True)
            if not ranked_new or ranked_new[0][2].new_path != current_path:
                raise GitError(
                    f"rename edge is not bidirectionally unique for {current_path} at {sha}"
                )
            new_runner_up = ranked_new[1][0] if len(ranked_new) > 1 else 0.0
            if (
                ranked_new[0][0] < FILE_RENAME_MIN_SIMILARITY
                or (len(ranked_new) > 1
                    and ranked_new[0][0] - new_runner_up < FILE_RENAME_MIN_MARGIN)
            ):
                raise GitError(f"rename target from {chosen.old_path} is ambiguous at {sha}")
        if not chosen.old_path or not target.new_path:
            raise GitError(f"rename edge lacks paths at {sha}")
        return RenameBoundary(
            commit=sha, parent=info.parents[0], old_path=chosen.old_path,
            new_path=target.new_path, old_oid=chosen.old_oid or "",
            new_oid=target.new_oid or "", similarity=score,
            runner_up_similarity=runner_up, candidate_count=candidate_count,
        )

    def rename_chain(
        self, revision: str, path: str, ensure_objects: Any | None = None,
        *, maximum_candidates: int = FILE_RENAME_MAX_CANDIDATES,
    ) -> tuple[RenameBoundary, ...]:
        """Follow file renames using raw first-parent tree edges.

        This deliberately avoids ``git log --follow`` and Git diffcore.  Raw
        tree metadata is safe in a partial clone; only a bounded add/delete
        candidate set is materialized, through the caller's audited object
        fetch callback.  A predecessor must be a bidirectionally unique content
        match (new target -> old deletion and old deletion -> new addition).
        Ambiguity fails closed instead of choosing a path heuristically.
        """

        key = (revision, path)
        if key in self._rename_cache:
            value = self._rename_cache.pop(key)
            self._rename_cache[key] = value
            return value
        resolved = self.resolve_commit(revision)
        current_revision, current_path = resolved, path
        chain: list[RenameBoundary] = []
        visited: set[tuple[str, str]] = set()
        for _step in range(256):
            state = (current_revision, current_path)
            if state in visited:
                raise GitError(f"rename walker cycle at {current_revision}:{current_path}")
            visited.add(state)
            topology = self.path_history_topology(current_revision, current_path)
            order = tuple(topology)
            parent_nodes = {
                parent for parents in topology.values() for parent in parents
                if parent in topology
            }
            active = {sha for sha in topology if sha not in parent_nodes}
            candidates: list[RenameBoundary] = []
            for sha in order:
                if sha not in active:
                    continue
                active.remove(sha)
                info = self.commit_info(sha)
                topology_parents = tuple(
                    parent for parent in topology.get(sha, ()) if parent in topology
                )
                if not info.parents:
                    continue
                if len(info.parents) > 1:
                    try:
                        self.blob_oid(sha, current_path)
                    except GitError:
                        continue
                    parent_oids: list[str] = []
                    for parent in info.parents:
                        try:
                            parent_oids.append(self.blob_oid(parent, current_path))
                        except GitError:
                            parent_oids.append("")
                    for parent_node in topology_parents:
                        branches = [
                            number for number, actual_parent in enumerate(info.parents)
                            if self.is_ancestor(parent_node, actual_parent)
                        ]
                        if not branches:
                            raise GitError(
                                f"rename topology parent {parent_node} maps to no branch at {sha}"
                            )
                        if any(parent_oids[number] for number in branches):
                            active.add(parent_node)
                    # A merge itself is never inferred to be a file rename. A
                    # path absent from every parent is a physical introduction.
                    continue
                changes = self.raw_tree_diff(sha)
                is_addition = any(
                    item.status == "A" and item.new_path == current_path and item.new_oid
                    for item in changes
                )
                if is_addition:
                    candidate = self.validated_rename_at_addition(
                        sha, current_path, ensure_objects, maximum_candidates
                    )
                    if candidate is not None:
                        candidates.append(candidate)
                    # Either a validated rename or a physical introduction ends
                    # this literal path on this one DAG branch only.
                    continue
                active.update(topology_parents)
            unique_candidates = {
                (item.commit, item.parent, item.old_path, item.new_path): item
                for item in candidates
            }
            if len(unique_candidates) > 1:
                raise GitError(
                    f"branched rename lineage into {current_path} is ambiguous: "
                    f"{sorted(unique_candidates)[:3]}"
                )
            if not unique_candidates:
                break
            boundary = next(iter(unique_candidates.values()))
            chain.append(boundary)
            current_revision, current_path = boundary.parent, boundary.old_path
        else:
            raise GitError("rename walker exceeded 256 validated boundaries")

        value = tuple(chain)
        self._rename_cache[key] = value
        if len(self._rename_cache) > RENAME_CACHE_MAX_ENTRIES:
            self._rename_cache.popitem(last=False)
        return value


def _python_candidates(content: str) -> tuple[list[EntityCandidate], bool]:
    lines = split_physical_lines(content)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(content)
    except (SyntaxError, ValueError, TypeError, UnicodeError):
        return _python_lexical_candidates(content), False
    candidates: list[EntityCandidate] = []

    def span(node: ast.AST) -> tuple[int, int]:
        start = int(getattr(node, "lineno", 1))
        decorators = getattr(node, "decorator_list", ())
        if decorators:
            start = min(start, *(int(getattr(item, "lineno", start)) for item in decorators))
        end = int(getattr(node, "end_lineno", start))
        return start, end

    def statement_spans(node: ast.AST) -> tuple[tuple[int, int], ...]:
        values: set[tuple[int, int]] = set()
        for child in ast.walk(node):
            if child is node or not isinstance(child, ast.stmt):
                continue
            start = int(getattr(child, "lineno", 0))
            end = int(getattr(child, "end_lineno", start))
            if start:
                values.add((start, end))
        return tuple(sorted(values))

    def visit(body: Sequence[ast.stmt], stack: tuple[str, ...]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                start, end = span(node)
                qualified = ".".join((*stack, node.name))
                candidates.append(
                    EntityCandidate(node.name, qualified, "class", start, end,
                                    "\n".join(lines[start - 1:end]), statement_spans(node), True,
                                    "python-ast")
                )
                visit(node.body, (*stack, node.name))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start, end = span(node)
                qualified = ".".join((*stack, node.name))
                candidates.append(
                    EntityCandidate(node.name, qualified, "function", start, end,
                                    "\n".join(lines[start - 1:end]), statement_spans(node), True,
                                    "python-ast")
                )
                visit(node.body, (*stack, node.name))

    visit(tree.body, ())
    return candidates, True


def _python_lexical_candidates(content: str) -> list[EntityCandidate]:
    lines = split_physical_lines(content)
    result: list[EntityCandidate] = []
    pattern = re.compile(r"^(?P<indent>[ \t]*)(?:(?:async\s+)?def|class)\s+(?P<name>[A-Za-z_]\w*)")
    for index, line in enumerate(lines):
        match = pattern.match(line)
        if not match:
            continue
        indentation = len(match.group("indent").expandtabs(8))
        end = len(lines)
        for other in range(index + 1, len(lines)):
            stripped = lines[other].strip()
            if not stripped or stripped.startswith("#"):
                continue
            other_indent = len(lines[other]) - len(lines[other].lstrip(" \t"))
            if other_indent <= indentation:
                end = other
                break
        kind = "class" if re.match(r"^[ \t]*class\s", line) else "function"
        result.append(
            EntityCandidate(
                match.group("name"), match.group("name"), kind, index + 1, end,
                "\n".join(lines[index:end]), (), False, "python-lexical-fallback",
            )
        )
    return result


_TS_PARSERS: dict[str, Any] = {}


def _tree_sitter_parser(language: str, path: str) -> tuple[Any, str]:
    key = "c" if language == "c" or (language == "cpp" and path.lower().endswith(".c")) else language
    if key not in _TS_PARSERS:
        from tree_sitter import Language, Parser
        if key == "c":
            import tree_sitter_c as grammar
        elif key == "cpp":
            import tree_sitter_cpp as grammar
        elif key == "java":
            import tree_sitter_java as grammar
        else:
            raise ValueError(f"unsupported tree-sitter language: {language}")
        _TS_PARSERS[key] = Parser(Language(grammar.language()))
    return _TS_PARSERS[key], f"tree-sitter-{key}"


def _node_text(node: Any, source: bytes) -> str:
    return decode_source_bytes(source[node.start_byte:node.end_byte])


def _identifier_from_declarator(node: Any, source: bytes) -> tuple[str, str]:
    current = node
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        field = current.child_by_field_name("declarator")
        if field is not None:
            current = field
            continue
        name_field = current.child_by_field_name("name")
        if name_field is not None:
            text = _node_text(name_field, source).strip()
            return text.split("::")[-1], text.replace("::", ".")
        if current.type in {
            "identifier", "field_identifier", "operator_name", "destructor_name",
            "qualified_identifier", "scoped_identifier",
        }:
            text = _node_text(current, source).strip()
            return text.split("::")[-1], text.replace("::", ".")
        named = [child for child in current.named_children]
        current = named[-1] if named else None
    raw = _node_text(node, source).split("(", 1)[0].strip()
    return raw.split("::")[-1], raw.replace("::", ".")


def _tree_sitter_candidates(content: str, language: str, path: str) -> tuple[list[EntityCandidate], bool]:
    parser, parser_name = _tree_sitter_parser(language, path)
    source = encode_source_text(content)
    tree = parser.parse(source)
    lines = split_physical_lines(content)
    candidates: list[EntityCandidate] = []
    java = language == "java"
    entity_types = (
        {"method_declaration", "constructor_declaration", "compact_constructor_declaration"}
        if java else {"function_definition"}
    )
    class_types = (
        {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}
        if java else {"class_specifier", "struct_specifier", "union_specifier"}
    )
    namespace_types = set() if java else {"namespace_definition"}

    def statement_spans(node: Any) -> tuple[tuple[int, int], ...]:
        values: set[tuple[int, int]] = set()
        stack = list(node.named_children)
        while stack:
            child = stack.pop()
            is_statement = (
                (child.type.endswith("_statement") and child.type not in {"compound_statement", "empty_statement"})
                or child.type in {"declaration", "local_variable_declaration", "field_declaration",
                                  "explicit_constructor_invocation"}
            )
            if is_statement:
                values.add((child.start_point[0] + 1, child.end_point[0] + 1))
            stack.extend(child.named_children)
        return tuple(sorted(values))

    def visit(node: Any, scope: tuple[str, ...]) -> None:
        next_scope = scope
        if node.type in class_types | namespace_types:
            name_node = node.child_by_field_name("name")
            name = _node_text(name_node, source).strip() if name_node is not None else ""
            if name and node.type in class_types:
                start, end = node.start_point[0] + 1, node.end_point[0] + 1
                qualified = ".".join((*scope, name))
                candidates.append(
                    EntityCandidate(name, qualified, "class", start, end,
                                    "\n".join(lines[start - 1:end]), statement_spans(node),
                                    not node.has_error, parser_name)
                )
            if name:
                next_scope = (*scope, name)
        if node.type in entity_types:
            if java:
                name_node = node.child_by_field_name("name")
                name = _node_text(name_node, source).strip() if name_node is not None else ""
                qualified_declarator = name
            else:
                declarator = node.child_by_field_name("declarator")
                name, qualified_declarator = _identifier_from_declarator(declarator or node, source)
            if name:
                start, end = node.start_point[0] + 1, node.end_point[0] + 1
                qualified = qualified_declarator if "." in qualified_declarator else ".".join((*scope, name))
                candidates.append(
                    EntityCandidate(name, qualified, "function", start, end,
                                    "\n".join(lines[start - 1:end]), statement_spans(node),
                                    not node.has_error, parser_name)
                )
        for child in node.named_children:
            visit(child, next_scope)

    visit(tree.root_node, ())
    return candidates, not tree.root_node.has_error


def entity_candidates(content: str, language: str, path: str) -> tuple[list[EntityCandidate], bool]:
    if language == "python":
        return _python_candidates(content)
    if language in {"c", "cpp", "java"}:
        return _tree_sitter_candidates(content, language, path)
    raise ValueError(f"unsupported language: {language}")


def requested_entity(function_name: str, class_name: str) -> tuple[str, str, str]:
    raw = function_name.strip()
    preferred_kind = "class" if raw.lower().startswith("class ") else "function"
    raw = re.sub(r"^(?:class|def)\s+", "", raw, flags=re.IGNORECASE).strip()
    head = raw.split("(", 1)[0].strip().replace("::", ".").replace("#", ".")
    components = [part.strip() for part in head.split(".") if part.strip()]
    base = components[-1] if components else head
    qualifier = class_name.strip().replace("::", ".")
    if not qualifier and len(components) > 1:
        qualifier = ".".join(components[:-1])
    return base, qualifier, preferred_kind


def _rank_by_reference(
    candidates: Sequence[EntityCandidate], references: Sequence[str]
) -> list[tuple[float, EntityCandidate]]:
    usable = [value for value in references if normalize_text(value)]
    ranked = [
        (max((source_similarity(candidate.snippet, ref) for ref in usable), default=0.0), candidate)
        for candidate in candidates
    ]
    return sorted(ranked, key=lambda item: (-item[0], item[1].qualified_name, item[1].start_line))


def select_observation_candidate(
    candidates: Sequence[EntityCandidate], function_name: str, class_name: str, faulty_code: str
) -> tuple[EntityCandidate | None, str]:
    base, qualifier, preferred_kind = requested_entity(function_name, class_name)
    exact_source = [candidate for candidate in candidates if faulty_code and normalize_text(candidate.snippet) == normalize_text(faulty_code)]
    if len(exact_source) == 1:
        return exact_source[0], "exact_source"
    named = [candidate for candidate in candidates if candidate.name == base]
    if preferred_kind == "class":
        class_named = [candidate for candidate in named if candidate.kind == "class"]
        if class_named:
            named = class_named
    if qualifier and len(named) > 1:
        qualified = [candidate for candidate in named if candidate.qualified_name.rsplit(".", 1)[0].endswith(qualifier)]
        if qualified:
            named = qualified
    if len(named) == 1:
        return named[0], "qualified_name" if qualifier else "name"
    pool = named or exact_source
    if pool and faulty_code:
        ranked = _rank_by_reference(pool, [faulty_code])
        if ranked and ranked[0][0] >= ENTITY_RENAME_MIN_SIMILARITY:
            margin = ranked[0][0] - (ranked[1][0] if len(ranked) > 1 else 0.0)
            if len(ranked) == 1 or margin >= ENTITY_RENAME_MIN_MARGIN:
                return ranked[0][1], "source_similarity"
    return None, "not_found" if not named else "ambiguous"


def select_history_candidate(
    candidates: Sequence[EntityCandidate], names: set[str], references: Sequence[str]
) -> tuple[EntityCandidate | None, str]:
    """Legacy line-baseline resolver restricted to an already known identity.

    Similarity may disambiguate candidates that have the same known name, but
    it may never invent a cross-name predecessor.  Cross-name continuation is
    confined to :func:`select_replay_predecessor_candidate`, where a concrete
    first-parent diff edge and mapped line window validate the rename.
    """

    named = [candidate for candidate in candidates if candidate.qualified_name in names]
    if len(named) == 1:
        return named[0], "name"
    ranked = _rank_by_reference(named, references)
    if ranked and ranked[0][0] >= ENTITY_RENAME_MIN_SIMILARITY:
        margin = ranked[0][0] - (ranked[1][0] if len(ranked) > 1 else 0.0)
        if len(ranked) == 1 or margin >= ENTITY_RENAME_MIN_MARGIN:
            return ranked[0][1], "same_name_similarity"
    if named:
        return None, "ambiguous_name"
    return None, "not_found"


def select_replay_current_candidate(
    candidates: Sequence[EntityCandidate], tracked: EntityCandidate,
) -> tuple[EntityCandidate | None, str]:
    """Resolve the same entity in an unchanged/newer file snapshot.

    Path replay walks backwards from an already validated observation entity.
    The new side of each older file-touch must therefore contain that exact
    entity state.  Rejecting a non-unique match is safer than silently choosing
    another same-named method.
    """

    qualified = [
        candidate for candidate in candidates
        if candidate.qualified_name == tracked.qualified_name
        and candidate.kind == tracked.kind
    ]
    if len(qualified) == 1:
        return qualified[0], (
            "exact_source" if normalize_text(qualified[0].snippet)
            == normalize_text(tracked.snippet) else "qualified_name"
        )
    # The current side is not a predecessor edge: there is no hunk-mapped old
    # window that could validate an entity rename.  Consequently neither an
    # identical body nor an identical simple method name is sufficient when
    # the qualified identity changed (for example A.f -> B.f).
    ranked = _rank_by_reference(qualified, [tracked.snippet])
    if ranked and ranked[0][0] >= ENTITY_RENAME_MIN_SIMILARITY:
        margin = ranked[0][0] - (ranked[1][0] if len(ranked) > 1 else 0.0)
        if len(ranked) == 1 or margin >= ENTITY_RENAME_MIN_MARGIN:
            return ranked[0][1], "same_identity_similarity"
    return None, "ambiguous_identity" if qualified else "identity_not_found"


def _same_qualified_identity(
    candidate: EntityCandidate, tracked: EntityCandidate,
) -> bool:
    """Whether two parser candidates denote the exact same entity identity."""

    return (
        candidate.kind == tracked.kind
        and candidate.qualified_name == tracked.qualified_name
    )


def _rank_validated_rename_candidates(
    candidates: Sequence[EntityCandidate], current: EntityCandidate,
) -> tuple[EntityCandidate | None, str]:
    """Resolve a cross-identity predecessor only inside a mapped diff edge."""

    same_kind = [
        candidate for candidate in candidates if candidate.kind == current.kind
    ]
    ranked = _rank_by_reference(same_kind, [current.snippet])
    if ranked and ranked[0][0] >= ENTITY_RENAME_MIN_SIMILARITY:
        runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
        margin = ranked[0][0] - runner_up
        if len(ranked) == 1 or margin >= ENTITY_RENAME_MIN_MARGIN:
            return ranked[0][1], (
                "validated_entity_rename:"
                f"score={ranked[0][0]:.6f}:margin={margin:.6f}"
            )
    return None, "lifetime_start"


def select_replay_predecessor_candidate(
    candidates: Sequence[EntityCandidate], current: EntityCandidate,
    old_line_window: tuple[int, int] | None,
) -> tuple[EntityCandidate | None, str]:
    """Link an entity to its first-parent predecessor during path replay."""

    if old_line_window is None:
        return None, "lifetime_start_inserted_range"
    old_start, old_end = old_line_window
    candidates = [
        candidate for candidate in candidates
        if candidate.start_line <= old_end and candidate.end_line >= old_start
    ]
    if not candidates:
        return None, "lifetime_start_no_overlapping_predecessor"
    qualified = [candidate for candidate in candidates
                 if _same_qualified_identity(candidate, current)]
    if len(qualified) == 1:
        return qualified[0], "qualified_name"
    if qualified:
        ranked_identity = _rank_by_reference(qualified, [current.snippet])
        if ranked_identity and ranked_identity[0][0] >= ENTITY_RENAME_MIN_SIMILARITY:
            runner_up = ranked_identity[1][0] if len(ranked_identity) > 1 else 0.0
            margin = ranked_identity[0][0] - runner_up
            if len(ranked_identity) == 1 or margin >= ENTITY_RENAME_MIN_MARGIN:
                return ranked_identity[0][1], "same_identity_similarity"
        return None, "ambiguous_same_identity"
    # This is the only cross-identity continuation in the production lineage.
    # It is validated by (a) the exact first-parent hunk mapping that produced
    # this overlapping candidate pool and (b) a unique, strong token-similarity
    # winner.  A same simple method name in a different class is deliberately
    # treated as cross-identity and therefore must pass this proof too.
    return _rank_validated_rename_candidates(candidates, current)


def map_new_entity_to_old_lines(
    old_content: str, new_content: str, new_start_line: int, new_end_line: int,
) -> tuple[int, int] | None:
    """Map a new-side entity range through a whole-file first-parent diff."""

    old_lines, new_lines = split_physical_lines(old_content), split_physical_lines(new_content)
    start_zero, end_zero = new_start_line - 1, new_end_line
    mapped: list[tuple[int, int]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        None, old_lines, new_lines, autojunk=False
    ).get_opcodes():
        overlap_start, overlap_end = max(start_zero, j1), min(end_zero, j2)
        if overlap_start < overlap_end:
            if tag == "equal":
                mapped.append((i1 + overlap_start - j1, i1 + overlap_end - j1))
            elif tag == "replace" and i1 < i2:
                mapped.append((i1, i2))
            # An insertion has no physical old-side predecessor.
        elif tag == "delete" and start_zero <= j1 <= end_zero and i1 < i2:
            mapped.append((i1, i2))
    if not mapped:
        return None
    return min(start for start, _end in mapped) + 1, max(end for _start, end in mapped)


def map_range_through_zero_context_hunks(
    hunks: Sequence[tuple[int, int, int, int]],
    new_start: int, new_end: int,
) -> tuple[int, int] | None:
    """Map an inclusive new-side range through exact `git -U0` hunk headers."""

    mapped_lines: list[int] = []
    for new_line in range(new_start, new_end + 1):
        changed_hunk: tuple[int, int, int, int] | None = None
        delta = 0
        for old_at, old_count, new_at, new_count in hunks:
            if new_count and new_at <= new_line < new_at + new_count:
                changed_hunk = (old_at, old_count, new_at, new_count)
                break
            hunk_end = new_at + new_count - 1 if new_count else new_at
            if new_line > hunk_end:
                delta += new_count - old_count
        if changed_hunk is None:
            mapped_lines.append(new_line - delta)
        else:
            old_at, old_count, _new_at, _new_count = changed_hunk
            if old_count:
                mapped_lines.extend(range(old_at, old_at + old_count))
    # Deleted ranges have no new lines. Include them when their insertion point
    # falls within (or immediately after) the tracked entity range.
    for old_at, old_count, new_at, new_count in hunks:
        if new_count == 0 and old_count and new_start - 1 <= new_at <= new_end:
            mapped_lines.extend(range(old_at, old_at + old_count))
    positive = [line for line in mapped_lines if line >= 1]
    return (min(positive), max(positive)) if positive else None


def relocate_candidate_exact(
    tracked: EntityCandidate, content: str,
) -> EntityCandidate | None:
    """Relocate an unchanged entity snapshot without parsing the whole file."""

    # Exact body bytes do not prove lexical identity: an unchanged f can move
    # from A to B. Qualified methods/functions must be reparsed so the caller's
    # exact-qualified current-side resolver can reject such a move. The fast
    # relocation is safe only for an unqualified top-level identity.
    if tracked.qualified_name != tracked.name:
        return None
    lines = split_physical_lines(content)
    if 1 <= tracked.start_line <= tracked.end_line <= len(lines):
        snippet = "\n".join(lines[tracked.start_line - 1:tracked.end_line])
        if normalize_text(snippet) == normalize_text(tracked.snippet):
            return dataclasses.replace(tracked, snippet=snippet)
    needle = split_physical_lines(tracked.snippet)
    if not needle or len(needle) > len(lines):
        return None
    matches = [
        index for index in range(len(lines) - len(needle) + 1)
        if lines[index:index + len(needle)] == needle
    ]
    if len(matches) != 1:
        return None
    start = matches[0] + 1
    offset = start - tracked.start_line
    return dataclasses.replace(
        tracked, start_line=start, end_line=start + len(needle) - 1,
        statement_spans=tuple(
            (span_start + offset, span_end + offset)
            for span_start, span_end in tracked.statement_spans
        ),
    )


def candidate_from_mapped_slice(
    content: str, line_window: tuple[int, int], tracked: EntityCandidate,
    language: str, path: str,
) -> tuple[EntityCandidate | None, bool, str]:
    """Parse only a mapped entity slice and restore absolute source positions."""

    lines = split_physical_lines(content)
    start, end = line_window
    if start < 1 or end < start or end > len(lines):
        raise GitError(f"mapped entity range is outside old blob: {start}-{end}/{len(lines)}")
    snippet = "\n".join(lines[start - 1:end])
    mapped_declaration_recovered = False
    try:
        candidates, parse_ok = entity_candidates(snippet, language, path)
        # Isolated slices can lose lexical class/namespace qualification. Never
        # copy the tracked qualification onto such a candidate: that would turn
        # B.f into A.f merely because both have the simple name f. Treat the
        # context-free name as a distinct identity and require the same mapped
        # edge plus unique similarity proof as every other cross-identity link.
        selected, method = select_replay_predecessor_candidate(
            candidates, tracked, (1, max(len(lines[start - 1:end]), 1))
        )
        if selected is None and not candidates and language in {"c", "cpp", "java"}:
            # Tree-sitter can reject a correctly mapped C/C++ slice whose
            # conditional-compilation branches are individually unbalanced, or
            # old K&R C syntax.  Recover only the declaration header before the
            # mapped range's first body brace.  This does not search outside the
            # exact first-parent window and therefore cannot jump to another
            # same-named entity elsewhere in the file.  Statement spans remain
            # unavailable, so TMS is explicitly null for a touch using it.
            header = snippet.split("{", 1)[0]
            header_names = [
                match.group(1) for match in re.finditer(
                    r"\b([A-Za-z_$][\w$]*)\s*\(", header,
                )
                if match.group(1) not in {
                    "if", "for", "while", "switch", "catch", "sizeof",
                    "return", "defined", "alignof", "decltype",
                }
            ]
            header_names = list(dict.fromkeys(header_names))
            if len(header_names) == 1:
                mapped_declaration_recovered = True
                recovered_name = header_names[0]
                recovered = EntityCandidate(
                    name=recovered_name,
                    qualified_name=recovered_name,
                    kind=tracked.kind, start_line=1,
                    end_line=max(len(lines[start - 1:end]), 1),
                    snippet=snippet, statement_spans=(),
                    statement_parse_ok=False,
                    parser="mapped-declaration-lexical-recovery",
                )
                selected, method = select_replay_predecessor_candidate(
                    [recovered], tracked,
                    (1, max(len(lines[start - 1:end]), 1)),
                )
                parse_ok = False
    except Exception:
        candidates, parse_ok, selected, method = [], False, None, "slice_parser_failed"
    slice_lost_qualification = (
        selected is not None
        and selected.qualified_name == selected.name
        and tracked.qualified_name != tracked.name
    )
    slice_lost_statements = selected is not None and not selected.statement_parse_ok
    if slice_lost_qualification or slice_lost_statements:
        # Una slice isolata e' una vista degradata del blob: non vede la classe
        # che la racchiude, quindi un metodo qualificato torna con
        # qualified_name == name, non ritrova mai la propria identita' e finisce
        # nel ramo cross-identity col nome nudo nel touch; e un parse parziale
        # perde gli span di statement, che rendono TMS non disponibile.  Niente
        # si copia dal tracciato -- sarebbe un'ipotesi -- si rilegge dal blob
        # intero, unica fonte esatta del contesto lessicale.  Se il riparse non
        # produce una selezione (o non recupera cio' che mancava) si tiene
        # quella della slice: questo ramo puo' solo migliorare, mai perdere.
        try:
            full_candidates, full_parse_ok = entity_candidates(content, language, path)
            full_selected, full_method = select_replay_predecessor_candidate(
                full_candidates, tracked, (start, end)
            )
        except Exception:
            full_selected, full_parse_ok, full_method = None, False, ""
        if full_selected is not None and (
            not slice_lost_statements or full_selected.statement_parse_ok
        ):
            return full_selected, full_parse_ok, f"mapped_qualified_{full_method}"
    if selected is None:
        try:
            full_candidates, full_parse_ok = entity_candidates(content, language, path)
            full_selected, full_method = select_replay_predecessor_candidate(
                full_candidates, tracked, (start, end)
            )
            if full_selected is not None:
                return full_selected, full_parse_ok, f"mapped_full_{full_method}"
            same_identity_anywhere = [
                candidate for candidate in full_candidates
                if _same_qualified_identity(candidate, tracked)
            ]
            if len(same_identity_anywhere) == 1:
                return (
                    same_identity_anywhere[0], full_parse_ok,
                    "mapped_full_same_identity_relocated",
                )
            if len(same_identity_anywhere) > 1:
                raise GitError(
                    f"mapped predecessor identity is ambiguous in {path}"
                )
            # A successfully parsed mapped predecessor containing no tracked
            # identity is a physical lifetime boundary.  Likewise, a uniquely
            # recovered different declaration that fails the validated rename
            # threshold starts the new identity here.  Stopping is fail-closed:
            # no older entity is attributed to this row.
            if full_parse_ok or candidates or mapped_declaration_recovered:
                return None, parse_ok and full_parse_ok, (
                    f"mapped_lifetime_start:{method}:{full_method}"
                )
        except Exception:
            pass
        raise GitError(
            f"mapped predecessor did not resolve to the same identity or a "
            f"validated rename edge at {path}:{start}-{end} ({method})"
        )
    offset = start - 1
    return dataclasses.replace(
        selected,
        start_line=selected.start_line + offset,
        end_line=selected.end_line + offset,
        statement_spans=tuple(
            (span_start + offset, span_end + offset)
            for span_start, span_end in selected.statement_spans
        ),
    ), parse_ok, f"mapped_slice_{method}"


@dataclasses.dataclass
class Mailmap:
    by_email: dict[str, tuple[str, str]]
    by_name_email: dict[tuple[str, str], tuple[str, str]]
    warnings: list[str]

    @staticmethod
    def _norm(value: str) -> str:
        return unicodedata.normalize("NFKC", value).strip().casefold()

    @classmethod
    def parse(cls, text: str | None) -> "Mailmap":
        by_email: dict[str, tuple[str, str]] = {}
        by_name_email: dict[tuple[str, str], tuple[str, str]] = {}
        warnings: list[str] = []
        if not text:
            return cls(by_email, by_name_email, warnings)
        email_re = re.compile(r"<([^<>]+)>")
        for number, raw in enumerate(text.splitlines(), start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            matches = list(email_re.finditer(line))
            if not matches:
                warnings.append(f"line {number}: no email")
                continue
            canonical_email = matches[0].group(1).strip()
            canonical_name = line[:matches[0].start()].strip()
            if len(matches) >= 2:
                alias_email = matches[-1].group(1).strip()
                between = line[matches[0].end():matches[-1].start()].strip()
                mapped = (canonical_name, canonical_email)
                by_email[cls._norm(alias_email)] = mapped
                if between:
                    by_name_email[(cls._norm(between), cls._norm(alias_email))] = mapped
            else:
                mapped = (canonical_name, canonical_email)
                by_email[cls._norm(canonical_email)] = mapped
        return cls(by_email, by_name_email, warnings)

    def canonicalize(self, name: str, email: str) -> tuple[str, str, str]:
        name_norm, email_norm = self._norm(name), self._norm(email)
        mapped = self.by_name_email.get((name_norm, email_norm)) or self.by_email.get(email_norm)
        canonical_name, canonical_email = mapped if mapped else (name, email)
        canonical_name = unicodedata.normalize("NFKC", canonical_name).strip()
        canonical_email = unicodedata.normalize("NFKC", canonical_email).strip().casefold()
        identity = f"email:{canonical_email}" if canonical_email else f"name:{self._norm(canonical_name)}"
        return identity, canonical_name, canonical_email


def is_bug_fix(message: str) -> bool:
    if not BUG_RE.search(message):
        return False
    if REFACTOR_RE.search(message) and not STRONG_BUG_RE.search(message):
        return False
    return True


def utc_iso(timestamp: int) -> str:
    return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc).isoformat()


def null_metrics() -> dict[str, None]:
    return {metric: None for metric in PROCESS_METRICS}


def null_supplemental_metrics() -> dict[str, None]:
    return {metric: None for metric in SUPPLEMENTAL_PROCESS_FIELDS}


def status_map(default: str, overrides: Mapping[str, str] | None = None) -> str:
    values = {metric: default for metric in PROCESS_METRICS}
    values.update(overrides or {})
    return canonical_json(values)


def failure_artifacts(
    row: Mapping[str, Any], req_id: str, status: str, detail: str,
    *, semantics_sha256: str, entity_map_sha256: str, history_mode: str,
    repository_path: str | None = None, resolved_observation: str = "",
    evidence_extra: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create one all-null, fully statused failure result and its evidence."""

    result: dict[str, Any] = {
        "row_id": clean(row.get("row_id")), "process_request_id": req_id,
        "process_status": status, "process_status_detail": detail,
        "process_extractor_id": EXTRACTOR_ID, "process_extractor_version": EXTRACTOR_VERSION,
        "process_semantics_sha256": semantics_sha256,
        "process_entity_map_sha256": entity_map_sha256,
        "process_history_mode": history_mode,
        "process_observation_commit": resolved_observation,
        "process_observation_time_utc": "", "process_first_touch_commit": "",
        "process_first_touch_time_utc": "", "process_last_touch_commit": "",
        "process_last_touch_time_utc": "", "process_entity_match_method": "",
        "process_entity_qualified_name": "",
        "process_path_at_observation": clean(row.get("path")),
        "process_faulty_revision_kind": clean(row.get("faulty_revision_kind")),
        "process_history_scope_policy": HISTORY_SCOPE_POLICY,
        "process_merge_policy": MERGE_POLICY,
        "process_entity_lineage_policy": ENTITY_LINEAGE_POLICY,
        "process_file_rename_policy": FILE_RENAME_POLICY,
        "process_source_bytes_policy": SOURCE_BYTES_POLICY,
        "process_tms_policy": TMS_POLICY,
        "process_bug_classifier_version": "bug-message-v1",
        "process_metric_status_map": status_map(status),
        "process_avg_code_churn_per_author_released_status": status,
        **null_metrics(), **null_supplemental_metrics(),
    }
    evidence = {
        "process_request_id": req_id, "status": status, "detail": detail,
        "repository_path": repository_path,
        "observation_commit": resolved_observation,
        "history_scope_policy": HISTORY_SCOPE_POLICY,
        "merge_policy": MERGE_POLICY,
        "entity_lineage_policy": ENTITY_LINEAGE_POLICY,
        "file_rename_policy": FILE_RENAME_POLICY,
        "source_bytes_policy": SOURCE_BYTES_POLICY,
        "tms_policy": TMS_POLICY,
        "bug_classifier_version": "bug-message-v1",
        "touch_commits": [], "rename_segments": [], "warnings": [],
    }
    evidence.update(evidence_extra or {})
    return result, evidence


def request_id(row: Mapping[str, Any]) -> str:
    code_hash = clean(row.get("faulty_code_sha256"))
    if not code_hash:
        code_hash = hashlib.sha256(
            encode_source_text(clean(row.get("faulty_code")))
        ).hexdigest()
    parts = [
        clean(row.get("repo_slug")), clean(row.get("faulty_revision")), clean(row.get("path")),
        clean(row.get("function_name")), clean(row.get("class_name")), clean(row.get("language")), code_hash,
    ]
    if not any(parts[:4]):
        parts.append(clean(row.get("row_id")))
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


def observation_group_id(row: Mapping[str, Any]) -> str:
    """Stable shard/batch key for one exact repository file observation."""

    parts = [
        clean(row.get("repo_slug")), clean(row.get("faulty_revision")),
        clean(row.get("path")), clean(row.get("language")),
    ]
    if not any(parts[:3]):
        parts.append(request_id(row))
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


def path_group_id(row: Mapping[str, Any]) -> str:
    """Stable production shard key for all cutoffs of one repository path."""

    parts = [
        clean(row.get("repo_slug")), clean(row.get("path")),
        clean(row.get("language")),
    ]
    if not any(parts[:2]):
        parts.append(observation_group_id(row))
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


def byte_to_line(source: bytes, offset: int) -> int:
    return source.count(b"\n", 0, offset) + 1


def authoritative_candidate(
    source: bytes, entity: AuthoritativeEntity, language: str, path: str,
) -> tuple[EntityCandidate, bool]:
    """Validate a selected static span against the exact Git observation blob."""

    content = decode_source_bytes(source)
    source_hash = hashlib.sha256(source).hexdigest()
    if source_hash != entity.source_sha256 or len(source) != entity.source_size_bytes:
        raise ValueError(
            "entity-map file hash/size differs from exact observation blob: "
            f"expected {entity.source_sha256}/{entity.source_size_bytes}, "
            f"found {source_hash}/{len(source)}"
        )
    if not (0 <= entity.start_byte < entity.end_byte <= len(source)):
        raise ValueError("entity-map byte span is outside exact observation blob")
    first_line = byte_to_line(source, entity.start_byte)
    # End byte is exclusive. If it ends immediately after a newline, the entity
    # ends on the preceding physical line.
    final_position = entity.end_byte - 1
    last_line = byte_to_line(source, final_position)
    if (first_line, last_line) != (entity.start_line, entity.end_line):
        raise ValueError(
            "entity-map line/byte spans disagree: "
            f"map={entity.start_line}-{entity.end_line}, bytes={first_line}-{last_line}"
        )
    entity_bytes = source[entity.start_byte:entity.end_byte]
    entity_hash = hashlib.sha256(entity_bytes).hexdigest()
    if entity_hash != entity.entity_source_sha256:
        raise ValueError(
            "entity-map entity hash differs from exact observation bytes: "
            f"expected {entity.entity_source_sha256}, found {entity_hash}"
        )
    candidates, parse_ok = entity_candidates(content, language, path)
    exact = [
        candidate for candidate in candidates
        if candidate.start_line == entity.start_line and candidate.end_line == entity.end_line
        and hashlib.sha256(
            encode_source_text(candidate.snippet)
        ).hexdigest() == entity_hash
    ]
    if len(exact) == 1:
        return exact[0], parse_ok
    # Static extractors use exact byte spans, while parser snippets can differ
    # only in trailing newline inclusion. The byte-validated entity remains
    # authoritative, but statement spans are borrowed only from a unique exact
    # line-span parser candidate.
    line_exact = [
        candidate for candidate in candidates
        if candidate.start_line == entity.start_line and candidate.end_line == entity.end_line
    ]
    snippet = decode_source_bytes(entity_bytes)
    if len(line_exact) == 1:
        parsed = line_exact[0]
        return dataclasses.replace(parsed, snippet=snippet), parse_ok
    qualified = entity.qualified_name or clean(entity.enclosing_class) or f"span@{entity.start_line}"
    name = qualified.replace("::", ".").rsplit(".", 1)[-1]
    return EntityCandidate(
        name=name, qualified_name=qualified,
        kind="class" if entity.enclosing_class and qualified == entity.enclosing_class else "function",
        start_line=entity.start_line, end_line=entity.end_line, snippet=snippet,
        statement_spans=(), statement_parse_ok=False,
        parser="authoritative-static-byte-span",
    ), False


def load_entity_map(path: Path | None) -> tuple[dict[str, AuthoritativeEntity], str]:
    if path is None:
        return {}, ""
    if not path.is_file():
        raise FileNotFoundError(f"entity map does not exist: {path}")
    columns = [
        "row_id", "source_side", "selection_status", "source_sha256", "source_size_bytes",
        "matched_entity_qualified_name", "matched_enclosing_class_qualified_name",
        "matched_entity_start_line", "matched_entity_end_line",
        "matched_entity_start_byte", "matched_entity_end_byte",
        "matched_entity_source_sha256",
    ]
    frame = pd.read_parquet(path, columns=columns)
    frame = frame[frame.source_side.astype(str) == "faulty"].copy()
    if frame.row_id.duplicated().any():
        raise ValueError("entity map duplicates row_id for faulty side")
    values: dict[str, AuthoritativeEntity] = {}
    for row in frame.to_dict(orient="records"):
        if clean(row.get("selection_status")) != "selected_unique_exact":
            continue
        try:
            entity = AuthoritativeEntity(
                row_id=clean(row.get("row_id")), source_sha256=clean(row.get("source_sha256")),
                source_size_bytes=int(row["source_size_bytes"]),
                qualified_name=clean(row.get("matched_entity_qualified_name")),
                enclosing_class=clean(row.get("matched_enclosing_class_qualified_name")),
                start_line=int(row["matched_entity_start_line"]),
                end_line=int(row["matched_entity_end_line"]),
                start_byte=int(row["matched_entity_start_byte"]),
                end_byte=int(row["matched_entity_end_byte"]),
                entity_source_sha256=clean(row.get("matched_entity_source_sha256")),
                selection_status=clean(row.get("selection_status")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"entity map row {row.get('row_id')!r} has invalid span types") from exc
        if (
            not re.fullmatch(r"[0-9a-f]{64}", entity.source_sha256)
            or not re.fullmatch(r"[0-9a-f]{64}", entity.entity_source_sha256)
            or not entity.qualified_name
            or entity.source_size_bytes <= 0 or entity.start_line < 1
            or entity.end_line < entity.start_line or entity.start_byte < 0
            or entity.end_byte <= entity.start_byte
        ):
            raise ValueError(f"entity map row {entity.row_id!r} has invalid hashes/spans")
        values[entity.row_id] = entity
    return values, sha256_file(path)


class ProcessAnalyzer:
    def __init__(
        self, repo_path: Path, semantics_sha256: str,
        entity_map: Mapping[str, AuthoritativeEntity] | None = None,
        entity_map_sha256: str = "",
        history_mode: str = "path-replay",
        history_cache_dir: Path | None = None,
        cache_namespace: str = "",
    ):
        self.repo = GitRepository(repo_path, history_cache_dir, cache_namespace)
        self.semantics_sha256 = semantics_sha256
        self.entity_map = entity_map or {}
        self.entity_map_sha256 = entity_map_sha256
        if history_mode not in {"line", "path-replay"}:
            raise ValueError(f"unsupported history mode: {history_mode}")
        self.history_mode = history_mode
        self._entity_cache: OrderedDict[
            tuple[str, str, str], tuple[list[EntityCandidate], bool, int]
        ] = OrderedDict()
        self._entity_cache_bytes = 0
        self._mailmap_cache: OrderedDict[str, Mailmap] = OrderedDict()
        self._bulk_object_repository: Any | None = None

    def prefetch_history_blobs(
        self, observation: str, paths: Sequence[str],
    ) -> dict[str, Any]:
        """Bulk-fetch missing historical path objects before blob inspection."""

        missing = self.repo.missing_path_objects(observation, paths)
        if not missing:
            return {"missing_objects": 0, "fetched_objects": 0, "fetch_batches": []}
        if self._bulk_object_repository is None:
            # Reuse the repository resolver's audited object-store transport;
            # this is infrastructure only and never imports released metrics.
            from resolve_sources_from_repositories import (  # type: ignore
                GitRepository as BulkObjectRepository,
            )
            self._bulk_object_repository = BulkObjectRepository(self.repo.path)
        before = len(self._bulk_object_repository.fetch_batches)
        try:
            fetched = self._bulk_object_repository.fetch_objects(
                list(missing), batch_size=HISTORY_BLOB_FETCH_BATCH_SIZE,
                purpose="process-history",
            )
        except Exception as exc:
            raise GitError(f"historical blob bulk fetch failed: {exc}") from exc
        batches = self._bulk_object_repository.fetch_batches[before:]
        return {
            "missing_objects": len(missing), "fetched_objects": len(fetched),
            "fetch_batches": batches,
        }

    def prefetch_object_oids(self, oids: Sequence[str]) -> dict[str, Any]:
        """Ensure explicit raw-history blob OIDs exist using bounded fetches."""

        values = list(dict.fromkeys(oid for oid in oids if oid))
        if not values:
            return {"requested_objects": 0, "fetched_objects": 0, "fetch_batches": []}
        if self._bulk_object_repository is None:
            from resolve_sources_from_repositories import (  # type: ignore
                GitRepository as BulkObjectRepository,
            )
            self._bulk_object_repository = BulkObjectRepository(self.repo.path)
        before = len(self._bulk_object_repository.fetch_batches)
        try:
            fetched = self._bulk_object_repository.fetch_objects(
                values, batch_size=HISTORY_BLOB_FETCH_BATCH_SIZE,
                purpose="process-raw-history",
            )
        except Exception as exc:
            raise GitError(f"raw historical blob bulk fetch failed: {exc}") from exc
        return {
            "requested_objects": len(values), "fetched_objects": len(fetched),
            "fetch_batches": self._bulk_object_repository.fetch_batches[before:],
        }

    def candidates(
        self, content: str, language: str, path: str
    ) -> tuple[list[EntityCandidate], bool]:
        content_hash = hashlib.sha256(encode_source_text(content)).hexdigest()
        key = (language, path, content_hash)
        if key in self._entity_cache:
            candidates, parse_ok, size = self._entity_cache.pop(key)
            self._entity_cache[key] = (candidates, parse_ok, size)
            return candidates, parse_ok
        candidates, parse_ok = entity_candidates(content, language, path)
        size = sum(len(encode_source_text(candidate.snippet)) for candidate in candidates)
        self._entity_cache[key] = (candidates, parse_ok, size)
        self._entity_cache_bytes += size
        while (
            len(self._entity_cache) > ENTITY_CACHE_MAX_ENTRIES
            or self._entity_cache_bytes > ENTITY_CACHE_MAX_BYTES
        ):
            _old_key, (_old_candidates, _old_ok, old_size) = self._entity_cache.popitem(last=False)
            self._entity_cache_bytes -= old_size
        return candidates, parse_ok

    def mailmap(self, observation: str) -> Mailmap:
        if observation in self._mailmap_cache:
            value = self._mailmap_cache.pop(observation)
            self._mailmap_cache[observation] = value
            return value
        value = Mailmap.parse(self.repo.blob(observation, ".mailmap"))
        self._mailmap_cache[observation] = value
        if len(self._mailmap_cache) > 256:
            self._mailmap_cache.popitem(last=False)
        return value

    def failure(
        self, row: Mapping[str, Any], req_id: str, status: str, detail: str,
        *, resolved_observation: str = "", evidence_extra: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return failure_artifacts(
            row, req_id, status, detail,
            semantics_sha256=self.semantics_sha256,
            entity_map_sha256=self.entity_map_sha256,
            history_mode=self.history_mode,
            repository_path=str(self.repo.path),
            resolved_observation=resolved_observation,
            evidence_extra=evidence_extra,
        )

    def replay_path_entity_history(
        self, observation: str, path: str, parser_language: str,
        observation_entity: EntityCandidate,
        rename_chain: Sequence[RenameBoundary],
    ) -> tuple[dict[str, ReplaySeed], list[dict[str, Any]]]:
        """Replay the exact cutoff-reachable path DAG, branch by branch.

        Git's path-limited ``--parents`` relation rewrites each parent to the
        next relevant ancestor.  Propagating an entity state over that DAG is
        essential: a lifetime start on one branch must not truncate a sibling
        branch, and a state from one branch must never be reused on another.
        File renames remain explicit first-parent edges and split the history
        into ancestry-bounded literal-path segments.
        """

        seeds: dict[str, ReplaySeed] = {}
        trace: list[dict[str, Any]] = []
        segments: list[tuple[str, str, str, RenameBoundary | None]] = []
        segment_revision, segment_path = observation, path
        for boundary in rename_chain:
            if boundary.new_path != segment_path:
                raise GitError(
                    f"rename chain lost current path: {boundary.new_path!r} != {segment_path!r}"
                )
            segments.append((segment_revision, segment_path, boundary.parent, boundary))
            segment_revision, segment_path = boundary.parent, boundary.old_path
        segments.append((segment_revision, segment_path, "", None))

        tracked_for_segment = observation_entity
        for revision, literal_path, exclude_revision, boundary in segments:
            records = list(self.repo.raw_path_history(
                revision, literal_path, exclude_revision
            ))
            topology = self.repo.path_history_topology(
                revision, literal_path, exclude_revision
            )
            record_by_sha = {record.info.sha: record for record in records}
            if len(record_by_sha) != len(records) or set(record_by_sha) != set(topology):
                raise GitError(
                    f"raw history/topology node mismatch for {revision}:{literal_path}"
                )
            if boundary is not None:
                boundary_record = record_by_sha.get(boundary.commit)
                if boundary_record is None or boundary_record.new_oid != boundary.new_oid:
                    raise GitError(
                        f"literal path segment did not expose exact rename boundary "
                        f"{boundary.commit}:{literal_path}"
                    )
                replacement = dataclasses.replace(
                    boundary_record,
                    entry=DiffEntry("R", boundary.old_path, boundary.new_path),
                    old_oid=boundary.old_oid,
                )
                record_by_sha[boundary.commit] = replacement
                records[records.index(boundary_record)] = replacement

            self.prefetch_object_oids([
                oid for record in records
                for oid in (record.old_oid, record.new_oid, *record.merge_parent_oids) if oid
            ])
            parent_nodes = {
                parent for parents in topology.values() for parent in parents
                if parent in topology
            }
            heads = [sha for sha in topology if sha not in parent_nodes]
            if not heads:
                raise GitError(f"path topology has no head for {revision}:{literal_path}")
            active: dict[str, list[EntityCandidate]] = defaultdict(list)
            for sha in heads:
                active[sha].append(tracked_for_segment)
            boundary_predecessor: EntityCandidate | None = None

            for chunk_start in range(0, len(records), 64):
                chunk = records[chunk_start:chunk_start + 64]
                raw_contents = self.repo.blobs_by_oid([
                    oid for record in chunk
                    for oid in (record.old_oid, record.new_oid, *record.merge_parent_oids) if oid
                ])
                for record in chunk:
                    sha, info, entry = record.info.sha, record.info, record.entry
                    incoming = active.pop(sha, [])
                    if not incoming:
                        continue
                    new_raw = raw_contents.get(record.new_oid or "")
                    new_path = entry.new_path or literal_path
                    if new_raw is None:
                        trace.append({
                            "commit": sha, "new_path": new_path, "old_path": entry.old_path,
                            "new_match": "branch_has_no_new_blob",
                            "old_match": "lineage_not_propagated", "old_line_window": None,
                            "new_parser_ok": True, "old_parser_ok": True,
                            "entity_changed": False,
                        })
                        continue
                    new_content = decode_source_bytes(new_raw)
                    branch_candidates: list[EntityCandidate] | None = None
                    branch_parse_ok = True
                    resolved_current: list[tuple[EntityCandidate, str]] = []
                    for tracked in incoming:
                        current = relocate_candidate_exact(tracked, new_content)
                        method = "exact_unqualified_snapshot" if current is not None else ""
                        if current is None:
                            if branch_candidates is None:
                                branch_candidates, branch_parse_ok = self.candidates(
                                    new_content, parser_language, new_path
                                )
                            current, selected_method = select_replay_current_candidate(
                                branch_candidates, tracked
                            )
                            method = f"branch_{selected_method}"
                        if current is not None:
                            resolved_current.append((current, method))
                    resolved_snapshots = {
                        (
                            candidate.kind, candidate.qualified_name,
                            candidate.start_line, candidate.end_line,
                            tuple(split_physical_lines(candidate.snippet)),
                        )
                        for candidate, _method in resolved_current
                    }
                    if not resolved_current:
                        trace.append({
                            "commit": sha, "new_path": new_path, "old_path": entry.old_path,
                            "new_match": "identity_absent_on_branch",
                            "old_match": "lineage_not_propagated", "old_line_window": None,
                            "new_parser_ok": branch_parse_ok, "old_parser_ok": True,
                            "entity_changed": False,
                        })
                        continue
                    if len(resolved_snapshots) != 1:
                        raise GitError(
                            f"multiple entity snapshots reached {sha}:{new_path}"
                        )
                    new_entity, new_method = resolved_current[0]
                    topology_parents = tuple(
                        parent for parent in topology.get(sha, ()) if parent in topology
                    )

                    merge_parent_entities: list[EntityCandidate | None] = []
                    merge_parent_contents: list[str | None] = []
                    # Sotto riscrittura dei parent un merge che si riduce a un
                    # solo parent rilevante viene diffato da Git come un commit
                    # normale: ha un diff edge e non passa da MERGE_PENDING.
                    # Classificare qui sui parent veri divergerebbe da come il
                    # record e' stato costruito, quindi si guarda l'arricchimento.
                    if record.merge_parent_oids:
                        parent_oids = record.merge_parent_oids
                        if len(parent_oids) != len(info.parents):
                            raise GitError(
                                f"merge parent blob topology is incomplete at {sha}:{literal_path}"
                            )
                        for parent_oid in parent_oids:
                            parent_raw = raw_contents.get(parent_oid)
                            if parent_raw is None and parent_oid:
                                parent_raw = self.repo.blobs_by_oid([parent_oid]).get(parent_oid)
                            parent_content = (
                                decode_source_bytes(parent_raw) if parent_raw is not None else None
                            )
                            merge_parent_contents.append(parent_content)
                            if parent_content is None:
                                merge_parent_entities.append(None)
                                continue
                            parent_candidates, _ = self.candidates(
                                parent_content, parser_language, literal_path
                            )
                            parent_entity, _ = select_replay_current_candidate(
                                parent_candidates, new_entity
                            )
                            merge_parent_entities.append(parent_entity)
                        transparent = any(
                            parent_entity is not None
                            and split_physical_lines(parent_entity.snippet)
                            == split_physical_lines(new_entity.snippet)
                            for parent_entity in merge_parent_entities
                        )
                        old_entity = merge_parent_entities[0]
                        old_content_value = merge_parent_contents[0]
                        old_parse_ok = True
                        old_method = (
                            "clean_merge_matches_parent" if transparent
                            else "merge_resolution_first_parent"
                        )
                        old_line_window = (
                            (old_entity.start_line, old_entity.end_line)
                            if old_entity is not None else None
                        )
                        changed = False
                        if not transparent:
                            method_added, method_deleted, _ = line_diff(
                                old_entity.snippet if old_entity else "", new_entity.snippet
                            )
                            changed = method_added + method_deleted > 0
                            if changed:
                                file_added, file_deleted, _ = line_diff(
                                    old_content_value or "", new_content
                                )
                                seeds[sha] = ReplaySeed(
                                    info=info, entry=entry, old_entity=old_entity,
                                    new_entity=new_entity, link_method=old_method,
                                    old_content=old_content_value or "", new_content=new_content,
                                    file_added=file_added, file_deleted=file_deleted,
                                )
                        for parent_node in topology_parents:
                            branches = [
                                number for number, actual_parent in enumerate(info.parents)
                                if self.repo.is_ancestor(parent_node, actual_parent)
                            ]
                            if not branches:
                                raise GitError(
                                    f"rewritten path parent {parent_node} maps to "
                                    f"no merge branch at {sha}"
                                )
                            branch_entities = [
                                merge_parent_entities[number] for number in branches
                                if merge_parent_entities[number] is not None
                            ]
                            if len({
                                (candidate.kind, candidate.qualified_name,
                                 tuple(split_physical_lines(candidate.snippet)))
                                for candidate in branch_entities
                            }) > 1:
                                raise GitError(
                                    f"rewritten path parent {parent_node} ambiguously joins "
                                    f"merge branches at {sha}"
                                )
                            parent_entity = branch_entities[0] if branch_entities else None
                            if parent_entity is not None:
                                active[parent_node].append(parent_entity)
                        trace.append({
                            "commit": sha, "new_path": new_path, "old_path": entry.old_path,
                            "new_match": new_method, "old_match": old_method,
                            "old_line_window": old_line_window,
                            "new_parser_ok": branch_parse_ok, "old_parser_ok": old_parse_ok,
                            "entity_changed": changed,
                        })
                        continue

                    old_raw = raw_contents.get(record.old_oid or "")
                    old_content_value = (
                        decode_source_bytes(old_raw) if old_raw is not None else None
                    )
                    old_line_window = (
                        map_new_entity_to_old_lines(
                            old_content_value, new_content,
                            new_entity.start_line, new_entity.end_line,
                        )
                        if old_content_value is not None and boundary is not None
                        and sha == boundary.commit
                        else map_range_through_zero_context_hunks(
                            record.hunks, new_entity.start_line, new_entity.end_line,
                        ) if old_content_value is not None else None
                    )
                    if old_content_value is not None and old_line_window is not None:
                        old_entity, old_parse_ok, old_method = candidate_from_mapped_slice(
                            old_content_value, old_line_window, new_entity,
                            parser_language, entry.old_path or literal_path,
                        )
                    else:
                        old_entity, old_parse_ok, old_method = None, True, "lifetime_start"
                    if boundary is not None and sha == boundary.commit:
                        old_method = f"validated_file_rename_edge:{old_method}"
                        boundary_predecessor = old_entity
                    method_added, method_deleted, _ = line_diff(
                        old_entity.snippet if old_entity else "", new_entity.snippet
                    )
                    changed = method_added + method_deleted > 0
                    if changed:
                        if sha in seeds:
                            raise GitError(f"duplicate physical touch while replaying {sha}")
                        seeds[sha] = ReplaySeed(
                            info=info, entry=entry, old_entity=old_entity,
                            new_entity=new_entity, link_method=old_method,
                            old_content=old_content_value or "", new_content=new_content,
                            file_added=record.file_added, file_deleted=record.file_deleted,
                        )
                    if old_entity is not None:
                        for parent_node in topology_parents:
                            active[parent_node].append(old_entity)
                    trace.append({
                        "commit": sha, "new_path": new_path, "old_path": entry.old_path,
                        "new_match": new_method, "old_match": old_method,
                        "old_line_window": old_line_window,
                        "new_parser_ok": branch_parse_ok, "old_parser_ok": old_parse_ok,
                        "entity_changed": changed,
                    })

            if boundary is not None:
                if boundary_predecessor is None:
                    break
                tracked_for_segment = boundary_predecessor
        if not seeds:
            raise GitError("path replay resolved no physical entity touches")
        return seeds, trace

    def analyze(self, row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        req_id = request_id(row)
        mapped = self.entity_map.get(clean(row.get("row_id")))
        if self.entity_map_sha256 and mapped is None:
            return self.failure(
                row, req_id, "entity_map_not_exact",
                "canonical faulty source selection is not selected_unique_exact; "
                "name/snippet fallback is forbidden in canonical production",
                evidence_extra={
                    "entity_map_row_used": False,
                    "entity_map_sha256": self.entity_map_sha256,
                    "entity_lineage_policy": ENTITY_LINEAGE_POLICY,
                },
            )
        revision = clean(row.get("faulty_revision"))
        path = safe_repo_path(clean(row.get("path")))
        language = clean(row.get("language")).lower()
        if language == "cpp" and path and path.lower().endswith(".c"):
            parser_language = "c"
        else:
            parser_language = language
        if not revision or not validate_revision(revision):
            return self.failure(row, req_id, "invalid_observation_revision", f"invalid revision {revision!r}")
        try:
            observation = self.repo.resolve_commit(revision)
        except GitError as exc:
            return self.failure(row, req_id, "invalid_observation_revision", str(exc))
        if path is None:
            return self.failure(row, req_id, "invalid_path", f"unsafe or empty path {clean(row.get('path'))!r}",
                                resolved_observation=observation)
        if self.repo.is_shallow():
            return self.failure(row, req_id, "partial_shallow_history",
                                "repository is shallow; lifetime cannot be proven complete",
                                resolved_observation=observation)
        try:
            observation_oid = self.repo.blob_oid(observation, path)
        except GitError:
            return self.failure(
                row, req_id, "invalid_path", f"path absent at observation: {path}",
                resolved_observation=observation,
            )
        try:
            initial_prefetch = self.prefetch_history_blobs(observation, [path, ".mailmap"])
            observation_raw = self.repo.blobs_by_oid([observation_oid]).get(observation_oid)
        except GitError as exc:
            return self.failure(
                row, req_id, "history_blob_fetch_failed", str(exc),
                resolved_observation=observation,
            )
        if observation_raw is None:
            return self.failure(
                row, req_id, "history_blob_fetch_failed",
                f"observation blob remained unavailable after explicit fetch: {observation_oid}",
                resolved_observation=observation,
            )
        observation_content = decode_source_bytes(observation_raw)
        try:
            if mapped is not None:
                observation_entity, observation_parse_ok = authoritative_candidate(
                    observation_raw, mapped, parser_language, path
                )
                candidates = [observation_entity]
                match_method = "authoritative_static_span_hash_validated"
            else:
                candidates, observation_parse_ok = self.candidates(
                    observation_content, parser_language, path
                )
                observation_entity, match_method = select_observation_candidate(
                    candidates, clean(row.get("function_name")), clean(row.get("class_name")),
                    clean(row.get("faulty_code")),
                )
        except Exception as exc:
            status = "entity_map_validation_failed" if mapped is not None else "entity_not_found"
            return self.failure(row, req_id, status, f"entity resolution failed: {exc}",
                                resolved_observation=observation)
        if observation_entity is None:
            return self.failure(
                row, req_id, "entity_not_found",
                f"target did not resolve uniquely; candidates={len(candidates)}",
                resolved_observation=observation,
                evidence_extra={"observation_parser_ok": observation_parse_ok, "observation_match": match_method},
            )

        observation_info = self.repo.commit_info(observation)
        # The line-history implementation is validation-only, but it obeys the
        # same fail-closed rule: a simple method name is not an entity identity.
        names = {observation_entity.qualified_name}
        references = [observation_entity.snippet, clean(row.get("faulty_code"))]
        segments = [LineageSegment(observation, path, observation_entity)]
        rename_links: list[dict[str, Any]] = []
        try:
            rename_chain = self.repo.rename_chain(
                observation, path, self.prefetch_object_oids,
            )
        except GitError as exc:
            return self.failure(row, req_id, "line_history_failed", f"rename traversal failed: {exc}",
                                resolved_observation=observation)
        history_paths = sorted({path, ".mailmap", *(
            value for boundary in rename_chain
            for value in (boundary.old_path, boundary.new_path)
        )})
        try:
            supplemental_prefetch = self.prefetch_history_blobs(
                observation, history_paths
            )
        except GitError as exc:
            return self.failure(
                row, req_id, "history_blob_fetch_failed", str(exc),
                resolved_observation=observation,
                evidence_extra={"rename_segments": [
                    dataclasses.asdict(boundary) for boundary in rename_chain
                ]},
            )
        history_blob_prefetch = {
            "missing_objects": initial_prefetch["missing_objects"]
            + supplemental_prefetch["missing_objects"],
            "fetched_objects": initial_prefetch["fetched_objects"]
            + supplemental_prefetch["fetched_objects"],
            "fetch_batches": initial_prefetch["fetch_batches"]
            + supplemental_prefetch["fetch_batches"],
        }
        mailmap = self.mailmap(observation)
        if self.history_mode == "path-replay":
            rename_links = [
                {**dataclasses.asdict(boundary), "status": "file_rename_edge_validated"}
                for boundary in rename_chain
            ]
        else:
            # The Git -L implementation is a validation baseline only. Keep it
            # fail-closed too: if its conservative same-identity segment linker
            # cannot prove every rename boundary, it emits no partial metrics.
            for boundary in rename_chain:
                old_content = self.repo.blob(boundary.parent, boundary.old_path)
                if old_content is None:
                    return self.failure(
                        row, req_id, "history_resolution_failed",
                        f"line baseline lacks old rename blob at {boundary.commit}",
                        resolved_observation=observation,
                        evidence_extra={"rename_segments": rename_links},
                    )
                try:
                    old_candidates, _ = self.candidates(
                        old_content, parser_language, boundary.old_path
                    )
                    old_entity, old_method = select_history_candidate(
                        old_candidates, names, references
                    )
                except Exception as exc:
                    return self.failure(
                        row, req_id, "history_resolution_failed",
                        f"line baseline rename parser failed: {exc}",
                        resolved_observation=observation,
                        evidence_extra={"rename_segments": rename_links},
                    )
                if old_entity is None:
                    return self.failure(
                        row, req_id, "history_resolution_failed",
                        f"line baseline could not prove entity across {boundary.commit}",
                        resolved_observation=observation,
                        evidence_extra={"rename_segments": rename_links},
                    )
                names.add(old_entity.qualified_name)
                references.append(old_entity.snippet)
                segments.append(LineageSegment(boundary.parent, boundary.old_path, old_entity))
                rename_links.append({
                    **dataclasses.asdict(boundary), "status": "linked_same_identity",
                    "match_method": old_method,
                    "old_entity": old_entity.qualified_name,
                })

        commit_paths: dict[str, set[str]] = defaultdict(set)
        replay_seeds: dict[str, ReplaySeed] = {}
        replay_trace: list[dict[str, Any]] = []
        try:
            if self.history_mode == "path-replay":
                replay_seeds, replay_trace = self.replay_path_entity_history(
                    observation, path, parser_language, observation_entity,
                    rename_chain,
                )
                for sha, seed in replay_seeds.items():
                    commit_paths[sha].update(
                        value for value in (seed.entry.old_path, seed.entry.new_path) if value
                    )
            else:
                for segment in segments:
                    for sha in self.repo.line_history(
                        segment.revision, segment.path,
                        segment.candidate.start_line, segment.candidate.end_line,
                    ):
                        commit_paths[sha].add(segment.path)
        except GitError as exc:
            return self.failure(
                row, req_id, "line_history_failed", str(exc), resolved_observation=observation,
                evidence_extra={"rename_segments": rename_links},
            )
        if self.history_mode == "line":
            for boundary in rename_chain:
                if boundary.old_path in {segment.path for segment in segments}:
                    commit_paths[boundary.commit].update({boundary.old_path, boundary.new_path})

        aliases = {segment.path for segment in segments}
        touches: list[dict[str, Any]] = []
        unresolved: list[dict[str, str]] = []
        statement_complete = True
        for sha in commit_paths:
            try:
                info = (
                    replay_seeds[sha].info
                    if sha in replay_seeds else self.repo.commit_info(sha)
                )
                entries = (
                    [replay_seeds[sha].entry]
                    if sha in replay_seeds else [
                        entry for entry in self.repo.diff_entries(sha, sorted(aliases))
                        if (entry.old_path in aliases or entry.new_path in aliases)
                        and (entry.old_path in commit_paths[sha] or entry.new_path in commit_paths[sha]
                             or len(commit_paths[sha]) > 1)
                    ]
                )
            except GitError as exc:
                unresolved.append({"commit": sha, "reason": str(exc)})
                continue
            best: tuple[int, int, EntityCandidate | None, EntityCandidate | None, DiffEntry,
                        list[tuple[str, int, int, int, int]], int | None] | None = None
            resolved_without_entity_change = False
            for entry in entries:
                parent = info.parents[0] if info.parents else ""
                if sha in replay_seeds:
                    old_content = replay_seeds[sha].old_content
                    new_content = replay_seeds[sha].new_content
                else:
                    old_content = self.repo.blob(parent, entry.old_path) if parent and entry.old_path else None
                    new_content = self.repo.blob(sha, entry.new_path) if entry.new_path else None
                try:
                    if sha in replay_seeds:
                        old_entity = replay_seeds[sha].old_entity
                        new_entity = replay_seeds[sha].new_entity
                    else:
                        old_candidates, _ = self.candidates(
                            old_content, parser_language, entry.old_path or path
                        ) if old_content is not None else ([], True)
                        new_candidates, _ = self.candidates(
                            new_content, parser_language, entry.new_path or path
                        ) if new_content is not None else ([], True)
                        old_entity, _ = select_history_candidate(old_candidates, names, references) if old_candidates else (None, "absent")
                        new_entity, _ = select_history_candidate(new_candidates, names, references) if new_candidates else (None, "absent")
                except Exception as exc:
                    unresolved.append({"commit": sha, "reason": f"entity parser failed: {exc}"})
                    continue
                if old_entity is None and new_entity is None:
                    continue
                old_snippet = old_entity.snippet if old_entity else ""
                new_snippet = new_entity.snippet if new_entity else ""
                method_added, method_deleted, opcodes = line_diff(old_snippet, new_snippet)
                if method_added + method_deleted == 0:
                    # Pure file renames are inserted into commit_paths so the old
                    # lineage can be continued, but the frozen semantics do not
                    # count them as entity touches.
                    resolved_without_entity_change = True
                    continue
                statement_count = modified_statement_count(old_entity, new_entity, opcodes)
                candidate_value = (
                    method_added, method_deleted, old_entity, new_entity, entry, opcodes, statement_count
                )
                if best is None or method_added + method_deleted > best[0] + best[1]:
                    best = candidate_value
            if best is None:
                if resolved_without_entity_change:
                    continue
                unresolved.append({"commit": sha, "reason": "line history commit had no resolvable entity diff"})
                continue
            method_added, method_deleted, old_entity, new_entity, entry, _opcodes, statement_count = best
            parent = info.parents[0] if info.parents else ""
            if sha in replay_seeds:
                old_file = replay_seeds[sha].old_content
                new_file = replay_seeds[sha].new_content
            else:
                old_file = self.repo.blob(parent, entry.old_path) if parent and entry.old_path else ""
                new_file = self.repo.blob(sha, entry.new_path) if entry.new_path else ""
            if old_file is None or new_file is None:
                unresolved.append({"commit": sha, "reason": "tracked file blob missing"})
                continue
            file_added, file_deleted, _ = line_diff(old_file, new_file)
            if statement_count is None:
                statement_complete = False
            touches.append({
                "commit": sha,
                "committer_time": info.committer_time,
                "committer_time_utc": utc_iso(info.committer_time),
                "raw_author_name": info.raw_author_name,
                "raw_author_email": info.raw_author_email,
                "message_sha256": hashlib.sha256(info.message.encode("utf-8", errors="replace")).hexdigest(),
                "is_bug_fix": is_bug_fix(info.message),
                "parents": list(info.parents),
                "diff_status": entry.status,
                "old_path": entry.old_path,
                "new_path": entry.new_path,
                "old_entity": old_entity.qualified_name if old_entity else None,
                "new_entity": new_entity.qualified_name if new_entity else None,
                "method_added": method_added,
                "method_deleted": method_deleted,
                "file_added": file_added,
                "file_deleted": file_deleted,
                "modified_statements": statement_count,
            })

        if unresolved:
            return self.failure(
                row, req_id, "history_resolution_failed",
                f"{len(unresolved)} of {len(commit_paths)} line-history commits unresolved",
                resolved_observation=observation,
                evidence_extra={"rename_segments": rename_links, "unresolved_commits": unresolved,
                                "line_history_commit_count": len(commit_paths)},
            )
        if not touches:
            return self.failure(
                row, req_id, "history_resolution_failed", "no physical entity touches resolved",
                resolved_observation=observation,
                evidence_extra={"rename_segments": rename_links, "line_history_commit_count": len(commit_paths)},
            )

        touches.sort(key=lambda value: (value["committer_time"], value["commit"]))
        method_changes = [item["method_added"] + item["method_deleted"] for item in touches]
        file_changes = [item["file_added"] + item["file_deleted"] for item in touches]
        total_method_added = sum(item["method_added"] for item in touches)
        total_method_deleted = sum(item["method_deleted"] for item in touches)
        total_file_added = sum(item["file_added"] for item in touches)
        total_file_deleted = sum(item["file_deleted"] for item in touches)
        total_commits = len(touches)
        first_time = min(item["committer_time"] for item in touches)
        age_days = math.floor((observation_info.committer_time - first_time) / 86400)
        author_stats: dict[str, dict[str, Any]] = {}
        alias_evidence: dict[str, dict[str, Any]] = {}
        for item in touches:
            identity, canonical_name, canonical_email = mailmap.canonicalize(
                item["raw_author_name"], item["raw_author_email"]
            )
            item["canonical_author_id"] = identity
            item["canonical_author_name"] = canonical_name
            item["canonical_author_email"] = canonical_email
            raw_key = f"{item['raw_author_name']} <{item['raw_author_email']}>"
            alias_evidence[raw_key] = {
                "identity": identity, "canonical_name": canonical_name,
                "canonical_email": canonical_email,
            }
            stats = author_stats.setdefault(identity, {
                "commits": 0, "method_churn": 0, "file_churn": 0,
                "first": item["committer_time"], "last": item["committer_time"],
            })
            stats["commits"] += 1
            stats["method_churn"] += item["method_added"] + item["method_deleted"]
            stats["file_churn"] += item["file_added"] + item["file_deleted"]
            stats["first"] = min(stats["first"], item["committer_time"])
            stats["last"] = max(stats["last"], item["committer_time"])
        distinct_authors = len(author_stats)
        avg_commits_per_author = total_commits / distinct_authors if distinct_authors else None
        avg_method_per_commit = sum(method_changes) / total_commits
        avg_file_per_commit = sum(file_changes) / total_commits
        duration = max(age_days, 1)
        experience_scores: list[float] = []
        experience_components: dict[str, dict[str, float]] = {}
        for identity, stats in sorted(author_stats.items()):
            commit_score = min(stats["commits"] / (2 * avg_commits_per_author), 1.0) if avg_commits_per_author else 0.0
            contribution_period = math.floor((stats["last"] - stats["first"]) / 86400) + 1
            period_score = contribution_period / duration
            time_since_last = math.floor((observation_info.committer_time - stats["last"]) / 86400)
            recency_score = 1.0 - time_since_last / (duration * 0.5)
            method_score = min((stats["method_churn"] / stats["commits"]) / avg_method_per_commit, 1.0) if avg_method_per_commit else 0.0
            file_score = min((stats["file_churn"] / stats["commits"]) / avg_file_per_commit, 1.0) if avg_file_per_commit else 0.0
            weighted = min(max(
                0.3 * commit_score + 0.2 * period_score + 0.2 * recency_score
                + 0.2 * method_score + 0.1 * file_score,
                0.0,
            ), 1.0)
            rounded = round(weighted, 3)
            experience_scores.append(rounded)
            experience_components[identity] = {
                "commit_score": commit_score, "period_score": period_score,
                "recency_score": recency_score, "method_churn_score": method_score,
                "commit_churn_score": file_score, "score": rounded,
            }

        metrics: dict[str, Any] = {
            "process_age_days": age_days,
            "process_bug_density": sum(bool(item["is_bug_fix"]) for item in touches) / total_commits,
            "process_fix_commits": sum(bool(item["is_bug_fix"]) for item in touches),
            "process_avg_codechurn": sum(method_changes) / total_commits,
            "process_max_codechurn": max(method_changes),
            "process_total_codechurn": sum(method_changes),
            "process_total_modified_statements": (
                sum(int(item["modified_statements"]) for item in touches) if statement_complete else None
            ),
            "process_total_commits": total_commits,
            "process_commits_count": total_commits,
            "process_max_commit_loc_changes": max(file_changes),
            "process_avg_commit_loc_changes": sum(file_changes) / total_commits,
            "process_total_commit_churn": total_file_added + total_file_deleted,
            "process_commit_churn_added": total_file_added,
            "process_commit_churn_deleted": total_file_deleted,
            "process_change_pattern_count": len({
                dt.datetime.fromtimestamp(item["committer_time"], tz=dt.timezone.utc).strftime("%Y-%m")
                for item in touches
            }),
            "process_method_churn_added": total_method_added,
            "process_method_churn_deleted": total_method_deleted,
            "process_total_method_churn": total_method_added + total_method_deleted,
            "process_avg_method_loc_changes": sum(method_changes) / total_commits,
            "process_max_method_loc_changes": max(method_changes),
            "process_distinct_authors": distinct_authors,
            "process_avg_developer_experience": (
                sum(experience_scores) / len(experience_scores) if experience_scores else None
            ),
            "process_distinct_commit_names": total_commits,
            "process_avg_commits_per_author": avg_commits_per_author,
            "process_avg_code_churn_per_author": (
                (total_method_added + total_method_deleted) / distinct_authors if distinct_authors else None
            ),
        }
        self._assert_invariants(metrics)
        overrides = {}
        overall_status = "ok"
        detail = "complete entity history at observation cutoff"
        if not statement_complete:
            overall_status = "ok_statement_metric_unavailable"
            detail = "history complete; at least one entity side lacked an authoritative statement parse"
            overrides["process_total_modified_statements"] = "statement_parse_incomplete"
        if mailmap.warnings:
            for metric in (
                "process_distinct_authors", "process_avg_developer_experience",
                "process_avg_commits_per_author", "process_avg_code_churn_per_author",
            ):
                metrics[metric] = None
                overrides[metric] = "mailmap_parse_incomplete"
            if overall_status == "ok":
                overall_status = "ok_author_metrics_unavailable"
                detail = "history complete; .mailmap contained unsupported entries"

        result = {
            "row_id": clean(row.get("row_id")), "process_request_id": req_id,
            "process_status": overall_status, "process_status_detail": detail,
            "process_extractor_id": EXTRACTOR_ID, "process_extractor_version": EXTRACTOR_VERSION,
            "process_semantics_sha256": self.semantics_sha256,
            "process_observation_commit": observation,
            "process_observation_time_utc": utc_iso(observation_info.committer_time),
            "process_first_touch_commit": touches[0]["commit"],
            "process_first_touch_time_utc": utc_iso(first_time),
            "process_last_touch_commit": touches[-1]["commit"],
            "process_last_touch_time_utc": utc_iso(touches[-1]["committer_time"]),
            "process_entity_match_method": match_method,
            "process_entity_qualified_name": observation_entity.qualified_name,
            "process_path_at_observation": path,
            "process_faulty_revision_kind": clean(row.get("faulty_revision_kind")),
            "process_history_scope_policy": HISTORY_SCOPE_POLICY,
            "process_merge_policy": MERGE_POLICY,
            "process_entity_lineage_policy": ENTITY_LINEAGE_POLICY,
            "process_file_rename_policy": FILE_RENAME_POLICY,
            "process_source_bytes_policy": SOURCE_BYTES_POLICY,
            "process_tms_policy": TMS_POLICY,
            "process_bug_classifier_version": "bug-message-v1",
            "process_entity_map_sha256": self.entity_map_sha256,
            "process_history_mode": self.history_mode,
            "process_metric_status_map": status_map("ok", overrides),
            "process_avg_code_churn_per_author_released": (
                (total_file_added + total_file_deleted) / total_commits
            ),
            "process_avg_code_churn_per_author_released_status": "ok",
            **metrics,
        }
        evidence = {
            "process_request_id": req_id, "status": overall_status, "detail": detail,
            "repository_path": str(self.repo.path), "observation_commit": observation,
            "observation_time_utc": utc_iso(observation_info.committer_time),
            "observation_path": path, "observation_entity": observation_entity.qualified_name,
            "observation_match_method": match_method,
            "entity_map_row_used": mapped is not None,
            "entity_map_sha256": self.entity_map_sha256,
            "history_mode": self.history_mode,
            "history_scope_policy": HISTORY_SCOPE_POLICY,
            "merge_policy": MERGE_POLICY,
            "entity_lineage_policy": ENTITY_LINEAGE_POLICY,
            "file_rename_policy": FILE_RENAME_POLICY,
            "source_bytes_policy": SOURCE_BYTES_POLICY,
            "tms_policy": TMS_POLICY,
            "bug_classifier_version": "bug-message-v1",
            "observation_parser": observation_entity.parser,
            "observation_parser_ok": observation_parse_ok,
            "rename_segments": rename_links,
            "lineage_segments": [
                {"revision": segment.revision, "path": segment.path,
                 "entity": segment.candidate.qualified_name,
                 "start_line": segment.candidate.start_line, "end_line": segment.candidate.end_line}
                for segment in segments
            ],
            "line_history_commit_count": len(commit_paths),
            "path_replay_trace": replay_trace,
            "history_blob_prefetch": history_blob_prefetch,
            "touch_commits": touches,
            "author_aliases": alias_evidence,
            "developer_experience_components": experience_components,
            "mailmap_warnings": mailmap.warnings,
            "warnings": (["negative_age_timestamp_anomaly"] if age_days < 0 else []),
        }
        return result, evidence

    @staticmethod
    def _assert_invariants(metrics: Mapping[str, Any]) -> None:
        assert metrics["process_total_commits"] == metrics["process_commits_count"]
        assert metrics["process_total_commits"] == metrics["process_distinct_commit_names"]
        assert metrics["process_total_method_churn"] == (
            metrics["process_method_churn_added"] + metrics["process_method_churn_deleted"]
        )
        assert metrics["process_total_commit_churn"] == (
            metrics["process_commit_churn_added"] + metrics["process_commit_churn_deleted"]
        )
        assert metrics["process_total_codechurn"] == metrics["process_total_method_churn"]
        assert metrics["process_avg_codechurn"] == metrics["process_avg_method_loc_changes"]
        assert metrics["process_max_codechurn"] == metrics["process_max_method_loc_changes"]


class RepositoryResolver:
    def __init__(self, roots: Sequence[Path], mapping: Mapping[str, str]):
        self.roots = [root.resolve() for root in roots]
        self.mapping = {str(key).lower(): Path(value).expanduser().resolve() for key, value in mapping.items()}
        self.cache: dict[str, Path | None] = {}

    @staticmethod
    def valid_repo(path: Path) -> bool:
        if not path.exists():
            return False
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--git-dir"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        return result.returncode == 0

    def resolve(self, slug: str) -> Path | None:
        key = slug.strip().lower().strip("/")
        if key in self.cache:
            return self.cache[key]
        candidates: list[Path] = []
        if key in self.mapping:
            candidates.append(self.mapping[key])
        owner, _, repo = key.partition("/")
        for root in self.roots:
            candidates.extend([
                root / owner / repo,
                root / owner / f"{repo}.git",
                root / f"{owner}__{repo}",
                root / f"{owner}__{repo}.git",
                root / repo,
                root / f"{repo}.git",
            ])
        resolved = next((candidate for candidate in candidates if self.valid_repo(candidate)), None)
        self.cache[key] = resolved
        return resolved


def load_mapping(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "repositories" in data:
        data = data["repositories"]
    if not isinstance(data, dict):
        raise ValueError("repository map must be a mapping or contain a repositories mapping")
    return {str(key): str(value) for key, value in data.items()}


def validate_metric_contract(path: Path) -> None:
    contract = yaml.safe_load(path.read_text(encoding="utf-8"))
    declared = tuple(
        item["id"] for item in contract.get("metrics", []) if item.get("level") == "function_history"
    )
    if set(declared) != set(PROCESS_METRICS) or len(declared) != 25:
        raise RuntimeError(
            f"process metric contract drift: expected 25 known fields, got {len(declared)}; "
            f"missing={sorted(set(PROCESS_METRICS) - set(declared))}; "
            f"extra={sorted(set(declared) - set(PROCESS_METRICS))}"
        )


def checkpoint_group_id(process_request_id: str, map_signature: str) -> str:
    """Identify one atomic evidence-plus-metric checkpoint transaction."""

    return hashlib.sha256(
        (process_request_id + "\x1f" + map_signature).encode("utf-8")
    ).hexdigest()[:32]


def checkpoint_transaction_hash(
    metric_rows: Sequence[Mapping[str, Any]], evidence: Mapping[str, Any],
) -> str:
    """Hash the complete evidence-plus-metric transaction without self-reference."""

    evidence_payload = {
        key: value for key, value in evidence.items()
        if key != "checkpoint_transaction_sha256"
    }
    ordered_rows = sorted(
        (dict(row) for row in metric_rows), key=lambda row: clean(row.get("row_id"))
    )
    return hashlib.sha256(encode_source_text(canonical_json({
        "evidence": evidence_payload, "metric_rows": ordered_rows,
    }))).hexdigest()


def _read_jsonl_prefix(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Read complete JSON objects and report an interrupted final record."""

    records: list[dict[str, Any]] = []
    if not path.exists():
        return records, False
    incomplete_tail = False
    with path.open("rb") as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            try:
                value = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # Only a torn final append is recoverable. Corruption followed
                # by more bytes is not a checkpoint boundary we can trust.
                if handle.read():
                    raise RuntimeError(f"non-tail JSON corruption in checkpoint {path}")
                incomplete_tail = True
                break
            if not isinstance(value, dict):
                raise RuntimeError(f"checkpoint record is not an object: {path}")
            records.append(value)
    return records, incomplete_tail


def _atomic_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".reconcile.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def reconcile_checkpoint(
    metrics_path: Path,
    evidence_path: Path,
    *,
    expected_groups: Mapping[str, Sequence[str]],
    expected_request_by_group: Mapping[str, str],
    expected_group_by_row: Mapping[str, str],
    expected_provenance: Mapping[str, str],
) -> set[str]:
    """Validate and retain only complete, current checkpoint transactions.

    Evidence is written before the rows for one request/entity-map selection.
    A crash can therefore leave either a torn JSON line or an evidence record
    followed by only some duplicated ledger rows.  Resume is safe only after
    both streams are reconciled as an atomic group.  Any *complete* stale or
    foreign record fails closed instead of being silently discarded.
    """

    metric_records, metric_tail = _read_jsonl_prefix(metrics_path)
    evidence_records, evidence_tail = _read_jsonl_prefix(evidence_path)
    metric_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_ids: set[str] = set()
    metric_provenance_fields = {
        "process_extractor_id": expected_provenance["extractor_id"],
        "process_extractor_version": expected_provenance["extractor_version"],
        "process_extractor_script_sha256": expected_provenance["script_sha256"],
        "process_metric_contract_sha256": expected_provenance["metric_contract_sha256"],
        "process_semantics_sha256": expected_provenance["semantics_sha256"],
        "process_entity_map_sha256": expected_provenance["entity_map_sha256"],
        "process_history_mode": expected_provenance["history_mode"],
        "process_history_scope_policy": HISTORY_SCOPE_POLICY,
        "process_merge_policy": MERGE_POLICY,
        "process_entity_lineage_policy": ENTITY_LINEAGE_POLICY,
        "process_file_rename_policy": FILE_RENAME_POLICY,
        "process_source_bytes_policy": SOURCE_BYTES_POLICY,
        "process_tms_policy": TMS_POLICY,
    }
    for record in metric_records:
        row_id = clean(record.get("row_id"))
        group_id = clean(record.get("process_checkpoint_group_id"))
        if not row_id or row_id in row_ids:
            raise RuntimeError(
                f"invalid or duplicate row_id in checkpoint {metrics_path}: {row_id!r}"
            )
        if expected_group_by_row.get(row_id) != group_id:
            raise RuntimeError(
                f"checkpoint row {row_id!r} is foreign or has a different transaction binding"
            )
        if clean(record.get("process_request_id")) != expected_request_by_group[group_id]:
            raise RuntimeError(f"checkpoint row {row_id!r} has a different request binding")
        for field, expected in metric_provenance_fields.items():
            if clean(record.get(field)) != expected:
                raise RuntimeError(
                    f"checkpoint row {row_id!r} has stale {field} provenance; use --force"
                )
        if not clean(record.get("process_status")):
            raise RuntimeError(f"checkpoint row {row_id!r} has an empty status")
        try:
            statuses = json.loads(str(record.get("process_metric_status_map", "")))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"checkpoint row {row_id!r} has an invalid status map") from exc
        if not isinstance(statuses, dict) or set(statuses) != set(PROCESS_METRICS):
            raise RuntimeError(f"checkpoint row {row_id!r} has a non-contract status map")
        row_ids.add(row_id)
        metric_by_group[group_id].append(record)

    evidence_by_group: dict[str, dict[str, Any]] = {}
    evidence_provenance_fields = {
        "extractor_id": expected_provenance["extractor_id"],
        "extractor_version": expected_provenance["extractor_version"],
        "extractor_script_sha256": expected_provenance["script_sha256"],
        "metric_contract_sha256": expected_provenance["metric_contract_sha256"],
        "semantics_sha256": expected_provenance["semantics_sha256"],
        "entity_map_sha256": expected_provenance["entity_map_sha256"],
        "history_mode": expected_provenance["history_mode"],
        "history_scope_policy": HISTORY_SCOPE_POLICY,
        "merge_policy": MERGE_POLICY,
        "entity_lineage_policy": ENTITY_LINEAGE_POLICY,
        "file_rename_policy": FILE_RENAME_POLICY,
        "source_bytes_policy": SOURCE_BYTES_POLICY,
        "tms_policy": TMS_POLICY,
    }
    for record in evidence_records:
        group_id = clean(record.get("process_checkpoint_group_id"))
        if group_id not in expected_groups:
            raise RuntimeError(f"checkpoint evidence has a foreign transaction {group_id!r}")
        if group_id in evidence_by_group:
            raise RuntimeError(f"checkpoint evidence duplicates transaction {group_id!r}")
        if clean(record.get("process_request_id")) != expected_request_by_group[group_id]:
            raise RuntimeError(f"checkpoint evidence {group_id!r} has a different request binding")
        declared_rows = record.get("row_ids")
        if not isinstance(declared_rows, list) or tuple(map(str, declared_rows)) != tuple(
            expected_groups[group_id]
        ):
            raise RuntimeError(f"checkpoint evidence {group_id!r} has a different row binding")
        for field, expected in evidence_provenance_fields.items():
            if clean(record.get(field)) != expected:
                raise RuntimeError(
                    f"checkpoint evidence {group_id!r} has stale {field} provenance; use --force"
                )
        if not clean(record.get("status")):
            raise RuntimeError(f"checkpoint evidence {group_id!r} has an empty status")
        evidence_by_group[group_id] = record

    completed_groups: set[str] = set()
    for group_id, expected_rows in expected_groups.items():
        metrics = metric_by_group.get(group_id, [])
        evidence = evidence_by_group.get(group_id)
        if evidence is None or {clean(row.get("row_id")) for row in metrics} != set(expected_rows):
            continue
        if {clean(row.get("process_status")) for row in metrics} != {clean(evidence.get("status"))}:
            raise RuntimeError(f"checkpoint transaction {group_id!r} has conflicting statuses")
        declared_transaction_hash = clean(evidence.get("checkpoint_transaction_sha256"))
        observed_transaction_hash = checkpoint_transaction_hash(metrics, evidence)
        if declared_transaction_hash != observed_transaction_hash:
            raise RuntimeError(
                f"checkpoint transaction {group_id!r} content hash differs; use --force"
            )
        completed_groups.add(group_id)

    retained_metrics = [
        record for record in metric_records
        if clean(record.get("process_checkpoint_group_id")) in completed_groups
    ]
    retained_evidence = [
        record for record in evidence_records
        if clean(record.get("process_checkpoint_group_id")) in completed_groups
    ]
    if (
        metric_tail or evidence_tail
        or len(retained_metrics) != len(metric_records)
        or len(retained_evidence) != len(evidence_records)
    ):
        _atomic_jsonl(metrics_path, retained_metrics)
        _atomic_jsonl(evidence_path, retained_evidence)
    return {clean(record.get("row_id")) for record in retained_metrics}


def atomic_parquet_from_jsonl(jsonl: Path, parquet: Path) -> None:
    records = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    frame = pd.DataFrame.from_records(records)
    temporary = parquet.with_suffix(parquet.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, parquet)


def load_selected_columns(
    ledger: Path, row_ids: Sequence[str], columns: Sequence[str]
) -> pd.DataFrame:
    """Load selected Parquet rows/columns one bounded row group at a time."""

    if not row_ids:
        return pd.DataFrame(columns=list(dict.fromkeys(["row_id", *columns])))
    import pyarrow.parquet as pq

    wanted = set(map(str, row_ids))
    pieces: list[pd.DataFrame] = []
    parquet = pq.ParquetFile(ledger)
    for row_group in range(parquet.num_row_groups):
        identifiers = parquet.read_row_group(row_group, columns=["row_id"]).to_pandas()
        present = set(identifiers["row_id"].astype(str)) & wanted
        if not present:
            continue
        selected_columns = list(dict.fromkeys(["row_id", *columns]))
        values = parquet.read_row_group(row_group, columns=selected_columns).to_pandas()
        pieces.append(values[values["row_id"].astype(str).isin(present)].copy())
    return (
        pd.concat(pieces, ignore_index=True)
        if pieces else pd.DataFrame(columns=list(dict.fromkeys(["row_id", *columns])))
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--repo-root", type=Path, action="append", default=[])
    parser.add_argument("--repo-map", type=Path)
    parser.add_argument(
        "--entity-map", type=Path,
        help="canonical faulty static table supplying exact selected entity spans/hashes",
    )
    parser.add_argument(
        "--history-mode", choices=("line", "path-replay"), default="path-replay",
        help=(
            "line is the frozen git-log-L baseline; path-replay is the exact "
            "file-lineage replay mode gated by equivalence validation"
        ),
    )
    parser.add_argument(
        "--history-cache-dir", type=Path, default=DEFAULT_HISTORY_CACHE,
        help="persistent, content-validated cache for raw repository/path histories",
    )
    parser.add_argument(
        "--repository-access-lock", type=Path, default=DEFAULT_REPOSITORY_ACCESS_LOCK,
        help="shared object-store coordination lock; process extraction is an exclusive writer",
    )
    parser.add_argument(
        "--repository-lock-timeout-seconds", type=float, default=0.0,
        help="seconds to wait for repository access; zero fails immediately",
    )
    parser.add_argument("--metric-contract", type=Path, default=DEFAULT_METRIC_CONTRACT)
    parser.add_argument("--semantics", type=Path, default=DEFAULT_SEMANTICS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument(
        "--path-batch-telemetry", type=Path,
        help=(
            "optional validation-only JSONL with one timing/status record per "
            "repository/path batch; production metrics never depend on it"
        ),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--row-id", action="append", default=[])
    parser.add_argument("--source-corpus", action="append", default=[])
    parser.add_argument("--repo-slug", action="append", default=[])
    parser.add_argument("--include-excluded", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run(args: argparse.Namespace) -> int:
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("shard index must satisfy 0 <= index < count")
    if args.workers < 1:
        raise SystemExit("workers must be positive")
    validate_metric_contract(args.metric_contract)
    semantics = yaml.safe_load(args.semantics.read_text(encoding="utf-8"))
    if semantics.get("extractor_id") != EXTRACTOR_ID or str(semantics.get("extractor_version")) != EXTRACTOR_VERSION:
        raise RuntimeError("process semantics extractor id/version does not match implementation")
    semantics_hash = sha256_file(args.semantics)
    script_hash = sha256_file(SCRIPT)
    metric_contract_hash = sha256_file(args.metric_contract)
    entity_map, entity_map_hash = load_entity_map(args.entity_map)
    shard_columns = [
        "row_id", "source_corpus", "included_in_extractable_universe", "repo_slug",
        "faulty_revision", "path", "language",
    ]
    # `faulty_code` is by far the largest ledger column. Project/filter narrow
    # metadata and the stable observation shard first, then load source snippets
    # for only the selected row IDs. This keeps each 64-way worker from
    # materializing the complete 290k-row source corpus in memory.
    frame = pd.read_parquet(args.ledger, columns=shard_columns)
    if not args.include_excluded:
        frame = frame[frame["included_in_extractable_universe"].astype(bool)]
    if args.row_id:
        frame = frame[frame["row_id"].isin(args.row_id)]
    if args.source_corpus:
        frame = frame[frame["source_corpus"].isin(args.source_corpus)]
    if args.repo_slug:
        wanted = {value.lower() for value in args.repo_slug}
        frame = frame[frame["repo_slug"].str.lower().isin(wanted)]
    frame["process_observation_group_id"] = [
        observation_group_id({
            "repo_slug": repo_slug, "faulty_revision": revision,
            "path": path, "language": language,
        })
        for repo_slug, revision, path, language in zip(
            frame["repo_slug"], frame["faulty_revision"], frame["path"], frame["language"],
            strict=True,
        )
    ]
    frame["process_path_group_id"] = [
        path_group_id({
            "repo_slug": repo_slug, "path": path, "language": language,
        })
        for repo_slug, path, language in zip(
            frame["repo_slug"], frame["path"], frame["language"], strict=True,
        )
    ]
    frame = frame[
        frame["process_path_group_id"].map(
            lambda value: int(value[:16], 16) % args.shard_count == args.shard_index
        )
    ].copy()
    selected_row_ids = frame["row_id"].astype(str).tolist()
    if selected_row_ids:
        details = load_selected_columns(
            args.ledger, selected_row_ids,
            ["faulty_revision_kind", "function_name", "class_name",
             "faulty_code_sha256", "faulty_code"],
        )
        if details["row_id"].duplicated().any():
            raise RuntimeError("ledger row_id is not unique while loading process details")
        frame = frame.merge(details, on="row_id", how="left", validate="one_to_one")
        if frame["faulty_code"].isna().any():
            missing = frame.loc[frame["faulty_code"].isna(), "row_id"].head(5).tolist()
            raise RuntimeError(f"process detail projection missed selected row IDs: {missing}")
    else:
        for column in (
            "faulty_revision_kind", "function_name", "class_name",
            "faulty_code_sha256", "faulty_code",
        ):
            frame[column] = pd.Series(dtype="object")
    records = frame.to_dict(orient="records")
    for record in records:
        record["process_request_id"] = request_id(record)
    records.sort(key=lambda item: (
        clean(item.get("repo_slug")), clean(item.get("faulty_revision")), clean(item.get("path")),
        clean(item.get("function_name")), clean(item.get("row_id")),
    ))
    if args.limit is not None:
        records = records[:args.limit]
    unique_requests = len({record["process_request_id"] for record in records})
    unique_observations = len({record["process_observation_group_id"] for record in records})
    unique_paths = len({record["process_path_group_id"] for record in records})
    if args.dry_run:
        print(canonical_json({
            "rows": len(records), "unique_requests": unique_requests,
            "unique_observation_files": unique_observations,
            "unique_repository_paths": unique_paths,
            "requests_per_observation_file": (
                unique_requests / unique_observations if unique_observations else None
            ),
            "shard_index": args.shard_index, "shard_count": args.shard_count,
        }))
        return 0

    output = args.output or (
        EXPERIMENT / "data/interim/process_metrics"
        / f"shard-{args.shard_index:05d}-of-{args.shard_count:05d}.jsonl"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    evidence_path = output.with_name(output.stem + ".evidence.jsonl")
    manifest_path = output.with_name(output.stem + ".manifest.json")
    parquet_path = output.with_suffix(".parquet")
    if args.force:
        for path in (
            output, evidence_path, manifest_path, parquet_path,
            *([args.path_batch_telemetry] if args.path_batch_telemetry else []),
        ):
            if path.exists():
                path.unlink()
    if (
        args.path_batch_telemetry is not None
        and args.path_batch_telemetry.exists()
        and not args.force
    ):
        raise RuntimeError("path-batch telemetry requires --force or a fresh output path")
    expected_groups: dict[str, list[str]] = defaultdict(list)
    expected_request_by_group: dict[str, str] = {}
    expected_group_by_row: dict[str, str] = {}
    for record in records:
        mapped = entity_map.get(clean(record.get("row_id")))
        map_signature = (
            canonical_json(dataclasses.asdict(mapped)) if mapped is not None
            else "entity_map_not_exact" if entity_map_hash else "no_entity_map"
        )
        group_id = checkpoint_group_id(record["process_request_id"], map_signature)
        record["_process_checkpoint_group_id"] = group_id
        expected_groups[group_id].append(clean(record.get("row_id")))
        expected_request_by_group[group_id] = record["process_request_id"]
        expected_group_by_row[clean(record.get("row_id"))] = group_id
    checkpoint_provenance = {
        "extractor_id": EXTRACTOR_ID,
        "extractor_version": EXTRACTOR_VERSION,
        "script_sha256": script_hash,
        "metric_contract_sha256": metric_contract_hash,
        "semantics_sha256": semantics_hash,
        "entity_map_sha256": entity_map_hash,
        "history_mode": args.history_mode,
    }
    completed = reconcile_checkpoint(
        output, evidence_path,
        expected_groups=expected_groups,
        expected_request_by_group=expected_request_by_group,
        expected_group_by_row=expected_group_by_row,
        expected_provenance=checkpoint_provenance,
    )
    pending = [record for record in records if clean(record.get("row_id")) not in completed]
    roots = args.repo_root or [DEFAULT_REPO_ROOT]
    resolver = RepositoryResolver(roots, load_mapping(args.repo_map))
    worker_state = threading.local()
    by_request: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in pending:
        mapped = entity_map.get(clean(record.get("row_id")))
        map_signature = (
            canonical_json(dataclasses.asdict(mapped)) if mapped is not None
            else "entity_map_not_exact" if entity_map_hash else "no_entity_map"
        )
        by_request[(record["process_request_id"], map_signature)].append(record)
    by_observation: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for group in by_request.values():
        by_observation[group[0]["process_observation_group_id"]].append(group)
    by_path: dict[str, list[list[list[dict[str, Any]]]]] = defaultdict(list)
    for observation_id, groups in by_observation.items():
        by_path[groups[0][0]["process_path_group_id"]].append(groups)

    def compute(group: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        first = group[0]
        if entity_map_hash and clean(first.get("row_id")) not in entity_map:
            return failure_artifacts(
                first, first["process_request_id"], "entity_map_not_exact",
                "canonical faulty source selection is not selected_unique_exact; "
                "name/snippet fallback is forbidden in canonical production",
                semantics_sha256=semantics_hash,
                entity_map_sha256=entity_map_hash,
                history_mode=args.history_mode,
                evidence_extra={
                    "entity_map_row_used": False,
                    "entity_map_sha256": entity_map_hash,
                },
            )
        repo_path = resolver.resolve(clean(first.get("repo_slug")))
        if repo_path is None:
            return failure_artifacts(
                first, first["process_request_id"], "missing_repository",
                f"no local mapping for {clean(first.get('repo_slug'))}",
                semantics_sha256=semantics_hash,
                entity_map_sha256=entity_map_hash,
                history_mode=args.history_mode,
            )
        try:
            analyzer = getattr(worker_state, "analyzer", None)
            analyzer_path = getattr(worker_state, "analyzer_path", None)
            if analyzer is None or analyzer_path != repo_path:
                analyzer = ProcessAnalyzer(
                    repo_path, semantics_hash, entity_map, entity_map_hash,
                    args.history_mode, args.history_cache_dir,
                    clean(first.get("repo_slug")).lower(),
                )
                worker_state.analyzer = analyzer
                worker_state.analyzer_path = repo_path
            return analyzer.analyze(first)
        except Exception as exc:  # Preserve the row and make unexpected failures auditable.
            return failure_artifacts(
                first, first["process_request_id"], "extractor_exception", repr(exc),
                semantics_sha256=semantics_hash,
                entity_map_sha256=entity_map_hash,
                history_mode=args.history_mode,
                repository_path=str(repo_path),
            )

    path_batches = list(by_path.values())

    def compute_batch(
        path_batch: list[list[list[dict[str, Any]]]],
    ) -> tuple[
        list[tuple[list[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]],
        dict[str, Any],
    ]:
        # Every observation batch here shares one repo/path/language key. Prime
        # every distinct exact cutoff independently; only identical cutoff/path
        # cache hits are reusable.
        started = time.perf_counter()
        flattened = [group for observation in path_batch for group in observation]
        first = flattened[0][0]
        eligible = [
            group for group in flattened
            if not entity_map_hash or clean(group[0].get("row_id")) in entity_map
        ]
        repo_path = resolver.resolve(clean(first.get("repo_slug"))) if eligible else None
        if repo_path is not None and args.history_mode == "path-replay":
            analyzer = getattr(worker_state, "analyzer", None)
            analyzer_path = getattr(worker_state, "analyzer_path", None)
            if analyzer is None or analyzer_path != repo_path:
                analyzer = ProcessAnalyzer(
                    repo_path, semantics_hash, entity_map, entity_map_hash,
                    args.history_mode, args.history_cache_dir,
                    clean(first.get("repo_slug")).lower(),
                )
                worker_state.analyzer = analyzer
                worker_state.analyzer_path = repo_path
            try:
                analyzer.repo.prime_raw_path_histories(
                    [clean(group[0].get("faulty_revision")) for group in eligible],
                    clean(first.get("path")),
                )
            except GitError:
                # Analyze preserves an explicit row-level failure; priming is
                # only an exact optimization and never changes semantics.
                pass
        batch_results = [(group, compute(group)) for group in flattened]
        status_counts: dict[str, int] = defaultdict(int)
        for group, (result, _evidence) in batch_results:
            status_counts[clean(result.get("process_status"))] += len(group)
        telemetry = {
            "process_path_group_id": first["process_path_group_id"],
            "repo_slug": clean(first.get("repo_slug")),
            "path": clean(first.get("path")),
            "language": clean(first.get("language")),
            "rows": sum(len(group) for group in flattened),
            "unique_requests": len({
                clean(group[0].get("process_request_id")) for group in flattened
            }),
            "unique_observations": len(path_batch),
            "compute_seconds": time.perf_counter() - started,
            "process_status_counts": dict(sorted(status_counts.items())),
        }
        return batch_results, telemetry

    if args.path_batch_telemetry is not None:
        args.path_batch_telemetry.parent.mkdir(parents=True, exist_ok=True)
    telemetry_context = (
        args.path_batch_telemetry.open("a", encoding="utf-8")
        if args.path_batch_telemetry is not None else contextlib.nullcontext(None)
    )
    with (
        output.open("a", encoding="utf-8") as metrics_handle,
        evidence_path.open("a", encoding="utf-8") as evidence_handle,
        telemetry_context as telemetry_handle,
    ):
        if args.workers == 1:
            iterator: Iterable[
                tuple[
                    list[tuple[list[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]],
                    dict[str, Any],
                ]
            ] = (compute_batch(batch) for batch in path_batches)
        else:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
            iterator = executor.map(compute_batch, path_batches)
        written = 0
        written_since_checkpoint = 0
        try:
            for batch_results, batch_telemetry in iterator:
                write_started = time.perf_counter()
                for group, (base_result, evidence) in batch_results:
                    group_id = clean(group[0].get("_process_checkpoint_group_id"))
                    evidence = {
                        **evidence,
                        "process_checkpoint_group_id": group_id,
                        "row_ids": [clean(record.get("row_id")) for record in group],
                        "extractor_id": EXTRACTOR_ID,
                        "extractor_version": EXTRACTOR_VERSION,
                        "extractor_script_sha256": script_hash,
                        "metric_contract_sha256": metric_contract_hash,
                        "semantics_sha256": semantics_hash,
                        "entity_map_sha256": entity_map_hash,
                        "history_mode": args.history_mode,
                    }
                    result_rows: list[dict[str, Any]] = []
                    for record in group:
                        result = dict(base_result)
                        result["row_id"] = clean(record.get("row_id"))
                        result.update({
                            "process_checkpoint_group_id": group_id,
                            "process_extractor_script_sha256": script_hash,
                            "process_metric_contract_sha256": metric_contract_hash,
                        })
                        result_rows.append(result)
                    evidence["checkpoint_transaction_sha256"] = (
                        checkpoint_transaction_hash(result_rows, evidence)
                    )
                    evidence_handle.write(
                        json.dumps(evidence, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    for result in result_rows:
                        metrics_handle.write(
                            json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
                        )
                        written += 1
                        written_since_checkpoint += 1
                    if written_since_checkpoint >= args.checkpoint_every:
                        metrics_handle.flush()
                        evidence_handle.flush()
                        os.fsync(metrics_handle.fileno())
                        os.fsync(evidence_handle.fileno())
                        written_since_checkpoint = 0
                batch_telemetry["output_write_seconds"] = (
                    time.perf_counter() - write_started
                )
                batch_telemetry["elapsed_seconds"] = (
                    float(batch_telemetry["compute_seconds"])
                    + float(batch_telemetry["output_write_seconds"])
                )
                if telemetry_handle is not None:
                    telemetry_handle.write(
                        json.dumps(batch_telemetry, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    telemetry_handle.flush()
                    os.fsync(telemetry_handle.fileno())
        finally:
            if args.workers != 1:
                executor.shutdown(wait=True)
        metrics_handle.flush()
        evidence_handle.flush()
        os.fsync(metrics_handle.fileno())
        os.fsync(evidence_handle.fileno())
    finalization_started = time.perf_counter()
    final_ids = reconcile_checkpoint(
        output, evidence_path,
        expected_groups=expected_groups,
        expected_request_by_group=expected_request_by_group,
        expected_group_by_row=expected_group_by_row,
        expected_provenance=checkpoint_provenance,
    )
    selected_ids = {clean(record.get("row_id")) for record in records}
    if final_ids != selected_ids:
        raise RuntimeError(f"checkpoint incomplete: expected {len(selected_ids)}, found {len(final_ids)}")
    atomic_parquet_from_jsonl(output, parquet_path)
    selected_row_ids_sha256 = hashlib.sha256(
        ("\n".join(sorted(selected_ids)) + "\n").encode("utf-8")
    ).hexdigest()
    status_counts: dict[str, int] = defaultdict(int)
    with output.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                status_counts[str(json.loads(line).get("process_status", ""))] += 1
    finalization_seconds = time.perf_counter() - finalization_started
    manifest = {
        "stage": "process_metric_extraction_shard",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "extractor_id": EXTRACTOR_ID, "extractor_version": EXTRACTOR_VERSION,
        "script": str(SCRIPT), "script_sha256": script_hash,
        "metric_contract": str(args.metric_contract), "metric_contract_sha256": metric_contract_hash,
        "semantics": str(args.semantics), "semantics_sha256": semantics_hash,
        "entity_map": str(args.entity_map) if args.entity_map else None,
        "entity_map_sha256": entity_map_hash or None,
        "entity_map_selected_rows": len(entity_map),
        "history_mode": args.history_mode,
        "semantic_policies": {
            "history_scope": HISTORY_SCOPE_POLICY,
            "merge": MERGE_POLICY,
            "entity_lineage": ENTITY_LINEAGE_POLICY,
            "file_rename": FILE_RENAME_POLICY,
            "source_bytes": SOURCE_BYTES_POLICY,
            "tms": TMS_POLICY,
            "bug_classifier": "bug-message-v1",
        },
        "history_cache_dir": str(args.history_cache_dir),
        "repository_access": {
            "path": str(args.repository_access_lock.resolve()),
            "mode": "exclusive",
            "inherited_from_launcher": bool(
                getattr(args, "repository_access_lock_inherited", False)
            ),
        },
        "ledger": str(args.ledger), "ledger_sha256": sha256_file(args.ledger),
        "shard_index": args.shard_index, "shard_count": args.shard_count,
        "rows": len(records), "unique_requests": unique_requests,
        "selected_row_ids_sha256": selected_row_ids_sha256,
        "status_counts": dict(sorted(status_counts.items())),
        "finalization_seconds": finalization_seconds,
        "unique_observation_files": unique_observations,
        "unique_repository_paths": unique_paths,
        "requests_per_observation_file": (
            unique_requests / unique_observations if unique_observations else None
        ),
        "output_jsonl": str(output), "output_jsonl_sha256": sha256_file(output),
        "output_parquet": str(parquet_path), "output_parquet_sha256": sha256_file(parquet_path),
        "evidence_jsonl": str(evidence_path), "evidence_jsonl_sha256": sha256_file(evidence_path),
        "path_batch_telemetry": (
            str(args.path_batch_telemetry) if args.path_batch_telemetry else None
        ),
        "path_batch_telemetry_sha256": (
            sha256_file(args.path_batch_telemetry) if args.path_batch_telemetry else None
        ),
        "invariants": {
            "row_ids_complete": final_ids == selected_ids,
            "future_commits_excluded_by_revision_root": True,
            "understand_used": False,
            "released_numeric_metrics_used": False,
            "missing_values_are_not_zero_filled": True,
            "repository_path_groups_co_located_within_shards": True,
            "cache_keys_include_exact_revision_path_and_entity_range": True,
            "cross_cutoff_history_derivation_disabled": True,
            "source_hashes_and_spans_use_raw_git_bytes": True,
            "cross_name_similarity_requires_validated_diff_edge": True,
            "merge_policy_is_transparent_then_first_parent": True,
            "tms_counts_distinct_statement_spans_per_commit": True,
            "custom_partial_clone_safe_rename_walker_used": True,
            "git_follow_and_diffcore_rename_not_used_in_production": True,
            "authoritative_entity_map_validated_against_git_blob": bool(args.entity_map),
            "repository_object_store_exclusive_lease_held": True,
            "checkpoint_transactions_bind_rows_evidence_code_and_inputs": True,
            "checkpoint_transaction_content_hashes_verified": True,
        },
        "complete": final_ids == selected_ids,
    }
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, manifest_path)
    print(canonical_json({
        "rows": len(records), "unique_requests": unique_requests,
        "unique_observation_files": unique_observations,
        "unique_repository_paths": unique_paths, "resumed_rows": len(completed),
        "output": str(output), "parquet": str(parquet_path), "manifest": str(manifest_path),
    }))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repository_lock_timeout_seconds < 0:
        raise SystemExit("repository lock timeout cannot be negative")
    # A dry run only projects Parquet metadata/cardinality and never reads Git.
    if args.dry_run:
        return run(args)
    with acquire_repository_access(
        "exclusive", args.repository_access_lock,
        timeout_seconds=args.repository_lock_timeout_seconds,
    ) as repository_lease:
        args.repository_access_lock_inherited = repository_lease.inherited
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
