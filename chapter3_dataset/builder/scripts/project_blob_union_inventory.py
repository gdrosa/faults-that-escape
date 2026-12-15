#!/usr/bin/env python3
"""Build a disk-backed, cross-side union of exact-revision source blobs.

The project metrics need complete source coverage at every requested Git
revision.  Enumerating every complete tree independently repeats unchanged
subtrees thousands of times in long-lived repositories.  This stage instead
uses Git's Merkle structure: it resolves the faulty and fixed revision roots,
stores the roots in SQLite, and parses each distinct reachable tree object at
most once.  Recursive SQLite queries then derive the exact language-source
blob union without retaining a population-sized Python set.

Inventory is read-only with respect to repositories and holds the shared
repository lock.  ``--fetch-missing`` upgrades that lease to exclusive and
materializes missing promised blobs in bounded, repository-local OID batches.
The output databases are resumable and are shared by both repair sides.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pandas as pd

from custom_static_metrics import EXPERIMENT, canonical_language, clean, sha256_file
from project_source_coverage import (
    fetch_oid_batch,
    object_store_stats,
    promisor_remote,
    request_paths,
    validate_partition_contract,
)
from project_source_index import (
    SOURCE_SUFFIXES,
    git_command,
    git_object_directory,
    locally_available_tree_blobs,
    load_repository_status,
    repository_path_for,
    revision_for_row,
    canonical_terminal_status,
    validate_canonical_project_requests,
    sha256_bytes,
)
from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    acquire_repository_access,
    hold_project_pipeline_guards,
)


SCRIPT = Path(__file__).resolve()
PROJECT_ENGINE = SCRIPT.with_name("project_source_index.py")
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
DEFAULT_REPOSITORY_STATUS = (
    EXPERIMENT / "data/interim/repository_materialization_status.parquet"
)
DEFAULT_OUTPUT = EXPERIMENT / "data/production/project_blob_union"
SCHEMA_VERSION = "1.0.0"
OID_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def git_prefix(repo_path: Path) -> list[str]:
    return (
        ["git", "--git-dir", str(repo_path)]
        if (repo_path / "HEAD").is_file() and not (repo_path / ".git").is_dir()
        else ["git", "-C", str(repo_path)]
    )


def git_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.update({
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_NO_LAZY_FETCH": "1",
    })
    return environment


def object_format(repo_path: Path) -> tuple[str, int]:
    result = git_command(
        repo_path, ["rev-parse", "--show-object-format"],
        allow_promisor_fetch=False, timeout=30,
    )
    value = result.stdout.decode("ascii", errors="replace").strip().lower()
    if result.returncode != 0 or value not in {"sha1", "sha256"}:
        raise RuntimeError(f"cannot determine Git object format for {repo_path}: {value}")
    return value, 20 if value == "sha1" else 32


def object_oid(object_type: str, content: bytes, hexadecimal_length: int) -> str:
    framed = f"{object_type} {len(content)}\0".encode("ascii") + content
    if hexadecimal_length == 40:
        return hashlib.sha1(framed).hexdigest()  # Git SHA-1 object format.
    if hexadecimal_length == 64:
        return hashlib.sha256(framed).hexdigest()
    raise ValueError(f"unsupported Git object ID length: {hexadecimal_length}")


def batch_check_expressions(
    repo_path: Path, expressions: Sequence[str],
) -> list[tuple[str, str, int] | None]:
    """Resolve revision expressions through one non-fetching Git process."""
    if not expressions:
        return []
    for expression in expressions:
        if not expression or any(character in expression for character in "\x00\n\r"):
            raise ValueError("Git revision expression contains a record separator")
    process = subprocess.Popen(
        [
            *git_prefix(repo_path), "cat-file",
            "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=git_environment(),
    )
    assert process.stdin is not None and process.stdout is not None
    output: list[tuple[str, str, int] | None] = []
    try:
        process.stdin.write("".join(value + "\n" for value in expressions).encode("utf-8"))
        process.stdin.close()
        for _ in expressions:
            line = process.stdout.readline().decode("utf-8", errors="replace").strip()
            fields = line.split()
            if len(fields) == 3 and OID_RE.fullmatch(fields[0].lower()):
                output.append((fields[0].lower(), fields[1], int(fields[2])))
            else:
                output.append(None)
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait(timeout=300)
        if return_code != 0:
            raise RuntimeError(f"git cat-file --batch-check failed: {stderr[-2000:]}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    return output


def batch_object_contents(
    repo_path: Path, object_ids: Sequence[str], expected_type: str,
) -> Iterator[tuple[str, bytes]]:
    """Yield locally materialized objects without triggering promisor fetch."""
    if not object_ids:
        return
    process = subprocess.Popen(
        [*git_prefix(repo_path), "cat-file", "--batch"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=git_environment(),
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.write("".join(value + "\n" for value in object_ids).encode("ascii"))
        process.stdin.close()
        for requested in object_ids:
            header = process.stdout.readline().decode("ascii", errors="replace").strip()
            fields = header.split()
            if len(fields) != 3:
                raise RuntimeError(f"Git object unavailable: {requested}: {header}")
            observed, object_type, raw_size = fields
            if observed.lower() != requested.lower() or object_type != expected_type:
                raise RuntimeError(
                    f"unexpected Git object for {requested}: {header}; expected {expected_type}"
                )
            size = int(raw_size)
            content = process.stdout.read(size)
            terminator = process.stdout.read(1)
            if len(content) != size or terminator != b"\n":
                raise RuntimeError(f"truncated Git object stream for {requested}")
            yield requested.lower(), content
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait(timeout=300)
        if return_code != 0:
            raise RuntimeError(f"git cat-file --batch failed: {stderr[-2000:]}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def resolve_revision_roots(
    repo_path: Path, requested_revisions: Sequence[str], hexadecimal_length: int,
) -> dict[str, tuple[str, str, str]]:
    """Map requested expressions to exact commit and root-tree OIDs in two batches."""
    requested = sorted(set(requested_revisions))
    checked = batch_check_expressions(
        repo_path, [f"{revision}^{{commit}}" for revision in requested],
    )
    resolved: dict[str, tuple[str, str, str]] = {}
    commit_oids: list[str] = []
    request_by_commit: dict[str, list[str]] = defaultdict(list)
    for revision, item in zip(requested, checked, strict=True):
        if item is None or item[1] != "commit":
            resolved[revision] = ("", "", "revision_unresolved")
            continue
        commit_oid = item[0]
        commit_oids.append(commit_oid)
        request_by_commit[commit_oid].append(revision)
    trees: dict[str, str] = {}
    for commit_oid, content in batch_object_contents(
        repo_path, sorted(set(commit_oids)), "commit",
    ):
        if object_oid("commit", content, hexadecimal_length) != commit_oid:
            raise RuntimeError(f"commit object identity mismatch: {commit_oid}")
        first_line = content.partition(b"\n")[0]
        tree_oid = first_line[5:].decode("ascii", errors="replace") if first_line.startswith(b"tree ") else ""
        if not OID_RE.fullmatch(tree_oid):
            raise RuntimeError(f"commit has invalid root tree: {commit_oid}")
        trees[commit_oid] = tree_oid.lower()
    for commit_oid, revisions in request_by_commit.items():
        tree_oid = trees.get(commit_oid, "")
        for revision in revisions:
            resolved[revision] = (
                commit_oid, tree_oid,
                "ok" if tree_oid else "root_tree_unavailable",
            )
    return resolved


def parse_tree(content: bytes, raw_oid_size: int) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    position = 0
    while position < len(content):
        separator = content.find(b" ", position)
        terminator = content.find(b"\0", separator + 1)
        if separator < 0 or terminator < 0:
            raise ValueError("malformed Git tree record")
        mode_raw = content[position:separator]
        name = content[separator + 1:terminator]
        oid_start = terminator + 1
        oid_end = oid_start + raw_oid_size
        if oid_end > len(content) or not name:
            raise ValueError("truncated Git tree record")
        mode = mode_raw.decode("ascii", errors="strict")
        child_oid = content[oid_start:oid_end].hex()
        if mode in {"40000", "040000"}:
            object_type = "tree"
        elif mode == "160000":
            object_type = "commit"
        else:
            object_type = "blob"
        try:
            name_text = name.decode("utf-8", errors="strict")
            valid_utf8 = 1
        except UnicodeDecodeError:
            name_text = name.decode("utf-8", errors="replace")
            valid_utf8 = 0
        suffix = PurePosixPath(name_text).suffix.lower() if object_type == "blob" else ""
        entries.append({
            "mode": mode, "name": name, "name_text": name_text,
            "valid_utf8": valid_utf8, "object_type": object_type,
            "child_oid": child_oid, "suffix": suffix,
        })
        position = oid_end
    return entries


def initialize_database(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=FULL;
        PRAGMA temp_store=FILE;
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS request_revisions (
            source_side TEXT NOT NULL,
            language TEXT NOT NULL,
            requested_revision TEXT NOT NULL,
            resolved_revision TEXT NOT NULL,
            root_tree_oid TEXT NOT NULL,
            resolution_status TEXT NOT NULL,
            PRIMARY KEY (source_side, language, requested_revision)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS tree_nodes (
            tree_oid TEXT PRIMARY KEY,
            state TEXT NOT NULL,
            entry_count INTEGER,
            error TEXT NOT NULL DEFAULT ''
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS tree_edges (
            parent_tree_oid TEXT NOT NULL,
            entry_name BLOB NOT NULL,
            entry_name_text TEXT NOT NULL,
            path_component_valid_utf8 INTEGER NOT NULL,
            suffix TEXT NOT NULL,
            mode TEXT NOT NULL,
            object_type TEXT NOT NULL,
            child_oid TEXT NOT NULL,
            PRIMARY KEY (parent_tree_oid, entry_name)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS tree_edges_child
            ON tree_edges(child_oid, object_type);
        CREATE INDEX IF NOT EXISTS tree_edges_parent_text
            ON tree_edges(parent_tree_oid, entry_name_text);
        CREATE TABLE IF NOT EXISTS allowed_suffixes (
            language TEXT NOT NULL,
            suffix TEXT NOT NULL,
            PRIMARY KEY (language, suffix)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS required_source_blobs (
            language TEXT NOT NULL,
            blob_oid TEXT NOT NULL,
            available INTEGER NOT NULL DEFAULT 0,
            size_bytes INTEGER,
            PRIMARY KEY (language, blob_oid)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS tree_language_summary (
            tree_oid TEXT NOT NULL,
            language TEXT NOT NULL,
            source_path_count INTEGER NOT NULL,
            PRIMARY KEY (tree_oid, language)
        ) WITHOUT ROWID;
    """)


def traverse_unique_trees(
    connection: sqlite3.Connection, repo_path: Path, hexadecimal_length: int,
    *, batch_size: int,
) -> dict[str, int]:
    raw_oid_size = hexadecimal_length // 2
    parsed_now = reused = failures = 0
    # A prior interrupted/failed attempt is retryable. Parsed immutable tree
    # objects remain valid and are never reparsed.
    connection.execute("UPDATE tree_nodes SET state='pending' WHERE state='error'")
    connection.commit()
    while True:
        pending = [
            str(row[0]) for row in connection.execute(
                "SELECT tree_oid FROM tree_nodes WHERE state='pending' "
                "ORDER BY tree_oid LIMIT ?", (batch_size,),
            )
        ]
        if not pending:
            break
        try:
            returned = dict(batch_object_contents(repo_path, pending, "tree"))
        except Exception as exc:
            connection.executemany(
                "UPDATE tree_nodes SET state='error', error=? WHERE tree_oid=?",
                [(f"{type(exc).__name__}:{str(exc)[:2000]}", oid) for oid in pending],
            )
            connection.commit()
            failures += len(pending)
            break
        connection.execute("BEGIN")
        try:
            for tree_oid in pending:
                content = returned[tree_oid]
                if object_oid("tree", content, hexadecimal_length) != tree_oid:
                    raise RuntimeError(f"tree object identity mismatch: {tree_oid}")
                entries = parse_tree(content, raw_oid_size)
                connection.executemany(
                    "INSERT OR REPLACE INTO tree_edges VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [(
                        tree_oid, item["name"], item["name_text"], item["valid_utf8"],
                        item["suffix"], item["mode"], item["object_type"],
                        item["child_oid"],
                    ) for item in entries],
                )
                child_trees = [
                    item["child_oid"] for item in entries
                    if item["object_type"] == "tree"
                ]
                connection.executemany(
                    "INSERT OR IGNORE INTO tree_nodes(tree_oid, state) VALUES (?, 'pending')",
                    ((oid,) for oid in child_trees),
                )
                connection.execute(
                    "UPDATE tree_nodes SET state='parsed', entry_count=?, error='' "
                    "WHERE tree_oid=?", (len(entries), tree_oid),
                )
                parsed_now += 1
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    reused = int(connection.execute(
        "SELECT COUNT(*) FROM tree_nodes WHERE state='parsed'",
    ).fetchone()[0]) - parsed_now
    return {
        "tree_objects_parsed_now": parsed_now,
        "tree_objects_reused": max(0, reused),
        "tree_object_failures": failures,
    }


def rebuild_required_blob_union(connection: sqlite3.Connection) -> dict[str, int]:
    connection.execute("DELETE FROM required_source_blobs")
    connection.execute("DELETE FROM allowed_suffixes")
    languages = sorted({
        str(row[0]) for row in connection.execute(
            "SELECT DISTINCT language FROM request_revisions WHERE resolution_status='ok'"
        )
    })
    connection.executemany(
        "INSERT INTO allowed_suffixes VALUES (?, ?)",
        (
            (language, suffix)
            for language in languages
            for suffix in sorted(SOURCE_SUFFIXES[language])
        ),
    )
    # UNION (not UNION ALL) makes the recursive work table a disk-backed set of
    # (language, tree OID), so an unchanged subtree is expanded only once for
    # each language even if thousands of revision roots reach it.
    connection.execute("""
        INSERT INTO required_source_blobs(language, blob_oid)
        WITH RECURSIVE reachable(language, tree_oid) AS (
            SELECT language, root_tree_oid
            FROM request_revisions
            WHERE resolution_status='ok'
            UNION
            SELECT reachable.language, edge.child_oid
            FROM reachable
            JOIN tree_edges AS edge ON edge.parent_tree_oid=reachable.tree_oid
            WHERE edge.object_type='tree'
        )
        SELECT DISTINCT reachable.language, edge.child_oid
        FROM reachable
        JOIN tree_edges AS edge ON edge.parent_tree_oid=reachable.tree_oid
        JOIN allowed_suffixes AS suffix
          ON suffix.language=reachable.language AND suffix.suffix=edge.suffix
        WHERE edge.object_type='blob'
    """)
    connection.commit()
    return {
        language: int(count) for language, count in connection.execute(
            "SELECT language, COUNT(*) FROM required_source_blobs GROUP BY language"
        )
    }


def refresh_tree_language_summaries(connection: sqlite3.Connection) -> dict[str, int]:
    """Memoize exact source-path counts bottom-up over the immutable tree DAG."""
    languages = [
        str(row[0]) for row in connection.execute(
            "SELECT DISTINCT language FROM request_revisions WHERE resolution_status='ok' "
            "ORDER BY language"
        )
    ]
    inserted = rounds = 0
    while True:
        rounds += 1
        before = connection.total_changes
        connection.execute("""
            INSERT OR IGNORE INTO tree_language_summary(
                tree_oid, language, source_path_count
            )
            SELECT node.tree_oid, language.language,
                   COALESCE(SUM(
                       CASE
                         WHEN edge.object_type='blob' AND suffix.suffix IS NOT NULL THEN 1
                         WHEN edge.object_type='tree' THEN child.source_path_count
                         ELSE 0
                       END
                   ), 0)
            FROM tree_nodes AS node
            CROSS JOIN (SELECT DISTINCT language FROM request_revisions
                        WHERE resolution_status='ok') AS language
            LEFT JOIN tree_edges AS edge ON edge.parent_tree_oid=node.tree_oid
            LEFT JOIN allowed_suffixes AS suffix
              ON suffix.language=language.language AND suffix.suffix=edge.suffix
            LEFT JOIN tree_language_summary AS child
              ON child.tree_oid=edge.child_oid
             AND child.language=language.language
             AND edge.object_type='tree'
            WHERE node.state='parsed'
              AND NOT EXISTS (
                  SELECT 1 FROM tree_language_summary AS present
                  WHERE present.tree_oid=node.tree_oid
                    AND present.language=language.language
              )
            GROUP BY node.tree_oid, language.language
            HAVING COALESCE(SUM(
                CASE WHEN edge.object_type='tree' AND child.tree_oid IS NULL
                     THEN 1 ELSE 0 END
            ), 0)=0
        """)
        changed = connection.total_changes - before
        connection.commit()
        inserted += changed
        if changed == 0:
            break
        if rounds > 4096:
            raise RuntimeError("tree summary fixed point exceeded 4096 rounds")
    missing = int(connection.execute("""
        WITH RECURSIVE reachable(language, tree_oid) AS (
            SELECT language, root_tree_oid FROM request_revisions
            WHERE resolution_status='ok'
            UNION
            SELECT reachable.language, edge.child_oid
            FROM reachable
            JOIN tree_edges AS edge ON edge.parent_tree_oid=reachable.tree_oid
            WHERE edge.object_type='tree'
        )
        SELECT COUNT(*) FROM reachable
        LEFT JOIN tree_language_summary AS summary
          ON summary.tree_oid=reachable.tree_oid
         AND summary.language=reachable.language
        WHERE summary.tree_oid IS NULL
    """).fetchone()[0])
    return {
        "summary_languages": len(languages),
        "tree_language_summaries_inserted_now": inserted,
        "tree_summary_fixed_point_rounds": rounds,
        "missing_reachable_tree_language_summaries": missing,
    }


def chunks_from_query(
    connection: sqlite3.Connection, query: str, parameters: Sequence[Any], size: int,
) -> Iterator[list[str]]:
    cursor = connection.execute(query, tuple(parameters))
    while True:
        rows = cursor.fetchmany(size)
        if not rows:
            break
        yield [str(row[0]) for row in rows]


def batch_object_sizes(repo_path: Path, object_ids: Sequence[str]) -> dict[str, int]:
    values = batch_check_expressions(repo_path, list(object_ids))
    result: dict[str, int] = {}
    for requested, value in zip(object_ids, values, strict=True):
        if value is not None and value[1] == "blob" and value[0] == requested:
            result[requested] = int(value[2])
    return result


def refresh_availability(
    connection: sqlite3.Connection, repo_path: Path, *, batch_size: int,
) -> dict[str, Any]:
    connection.execute("UPDATE required_source_blobs SET available=0, size_bytes=NULL")
    requested = available = source_bytes = 0
    availability_methods: Counter[str] = Counter()
    query = "SELECT DISTINCT blob_oid FROM required_source_blobs ORDER BY blob_oid"
    for object_ids in chunks_from_query(connection, query, (), batch_size):
        requested += len(object_ids)
        present, diagnostics = locally_available_tree_blobs(
            repo_path, [{"blob_sha": oid} for oid in object_ids],
        )
        availability_methods[str(diagnostics.get("method", "unknown"))] += 1
        sizes = batch_object_sizes(repo_path, sorted(present))
        available += len(sizes)
        source_bytes += sum(sizes.values())
        connection.executemany(
            "UPDATE required_source_blobs SET available=1, size_bytes=? WHERE blob_oid=?",
            ((size, oid) for oid, size in sizes.items()),
        )
        connection.commit()
    missing = requested - available
    return {
        "unique_required_blob_oids": requested,
        "available_blob_oids": available,
        "missing_blob_oids": missing,
        "available_uncompressed_source_bytes": source_bytes,
        "complete_uncompressed_source_bytes": source_bytes if missing == 0 else None,
        "availability_chunk_count": sum(availability_methods.values()),
        "availability_method_counts": dict(sorted(availability_methods.items())),
    }


def fetch_missing_from_database(
    connection: sqlite3.Connection, repo_slug: str, repo_path: Path,
    *, batch_size: int, timeout: int,
) -> dict[str, Any]:
    before = object_store_stats(repo_path)
    remote = promisor_remote(repo_path)
    records: list[dict[str, Any]] = []
    if not remote:
        missing_count = int(connection.execute(
            "SELECT COUNT(DISTINCT blob_oid) FROM required_source_blobs WHERE available=0"
        ).fetchone()[0])
        if missing_count:
            records.append({
                "exit_code": None, "requested_oid_count": missing_count,
                "wall_seconds": 0.0, "stderr_tail": "no_configured_remote",
            })
    else:
        query = (
            "SELECT DISTINCT blob_oid FROM required_source_blobs "
            "WHERE available=0 ORDER BY blob_oid"
        )
        for object_ids in chunks_from_query(connection, query, (), batch_size):
            record = fetch_oid_batch(repo_path, remote, object_ids, timeout)
            records.append(record)
            if record.get("exit_code") != 0:
                break
    after = object_store_stats(repo_path)
    return {
        "repo_slug": repo_slug,
        "promisor_remote": remote,
        "fetch_batch_count": len(records),
        "requested_oid_count": sum(int(item["requested_oid_count"]) for item in records),
        "failed_fetch_batch_count": sum(item.get("exit_code") != 0 for item in records),
        "fetch_wall_seconds": sum(float(item.get("wall_seconds", 0.0)) for item in records),
        "object_store_bytes_before": before["object_store_bytes"],
        "object_store_bytes_after": after["object_store_bytes"],
        "object_store_byte_delta": after["object_store_bytes"] - before["object_store_bytes"],
        "batches": records,
    }


def reachable_proof(connection: sqlite3.Connection) -> dict[str, int]:
    row = connection.execute("""
        WITH RECURSIVE reachable(tree_oid) AS (
            SELECT root_tree_oid FROM request_revisions WHERE resolution_status='ok'
            UNION
            SELECT edge.child_oid
            FROM reachable
            JOIN tree_edges AS edge ON edge.parent_tree_oid=reachable.tree_oid
            WHERE edge.object_type='tree'
        )
        SELECT
            COUNT(*),
            SUM(CASE WHEN node.state!='parsed' OR node.state IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN edge.path_component_valid_utf8=0 THEN 1 ELSE 0 END)
        FROM reachable
        LEFT JOIN tree_nodes AS node ON node.tree_oid=reachable.tree_oid
        LEFT JOIN tree_edges AS edge ON edge.parent_tree_oid=reachable.tree_oid
    """).fetchone()
    # The first count is edge-expanded; use a separate exact node cardinality.
    nodes = int(connection.execute("""
        WITH RECURSIVE reachable(tree_oid) AS (
            SELECT root_tree_oid FROM request_revisions WHERE resolution_status='ok'
            UNION
            SELECT edge.child_oid FROM reachable
            JOIN tree_edges AS edge ON edge.parent_tree_oid=reachable.tree_oid
            WHERE edge.object_type='tree'
        ) SELECT COUNT(*) FROM reachable
    """).fetchone()[0])
    incomplete = int(connection.execute("""
        WITH RECURSIVE reachable(tree_oid) AS (
            SELECT root_tree_oid FROM request_revisions WHERE resolution_status='ok'
            UNION
            SELECT edge.child_oid FROM reachable
            JOIN tree_edges AS edge ON edge.parent_tree_oid=reachable.tree_oid
            WHERE edge.object_type='tree'
        ) SELECT COUNT(*) FROM reachable
        LEFT JOIN tree_nodes AS node ON node.tree_oid=reachable.tree_oid
        WHERE node.state IS NULL OR node.state!='parsed'
    """).fetchone()[0])
    invalid = int(row[2] or 0)
    return {
        "reachable_unique_tree_objects": nodes,
        "incomplete_reachable_tree_objects": incomplete,
        "non_utf8_reachable_tree_edge_occurrences": invalid,
    }


def database_digest(
    connection: sqlite3.Connection, table: str, columns: str, order_by: str,
) -> str:
    digest = hashlib.sha256()
    for row in connection.execute(
        f"SELECT {columns} FROM {table} ORDER BY {order_by}"
    ):
        digest.update(json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_repository_inventory(job: Mapping[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    repo_slug = str(job["repo_slug"])
    repo_path = Path(str(job["repo_cache_path"]))
    output_dir = Path(str(job["output_dir"]))
    fetch_missing = bool(job.get("fetch_missing"))
    tree_batch_size = int(job.get("tree_batch_size", 512))
    availability_batch_size = int(job.get("availability_batch_size", 8192))
    _, raw_oid_size = object_format(repo_path)
    hexadecimal_length = raw_oid_size * 2
    slug_hash = sha256_bytes(repo_slug.encode("utf-8"))[:20]
    database_path = output_dir / "repositories" / slug_hash / "blob-union.sqlite"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=120)
    try:
        initialize_database(connection)
        previous_parsed = int(connection.execute(
            "SELECT COUNT(*) FROM tree_nodes WHERE state='parsed'"
        ).fetchone()[0])
        revisions_by_language_side: Mapping[str, Mapping[str, Sequence[str]]] = job["revisions"]
        all_requested = sorted({
            revision
            for sides in revisions_by_language_side.values()
            for revisions in sides.values()
            for revision in revisions
        })
        roots = resolve_revision_roots(repo_path, all_requested, hexadecimal_length)
        connection.execute("DELETE FROM request_revisions")
        request_rows = []
        for language, sides in sorted(revisions_by_language_side.items()):
            for source_side, revisions in sorted(sides.items()):
                for requested_revision in sorted(set(revisions)):
                    resolved, root_tree, status = roots[requested_revision]
                    request_rows.append((
                        source_side, language, requested_revision,
                        resolved, root_tree, status,
                    ))
        connection.executemany(
            "INSERT INTO request_revisions VALUES (?, ?, ?, ?, ?, ?)", request_rows,
        )
        connection.executemany(
            "INSERT INTO tree_nodes(tree_oid, state) VALUES (?, 'pending') "
            "ON CONFLICT(tree_oid) DO UPDATE SET state=CASE "
            "WHEN tree_nodes.state='parsed' THEN 'parsed' ELSE 'pending' END",
            ((row[4],) for row in request_rows if row[5] == "ok"),
        )
        connection.commit()
        traversal = traverse_unique_trees(
            connection, repo_path, hexadecimal_length, batch_size=tree_batch_size,
        )
        counts_by_language = rebuild_required_blob_union(connection)
        summaries = refresh_tree_language_summaries(connection)
        initial_availability = refresh_availability(
            connection, repo_path, batch_size=availability_batch_size,
        )
        fetch = None
        if fetch_missing and initial_availability["missing_blob_oids"]:
            fetch = fetch_missing_from_database(
                connection, repo_slug, repo_path,
                batch_size=int(job["fetch_batch_size"]),
                timeout=int(job["fetch_timeout_seconds"]),
            )
            final_availability = refresh_availability(
                connection, repo_path, batch_size=availability_batch_size,
            )
        else:
            final_availability = dict(initial_availability)
        reachability = reachable_proof(connection)
        resolution_counts = {
            str(status): int(count) for status, count in connection.execute(
                "SELECT resolution_status, COUNT(*) FROM request_revisions "
                "GROUP BY resolution_status"
            )
        }
        request_digest = database_digest(
            connection, "request_revisions",
            "source_side, language, requested_revision, resolved_revision, root_tree_oid, resolution_status",
            "source_side, language, requested_revision",
        )
        blob_digest = database_digest(
            connection, "required_source_blobs",
            "language, blob_oid, available, COALESCE(size_bytes, -1)",
            "language, blob_oid",
        )
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "repo_slug": repo_slug,
            "repo_cache_path": str(repo_path),
            "git_oid_hexadecimal_length": hexadecimal_length,
            "request_digest": request_digest,
            "required_blob_digest": blob_digest,
            "complete": (
                set(resolution_counts) <= {"ok"}
                and reachability["incomplete_reachable_tree_objects"] == 0
                and reachability["non_utf8_reachable_tree_edge_occurrences"] == 0
                and summaries["missing_reachable_tree_language_summaries"] == 0
                and final_availability["missing_blob_oids"] == 0
            ),
        }
        connection.execute("DELETE FROM metadata")
        connection.executemany(
            "INSERT INTO metadata VALUES (?, ?)",
            ((key, json.dumps(value, sort_keys=True)) for key, value in metadata.items()),
        )
        connection.commit()
        quick_check = connection.execute("PRAGMA quick_check").fetchone()
        if quick_check != ("ok",):
            raise RuntimeError(f"SQLite quick_check failed for {repo_slug}: {quick_check}")
    finally:
        connection.close()
    return {
        "repo_slug": repo_slug,
        "repo_cache_path": str(repo_path),
        "complete": metadata["complete"],
        "request_revision_count": len(request_rows),
        "distinct_requested_revision_expression_count": len(all_requested),
        "distinct_resolved_revision_count": len({row[3] for row in request_rows if row[5] == "ok"}),
        "resolution_status_counts": resolution_counts,
        "languages": sorted(revisions_by_language_side),
        "required_blob_counts_by_language": counts_by_language,
        "previously_parsed_tree_object_count": previous_parsed,
        **traversal,
        **summaries,
        **reachability,
        "initial_availability": initial_availability,
        "final_availability": final_availability,
        "fetch": fetch,
        "request_digest": request_digest,
        "required_blob_digest": blob_digest,
        "database": {
            "path": str(database_path),
            "sha256": sha256_file(database_path),
            "bytes": database_path.stat().st_size,
        },
        "wall_seconds": time.monotonic() - started,
    }


def population_arguments(parser: argparse.ArgumentParser, source_side: str) -> None:
    parser.add_argument(f"--{source_side}-request-dir", type=Path)
    parser.add_argument(f"--{source_side}-canonical-project-requests", type=Path)
    parser.add_argument(f"--{source_side}-partition-manifest", type=Path)


def load_populations(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[
    dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any],
]:
    repositories = load_repository_status(args.repository_status.resolve())
    jobs: dict[str, dict[str, Any]] = {}
    inputs: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    supplied_sides: list[str] = []
    for source_side in ("faulty", "fixed"):
        request_dir = getattr(args, f"{source_side}_request_dir")
        canonical = getattr(args, f"{source_side}_canonical_project_requests")
        partition = getattr(args, f"{source_side}_partition_manifest")
        supplied = [value is not None for value in (request_dir, canonical, partition)]
        if any(supplied) and not all(supplied):
            parser.error(f"{source_side} population requires request dir, canonical table, and partition manifest")
        if not all(supplied):
            continue
        supplied_sides.append(source_side)
        request_dir = request_dir.resolve()
        canonical = canonical.resolve()
        partition = partition.resolve()
        validation = validate_partition_contract(
            canonical_requests=canonical, partition_manifest=partition,
            request_dir=request_dir, source_side=source_side,
        )
        if not validation["valid"]:
            parser.error(
                f"{source_side} partition validation failed: "
                + "; ".join(validation["errors"][:10])
            )
        paths = request_paths(request_dir)
        input_rows = unavailable = terminal = 0
        terminal_statuses: Counter[str] = Counter()
        unavailable_sample: list[dict[str, str]] = []
        for path in paths:
            frame = pd.read_parquet(path).fillna("")
            input_rows += len(frame)
            records = frame.to_dict(orient="records")
            if args.full_pass:
                binding_errors = validate_canonical_project_requests(
                    records, source_side=source_side,
                )
                if binding_errors:
                    parser.error(
                        f"{source_side} canonical project binding validation failed: "
                        + json.dumps(binding_errors[:10], sort_keys=True)
                    )
            for row in records:
                terminal_status = canonical_terminal_status(row)
                if terminal_status is not None:
                    terminal += 1
                    terminal_statuses[terminal_status] += 1
                    continue
                language = canonical_language(row.get("language"), clean(row.get("path")))
                repo_slug = clean(row.get("repo_slug")).lower()
                revision = revision_for_row(row, source_side)
                repo_path = repository_path_for(row, repositories)
                if not language or not repo_slug or not revision or repo_path is None:
                    unavailable += 1
                    if len(unavailable_sample) < 20:
                        unavailable_sample.append({
                            "row_id": clean(row.get("row_id")),
                            "repo_slug": repo_slug, "revision": revision,
                            "language": language or "",
                        })
                    continue
                job = jobs.setdefault(repo_slug, {
                    "repo_slug": repo_slug,
                    "repo_cache_path": str(repo_path),
                    "revisions": defaultdict(lambda: defaultdict(set)),
                })
                if job["repo_cache_path"] != str(repo_path):
                    parser.error(f"repository cache path conflict for {repo_slug}")
                job["revisions"][language][source_side].add(revision)
        summary[source_side] = {
            "input_rows": input_rows,
            "unavailable_prerequisite_rows": unavailable,
            "canonical_terminal_prerequisite_rows": terminal,
            "canonical_terminal_status_counts": dict(sorted(terminal_statuses.items())),
            "unavailable_sample": unavailable_sample,
            "partition_validation": validation,
            "request_shard_count": len(paths),
        }
        inputs.append({
            "source_side": source_side,
            "canonical_project_requests": {
                "path": str(canonical), "sha256": sha256_file(canonical),
            },
            "partition_manifest": {
                "path": str(partition), "sha256": sha256_file(partition),
            },
            "request_shards": [
                {"path": str(path), "sha256": sha256_file(path)} for path in paths
            ],
        })
    if not supplied_sides:
        parser.error("at least one complete faulty/fixed population triple is required")
    if args.full_pass and set(supplied_sides) != {"faulty", "fixed"}:
        parser.error("--full-pass requires both faulty and fixed populations")
    normalized_jobs: dict[str, dict[str, Any]] = {}
    for repo_slug, job in jobs.items():
        normalized_jobs[repo_slug] = {
            **job,
            "revisions": {
                language: {
                    side: sorted(revisions)
                    for side, revisions in sides.items()
                }
                for language, sides in job["revisions"].items()
            },
        }
    summary["supplied_sides"] = supplied_sides
    return normalized_jobs, inputs, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    population_arguments(parser, "faulty")
    population_arguments(parser, "fixed")
    parser.add_argument("--repository-status", type=Path, default=DEFAULT_REPOSITORY_STATUS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--faulty-coverage-manifest", type=Path)
    parser.add_argument("--fixed-coverage-manifest", type=Path)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--tree-batch-size", type=int, default=512)
    parser.add_argument("--availability-batch-size", type=int, default=8192)
    parser.add_argument("--fetch-batch-size", type=int, default=256)
    parser.add_argument("--fetch-timeout-seconds", type=int, default=1200)
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument("--repo-slug", action="append", default=[])
    parser.add_argument("--max-repositories", type=int)
    parser.add_argument("--full-pass", action="store_true")
    parser.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    parser.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    args = parser.parse_args(argv)
    positive = [
        args.max_workers, args.tree_batch_size, args.availability_batch_size,
        args.fetch_batch_size, args.fetch_timeout_seconds,
    ]
    if min(positive) < 1:
        parser.error("worker, batch, and timeout values must be positive")
    if args.repository_lock_timeout_seconds < 0:
        parser.error("repository lock timeout cannot be negative")
    if (
        args.full_pass
        and args.repository_access_lock.resolve()
        != DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        parser.error("full blob-union pass requires the canonical repository lock")
    if args.max_repositories is not None and args.max_repositories < 1:
        parser.error("--max-repositories must be positive")
    if args.full_pass and (args.repo_slug or args.max_repositories is not None):
        parser.error("--full-pass cannot be combined with repository limits")
    if args.full_pass and (
        args.faulty_coverage_manifest is None or args.fixed_coverage_manifest is None
    ):
        parser.error(
            "--full-pass requires faulty and fixed side coverage-manifest paths"
        )
    if args.fetch_missing and not args.full_pass and args.max_repositories is None and not args.repo_slug:
        parser.error("bounded fetch requires a repository limit; population fetch requires --full-pass")

    jobs, inputs, population_summary = load_populations(args, parser)
    selected = sorted(jobs)
    wanted = {clean(value).lower() for value in args.repo_slug}
    if wanted:
        absent = sorted(wanted - set(selected))
        if absent:
            parser.error(f"requested repositories absent from populations: {absent}")
        selected = [value for value in selected if value in wanted]
    if args.max_repositories is not None:
        selected = selected[:args.max_repositories]
    output_dir = args.output_dir.resolve()
    common = {
        "output_dir": str(output_dir),
        "fetch_missing": args.fetch_missing,
        "tree_batch_size": args.tree_batch_size,
        "availability_batch_size": args.availability_batch_size,
        "fetch_batch_size": args.fetch_batch_size,
        "fetch_timeout_seconds": args.fetch_timeout_seconds,
    }
    started = time.monotonic()
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(args.max_workers, max(1, len(selected))),
    ) as pool:
        future_jobs = {
            pool.submit(build_repository_inventory, {**jobs[slug], **common}): slug
            for slug in selected
        }
        for future in concurrent.futures.as_completed(future_jobs):
            repo_slug = future_jobs[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({
                    "repo_slug": repo_slug,
                    "exception_type": type(exc).__name__,
                    "error": str(exc)[:4000],
                })
    results.sort(key=lambda item: item["repo_slug"])
    selected_all = len(selected) == len(jobs)
    unavailable = sum(
        int(population_summary[side]["unavailable_prerequisite_rows"])
        for side in population_summary["supplied_sides"]
    )
    complete = bool(
        args.full_pass and selected_all and not failures and unavailable == 0
        and all(item["complete"] for item in results)
    )
    manifest = {
        "schema_version": 1,
        "engine": "project_blob_union_inventory",
        "blob_union_schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": complete,
        "candidate_run": not args.full_pass or not selected_all,
        "full_pass": bool(args.full_pass),
        "fetch_missing_requested": bool(args.fetch_missing),
        "population_sides": population_summary["supplied_sides"],
        "population_summary": population_summary,
        "repository_count": len(results),
        "expected_repository_count": len(jobs),
        "repository_failure_count": len(failures),
        "repository_failures": failures,
        "request_revision_count": sum(item["request_revision_count"] for item in results),
        "distinct_resolved_revision_count_sum_per_repository": sum(
            item["distinct_resolved_revision_count"] for item in results
        ),
        "reachable_unique_tree_object_count_sum_per_repository": sum(
            item["reachable_unique_tree_objects"] for item in results
        ),
        "unique_required_blob_oid_count_sum_per_repository": sum(
            item["final_availability"]["unique_required_blob_oids"] for item in results
        ),
        "initial_missing_blob_oid_count_sum_per_repository": sum(
            item["initial_availability"]["missing_blob_oids"] for item in results
        ),
        "final_missing_blob_oid_count_sum_per_repository": sum(
            item["final_availability"]["missing_blob_oids"] for item in results
        ),
        "complete_uncompressed_source_bytes_sum": (
            sum(item["final_availability"]["complete_uncompressed_source_bytes"] for item in results)
            if results and all(
                item["final_availability"]["complete_uncompressed_source_bytes"] is not None
                for item in results
            ) else None
        ),
        "wall_seconds": time.monotonic() - started,
        "repository_access": {
            "lock_path": str(args.repository_access_lock.resolve()),
            "mode": "exclusive" if args.fetch_missing else "shared",
            "timeout_seconds": args.repository_lock_timeout_seconds,
        },
        "inputs": {
            "populations": inputs,
            "repository_status": {
                "path": str(args.repository_status.resolve()),
                "sha256": sha256_file(args.repository_status.resolve()),
            },
        },
        "repositories": results,
        "implementation": {str(SCRIPT): sha256_file(SCRIPT)},
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "invariants": {
            "both_repair_sides_unioned_before_full_pass": True,
            "git_merkle_tree_object_parsed_at_most_once_per_repository_database": True,
            "required_blob_union_is_disk_backed_recursive_sql": True,
            "repository_blob_fetches_are_bounded_and_oid_deduplicated": True,
            "complete_requires_all_roots_trees_and_source_blobs_local": True,
            "canonical_terminal_rows_require_no_git_objects": True,
            "missing_blob_bytes_are_unknown_until_materialization": True,
        },
    }
    atomic_json(args.manifest.resolve(), manifest)
    population_by_side = {
        item["source_side"]: item for item in inputs
    }
    for source_side in population_summary["supplied_sides"]:
        coverage_path = getattr(args, f"{source_side}_coverage_manifest")
        if coverage_path is None:
            continue
        population = population_by_side[source_side]
        side_summary = population_summary[source_side]
        coverage = {
            "schema_version": 2,
            "engine": "project_source_coverage",
            "coverage_backend": "cross_side_merkle_blob_union",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_side": source_side,
            "complete": complete,
            "source_coverage_complete": complete,
            "candidate_run": manifest["candidate_run"],
            "full_pass": bool(args.full_pass),
            "fetch_missing_requested": bool(args.fetch_missing),
            "input_rows": side_summary["input_rows"],
            "unavailable_prerequisite_rows": side_summary[
                "unavailable_prerequisite_rows"
            ],
            "canonical_terminal_prerequisite_rows": side_summary[
                "canonical_terminal_prerequisite_rows"
            ],
            "canonical_terminal_status_counts": side_summary[
                "canonical_terminal_status_counts"
            ],
            "final_missing_source_blob_path_occurrences": (
                0 if complete else None
            ),
            "final_incomplete_revision_groups": 0 if complete else None,
            "production_partition_validation": side_summary[
                "partition_validation"
            ],
            "repository_access": manifest["repository_access"],
            "inputs": {
                "request_shards": population["request_shards"],
                "repository_status": manifest["inputs"]["repository_status"],
                "blob_union_manifest": {
                    "path": str(args.manifest.resolve()),
                    "sha256": sha256_file(args.manifest.resolve()),
                },
            },
            "outputs": {},
            "implementation": {str(SCRIPT): sha256_file(SCRIPT)},
            "project_engine": {str(PROJECT_ENGINE): sha256_file(PROJECT_ENGINE)},
            "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
            "invariants": {
                "all_language_source_blobs_in_requested_revision_inventoried": True,
                "source_coverage_derived_from_exact_git_merkle_roots": True,
                "blob_union_binds_both_repair_sides": True,
                "exact_status_requires_100_percent_source_coverage": True,
            },
        }
        atomic_json(coverage_path.resolve(), coverage)
    print(json.dumps({
        "manifest": str(args.manifest.resolve()),
        "complete": complete,
        "repositories": len(results),
        "failures": len(failures),
        "unique_required_blob_oid_count_sum_per_repository": manifest[
            "unique_required_blob_oid_count_sum_per_repository"
        ],
        "initial_missing_blob_oid_count_sum_per_repository": manifest[
            "initial_missing_blob_oid_count_sum_per_repository"
        ],
        "wall_seconds": manifest["wall_seconds"],
    }, indent=2, sort_keys=True))
    return 0 if (complete if args.full_pass else not failures) else 1


if __name__ == "__main__":
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--fetch-missing", action="store_true")
    probe.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    probe.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    probe.add_argument("--full-pass", action="store_true")
    parsed, _ = probe.parse_known_args()
    with hold_project_pipeline_guards(parsed.full_pass):
        with acquire_repository_access(
            "exclusive" if parsed.fetch_missing else "shared",
            parsed.repository_access_lock,
            timeout_seconds=parsed.repository_lock_timeout_seconds,
        ):
            raise SystemExit(main())
