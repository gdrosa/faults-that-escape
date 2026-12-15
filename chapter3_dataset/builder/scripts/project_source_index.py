#!/usr/bin/env python3
"""Exact-revision, content-addressed cross-file source metric pass.

This pass fills source metrics that require a project symbol graph.  It assembles
each index from an exact Git tree, parses each immutable blob once, and performs
ordered language-aware resolution with explicit ambiguous/unresolved states.
It has no source downloader and defaults to disabling partial-clone lazy fetch.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import gzip
import hashlib
import io
import json
import os
import platform
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import yaml
from tree_sitter import Node

from custom_static_metrics import (
    EXPERIMENT,
    SEMANTICS_PATH,
    TS_CLASS_TYPES,
    TS_FUNCTION_TYPES,
    TS_IDENTIFIER_TYPES,
    TS_KEYWORDS,
    TS_LANGUAGES,
    TS_PARSERS,
    PythonByteMapper,
    canonical_language,
    canonical_name,
    clean,
    distribution_version,
    decode_source_bytes,
    extraction_request_id,
    iter_input,
    normalized_python_tokens,
    normalized_ts_tokens,
    py_walk_entity,
    requested_class_hint,
    sha256_file,
    simple_name,
    source_material_for_record,
    ts_ancestor,
    ts_class_name,
    ts_declaration_name,
    ts_descendants_entity,
    ts_direct_class_methods,
    ts_function_candidates,
    ts_leaf_nodes,
    ts_namespace_parts,
    ts_package_prefix,
    ts_parameter_names,
    ts_text,
    walk_ts,
)
from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    LOCK_FD_ENV,
    acquire_repository_access,
    hold_project_pipeline_guards,
)
from canonical_source_binding import (
    ELIGIBLE_STATUS as CANONICAL_PROJECT_ELIGIBLE,
    TERMINAL_INVALID_STATUS as CANONICAL_BINDING_INVALID,
    TERMINAL_NON_FILE_STATUS as CANONICAL_SOURCE_NOT_FULL_FILE,
    clean as binding_clean,
    validate_binding,
)


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[4]
CONTRACT_PATH = EXPERIMENT / "config/paper_metric_union.yaml"
PROJECT_SEMANTICS_PATH = EXPERIMENT / "config/project_index_semantics.yaml"
DEFAULT_REPOSITORY_STATUS = EXPERIMENT / "data/interim/repository_materialization_status.parquet"
DEFAULT_CACHE = EXPERIMENT / "cache/project_index"
DEFAULT_OUTPUT = EXPERIMENT / "data/interim/project_metric_shards"
ENGINE_VERSION = "2.0.0"
BLOB_FACT_CACHE_VERSION = "2.0.0"
TREE_CACHE_VERSION = "1.2.0"
TARGETED_QUERY_CACHE_VERSION = "2.0.0"
TEMPORAL_INDEX_SCHEMA_VERSION = "1.1.0"

PROJECT_METRICS = {
    "product_fan_in", "product_fan_out", "product_componentreuse",
    "class_countdeclmethodall", "class_countclassderived",
    "class_countclasscoupled", "class_maxinheritancetree",
}
CLASS_PROJECT_METRICS = PROJECT_METRICS - {
    "product_fan_in", "product_fan_out", "product_componentreuse",
}

SOURCE_SUFFIXES = {
    "python": {".py"},
    "java": {".java"},
    "c": {".c", ".h", ".inc"},
    "cpp": {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inc"},
}

BUILTIN_TYPES = {
    "void", "bool", "boolean", "byte", "char", "short", "int", "integer",
    "long", "float", "double", "str", "string", "bytes", "object", "any",
    "none", "nonetype", "list", "set", "dict", "tuple", "map", "collection",
    "iterable", "iterator", "optional", "union", "callable", "type", "self",
    "cls", "this", "super", "size_t", "ssize_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=4096)
def immutable_file_sha256(path_text: str, size: int, mtime_ns: int) -> str:
    """Hash an immutable proof artifact once per worker process.

    Temporal SQLite indexes are content-addressed and their hashes are checked
    against the production manifest before any request is processed.  Querying
    the same repository at thousands of revisions must not re-read the entire
    database merely to repeat that hash in row diagnostics.  Size and mtime are
    part of the cache key so an in-place replacement cannot reuse an earlier
    digest accidentally.
    """
    path = Path(path_text)
    current = path.stat()
    if current.st_size != size or current.st_mtime_ns != mtime_ns:
        raise RuntimeError(f"immutable artifact changed while hashing: {path}")
    return sha256_file(path)


def cached_immutable_file_sha256(path: Path) -> str:
    resolved = path.resolve()
    stat = resolved.stat()
    return immutable_file_sha256(str(resolved), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=None)
def blob_fact_cache_identity(language: str) -> str:
    """Bind immutable parse facts to code, contracts, and parser runtimes.

    A directory/version token alone is not sufficient provenance: a source
    edit or parser-package upgrade can otherwise make an old fact file look as
    if it was produced by the current extractor.  The identity is intentionally
    language-specific so an unrelated grammar upgrade does not invalidate
    Python facts (or vice versa).
    """
    custom_engine = Path(__file__).with_name("custom_static_metrics.py")
    runtime: dict[str, str] = {"python": sys.version}
    if language in {"c", "cpp", "java"}:
        runtime.update({
            "tree_sitter": distribution_version("tree-sitter"),
            f"tree_sitter_{language}": distribution_version(
                "tree-sitter-c" if language == "c" else f"tree-sitter-{language}"
            ),
        })
    payload = {
        "cache_version": BLOB_FACT_CACHE_VERSION,
        "language": language,
        "implementation": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(custom_engine): sha256_file(custom_engine),
        },
        "contracts": {
            str(CONTRACT_PATH): sha256_file(CONTRACT_PATH),
            str(SEMANTICS_PATH): sha256_file(SEMANTICS_PATH),
            str(PROJECT_SEMANTICS_PATH): sha256_file(PROJECT_SEMANTICS_PATH),
        },
        "runtime": runtime,
    }
    return sha256_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def token_hash(tokens: Sequence[str]) -> str:
    return sha256_bytes("\x1f".join(tokens).encode("utf-8", errors="surrogatepass"))


def atomic_gzip_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def read_gzip_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected object in {path}")
    return value


def atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise
    return sha256_file(path)


def git_command(
    repo_path: Path, arguments: Sequence[str], *, allow_promisor_fetch: bool,
    timeout: float = 300.0,
) -> subprocess.CompletedProcess[bytes]:
    environment = os.environ.copy()
    environment.update({"GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"})
    if not allow_promisor_fetch:
        environment["GIT_NO_LAZY_FETCH"] = "1"
    prefix = ["git", "--git-dir", str(repo_path)] if (repo_path / "HEAD").is_file() and not (repo_path / ".git").is_dir() else ["git", "-C", str(repo_path)]
    return subprocess.run(
        [*prefix, *arguments], env=environment, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=timeout, check=False,
    )


def resolve_revision(repo_path: Path, revision: str, allow_promisor_fetch: bool) -> tuple[str, str]:
    if not revision:
        return "", "revision_unresolved"
    result = git_command(
        repo_path, ["rev-parse", "--verify", f"{revision}^{{commit}}"],
        allow_promisor_fetch=allow_promisor_fetch,
    )
    value = result.stdout.decode("ascii", errors="replace").strip()
    if result.returncode != 0 or not re.fullmatch(
        r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", value,
    ):
        return "", "revision_unresolved"
    return value.lower(), "ok"


def tree_entries(
    repo_path: Path, revision: str, language: str, allow_promisor_fetch: bool,
) -> tuple[list[dict[str, str]], str]:
    result = git_command(
        repo_path, ["ls-tree", "-r", "-z", "--full-tree", revision, "--"],
        allow_promisor_fetch=allow_promisor_fetch, timeout=1200,
    )
    if result.returncode != 0:
        return [], "tree_unavailable"
    entries: list[dict[str, str]] = []
    allowed = SOURCE_SUFFIXES[language]
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        metadata, separator, raw_path = raw.partition(b"\t")
        fields = metadata.decode("ascii", errors="replace").split()
        if not separator or len(fields) != 3 or fields[1] != "blob":
            continue
        try:
            path = raw_path.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            # Replacement decoding can collapse distinct Git byte paths into
            # one apparent path. Exact project indexing therefore fails closed;
            # the cross-side Merkle inventory reports the offending edge count.
            return [], "tree_unavailable"
        if PurePosixPath(path).suffix.lower() not in allowed:
            continue
        entries.append({"path": path, "blob_sha": fields[2].lower(), "mode": fields[0]})
    entries.sort(key=lambda item: item["path"])
    return entries, "ok"


def read_blob(
    repo_path: Path, blob_sha: str, allow_promisor_fetch: bool,
) -> tuple[bytes, str]:
    result = git_command(
        repo_path, ["cat-file", "blob", blob_sha],
        allow_promisor_fetch=allow_promisor_fetch, timeout=1200,
    )
    if result.returncode != 0:
        error = result.stderr.decode("utf-8", errors="replace").lower()
        status = "missing_blob_prerequisite" if "missing" in error or "not a valid object" in error else "blob_unavailable"
        return b"", status
    return result.stdout, "ok"


def blob_cache_path(cache: Path, language: str, blob_sha: str) -> Path:
    return cache / "blob_facts" / BLOB_FACT_CACHE_VERSION / language / blob_sha[:2] / f"{blob_sha}.json.gz"


def tree_cache_path(cache: Path, repo_slug: str, revision: str, language: str) -> Path:
    slug_hash = sha256_bytes(repo_slug.lower().encode("utf-8"))[:20]
    return cache / "revision_trees" / slug_hash / language / f"{revision}.json.gz"


def query_cache_path(
    cache: Path, repo_slug: str, revision: str, language: str, query: str,
) -> Path:
    slug_hash = sha256_bytes(repo_slug.lower().encode("utf-8"))[:20]
    query_hash = sha256_bytes(query.encode("utf-8", errors="surrogatepass"))
    return (
        cache / "targeted_queries" / TARGETED_QUERY_CACHE_VERSION
        / slug_hash / language / revision / query_hash[:2] / f"{query_hash}.json.gz"
    )


def git_object_directory(repo_path: Path) -> Path:
    """Return the primary object directory without consulting the network."""
    if (repo_path / "objects").is_dir() and (repo_path / "HEAD").is_file():
        return repo_path / "objects"
    if (repo_path / ".git" / "objects").is_dir():
        return repo_path / ".git" / "objects"
    result = git_command(
        repo_path, ["rev-parse", "--git-path", "objects"],
        allow_promisor_fetch=False, timeout=30,
    )
    value = result.stdout.decode("utf-8", errors="replace").strip()
    path = Path(value)
    if not path.is_absolute():
        path = repo_path / path
    return path.resolve()


def git_object_directories(repo_path: Path) -> tuple[list[Path], list[str]]:
    """Return the primary and recursively configured alternate object stores.

    Direct pack-index membership must follow the same local object-store graph
    as Git. This function never invokes a network-capable command and records
    unreadable/missing alternate declarations instead of silently ignoring
    them.
    """

    primary = git_object_directory(repo_path)
    pending = [primary]
    environment_alternates = os.environ.get("GIT_ALTERNATE_OBJECT_DIRECTORIES", "")
    pending.extend(
        Path(value).resolve()
        for value in environment_alternates.split(os.pathsep)
        if value.strip()
    )
    result: list[Path] = []
    diagnostics: list[str] = []
    seen: set[Path] = set()
    while pending:
        object_dir = pending.pop(0).resolve()
        if object_dir in seen:
            continue
        seen.add(object_dir)
        if not object_dir.is_dir():
            diagnostics.append(f"missing:{object_dir}")
            continue
        result.append(object_dir)
        alternates = object_dir / "info" / "alternates"
        if not alternates.is_file():
            continue
        try:
            lines = alternates.read_bytes().splitlines()
        except OSError as exc:
            diagnostics.append(
                f"unreadable:{alternates}:{type(exc).__name__}"
            )
            continue
        for raw in lines:
            if not raw:
                continue
            value = Path(os.fsdecode(raw))
            if not value.is_absolute():
                value = object_dir / value
            pending.append(value.resolve())
    return result, diagnostics


def locally_available_tree_blobs(
    repo_path: Path, entries: Sequence[Mapping[str, str]],
) -> tuple[set[str], dict[str, Any]]:
    """Find locally present tree blobs directly from Git object indexes.

    ``git cat-file --batch-check`` aborts at the first missing promisor object,
    and ``git cat-file --batch-all-objects`` can use gigabytes on large partial
    clones. Git pack indexes are already sorted by object ID, so vectorized
    lookups establish availability without opening or fetching an object.
    Loose objects are checked by their canonical fan-out path.
    """
    requested_hex = sorted({clean(item.get("blob_sha")).lower() for item in entries})
    if not requested_hex:
        return set(), {
            "requested_blob_count": 0, "available_blob_count": 0,
            "pack_index_count": 0, "loose_blob_count": 0,
        }
    oid_lengths = {len(value) for value in requested_hex}
    if len(oid_lengths) != 1 or next(iter(oid_lengths)) not in {40, 64}:
        raise ValueError("tree contains unsupported or mixed Git object ID lengths")
    raw_size = next(iter(oid_lengths)) // 2
    requested = np.array([bytes.fromhex(value) for value in requested_hex], dtype=f"S{raw_size}")
    found = np.zeros(len(requested), dtype=bool)
    object_dirs, alternate_diagnostics = git_object_directories(repo_path)
    object_dir = object_dirs[0] if object_dirs else git_object_directory(repo_path)
    pack_indexes = sorted({
        index.resolve()
        for directory in object_dirs for index in (directory / "pack").glob("*.idx")
    })
    valid_pack_indexes = 0
    invalid_pack_indexes: list[str] = []
    for index_path in pack_indexes:
        try:
            with index_path.open("rb") as handle:
                header = handle.read(8)
                fanout = handle.read(1024)
            if (
                header[:4] != b"\xfftOc" or len(fanout) != 1024
                or struct.unpack(">I", header[4:])[0] not in {2, 3}
            ):
                invalid_pack_indexes.append(index_path.name)
                continue
            count = struct.unpack(">I", fanout[-4:])[0]
            if not count:
                valid_pack_indexes += 1
                continue
            object_ids = np.memmap(
                index_path, dtype=f"S{raw_size}", mode="r", offset=1032,
                shape=(count,),
            )
            positions = np.searchsorted(object_ids, requested)
            in_range = positions < count
            safe_positions = np.minimum(positions, count - 1)
            found |= in_range & (object_ids[safe_positions] == requested)
            del object_ids
            valid_pack_indexes += 1
        except (OSError, ValueError, struct.error) as exc:
            invalid_pack_indexes.append(f"{index_path.name}:{type(exc).__name__}")
    loose_count = 0
    for position, value in enumerate(requested_hex):
        if found[position]:
            continue
        if any(
            (directory / value[:2] / value[2:]).is_file()
            for directory in object_dirs
        ):
            found[position] = True
            loose_count += 1
    available = {value for value, present in zip(requested_hex, found) if present}
    return available, {
        "requested_blob_count": len(requested_hex),
        "available_blob_count": len(available),
        "unavailable_blob_count": len(requested_hex) - len(available),
        "available_blob_fraction": len(available) / len(requested_hex),
        "pack_index_count": valid_pack_indexes,
        "loose_blob_count": loose_count,
        "invalid_pack_indexes": invalid_pack_indexes[:20],
        "object_directory": str(object_dir),
        "object_directories": [str(path) for path in object_dirs],
        "alternate_object_directory_count": max(0, len(object_dirs) - 1),
        "alternate_object_directory_diagnostics": alternate_diagnostics[:20],
        "method": "vectorized_pack_index_and_loose_object_membership",
    }


def git_blob_oid(source: bytes, hexadecimal_length: int) -> str:
    framed = f"blob {len(source)}\0".encode("ascii") + source
    if hexadecimal_length == 40:
        return hashlib.sha1(framed).hexdigest()  # Git SHA-1 object format
    if hexadecimal_length == 64:
        return hashlib.sha256(framed).hexdigest()
    return ""


def verified_target_source_overrides(
    rows: Sequence[Mapping[str, Any]], source_side: str,
    entry_by_path: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Recover target files from source caches, accepting only Git-exact bytes."""
    overrides: dict[str, bytes] = {}
    statuses: Counter[str] = Counter()
    rejected: list[dict[str, str]] = []
    for row in rows:
        requested = target_path_for_row(row, source_side)
        path = requested
        if path not in entry_by_path:
            suffixes = [candidate for candidate in entry_by_path if path and candidate.endswith("/" + path)]
            if len(suffixes) == 1:
                path = suffixes[0]
        entry = entry_by_path.get(path)
        if entry is None:
            statuses["target_path_not_in_tree"] += 1
            continue
        material = source_material_for_record(row, source_side)
        scope = material.scope
        retrieval = material.retrieval_status
        locator = material.locator
        if not material.present or not material.raw_bytes or scope != "full_file":
            statuses["full_file_source_unavailable"] += 1
            continue
        raw = material.raw_bytes
        expected = clean(entry.get("blob_sha")).lower()
        observed = git_blob_oid(raw, len(expected))
        if observed != expected:
            statuses["git_blob_oid_mismatch"] += 1
            rejected.append({
                "path": path, "locator": locator, "expected_blob_oid": expected,
                "observed_blob_oid": observed, "retrieval": retrieval,
            })
            continue
        existing = overrides.get(path)
        if existing is not None and existing != raw:
            # Equal Git object IDs imply equal bytes; retain an explicit guard
            # in case of an unsupported hash collision or decoding anomaly.
            statuses["conflicting_verified_sources"] += 1
            overrides.pop(path, None)
            continue
        overrides[path] = raw
        statuses["verified_git_exact_cache_source"] += 1
    return overrides, {
        "verified_target_cache_paths": sorted(overrides),
        "verified_target_cache_path_count": len(overrides),
        "target_cache_status_counts": dict(sorted(statuses.items())),
        "rejected_target_cache_sources_sample": rejected[:20],
    }


def batch_blob_contents(
    repo_path: Path, blob_oids: Sequence[str], *, batch_size: int = 256,
) -> Iterator[tuple[str, bytes]]:
    """Stream already-verified local blobs through one persistent Git process."""
    if not blob_oids:
        return
    environment = os.environ.copy()
    environment.update({
        "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0",
        "GIT_NO_LAZY_FETCH": "1",
    })
    prefix = (
        ["git", "--git-dir", str(repo_path)]
        if (repo_path / "HEAD").is_file() and not (repo_path / ".git").is_dir()
        else ["git", "-C", str(repo_path)]
    )
    process = subprocess.Popen(
        [*prefix, "cat-file", "--batch"], env=environment,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        for start in range(0, len(blob_oids), batch_size):
            chunk = blob_oids[start:start + batch_size]
            process.stdin.write("".join(value + "\n" for value in chunk).encode("ascii"))
            process.stdin.flush()
            for requested in chunk:
                header = process.stdout.readline().decode("ascii", errors="replace").strip()
                fields = header.split()
                if len(fields) != 3 or fields[0].lower() != requested.lower() or fields[1] != "blob":
                    raise RuntimeError(f"unexpected git cat-file response for {requested}: {header}")
                size = int(fields[2])
                content = process.stdout.read(size)
                terminator = process.stdout.read(1)
                if len(content) != size or terminator != b"\n":
                    raise RuntimeError(f"truncated git cat-file response for {requested}")
                yield requested, content
        process.stdin.close()
        return_code = process.wait(timeout=30)
        if return_code != 0:
            error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
            raise RuntimeError(f"git cat-file failed: {error[:2000]}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


IDENTIFIER_BYTES = re.compile(rb"[A-Za-z_$][A-Za-z0-9_$]*")
UNICODE_IDENTIFIER_TEXT = re.compile(
    r"(?:[^\W\d]|[$_])(?:\w|[$\u200c\u200d])*", re.UNICODE,
)
CPP_UNIVERSAL_IDENTIFIER_TEXT = re.compile(
    r"(?:[A-Za-z_$]|\\u[0-9A-Fa-f]{4}|\\U[0-9A-Fa-f]{8})"
    r"(?:[A-Za-z0-9_$]|\\u[0-9A-Fa-f]{4}|\\U[0-9A-Fa-f]{8})*"
)


def lexical_identifier_strings(content: bytes, language: str) -> set[str]:
    """Conservative superset of identifier spellings for candidate discovery.

    False positives only cause an extra immutable blob parse. Unicode source
    identifiers and C/C++ universal-character-name spellings are retained so
    the temporal index never silently reduces exact discovery to ASCII.
    """
    # Python permits a PEP 263 source encoding.  The parser already honors it;
    # candidate discovery must do the same or a legal non-UTF-8 Unicode
    # identifier can become a false negative in the temporal postings.
    text, _, _ = decode_source_bytes(content, language)
    values = set(UNICODE_IDENTIFIER_TEXT.findall(text))
    if language in {"c", "cpp"}:
        values.update(CPP_UNIVERSAL_IDENTIFIER_TEXT.findall(text))
    return values


def cached_local_blob_query_paths(
    repo_path: Path, repo_slug: str, revision: str, language: str,
    queries: Sequence[str], *, cache: Path,
    available_entries: Sequence[Mapping[str, str]],
    verified_source_overrides: Mapping[str, bytes],
    availability_fingerprint: str,
) -> tuple[dict[str, tuple[list[str], str, bool, str]], dict[str, Any]]:
    """Resolve many exact-word queries in one scan of locally available blobs."""
    results: dict[str, tuple[list[str], str, bool, str]] = {}
    pending: list[str] = []
    for query in sorted(set(queries)):
        if not query or any(character in query for character in "\x00\n\r"):
            results[query] = ([], "invalid_query", False, "invalid record separator")
            continue
        path = query_cache_path(cache, repo_slug, revision, language, query)
        if path.is_file():
            value = read_gzip_json(path)
            if (
                value.get("cache_version") == TARGETED_QUERY_CACHE_VERSION
                and value.get("repo_slug") == repo_slug
                and value.get("revision") == revision
                and value.get("language") == language
                and value.get("query") == query
                and value.get("availability_fingerprint") == availability_fingerprint
            ):
                results[query] = (
                    list(value.get("paths", [])), str(value.get("status")), True,
                    str(value.get("error", "")),
                )
                continue
        pending.append(query)
    if not pending:
        return results, {"scanned_blob_count": 0, "scanned_source_bytes": 0}

    blob_paths: dict[str, list[str]] = defaultdict(list)
    for entry in available_entries:
        blob_paths[clean(entry.get("blob_sha")).lower()].append(clean(entry.get("path")))
    matches: dict[str, set[str]] = {query: set() for query in pending}
    pending_set = set(pending)
    scanned_blobs = scanned_bytes = 0
    for blob_oid, content in batch_blob_contents(repo_path, sorted(blob_paths)):
        scanned_blobs += 1
        scanned_bytes += len(content)
        identifiers = lexical_identifier_strings(content, language)
        for query in identifiers & pending_set:
            matches[query].update(blob_paths[blob_oid])
    available_paths = {path for paths in blob_paths.values() for path in paths}
    for path, source in sorted(verified_source_overrides.items()):
        if path in available_paths:
            continue
        content = source if isinstance(source, bytes) else source.encode(
            "utf-8", errors="surrogateescape"
        )
        scanned_blobs += 1
        scanned_bytes += len(content)
        identifiers = lexical_identifier_strings(content, language)
        for query in identifiers & pending_set:
            matches[query].add(path)
    for query in pending:
        paths = sorted(matches[query])
        status = "ok" if paths else "ok_no_matches"
        path = query_cache_path(cache, repo_slug, revision, language, query)
        atomic_gzip_json(path, {
            "schema_version": 1, "cache_version": TARGETED_QUERY_CACHE_VERSION,
            "repo_slug": repo_slug, "revision": revision, "language": language,
            "query": query, "paths": paths, "status": status, "error": "",
            "availability_fingerprint": availability_fingerprint,
            "coverage": "locally_available_revision_blobs_plus_verified_target_caches",
        })
        results[query] = (paths, status, False, "")
    return results, {
        "scanned_blob_count": scanned_blobs,
        "scanned_source_bytes": scanned_bytes,
    }


def temporal_identifier_query_paths(
    database_path: Path, *, repo_slug: str, revision: str, language: str,
    tree_digest: str, entries: Sequence[Mapping[str, str]],
    queries: Sequence[str],
) -> tuple[dict[str, tuple[list[str], str, bool, str]], dict[str, Any]]:
    """Resolve exact-word candidates from a repo-temporal blob union index.

    The posting table is revision-independent and keyed by immutable blob OID.
    Intersecting its results with the exact revision tree composes the snapshot
    without reparsing or rescanning unchanged blobs at every revision.
    """
    if not database_path.is_file():
        return {
            query: ([], "temporal_index_unavailable", False, str(database_path))
            for query in queries
        }, {"temporal_index_valid": False, "temporal_database": str(database_path)}
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    try:
        metadata = {
            str(key): json.loads(value)
            for key, value in connection.execute("SELECT key, value FROM metadata")
        }
        errors: list[str] = []
        if metadata.get("schema_version") != TEMPORAL_INDEX_SCHEMA_VERSION:
            errors.append("schema_version")
        if metadata.get("project_engine_version") != ENGINE_VERSION:
            errors.append("project_engine_version")
        if metadata.get("blob_fact_cache_identity") != blob_fact_cache_identity(language):
            errors.append("blob_fact_cache_identity")
        if clean(metadata.get("repo_slug")).lower() != repo_slug.lower():
            errors.append("repo_slug")
        if clean(metadata.get("language")) != language:
            errors.append("language")
        if metadata.get("complete") is not True:
            errors.append("complete")
        revision_row = connection.execute(
            "SELECT tree_digest, source_path_count, unique_blob_count, blob_set_digest "
            "FROM revisions WHERE resolved_revision = ?", (revision,),
        ).fetchone()
        oids = sorted({clean(item.get("blob_sha")).lower() for item in entries})
        blob_set_digest = sha256_bytes(
            "".join(oid + "\n" for oid in oids).encode("utf-8")
        )
        if revision_row is None:
            errors.append("revision_unregistered")
        elif (
            str(revision_row[0]) != tree_digest
            or int(revision_row[1]) != len(entries)
            or int(revision_row[2]) != len(oids)
            or str(revision_row[3]) != blob_set_digest
        ):
            errors.append("revision_snapshot_mismatch")
        if errors:
            detail = ",".join(errors)
            return {
                query: ([], "temporal_index_incompatible", False, detail)
                for query in queries
            }, {
                "temporal_index_valid": False,
                "temporal_database": str(database_path),
                "temporal_validation_errors": errors,
            }

        paths_by_oid: dict[str, list[str]] = defaultdict(list)
        for entry in entries:
            paths_by_oid[clean(entry.get("blob_sha")).lower()].append(
                clean(entry.get("path"))
            )
        result: dict[str, tuple[list[str], str, bool, str]] = {}
        posting_hits = 0
        for query in sorted(set(queries)):
            if not query or any(character in query for character in "\x00\n\r"):
                result[query] = ([], "invalid_query", True, "invalid record separator")
                continue
            blob_oids = [
                str(row[0]) for row in connection.execute(
                    "SELECT blob_oid FROM identifier_postings WHERE identifier = ?",
                    (query,),
                )
            ]
            paths = sorted({
                path for blob_oid in blob_oids for path in paths_by_oid.get(blob_oid, [])
            })
            posting_hits += len(blob_oids)
            result[query] = (
                paths, "ok" if paths else "ok_no_matches", True, "",
            )
        return result, {
            "temporal_index_valid": True,
            "temporal_database": str(database_path),
            "temporal_database_sha256": cached_immutable_file_sha256(database_path),
            "temporal_revision_registered": True,
            "temporal_posting_oid_hits": posting_hits,
            "scanned_blob_count": 0,
            "scanned_source_bytes": 0,
        }
    except (sqlite3.Error, ValueError, json.JSONDecodeError) as exc:
        return {
            query: (
                [], "temporal_index_error", False,
                f"{type(exc).__name__}:{str(exc)[:1000]}",
            )
            for query in queries
        }, {
            "temporal_index_valid": False,
            "temporal_database": str(database_path),
            "temporal_validation_errors": [f"{type(exc).__name__}:{str(exc)[:1000]}"],
        }
    finally:
        connection.close()


def git_grep_paths(
    repo_path: Path, revision: str, language: str, query: str,
    *, allow_promisor_fetch: bool,
) -> tuple[list[str], str, str]:
    """Find candidate files at one exact revision without parsing the full tree."""
    if not query or "\x00" in query or "\n" in query or "\r" in query:
        return [], "invalid_query", "query is empty or contains a record separator"
    pathspecs = [f"*{suffix}" for suffix in sorted(SOURCE_SUFFIXES[language])]
    result = git_command(
        repo_path,
        ["grep", "-l", "-I", "-F", "-w", "-e", query, revision, "--", *pathspecs],
        allow_promisor_fetch=allow_promisor_fetch, timeout=1200,
    )
    if result.returncode == 1:
        return [], "ok_no_matches", ""
    if result.returncode != 0:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        lowered = error.lower()
        status = (
            "missing_blob_prerequisite"
            if "missing" in lowered or "promisor" in lowered or "not a valid object" in lowered
            else "grep_unavailable"
        )
        return [], status, error[:2000]
    prefix = revision + ":"
    paths = []
    for line in result.stdout.decode("utf-8", errors="replace").splitlines():
        value = line[len(prefix):] if line.startswith(prefix) else line
        value = normalize_repo_path(value)
        if value:
            paths.append(value)
    return sorted(set(paths)), "ok", ""


def cached_git_grep_paths(
    repo_path: Path, repo_slug: str, revision: str, language: str, query: str,
    *, cache: Path, allow_promisor_fetch: bool,
) -> tuple[list[str], str, bool, str]:
    path = query_cache_path(cache, repo_slug, revision, language, query)
    if path.is_file():
        value = read_gzip_json(path)
        if (
            value.get("cache_version") == TARGETED_QUERY_CACHE_VERSION
            and value.get("repo_slug") == repo_slug
            and value.get("revision") == revision
            and value.get("language") == language
            and value.get("query") == query
        ):
            return list(value.get("paths", [])), str(value.get("status")), True, str(value.get("error", ""))
    paths, status, error = git_grep_paths(
        repo_path, revision, language, query,
        allow_promisor_fetch=allow_promisor_fetch,
    )
    # Cache only definitive results. Operational/prerequisite failures may be
    # retried after repository materialization changes.
    if status in {"ok", "ok_no_matches"}:
        atomic_gzip_json(path, {
            "schema_version": 1, "cache_version": TARGETED_QUERY_CACHE_VERSION,
            "repo_slug": repo_slug, "revision": revision, "language": language,
            "query": query, "paths": paths, "status": status, "error": error,
        })
    return paths, status, False, error


def module_name_for_path(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(part for part in parts if part and part not in {".", "src", "lib"})


def dotted_python(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = dotted_python(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Subscript):
        return dotted_python(node.value)
    return ""


def python_arity(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    positional = list(node.args.posonlyargs) + list(node.args.args)
    if positional and positional[0].arg in {"self", "cls"}:
        positional = positional[1:]
    required_positional = max(0, len(positional) - len(node.args.defaults))
    required_keyword = sum(default is None for default in node.args.kw_defaults)
    total = len(positional) + len(node.args.kwonlyargs)
    return {
        "arity_min": required_positional + required_keyword,
        "arity_max": None if node.args.vararg or node.args.kwarg else total,
        "variadic": bool(node.args.vararg or node.args.kwarg),
        "signature": f"{node.name}/{required_positional + required_keyword}-{('*' if node.args.vararg or node.args.kwarg else total)}",
    }


def python_annotation_refs(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    refs: set[str] = set()
    for item in ast.walk(node):
        if isinstance(item, (ast.Name, ast.Attribute)):
            value = dotted_python(item)
            if value:
                refs.add(value)
    return refs


def python_direct_class_member_uses(node: ast.ClassDef) -> list[dict[str, Any]]:
    """Data/member uses in a class body, excluding nested entity bodies."""
    result: list[dict[str, Any]] = []
    stack: list[ast.AST] = list(reversed(node.body))
    while stack:
        item = stack.pop()
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Load):
            expression = dotted_python(item)
            receiver = dotted_python(item.value)
            if expression and receiver:
                result.append({
                    "expression": expression, "receiver": receiver,
                    "member": item.attr, "line": getattr(item, "lineno", 0),
                    "kind": "data_or_member_use",
                })
        stack.extend(reversed(list(ast.iter_child_nodes(item))))
    return result


def python_function_details(
    node: ast.FunctionDef | ast.AsyncFunctionDef, source: str,
) -> tuple[
    list[dict[str, Any]], set[str], dict[str, str],
    list[dict[str, Any]], list[dict[str, Any]],
]:
    receiver_types: dict[str, str] = {}
    type_refs: set[str] = set()
    explicit_refs: list[dict[str, Any]] = []
    arguments = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
    if node.args.vararg:
        arguments.append(node.args.vararg)
    if node.args.kwarg:
        arguments.append(node.args.kwarg)
    for argument in arguments:
        refs = python_annotation_refs(argument.annotation)
        type_refs.update(refs)
        if refs:
            receiver_types[argument.arg] = sorted(refs)[0]
    type_refs.update(python_annotation_refs(node.returns))
    entity_nodes = list(py_walk_entity(node))
    node_set = set(entity_nodes)
    parents: dict[ast.AST, ast.AST] = {}
    for parent in entity_nodes:
        for child in ast.iter_child_nodes(parent):
            if child in node_set:
                parents[child] = parent
    bound_names = {argument.arg for argument in arguments}
    bound_names.update(
        item.id for item in entity_nodes
        if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
    )
    calls: list[dict[str, Any]] = []
    member_uses: list[dict[str, Any]] = []
    call_function_nodes: set[ast.AST] = set()
    for item in entity_nodes:
        if isinstance(item, ast.Call):
            expression = dotted_python(item.func)
            call_function_nodes.update(ast.walk(item.func))
            dynamic_arity = any(isinstance(arg, ast.Starred) for arg in item.args) or any(keyword.arg is None for keyword in item.keywords)
            calls.append({
                "expression": expression,
                "simple_name": simple_name(expression),
                "arg_count": len(item.args) + len(item.keywords),
                "dynamic_arity": dynamic_arity,
                "kind": "call", "line": getattr(item, "lineno", 0),
            })
            if expression and expression[:1].isupper():
                type_refs.add(expression)
        elif isinstance(item, ast.AnnAssign):
            refs = python_annotation_refs(item.annotation)
            type_refs.update(refs)
            if isinstance(item.target, ast.Name) and refs:
                receiver_types[item.target.id] = sorted(refs)[0]
        elif isinstance(item, ast.Assign) and isinstance(item.value, ast.Call):
            inferred = dotted_python(item.value.func)
            if inferred and inferred[:1].isupper():
                type_refs.add(inferred)
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        receiver_types[target.id] = inferred
    for item in entity_nodes:
        if not isinstance(item, ast.Attribute) or not isinstance(item.ctx, ast.Load):
            continue
        # Method calls are already represented as call edges; retain data/
        # member access here only when the attribute is not the invoked callee.
        parent = parents.get(item)
        if isinstance(parent, ast.Call) and parent.func is item:
            continue
        expression = dotted_python(item)
        receiver = dotted_python(item.value)
        if expression and receiver:
            member_uses.append({
                "expression": expression, "receiver": receiver,
                "member": item.attr, "line": getattr(item, "lineno", 0),
                "kind": "data_or_member_use",
            })
    reference_contexts = (ast.Return, ast.Assign, ast.AnnAssign, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Call, ast.keyword)
    for item in entity_nodes:
        if item in call_function_nodes:
            continue
        if (
            isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
            and item.id not in bound_names
            and isinstance(parents.get(item), reference_contexts)
        ):
            explicit_refs.append({
                "expression": item.id, "simple_name": item.id,
                "arg_count": None, "dynamic_arity": True,
                "kind": "reference", "line": getattr(item, "lineno", 0),
            })
    return calls, type_refs, receiver_types, explicit_refs, member_uses


def parse_python_blob(
    source: str, raw_source: bytes, source_encoding: str,
) -> dict[str, Any]:
    try:
        tree = ast.parse(source, type_comments=True)
    except (SyntaxError, ValueError, TypeError) as exc:
        return {"parse_status": "parser_error", "parse_error": f"{type(exc).__name__}: {exc}", "functions": [], "classes": [], "imports": []}
    imports: list[dict[str, Any]] = []
    for item in tree.body:
        if isinstance(item, ast.Import):
            for alias in item.names:
                imports.append({"kind": "import", "module": alias.name, "name": "", "alias": alias.asname or alias.name.split(".")[0], "level": 0})
        elif isinstance(item, ast.ImportFrom):
            for alias in item.names:
                imports.append({"kind": "from", "module": item.module or "", "name": alias.name, "alias": alias.asname or alias.name, "level": item.level})
    functions: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []
    mapper = PythonByteMapper(raw_source, source, source_encoding)

    def visit(
        body: Sequence[ast.stmt], prefix: list[str],
        enclosing_class_local_q: str, inside_function: bool,
    ) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                local_q = ".".join(prefix + [node.name])
                bases = [dotted_python(base) or ast.unparse(base) for base in node.bases]
                type_refs: set[str] = set(bases)
                for member in node.body:
                    if isinstance(member, ast.AnnAssign):
                        type_refs.update(python_annotation_refs(member.annotation))
                classes.append({
                    "local_q": local_q, "simple_name": node.name,
                    "parent_class_local_q": enclosing_class_local_q,
                    "bases": sorted(type_refs & set(bases)),
                    "type_refs": sorted(type_refs), "start_line": node.lineno,
                    "end_line": node.end_lineno or node.lineno,
                    "member_uses": python_direct_class_member_uses(node),
                })
                visit(node.body, prefix + [node.name], local_q, False)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_q = ".".join(prefix + [node.name])
                # A function lexically nested inside a method is a project
                # function entity, but it is not a declared class method.
                class_local_q = enclosing_class_local_q if not inside_function else ""
                full_source = ast.get_source_segment(source, node) or ""
                try:
                    start_byte = mapper.offset(node.lineno, node.col_offset)
                    end_byte = mapper.offset(
                        node.end_lineno or node.lineno, node.end_col_offset or 0,
                    )
                except ValueError as exc:
                    raise SyntaxError(f"non-exact Python byte mapping: {exc}") from exc
                body_source = "\n".join(ast.get_source_segment(source, stmt) or "" for stmt in node.body)
                calls, type_refs, receiver_types, references, member_uses = python_function_details(node, source)
                arity = python_arity(node)
                functions.append({
                    "local_q": local_q, "simple_name": node.name,
                    "class_local_q": class_local_q,
                    "start_line": node.lineno, "end_line": node.end_lineno or node.lineno,
                    "start_byte": start_byte, "end_byte": end_byte,
                    "entity_source_sha256": sha256_bytes(raw_source[start_byte:end_byte]),
                    "full_token_hash": token_hash(normalized_python_tokens(full_source)),
                    "body_token_hash": token_hash(normalized_python_tokens(body_source)),
                    "calls": calls, "references": references,
                    "member_uses": member_uses,
                    "type_refs": sorted(type_refs), "receiver_types": receiver_types,
                    "kind": "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                    **arity,
                })
                visit(node.body, prefix + [node.name], enclosing_class_local_q, True)

    visit(tree.body, [], "", False)
    return {"parse_status": "ok", "parse_error": "", "functions": functions, "classes": classes, "imports": imports}


def line_byte_offset(source: str, line: int, utf8_column: int) -> int:
    """Convert Python AST's 1-based line/UTF-8 column to an absolute byte offset."""
    lines = source.splitlines(keepends=True)
    return sum(
        len(value.encode("utf-8", errors="surrogatepass"))
        for value in lines[: max(0, line - 1)]
    ) + utf8_column


def normalize_expression(value: str) -> str:
    value = value or ""
    # Remove nested generic arguments one balanced layer at a time.
    while True:
        normalized = re.sub(r"<[^<>]*>", "", value)
        if normalized == value:
            break
        value = normalized
    value = value.replace("->", ".")
    return canonical_name(value)


def ts_parameter_signature(node: Node, source: bytes, language: str) -> dict[str, Any]:
    parameters = node.child_by_field_name("parameters")
    if parameters is None:
        declarator = node.child_by_field_name("declarator")
        if declarator is not None:
            parameters = next(
                (item for item in walk_ts(declarator) if "parameter_list" in item.type or item.type == "formal_parameters"),
                None,
            )
    if parameters is None:
        return {"arity_min": 0, "arity_max": 0, "variadic": False, "signature": f"{simple_name(ts_declaration_name(node, source))}/0"}
    values: list[str] = []
    variadic = False
    parameter_types = {
        "parameter_declaration", "formal_parameter", "spread_parameter",
        "optional_parameter_declaration", "receiver_parameter",
    }
    for parameter in parameters.named_children:
        if parameter.type not in parameter_types:
            continue
        raw = re.sub(r"\s+", " ", ts_text(parameter, source)).strip()
        variadic = variadic or "..." in raw or parameter.type == "spread_parameter"
        type_node = parameter.child_by_field_name("type")
        if type_node is not None:
            values.append(re.sub(r"\s+", "", ts_text(type_node, source)))
        else:
            # Remove the last declared identifier as a conservative type spelling.
            name = parameter.child_by_field_name("name") or parameter.child_by_field_name("declarator")
            name_text = ts_text(name, source) if name is not None else ""
            values.append(re.sub(r"\s+", "", raw.removesuffix(name_text).strip()))
    name = simple_name(ts_declaration_name(node, source))
    return {
        "arity_min": max(0, len(values) - (1 if variadic and values else 0)),
        "arity_max": None if variadic else len(values),
        "variadic": variadic,
        "signature": f"{name}({','.join(values)})",
    }


def ts_call_arguments(node: Node) -> tuple[int, bool]:
    arguments = node.child_by_field_name("arguments")
    if arguments is None:
        arguments = next(
            (child for child in node.named_children if child.type in {"argument_list", "arguments"}),
            None,
        )
    if arguments is None:
        return 0, False
    named = list(arguments.named_children)
    dynamic = any(item.type in {"pack_expansion_expression", "spread_element"} for item in walk_ts(arguments))
    return len(named), dynamic


def ts_call_expression(node: Node, source: bytes, language: str) -> tuple[str, str]:
    if node.type == "method_invocation":
        name = node.child_by_field_name("name")
        object_node = node.child_by_field_name("object")
        member = ts_text(name, source)
        receiver = ts_text(object_node, source) if object_node is not None else ""
        return normalize_expression(f"{receiver}.{member}" if receiver else member), "call"
    if node.type == "object_creation_expression":
        type_node = node.child_by_field_name("type")
        return normalize_expression(ts_text(type_node, source)), "constructor"
    if node.type == "explicit_constructor_invocation":
        value = ts_text(node, source).lstrip()
        return ("super" if value.startswith("super") else "this"), "constructor"
    function = node.child_by_field_name("function")
    if function is None and node.named_children:
        function = node.named_children[0]
    return normalize_expression(ts_text(function, source)), "call"


def ts_receiver_types(node: Node, source: bytes, language: str) -> dict[str, str]:
    result: dict[str, str] = {}
    parameters = node.child_by_field_name("parameters")
    if parameters is None:
        declarator = node.child_by_field_name("declarator")
        if declarator is not None:
            parameters = next((item for item in walk_ts(declarator) if "parameter_list" in item.type or item.type == "formal_parameters"), None)
    scopes = [parameters] if parameters is not None else []
    scopes.extend(
        item for item in ts_descendants_entity(node, language)
        if item.type in {"declaration", "local_variable_declaration"}
    )
    for declaration in scopes:
        if declaration is None:
            continue
        for item in walk_ts(declaration):
            if item.type not in {"parameter_declaration", "formal_parameter", "spread_parameter", "declaration", "local_variable_declaration", "init_declarator", "variable_declarator"}:
                continue
            type_node = item.child_by_field_name("type")
            name_node = item.child_by_field_name("name") or item.child_by_field_name("declarator")
            if type_node is None or name_node is None:
                continue
            identifiers = [leaf for leaf in ts_leaf_nodes(name_node) if leaf.type in {"identifier", "field_identifier"}]
            if identifiers:
                result[ts_text(identifiers[-1], source)] = normalize_expression(ts_text(type_node, source))
    return result


TS_TYPE_NODE_TYPES = {
    "java": {"type_identifier", "scoped_type_identifier", "generic_type"},
    "c": {"type_identifier", "qualified_identifier", "template_type"},
    "cpp": {"type_identifier", "qualified_identifier", "template_type"},
}
TS_CPP_TYPE_CONTEXTS = {
    "parameter_declaration", "optional_parameter_declaration",
    "declaration", "field_declaration", "type_descriptor",
    "base_class_clause", "new_expression", "cast_expression",
    "catch_clause", "function_definition",
}
TS_CPP_NON_TYPE_BOUNDARIES = {
    "function_declarator", "call_expression", "field_expression",
    "subscript_expression",
}
TYPE_NAME_PATTERN = re.compile(
    r"[A-Za-z_$][A-Za-z0-9_$]*(?:(?:::|\.)[A-Za-z_$][A-Za-z0-9_$]*)*"
)


def type_spelling_refs(raw: str) -> set[str]:
    """Return qualified outer and generic-argument type spellings."""
    result: set[str] = set()
    for match in TYPE_NAME_PATTERN.finditer(raw):
        value = canonical_name(match.group(0))
        if not value or simple_name(value).lower() in BUILTIN_TYPES:
            continue
        if value.lower() in TS_KEYWORDS:
            continue
        result.add(value)
    return result


def ts_type_node_is_root(node: Node, boundary: Node, language: str) -> bool:
    type_nodes = TS_TYPE_NODE_TYPES[language]
    current = node.parent
    while current is not None and current != boundary:
        if current.type in type_nodes:
            return False
        current = current.parent
    if language == "java":
        return True
    current = node.parent
    while current is not None and current != boundary:
        if current.type in TS_CPP_TYPE_CONTEXTS:
            return True
        if current.type in TS_CPP_NON_TYPE_BOUNDARIES:
            return False
        current = current.parent
    return boundary.type in TS_CPP_TYPE_CONTEXTS


def ts_type_references(
    boundary: Node, source: bytes, language: str, nodes: Iterable[Node],
) -> set[str]:
    result: set[str] = set()
    for item in nodes:
        if item.type not in TS_TYPE_NODE_TYPES[language]:
            continue
        if not ts_type_node_is_root(item, boundary, language):
            continue
        result.update(type_spelling_refs(ts_text(item, source)))
    return result


def ts_function_details(
    node: Node, source: bytes, language: str,
) -> tuple[
    list[dict[str, Any]], set[str], dict[str, str],
    list[dict[str, Any]], list[dict[str, Any]],
]:
    calls: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    member_uses: list[dict[str, Any]] = []
    type_refs: set[str] = set()
    call_types = {"call_expression"} if language in {"c", "cpp"} else {
        "method_invocation", "object_creation_expression", "explicit_constructor_invocation",
    }
    for item in ts_descendants_entity(node, language):
        if item.type in call_types:
            expression, kind = ts_call_expression(item, source, language)
            argc, dynamic = ts_call_arguments(item)
            calls.append({
                "expression": expression, "simple_name": simple_name(expression),
                "arg_count": argc, "dynamic_arity": dynamic, "kind": kind,
                "line": item.start_point.row + 1,
            })
            if kind == "constructor" and expression:
                type_refs.add(expression)
        if language == "java" and item.type == "method_reference":
            expression = normalize_expression(ts_text(item, source).replace("::", "."))
            references.append({
                "expression": expression, "simple_name": simple_name(expression),
                "arg_count": None, "dynamic_arity": True, "kind": "reference",
                "line": item.start_point.row + 1,
            })
        if language in {"c", "cpp"} and item.type == "pointer_expression":
            raw = ts_text(item, source).strip()
            if raw.startswith("&"):
                expression = normalize_expression(raw[1:])
                references.append({
                    "expression": expression, "simple_name": simple_name(expression),
                    "arg_count": None, "dynamic_arity": True, "kind": "reference",
                    "line": item.start_point.row + 1,
                })
        member_types = (
            {"field_access"} if language == "java" else {"field_expression"}
        )
        if item.type in member_types:
            # A member node used as the callee of a call is represented by the
            # call resolver.  Other reads/writes are CBO data/member uses.
            parent = item.parent
            is_invoked = bool(
                parent is not None
                and parent.type in call_types
                and (
                    parent.child_by_field_name("function") is item
                    or parent.child_by_field_name("object") is item
                )
            )
            if not is_invoked:
                expression = normalize_expression(ts_text(item, source))
                receiver = expression.rsplit(".", 1)[0] if "." in expression else ""
                if expression and receiver:
                    member_uses.append({
                        "expression": expression, "receiver": receiver,
                        "member": simple_name(expression),
                        "line": item.start_point.row + 1,
                        "kind": "data_or_member_use",
                    })
    type_refs.update(ts_type_references(
        node, source, language, ts_descendants_entity(node, language),
    ))
    return calls, type_refs, ts_receiver_types(node, source, language), references, member_uses


def ts_class_entries(root: Node, source: bytes, language: str) -> list[tuple[str, Node]]:
    package = ts_package_prefix(root, source) if language == "java" else []
    result: list[tuple[str, Node]] = []
    for node in walk_ts(root):
        if node.type not in TS_CLASS_TYPES[language]:
            continue
        ancestors: list[Node] = []
        current = node.parent
        while current is not None:
            if current.type in TS_CLASS_TYPES[language]:
                ancestors.append(current)
            current = current.parent
        ancestors.reverse()
        class_parts = [ts_class_name(item, source) for item in ancestors + [node] if ts_class_name(item, source)]
        namespace = ts_namespace_parts(node, source) if language == "cpp" else []
        result.append((canonical_name(".".join(package + namespace + class_parts)), node))
    return result


def ts_class_bases(node: Node, source: bytes, language: str) -> list[str]:
    result: set[str] = set()
    if language == "java":
        clauses: list[Node] = []
        for field_name in ("superclass", "interfaces"):
            value = node.child_by_field_name(field_name)
            if value is not None:
                clauses.append(value)
        clauses.extend(
            child for child in node.named_children
            if child.type in {"superclass", "super_interfaces", "extends_interfaces"}
            and child not in clauses
        )
        for clause in clauses:
            raw = re.sub(r"^\s*(?:extends|implements)\s+", "", ts_text(clause, source).strip())
            depth = 0
            start = 0
            parts: list[str] = []
            for position, character in enumerate(raw):
                if character == "<":
                    depth += 1
                elif character == ">":
                    depth = max(0, depth - 1)
                elif character == "," and depth == 0:
                    parts.append(raw[start:position])
                    start = position + 1
            parts.append(raw[start:])
            for part in parts:
                value = normalize_expression(part.strip())
                if value:
                    result.add(value)
    else:
        clause = next((child for child in node.children if child.type == "base_class_clause"), None)
        if clause is not None:
            for child in clause.named_children:
                if child.type != "access_specifier":
                    value = normalize_expression(ts_text(child, source))
                    if value:
                        result.add(value)
    return sorted(result)


def ts_class_type_refs(node: Node, source: bytes, language: str) -> set[str]:
    nodes: list[Node] = []
    stack = [node]
    while stack:
        current = stack.pop()
        if current is not node and current.type in TS_CLASS_TYPES[language]:
            continue
        if current is not node and current.type in TS_FUNCTION_TYPES[language]:
            continue
        nodes.append(current)
        stack.extend(reversed(current.children))
    return ts_type_references(node, source, language, nodes)


def ts_class_member_uses(
    node: Node, source: bytes, language: str,
) -> list[dict[str, Any]]:
    member_types = {"field_access"} if language == "java" else {"field_expression"}
    result: list[dict[str, Any]] = []
    stack = [node]
    while stack:
        current = stack.pop()
        if current is not node and current.type in TS_CLASS_TYPES[language]:
            continue
        if current.type in member_types:
            expression = normalize_expression(ts_text(current, source))
            receiver = expression.rsplit(".", 1)[0] if "." in expression else ""
            if expression and receiver:
                result.append({
                    "expression": expression, "receiver": receiver,
                    "member": simple_name(expression),
                    "line": current.start_point.row + 1,
                    "kind": "data_or_member_use",
                })
        stack.extend(reversed(current.children))
    return result


def parse_ts_blob(source: bytes, language: str) -> dict[str, Any]:
    source_text = source.decode("utf-8", errors="surrogateescape")
    root = TS_PARSERS[language].parse(source).root_node
    parse_status = "parsed_with_recovery" if root.has_error else "ok"
    imports: list[dict[str, Any]] = []
    if language == "java":
        for match in re.finditer(r"(?m)^\s*import\s+(static\s+)?([\w.]+)(\.\*)?\s*;", source_text):
            imports.append({
                "kind": "static" if match.group(1) else "import",
                "qualified": match.group(2), "wildcard": bool(match.group(3)),
                "alias": match.group(2).rsplit(".", 1)[-1],
            })
    elif language == "cpp":
        for match in re.finditer(r"(?m)^\s*using\s+(?:namespace\s+)?([\w:]+)\s*;", source_text):
            value = normalize_expression(match.group(1))
            imports.append({"kind": "using", "qualified": value, "alias": simple_name(value), "wildcard": "namespace" in match.group(0)})
    functions: list[dict[str, Any]] = []
    for candidate in ts_function_candidates(root, source, language):
        calls, type_refs, receiver_types, references, member_uses = ts_function_details(candidate.node, source, language)
        signature = ts_parameter_signature(candidate.node, source, language)
        class_local_q = candidate.class_qualified_name
        raw_declaration_name = ts_declaration_name(candidate.node, source)
        if language == "cpp" and not class_local_q and "::" in raw_declaration_name:
            # A C++ definition may live outside the class declaration (often
            # in a .cpp while the class is in a header).  Preserve the exact
            # qualified owner candidate so the revision symbol table can link
            # it only when that class declaration is unique.
            class_local_q = canonical_name(candidate.qualified_name.rsplit(".", 1)[0])
        functions.append({
            "local_q": candidate.qualified_name,
            "simple_name": candidate.simple_name,
            "class_local_q": class_local_q,
            "start_line": candidate.start_line, "end_line": candidate.end_line,
            "start_byte": candidate.start_byte, "end_byte": candidate.end_byte,
            "entity_source_sha256": sha256_bytes(source[candidate.start_byte:candidate.end_byte]),
            "full_token_hash": token_hash(candidate.normalized_full),
            "body_token_hash": token_hash(candidate.normalized_body),
            "calls": calls, "references": references,
            "member_uses": member_uses,
            "type_refs": sorted(type_refs), "receiver_types": receiver_types,
            "kind": candidate.kind, **signature,
            "module_q": canonical_name(".".join(ts_package_prefix(root, source))) if language == "java" else canonical_name(".".join(ts_namespace_parts(candidate.node, source))),
        })
    classes: list[dict[str, Any]] = []
    function_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for function in functions:
        if function["class_local_q"]:
            function_by_class[function["class_local_q"]].append(function)
    for qualified, node in ts_class_entries(root, source, language):
        bases = ts_class_bases(node, source, language)
        declared_methods: list[dict[str, Any]] = []
        if language == "cpp":
            for method in ts_direct_class_methods(node, language):
                method_signature = ts_parameter_signature(method, source, language)
                method_name = simple_name(ts_declaration_name(method, source))
                declared_methods.append({
                    "signature": method_signature["signature"],
                    "is_constructor": method_name.lstrip("~") == simple_name(qualified),
                })
        classes.append({
            "local_q": qualified, "simple_name": simple_name(qualified),
            "parent_class_local_q": canonical_name(qualified.rsplit(".", 1)[0]) if ts_ancestor(node, TS_CLASS_TYPES[language]) is not None else "",
            "bases": bases,
            "type_refs": sorted(ts_class_type_refs(node, source, language)),
            "member_uses": ts_class_member_uses(node, source, language),
            "start_line": node.start_point.row + 1,
            "end_line": node.end_point.row + (0 if node.end_point.column == 0 else 1),
            "module_q": canonical_name(".".join(ts_package_prefix(root, source))) if language == "java" else canonical_name(".".join(ts_namespace_parts(node, source))),
            "declared_methods": declared_methods,
        })
    return {"parse_status": parse_status, "parse_error": "", "functions": functions, "classes": classes, "imports": imports}


def parse_blob(source: str | bytes, language: str) -> dict[str, Any]:
    source_bytes = (
        source if isinstance(source, bytes)
        else source.encode("utf-8", errors="surrogatepass")
    )
    source_text, source_encoding, decode_status = decode_source_bytes(
        source_bytes, language,
    )
    if language == "python":
        if "error" in decode_status:
            facts = {
                "parse_status": "parser_error",
                "parse_error": decode_status,
                "functions": [], "classes": [], "imports": [],
            }
        else:
            try:
                facts = parse_python_blob(
                    source_text, source_bytes, source_encoding,
                )
            except SyntaxError as exc:
                facts = {
                    "parse_status": "parser_error",
                    "parse_error": f"{type(exc).__name__}: {exc}",
                    "functions": [], "classes": [], "imports": [],
                }
    else:
        facts = parse_ts_blob(source_bytes, language)
    facts["source_sha256"] = sha256_bytes(source_bytes)
    facts["source_size_bytes"] = len(source_bytes)
    facts["source_encoding"] = source_encoding
    facts["source_decode_status"] = decode_status
    return facts


@dataclass
class FunctionSymbol:
    symbol_id: str
    path: str
    language: str
    qualified_name: str
    simple_name: str
    class_q: str
    module_q: str
    signature: str
    arity_min: int
    arity_max: int | None
    variadic: bool
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    blob_sha: str
    file_source_sha256: str
    file_size_bytes: int
    entity_source_sha256: str
    full_token_hash: str
    body_token_hash: str
    calls: list[dict[str, Any]]
    references: list[dict[str, Any]]
    member_uses: list[dict[str, Any]]
    type_refs: list[str]
    receiver_types: dict[str, str]
    aliases: dict[str, str]
    wildcard_imports: list[str]
    kind: str
    is_constructor: bool


@dataclass
class ClassSymbol:
    symbol_id: str
    path: str
    language: str
    qualified_name: str
    simple_name: str
    parent_class_q: str
    module_q: str
    bases: list[str]
    type_refs: list[str]
    member_uses: list[dict[str, Any]]
    aliases: dict[str, str]
    wildcard_imports: list[str]
    start_line: int
    end_line: int
    declared_methods: list[dict[str, Any]] = field(default_factory=list)
    method_ids: list[str] = field(default_factory=list)


@dataclass
class Resolution:
    status: str
    candidates: list[str]
    tier: str

    @property
    def resolved(self) -> str | None:
        return self.candidates[0] if self.status == "resolved" and len(self.candidates) == 1 else None


def python_import_context(imports: Sequence[Mapping[str, Any]], module_q: str) -> tuple[dict[str, str], list[str]]:
    aliases: dict[str, str] = {}
    wildcards: list[str] = []
    package_parts = module_q.split(".")[:-1]
    for item in imports:
        kind = item.get("kind")
        if kind == "import":
            aliases[str(item.get("alias", ""))] = canonical_name(item.get("module"))
            continue
        level = int(item.get("level", 0) or 0)
        base_parts = list(package_parts)
        if level:
            trim = max(0, level - 1)
            base_parts = base_parts[: max(0, len(base_parts) - trim)]
        module = canonical_name(item.get("module"))
        base = ".".join([*base_parts, module] if level and module else (base_parts if level else ([module] if module else [])))
        name = canonical_name(item.get("name"))
        if name == "*":
            if base:
                wildcards.append(base)
        else:
            aliases[str(item.get("alias") or name)] = canonical_name(f"{base}.{name}" if base else name)
    return aliases, sorted(set(wildcards))


def ts_import_context(imports: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], list[str]]:
    aliases: dict[str, str] = {}
    wildcards: list[str] = []
    for item in imports:
        qualified = canonical_name(item.get("qualified"))
        if not qualified:
            continue
        if item.get("wildcard"):
            wildcards.append(qualified)
        else:
            aliases[str(item.get("alias") or simple_name(qualified))] = qualified
    return aliases, sorted(set(wildcards))


def contextualize_blob(
    raw: Mapping[str, Any], path: str, language: str, blob_sha: str = "",
) -> tuple[list[FunctionSymbol], list[ClassSymbol]]:
    if language == "python":
        module_q = module_name_for_path(path)
        aliases, wildcards = python_import_context(raw.get("imports", []), module_q)
    else:
        module_q = ""
        aliases, wildcards = ts_import_context(raw.get("imports", []))
    functions: list[FunctionSymbol] = []
    file_source_sha256 = clean(raw.get("source_sha256"))
    file_size_bytes = int(raw.get("source_size_bytes", 0) or 0)
    for ordinal, item in enumerate(raw.get("functions", [])):
        local_q = canonical_name(item.get("local_q"))
        item_module = canonical_name(item.get("module_q")) or module_q
        if language == "python":
            qualified = canonical_name(f"{module_q}.{local_q}" if module_q else local_q)
            local_class = canonical_name(item.get("class_local_q"))
            class_q = canonical_name(f"{module_q}.{local_class}" if module_q and local_class else local_class)
        else:
            qualified = local_q
            class_q = canonical_name(item.get("class_local_q"))
        simple = str(item.get("simple_name") or simple_name(qualified))
        signature = str(item.get("signature") or f"{simple}/{item.get('arity_min', 0)}")
        identity = f"{path}\x1f{qualified}\x1f{signature}\x1f{item.get('start_line', 0)}\x1f{ordinal}"
        constructor = (
            (language == "python" and simple == "__init__")
            or (language in {"java", "cpp"} and bool(class_q) and simple.lstrip("~") == simple_name(class_q))
            or item.get("kind") == "constructor_declaration"
        )
        functions.append(FunctionSymbol(
            symbol_id=sha256_bytes(identity.encode("utf-8"))[:24], path=path,
            language=language, qualified_name=qualified, simple_name=simple,
            class_q=class_q, module_q=item_module, signature=signature,
            arity_min=int(item.get("arity_min", 0)),
            arity_max=None if item.get("arity_max") is None else int(item["arity_max"]),
            variadic=bool(item.get("variadic")),
            start_line=int(item.get("start_line", 0)), end_line=int(item.get("end_line", 0)),
            start_byte=int(item.get("start_byte", 0)), end_byte=int(item.get("end_byte", 0)),
            blob_sha=blob_sha,
            file_source_sha256=file_source_sha256,
            file_size_bytes=file_size_bytes,
            entity_source_sha256=clean(item.get("entity_source_sha256")),
            full_token_hash=str(item.get("full_token_hash", "")),
            body_token_hash=str(item.get("body_token_hash", "")),
            calls=list(item.get("calls", [])), references=list(item.get("references", [])),
            member_uses=list(item.get("member_uses", [])),
            type_refs=list(item.get("type_refs", [])), receiver_types=dict(item.get("receiver_types", {})),
            aliases=dict(aliases), wildcard_imports=list(wildcards), kind=str(item.get("kind", "")),
            is_constructor=constructor,
        ))
    classes: list[ClassSymbol] = []
    for ordinal, item in enumerate(raw.get("classes", [])):
        local_q = canonical_name(item.get("local_q"))
        item_module = canonical_name(item.get("module_q")) or module_q
        if language == "python":
            qualified = canonical_name(f"{module_q}.{local_q}" if module_q else local_q)
            parent_local = canonical_name(item.get("parent_class_local_q"))
            parent_q = canonical_name(f"{module_q}.{parent_local}" if module_q and parent_local else parent_local)
        else:
            qualified = local_q
            parent_q = canonical_name(item.get("parent_class_local_q"))
        identity = f"{path}\x1f{qualified}\x1f{item.get('start_line', 0)}\x1f{ordinal}"
        classes.append(ClassSymbol(
            symbol_id=sha256_bytes(identity.encode("utf-8"))[:24], path=path,
            language=language, qualified_name=qualified,
            simple_name=str(item.get("simple_name") or simple_name(qualified)),
            parent_class_q=parent_q, module_q=item_module,
            bases=list(item.get("bases", [])), type_refs=list(item.get("type_refs", [])),
            member_uses=list(item.get("member_uses", [])),
            aliases=dict(aliases), wildcard_imports=list(wildcards),
            start_line=int(item.get("start_line", 0)), end_line=int(item.get("end_line", 0)),
            declared_methods=list(item.get("declared_methods", [])),
        ))
    return functions, classes


def compatible_arity(function: FunctionSymbol, arg_count: int | None, dynamic: bool) -> bool:
    if arg_count is None or dynamic:
        return True
    if arg_count < function.arity_min:
        return False
    return function.arity_max is None or arg_count <= function.arity_max


def normalized_type_ref(value: str) -> str:
    value = normalize_expression(value)
    value = re.sub(r"\b(const|volatile|static|final|class|struct|interface)\b", "", value)
    value = value.replace("*", "").replace("&", "").replace("[]", "")
    return canonical_name(value)


class RevisionIndex:
    def __init__(
        self, *, repo_slug: str, revision: str, language: str,
        tree_digest: str, functions: Sequence[FunctionSymbol],
        classes: Sequence[ClassSymbol], parse_status_counts: Mapping[str, int],
        missing_blob_count: int = 0,
        known_tree_paths: Iterable[str] = (),
        unavailable_tree_paths: Iterable[str] = (),
    ) -> None:
        self.repo_slug = repo_slug
        self.revision = revision
        self.language = language
        self.tree_digest = tree_digest
        self.functions = {item.symbol_id: item for item in functions}
        self.classes = {item.symbol_id: item for item in classes}
        self.parse_status_counts = dict(parse_status_counts)
        self.missing_blob_count = missing_blob_count
        self.known_tree_paths = set(known_tree_paths)
        self.unavailable_tree_paths = set(unavailable_tree_paths)
        self.targeted_mode = False
        self.discovery_incomplete_reasons: list[str] = []
        self.function_q: dict[str, list[str]] = defaultdict(list)
        self.function_simple: dict[str, list[str]] = defaultdict(list)
        self.function_path: dict[str, list[str]] = defaultdict(list)
        self.class_q: dict[str, list[str]] = defaultdict(list)
        self.class_simple: dict[str, list[str]] = defaultdict(list)
        self.class_path: dict[str, list[str]] = defaultdict(list)
        for symbol in functions:
            self.function_q[canonical_name(symbol.qualified_name)].append(symbol.symbol_id)
            self.function_simple[symbol.simple_name].append(symbol.symbol_id)
            self.function_path[symbol.path].append(symbol.symbol_id)
        for symbol in classes:
            self.class_q[canonical_name(symbol.qualified_name)].append(symbol.symbol_id)
            self.class_simple[symbol.simple_name].append(symbol.symbol_id)
            self.class_path[symbol.path].append(symbol.symbol_id)
        for symbol in functions:
            if not symbol.class_q:
                continue
            candidates = list(self.class_q.get(canonical_name(symbol.class_q), []))
            same_path = [
                class_id for class_id in candidates
                if self.classes[class_id].path == symbol.path
            ]
            if same_path:
                candidates = same_path
            if len(candidates) == 1:
                self.classes[candidates[0]].method_ids.append(symbol.symbol_id)
        self.base_resolutions: dict[str, list[Resolution]] = {}
        self.resolved_bases: dict[str, list[str]] = {}
        self.derived_by_base: dict[str, set[str]] = defaultdict(set)
        self._build_inheritance()
        self.call_resolutions: dict[str, list[tuple[dict[str, Any], Resolution]]] = {}
        self.out_edges: dict[str, set[str]] = defaultdict(set)
        self.in_edges: dict[str, set[str]] = defaultdict(set)
        self.ambiguous_in_candidates: dict[str, set[str]] = defaultdict(set)
        self._build_calls()

    @staticmethod
    def tier_resolution(pool: Iterable[str], tier: str) -> Resolution | None:
        candidates = sorted(set(pool))
        if not candidates:
            return None
        return Resolution("resolved" if len(candidates) == 1 else "ambiguous", candidates, tier)

    @staticmethod
    def expanded_name(value: str, aliases: Mapping[str, str]) -> str:
        name = normalized_type_ref(value)
        if not name:
            return ""
        first, dot, rest = name.partition(".")
        if first in aliases:
            return canonical_name(f"{aliases[first]}.{rest}" if dot else aliases[first])
        return name

    def resolve_class(
        self, reference: str, *, module_q: str, class_q: str,
        aliases: Mapping[str, str], wildcard_imports: Sequence[str],
    ) -> Resolution:
        raw = normalized_type_ref(reference)
        if not raw or simple_name(raw).lower() in BUILTIN_TYPES:
            return Resolution("external_or_builtin", [], "builtin_or_empty")
        expanded = self.expanded_name(raw, aliases)
        tiers: list[tuple[str, list[str]]] = []
        tiers.append(("exact_qualified", self.class_q.get(expanded, [])))
        if module_q and not expanded.startswith(module_q + "."):
            tiers.append((
                "module_relative_qualified",
                self.class_q.get(canonical_name(f"{module_q}.{expanded}"), []),
            ))
        if class_q and "." not in raw:
            tiers.append((
                "lexical_nested_class",
                self.class_q.get(canonical_name(f"{class_q}.{raw}"), []),
            ))
        if module_q and "." not in raw:
            tiers.append(("same_module_or_package", self.class_q.get(canonical_name(f"{module_q}.{raw}"), [])))
        if "." not in raw:
            imported = []
            if raw in aliases:
                imported.extend(self.class_q.get(canonical_name(aliases[raw]), []))
            for namespace in wildcard_imports:
                imported.extend(self.class_q.get(canonical_name(f"{namespace}.{raw}"), []))
            tiers.append(("imported_class", imported))
            tiers.append(("unique_project_simple_class", self.class_simple.get(raw, [])))
        for tier, pool in tiers:
            result = self.tier_resolution(pool, tier)
            if result is not None:
                return result
        return Resolution("unresolved", [], "no_exact_class_candidate")

    def _build_inheritance(self) -> None:
        for class_id, symbol in self.classes.items():
            resolutions = [
                self.resolve_class(
                    base, module_q=symbol.module_q, class_q=symbol.qualified_name,
                    aliases=symbol.aliases, wildcard_imports=symbol.wildcard_imports,
                )
                for base in symbol.bases
            ]
            self.base_resolutions[class_id] = resolutions
            resolved = [result.resolved for result in resolutions if result.resolved]
            self.resolved_bases[class_id] = [value for value in resolved if value]
            for base_id in self.resolved_bases[class_id]:
                self.derived_by_base[base_id].add(class_id)

    def class_ancestors(self, class_id: str) -> tuple[set[str], bool]:
        result: set[str] = set()
        incomplete = False
        visited: set[str] = set()
        active: set[str] = set()

        def visit(current: str) -> None:
            nonlocal incomplete
            if current in active:
                incomplete = True
                return
            if current in visited:
                return
            active.add(current)
            resolutions = self.base_resolutions.get(current, [])
            if any(item.status != "resolved" for item in resolutions):
                incomplete = True
            for base_id in self.resolved_bases.get(current, []):
                result.add(base_id)
                visit(base_id)
            active.remove(current)
            visited.add(current)

        visit(class_id)
        result.discard(class_id)
        return result, incomplete

    def class_for_q(self, value: str, path: str = "") -> Resolution:
        pool = list(self.class_q.get(canonical_name(value), []))
        if path:
            narrowed = [item for item in pool if self.classes[item].path == path]
            if narrowed:
                pool = narrowed
        result = self.tier_resolution(pool, "exact_class_q")
        return result or Resolution("unresolved", [], "class_q_not_found")

    def call_candidates_in_class(
        self, class_id: str, name: str, arg_count: int | None, dynamic: bool,
        include_bases: bool = True,
    ) -> list[str]:
        class_ids = {class_id}
        if include_bases:
            ancestors, _ = self.class_ancestors(class_id)
            class_ids.update(ancestors)
        class_qs = {self.classes[item].qualified_name for item in class_ids}
        return [
            function_id for function_id in self.function_simple.get(name, [])
            if self.functions[function_id].class_q in class_qs
            and compatible_arity(self.functions[function_id], arg_count, dynamic)
        ]

    def enclosing_lexical_function(self, caller: FunctionSymbol) -> str | None:
        """Return the exact nearest enclosing function for a nested Python def."""
        if self.language != "python" or "." not in caller.qualified_name:
            return None
        prefixes = caller.qualified_name.split(".")[:-1]
        for length in range(len(prefixes), 0, -1):
            qualified = ".".join(prefixes[:length])
            candidates = [
                function_id for function_id in self.function_q.get(qualified, [])
                if self.functions[function_id].path == caller.path
                and self.functions[function_id].start_line <= caller.start_line
                and self.functions[function_id].end_line >= caller.end_line
            ]
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1:
                return None
        return None

    def resolve_call(self, caller: FunctionSymbol, call: Mapping[str, Any]) -> Resolution:
        expression = normalize_expression(clean(call.get("expression")))
        name = simple_name(expression)
        arg_count = call.get("arg_count")
        dynamic = bool(call.get("dynamic_arity"))
        kind = str(call.get("kind") or "call")
        if not expression or not name:
            return Resolution("unresolved", [], "dynamic_or_empty_expression")

        possible_constructor = self.resolve_class(
            expression, module_q=caller.module_q, class_q=caller.class_q,
            aliases=caller.aliases, wildcard_imports=caller.wildcard_imports,
        )
        is_class_call = (
            possible_constructor.status == "resolved"
            and simple_name(expression) == self.classes[possible_constructor.resolved].simple_name
        )
        if kind == "constructor" or is_class_call:
            class_resolution = possible_constructor
            if kind == "constructor" and class_resolution.status == "external_or_builtin":
                class_resolution = self.resolve_class(
                expression, module_q=caller.module_q, class_q=caller.class_q,
                aliases=caller.aliases, wildcard_imports=caller.wildcard_imports,
                )
            if class_resolution.status != "resolved":
                return Resolution(class_resolution.status, class_resolution.candidates, "constructor_" + class_resolution.tier)
            class_id = class_resolution.resolved
            constructors = [
                function_id for function_id in self.classes[class_id].method_ids
                if self.functions[function_id].is_constructor
                and compatible_arity(self.functions[function_id], arg_count, dynamic)
            ]
            result = self.tier_resolution(constructors, "constructor_signature")
            return result or Resolution("unresolved", [], "implicit_or_external_constructor")

        def compatible(pool: Iterable[str]) -> list[str]:
            return [
                function_id for function_id in pool
                if compatible_arity(self.functions[function_id], arg_count, dynamic)
            ]

        expanded = self.expanded_name(expression, caller.aliases)
        tiers: list[tuple[str, list[str]]] = [
            ("exact_qualified_function", compatible(self.function_q.get(expanded, []))),
        ]
        parts = expression.split(".")
        receiver = ".".join(parts[:-1]) if len(parts) > 1 else ""
        if receiver in {"self", "this", "cls"} and caller.class_q:
            class_resolution = self.class_for_q(caller.class_q, caller.path)
            if class_resolution.resolved:
                tiers.append(("self_receiver", self.call_candidates_in_class(class_resolution.resolved, name, arg_count, dynamic)))
        elif receiver == "super" and caller.class_q:
            class_resolution = self.class_for_q(caller.class_q, caller.path)
            inherited: list[str] = []
            if class_resolution.resolved:
                for base_id in self.resolved_bases.get(class_resolution.resolved, []):
                    inherited.extend(self.call_candidates_in_class(base_id, name, arg_count, dynamic))
            tiers.append(("super_receiver", inherited))
        elif receiver:
            receiver_root = receiver.split(".", 1)[0]
            receiver_type = caller.receiver_types.get(receiver_root, receiver)
            class_resolution = self.resolve_class(
                receiver_type, module_q=caller.module_q, class_q=caller.class_q,
                aliases=caller.aliases, wildcard_imports=caller.wildcard_imports,
            )
            member_pool: list[str] = []
            if class_resolution.resolved:
                member_pool = self.call_candidates_in_class(class_resolution.resolved, name, arg_count, dynamic)
            elif class_resolution.status == "ambiguous":
                for class_id in class_resolution.candidates:
                    member_pool.extend(self.call_candidates_in_class(class_id, name, arg_count, dynamic))
                # An ambiguous receiver type is decisive at this resolution
                # tier even if only one candidate class happens to declare the
                # requested member.  Falling through (or resolving that sole
                # member) would silently choose one possible receiver.
                return Resolution(
                    "ambiguous", sorted(set(member_pool)),
                    "typed_receiver_ambiguous_class",
                )
            tiers.append(("typed_receiver", member_pool))
        if not receiver and caller.class_q:
            class_resolution = self.class_for_q(caller.class_q, caller.path)
            if class_resolution.resolved:
                tiers.append(("lexical_class", self.call_candidates_in_class(class_resolution.resolved, name, arg_count, dynamic)))
        if not receiver and self.language == "python":
            enclosing_id = self.enclosing_lexical_function(caller)
            parent_q = (
                self.functions[enclosing_id].qualified_name
                if enclosing_id else caller.qualified_name
            )
            tiers.append((
                "lexical_nested_function",
                compatible(self.function_q.get(canonical_name(f"{parent_q}.{name}"), [])),
            ))
        if not receiver and caller.module_q:
            tiers.append((
                "same_module_or_namespace",
                compatible(self.function_q.get(canonical_name(f"{caller.module_q}.{name}"), [])),
            ))
        imported: list[str] = []
        if expression.split(".", 1)[0] in caller.aliases:
            imported.extend(compatible(self.function_q.get(expanded, [])))
        for namespace in caller.wildcard_imports:
            imported.extend(compatible(self.function_q.get(canonical_name(f"{namespace}.{name}"), [])))
        tiers.append(("imported_function", imported))
        tiers.append(("unique_project_simple_function", compatible(self.function_simple.get(name, []))))
        for tier, pool in tiers:
            result = self.tier_resolution(pool, tier)
            if result is not None:
                return result
        return Resolution("unresolved", [], "no_exact_function_candidate")

    def _build_calls(self) -> None:
        for caller_id, caller in self.functions.items():
            resolutions: list[tuple[dict[str, Any], Resolution]] = []
            for call in [*caller.calls, *caller.references]:
                resolution = self.resolve_call(caller, call)
                resolutions.append((dict(call), resolution))
                if resolution.resolved:
                    self.out_edges[caller_id].add(resolution.resolved)
                    self.in_edges[resolution.resolved].add(caller_id)
                elif resolution.status == "ambiguous":
                    for candidate in resolution.candidates:
                        self.ambiguous_in_candidates[candidate].add(caller_id)
            self.call_resolutions[caller_id] = resolutions

    def inheritance_depth(self, class_id: str) -> tuple[int, bool, bool]:
        memo: dict[str, tuple[int, bool, bool]] = {}

        def visit(current: str, stack: set[str]) -> tuple[int, bool, bool]:
            if current in memo:
                return memo[current]
            if current in stack:
                return 0, True, True
            resolutions = self.base_resolutions.get(current, [])
            if not resolutions:
                memo[current] = (0, False, False)
                return memo[current]
            incomplete = any(item.status != "resolved" for item in resolutions)
            cycle = False
            depths: list[int] = []
            for resolution in resolutions:
                if resolution.resolved:
                    depth, child_incomplete, child_cycle = visit(resolution.resolved, stack | {current})
                    depths.append(1 + depth)
                    incomplete = incomplete or child_incomplete
                    cycle = cycle or child_cycle
                else:
                    # The declared edge is certain even when the external base's
                    # own ancestry is unavailable.
                    depths.append(1)
            memo[current] = (max(depths, default=0), incomplete, cycle)
            return memo[current]

        return visit(class_id, set())

    def all_method_signatures(self, class_id: str) -> tuple[set[str], bool, bool]:
        signatures: set[str] = set()
        incomplete = False
        cycle = False
        visited: set[str] = set()

        def visit(current: str, root: bool, stack: set[str]) -> None:
            nonlocal incomplete, cycle
            if current in stack:
                cycle = True
                return
            if current in visited:
                return
            visited.add(current)
            for method in self.classes[current].declared_methods:
                if root or not bool(method.get("is_constructor")):
                    signature = clean(method.get("signature"))
                    if signature:
                        signatures.add(signature)
            for method_id in self.classes[current].method_ids:
                method = self.functions[method_id]
                if root or not method.is_constructor:
                    signatures.add(method.signature)
            resolutions = self.base_resolutions.get(current, [])
            if any(item.status != "resolved" for item in resolutions):
                incomplete = True
            for base_id in self.resolved_bases.get(current, []):
                visit(base_id, False, stack | {current})

        visit(class_id, True, set())
        return signatures, incomplete, cycle

    def class_coupling(
        self, class_id: str,
    ) -> tuple[set[str], list[str], int, dict[str, Any]]:
        symbol = self.classes[class_id]
        refs = set(symbol.type_refs)
        for method_id in symbol.method_ids:
            refs.update(self.functions[method_id].type_refs)
            refs.update(self.functions[method_id].receiver_types.values())
        base_ids, ancestor_incomplete = self.class_ancestors(class_id)
        nested_ids = {
            candidate_id for candidate_id, candidate in self.classes.items()
            if candidate.qualified_name.startswith(symbol.qualified_name + ".")
        }
        excluded_ids = {class_id, *base_ids, *nested_ids}
        coupled: set[str] = set()
        unresolved: list[str] = []
        ambiguous = 0
        ambiguous_references: list[dict[str, Any]] = []
        evidence: Counter[str] = Counter()
        evidence["type_reference_unique_count"] = len(refs)
        evidence["excluded_transitive_base_class_count"] = len(base_ids)
        evidence["excluded_transitive_nested_class_count"] = len(nested_ids)
        evidence["ancestor_resolution_incomplete"] = int(ancestor_incomplete)
        if ancestor_incomplete:
            # An unresolved ancestor means the full base exclusion set is not
            # known. Preserve the numeric project-resolved count, but force its
            # status to resolved_lower_bound instead of silently claiming an
            # exact CBO value.
            unresolved.append("transitive_base_resolution:incomplete")

        def accept_resolution(
            resolution: Resolution, label: str, raw: str,
        ) -> None:
            nonlocal ambiguous
            evidence[f"{label}_site_count"] += 1
            if resolution.resolved:
                evidence[f"{label}_resolved_site_count"] += 1
                if resolution.resolved in excluded_ids:
                    evidence[f"{label}_excluded_site_count"] += 1
                else:
                    coupled.add(resolution.resolved)
                    evidence[f"{label}_coupled_site_count"] += 1
            elif resolution.status == "ambiguous":
                ambiguous += 1
                evidence[f"{label}_ambiguous_site_count"] += 1
                evidence[f"{label}_ambiguous_candidate_count"] += len(
                    resolution.candidates
                )
                if len(ambiguous_references) < 100:
                    ambiguous_references.append({
                        "kind": label, "reference": raw,
                        "resolution_tier": resolution.tier,
                        "candidate_class_ids": sorted(resolution.candidates),
                    })
            elif resolution.status == "external_or_builtin":
                evidence[f"{label}_external_or_builtin_site_count"] += 1
            else:
                evidence[f"{label}_unresolved_site_count"] += 1
                unresolved.append(f"{label}:{raw}")

        for reference in sorted(refs):
            if simple_name(reference).lower() in BUILTIN_TYPES:
                evidence["type_reference_builtin_site_count"] += 1
                continue
            resolution = self.resolve_class(
                reference, module_q=symbol.module_q, class_q=symbol.qualified_name,
                aliases=symbol.aliases, wildcard_imports=symbol.wildcard_imports,
            )
            accept_resolution(resolution, "type_reference", reference)

        # Resolve non-call data/member accesses through the statically known
        # receiver class.  This is required by the union CBO definition and is
        # deliberately reported separately from type and method-call evidence.
        class_member_contexts: list[tuple[dict[str, Any], FunctionSymbol | None]] = [
            (dict(use), None) for use in symbol.member_uses
        ]
        for method_id in symbol.method_ids:
            method = self.functions[method_id]
            class_member_contexts.extend(
                (dict(use), method) for use in method.member_uses
            )
        for use, method in class_member_contexts:
            receiver = normalize_expression(clean(use.get("receiver")))
            root = receiver.split(".", 1)[0]
            if root in {"self", "this", "cls"}:
                resolution = Resolution("resolved", [class_id], "self_member_receiver")
            elif root == "super":
                bases = sorted(base_ids)
                resolution = (
                    Resolution("resolved", bases, "super_member_receiver")
                    if len(bases) == 1 else
                    Resolution("ambiguous" if bases else "unresolved", bases, "super_member_receiver")
                )
            else:
                receiver_type = (
                    method.receiver_types.get(root, receiver) if method is not None
                    else receiver
                )
                resolution = self.resolve_class(
                    receiver_type,
                    module_q=method.module_q if method is not None else symbol.module_q,
                    class_q=method.class_q if method is not None else symbol.qualified_name,
                    aliases=method.aliases if method is not None else symbol.aliases,
                    wildcard_imports=(
                        method.wildcard_imports if method is not None
                        else symbol.wildcard_imports
                    ),
                )
            accept_resolution(
                resolution, "data_member_use", clean(use.get("expression")),
            )

        # CBO includes use of another class's members, not only explicit type
        # annotations and object creation.  Add the owning class of every
        # exactly resolved outgoing method/reference target.  Ambiguous typed
        # receivers and unresolved constructor/member calls remain explicit
        # lower-bound evidence rather than being silently omitted.
        for method_id in symbol.method_ids:
            for call, resolution in self.call_resolutions.get(method_id, []):
                if resolution.resolved:
                    callee = self.functions[resolution.resolved]
                    if not callee.class_q:
                        continue
                    owner = self.class_for_q(callee.class_q, callee.path)
                    accept_resolution(
                        owner, "resolved_call_member_owner", callee.class_q,
                    )
                    continue
                expression = normalize_expression(clean(call.get("expression")))
                receiver = expression.rsplit(".", 1)[0] if "." in expression else ""
                possible_class_coupling = bool(
                    call.get("kind") == "constructor"
                    or (
                        receiver
                        and receiver.split(".", 1)[0]
                        not in {"self", "this", "cls", "super"}
                    )
                )
                if not possible_class_coupling:
                    continue
                if resolution.status == "ambiguous":
                    ambiguous += 1
                    evidence["call_member_ambiguous_site_count"] += 1
                    evidence["call_member_ambiguous_candidate_count"] += len(
                        resolution.candidates
                    )
                    if len(ambiguous_references) < 100:
                        ambiguous_references.append({
                            "kind": "call_member", "reference": expression,
                            "resolution_tier": resolution.tier,
                            "candidate_function_ids": sorted(
                                resolution.candidates
                            ),
                        })
                elif resolution.status == "unresolved":
                    unresolved.append(f"member_or_constructor_call:{expression}")
                    evidence["call_member_unresolved_site_count"] += 1
        evidence["coupled_distinct_project_class_count"] = len(coupled)
        evidence["unresolved_site_count"] = len(unresolved)
        evidence["ambiguous_site_count"] = ambiguous
        evidence["resolution_complete"] = int(
            not unresolved and not ambiguous and not ancestor_incomplete
        )
        coverage: dict[str, Any] = dict(sorted(evidence.items()))
        coverage["unresolved_reference_sample"] = unresolved[:100]
        coverage["ambiguous_reference_sample"] = ambiguous_references
        coverage["coupled_project_class_ids"] = sorted(coupled)
        return coupled, unresolved, ambiguous, coverage


@dataclass
class BuildOutcome:
    index: RevisionIndex | None
    status: str
    resolved_revision: str
    diagnostics: dict[str, Any]


def build_revision_index(
    *, repo_path: Path, repo_slug: str, requested_revision: str,
    language: str, cache: Path = DEFAULT_CACHE,
    allow_promisor_fetch: bool = False,
) -> BuildOutcome:
    resolved, revision_status = resolve_revision(repo_path, requested_revision, allow_promisor_fetch)
    if revision_status != "ok":
        return BuildOutcome(None, revision_status, "", {"requested_revision": requested_revision})
    tree_path = tree_cache_path(cache, repo_slug, resolved, language)
    tree_hit = False
    if tree_path.is_file():
        cached_tree = read_gzip_json(tree_path)
        if (
            cached_tree.get("engine_version") == TREE_CACHE_VERSION
            and cached_tree.get("repo_slug") == repo_slug
            and cached_tree.get("revision") == resolved
            and cached_tree.get("language") == language
        ):
            entries = list(cached_tree.get("entries", []))
            tree_hit = True
        else:
            entries = []
    else:
        entries = []
    if not entries and not tree_hit:
        entries, status = tree_entries(repo_path, resolved, language, allow_promisor_fetch)
        if status != "ok":
            return BuildOutcome(None, status, resolved, {"requested_revision": requested_revision})
        atomic_gzip_json(tree_path, {
            "schema_version": 1, "engine_version": TREE_CACHE_VERSION,
            "repo_slug": repo_slug, "revision": resolved, "language": language,
            "entries": entries,
        })
    tree_digest = sha256_bytes(
        "\n".join(f"{item['path']}\t{item['blob_sha']}" for item in entries).encode("utf-8")
    )
    functions: list[FunctionSymbol] = []
    classes: list[ClassSymbol] = []
    parse_status_counts: Counter[str] = Counter()
    blob_cache_hits = 0
    blob_cache_misses = 0
    missing_blobs: list[str] = []
    for entry in entries:
        facts_path = blob_cache_path(cache, language, entry["blob_sha"])
        if facts_path.is_file():
            raw = read_gzip_json(facts_path)
            if (
                raw.get("engine_version") == BLOB_FACT_CACHE_VERSION
                and raw.get("cache_identity") == blob_fact_cache_identity(language)
                and raw.get("language") == language
                and raw.get("blob_sha") == entry["blob_sha"]
            ):
                facts = dict(raw["facts"])
                blob_cache_hits += 1
            else:
                facts = {}
        else:
            facts = {}
        if not facts:
            source, blob_status = read_blob(repo_path, entry["blob_sha"], allow_promisor_fetch)
            if blob_status != "ok":
                missing_blobs.append(entry["path"])
                parse_status_counts[blob_status] += 1
                continue
            facts = parse_blob(source, language)
            atomic_gzip_json(facts_path, {
                "schema_version": 1, "engine_version": BLOB_FACT_CACHE_VERSION,
                "cache_identity": blob_fact_cache_identity(language),
                "language": language, "blob_sha": entry["blob_sha"],
                "facts": facts,
            })
            blob_cache_misses += 1
        parse_status_counts[str(facts.get("parse_status", "parser_error"))] += 1
        file_functions, file_classes = contextualize_blob(
            facts, entry["path"], language, entry["blob_sha"],
        )
        functions.extend(file_functions)
        classes.extend(file_classes)
    index = RevisionIndex(
        repo_slug=repo_slug, revision=resolved, language=language,
        tree_digest=tree_digest, functions=functions, classes=classes,
        parse_status_counts=parse_status_counts,
        missing_blob_count=len(missing_blobs),
    )
    incomplete = (
        bool(missing_blobs)
        or bool(parse_status_counts.get("parser_error"))
        or bool(parse_status_counts.get("parsed_with_recovery"))
    )
    source_coverage_complete = bool(entries) and not missing_blobs
    return BuildOutcome(
        index=index,
        status="partial_index" if incomplete else "ok",
        resolved_revision=resolved,
        diagnostics={
            "requested_revision": requested_revision,
            "tree_cache_hit": tree_hit, "tree_files": len(entries),
            "tree_digest": tree_digest, "blob_cache_hits": blob_cache_hits,
            "blob_cache_misses": blob_cache_misses,
            "missing_blob_count": len(missing_blobs),
            "missing_blob_paths_sample": missing_blobs[:50],
            "effective_source_file_fraction": (
                (len(entries) - len(missing_blobs)) / len(entries)
                if entries else 0.0
            ),
            "source_coverage_complete": source_coverage_complete,
            "complete_source_coverage_required": False,
            "parse_status_counts": dict(sorted(parse_status_counts.items())),
            "function_symbols": len(functions), "class_symbols": len(classes),
        },
    )


def target_path_for_row(row: Mapping[str, Any], source_side: str) -> str:
    canonical_path = clean(
        row.get("canonical_source_retrieved_resolved_path")
        or row.get("canonical_source_requested_path")
    )
    if canonical_path:
        return normalize_repo_path(canonical_path)
    if source_side == "fixed":
        value = (
            row.get("fixed_candidate_path") or row.get("fixed_path")
            or row.get("path_fixed") or row.get("candidate_path")
            or row.get("path_at_observation") or row.get("path")
        )
    else:
        value = row.get("candidate_path") or row.get("path_at_observation") or row.get("path")
    return normalize_repo_path(value)


def build_targeted_revision_index(
    *, repo_path: Path, repo_slug: str, requested_revision: str,
    language: str, rows: Sequence[Mapping[str, Any]], source_side: str = "faulty",
    cache: Path = DEFAULT_CACHE, allow_promisor_fetch: bool = False,
    max_query_matches: int = 5000, max_iterations: int = 8,
    require_complete_source_coverage: bool = False,
    temporal_database_path: Path | None = None,
    require_temporal_index: bool = False,
) -> BuildOutcome:
    """Build an exact-symbol subset index without parsing every file in a tree.

    Git's revision-scoped fixed-word search discovers candidate declaration and
    reference files. Every returned candidate file is parsed; a high-cardinality
    query is rejected as a whole rather than taking an order-dependent prefix.
    Counts remain explicitly lower-bounded because static text discovery cannot
    prove dynamic/macro-generated references absent.
    """
    resolved, revision_status = resolve_revision(repo_path, requested_revision, allow_promisor_fetch)
    if revision_status != "ok":
        return BuildOutcome(None, revision_status, "", {"requested_revision": requested_revision, "index_mode": "targeted"})
    tree_path = tree_cache_path(cache, repo_slug, resolved, language)
    tree_hit = False
    entries: list[dict[str, str]] = []
    if tree_path.is_file():
        cached_tree = read_gzip_json(tree_path)
        if (
            cached_tree.get("engine_version") == TREE_CACHE_VERSION
            and cached_tree.get("repo_slug") == repo_slug
            and cached_tree.get("revision") == resolved
            and cached_tree.get("language") == language
        ):
            entries = list(cached_tree.get("entries", []))
            tree_hit = True
    if not tree_hit:
        entries, tree_status = tree_entries(repo_path, resolved, language, allow_promisor_fetch)
        if tree_status != "ok":
            return BuildOutcome(None, tree_status, resolved, {"requested_revision": requested_revision, "index_mode": "targeted"})
        atomic_gzip_json(tree_path, {
            "schema_version": 1, "engine_version": TREE_CACHE_VERSION,
            "repo_slug": repo_slug, "revision": resolved, "language": language,
            "entries": entries,
        })
    exact_tree_digest = sha256_bytes(
        "\n".join(
            f"{item['path']}\t{item['blob_sha']}" for item in entries
        ).encode("utf-8")
    )
    entry_by_path = {item["path"]: item for item in entries}
    available_blob_oids, availability_diagnostics = locally_available_tree_blobs(
        repo_path, entries,
    )
    source_overrides, source_override_diagnostics = verified_target_source_overrides(
        rows, source_side, entry_by_path,
    )
    available_entries = [
        item for item in entries if item["blob_sha"] in available_blob_oids
    ]
    available_git_paths = {item["path"] for item in available_entries}
    effective_available_paths = available_git_paths | set(source_overrides)
    unavailable_tree_paths = set(entry_by_path) - effective_available_paths
    availability_fingerprint = sha256_bytes(
        "\n".join(sorted({
            *("git:" + item["blob_sha"] for item in available_entries),
            *("cache:" + path + ":" + entry_by_path[path]["blob_sha"] for path in source_overrides),
        })).encode("utf-8")
    )
    requested_paths: set[str] = set()
    unresolved_target_paths: list[str] = []
    for row in rows:
        path = target_path_for_row(row, source_side)
        if path in entry_by_path:
            requested_paths.add(path)
            continue
        suffix_matches = [candidate for candidate in entry_by_path if path and candidate.endswith("/" + path)]
        if len(suffix_matches) == 1:
            requested_paths.add(suffix_matches[0])
        else:
            unresolved_target_paths.append(path)

    loaded_paths: set[str] = set()
    functions: list[FunctionSymbol] = []
    classes: list[ClassSymbol] = []
    parse_status_counts: Counter[str] = Counter()
    missing_paths: list[str] = []
    blob_cache_hits = blob_cache_misses = 0

    def load_paths(paths: Iterable[str]) -> None:
        nonlocal blob_cache_hits, blob_cache_misses
        for path in sorted(set(paths) - loaded_paths):
            entry = entry_by_path.get(path)
            if entry is None:
                continue
            facts_path = blob_cache_path(cache, language, entry["blob_sha"])
            facts: dict[str, Any] = {}
            if facts_path.is_file():
                raw = read_gzip_json(facts_path)
                if (
                    raw.get("engine_version") == BLOB_FACT_CACHE_VERSION
                    and raw.get("cache_identity") == blob_fact_cache_identity(language)
                    and raw.get("language") == language
                    and raw.get("blob_sha") == entry["blob_sha"]
                ):
                    facts = dict(raw.get("facts", {}))
                    blob_cache_hits += 1
            if not facts:
                if path in source_overrides:
                    source, blob_status = source_overrides[path], "ok_verified_target_cache"
                elif entry["blob_sha"] not in available_blob_oids:
                    missing_paths.append(path)
                    parse_status_counts["source_blob_not_locally_available"] += 1
                    loaded_paths.add(path)
                    continue
                else:
                    source, blob_status = read_blob(repo_path, entry["blob_sha"], allow_promisor_fetch)
                if blob_status not in {"ok", "ok_verified_target_cache"}:
                    missing_paths.append(path)
                    parse_status_counts[blob_status] += 1
                    loaded_paths.add(path)
                    continue
                facts = parse_blob(source, language)
                atomic_gzip_json(facts_path, {
                    "schema_version": 1, "engine_version": BLOB_FACT_CACHE_VERSION,
                    "cache_identity": blob_fact_cache_identity(language),
                    "language": language, "blob_sha": entry["blob_sha"], "facts": facts,
                })
                blob_cache_misses += 1
            parse_status_counts[str(facts.get("parse_status", "parser_error"))] += 1
            file_functions, file_classes = contextualize_blob(
                facts, path, language, entry["blob_sha"],
            )
            functions.extend(file_functions)
            classes.extend(file_classes)
            loaded_paths.add(path)

    load_paths(requested_paths)
    queried: set[str] = set()
    query_status_counts: Counter[str] = Counter()
    query_cache_hits = 0
    query_match_limit: dict[str, int] = {}
    query_errors: dict[str, str] = {}
    iteration = 0
    target_match_counts: Counter[str] = Counter()
    query_scan_blob_count = 0
    query_scan_source_bytes = 0
    temporal_diagnostics: dict[str, Any] = {
        "temporal_index_valid": False,
        "temporal_database": str(temporal_database_path) if temporal_database_path else None,
    }
    if temporal_database_path is not None:
        _, temporal_diagnostics = temporal_identifier_query_paths(
            temporal_database_path, repo_slug=repo_slug, revision=resolved,
            language=language, tree_digest=exact_tree_digest,
            entries=entries, queries=[],
        )

    def current_index() -> RevisionIndex:
        return RevisionIndex(
            repo_slug=repo_slug, revision=resolved, language=language,
            tree_digest=sha256_bytes(
                "\n".join(f"{item['path']}\t{item['blob_sha']}" for item in entries).encode("utf-8")
            ),
            functions=functions, classes=classes,
            parse_status_counts=parse_status_counts,
            missing_blob_count=len(unavailable_tree_paths | set(missing_paths)),
            known_tree_paths=entry_by_path,
            unavailable_tree_paths=unavailable_tree_paths | set(missing_paths),
        )

    strict_discovery = bool(
        require_complete_source_coverage and require_temporal_index
    )
    converged = False
    while strict_discovery or iteration < max_iterations:
        iteration += 1
        index = current_index()
        wanted_queries: set[str] = set()
        target_symbols: list[FunctionSymbol] = []
        for row in rows:
            requested_name = clean(
                row.get("fixed_function_name") if source_side == "fixed"
                else row.get("function_name") or row.get("entity_name")
            )
            requested_class = clean(
                row.get("fixed_class_name") if source_side == "fixed"
                else requested_class_hint(row)
            )
            if simple_name(requested_name):
                wanted_queries.add(simple_name(requested_name))
            if simple_name(requested_class):
                wanted_queries.add(simple_name(requested_class))
            target, match_status, _, _ = select_target_function(index, row, source_side)
            target_match_counts[match_status] += 1
            if target is not None:
                target_symbols.append(target)
        for target in target_symbols:
            wanted_queries.add(target.simple_name)
            for call in [*target.calls, *target.references]:
                name = simple_name(call.get("expression"))
                if name:
                    wanted_queries.add(name)
            for reference in [*target.type_refs, *target.receiver_types.values()]:
                name = simple_name(reference)
                if name and name.lower() not in BUILTIN_TYPES:
                    wanted_queries.add(name)
            if target.class_q:
                class_resolution = index.class_for_q(target.class_q, target.path)
                if class_resolution.resolved:
                    target_class_id = class_resolution.resolved
                    related = {target_class_id}
                    ancestors, _ = index.class_ancestors(target_class_id)
                    related.update(ancestors)
                    for class_id in related:
                        symbol = index.classes[class_id]
                        wanted_queries.add(symbol.simple_name)
                        for reference in [*symbol.bases, *symbol.type_refs]:
                            name = simple_name(reference)
                            if name and name.lower() not in BUILTIN_TYPES:
                                wanted_queries.add(name)
                        # All target/ancestor methods participate in inherited
                        # method counts and CBO.  Close over their calls,
                        # references, receiver types, and type uses rather than
                        # querying only the one target method.
                        for method_id in symbol.method_ids:
                            method = index.functions[method_id]
                            wanted_queries.add(method.simple_name)
                            for call in [*method.calls, *method.references]:
                                name = simple_name(call.get("expression"))
                                if name:
                                    wanted_queries.add(name)
                                receiver = normalize_expression(
                                    clean(call.get("expression"))
                                ).rsplit(".", 1)[0]
                                receiver_root = receiver.split(".", 1)[0]
                                receiver_type = method.receiver_types.get(receiver_root, receiver)
                                type_name = simple_name(receiver_type)
                                if type_name and type_name.lower() not in BUILTIN_TYPES:
                                    wanted_queries.add(type_name)
                            for reference in [
                                *method.type_refs, *method.receiver_types.values(),
                            ]:
                                name = simple_name(reference)
                                if name and name.lower() not in BUILTIN_TYPES:
                                    wanted_queries.add(name)
                            for use in method.member_uses:
                                receiver = normalize_expression(clean(use.get("receiver")))
                                root = receiver.split(".", 1)[0]
                                receiver_type = method.receiver_types.get(root, receiver)
                                name = simple_name(receiver_type)
                                if name and name.lower() not in BUILTIN_TYPES:
                                    wanted_queries.add(name)
                        for use in symbol.member_uses:
                            name = simple_name(use.get("receiver"))
                            if name and name.lower() not in BUILTIN_TYPES:
                                wanted_queries.add(name)

        # A target-name query discovers possible incoming callers.  Their
        # receiver/type prerequisites must themselves enter the fixed point or
        # an otherwise resolvable fan-in site can remain a silent lower bound.
        target_simple_names = {target.simple_name for target in target_symbols}
        for caller in index.functions.values():
            if not any(
                simple_name(call.get("expression")) in target_simple_names
                for call in [*caller.calls, *caller.references]
            ):
                continue
            for reference in [*caller.type_refs, *caller.receiver_types.values()]:
                name = simple_name(reference)
                if name and name.lower() not in BUILTIN_TYPES:
                    wanted_queries.add(name)
            for call in [*caller.calls, *caller.references]:
                receiver = normalize_expression(clean(call.get("expression"))).rsplit(".", 1)[0]
                receiver_root = receiver.split(".", 1)[0]
                receiver_type = caller.receiver_types.get(receiver_root, receiver)
                name = simple_name(receiver_type)
                if name and name.lower() not in BUILTIN_TYPES:
                    wanted_queries.add(name)
        pending_queries = sorted(wanted_queries - queried)
        if not pending_queries:
            converged = True
            break
        discovered_paths: set[str] = set()
        if temporal_database_path is not None:
            query_results, scan_diagnostics = temporal_identifier_query_paths(
                temporal_database_path, repo_slug=repo_slug, revision=resolved,
                language=language, tree_digest=exact_tree_digest,
                entries=entries, queries=pending_queries,
            )
            temporal_diagnostics = dict(scan_diagnostics)
        else:
            query_results, scan_diagnostics = cached_local_blob_query_paths(
                repo_path, repo_slug, resolved, language, pending_queries,
                cache=cache, available_entries=available_entries,
                verified_source_overrides=source_overrides,
                availability_fingerprint=availability_fingerprint,
            )
        query_scan_blob_count += scan_diagnostics["scanned_blob_count"]
        query_scan_source_bytes += scan_diagnostics["scanned_source_bytes"]
        for query in pending_queries:
            queried.add(query)
            paths, status, cache_hit, error = query_results[query]
            query_cache_hits += int(cache_hit)
            query_status_counts[status] += 1
            if status not in {"ok", "ok_no_matches"}:
                query_errors[query] = f"{status}: {error}"[:2000]
                continue
            if not strict_discovery and len(paths) > max_query_matches:
                query_match_limit[query] = len(paths)
                continue
            discovered_paths.update(path for path in paths if path in entry_by_path)
        new_paths = discovered_paths - loaded_paths
        if not new_paths:
            # Every newly issued query completed and discovered no unparsed
            # source.  The symbol/query fixed point is therefore reached.
            converged = True
            break
        load_paths(new_paths)

    final_index = current_index()
    source_coverage_complete = (
        bool(entries) and len(effective_available_paths) == len(entries)
    )
    reasons: list[str] = []
    if not require_complete_source_coverage:
        reasons.append("targeted_static_discovery_is_conservative")
    elif not source_coverage_complete:
        reasons.append("required_source_coverage_incomplete")
    if require_temporal_index and temporal_diagnostics.get("temporal_index_valid") is not True:
        reasons.append("required_temporal_index_incomplete")
    if unresolved_target_paths:
        reasons.append("target_path_unresolved")
    if unavailable_tree_paths or missing_paths:
        reasons.append("unavailable_revision_source_blobs")
    if query_errors:
        reasons.append("query_failure")
    if query_match_limit:
        reasons.append("query_match_limit")
    if not converged:
        reasons.append("query_iteration_limit")
    if parse_status_counts.get("parser_error") or parse_status_counts.get("parsed_with_recovery"):
        reasons.append("parser_incomplete")
    final_index.targeted_mode = True
    final_index.discovery_incomplete_reasons = sorted(set(reasons))
    return BuildOutcome(
        index=final_index,
        status="targeted_partial_index" if reasons else "targeted_index",
        resolved_revision=resolved,
        diagnostics={
            "requested_revision": requested_revision, "index_mode": "targeted",
            "tree_cache_hit": tree_hit, "tree_files": len(entries),
            "locally_available_git_source_files": len(available_git_paths),
            "verified_target_cache_source_files": len(source_overrides),
            "effective_available_source_files": len(effective_available_paths),
            "unavailable_revision_source_files": len(unavailable_tree_paths),
            "effective_source_file_fraction": (
                len(effective_available_paths) / len(entries) if entries else 0.0
            ),
            "source_coverage_complete": source_coverage_complete,
            "complete_source_coverage_required": require_complete_source_coverage,
            "temporal_index_required": require_temporal_index,
            **temporal_diagnostics,
            "availability_fingerprint": availability_fingerprint,
            "object_availability": availability_diagnostics,
            "target_source_overrides": source_override_diagnostics,
            "parsed_files": len(loaded_paths), "parsed_file_fraction": (
                len(loaded_paths) / len(entries) if entries else 0.0
            ),
            "blob_cache_hits": blob_cache_hits, "blob_cache_misses": blob_cache_misses,
            "query_count": len(queried), "query_cache_hits": query_cache_hits,
            "query_scan_blob_count": query_scan_blob_count,
            "query_scan_source_bytes": query_scan_source_bytes,
            "query_status_counts": dict(sorted(query_status_counts.items())),
            "query_match_limit": query_match_limit,
            "query_errors": query_errors,
            "iterations": iteration,
            "query_fixed_point_converged": converged,
            "strict_query_limits_disabled": strict_discovery,
            "unresolved_target_paths": sorted(set(unresolved_target_paths))[:100],
            "missing_blob_paths_sample": missing_paths[:100],
            "parse_status_counts": dict(sorted(parse_status_counts.items())),
            "function_symbols": len(functions), "class_symbols": len(classes),
            "target_match_status_counts_during_discovery": dict(sorted(target_match_counts.items())),
            "discovery_incomplete_reasons": final_index.discovery_incomplete_reasons,
        },
    )


def snippet_token_hashes(language: str, snippet: str) -> set[str]:
    if not snippet:
        return set()
    if language == "python":
        return {token_hash(normalized_python_tokens(snippet))}
    source = snippet.encode("utf-8", errors="surrogatepass")
    root = TS_PARSERS[language].parse(source).root_node
    candidates = ts_function_candidates(root, source, language)
    hashes = {token_hash(normalized_ts_tokens(root, source))}
    if len(candidates) == 1:
        hashes.update({
            token_hash(candidates[0].normalized_full),
            token_hash(candidates[0].normalized_body),
        })
    return hashes


def normalize_repo_path(value: Any) -> str:
    return clean(value).replace("\\", "/").lstrip("./")


def select_target_function(
    index: RevisionIndex, row: Mapping[str, Any], source_side: str = "faulty",
) -> tuple[FunctionSymbol | None, str, str, int]:
    if clean(row.get("canonical_source_binding_sha256")):
        binding_errors = validate_binding(row)
        if binding_errors:
            return None, CANONICAL_BINDING_INVALID, "; ".join(binding_errors[:5]), 0
        eligibility = clean(row.get("canonical_project_eligibility_status"))
        if eligibility != CANONICAL_PROJECT_ELIGIBLE:
            return None, eligibility, "canonical_project_terminal_eligibility", 0
        path = target_path_for_row(row, source_side)
        candidates = list(index.function_path.get(path, []))
        expected_file_sha = clean(row.get("canonical_source_sha256"))
        expected_file_size = int(row.get("canonical_source_size_bytes"))
        expected_start_line = int(row.get("canonical_matched_entity_start_line"))
        expected_end_line = int(row.get("canonical_matched_entity_end_line"))
        expected_start_byte = int(row.get("canonical_matched_entity_start_byte"))
        expected_end_byte = int(row.get("canonical_matched_entity_end_byte"))
        expected_entity_sha = clean(row.get("canonical_matched_entity_source_sha256"))
        expected_blob = clean(row.get("canonical_source_retrieved_blob_oid")).lower()
        exact = [
            item for item in candidates
            if index.functions[item].file_source_sha256 == expected_file_sha
            and index.functions[item].file_size_bytes == expected_file_size
            and index.functions[item].start_line == expected_start_line
            and index.functions[item].end_line == expected_end_line
            and index.functions[item].start_byte == expected_start_byte
            and index.functions[item].end_byte == expected_end_byte
            and index.functions[item].entity_source_sha256 == expected_entity_sha
            and (not expected_blob or index.functions[item].blob_sha == expected_blob)
        ]
        if len(exact) == 1:
            return (
                index.functions[exact[0]], "matched_exact",
                "canonical_file_sha256+exact_entity_span_sha256", len(candidates),
            )
        if len(exact) > 1:
            return None, "canonical_entity_binding_ambiguous", "duplicate_exact_canonical_binding", len(candidates)
        if not candidates:
            return None, "target_file_not_in_revision", "canonical_exact_path", 0
        return None, "canonical_entity_binding_mismatch", "canonical_file_or_entity_identity", len(candidates)

    if source_side == "fixed":
        path_value = (
            row.get("fixed_candidate_path") or row.get("fixed_path")
            or row.get("path_fixed") or row.get("candidate_path")
            or row.get("path_at_observation") or row.get("path")
        )
    else:
        path_value = row.get("candidate_path") or row.get("path_at_observation") or row.get("path")
    path = normalize_repo_path(path_value)
    candidates = list(index.function_path.get(path, []))
    if not candidates and path:
        suffix_paths = [candidate_path for candidate_path in index.function_path if candidate_path.endswith("/" + path)]
        if len(suffix_paths) == 1:
            path = suffix_paths[0]
            candidates = list(index.function_path[path])
    if not candidates:
        known_path = path in index.known_tree_paths
        unavailable_path = path in index.unavailable_tree_paths
        if not known_path and path:
            known_suffixes = [
                candidate_path for candidate_path in index.known_tree_paths
                if candidate_path.endswith("/" + path)
            ]
            if len(known_suffixes) == 1:
                known_path = True
                unavailable_path = known_suffixes[0] in index.unavailable_tree_paths
        if known_path and unavailable_path:
            return None, "target_source_unavailable", "exact_revision_blob_not_local_and_no_verified_cache", 0
        return None, "target_file_not_in_revision", "path", 0
    requested_q = canonical_name(
        row.get("fixed_entity_qualified_name") if source_side == "fixed" else row.get("matched_entity_qualified_name") or row.get("entity_qualified_name")
    )
    requested_name = clean(
        row.get("fixed_function_name") if source_side == "fixed" else row.get("function_name") or row.get("entity_name")
    )
    target_raw = canonical_name(requested_name)
    target_simple = simple_name(requested_name or requested_q)
    target_class = canonical_name(
        row.get("fixed_class_name") if source_side == "fixed" else requested_class_hint(row)
    )
    snippet = clean(row.get("fixed_code") if source_side == "fixed" else row.get("faulty_code"))
    hashes = snippet_token_hashes(index.language, snippet)

    def decide(pool: Iterable[str], evidence: str) -> tuple[FunctionSymbol | None, str, str, int] | None:
        values = sorted(set(pool))
        if len(values) == 1:
            return index.functions[values[0]], "matched_exact", evidence, len(candidates)
        if len(values) > 1 and hashes:
            exact = [
                function_id for function_id in values
                if index.functions[function_id].full_token_hash in hashes
                or index.functions[function_id].body_token_hash in hashes
            ]
            if len(exact) == 1:
                return index.functions[exact[0]], "matched_exact", evidence + "+exact_tokens", len(candidates)
            if len(exact) > 1:
                return None, "ambiguous_entity", evidence + "+duplicate_exact_tokens", len(candidates)
        if len(values) > 1:
            return None, "ambiguous_entity", evidence, len(candidates)
        return None

    if requested_q:
        result = decide(
            [item for item in candidates if canonical_name(index.functions[item].qualified_name) == requested_q],
            "qualified_name",
        )
        if result:
            return result
        result = decide(
            [item for item in candidates if canonical_name(index.functions[item].qualified_name).endswith("." + requested_q)],
            "relative_qualified_name",
        )
        if result:
            return result
    if target_raw and "." in target_raw:
        result = decide(
            [
                item for item in candidates
                if canonical_name(index.functions[item].qualified_name) == target_raw
                or canonical_name(index.functions[item].qualified_name).endswith("." + target_raw)
            ],
            "qualified_name_from_function_name",
        )
        if result:
            return result
    if target_simple and target_class:
        result = decide(
            [
                item for item in candidates
                if index.functions[item].simple_name == target_simple
                and (
                    canonical_name(index.functions[item].class_q) == target_class
                    or canonical_name(index.functions[item].class_q).endswith("." + target_class)
                    or simple_name(index.functions[item].class_q) == simple_name(target_class)
                )
            ],
            "simple_name+class",
        )
        if result:
            return result
    if hashes:
        result = decide(
            [
                item for item in candidates
                if index.functions[item].full_token_hash in hashes
                or index.functions[item].body_token_hash in hashes
            ],
            "exact_tokens",
        )
        if result:
            return result
    if target_simple:
        result = decide(
            [item for item in candidates if index.functions[item].simple_name == target_simple],
            "unique_simple_name_in_file",
        )
        if result:
            return result
    return None, "entity_not_found", "no_exact_candidate", len(candidates)


def index_incomplete(index: RevisionIndex) -> bool:
    return (
        bool(index.discovery_incomplete_reasons)
        or index.missing_blob_count > 0
        or index.parse_status_counts.get("parser_error", 0) > 0
        or index.parse_status_counts.get("parsed_with_recovery", 0) > 0
        or index.parse_status_counts.get("missing_blob_prerequisite", 0) > 0
        or index.parse_status_counts.get("blob_unavailable", 0) > 0
    )


def project_metrics_for_row(
    row: Mapping[str, Any], outcome: BuildOutcome, source_side: str = "faulty",
) -> dict[str, Any]:
    row_id = clean(row.get("row_id"))
    request_id = extraction_request_id(row, source_side)
    values = {metric: None for metric in PROJECT_METRICS}
    statuses = {metric: outcome.status for metric in PROJECT_METRICS}
    language = (
        outcome.index.language if outcome.index is not None
        else canonical_language(row.get("language"), clean(row.get("path")))
    )
    base = {
        "row_id": row_id, "extraction_request_id": request_id,
        "source_side": source_side, "repo_slug": clean(row.get("repo_slug")),
        "language": language or None,
        "requested_revision": revision_for_row(row, source_side),
        "resolved_revision": outcome.resolved_revision or None,
        "project_index_status": outcome.status,
        "project_index_engine_version": ENGINE_VERSION,
        "matched_entity_qualified_name": None,
        "matched_enclosing_class_qualified_name": None,
        "matched_entity_path": None,
        "matched_entity_blob_sha": None,
        "matched_entity_start_line": None,
        "matched_entity_end_line": None,
        "matched_entity_start_byte": None,
        "matched_entity_end_byte": None,
        "matched_entity_source_sha256": None,
        "source_input_locator": None,
        "source_git_blob_sha": None,
        "source_sha256": None,
        "source_size_bytes": None,
        "canonical_source_binding_sha256": clean(
            row.get("canonical_source_binding_sha256")
        ) or None,
        "canonical_source_selected_extraction_request_id": clean(
            row.get("canonical_source_selected_extraction_request_id")
        ) or None,
        "canonical_project_eligibility_status": clean(
            row.get("canonical_project_eligibility_status")
        ) or None,
        "canonical_source_requested_path": clean(
            row.get("canonical_source_requested_path")
        ) or None,
        "canonical_source_retrieved_resolved_path": clean(
            row.get("canonical_source_retrieved_resolved_path")
        ) or None,
        "canonical_source_requested_revision": clean(
            row.get("canonical_source_requested_revision")
        ) or None,
        "canonical_source_retrieved_resolved_revision": clean(
            row.get("canonical_source_retrieved_resolved_revision")
        ) or None,
        "canonical_source_retrieved_blob_oid": clean(
            row.get("canonical_source_retrieved_blob_oid")
        ) or None,
        "canonical_source_sha256": clean(
            row.get("canonical_source_sha256")
        ) or None,
        "canonical_source_size_bytes": row.get("canonical_source_size_bytes"),
        "canonical_matched_entity_start_line": row.get(
            "canonical_matched_entity_start_line"
        ),
        "canonical_matched_entity_end_line": row.get(
            "canonical_matched_entity_end_line"
        ),
        "canonical_matched_entity_start_byte": row.get(
            "canonical_matched_entity_start_byte"
        ),
        "canonical_matched_entity_end_byte": row.get(
            "canonical_matched_entity_end_byte"
        ),
        "canonical_matched_entity_source_sha256": clean(
            row.get("canonical_matched_entity_source_sha256")
        ) or None,
        "canonical_binding_match_status": None,
    }
    if clean(row.get("canonical_source_binding_sha256")):
        binding_errors = validate_binding(row)
        if binding_errors:
            status = CANONICAL_BINDING_INVALID
            statuses = {metric: status for metric in PROJECT_METRICS}
            return {
                **base, **values, "project_metric_status_map": statuses,
                "entity_match_status": status,
                "project_index_status": "canonical_terminal_prerequisite",
                "canonical_binding_match_status": status,
                "project_index_diagnostics": {
                    **outcome.diagnostics,
                    "canonical_binding_errors": binding_errors[:20],
                    "canonical_source_binding_sha256": clean(
                        row.get("canonical_source_binding_sha256")
                    ),
                },
            }
        eligibility = clean(row.get("canonical_project_eligibility_status"))
        if eligibility != CANONICAL_PROJECT_ELIGIBLE:
            statuses = {metric: eligibility for metric in PROJECT_METRICS}
            return {
                **base, **values, "project_metric_status_map": statuses,
                "entity_match_status": eligibility,
                "project_index_status": "canonical_terminal_prerequisite",
                "canonical_binding_match_status": eligibility,
                "project_index_diagnostics": {
                    **outcome.diagnostics,
                    "canonical_terminal_prerequisite": eligibility,
                    "canonical_source_binding_sha256": clean(
                        row.get("canonical_source_binding_sha256")
                    ),
                },
            }
    if outcome.index is None:
        return {
            **base, **values, "project_metric_status_map": statuses,
            "entity_match_status": "not_attempted_" + outcome.status,
            "project_index_diagnostics": outcome.diagnostics,
        }
    index = outcome.index
    target, match_status, match_evidence, candidate_count = select_target_function(index, row, source_side)
    diagnostics = {
        **outcome.diagnostics, "entity_match_evidence": match_evidence,
        "entity_candidate_count": candidate_count,
    }
    if target is None:
        for metric in PROJECT_METRICS:
            statuses[metric] = match_status
        return {
            **base, **values, "project_metric_status_map": statuses,
            "entity_match_status": match_status,
            "canonical_binding_match_status": (
                match_status if clean(row.get("canonical_source_binding_sha256")) else None
            ),
            "project_index_diagnostics": diagnostics,
        }

    outgoing = index.out_edges.get(target.symbol_id, set())
    incoming = index.in_edges.get(target.symbol_id, set())
    calls = index.call_resolutions.get(target.symbol_id, [])
    outgoing_unresolved = sum(resolution.status == "unresolved" for _, resolution in calls)
    outgoing_ambiguous = sum(resolution.status == "ambiguous" for _, resolution in calls)
    outgoing_external = sum(resolution.status == "external_or_builtin" for _, resolution in calls)
    incoming_ambiguous = len(index.ambiguous_in_candidates.get(target.symbol_id, set()))
    incoming_unresolved_potential: set[str] = set()
    componentreuse_resolved_sites = 0
    componentreuse_ambiguous_sites = 0
    componentreuse_unresolved_potential_sites = 0
    for caller_id, resolutions in index.call_resolutions.items():
        for call, resolution in resolutions:
            if resolution.status == "unresolved" and simple_name(call.get("expression")) == target.simple_name:
                incoming_unresolved_potential.add(caller_id)
            if resolution.resolved == target.symbol_id:
                componentreuse_resolved_sites += 1
            elif resolution.status == "ambiguous" and target.symbol_id in resolution.candidates:
                componentreuse_ambiguous_sites += 1
            elif (
                resolution.status == "unresolved"
                and simple_name(call.get("expression")) == target.simple_name
            ):
                componentreuse_unresolved_potential_sites += 1
    values["product_fan_out"] = len(outgoing)
    values["product_fan_in"] = len(incoming)
    incomplete = index_incomplete(index)
    statuses["product_fan_out"] = (
        "ok_exact_revision" if not incomplete and not outgoing_unresolved and not outgoing_ambiguous
        else "resolved_lower_bound"
    )
    statuses["product_fan_in"] = (
        "ok_exact_revision" if not incomplete and not incoming_ambiguous and not incoming_unresolved_potential
        else "resolved_lower_bound"
    )
    values["product_componentreuse"] = componentreuse_resolved_sites
    statuses["product_componentreuse"] = (
        "ok_exact_revision"
        if not incomplete and not componentreuse_ambiguous_sites
        and not componentreuse_unresolved_potential_sites
        else "resolved_lower_bound"
    )
    diagnostics.update({
        "matched_function_symbol_id": target.symbol_id,
        "matched_entity_qualified_name": target.qualified_name,
        "fan_out_resolved_targets": len(outgoing),
        "fan_out_unresolved_calls": outgoing_unresolved,
        "fan_out_ambiguous_calls": outgoing_ambiguous,
        "fan_out_external_calls": outgoing_external,
        "fan_in_resolved_callers": len(incoming),
        "fan_in_ambiguous_callers": incoming_ambiguous,
        "fan_in_unresolved_potential_callers": len(incoming_unresolved_potential),
        "componentreuse_resolved_call_reference_sites": componentreuse_resolved_sites,
        "componentreuse_ambiguous_call_reference_sites": componentreuse_ambiguous_sites,
        "componentreuse_unresolved_potential_call_reference_sites": componentreuse_unresolved_potential_sites,
        "componentreuse_typedby_policy": "not_applicable_to_function_target",
    })

    if not target.class_q:
        for metric in CLASS_PROJECT_METRICS:
            statuses[metric] = "not_applicable"
    else:
        class_resolution = index.class_for_q(target.class_q, target.path)
        if class_resolution.status != "resolved":
            for metric in CLASS_PROJECT_METRICS:
                statuses[metric] = "ambiguous_class_declaration" if class_resolution.status == "ambiguous" else "class_declaration_not_in_file"
        else:
            class_id = class_resolution.resolved
            class_symbol = index.classes[class_id]
            values["class_countclassderived"] = len(index.derived_by_base.get(class_id, set()))
            derived_ambiguous = 0
            derived_unresolved = 0
            for other_id, resolutions in index.base_resolutions.items():
                if other_id == class_id:
                    continue
                for resolution, raw_base in zip(resolutions, index.classes[other_id].bases):
                    if resolution.status == "ambiguous" and class_id in resolution.candidates:
                        derived_ambiguous += 1
                    elif resolution.status == "unresolved" and simple_name(raw_base) == class_symbol.simple_name:
                        derived_unresolved += 1
            statuses["class_countclassderived"] = (
                "ok_exact_revision" if not incomplete and not derived_ambiguous and not derived_unresolved
                else "resolved_lower_bound"
            )
            depth, depth_incomplete, depth_cycle = index.inheritance_depth(class_id)
            values["class_maxinheritancetree"] = depth
            statuses["class_maxinheritancetree"] = (
                "ok_exact_revision" if not incomplete and not depth_incomplete and not depth_cycle
                else "resolved_lower_bound"
            )
            signatures, methods_incomplete, methods_cycle = index.all_method_signatures(class_id)
            values["class_countdeclmethodall"] = len(signatures)
            statuses["class_countdeclmethodall"] = (
                "ok_exact_revision" if not incomplete and not methods_incomplete and not methods_cycle
                else "resolved_lower_bound"
            )
            (
                coupled, unresolved_types, ambiguous_types,
                coupling_resolution,
            ) = index.class_coupling(class_id)
            values["class_countclasscoupled"] = len(coupled)
            statuses["class_countclasscoupled"] = (
                "ok_exact_revision" if not incomplete and not unresolved_types and not ambiguous_types
                else "resolved_lower_bound"
            )
            diagnostics.update({
                "matched_class_symbol_id": class_id,
                "matched_class_qualified_name": class_symbol.qualified_name,
                "derived_ambiguous_count": derived_ambiguous,
                "derived_unresolved_potential_count": derived_unresolved,
                "inheritance_cycle": depth_cycle,
                "inherited_method_cycle": methods_cycle,
                "coupled_project_class_ids": sorted(coupled),
                "coupling_unresolved_type_refs": unresolved_types[:100],
                "coupling_unresolved_reference_count": len(unresolved_types),
                "coupling_ambiguous_type_ref_count": ambiguous_types,
                "coupling_resolution_coverage": coupling_resolution,
            })
    return {
        **base, **values, "project_metric_status_map": statuses,
        "entity_match_status": match_status,
        "matched_entity_qualified_name": target.qualified_name,
        "matched_enclosing_class_qualified_name": target.class_q or None,
        "matched_entity_path": target.path,
        "matched_entity_blob_sha": target.blob_sha,
        "matched_entity_start_line": target.start_line,
        "matched_entity_end_line": target.end_line,
        "matched_entity_start_byte": target.start_byte,
        "matched_entity_end_byte": target.end_byte,
        "matched_entity_source_sha256": target.entity_source_sha256,
        "source_input_locator": (
            f"git:{index.repo_slug}@{index.revision}:{target.path}"
        ),
        "source_git_blob_sha": target.blob_sha,
        "source_sha256": target.file_source_sha256,
        "source_size_bytes": target.file_size_bytes,
        "canonical_binding_match_status": (
            "matched_exact_file_entity_identity"
            if clean(row.get("canonical_source_binding_sha256")) else None
        ),
        "project_index_diagnostics": diagnostics,
    }


def revision_for_row(row: Mapping[str, Any], source_side: str) -> str:
    canonical_revision = clean(row.get("canonical_source_requested_revision"))
    if canonical_revision:
        return canonical_revision
    if source_side == "fixed":
        return clean(row.get("fixed_revision") or row.get("fixed_commit") or row.get("fixing_commit_sha"))
    return clean(row.get("faulty_revision") or row.get("observation_commit"))


def load_repository_status(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path).fillna("")
    return {str(row["repo_slug"]).lower(): row for row in frame.to_dict(orient="records")}


def repository_path_for(row: Mapping[str, Any], repositories: Mapping[str, Mapping[str, Any]]) -> Path | None:
    explicit = clean(row.get("repo_cache_path"))
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = EXPERIMENT / path
        return path.resolve() if path.exists() else None
    slug = clean(row.get("repo_slug")).lower()
    record = repositories.get(slug)
    if not record or clean(record.get("status")) not in {"cloned", "cached_verified"}:
        return None
    value = clean(record.get("repo_cache_path"))
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = EXPERIMENT / path
    return path.resolve() if path.exists() else None


def read_completed(output_dir: Path) -> set[tuple[str, str]]:
    result: set[tuple[str, str]] = set()
    for path in sorted(output_dir.glob("part-*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    result.add((
                        clean(row.get("extraction_request_id") or row.get("row_id")),
                        clean(row.get("source_side")) or "faulty",
                    ))
    return result


def run_signature(
    input_path: Path, repository_status: Path, source_side: str,
    allow_promisor_fetch: bool, index_mode: str = "targeted",
    targeted_max_query_matches: int = 5000,
    targeted_max_iterations: int = 8,
    require_complete_source_coverage: bool = False,
    source_coverage_manifest: Path | None = None,
    temporal_index_manifest: Path | None = None,
) -> dict[str, Any]:
    return {
        "input_sha256": sha256_file(input_path),
        "repository_status_sha256": sha256_file(repository_status) if repository_status.is_file() else None,
        "source_side": source_side,
        "allow_promisor_fetch": allow_promisor_fetch,
        "index_mode": index_mode,
        "targeted_max_query_matches": targeted_max_query_matches,
        "targeted_max_iterations": targeted_max_iterations,
        "require_complete_source_coverage": require_complete_source_coverage,
        "source_coverage_manifest_sha256": (
            sha256_file(source_coverage_manifest)
            if source_coverage_manifest is not None else None
        ),
        "temporal_index_manifest_sha256": (
            sha256_file(temporal_index_manifest)
            if temporal_index_manifest is not None else None
        ),
        "contracts": {
            str(CONTRACT_PATH): sha256_file(CONTRACT_PATH),
            str(SEMANTICS_PATH): sha256_file(SEMANTICS_PATH),
            str(PROJECT_SEMANTICS_PATH): sha256_file(PROJECT_SEMANTICS_PATH),
        },
        "implementation": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(Path(__file__).with_name("custom_static_metrics.py")): sha256_file(Path(__file__).with_name("custom_static_metrics.py")),
        },
    }


def validate_source_coverage_manifest(
    path: Path, *, input_path: Path, repository_status: Path, source_side: str,
) -> dict[str, Any]:
    """Validate the prefetch proof for one immutable project request shard."""
    value = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if value.get("engine") != "project_source_coverage":
        errors.append("source coverage engine mismatch")
    if value.get("complete") is not True or value.get("source_coverage_complete") is not True:
        errors.append("source coverage manifest is not complete")
    if value.get("source_side") != source_side:
        errors.append("source coverage side mismatch")
    if value.get("full_pass") is not True or value.get("candidate_run") is not False:
        errors.append("source coverage is not an unbounded production pass")
    repository_access = value.get("repository_access", {})
    if Path(str(repository_access.get("lock_path", ""))).resolve() != (
        DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        errors.append("source coverage did not use the canonical repository lock")
    if int(value.get("unavailable_prerequisite_rows", -1)) != 0:
        errors.append("source coverage retains unavailable prerequisites")
    if int(value.get("final_missing_source_blob_path_occurrences", -1)) != 0:
        errors.append("source coverage manifest retains missing blob paths")
    if int(value.get("final_incomplete_revision_groups", -1)) != 0:
        errors.append("source coverage manifest retains incomplete groups")
    expected_inputs = {
        (Path(str(item.get("path", ""))).resolve(), str(item.get("sha256", "")))
        for item in value.get("inputs", {}).get("request_shards", [])
    }
    actual_input = (input_path.resolve(), sha256_file(input_path))
    partition_validation = value.get("production_partition_validation")
    canonical_record = (
        partition_validation.get("canonical_project_requests", {})
        if isinstance(partition_validation, Mapping) else {}
    )
    canonical_input = (
        Path(str(canonical_record.get("path", ""))).resolve(),
        str(canonical_record.get("sha256", "")),
    )
    exact_canonical_input = actual_input == canonical_input
    if isinstance(partition_validation, Mapping):
        if partition_validation.get("valid") is not True:
            errors.append("source coverage production partition proof is invalid")
        partition_manifest_record = partition_validation.get("partition_manifest", {})
        partition_manifest_path = Path(str(partition_manifest_record.get("path", "")))
        if (
            not partition_manifest_path.is_file()
            or sha256_file(partition_manifest_path)
            != partition_manifest_record.get("sha256")
        ):
            errors.append("source coverage partition manifest is absent or changed")
        else:
            partition_manifest = json.loads(
                partition_manifest_path.read_text(encoding="utf-8")
            )
            partition_inputs = {
                (
                    Path(str(item.get("path", ""))).resolve(),
                    str(item.get("sha256", "")),
                )
                for item in partition_manifest.get("shards", [])
            }
            if partition_inputs != expected_inputs:
                errors.append("source coverage request shards differ from partition proof")
            if canonical_record.get("sha256") != partition_manifest.get("input", {}).get(
                "sha256"
            ):
                errors.append("source coverage canonical request differs from partition proof")
    canonical_path = canonical_input[0]
    canonical_rows: list[dict[str, Any]] = []
    if (
        not canonical_path.is_file()
        or cached_immutable_file_sha256(canonical_path) != canonical_input[1]
    ):
        errors.append("source coverage canonical project request is absent or changed")
    else:
        canonical_rows = list(iter_input(canonical_path))
        binding_errors = validate_canonical_project_requests(
            canonical_rows, source_side=source_side,
        )
        if binding_errors:
            errors.append("source coverage canonical bindings are invalid")
        terminal_counts = Counter(
            status for row in canonical_rows
            if (status := canonical_terminal_status(row)) is not None
        )
        if int(value.get("input_rows", -1)) != len(canonical_rows):
            errors.append("source coverage canonical request row count differs")
        if int(value.get("canonical_terminal_prerequisite_rows", -1)) != sum(
            terminal_counts.values()
        ):
            errors.append("source coverage canonical terminal row count differs")
        if value.get("canonical_terminal_status_counts") != dict(
            sorted(terminal_counts.items())
        ):
            errors.append("source coverage canonical terminal statuses differ")
    if actual_input not in expected_inputs and not exact_canonical_input:
        errors.append(
            "project request is neither the exact canonical table nor a hash-bound partition shard"
        )

    if value.get("coverage_backend") == "cross_side_merkle_blob_union":
        union_record = value.get("inputs", {}).get("blob_union_manifest", {})
        union_path = Path(str(union_record.get("path", "")))
        if (
            not union_path.is_file()
            or sha256_file(union_path) != union_record.get("sha256")
        ):
            errors.append("cross-side blob-union proof is absent or changed")
        else:
            union = json.loads(union_path.read_text(encoding="utf-8"))
            if (
                union.get("engine") != "project_blob_union_inventory"
                or union.get("complete") is not True
                or union.get("full_pass") is not True
                or union.get("candidate_run") is not False
                or set(map(str, union.get("population_sides", [])))
                != {"faulty", "fixed"}
                or int(union.get("repository_failure_count", -1)) != 0
                or int(union.get("final_missing_blob_oid_count_sum_per_repository", -1))
                != 0
            ):
                errors.append("cross-side blob-union proof is incomplete")
            union_builder = Path(__file__).with_name(
                "project_blob_union_inventory.py"
            )
            if union.get("implementation", {}).get(
                str(union_builder)
            ) != sha256_file(union_builder):
                errors.append("cross-side blob-union implementation changed")
            union_contract = union.get("contract", {})
            pipeline_contract = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
            if (
                Path(str(union_contract.get("path", ""))).resolve()
                != pipeline_contract.resolve()
                or clean(union_contract.get("sha256"))
                != sha256_file(pipeline_contract)
            ):
                errors.append("cross-side blob-union contract changed")
            union_repositories = union.get("repositories", [])
            if int(union.get("repository_count", -1)) != len(union_repositories):
                errors.append("cross-side blob-union repository cardinality differs")
            for repository in union_repositories:
                database = repository.get("database", {})
                database_path = Path(str(database.get("path", "")))
                if (
                    repository.get("complete") is not True
                    or not database_path.is_file()
                    or cached_immutable_file_sha256(database_path)
                    != clean(database.get("sha256"))
                ):
                    errors.append(
                        "cross-side blob-union repository proof is absent, changed, or incomplete"
                    )
                    break
            populations = {
                clean(item.get("source_side")): item
                for item in union.get("inputs", {}).get("populations", [])
            }
            union_population = populations.get(source_side, {})
            union_shards = {
                (
                    Path(str(item.get("path", ""))).resolve(),
                    str(item.get("sha256", "")),
                )
                for item in union_population.get("request_shards", [])
            }
            if union_shards != expected_inputs:
                errors.append("cross-side blob-union population differs from coverage shards")
            union_canonical = union_population.get("canonical_project_requests", {})
            if (
                Path(str(union_canonical.get("path", ""))).resolve()
                != canonical_input[0]
                or clean(union_canonical.get("sha256")) != canonical_input[1]
            ):
                errors.append("cross-side blob-union canonical request binding differs")
    repository_record = value.get("inputs", {}).get("repository_status", {})
    if (
        Path(str(repository_record.get("path", ""))).resolve() != repository_status.resolve()
        or repository_record.get("sha256") != sha256_file(repository_status)
    ):
        errors.append("repository status differs from source coverage proof")
    coverage_builder = Path(__file__).with_name(
        "project_blob_union_inventory.py"
        if value.get("coverage_backend") == "cross_side_merkle_blob_union"
        else "project_source_coverage.py"
    )
    if value.get("implementation", {}).get(
        str(coverage_builder)
    ) != sha256_file(coverage_builder):
        errors.append("source coverage implementation changed")
    coverage_contract = value.get("contract", {})
    pipeline_contract = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
    if (
        Path(str(coverage_contract.get("path", ""))).resolve()
        != pipeline_contract.resolve()
        or clean(coverage_contract.get("sha256")) != sha256_file(pipeline_contract)
    ):
        errors.append("source coverage contract changed")
    for output in value.get("outputs", {}).values():
        output_path = Path(str(output.get("path", "")))
        if not output_path.is_file() or sha256_file(output_path) != output.get("sha256"):
            errors.append(f"source coverage output missing/changed: {output_path}")
    project_record = value.get("project_engine", {})
    if project_record.get(str(SCRIPT)) != sha256_file(SCRIPT):
        errors.append("project engine changed after source coverage proof")
    if errors:
        raise ValueError("invalid source coverage manifest: " + "; ".join(errors[:20]))
    return value


def validate_temporal_index_manifest(
    path: Path, *, input_path: Path, source_coverage_manifest: Path,
    source_side: str,
) -> tuple[dict[str, Any], dict[tuple[str, str], Path]]:
    """Validate the immutable repo/language blob-union index proof."""
    value = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if value.get("engine") != "repository_temporal_source_index":
        errors.append("temporal index engine mismatch")
    if value.get("complete") is not True:
        errors.append("temporal index manifest is not complete")
    if value.get("full_pass") is not True or value.get("candidate_run") is not False:
        errors.append("temporal index is not an unbounded production pass")
    if value.get("source_side") != source_side:
        errors.append("temporal index side mismatch")
    if value.get("project_engine_version") != ENGINE_VERSION:
        errors.append("temporal index project engine version mismatch")
    if value.get("temporal_index_schema_version") != TEMPORAL_INDEX_SCHEMA_VERSION:
        errors.append("temporal index schema version mismatch")
    repository_access = value.get("repository_access", {})
    if Path(str(repository_access.get("lock_path", ""))).resolve() != (
        DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        errors.append("temporal index did not use the canonical repository lock")
    coverage_record = value.get("inputs", {}).get("source_coverage_manifest", {})
    if (
        Path(str(coverage_record.get("path", ""))).resolve()
        != source_coverage_manifest.resolve()
        or coverage_record.get("sha256") != sha256_file(source_coverage_manifest)
    ):
        errors.append("temporal index source coverage proof differs")
    expected_inputs = {
        (Path(str(item.get("path", ""))).resolve(), str(item.get("sha256", "")))
        for item in value.get("inputs", {}).get("request_shards", [])
    }
    exact_input_member = (
        input_path.resolve(), sha256_file(input_path)
    ) in expected_inputs
    canonical_record = value.get("inputs", {}).get("canonical_project_requests", {})
    canonical_input = (
        Path(str(canonical_record.get("path", ""))).resolve(),
        clean(canonical_record.get("sha256")),
    )
    coverage_value = json.loads(source_coverage_manifest.read_text(encoding="utf-8"))
    coverage_canonical_record = (
        coverage_value.get("production_partition_validation", {})
        .get("canonical_project_requests", {})
    )
    coverage_canonical = (
        Path(str(coverage_canonical_record.get("path", ""))).resolve(),
        clean(coverage_canonical_record.get("sha256")),
    )
    if canonical_input != coverage_canonical:
        errors.append("temporal canonical request differs from source coverage proof")
    canonical_path = canonical_input[0]
    canonical_rows: list[dict[str, Any]] = []
    if (
        not canonical_path.is_file()
        or cached_immutable_file_sha256(canonical_path) != canonical_input[1]
    ):
        errors.append("temporal canonical project request is absent or changed")
    else:
        canonical_rows = list(iter_input(canonical_path))
        binding_errors = validate_canonical_project_requests(
            canonical_rows, source_side=source_side,
        )
        if binding_errors:
            errors.append("temporal canonical project bindings are invalid")
        terminal_counts = Counter(
            status for row in canonical_rows
            if (status := canonical_terminal_status(row)) is not None
        )
        if int(value.get("input_rows", -1)) != len(canonical_rows):
            errors.append("temporal canonical request row count differs")
        if int(value.get("canonical_terminal_prerequisite_rows", -1)) != sum(
            terminal_counts.values()
        ):
            errors.append("temporal canonical terminal row count differs")
        if value.get("canonical_terminal_status_counts") != dict(
            sorted(terminal_counts.items())
        ):
            errors.append("temporal canonical terminal statuses differ")
    exact_canonical_input = (
        input_path.resolve(), sha256_file(input_path)
    ) == canonical_input
    if not exact_input_member and not exact_canonical_input:
        errors.append(
            "project request is neither the temporal canonical table nor a hash-bound partition shard"
        )
    partition_record = value.get("inputs", {}).get("partition_manifest", {})
    partition_path = Path(str(partition_record.get("path", "")))
    if (
        not partition_path.is_file()
        or cached_immutable_file_sha256(partition_path)
        != clean(partition_record.get("sha256"))
    ):
        errors.append("temporal partition manifest is absent or changed")
    else:
        partition = json.loads(partition_path.read_text(encoding="utf-8"))
        partition_inputs = {
            (
                Path(str(item.get("path", ""))).resolve(),
                clean(item.get("sha256")),
            )
            for item in partition.get("shards", [])
        }
        if partition_inputs != expected_inputs:
            errors.append("temporal request shards differ from partition proof")
        if clean(partition.get("input", {}).get("sha256")) != canonical_input[1]:
            errors.append("temporal partition canonical input differs")
    if value.get("partition_validation", {}).get("valid") is not True:
        errors.append("temporal production partition validation is invalid")
    repository_record = value.get("inputs", {}).get("repository_status", {})
    repository_path = Path(str(repository_record.get("path", "")))
    if (
        not repository_path.is_file()
        or cached_immutable_file_sha256(repository_path)
        != clean(repository_record.get("sha256"))
    ):
        errors.append("temporal repository status is absent or changed")
    implementation = value.get("implementation", {})
    if implementation.get(str(SCRIPT)) != sha256_file(SCRIPT):
        errors.append("project engine changed after temporal index build")
    temporal_builder = Path(__file__).with_name("build_project_temporal_index.py")
    if implementation.get(str(temporal_builder)) != sha256_file(temporal_builder):
        errors.append("temporal-index builder changed after temporal index build")
    contracts = value.get("contracts", {})
    expected_contracts = (
        EXPERIMENT / "config/metric_pipeline_artifacts.yaml",
        CONTRACT_PATH,
        SEMANTICS_PATH,
        PROJECT_SEMANTICS_PATH,
    )
    for contract in expected_contracts:
        if contracts.get(str(contract)) != sha256_file(contract):
            errors.append(f"temporal-index contract changed: {contract.name}")
    mapping: dict[tuple[str, str], Path] = {}
    for item in value.get("indexes", []):
        key = (clean(item.get("repo_slug")).lower(), clean(item.get("language")))
        database = item.get("database", {})
        database_path = Path(str(database.get("path", "")))
        if not key[0] or not key[1]:
            errors.append("temporal index has blank repo/language key")
            continue
        if key in mapping:
            errors.append(f"duplicate temporal index key: {key}")
            continue
        if item.get("complete") is not True:
            errors.append(f"temporal index job incomplete: {key}")
        if item.get("blob_fact_cache_identity") != blob_fact_cache_identity(key[1]):
            errors.append(f"temporal index job has stale blob facts: {key}")
        job_implementation = item.get("implementation", {})
        if (
            job_implementation.get(str(SCRIPT)) != sha256_file(SCRIPT)
            or job_implementation.get(str(temporal_builder)) != sha256_file(temporal_builder)
        ):
            errors.append(f"temporal index job implementation changed: {key}")
        if not database_path.is_file() or sha256_file(database_path) != database.get("sha256"):
            errors.append(f"temporal index database missing/changed: {key}")
        else:
            mapping[key] = database_path.resolve()
    if int(value.get("selected_repo_language_index_count", -1)) != len(mapping):
        errors.append("temporal index job cardinality mismatch")
    if int(value.get("job_failure_count", -1)) != 0:
        errors.append("temporal index manifest retains job failures")
    if canonical_rows:
        requested_keys = {
            (
                clean(row.get("repo_slug")).lower(),
                canonical_language(row.get("language"), clean(row.get("path"))),
            )
            for row in canonical_rows
            if canonical_terminal_status(row) is None
        }
        missing_keys = sorted(requested_keys - set(mapping))
        if missing_keys:
            errors.append(
                "project request contains repo/language keys absent from temporal index: "
                + repr(missing_keys[:5])
            )
        unexpected_keys = sorted(set(mapping) - requested_keys)
        if unexpected_keys:
            errors.append(
                "temporal index contains repo/language keys outside canonical requests: "
                + repr(unexpected_keys[:5])
            )
    if errors:
        raise ValueError("invalid temporal index manifest: " + "; ".join(errors[:20]))
    return value, mapping


def validate_output_compatibility(output_dir: Path, signature: Mapping[str, Any], resume: bool) -> None:
    parts = sorted(output_dir.glob("part-*.jsonl"))
    manifests = sorted(output_dir.glob("run-*.manifest.json"))
    if not parts:
        return
    if not resume:
        raise RuntimeError("project output directory is nonempty; use --resume or a new directory")
    if not manifests:
        raise RuntimeError("project shards have no provenance manifest")
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        observed = {key: manifest.get("signature", {}).get(key) for key in signature}
        if observed != dict(signature):
            raise RuntimeError(f"resume provenance mismatch in {path}; use a new output directory")


def group_requests(
    rows: Sequence[dict[str, Any]], repositories: Mapping[str, Mapping[str, Any]],
    source_side: str,
) -> tuple[dict[tuple[str, str, str, str], list[dict[str, Any]]], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    unavailable: list[dict[str, Any]] = []
    for row in rows:
        language = canonical_language(row.get("language"), clean(row.get("path")))
        slug = clean(row.get("repo_slug")).lower()
        revision = revision_for_row(row, source_side)
        repo_path = repository_path_for(row, repositories)
        if not language or not slug or not revision or repo_path is None:
            unavailable.append(row)
            continue
        groups[(slug, revision, language, str(repo_path))].append(row)
    return groups, unavailable


def canonical_terminal_status(row: Mapping[str, Any]) -> str | None:
    """Return an attested terminal status, or None for an eligible/legacy row."""
    if not clean(row.get("canonical_source_binding_sha256")):
        return None
    if validate_binding(row):
        return None
    status = clean(row.get("canonical_project_eligibility_status"))
    return status if status != CANONICAL_PROJECT_ELIGIBLE else None


def validate_canonical_project_requests(
    rows: Sequence[Mapping[str, Any]], *, source_side: str,
) -> list[dict[str, Any]]:
    """Validate every post-selection request before a production proof/run."""
    errors: list[dict[str, Any]] = []
    for row in rows:
        messages = validate_binding(row)
        if clean(row.get("canonical_source_side")) != source_side:
            messages.append("canonical binding side differs from requested population")
        for message in messages:
            errors.append({
                "row_id": clean(row.get("row_id")),
                "extraction_request_id": extraction_request_id(row, source_side),
                "error": message,
            })
    return errors


def split_project_request_prerequisites(
    rows: Sequence[dict[str, Any]],
    repositories: Mapping[str, Mapping[str, Any]], source_side: str,
) -> tuple[
    dict[tuple[str, str, str, str], list[dict[str, Any]]],
    list[dict[str, Any]], list[dict[str, Any]],
]:
    """Separate exact-index work, unattested failures, and attested terminals."""
    eligible: list[dict[str, Any]] = []
    terminal: list[dict[str, Any]] = []
    for row in rows:
        status = canonical_terminal_status(row)
        (terminal if status is not None else eligible).append(row)
    groups, unavailable = group_requests(eligible, repositories, source_side)
    return groups, unavailable, terminal


def preflight_report(
    rows: Sequence[dict[str, Any]], groups: Mapping[tuple[str, str, str, str], Sequence[dict[str, Any]]],
    unavailable: Sequence[dict[str, Any]], source_side: str,
    index_mode: str = "targeted",
) -> dict[str, Any]:
    revisions_by_repo: dict[str, set[str]] = defaultdict(set)
    languages: Counter[str] = Counter()
    for slug, revision, language, _ in groups:
        revisions_by_repo[slug].add(revision)
        languages[language] += 1
    canonical_counts = Counter(clean(row.get("row_id")) for row in rows)
    return {
        "schema_version": 1, "created_at_utc": utc_now(),
        "source_side": source_side, "input_rows": len(rows),
        "index_mode": index_mode,
        "available_revision_groups": len(groups),
        "available_repositories": len(revisions_by_repo),
        "distinct_requested_revisions": sum(len(values) for values in revisions_by_repo.values()),
        "revision_groups_by_language": dict(sorted(languages.items())),
        "unavailable_prerequisite_rows": len(unavailable),
        "caret_parent_refs": sum("^" in revision for _, revision, _, _ in groups),
        "canonical_row_ids_with_multiple_candidates": sum(count > 1 for count in canonical_counts.values()),
        "max_candidates_for_one_row_id": max(canonical_counts.values(), default=0),
        "strategy": {
            "exact_revision": True,
            "tree_cache": "one language-filtered Git tree manifest per repo/revision/language",
            "blob_cache": "one parser fact object per immutable blob/language/engine version",
            "assembly": (
                "target file plus exact-revision grep-discovered declaration/reference files"
                if index_mode == "targeted"
                else "symbol/call/inheritance graph assembled from every language file in exact revision tree"
            ),
            "query_cache": "one repo/revision/language/exact-word result per targeted query",
            "network_default": "Git lazy fetch disabled; missing blobs are prerequisites",
        },
    }


def run_cli(args: argparse.Namespace) -> dict[str, Any]:
    input_path = Path(args.input).resolve()
    repository_status_path = Path(args.repository_status).resolve()
    source_coverage_manifest_path = (
        Path(args.source_coverage_manifest).resolve()
        if args.source_coverage_manifest else None
    )
    coverage_proof: dict[str, Any] | None = None
    temporal_index_manifest_path = (
        Path(args.temporal_index_manifest).resolve()
        if args.temporal_index_manifest else None
    )
    temporal_proof: dict[str, Any] | None = None
    temporal_databases: dict[tuple[str, str], Path] = {}
    if args.require_complete_source_coverage:
        if source_coverage_manifest_path is None or not source_coverage_manifest_path.is_file():
            raise ValueError(
                "--require-complete-source-coverage requires --source-coverage-manifest"
            )
        coverage_proof = validate_source_coverage_manifest(
            source_coverage_manifest_path, input_path=input_path,
            repository_status=repository_status_path, source_side=args.source_side,
        )
    if args.require_temporal_index:
        if not args.require_complete_source_coverage:
            raise ValueError("--require-temporal-index also requires complete source coverage")
        if temporal_index_manifest_path is None or not temporal_index_manifest_path.is_file():
            raise ValueError("--require-temporal-index requires --temporal-index-manifest")
        assert source_coverage_manifest_path is not None
        temporal_proof, temporal_databases = validate_temporal_index_manifest(
            temporal_index_manifest_path, input_path=input_path,
            source_coverage_manifest=source_coverage_manifest_path,
            source_side=args.source_side,
        )
    rows = list(iter_input(input_path))
    if args.repo_slug:
        wanted = {value.lower() for value in args.repo_slug}
        rows = [row for row in rows if clean(row.get("repo_slug")).lower() in wanted]
    strict_population = bool(
        args.full_pass or args.require_complete_source_coverage
        or args.require_temporal_index
    )
    if strict_population:
        binding_errors = validate_canonical_project_requests(
            rows, source_side=args.source_side,
        )
        if binding_errors:
            raise ValueError(
                "canonical project request binding validation failed: "
                + json.dumps(binding_errors[:10], sort_keys=True)
            )
    repositories = load_repository_status(repository_status_path)
    groups, unavailable, canonical_terminal = split_project_request_prerequisites(
        rows, repositories, args.source_side,
    )
    ordered_groups = sorted(groups)
    report = preflight_report(rows, groups, unavailable, args.source_side, args.index_mode)
    report["canonical_terminal_prerequisite_rows"] = len(canonical_terminal)
    report["canonical_terminal_status_counts"] = dict(sorted(Counter(
        canonical_terminal_status(row) for row in canonical_terminal
    ).items()))
    if args.preflight_report:
        report_path = Path(args.preflight_report).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.preflight_only:
        return {"preflight": report, "preflight_report": str(Path(args.preflight_report).resolve()) if args.preflight_report else None}
    if args.limit_revisions is None and not args.full_pass:
        raise RuntimeError(
            f"refusing an unbounded {len(groups)}-revision project pass; use "
            "--limit-revisions for a candidate run or --full-pass after the "
            "repository/blob prerequisites and capacity plan are approved"
        )

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve()
    signature = run_signature(
        input_path, repository_status_path, args.source_side,
        args.allow_promisor_fetch, args.index_mode,
        args.targeted_max_query_matches, args.targeted_max_iterations,
        args.require_complete_source_coverage, source_coverage_manifest_path,
        temporal_index_manifest_path,
    )
    signature_sha256 = sha256_bytes(
        json.dumps(signature, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    validate_output_compatibility(output_dir, signature, args.resume)
    completed = read_completed(output_dir) if args.resume else set()
    existing_parts = sorted(output_dir.glob("part-*.jsonl"))
    next_part = max([int(path.stem.rsplit("-", 1)[-1]) for path in existing_parts] or [-1]) + 1
    selected_groups = ordered_groups[args.start_group:]
    if args.limit_revisions is not None:
        selected_groups = selected_groups[:args.limit_revisions]
    buffer: list[dict[str, Any]] = []
    generated: list[dict[str, Any]] = []
    processed = skipped = internal_errors = 0
    group_statuses: Counter[str] = Counter()
    coverage_incomplete_groups = 0
    temporal_incomplete_groups = 0

    def flush() -> None:
        nonlocal buffer, next_part
        if not buffer:
            return
        path = output_dir / f"part-{next_part:06d}.jsonl"
        checksum = atomic_jsonl(path, buffer)
        generated.append({"path": str(path), "rows": len(buffer), "sha256": checksum})
        buffer = []
        next_part += 1

    for key in selected_groups:
        slug, revision, language, repo_path_text = key
        pending = [
            row for row in groups[key]
            if (extraction_request_id(row, args.source_side), args.source_side) not in completed
        ]
        skipped += len(groups[key]) - len(pending)
        if not pending:
            continue
        if args.index_mode == "targeted":
            outcome = build_targeted_revision_index(
                repo_path=Path(repo_path_text), repo_slug=slug,
                requested_revision=revision, language=language,
                rows=pending, source_side=args.source_side,
                cache=cache_dir, allow_promisor_fetch=args.allow_promisor_fetch,
                max_query_matches=args.targeted_max_query_matches,
                max_iterations=args.targeted_max_iterations,
                require_complete_source_coverage=args.require_complete_source_coverage,
                temporal_database_path=temporal_databases.get((slug, language)),
                require_temporal_index=args.require_temporal_index,
            )
        else:
            outcome = build_revision_index(
                repo_path=Path(repo_path_text), repo_slug=slug,
                requested_revision=revision, language=language,
                cache=cache_dir, allow_promisor_fetch=args.allow_promisor_fetch,
            )
        group_statuses[outcome.status] += 1
        if (
            args.require_complete_source_coverage
            and outcome.diagnostics.get("source_coverage_complete") is not True
        ):
            coverage_incomplete_groups += 1
        if (
            args.require_temporal_index
            and outcome.diagnostics.get("temporal_index_valid") is not True
        ):
            temporal_incomplete_groups += 1
        for row in pending:
            try:
                result = project_metrics_for_row(row, outcome, args.source_side)
            except Exception as exc:
                internal_errors += 1
                statuses = {metric: "extractor_internal_error" for metric in PROJECT_METRICS}
                result = {
                    "row_id": clean(row.get("row_id")),
                    "extraction_request_id": extraction_request_id(row, args.source_side),
                    "source_side": args.source_side, "repo_slug": slug,
                    "requested_revision": revision, "resolved_revision": outcome.resolved_revision or None,
                    **{metric: None for metric in PROJECT_METRICS},
                    "project_metric_status_map": statuses,
                    "entity_match_status": "extractor_internal_error",
                    "project_index_status": "extractor_internal_error",
                    "project_index_engine_version": ENGINE_VERSION,
                    "project_index_diagnostics": {"exception_type": type(exc).__name__, "exception": str(exc)},
                }
            result["project_run_signature_sha256"] = signature_sha256
            buffer.append(result)
            processed += 1
            if len(buffer) >= args.shard_size:
                flush()
    # Preserve prerequisite failures for selected unavailable rows only when no
    # group filter was requested; this makes coverage gaps row-explicit.
    if args.start_group == 0 and args.limit_revisions is None:
        for row in unavailable:
            request_key = (extraction_request_id(row, args.source_side), args.source_side)
            if request_key in completed:
                skipped += 1
                continue
            reason = "repository_unavailable"
            if not revision_for_row(row, args.source_side):
                reason = "revision_unresolved"
            outcome = BuildOutcome(None, reason, "", {"repo_slug": clean(row.get("repo_slug"))})
            result = project_metrics_for_row(row, outcome, args.source_side)
            result["project_run_signature_sha256"] = signature_sha256
            buffer.append(result)
            processed += 1
            if len(buffer) >= args.shard_size:
                flush()
        for row in canonical_terminal:
            request_key = (extraction_request_id(row, args.source_side), args.source_side)
            if request_key in completed:
                skipped += 1
                continue
            terminal_status = canonical_terminal_status(row)
            assert terminal_status is not None
            outcome = BuildOutcome(
                None, "canonical_terminal_prerequisite", "",
                {"canonical_terminal_prerequisite": terminal_status},
            )
            result = project_metrics_for_row(row, outcome, args.source_side)
            result["project_run_signature_sha256"] = signature_sha256
            buffer.append(result)
            processed += 1
            if len(buffer) >= args.shard_size:
                flush()
    flush()
    manifest = {
        "schema_version": 1, "engine": "custom_project_index",
        "engine_version": ENGINE_VERSION, "created_at_utc": utc_now(),
        "signature": signature,
        "signature_sha256": signature_sha256,
        "input": {"path": str(input_path), "rows": len(rows)},
        "repository_status": str(repository_status_path),
        "selection": {
            "start_group": args.start_group, "limit_revisions": args.limit_revisions,
            "repo_slug": args.repo_slug, "index_mode": args.index_mode,
            "targeted_max_query_matches": args.targeted_max_query_matches,
            "targeted_max_iterations": args.targeted_max_iterations,
        },
        "preflight": report, "rows_processed": processed,
        "rows_skipped_completed": skipped, "rows_internal_error": internal_errors,
        "canonical_terminal_prerequisite_rows": len(canonical_terminal),
        "revision_group_statuses": dict(sorted(group_statuses.items())),
        "complete_source_coverage_required": bool(args.require_complete_source_coverage),
        "source_coverage_incomplete_group_count": coverage_incomplete_groups,
        "temporal_index_required": bool(args.require_temporal_index),
        "temporal_index_manifest": (
            {"path": str(temporal_index_manifest_path),
             "sha256": sha256_file(temporal_index_manifest_path)}
            if temporal_index_manifest_path else None
        ),
        "temporal_index_count": len(temporal_databases),
        "temporal_index_incomplete_group_count": temporal_incomplete_groups,
        "source_coverage_manifest": (
            {"path": str(source_coverage_manifest_path),
             "sha256": sha256_file(source_coverage_manifest_path)}
            if source_coverage_manifest_path else None
        ),
        "generated_shards": generated,
        "runtime": {
            "python": sys.version, "platform": platform.platform(),
            "tree_sitter": distribution_version("tree-sitter"),
            "tree_sitter_cpp": distribution_version("tree-sitter-cpp"),
            "tree_sitter_java": distribution_version("tree-sitter-java"),
            "pyyaml": yaml.__version__,
        },
        "componentreuse_policy": "cross_language_incoming_resolved_call_reference_sites",
        "repository_access": {
            "lock_path": str(Path(args.repository_access_lock).resolve()),
            "mode": "shared", "timeout_seconds": args.repository_lock_timeout_seconds,
        },
    }
    manifest_path = output_dir / f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--repository-status", default=str(DEFAULT_REPOSITORY_STATUS))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--source-side", choices=("faulty", "fixed"), default="faulty")
    parser.add_argument(
        "--index-mode", choices=("targeted", "whole-tree"), default="targeted",
        help="Production default parses grep-discovered candidates; whole-tree is the reference mode",
    )
    parser.add_argument("--targeted-max-query-matches", type=int, default=5000)
    parser.add_argument("--targeted-max-iterations", type=int, default=8)
    parser.add_argument("--repo-slug", action="append", default=[])
    parser.add_argument("--start-group", type=int, default=0)
    parser.add_argument("--limit-revisions", type=int)
    parser.add_argument("--full-pass", action="store_true")
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--allow-promisor-fetch", action="store_true")
    parser.add_argument("--require-complete-source-coverage", action="store_true")
    parser.add_argument("--source-coverage-manifest")
    parser.add_argument("--require-temporal-index", action="store_true")
    parser.add_argument("--temporal-index-manifest")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-report")
    parser.add_argument(
        "--repository-access-lock", default=str(DEFAULT_REPOSITORY_ACCESS_LOCK),
    )
    parser.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.repository_lock_timeout_seconds < 0:
        raise ValueError("repository lock timeout cannot be negative")
    if args.full_pass and Path(args.repository_access_lock).resolve() != Path(
        DEFAULT_REPOSITORY_ACCESS_LOCK
    ).resolve():
        raise ValueError(
            "full project pass must use the canonical repository access lock"
        )
    # A production launcher already holds the artifact guard and passes an
    # inherited repository descriptor. A direct full-pass CLI must acquire the
    # same guard itself; candidate probes remain independent.
    guard = (
        contextlib.nullcontext()
        if args.full_pass and os.environ.get(LOCK_FD_ENV)
        else hold_project_pipeline_guards(args.full_pass)
    )
    with guard:
        with acquire_repository_access(
            "shared", Path(args.repository_access_lock),
            timeout_seconds=args.repository_lock_timeout_seconds,
        ):
            result = run_cli(args)
    if args.preflight_only:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    print(json.dumps({
        "manifest": result["manifest_path"],
        "rows_processed": result["rows_processed"],
        "rows_skipped_completed": result["rows_skipped_completed"],
        "rows_internal_error": result["rows_internal_error"],
        "revision_group_statuses": result["revision_group_statuses"],
    }, indent=2, sort_keys=True))
    if result["rows_internal_error"]:
        return 2
    if result.get("complete_source_coverage_required") and result.get(
        "source_coverage_incomplete_group_count", 0
    ):
        return 3
    if result.get("temporal_index_required") and result.get(
        "temporal_index_incomplete_group_count", 0
    ):
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
