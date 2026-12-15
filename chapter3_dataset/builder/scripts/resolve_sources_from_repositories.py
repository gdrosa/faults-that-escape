#!/usr/bin/env python3
"""Resolve faulty source bytes from shared blobless Git repositories.

The resolver is deliberately metadata-first.  It resolves commits and paths
using commit/tree objects while ``GIT_NO_LAZY_FETCH=1`` is set, discovers blob
object IDs with ``ls-tree``, bulk-fetches missing object IDs per repository via
``git fetch --stdin``, and only then reads local blob bytes.  It never performs
one implicit network fetch per source file and never invokes Understand.

The script augments the existing source-download event/status ledger.  Valid
prior HTTP/cache successes are preserved and are upgraded to repository-backed
successes after their exact bytes are verified against the Git blob.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import io
import json
import mmap
import os
import re
import struct
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pandas as pd


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
DEFAULT_INPUT = EXPERIMENT / "data/interim/source_file_requests.parquet"
DEFAULT_REPOSITORY_STATUS = EXPERIMENT / "data/interim/repository_materialization_status.parquet"
DEFAULT_REPOSITORY_CACHE = EXPERIMENT / "cache/repositories"
DEFAULT_SOURCE_CACHE = EXPERIMENT / "cache/source_files"
DEFAULT_EVENTS = EXPERIMENT / "data/interim/source_download_events.jsonl"
DEFAULT_STATUS = EXPERIMENT / "data/interim/source_download_status.parquet"
DEFAULT_MANIFEST = EXPERIMENT / "manifests/05_repository_source_resolution.json"
DEFAULT_LOCK = EXPERIMENT / "data/interim/source_resolution.lock"

RESOLVER_ID = "repository-bulk-blob-resolver"
RESOLVER_VERSION = "1.0.0"
SUCCESS_STATUSES = {
    "downloaded",
    "reused_verified_cache",
    "cached_verified",
    "repository_blob_written",
    "repository_verified_existing_cache",
    "repository_resolution_error_preserved_cache",
}
REPOSITORY_SUCCESS_STATUSES = {
    "repository_blob_written",
    "repository_verified_existing_cache",
}
READY_REPOSITORY_STATUSES = {"cloned", "cached_verified"}
TERMINAL_REPOSITORY_STATUSES = {"clone_failed"}
SAFE_SLUG = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SAFE_CACHE_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")
SAFE_REVISION = re.compile(r"^(?P<base>[0-9a-fA-F]{7,64})(?P<suffix>\^(?:[0-9]+)?|\^\^*)?$")
SAFE_OID = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
ZERO_OID = re.compile(r"^0+$")
EMPTY_TREE_SHA1 = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


class GitFailure(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class ObjectInfo:
    oid: str
    object_type: str
    size: int


@dataclasses.dataclass(frozen=True)
class TreeBlob:
    oid: str
    mode: str
    path: str


@dataclasses.dataclass(frozen=True)
class RawChange:
    status: str
    old_oid: str
    new_oid: str
    old_path: str | None
    new_path: str | None


@dataclasses.dataclass(frozen=True)
class SourcePlan:
    source_request_id: str
    resolved_revision: str
    resolved_path: str
    path_resolution: str
    blob_oid: str
    recovery_steps: tuple[dict[str, Any], ...]


@dataclasses.dataclass(frozen=True)
class NeedObjects:
    source_request_id: str
    oids: tuple[str, ...]
    reason: str
    detail: str


@dataclasses.dataclass(frozen=True)
class PlanError:
    source_request_id: str
    status: str
    error_code: str
    error: str
    terminal: bool


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_or_absolute(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(EXPERIMENT.resolve()))
    except ValueError:
        return str(path.resolve())


def event_cache_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else EXPERIMENT / path


def source_cache_path(cache_root: Path, record: Mapping[str, Any]) -> Path:
    key = clean(record.get("source_request_id"))
    language = clean(record.get("language"))
    if (
        not key or not SAFE_CACHE_COMPONENT.fullmatch(key) or key in {".", ".."}
        or language not in {"c", "cpp", "java", "python"}
    ):
        raise ValueError(f"unsafe source cache key/language: {key!r}/{language!r}")
    return cache_root / language / key[:2] / f"{key}.src"


def safe_slug_name(slug: str) -> str:
    if not SAFE_SLUG.fullmatch(slug):
        raise ValueError(f"unsafe repository slug: {slug!r}")
    owner, repository = slug.split("/", 1)
    return f"{owner.lower()}__{repository.lower()}.git"


def safe_source_path(value: str) -> str | None:
    text = value.replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    if not text or "\x00" in text or "\n" in text or "\r" in text:
        return None
    pure = PurePosixPath(text)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        return None
    return str(pure)


def revision_base(value: str) -> str | None:
    match = SAFE_REVISION.fullmatch(value)
    return match.group("base").lower() if match else None


def chunks(values: Sequence[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(values), size):
        yield list(values[start:start + size])


def byte_bounded_chunks(
    infos: Sequence[ObjectInfo], maximum_bytes: int, maximum_objects: int
) -> Iterator[list[ObjectInfo]]:
    batch: list[ObjectInfo] = []
    total = 0
    for info in infos:
        if batch and (len(batch) >= maximum_objects or total + info.size > maximum_bytes):
            yield batch
            batch, total = [], 0
        batch.append(info)
        total += info.size
    if batch:
        yield batch


class GitRepository:
    """Read-only metadata access plus explicit, batched object fetching."""

    def __init__(self, path: Path, *, timeout: float = 300.0):
        self.path = path.resolve()
        self.timeout = timeout
        self.fetch_batches: list[dict[str, Any]] = []
        self.oid_fetch_batch: dict[str, str] = {}
        self._known_local_oids: set[str] = set()
        self._known_absent_oids: set[str] = set()
        result = self.run(["rev-parse", "--is-bare-repository"])
        if result.stdout.decode().strip() != "true":
            raise GitFailure(f"not a bare repository: {self.path}")
        object_format = self.run(["rev-parse", "--show-object-format"]).stdout.decode().strip()
        if object_format not in {"sha1", "sha256"}:
            raise GitFailure(f"unsupported Git object format: {object_format!r}")
        self.object_hash_bytes = 20 if object_format == "sha1" else 32

    @staticmethod
    def environment() -> dict[str, str]:
        environment = os.environ.copy()
        environment.update(
            {
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_LFS_SKIP_SMUDGE": "1",
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_NO_LAZY_FETCH": "1",
                # Rename similarity must compare raw blobs deterministically.
                # In a bare repo Git otherwise consults attributes from HEAD,
                # which can trigger an unrelated promised .gitattributes blob.
                "GIT_ATTR_SOURCE": EMPTY_TREE_SHA1,
                "LC_ALL": "C",
                "LANG": "C",
            }
        )
        return environment

    def run(
        self,
        arguments: Sequence[str],
        *,
        stdin: bytes | None = None,
        timeout: float | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            result = subprocess.run(
                ["git", "--git-dir", str(self.path), *arguments],
                input=stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=self.environment(),
                timeout=self.timeout if timeout is None else timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitFailure(f"git command timed out: {' '.join(arguments[:5])}") from exc
        if check and result.returncode != 0:
            error = result.stderr.decode("utf-8", errors="replace").strip()
            raise GitFailure(f"git {' '.join(arguments[:6])}: {error[-2000:]}")
        return result

    def _object_roots(self) -> tuple[Path, ...]:
        """Return the local object stores, including explicit alternates."""

        roots: list[Path] = [self.path / "objects"]
        seen: set[Path] = set()
        for root in roots:
            resolved = root.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            alternates = resolved / "info/alternates"
            if not alternates.is_file():
                continue
            for line in alternates.read_text(encoding="utf-8", errors="surrogateescape").splitlines():
                value = line.strip()
                if not value:
                    continue
                candidate = Path(value)
                if not candidate.is_absolute():
                    candidate = resolved / candidate
                roots.append(candidate.resolve())
        return tuple(seen)

    def _pack_index_contains(self, index_path: Path, raw_oid: bytes) -> bool:
        """Binary-search a v1/v2 pack index without asking Git to lazy-fetch.

        ``git cat-file`` attempts a promisor fetch even in batch-check mode.  A
        direct pack-index lookup plus loose-object check is therefore the only
        cheap exact local-presence test that cannot accidentally create one
        network request per object.
        """

        try:
            with index_path.open("rb") as handle, mmap.mmap(
                handle.fileno(), 0, access=mmap.ACCESS_READ
            ) as view:
                if len(view) < 1024:
                    raise GitFailure(f"truncated pack index: {index_path}")
                if view[:4] == b"\xfftOc":
                    version = struct.unpack_from(">I", view, 4)[0]
                    if version != 2:
                        raise GitFailure(
                            f"unsupported pack index version {version}: {index_path}"
                        )
                    fanout_offset = 8
                    names_offset = fanout_offset + 256 * 4
                    stride = self.object_hash_bytes
                    name_offset = lambda position: names_offset + position * stride
                else:
                    if self.object_hash_bytes != 20:
                        raise GitFailure(f"v1 SHA-256 pack index is unsupported: {index_path}")
                    fanout_offset = 0
                    names_offset = 256 * 4
                    stride = 4 + self.object_hash_bytes
                    name_offset = lambda position: names_offset + position * stride + 4

                object_count = struct.unpack_from(">I", view, fanout_offset + 255 * 4)[0]
                final_name_offset = name_offset(object_count)
                if final_name_offset > len(view):
                    raise GitFailure(f"malformed pack index object table: {index_path}")
                first = raw_oid[0]
                lower = (
                    struct.unpack_from(">I", view, fanout_offset + (first - 1) * 4)[0]
                    if first else 0
                )
                upper = struct.unpack_from(">I", view, fanout_offset + first * 4)[0]
                if name_offset(upper) > len(view):
                    raise GitFailure(f"malformed pack index fanout: {index_path}")
                while lower < upper:
                    middle = (lower + upper) // 2
                    offset = name_offset(middle)
                    candidate = view[offset:offset + self.object_hash_bytes]
                    if candidate < raw_oid:
                        lower = middle + 1
                    else:
                        upper = middle
                offset = name_offset(lower)
                return (
                    offset + self.object_hash_bytes <= len(view)
                    and view[offset:offset + self.object_hash_bytes] == raw_oid
                )
        except OSError as exc:
            raise GitFailure(f"cannot inspect pack index {index_path}: {exc}") from exc

    def local_presence(self, oids: Iterable[str]) -> dict[str, bool]:
        """Check object-database presence without invoking a promisor fetch."""

        ordered = list(dict.fromkeys(oid.lower() for oid in oids if SAFE_OID.fullmatch(oid.lower())))
        result: dict[str, bool] = {}
        unknown: list[str] = []
        for oid in ordered:
            if oid in self._known_local_oids:
                result[oid] = True
            elif oid in self._known_absent_oids:
                result[oid] = False
            else:
                unknown.append(oid)
        if not unknown:
            return result

        roots = self._object_roots()
        remaining: dict[str, bytes] = {oid: bytes.fromhex(oid) for oid in unknown}
        for root in roots:
            for oid in list(remaining):
                if (root / oid[:2] / oid[2:]).is_file():
                    result[oid] = True
                    self._known_local_oids.add(oid)
                    remaining.pop(oid)
            if not remaining:
                break
            for index_path in sorted((root / "pack").glob("*.idx")):
                for oid, raw_oid in list(remaining.items()):
                    if self._pack_index_contains(index_path, raw_oid):
                        result[oid] = True
                        self._known_local_oids.add(oid)
                        remaining.pop(oid)
                if not remaining:
                    break
        for oid in remaining:
            result[oid] = False
            self._known_absent_oids.add(oid)
        return {oid: result[oid] for oid in ordered}

    def object_info(self, oids: Iterable[str]) -> dict[str, ObjectInfo | None]:
        ordered = list(dict.fromkeys(oid.lower() for oid in oids if SAFE_OID.fullmatch(oid.lower())))
        if not ordered:
            return {}
        presence = self.local_presence(ordered)
        local = [oid for oid in ordered if presence[oid]]
        values: dict[str, ObjectInfo | None] = {
            oid: None for oid in ordered if not presence[oid]
        }
        if not local:
            return values
        payload = ("\n".join(local) + "\n").encode("ascii")
        result = self.run(
            ["cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
            stdin=payload,
        )
        lines = result.stdout.decode("ascii", errors="replace").splitlines()
        if len(lines) != len(local):
            raise GitFailure(f"cat-file returned {len(lines)} rows for {len(local)} local objects")
        for requested, line in zip(local, lines, strict=True):
            parts = line.split()
            if len(parts) >= 2 and parts[-1] in {"missing", "ambiguous"}:
                values[requested] = None
            elif len(parts) == 3 and SAFE_OID.fullmatch(parts[0].lower()):
                values[requested] = ObjectInfo(parts[0].lower(), parts[1], int(parts[2]))
            else:
                raise GitFailure(f"unexpected cat-file response for {requested}: {line!r}")
        return values

    def fetch_objects(
        self, oids: Sequence[str], *, batch_size: int, purpose: str
    ) -> dict[str, str]:
        ordered = list(dict.fromkeys(oid.lower() for oid in oids))
        missing = [oid for oid, info in self.object_info(ordered).items() if info is None]
        fetched: dict[str, str] = {}
        for number, batch in enumerate(chunks(missing, batch_size), start=1):
            batch_id = f"{purpose}-{len(self.fetch_batches) + 1:05d}"
            payload = ("\n".join(batch) + "\n").encode("ascii")
            started = time.monotonic()
            result = self.run(
                [
                    "-c", "fetch.negotiationAlgorithm=noop",
                    "-c", "fetch.writeCommitGraph=false",
                    "-c", "maintenance.auto=false",
                    "fetch", "--quiet", "--no-tags", "--no-write-fetch-head",
                    "--filter=blob:none", "--stdin", "origin",
                ],
                stdin=payload,
                timeout=max(self.timeout, 1800.0),
                check=False,
            )
            record = {
                "batch_id": batch_id,
                "purpose": purpose,
                "batch_number": number,
                "requested_objects": len(batch),
                "duration_seconds": time.monotonic() - started,
                "returncode": result.returncode,
                "stderr": result.stderr.decode("utf-8", errors="replace")[-2000:],
            }
            self.fetch_batches.append(record)
            if result.returncode != 0:
                raise GitFailure(
                    f"bulk fetch {batch_id} failed for {len(batch)} objects: {record['stderr']}"
                )
            # The fetched pack can contain objects reachable from a requested
            # commit in addition to the explicit wants, so all negative
            # presence-cache entries must be reconsidered.
            self._known_absent_oids.clear()
            after = self.object_info(batch)
            still_missing = [oid for oid, info in after.items() if info is None]
            if still_missing:
                raise GitFailure(
                    f"bulk fetch {batch_id} completed but {len(still_missing)} objects remain missing"
                )
            for oid in batch:
                fetched[oid] = batch_id
                self.oid_fetch_batch[oid] = batch_id
        return fetched

    def resolve_commit(self, revision: str) -> str:
        if SAFE_REVISION.fullmatch(revision) is None:
            raise GitFailure(f"unsafe revision expression: {revision!r}")
        result = self.run(["rev-parse", "--verify", f"{revision}^{{commit}}"])
        resolved = result.stdout.decode("ascii", errors="replace").strip().lower()
        if not SAFE_OID.fullmatch(resolved):
            raise GitFailure(f"revision did not resolve to a full commit: {revision!r}")
        return resolved

    def first_parent(self, commit: str) -> str | None:
        result = self.run(["rev-list", "--parents", "-n", "1", commit])
        values = result.stdout.decode("ascii", errors="replace").strip().split()
        return values[1].lower() if len(values) > 1 else None

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        result = self.run(["merge-base", "--is-ancestor", ancestor, descendant], check=False)
        if result.returncode == 0:
            return True
        if result.returncode == 1:
            return False
        raise GitFailure(result.stderr.decode("utf-8", errors="replace")[-2000:])

    def lookup_blob(self, commit: str, path: str) -> TreeBlob | None:
        literal = f":(literal){path}"
        result = self.run(["ls-tree", "-rz", "--full-tree", commit, "--", literal])
        entries = [entry for entry in result.stdout.split(b"\x00") if entry]
        if not entries:
            return None
        parsed: list[TreeBlob] = []
        for entry in entries:
            metadata, separator, encoded_path = entry.partition(b"\t")
            if not separator:
                raise GitFailure(f"malformed ls-tree entry at {commit}:{path}")
            fields = metadata.decode("ascii", errors="replace").split()
            if len(fields) != 3:
                raise GitFailure(f"malformed ls-tree metadata at {commit}:{path}")
            actual_path = encoded_path.decode("utf-8", errors="surrogateescape")
            if actual_path == path and fields[1] == "blob":
                parsed.append(TreeBlob(fields[2].lower(), fields[0], actual_path))
            elif actual_path == path:
                raise GitFailure(f"historical path is {fields[1]}, not a blob: {commit}:{path}")
        if len(parsed) > 1:
            raise GitFailure(f"multiple exact tree entries for {commit}:{path}")
        return parsed[0] if parsed else None

    def raw_diff(self, parent: str, commit: str, *, detect_renames: bool) -> tuple[RawChange, ...]:
        arguments = ["diff-tree", "--no-commit-id", "-r", "--raw", "-z"]
        arguments.append("--find-renames=50%" if detect_renames else "--no-renames")
        arguments.extend([parent, commit, "--"])
        output = self.run(arguments).stdout
        tokens = output.split(b"\x00")
        changes: list[RawChange] = []
        index = 0
        while index < len(tokens) and tokens[index]:
            header = tokens[index].decode("ascii", errors="replace")
            index += 1
            if not header.startswith(":"):
                raise GitFailure(f"malformed raw diff header: {header!r}")
            fields = header[1:].split()
            if len(fields) != 5:
                raise GitFailure(f"malformed raw diff fields: {header!r}")
            _old_mode, _new_mode, old_oid, new_oid, status = fields
            if index >= len(tokens):
                raise GitFailure("truncated raw diff path")
            first_path = tokens[index].decode("utf-8", errors="surrogateescape")
            index += 1
            if status.startswith(("R", "C")):
                if index >= len(tokens):
                    raise GitFailure("truncated raw rename path")
                second_path = tokens[index].decode("utf-8", errors="surrogateescape")
                index += 1
                old_path, new_path = first_path, second_path
            elif status.startswith("A"):
                old_path, new_path = None, first_path
            elif status.startswith("D"):
                old_path, new_path = first_path, None
            else:
                old_path = new_path = first_path
            changes.append(
                RawChange(status, old_oid.lower(), new_oid.lower(), old_path, new_path)
            )
        return tuple(changes)

    def read_blobs(self, infos: Sequence[ObjectInfo]) -> dict[str, bytes]:
        if not infos:
            return {}
        ordered = [info.oid for info in infos]
        payload = ("\n".join(ordered) + "\n").encode("ascii")
        result = self.run(["cat-file", "--batch"], stdin=payload)
        stream = io.BytesIO(result.stdout)
        values: dict[str, bytes] = {}
        for expected in ordered:
            header = stream.readline().decode("ascii", errors="replace").strip()
            fields = header.split()
            if len(fields) != 3 or fields[0].lower() != expected or fields[1] != "blob":
                raise GitFailure(f"unexpected cat-file --batch header for {expected}: {header!r}")
            size = int(fields[2])
            content = stream.read(size)
            if len(content) != size or stream.read(1) != b"\n":
                raise GitFailure(f"truncated cat-file --batch payload for {expected}")
            values[expected] = content
        if stream.read():
            raise GitFailure("unexpected trailing cat-file --batch bytes")
        return values


def exact_rename_from_raw(changes: Sequence[RawChange], new_path: str) -> tuple[str | None, str | None]:
    additions = [change for change in changes if change.new_path == new_path and change.status.startswith("A")]
    if not additions:
        return None, None
    if len(additions) > 1:
        return None, "requested path is more than one addition in the edge"
    added = additions[0]
    candidates = [
        change.old_path for change in changes
        if change.status.startswith("D") and change.old_path and change.old_oid == added.new_oid
    ]
    candidates = sorted(set(candidates))
    if len(candidates) == 1:
        return candidates[0], None
    if len(candidates) > 1:
        return None, f"multiple exact-blob rename candidates: {candidates}"
    return None, None


def content_rename_requirements(
    changes: Sequence[RawChange], new_path: str, maximum_candidates: int
) -> tuple[tuple[str, ...] | None, PlanError | None]:
    additions = [change for change in changes if change.new_path == new_path and change.status.startswith("A")]
    deletions = [change for change in changes if change.status.startswith("D") and change.old_path]
    if len(additions) != 1 or not deletions:
        return (), None
    if len(deletions) > maximum_candidates:
        return None, PlanError(
            "", "path_recovery_ambiguous", "rename_candidate_limit_exceeded",
            f"{len(deletions)} deleted paths exceed safe limit {maximum_candidates}", False,
        )
    # Git's diffcore rename phase scores the complete add/delete edge, even
    # when we later retain only a rename into `new_path`. Fetch all add/delete
    # blob OIDs on the bounded edge so `--find-renames` cannot demand an
    # unrelated promised blob implicitly.
    all_additions = [change for change in changes if change.status.startswith("A")]
    if len(all_additions) + len(deletions) > maximum_candidates:
        return None, PlanError(
            "", "path_recovery_ambiguous", "rename_candidate_limit_exceeded",
            f"{len(all_additions)} added + {len(deletions)} deleted paths exceed safe "
            f"limit {maximum_candidates}", False,
        )
    oids = [
        *(change.new_oid for change in all_additions),
        *(change.old_oid for change in deletions),
    ]
    return tuple(sorted({oid for oid in oids if not ZERO_OID.fullmatch(oid)})), None


def detected_rename(changes: Sequence[RawChange], new_path: str) -> tuple[str | None, str | None]:
    candidates = sorted({
        change.old_path for change in changes
        if change.status.startswith("R") and change.new_path == new_path and change.old_path
    })
    if len(candidates) == 1:
        return candidates[0], None
    if len(candidates) > 1:
        return None, f"multiple Git rename candidates: {candidates}"
    return None, None


def detected_forward_rename(
    changes: Sequence[RawChange], old_path: str,
) -> tuple[RawChange | None, str | None]:
    """Return the unique Git-detected rename out of ``old_path``.

    Fixed-source requests retain the path recorded on the faulty side of a
    change.  When that path was renamed by the fixing commit, the requested
    observation and fixing commit are equal and recovery must traverse the
    fixing edge *forwards*.  Keeping this separate from ``detected_rename``
    makes the direction explicit and prevents returning parent bytes for a
    file that was actually deleted by the fixing commit.
    """

    candidates = [
        change for change in changes
        if change.status.startswith("R") and change.old_path == old_path
        and change.new_path
    ]
    if len(candidates) == 1:
        return candidates[0], None
    if len(candidates) > 1:
        paths = sorted({clean(change.new_path) for change in candidates})
        return None, f"multiple Git forward-rename candidates: {paths}"
    return None, None


def fixing_edge_rename_requirements(
    changes: Sequence[RawChange], old_path: str, maximum_candidates: int,
) -> tuple[tuple[str, ...], PlanError | None]:
    """Bound the blobs needed for exact forward rename detection.

    Git diffcore scores the complete add/delete set on an edge.  Supplying all
    candidate blob OIDs is therefore necessary before running
    ``--find-renames`` with lazy fetching disabled.
    """

    target_deletions = [
        change for change in changes
        if change.status == "D" and change.old_path == old_path
    ]
    if not target_deletions:
        return (), None
    if len(target_deletions) > 1:
        return (), PlanError(
            "", "path_recovery_ambiguous", "multiple_fixing_edge_deletions",
            f"multiple deletions found for {old_path!r} on the fixing edge", True,
        )
    additions = [change for change in changes if change.status == "A"]
    deletions = [change for change in changes if change.status == "D"]
    candidate_count = len(additions) + len(deletions)
    if candidate_count > maximum_candidates:
        return (), PlanError(
            "", "path_recovery_ambiguous", "rename_candidate_limit_exceeded",
            f"fixing edge has {candidate_count} add/delete candidates, exceeding safe limit "
            f"{maximum_candidates}", False,
        )
    oids = [change.new_oid for change in additions]
    oids.extend(change.old_oid for change in deletions)
    return tuple(sorted({oid for oid in oids if not ZERO_OID.fullmatch(oid)})), None


def plan_request(
    repository: GitRepository,
    record: Mapping[str, Any],
    *,
    max_rename_walk: int,
    max_rename_candidates: int,
) -> SourcePlan | NeedObjects | PlanError:
    request_id = clean(record.get("source_request_id"))
    revision = clean(record.get("faulty_revision"))
    source_path = safe_source_path(clean(record.get("path")))
    if SAFE_REVISION.fullmatch(revision) is None:
        return PlanError(request_id, "invalid_revision", "unsafe_faulty_revision",
                         f"unsafe faulty revision {revision!r}", True)
    if source_path is None:
        return PlanError(request_id, "unsafe_path", "unsafe_historical_path",
                         f"unsafe or empty source path {clean(record.get('path'))!r}", True)
    try:
        observation = repository.resolve_commit(revision)
    except GitFailure as exc:
        return PlanError(request_id, "commit_unavailable", "faulty_revision_unresolved", str(exc), True)
    try:
        direct = repository.lookup_blob(observation, source_path)
    except GitFailure as exc:
        return PlanError(request_id, "non_blob_path", "historical_tree_lookup_failed", str(exc), True)
    if direct is not None:
        return SourcePlan(request_id, observation, source_path, "direct_historical_path",
                          direct.oid, ())

    fixing_revision = clean(record.get("fixing_commit_sha"))
    if SAFE_REVISION.fullmatch(fixing_revision) is None:
        return PlanError(
            request_id, "historical_path_not_found", "missing_or_invalid_fixing_commit",
            f"direct path absent at {observation} and fixing commit is invalid: {fixing_revision!r}", True,
        )
    try:
        fixing = repository.resolve_commit(fixing_revision)
    except GitFailure as exc:
        return PlanError(request_id, "commit_unavailable", "fixing_revision_unresolved", str(exc), True)

    if fixing == observation:
        parent = repository.first_parent(fixing)
        if parent is None:
            return PlanError(
                request_id, "historical_path_not_found", "path_absent_at_root_observation",
                f"{source_path!r} is absent at root observation {observation}", True,
            )
        raw = repository.raw_diff(parent, fixing, detect_renames=False)
        requirements, requirement_error = fixing_edge_rename_requirements(
            raw, source_path, max_rename_candidates
        )
        if requirement_error is not None:
            return dataclasses.replace(requirement_error, source_request_id=request_id)
        if requirements:
            object_state = repository.object_info(requirements)
            missing = tuple(oid for oid, info in object_state.items() if info is None)
            if missing:
                return NeedObjects(
                    request_id, missing, "fixing_edge_forward_rename",
                    f"Git fixing-edge rename detection needs {len(missing)} missing blobs for "
                    f"{fixing}",
                )
            detected = repository.raw_diff(parent, fixing, detect_renames=True)
            rename, detected_error = detected_forward_rename(detected, source_path)
            if detected_error:
                return PlanError(
                    request_id, "path_recovery_ambiguous", "git_forward_rename_ambiguous",
                    detected_error, True,
                )
            if rename is not None:
                resolved_path = clean(rename.new_path)
                blob = repository.lookup_blob(observation, resolved_path)
                if blob is None:
                    return PlanError(
                        request_id, "non_blob_path", "forward_rename_target_not_blob",
                        f"Git renamed {source_path!r} to {resolved_path!r}, but the target is not "
                        f"a blob at {observation}", True,
                    )
                step = {
                    "step": 1, "commit": fixing, "parent": parent,
                    "old_path": source_path, "new_path": resolved_path,
                    "method": "git_similarity_forward_rename_50pct",
                }
                return SourcePlan(
                    request_id, observation, resolved_path,
                    "fixing_edge_forward_rename_recovery", blob.oid, (step,),
                )
            return PlanError(
                request_id, "historical_path_not_found", "source_deleted_at_observation",
                f"{source_path!r} is an exact deletion on fixing edge {parent}..{fixing}; "
                f"bounded Git rename detection examined {len(requirements)} candidate blobs and "
                "found no >=50% rename target at the requested observation",
                True,
            )
        return PlanError(
            request_id, "historical_path_not_found", "path_absent_at_fixed_observation",
            f"{source_path!r} is absent at fixed observation {observation} and is not an "
            "add/delete path on its first-parent fixing edge",
            True,
        )

    current_commit, current_path = fixing, source_path
    recovery_steps: list[dict[str, Any]] = []
    for step_number in range(1, max_rename_walk + 1):
        if current_commit == observation:
            blob = repository.lookup_blob(observation, current_path)
            if blob is None:
                break
            return SourcePlan(request_id, observation, current_path, "first_parent_rename_recovery",
                              blob.oid, tuple(recovery_steps))
        parent = repository.first_parent(current_commit)
        if parent is None:
            break
        same_path = repository.lookup_blob(parent, current_path)
        if same_path is not None:
            recovery_steps.append(
                {"step": step_number, "commit": current_commit, "parent": parent,
                 "new_path": current_path, "old_path": current_path, "method": "unchanged_path"}
            )
            current_commit = parent
        else:
            raw = repository.raw_diff(parent, current_commit, detect_renames=False)
            old_path, exact_error = exact_rename_from_raw(raw, current_path)
            method = "exact_blob_oid_rename"
            if exact_error:
                return PlanError(request_id, "path_recovery_ambiguous", "exact_rename_ambiguous",
                                 exact_error, True)
            if old_path is None:
                requirements, requirement_error = content_rename_requirements(
                    raw, current_path, max_rename_candidates
                )
                if requirement_error is not None:
                    return dataclasses.replace(requirement_error, source_request_id=request_id)
                if not requirements:
                    return PlanError(
                        request_id, "historical_path_not_found", "no_safe_rename_edge",
                        f"{current_path!r} absent at {parent}; edge has no safe add/delete rename candidates",
                        True,
                    )
                object_state = repository.object_info(requirements)
                missing = tuple(oid for oid, info in object_state.items() if info is None)
                if missing:
                    return NeedObjects(
                        request_id, missing, "rename_similarity",
                        f"Git rename detection needs {len(missing)} missing blobs for {current_commit}",
                    )
                detected = repository.raw_diff(parent, current_commit, detect_renames=True)
                old_path, detected_error = detected_rename(detected, current_path)
                if detected_error:
                    return PlanError(request_id, "path_recovery_ambiguous", "git_rename_ambiguous",
                                     detected_error, True)
                if old_path is None:
                    return PlanError(
                        request_id, "historical_path_not_found", "git_rename_not_detected",
                        f"Git found no >=50% rename into {current_path!r} at {current_commit}", True,
                    )
                method = "git_similarity_rename_50pct"
            recovery_steps.append(
                {"step": step_number, "commit": current_commit, "parent": parent,
                 "new_path": current_path, "old_path": old_path, "method": method}
            )
            current_path, current_commit = old_path, parent

        if not repository.is_ancestor(observation, current_commit):
            return PlanError(
                request_id, "historical_path_not_found", "observation_not_on_fixing_first_parent_lineage",
                f"observation {observation} is not an ancestor of {current_commit}; recovered path absent",
                True,
            )

    return PlanError(
        request_id, "historical_path_not_found", "rename_walk_exhausted",
        f"failed to recover {source_path!r} at {observation} within {max_rename_walk} first-parent edges",
        False,
    )


def valid_cache_event(event: Mapping[str, Any]) -> bool:
    if clean(event.get("status")) not in SUCCESS_STATUSES or not clean(event.get("cache_path")):
        return False
    path = event_cache_path(clean(event.get("cache_path")))
    if not path.is_file():
        return False
    try:
        expected_size = int(event.get("bytes", -1))
    except (TypeError, ValueError):
        return False
    return (
        path.stat().st_size == expected_size
        and bool(clean(event.get("sha256")))
        and sha256_file(path) == clean(event.get("sha256"))
    )


def load_event_state(events_path: Path, status_path: Path | None = None) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    successes: dict[str, dict[str, Any]] = {}

    def consider(event: dict[str, Any]) -> None:
        key = clean(event.get("source_request_id"))
        if not key:
            return
        latest[key] = event
        if valid_cache_event(event):
            successes[key] = event

    if events_path.is_file():
        with events_path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid event JSON at {events_path}:{number}: {exc}") from exc
                consider(event)
    if status_path is not None and status_path.is_file():
        for event in pd.read_parquet(status_path).fillna("").to_dict(orient="records"):
            key = clean(event.get("source_request_id"))
            if key not in latest:
                consider(event)
            elif key not in successes and valid_cache_event(event):
                successes[key] = event
    return {key: successes.get(key, event) for key, event in latest.items()}


def append_events(path: Path, events: Sequence[Mapping[str, Any]]) -> None:
    if not events:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for event in sorted(events, key=lambda value: clean(value.get("source_request_id"))):
            handle.write(json.dumps(dict(event), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def pending_event(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **dict(record), "status": "pending", "terminal": False, "retryable": True,
        "http_status": 0, "bytes": 0, "sha256": "", "cache_path": "",
        "request_url": "", "source_endpoint": "", "attempts": 0,
        "etag": "", "last_modified": "", "retrieved_at_utc": "",
        "error_code": "", "error": "", "resolver_id": "", "resolver_version": "",
        "resolved_revision": "", "resolved_path": "", "path_resolution": "",
        "blob_oid": "", "repo_cache_path": "", "bulk_fetch_batch_id": "",
        "recovery_steps_json": "[]", "prior_status": "",
    }


def compact_status(
    requests: pd.DataFrame, state: Mapping[str, Mapping[str, Any]], destination: Path
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in requests.to_dict(orient="records"):
        event = state.get(clean(record.get("source_request_id")))
        row = pending_event(record) if event is None else {**dict(record), **dict(event)}
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values("source_request_id", kind="stable").reset_index(drop=True)
    for column in ("terminal", "retryable"):
        frame[column] = frame[column].map(
            lambda value: (
                value if isinstance(value, bool)
                else clean(value).lower() in {"1", "true", "yes"}
            )
        ).astype(bool)
    for column in ("attempts", "bytes", "http_status"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype("int64")
    typed = {"terminal", "retryable", "attempts", "bytes", "http_status"}
    for column in frame.columns:
        if column not in typed:
            frame[column] = frame[column].fillna("").astype(str)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, destination)
    return frame


def atomic_write_verified(path: Path, payload: bytes) -> tuple[bool, str]:
    digest = sha256_bytes(payload)
    if path.is_file() and path.stat().st_size == len(payload) and sha256_file(path) == digest:
        return False, digest
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.stat().st_size != len(payload) or sha256_file(temporary) != digest:
            raise IOError("temporary cache file failed size/hash verification")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    if path.stat().st_size != len(payload) or sha256_file(path) != digest:
        raise IOError("published cache file failed size/hash verification")
    return True, digest


def base_event(record: Mapping[str, Any], repository_path: Path | None) -> dict[str, Any]:
    return {
        **dict(record),
        "resolver_id": RESOLVER_ID,
        "resolver_version": RESOLVER_VERSION,
        "repo_cache_path": relative_or_absolute(repository_path) if repository_path else "",
        "source_endpoint": "local_git_bulk_object",
        "request_url": "",
        "http_status": 0,
        "attempts": 0,
        "etag": "",
        "last_modified": "",
        "retrieved_at_utc": utcnow(),
    }


def error_event(
    record: Mapping[str, Any], repository_path: Path | None, error: PlanError,
    *, prior_status: str = "",
) -> dict[str, Any]:
    return {
        **base_event(record, repository_path),
        "status": error.status,
        "terminal": error.terminal,
        "retryable": not error.terminal,
        "bytes": 0,
        "sha256": "",
        "cache_path": "",
        "resolved_revision": "",
        "resolved_path": "",
        "path_resolution": "",
        "blob_oid": "",
        "bulk_fetch_batch_id": "",
        "recovery_steps_json": "[]",
        "prior_status": prior_status,
        "error_code": error.error_code,
        "error": error.error,
    }


def preserved_cache_error_event(
    record: Mapping[str, Any], repository_path: Path | None, error: PlanError,
    prior: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit a repository-resolution failure without discarding valid bytes."""

    return {
        **base_event(record, repository_path),
        "status": "repository_resolution_error_preserved_cache",
        "terminal": error.terminal,
        "retryable": not error.terminal,
        "bytes": int(prior["bytes"]),
        "sha256": clean(prior.get("sha256")),
        "cache_path": clean(prior.get("cache_path")),
        "resolved_revision": "",
        "resolved_path": "",
        "path_resolution": "",
        "blob_oid": "",
        "bulk_fetch_batch_id": "",
        "recovery_steps_json": "[]",
        "prior_status": clean(prior.get("status")),
        "error_code": error.error_code,
        "error": error.error,
    }


def success_event(
    record: Mapping[str, Any], repository: GitRepository, plan: SourcePlan,
    destination: Path, payload: bytes, wrote: bool, digest: str,
    *, prior_status: str,
) -> dict[str, Any]:
    return {
        **base_event(record, repository.path),
        "status": "repository_blob_written" if wrote else "repository_verified_existing_cache",
        "terminal": False,
        "retryable": False,
        "bytes": len(payload),
        "sha256": digest,
        "cache_path": relative_or_absolute(destination),
        "resolved_revision": plan.resolved_revision,
        "resolved_path": plan.resolved_path,
        "path_resolution": plan.path_resolution,
        "blob_oid": plan.blob_oid,
        "bulk_fetch_batch_id": repository.oid_fetch_batch.get(plan.blob_oid, "already_local"),
        "recovery_steps_json": json.dumps(plan.recovery_steps, sort_keys=True, ensure_ascii=False),
        "prior_status": prior_status,
        "error_code": "",
        "error": "",
    }


def repository_ready(
    slug: str,
    status_row: Mapping[str, Any] | None,
    repository_cache: Path,
) -> tuple[Path | None, str]:
    try:
        name = safe_slug_name(slug)
    except ValueError as exc:
        return None, str(exc)
    path = repository_cache / name
    partials = list(repository_cache.glob(f"{name}.partial.*"))
    if partials:
        return None, f"materialization partial exists: {partials[0].name}"
    if status_row is None or clean(status_row.get("status")) not in READY_REPOSITORY_STATUSES:
        return None, f"materialization status is {clean((status_row or {}).get('status')) or 'missing'}"
    if not path.is_dir():
        return None, f"repository cache missing: {path}"
    pack_locks = list((path / "objects/pack").glob("*.lock")) if (path / "objects/pack").is_dir() else []
    if pack_locks:
        return None, f"repository has active pack lock: {pack_locks[0].name}"
    return path, ""


def process_repository(
    records: Sequence[dict[str, Any]],
    repository_path: Path,
    existing: Mapping[str, Mapping[str, Any]],
    source_cache: Path,
    *,
    fetch_batch_size: int,
    read_batch_bytes: int,
    read_batch_objects: int,
    max_rename_walk: int,
    max_rename_candidates: int,
    retry_terminal: bool,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repository = GitRepository(repository_path, timeout=timeout)
    selected: list[dict[str, Any]] = []
    for record in records:
        prior = existing.get(clean(record.get("source_request_id")))
        if prior and clean(prior.get("status")) in REPOSITORY_SUCCESS_STATUSES and valid_cache_event(prior):
            continue
        prior_materialization_error = clean(prior.get("error_code")).startswith(
            "repository_materialization_"
        ) if prior else False
        if (
            prior and bool(prior.get("terminal")) and not retry_terminal
            and not prior_materialization_error
        ):
            continue
        selected.append(record)
    if not selected:
        return [], {
            "requests": len(records), "selected": 0, "plans": 0, "errors": 0,
            "events": 0, "fetch_batches": [], "unique_target_blobs": 0,
        }

    base_oids = sorted({
        base for record in selected
        for value in (clean(record.get("faulty_revision")), clean(record.get("fixing_commit_sha")))
        if (base := revision_base(value)) and len(base) in {40, 64}
    })
    commit_fetch_error = ""
    try:
        repository.fetch_objects(base_oids, batch_size=fetch_batch_size, purpose="commit")
    except GitFailure as exc:
        # Planning can still succeed for the bases already present locally.
        # Requests whose revisions remain unavailable are retryable rather than
        # being mislabeled as permanent bad SHAs.
        commit_fetch_error = str(exc)

    unresolved = {clean(record.get("source_request_id")): record for record in selected}
    plans: dict[str, SourcePlan] = {}
    errors: dict[str, PlanError] = {}
    for _round in range(max_rename_walk + 2):
        needs: dict[str, NeedObjects] = {}
        for request_id, record in list(unresolved.items()):
            outcome = plan_request(
                repository, record, max_rename_walk=max_rename_walk,
                max_rename_candidates=max_rename_candidates,
            )
            if isinstance(outcome, SourcePlan):
                plans[request_id] = outcome
                unresolved.pop(request_id)
            elif isinstance(outcome, PlanError):
                if (
                    commit_fetch_error
                    and outcome.error_code in {
                        "faulty_revision_unresolved", "fixing_revision_unresolved"
                    }
                ):
                    outcome = PlanError(
                        request_id, "bulk_fetch_failed", "commit_bulk_fetch_failed",
                        commit_fetch_error, False,
                    )
                errors[request_id] = outcome
                unresolved.pop(request_id)
            else:
                needs[request_id] = outcome
        if not unresolved:
            break
        required_oids = sorted({oid for need in needs.values() for oid in need.oids})
        if not required_oids:
            for request_id, need in needs.items():
                errors[request_id] = PlanError(
                    request_id, "bulk_fetch_failed", "empty_recovery_fetch_set", need.detail, False
                )
                unresolved.pop(request_id, None)
            break
        try:
            repository.fetch_objects(
                required_oids, batch_size=fetch_batch_size, purpose="rename-candidate"
            )
        except GitFailure as exc:
            for request_id in list(unresolved):
                errors[request_id] = PlanError(
                    request_id, "bulk_fetch_failed", "rename_candidate_bulk_fetch_failed",
                    str(exc), False,
                )
                unresolved.pop(request_id, None)
            break
    for request_id in unresolved:
        errors[request_id] = PlanError(
            request_id, "historical_path_not_found", "recovery_round_limit_exceeded",
            "source recovery did not converge within the bounded round limit", True,
        )

    target_oids = sorted({plan.blob_oid for plan in plans.values()})
    try:
        repository.fetch_objects(target_oids, batch_size=fetch_batch_size, purpose="source-blob")
    except GitFailure as exc:
        for request_id in list(plans):
            errors[request_id] = PlanError(
                request_id, "bulk_fetch_failed", "source_blob_bulk_fetch_failed", str(exc), False
            )
            plans.pop(request_id)

    target_state = repository.object_info({plan.blob_oid for plan in plans.values()})
    infos: list[ObjectInfo] = []
    invalid_oids: dict[str, str] = {}
    for oid, info in target_state.items():
        if info is None:
            invalid_oids[oid] = "blob remains missing after explicit bulk fetch"
        elif info.object_type != "blob":
            invalid_oids[oid] = f"resolved object type is {info.object_type}, expected blob"
        else:
            infos.append(info)
    for request_id, plan in list(plans.items()):
        if plan.blob_oid in invalid_oids:
            errors[request_id] = PlanError(
                request_id, "blob_unavailable_after_fetch", "target_blob_not_local",
                invalid_oids[plan.blob_oid], False,
            )
            plans.pop(request_id)

    payloads: dict[str, bytes] = {}
    for batch in byte_bounded_chunks(
        sorted(infos, key=lambda value: value.oid), read_batch_bytes, read_batch_objects
    ):
        payloads.update(repository.read_blobs(batch))

    events: list[dict[str, Any]] = []
    by_id = {clean(record.get("source_request_id")): record for record in selected}
    for request_id, plan in plans.items():
        record = by_id[request_id]
        prior = existing.get(request_id, {})
        payload = payloads[plan.blob_oid]
        destination = source_cache_path(source_cache, record)
        try:
            wrote, digest = atomic_write_verified(destination, payload)
            events.append(
                success_event(
                    record, repository, plan, destination, payload, wrote, digest,
                    prior_status=clean(prior.get("status")),
                )
            )
        except Exception as exc:
            events.append(
                error_event(
                    record, repository.path,
                    PlanError(request_id, "cache_verification_failed", "atomic_cache_publish_failed",
                              f"{type(exc).__name__}: {exc}", False),
                    prior_status=clean(prior.get("status")),
                )
            )
    for request_id, error in errors.items():
        record = by_id[request_id]
        prior = existing.get(request_id, {})
        if prior and valid_cache_event(prior):
            events.append(
                preserved_cache_error_event(record, repository.path, error, prior)
            )
            continue
        events.append(
            error_event(record, repository.path, error, prior_status=clean(prior.get("status")))
        )
    stats = {
        "requests": len(records),
        "selected": len(selected),
        "plans": len(plans),
        "errors": len(errors),
        "events": len(events),
        "fetch_batches": repository.fetch_batches,
        "unique_target_blobs": len(target_oids),
    }
    return events, stats


def unavailable_repository_events(
    records: Sequence[dict[str, Any]], status_row: Mapping[str, Any] | None,
    existing: Mapping[str, Mapping[str, Any]], reason: str,
    *, retry_terminal: bool,
) -> list[dict[str, Any]]:
    materialization_status = clean((status_row or {}).get("status")) or "missing"
    terminal = materialization_status in TERMINAL_REPOSITORY_STATUSES
    detail = clean((status_row or {}).get("error")) or reason
    error = PlanError(
        "", "repository_materialization_failed" if terminal else "repository_not_ready",
        f"repository_materialization_{materialization_status}", detail, terminal,
    )
    events: list[dict[str, Any]] = []
    for record in records:
        request_id = clean(record.get("source_request_id"))
        prior = existing.get(request_id, {})
        if (
            clean(prior.get("error_code")) == error.error_code
            and bool(prior.get("terminal")) == terminal
            and not retry_terminal
        ):
            continue
        request_error = dataclasses.replace(error, source_request_id=request_id)
        if prior and valid_cache_event(prior):
            events.append(
                preserved_cache_error_event(record, None, request_error, prior)
            )
        else:
            events.append(error_event(record, None, request_error,
                                      prior_status=clean(prior.get("status"))))
    return events


def repository_exception_events(
    records: Sequence[dict[str, Any]], repository_path: Path,
    existing: Mapping[str, Mapping[str, Any]], exc: Exception,
    *, retry_terminal: bool,
) -> list[dict[str, Any]]:
    """Turn one repository attempt failure into resumable row events."""

    detail = f"{type(exc).__name__}: {exc}"
    events: list[dict[str, Any]] = []
    for record in records:
        request_id = clean(record.get("source_request_id"))
        prior = existing.get(request_id, {})
        if (
            prior and clean(prior.get("status")) in REPOSITORY_SUCCESS_STATUSES
            and valid_cache_event(prior)
        ):
            continue
        prior_materialization_error = clean(prior.get("error_code")).startswith(
            "repository_materialization_"
        ) if prior else False
        if (
            prior and bool(prior.get("terminal")) and not retry_terminal
            and not prior_materialization_error
        ):
            continue
        error = PlanError(
            request_id, "repository_resolver_failed",
            "repository_processing_exception", detail, False,
        )
        if prior and valid_cache_event(prior):
            events.append(
                preserved_cache_error_event(record, repository_path, error, prior)
            )
        else:
            events.append(
                error_event(record, repository_path, error,
                            prior_status=clean(prior.get("status")))
            )
    return events


def load_repository_status(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path).fillna("")
    return {clean(row["repo_slug"]): row for row in frame.to_dict(orient="records")}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--repository-status", type=Path, default=DEFAULT_REPOSITORY_STATUS)
    parser.add_argument("--repository-cache", type=Path, default=DEFAULT_REPOSITORY_CACHE)
    parser.add_argument("--source-cache", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--repo-slug", action="append", default=[])
    parser.add_argument("--limit-repos", type=int)
    parser.add_argument("--limit-requests-per-repo", type=int)
    parser.add_argument("--fetch-batch-size", type=int, default=128)
    parser.add_argument("--read-batch-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--read-batch-objects", type=int, default=256)
    parser.add_argument("--max-rename-walk", type=int, default=256)
    parser.add_argument("--max-rename-candidates", type=int, default=128)
    parser.add_argument(
        "--compact-every-repos", type=int, default=25,
        help="atomically refresh compact status after this many repositories",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retry-terminal", action="store_true")
    parser.add_argument("--allow-incomplete-materialization", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in (
        "fetch_batch_size", "read_batch_bytes", "read_batch_objects",
        "max_rename_walk", "max_rename_candidates", "compact_every_repos",
    ):
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    full_requests = pd.read_parquet(args.input).fillna("")
    full_requests = full_requests.drop_duplicates("source_request_id", keep="first")
    requests = full_requests
    repo_status = load_repository_status(args.repository_status)
    requested_slugs = set(map(str, requests.repo_slug.unique()))
    ready: dict[str, Path] = {}
    readiness_errors: dict[str, str] = {}
    for slug in sorted(requested_slugs):
        path, error = repository_ready(slug, repo_status.get(slug), args.repository_cache)
        if path is None:
            readiness_errors[slug] = error
        else:
            ready[slug] = path

    wanted = {value.lower() for value in args.repo_slug}
    if wanted:
        absent = wanted - requested_slugs
        if absent:
            raise SystemExit(f"requested repositories absent from source requests: {sorted(absent)}")
        requests = requests[requests.repo_slug.isin(wanted)]
    elif readiness_errors and not args.allow_incomplete_materialization:
        print(
            json.dumps(
                {
                    "status": "materialization_incomplete",
                    "requested_repositories": len(requested_slugs),
                    "ready_repositories": len(ready),
                    "not_ready_repositories": len(readiness_errors),
                    "instruction": "wait for materialization, select stable --repo-slug values, or explicitly use --allow-incomplete-materialization",
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2

    grouped = [
        (slug, frame.copy())
        for slug, frame in requests.groupby("repo_slug", sort=True)
        if slug in ready
    ]
    unavailable_grouped = [
        (slug, frame.copy())
        for slug, frame in requests.groupby("repo_slug", sort=True)
        if slug not in ready
    ]
    if args.limit_repos is not None:
        selected_slugs = sorted({slug for slug, _frame in grouped + unavailable_grouped})[
            :args.limit_repos
        ]
        selected_slug_set = set(selected_slugs)
        grouped = [(slug, frame) for slug, frame in grouped if slug in selected_slug_set]
        unavailable_grouped = [
            (slug, frame) for slug, frame in unavailable_grouped if slug in selected_slug_set
        ]
    if args.limit_requests_per_repo is not None:
        grouped = [(slug, frame.head(args.limit_requests_per_repo)) for slug, frame in grouped]
        unavailable_grouped = [
            (slug, frame.head(args.limit_requests_per_repo))
            for slug, frame in unavailable_grouped
        ]
    ready_selected_rows = sum(len(frame) for _, frame in grouped)
    unavailable_selected_rows = sum(len(frame) for _, frame in unavailable_grouped)
    selected_rows = ready_selected_rows + unavailable_selected_rows
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run",
            "selected_repositories": len(grouped) + len(unavailable_grouped),
            "ready_selected_repositories": len(grouped),
            "selected_requests": selected_rows, "ready_repositories": len(ready),
            "ready_selected_requests": ready_selected_rows,
            "unavailable_selected_repositories": len(unavailable_grouped),
            "unavailable_selected_requests": unavailable_selected_rows,
            "not_ready_repositories": len(readiness_errors),
        }, sort_keys=True))
        return 0

    args.lock.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = args.lock.open("a+")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another repository source resolver holds the event/status lock", file=sys.stderr)
        lock_handle.close()
        return 3

    try:
        state = load_event_state(args.events, args.status)
        all_stats: dict[str, Any] = {}
        processed = 0
        for slug, frame in unavailable_grouped:
            rows = frame.to_dict(orient="records")
            events = unavailable_repository_events(
                rows, repo_status.get(slug), state, readiness_errors.get(slug, ""),
                retry_terminal=args.retry_terminal,
            )
            append_events(args.events, events)
            for event in events:
                key = clean(event.get("source_request_id"))
                if valid_cache_event(event) or key not in state or not valid_cache_event(state[key]):
                    state[key] = event
            processed += len(rows)
            materialization_status = clean(repo_status.get(slug, {}).get("status")) or "missing"
            all_stats[slug] = {
                "requests": len(rows), "selected": len(rows), "plans": 0,
                "errors": len(events), "events": len(events), "fetch_batches": [],
                "unique_target_blobs": 0,
                "repository_materialization_status": materialization_status,
                "repository_readiness_error": readiness_errors.get(slug, ""),
            }
            print(
                f"[{processed}/{selected_rows} requests] {slug}: repository "
                f"{materialization_status}, {len(events)} source status events",
                flush=True,
            )
        for repository_number, (slug, frame) in enumerate(grouped, start=1):
            rows = frame.to_dict(orient="records")
            try:
                events, stats = process_repository(
                    rows, ready[slug], state, args.source_cache,
                    fetch_batch_size=args.fetch_batch_size,
                    read_batch_bytes=args.read_batch_bytes,
                    read_batch_objects=args.read_batch_objects,
                    max_rename_walk=args.max_rename_walk,
                    max_rename_candidates=args.max_rename_candidates,
                    retry_terminal=args.retry_terminal,
                    timeout=args.timeout,
                )
            except Exception as exc:
                events = repository_exception_events(
                    rows, ready[slug], state, exc,
                    retry_terminal=args.retry_terminal,
                )
                stats = {
                    "requests": len(rows), "selected": len(events), "plans": 0,
                    "errors": len(events), "events": len(events), "fetch_batches": [],
                    "unique_target_blobs": 0,
                    "repository_attempt_exception": f"{type(exc).__name__}: {exc}",
                }
            append_events(args.events, events)
            for event in events:
                key = clean(event.get("source_request_id"))
                if valid_cache_event(event) or key not in state or not valid_cache_event(state[key]):
                    state[key] = event
            if (
                repository_number % args.compact_every_repos == 0
                and repository_number < len(grouped)
            ):
                compact_status(full_requests, state, args.status)
            processed += len(rows)
            all_stats[slug] = stats
            print(
                f"[{processed}/{selected_rows} requests] {slug}: "
                f"{stats['plans']} successes, {stats['errors']} planning errors, "
                f"{len(stats['fetch_batches'])} fetch batches",
                flush=True,
            )

        compact = compact_status(full_requests, state, args.status)
        verified = 0
        for event in compact[compact.status.isin(SUCCESS_STATUSES)].to_dict(orient="records"):
            if not valid_cache_event(event):
                raise AssertionError(
                    f"published success fails cache verification: {event['source_request_id']}"
                )
            verified += 1
        status_counts = {
            str(key): int(value) for key, value in compact.status.value_counts().sort_index().items()
        }
        terminal_complete = int((
            compact.status.isin(SUCCESS_STATUSES)
            | compact.terminal.fillna(False).astype(bool)
        ).sum())
        retryable_unresolved = int((
            ~compact.status.isin(SUCCESS_STATUSES)
            & ~compact.terminal.fillna(False).astype(bool)
        ).sum())
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "stage": "05_repository_source_resolution",
            "created_at_utc": utcnow(),
            "resolver_id": RESOLVER_ID,
            "resolver_version": RESOLVER_VERSION,
            "generated_by": relative_or_absolute(SCRIPT),
            "generated_by_sha256": sha256_file(SCRIPT),
            "parameters": {
                "repo_slug": args.repo_slug,
                "limit_repos": args.limit_repos,
                "limit_requests_per_repo": args.limit_requests_per_repo,
                "fetch_batch_size": args.fetch_batch_size,
                "read_batch_bytes": args.read_batch_bytes,
                "read_batch_objects": args.read_batch_objects,
                "max_rename_walk": args.max_rename_walk,
                "max_rename_candidates": args.max_rename_candidates,
                "compact_every_repos": args.compact_every_repos,
                "retry_terminal": args.retry_terminal,
                "allow_incomplete_materialization": args.allow_incomplete_materialization,
            },
            "inputs": {
                "requests": {"path": str(args.input), "rows": len(full_requests),
                             "sha256": sha256_file(args.input)},
                "repository_status": {"path": str(args.repository_status),
                                      "sha256": sha256_file(args.repository_status)},
            },
            "outputs": {
                "events": {"path": str(args.events), "sha256": sha256_file(args.events)},
                "status": {"path": str(args.status), "rows": len(compact),
                           "sha256": sha256_file(args.status)},
                "source_cache": str(args.source_cache),
            },
            "selected_requests": selected_rows,
            "selected_repositories": len(grouped) + len(unavailable_grouped),
            "ready_selected_requests": ready_selected_rows,
            "unavailable_selected_requests": unavailable_selected_rows,
            "verified_success_files": verified,
            "terminal_complete_requests": terminal_complete,
            "retryable_unresolved_requests": retryable_unresolved,
            "status_counts": status_counts,
            "repository_stats": all_stats,
            "invariants": {
                "understand_used": False,
                "git_no_lazy_fetch": True,
                "missing_objects_fetched_with_git_fetch_stdin": True,
                "cache_size_and_sha256_verified": True,
                "status_compacted_atomically": True,
                "prior_valid_successes_preserved": True,
            },
            "complete": terminal_complete == len(compact),
            "all_sources_retrieved": verified == len(compact),
        }
        temporary_manifest = args.manifest.with_name(
            f"{args.manifest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary_manifest, args.manifest)
        print(json.dumps({
            "selected_requests": selected_rows,
            "selected_repositories": len(grouped) + len(unavailable_grouped),
            "verified_success_files": verified,
            "status_counts": status_counts,
            "manifest": str(args.manifest),
        }, sort_keys=True))
        return 0
    finally:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
