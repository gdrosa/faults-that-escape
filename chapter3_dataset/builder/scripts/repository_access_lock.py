#!/usr/bin/env python3
"""Cross-stage advisory coordination for the shared Git object stores.

Writers that can fetch/materialize objects take an exclusive lease; repository
readers take a shared lease.  A launcher can pass its already-held lease to
children through one inherited descriptor, preserving worker concurrency while
preventing a different pipeline stage from mutating the object store.
"""

from __future__ import annotations

import fcntl
import contextlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_REPOSITORY_ACCESS_LOCK = (
    EXPERIMENT / "data/interim/repository_object_store_access.lock"
)
DEFAULT_PROJECT_PIPELINE_LOCK = (
    EXPERIMENT / "data/interim/project_metric_pipeline.lock"
)
DEFAULT_NONCOOPERATING_SOURCE_WRITER_LOCKS = (
    EXPERIMENT / "data/interim/source_resolution.lock",
    EXPERIMENT / "data/interim/fixed_source_resolution.lock",
)
LOCK_FD_ENV = "RESIDUAL_METRICS_REPOSITORY_LOCK_FD"
LOCK_PATH_ENV = "RESIDUAL_METRICS_REPOSITORY_LOCK_PATH"
LOCK_MODE_ENV = "RESIDUAL_METRICS_REPOSITORY_LOCK_MODE"
VALID_MODES = {"shared", "exclusive"}


class RepositoryAccessBusy(RuntimeError):
    """The shared repository object store is held incompatibly elsewhere."""


class ArtifactOperationBusy(RuntimeError):
    """A second writer attempted to enter one canonical artifact pipeline."""


@contextlib.contextmanager
def hold_exclusive_artifact_operation(path: Path) -> Any:
    """Take a nonblocking exclusive lease for one artifact-producing pipeline."""

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ArtifactOperationBusy(
                f"artifact pipeline is already active: {path}"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


@contextlib.contextmanager
def hold_noncooperating_writer_guards(paths: Iterable[Path]) -> Any:
    """Hold legacy writer locks for stages that predate this shared contract."""

    handles: list[Any] = []
    try:
        for value in paths:
            path = value.resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a+")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                handle.close()
                raise RepositoryAccessBusy(
                    f"non-cooperating repository writer is active: {path}"
                ) from exc
            handles.append(handle)
        yield
    finally:
        for handle in reversed(handles):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


@contextlib.contextmanager
def hold_project_pipeline_guards(enabled: bool = True) -> Any:
    """Serialize final project stages and exclude legacy repository writers."""

    if not enabled:
        yield
        return
    with hold_exclusive_artifact_operation(DEFAULT_PROJECT_PIPELINE_LOCK):
        with hold_noncooperating_writer_guards(
            DEFAULT_NONCOOPERATING_SOURCE_WRITER_LOCKS
        ):
            yield


@dataclass
class RepositoryAccessLease:
    path: Path
    mode: str
    handle: object
    inherited: bool = False
    released: bool = False

    def fileno(self) -> int:
        return int(self.handle.fileno())  # type: ignore[attr-defined]

    def child_environment(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        environment = dict(os.environ if base is None else base)
        environment.update({
            LOCK_FD_ENV: str(self.fileno()),
            LOCK_PATH_ENV: str(self.path.resolve()),
            LOCK_MODE_ENV: self.mode,
        })
        return environment

    def child_pass_fds(self) -> tuple[int, ...]:
        return (self.fileno(),)

    def release(self) -> None:
        if self.released:
            return
        if not self.inherited:
            fcntl.flock(self.fileno(), fcntl.LOCK_UN)
        self.handle.close()  # type: ignore[attr-defined]
        self.released = True

    def __enter__(self) -> "RepositoryAccessLease":
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.release()


def _inherited_lease(path: Path, mode: str) -> RepositoryAccessLease | None:
    descriptor_text = os.environ.get(LOCK_FD_ENV, "").strip()
    if not descriptor_text:
        return None
    inherited_path = os.environ.get(LOCK_PATH_ENV, "").strip()
    inherited_mode = os.environ.get(LOCK_MODE_ENV, "").strip()
    try:
        descriptor = int(descriptor_text)
    except ValueError as exc:
        raise RuntimeError("inherited repository lock descriptor is invalid") from exc
    if inherited_mode not in VALID_MODES:
        raise RuntimeError("inherited repository lock mode is invalid")
    if Path(inherited_path).resolve() != path.resolve():
        raise RuntimeError("inherited repository lock path differs from requested path")
    if mode == "exclusive" and inherited_mode != "exclusive":
        raise RuntimeError("an inherited shared repository lock cannot authorize a writer")
    try:
        inherited_stat = os.fstat(descriptor)
        path_stat = path.stat()
    except OSError as exc:
        raise RuntimeError("inherited repository lock descriptor is closed or missing") from exc
    if (inherited_stat.st_dev, inherited_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise RuntimeError("inherited repository lock descriptor targets a different inode")
    # Duplicate the inherited descriptor so this lease can close independently
    # without releasing the launcher's underlying open-file-description lock.
    handle = os.fdopen(os.dup(descriptor), "a+")
    return RepositoryAccessLease(path.resolve(), inherited_mode, handle, inherited=True)


def acquire_repository_access(
    mode: str,
    path: Path = DEFAULT_REPOSITORY_ACCESS_LOCK,
    *,
    timeout_seconds: float | None = None,
    poll_seconds: float = 0.2,
    accept_inherited: bool = True,
) -> RepositoryAccessLease:
    """Acquire a shared/exclusive lease, optionally reusing an inherited lease.

    ``timeout_seconds=None`` waits indefinitely.  Zero performs one nonblocking
    attempt.  A positive timeout bounds the wait without weakening lock scope.
    """

    if mode not in VALID_MODES:
        raise ValueError(f"invalid repository access mode: {mode!r}")
    if timeout_seconds is not None and timeout_seconds < 0:
        raise ValueError("repository lock timeout cannot be negative")
    if poll_seconds <= 0:
        raise ValueError("repository lock polling interval must be positive")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    if accept_inherited and (lease := _inherited_lease(path, mode)) is not None:
        return lease
    handle = path.open("a+")
    operation = fcntl.LOCK_SH if mode == "shared" else fcntl.LOCK_EX
    started = time.monotonic()
    while True:
        try:
            fcntl.flock(handle.fileno(), operation | fcntl.LOCK_NB)
            return RepositoryAccessLease(path, mode, handle)
        except BlockingIOError as exc:
            if timeout_seconds is not None and time.monotonic() - started >= timeout_seconds:
                handle.close()
                raise RepositoryAccessBusy(
                    f"repository object store is busy; could not acquire {mode} lease on {path}"
                ) from exc
            time.sleep(poll_seconds)
