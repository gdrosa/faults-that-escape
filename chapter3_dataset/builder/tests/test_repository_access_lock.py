from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from repository_access_lock import (  # noqa: E402
    ArtifactOperationBusy,
    RepositoryAccessBusy,
    acquire_repository_access,
    hold_exclusive_artifact_operation,
    hold_noncooperating_writer_guards,
)


def child_attempt(path: Path, mode: str, *, env: dict[str, str] | None = None,
                  pass_fds: tuple[int, ...] = ()) -> subprocess.CompletedProcess[str]:
    code = (
        "from pathlib import Path; from repository_access_lock import acquire_repository_access; "
        f"lease=acquire_repository_access({mode!r}, Path({str(path)!r}), timeout_seconds=0); "
        "print(lease.mode, lease.inherited); lease.release()"
    )
    environment = dict(os.environ if env is None else env)
    environment["PYTHONPATH"] = str(SCRIPTS)
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env=environment, pass_fds=pass_fds, check=False,
    )


def test_exclusive_blocks_independent_shared_and_exclusive_children(tmp_path: Path) -> None:
    path = tmp_path / "repositories.lock"
    with acquire_repository_access("exclusive", path, timeout_seconds=0):
        assert child_attempt(path, "shared").returncode != 0
        assert child_attempt(path, "exclusive").returncode != 0


def test_shared_allows_shared_but_blocks_independent_writer(tmp_path: Path) -> None:
    path = tmp_path / "repositories.lock"
    with acquire_repository_access("shared", path, timeout_seconds=0):
        assert child_attempt(path, "shared").returncode == 0
        assert child_attempt(path, "exclusive").returncode != 0


def test_exclusive_lease_is_safely_inherited_by_parallel_writer_child(tmp_path: Path) -> None:
    path = tmp_path / "repositories.lock"
    with acquire_repository_access("exclusive", path, timeout_seconds=0) as lease:
        child = child_attempt(
            path, "exclusive", env=lease.child_environment(),
            pass_fds=lease.child_pass_fds(),
        )
        assert child.returncode == 0, child.stderr
        assert child.stdout.strip() == "exclusive True"
        # Closing the child's duplicated lease did not release the parent lock.
        assert child_attempt(path, "shared").returncode != 0


def test_inherited_shared_lease_cannot_authorize_writer(tmp_path: Path) -> None:
    path = tmp_path / "repositories.lock"
    with acquire_repository_access("shared", path, timeout_seconds=0) as lease:
        child = child_attempt(
            path, "exclusive", env=lease.child_environment(),
            pass_fds=lease.child_pass_fds(),
        )
        assert child.returncode != 0
        assert "cannot authorize a writer" in child.stderr


def test_zero_timeout_reports_busy_in_same_process(tmp_path: Path) -> None:
    path = tmp_path / "repositories.lock"
    with acquire_repository_access("exclusive", path, timeout_seconds=0):
        # flock locks are associated with open file descriptions; a separately
        # opened descriptor in this process still conflicts on Linux.
        with pytest.raises(RepositoryAccessBusy):
            acquire_repository_access(
                "shared", path, timeout_seconds=0, accept_inherited=False,
            )


def test_artifact_operation_lock_serializes_independent_writers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "artifact.lock"
    with hold_exclusive_artifact_operation(path):
        with pytest.raises(ArtifactOperationBusy):
            with hold_exclusive_artifact_operation(path):
                pass
        code = (
            "from pathlib import Path; "
            "from repository_access_lock import hold_exclusive_artifact_operation; "
            f"p=Path({str(path)!r}); "
            "g=hold_exclusive_artifact_operation(p); g.__enter__()"
        )
        blocked = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(SCRIPTS)}, check=False,
        )
        assert blocked.returncode != 0
        assert "artifact pipeline is already active" in blocked.stderr
    with hold_exclusive_artifact_operation(path):
        pass


def test_legacy_writer_guard_holds_all_files_and_releases(tmp_path: Path) -> None:
    first, second = tmp_path / "first.lock", tmp_path / "second.lock"
    with hold_noncooperating_writer_guards([first, second]):
        for path in (first, second):
            code = (
                "import fcntl; from pathlib import Path; "
                f"h=Path({str(path)!r}).open('a+'); "
                "fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)"
            )
            assert subprocess.run([sys.executable, "-c", code], check=False).returncode != 0
    assert subprocess.run([
        sys.executable, "-c",
        "import fcntl; from pathlib import Path; "
        f"h=Path({str(first)!r}).open('a+'); "
        "fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)",
    ], check=False).returncode == 0


def project_surface_attempt(
    script: str, lock: Path, *extra: str, help_flag: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run([
        sys.executable, str(SCRIPTS / script), *extra,
        "--repository-access-lock", str(lock),
        "--repository-lock-timeout-seconds", "0", *(["--help"] if help_flag else []),
    ], capture_output=True, text=True, check=False)


def test_project_fetch_surface_requires_exclusive_repository_lease(tmp_path: Path) -> None:
    lock = tmp_path / "repositories.lock"
    with acquire_repository_access("shared", lock, timeout_seconds=0):
        blocked = project_surface_attempt(
            "project_source_coverage.py", lock, "--fetch-missing",
        )
        assert blocked.returncode != 0
        assert "repository object store is busy" in blocked.stderr


def test_project_read_surface_uses_shared_repository_lease(tmp_path: Path) -> None:
    lock = tmp_path / "repositories.lock"
    with acquire_repository_access("exclusive", lock, timeout_seconds=0):
        blocked = project_surface_attempt(
            "project_source_index.py", lock, "--input", str(tmp_path / "absent.parquet"),
            "--preflight-only", help_flag=False,
        )
        assert blocked.returncode != 0
        assert "repository object store is busy" in blocked.stderr
    with acquire_repository_access("shared", lock, timeout_seconds=0):
        allowed = project_surface_attempt("project_source_index.py", lock)
        assert allowed.returncode == 0, allowed.stderr
