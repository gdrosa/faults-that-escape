#!/usr/bin/env python3
"""Materialize shared blobless bare repositories for source/history metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import yaml


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
DEFAULT_INPUT = EXPERIMENT / "data/interim/source_file_requests.parquet"
DEFAULT_CACHE = EXPERIMENT / "cache/repositories"
DEFAULT_EVENTS = EXPERIMENT / "data/interim/repository_materialization_events.jsonl"
DEFAULT_STATUS = EXPERIMENT / "data/interim/repository_materialization_status.parquet"
DEFAULT_ALIASES = EXPERIMENT / "config/repository_aliases.yaml"
LOG_ROOT = EXPERIMENT / "logs/repositories"
SAFE_SLUG = re.compile(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$", flags=re.I)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_name(slug: str) -> str:
    if not SAFE_SLUG.fullmatch(slug):
        raise ValueError(f"unsafe repository slug: {slug!r}")
    owner, repo = slug.split("/", 1)
    return f"{owner}__{repo}.git"


def repo_path(cache: Path, slug: str) -> Path:
    return cache / safe_name(slug)


def load_aliases(path: Path) -> dict[str, dict[str, Any]]:
    """Load explicit, reviewed clone substitutions keyed by requested slug."""
    if not path.is_file():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = payload.get("aliases", {})
    if not isinstance(raw, dict):
        raise ValueError(f"aliases must be a mapping in {path}")
    aliases: dict[str, dict[str, Any]] = {}
    for slug, record in raw.items():
        normalized = str(slug).strip().lower()
        if not SAFE_SLUG.fullmatch(normalized):
            raise ValueError(f"unsafe repository alias slug: {slug!r}")
        if not isinstance(record, dict) or not str(record.get("clone_url", "")).strip():
            raise ValueError(f"repository alias {slug!r} requires clone_url")
        aliases[normalized] = record
    return aliases


def aggregate_requirements(request_rows: pd.DataFrame) -> pd.DataFrame:
    """Return exactly one materialization request per normalized repository.

    Historical inputs occasionally spell the same repository URL with case or
    ``.git`` differences.  The normalized slug is the repository identity;
    every observed URL remains serialized for audit.
    """
    return request_rows.groupby("repo_slug", sort=False).agg(
        repo_url=("repo_url", lambda values: sorted(set(map(str, values)), key=str.casefold)[0]),
        repo_url_variants=("repo_url", lambda values: json.dumps(sorted(set(map(str, values)), key=str.casefold))),
        requested_files=("source_request_id", "nunique"),
        requested_fixing_commits=("fixing_commit_sha", "nunique"),
        languages=("language", lambda values: ",".join(sorted(set(map(str, values))))),
    ).reset_index()


def run_git(args: list[str], *, timeout: float, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_OPTIONAL_LOCKS": "0",
        }
    )
    return subprocess.run(
        ["git", *args], cwd=cwd, env=environment, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, check=False,
    )


def validate_bare(path: Path) -> tuple[bool, str, int]:
    if not path.is_dir():
        return False, "missing", 0
    result = run_git(["--git-dir", str(path), "rev-parse", "--is-bare-repository"], timeout=30)
    if result.returncode != 0 or result.stdout.strip() != "true":
        return False, result.stdout.strip()[-1000:], 0
    refs = run_git(["--git-dir", str(path), "for-each-ref", "--format=%(refname)"], timeout=120)
    ref_count = len([line for line in refs.stdout.splitlines() if line.strip()]) if refs.returncode == 0 else 0
    return True, "", ref_count


def directory_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except FileNotFoundError:
                pass
    return total


def materialize(
    record: dict[str, Any], cache: Path, timeout: float,
    aliases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    slug = str(record["repo_slug"])
    destination = repo_path(cache, slug)
    started = time.monotonic()
    valid, error, refs = validate_bare(destination)
    if valid:
        return {
            **record, "status": "cached_verified", "repo_cache_path": str(destination.relative_to(EXPERIMENT)),
            "bytes": directory_bytes(destination), "ref_count": refs, "duration_seconds": time.monotonic() - started,
            "completed_at_utc": utcnow(), "error": "", "log_path": "",
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{safe_name(slug).removesuffix('.git')}.log"
    temporary = destination.with_name(f"{destination.name}.partial.{os.getpid()}.{threading.get_ident()}")
    alias = aliases.get(slug.lower(), {})
    clone_url = str(alias.get("clone_url") or (str(record["repo_url"]).rstrip("/") + ".git"))
    alias_slug = str(alias.get("canonical_slug", ""))
    alias_reason = str(alias.get("reason", ""))
    try:
        result = run_git(
            ["clone", "--bare", "--filter=blob:none", "--no-tags", "--quiet", clone_url, str(temporary)],
            timeout=timeout,
        )
        log_path.write_text(result.stdout, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            status = "clone_failed"
            message = result.stdout.strip()[-4000:] or f"git clone exit {result.returncode}"
        else:
            valid, message, refs = validate_bare(temporary)
            if not valid:
                status = "validation_failed"
            elif destination.exists():
                # Another worker/process won the race. Keep its valid cache and
                # preserve this attempt for audit instead of overwriting it.
                other_valid, other_error, refs = validate_bare(destination)
                if other_valid:
                    attempts = cache / "attempts"
                    attempts.mkdir(parents=True, exist_ok=True)
                    retained = attempts / f"{safe_name(slug)}.{int(time.time())}.{threading.get_ident()}"
                    temporary.replace(retained)
                    status, message = "cached_verified", "concurrent clone retained under attempts"
                else:
                    status, message = "destination_conflict", other_error
            else:
                temporary.replace(destination)
                status, message = "cloned", ""
    except subprocess.TimeoutExpired as exc:
        status, message, refs = "clone_timeout", f"timeout after {timeout}s: {exc}", 0
        log_path.write_text(message + "\n", encoding="utf-8")
    except Exception as exc:
        status, message, refs = "clone_exception", f"{type(exc).__name__}: {exc}", 0
        log_path.write_text(message + "\n", encoding="utf-8")

    final_valid, final_error, final_refs = validate_bare(destination)
    success = status in {"cloned", "cached_verified"} and final_valid
    if status == "cloned":
        refs = final_refs
    if status in {"clone_failed", "validation_failed", "clone_timeout", "clone_exception"} and temporary.exists():
        attempts = cache / "attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        retained = attempts / f"{safe_name(slug)}.{status}.{int(time.time())}.{threading.get_ident()}"
        temporary.replace(retained)
        message += f"; partial retained at {retained.relative_to(EXPERIMENT)}"
    return {
        **record,
        "status": status if success else status,
        "repo_cache_path": str(destination.relative_to(EXPERIMENT)) if final_valid else "",
        "bytes": directory_bytes(destination) if final_valid else 0,
        "ref_count": refs if final_valid else 0,
        "duration_seconds": time.monotonic() - started,
        "completed_at_utc": utcnow(), "error": "" if success else (message or final_error),
        "log_path": str(log_path.relative_to(EXPERIMENT)), "clone_url_used": clone_url,
        "alias_canonical_slug": alias_slug, "alias_reason": alias_reason,
    }


def append_events(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_latest(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return latest
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid event at {path}:{number}: {exc}") from exc
            latest[str(row["repo_slug"])] = row
    return latest


def compact(requirements: pd.DataFrame, latest: dict[str, dict[str, Any]], path: Path) -> pd.DataFrame:
    rows = []
    for record in requirements.to_dict(orient="records"):
        prior = latest.get(record["repo_slug"], {})
        rows.append({
            **prior, **record,
            "status": prior.get("status", "pending"),
            "repo_cache_path": prior.get("repo_cache_path", ""),
            "bytes": prior.get("bytes", 0), "ref_count": prior.get("ref_count", 0),
            "duration_seconds": prior.get("duration_seconds", 0.0),
            "completed_at_utc": prior.get("completed_at_utc", ""),
            "error": prior.get("error", ""), "log_path": prior.get("log_path", ""),
            "clone_url_used": prior.get("clone_url_used", ""),
            "alias_canonical_slug": prior.get("alias_canonical_slug", ""),
            "alias_reason": prior.get("alias_reason", ""),
        })
    frame = pd.DataFrame(rows).sort_values("repo_slug", kind="stable")
    temporary = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)
    return frame


def batches(values: list[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--alias-config", type=Path, default=DEFAULT_ALIASES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--limit-repos", type=int)
    parser.add_argument("--repo-slug", action="append", default=[],
                        help="Restrict to an exact normalized owner/repository (repeatable).")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    request_rows = pd.read_parquet(args.input).fillna("")
    requirements = aggregate_requirements(request_rows)
    aliases = load_aliases(args.alias_config)
    if args.repo_slug:
        wanted = {value.lower() for value in args.repo_slug}
        requirements = requirements[requirements.repo_slug.str.lower().isin(wanted)]
        missing = wanted - set(requirements.repo_slug.str.lower())
        if missing:
            raise ValueError(f"requested repository slugs absent from source requests: {sorted(missing)}")
    requirements = requirements.sort_values(["requested_files", "repo_slug"], ascending=[False, True], kind="stable")
    if args.limit_repos is not None:
        requirements = requirements.head(args.limit_repos)
    latest = load_latest(args.events)

    pending: list[dict[str, Any]] = []
    for record in requirements.to_dict(orient="records"):
        existing = latest.get(record["repo_slug"])
        valid, _, _ = validate_bare(repo_path(args.cache_dir, record["repo_slug"]))
        if existing and existing.get("status") in {"cloned", "cached_verified"} and valid:
            continue
        if existing and not args.retry_failed and existing.get("status") not in {"cloned", "cached_verified"}:
            continue
        pending.append(record)

    done = 0
    for batch in batches(pending, args.batch_size):
        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(materialize, record, args.cache_dir, args.timeout, aliases): record
                for record in batch
            }
            for future in as_completed(futures):
                record = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = {**record, "status": "worker_exception", "repo_cache_path": "", "bytes": 0,
                           "ref_count": 0, "duration_seconds": 0.0, "completed_at_utc": utcnow(),
                           "error": f"{type(exc).__name__}: {exc}", "log_path": ""}
                rows.append(row)
        append_events(args.events, rows)
        for row in rows:
            latest[row["repo_slug"]] = row
        status = compact(requirements, latest, args.status)
        done += len(rows)
        print(f"[{done}/{len(pending)} new repos] {status.status.value_counts().to_dict()}", flush=True)

    status = compact(requirements, latest, args.status)
    valid_count = 0
    for row in status[status.status.isin(["cloned", "cached_verified"])].itertuples(index=False):
        valid, _, _ = validate_bare(EXPERIMENT / row.repo_cache_path)
        valid_count += int(valid)
    manifest = {
        "stage": "04_materialize_repositories", "created_at_utc": utcnow(),
        "generated_by": str(SCRIPT.relative_to(ROOT)), "generated_by_sha256": sha256_file(SCRIPT),
        "parameters": {"workers": args.workers, "batch_size": args.batch_size,
                       "timeout_seconds": args.timeout, "limit_repos": args.limit_repos,
                       "repo_slug": args.repo_slug,
                       "retry_failed": args.retry_failed,
                       "alias_config": str(args.alias_config),
                       "alias_config_sha256": sha256_file(args.alias_config) if args.alias_config.is_file() else None},
        "inputs": {"requests": {"path": str(args.input), "sha256": sha256_file(args.input),
                                  "rows": len(request_rows), "repositories": len(requirements)}},
        "outputs": {"events": {"path": str(args.events), "sha256": sha256_file(args.events)},
                    "status": {"path": str(args.status), "sha256": sha256_file(args.status), "rows": len(status)},
                    "repository_cache": str(args.cache_dir)},
        "status_counts": {str(k): int(v) for k, v in status.status.value_counts().sort_index().items()},
        "validated_repositories": valid_count,
        "complete": valid_count == len(status),
    }
    path = EXPERIMENT / "manifests/04_materialize_repositories.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
