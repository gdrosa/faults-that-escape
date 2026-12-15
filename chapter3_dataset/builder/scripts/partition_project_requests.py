#!/usr/bin/env python3
"""Partition selected project-index requests without splitting repositories.

The project index reuses exact-revision Git/tree/query caches.  Partitioning by
``repo_slug`` keeps every revision for one repository in one worker, avoids
duplicated discovery work, and prevents concurrent writers from targeting the
same repository/revision query cache.  Rows without a repository remain in the
output and are deterministically partitioned by extraction request ID so that
the project pass can emit an explicit prerequisite failure for them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from custom_static_metrics import EXPERIMENT, sha256_file


SCRIPT = Path(__file__).resolve()
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
SHARD_RE = re.compile(r"shard-(\d+)-of-(\d+)\.parquet$")


def partition_id(value: str, shard_count: int) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % shard_count


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp.parquet", dir=path.parent,
    )
    os.close(fd)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def atomic_json(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, default=32)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.shard_count < 1:
        parser.error("--shard-count must be positive")

    requests_path = args.requests.resolve()
    frame = pd.read_parquet(requests_path).fillna("")
    required = {"row_id", "source_side", "extraction_request_id", "repo_slug"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"project request table lacks columns: {missing}")
    sides = set(map(str, frame.source_side.unique()))
    if sides - {args.source_side}:
        raise ValueError(f"request source sides {sorted(sides)} differ from {args.source_side}")
    if frame.duplicated(["row_id", "source_side"]).any():
        raise ValueError("project requests duplicate row_id/source_side")
    if frame.duplicated(["extraction_request_id", "source_side"]).any():
        raise ValueError("project requests duplicate extraction_request_id/source_side")

    output_dir = args.output_dir.resolve()
    existing = sorted(output_dir.glob("shard-*-of-*.parquet")) if output_dir.is_dir() else []
    if existing and not args.overwrite:
        raise RuntimeError(
            f"{output_dir} contains {len(existing)} project request shards; "
            "pass --overwrite explicitly"
        )
    if args.overwrite:
        for path in existing:
            if not SHARD_RE.fullmatch(path.name):
                raise AssertionError(f"refusing to remove unexpected path {path}")
            path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    def key_for(row: pd.Series) -> str:
        slug = str(row["repo_slug"]).strip().lower()
        if slug:
            return "repo:" + slug
        return "unavailable:" + str(row["extraction_request_id"])

    if len(frame):
        keys = frame.apply(key_for, axis=1)
        assignments = keys.map(lambda value: partition_id(value, args.shard_count))
    else:
        keys = pd.Series([], dtype="object")
        assignments = pd.Series([], dtype="int64")

    shard_records: list[dict[str, object]] = []
    # Emit every shard, including empty shards.  This freezes the launch set and
    # makes a missing file distinguishable from a legitimately empty partition.
    for shard in range(args.shard_count):
        selected = frame.loc[assignments == shard].copy()
        path = output_dir / f"shard-{shard:03d}-of-{args.shard_count:03d}.parquet"
        atomic_parquet(selected, path)
        shard_records.append({
            "shard": shard,
            "path": str(path),
            "rows": len(selected),
            "repositories": int(selected.repo_slug.astype(str).str.lower().replace("", pd.NA).nunique()),
            "sha256": sha256_file(path),
        })

    repo_assignments: dict[str, set[int]] = {}
    for key, assignment in zip(keys, assignments):
        if str(key).startswith("repo:"):
            repo_assignments.setdefault(str(key), set()).add(int(assignment))
    split_repositories = sorted(key for key, values in repo_assignments.items() if len(values) != 1)
    manifest_path = (
        args.manifest.resolve() if args.manifest
        else output_dir.parent / f"{args.source_side}_project_request_manifest.json"
    )
    manifest = {
        "schema_version": 1,
        "engine": "partition_project_requests",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_side": args.source_side,
        "partition_formula": (
            "uint64(sha256('repo:' + lower(repo_slug))[0:16],16) modulo shard_count; "
            "missing repositories use 'unavailable:' + extraction_request_id"
        ),
        "shard_count": args.shard_count,
        "request_rows": len(frame),
        "unique_row_side_count": int(frame.drop_duplicates(["row_id", "source_side"]).shape[0]),
        "distinct_repositories": int(frame.repo_slug.astype(str).str.lower().replace("", pd.NA).nunique()),
        "split_repository_count": len(split_repositories),
        "split_repositories": split_repositories,
        "complete": (
            sum(int(item["rows"]) for item in shard_records) == len(frame)
            and not split_repositories
        ),
        "input": {"path": str(requests_path), "sha256": sha256_file(requests_path)},
        "shards": shard_records,
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "implementation": {"path": str(SCRIPT), "sha256": sha256_file(SCRIPT)},
    }
    atomic_json(manifest, manifest_path)
    print(json.dumps({
        "manifest": str(manifest_path),
        "request_rows": len(frame),
        "shard_count": args.shard_count,
        "distinct_repositories": manifest["distinct_repositories"],
        "complete": manifest["complete"],
    }, indent=2, sort_keys=True))
    return 0 if manifest["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
