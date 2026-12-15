#!/usr/bin/env python3
"""Quantify the revision-group workload before project-index production.

This is deliberately source-selection agnostic: it reports an upper-bound
planning workload from the extractable ledger.  Canonical source selection can
remove rows but cannot introduce a new repository/revision/language tuple.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_REPOSITORIES = EXPERIMENT / "data/interim/repository_materialization_status.parquet"
DEFAULT_OUTPUT = EXPERIMENT / "results/validation/project_population_workload.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def clean_series(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str).str.strip()


def side_summary(frame: pd.DataFrame, revision_column: str) -> dict[str, Any]:
    groups = frame[["repo_slug", "language", revision_column]].copy()
    groups["repo_slug"] = clean_series(groups["repo_slug"]).str.lower()
    groups["language"] = clean_series(groups["language"]).str.lower()
    groups[revision_column] = clean_series(groups[revision_column])
    eligible = groups[
        groups.repo_slug.ne("") & groups[revision_column].ne("")
    ].copy()
    distinct = eligible.drop_duplicates()
    per_repository = distinct.groupby(["repo_slug", "language"], sort=False).size()
    quantiles = per_repository.quantile([0.5, 0.75, 0.9, 0.95, 0.99])
    top = [
        {"repo_slug": repo, "language": language, "revision_groups": int(count)}
        for (repo, language), count in per_repository.sort_values(
            ascending=False, kind="stable",
        ).head(25).items()
    ]
    return {
        "population_rows": len(frame),
        "rows_with_repository_and_revision": len(eligible),
        "rows_missing_repository_or_revision": len(frame) - len(eligible),
        "unique_repository_revision_language_groups": len(distinct),
        "unique_repositories": int(distinct.repo_slug.nunique()),
        "group_count_by_language": {
            str(key): int(value)
            for key, value in distinct.language.value_counts().sort_index().items()
        },
        "row_count_by_language": {
            str(key): int(value)
            for key, value in eligible.language.value_counts().sort_index().items()
        },
        "revision_groups_per_repository_language_quantiles": {
            str(key): float(value) for key, value in quantiles.items()
        },
        "largest_repository_language_workloads": top,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--repository-status", type=Path, default=DEFAULT_REPOSITORIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    ledger_path = args.ledger.resolve()
    repositories_path = args.repository_status.resolve()
    frame = pd.read_parquet(
        ledger_path,
        columns=[
            "row_id", "language", "repo_slug", "faulty_revision",
            "fixing_commit_sha", "included_in_extractable_universe",
        ],
    )
    frame = frame[
        frame.included_in_extractable_universe.fillna(False).astype(bool)
    ].copy()
    if frame.row_id.astype(str).duplicated().any():
        raise ValueError("extractable ledger has duplicate row_id")
    repositories = pd.read_parquet(repositories_path)
    status_counts = (
        repositories.status.fillna("").astype(str).value_counts().sort_index().to_dict()
    )
    report = {
        "schema_version": 1,
        "stage": "project_population_workload",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "planning_scope": "extractable_ledger_upper_bound_before_canonical_source_selection",
        "inputs": {
            "ledger": {"path": str(ledger_path), "sha256": sha256_file(ledger_path)},
            "repository_status": {
                "path": str(repositories_path), "sha256": sha256_file(repositories_path),
            },
        },
        "repository_materialization_status_counts": {
            str(key): int(value) for key, value in status_counts.items()
        },
        "faulty": side_summary(frame, "faulty_revision"),
        "fixed": side_summary(frame, "fixing_commit_sha"),
        "implementation": {"path": str(SCRIPT), "sha256": sha256_file(SCRIPT)},
        "production_warning": (
            "A full-tree parse per revision group is prohibited. Benchmark the targeted "
            "identifier/symbol cache and exact blob-coverage pass before launch."
        ),
    }
    atomic_json(args.output.resolve(), report)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "faulty_groups": report["faulty"]["unique_repository_revision_language_groups"],
        "fixed_groups": report["fixed"]["unique_repository_revision_language_groups"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
