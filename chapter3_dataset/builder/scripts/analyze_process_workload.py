#!/usr/bin/env python3
"""Measure process-extraction cardinality and deterministic runtime scenarios.

This is a read-only planning utility.  It never invokes Git, and its runtime
table is arithmetic rather than a claim about measured Git performance.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_JSON = EXPERIMENT / "results/validation/process_metric_workload_estimate.json"
DEFAULT_MARKDOWN = EXPERIMENT / "results/validation/process_metric_workload_estimate.md"
sys.path.insert(0, str(SCRIPT.parent))

from process_metrics import observation_group_id, request_id  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def duration(seconds: float) -> dict[str, float]:
    return {
        "seconds": seconds,
        "hours": seconds / 3600,
        "days": seconds / 86400,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    columns = [
        "row_id", "included_in_extractable_universe", "repo_slug",
        "faulty_revision", "path", "function_name", "class_name", "language",
        "faulty_code", "faulty_code_sha256",
    ]
    frame = pd.read_parquet(args.ledger, columns=columns)
    frame = frame[frame.included_in_extractable_universe.astype(bool)].copy()
    records = frame.to_dict(orient="records")
    frame["process_request_id"] = [request_id(record) for record in records]
    frame["observation_group_id"] = [observation_group_id(record) for record in records]
    unique_requests = frame.drop_duplicates("process_request_id", keep="first")
    observation_counts = unique_requests.groupby("observation_group_id").size()
    request_count = int(len(unique_requests))
    observation_count = int(frame.observation_group_id.nunique())
    reusable = request_count - observation_count

    by_language: dict[str, Any] = {}
    for language, group in frame.groupby("language", dropna=False, sort=True):
        unique_language_requests = group.process_request_id.nunique()
        unique_language_observations = group.observation_group_id.nunique()
        by_language[str(language)] = {
            "rows": int(len(group)),
            "unique_process_requests": int(unique_language_requests),
            "unique_observation_files": int(unique_language_observations),
            "repositories": int(group.repo_slug.nunique()),
            "request_to_observation_ratio": (
                unique_language_requests / unique_language_observations
                if unique_language_observations else None
            ),
        }

    scenarios: list[dict[str, Any]] = []
    for seconds_per_request in (1, 5, 10, 30, 60):
        for concurrency in (1, 8, 64, 256):
            scenarios.append({
                "assumed_seconds_per_distinct_git_line_history": seconds_per_request,
                "ideal_concurrency": concurrency,
                **duration(request_count * seconds_per_request / concurrency),
            })

    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "kind": "cardinality_and_arithmetic_scenarios_not_a_git_benchmark",
        "inputs": {
            "ledger": str(args.ledger),
            "ledger_sha256": sha256_file(args.ledger),
            "included_rows_only": True,
        },
        "cardinality": {
            "rows": int(len(frame)),
            "unique_process_requests": request_count,
            "duplicate_rows_reused_by_request_id": int(len(frame) - request_count),
            "unique_observation_files": observation_count,
            "unique_repository_paths": int(
                frame[["repo_slug", "path", "language"]].drop_duplicates().shape[0]
            ),
            "repositories": int(frame.repo_slug.nunique()),
            "request_to_observation_ratio": request_count / observation_count,
            "observation_groups_with_multiple_requests": int((observation_counts > 1).sum()),
            "requests_in_multi_request_observation_groups": int(
                observation_counts[observation_counts > 1].sum()
            ),
            "max_requests_in_one_observation_group": int(observation_counts.max()),
            "observation_scoped_operations_avoided_by_exact_batching": reusable,
            "observation_scoped_operation_reduction_fraction": reusable / request_count,
        },
        "by_language": by_language,
        "runtime_scenarios": scenarios,
        "interpretation": {
            "git_line_history_lower_bound": (
                f"There are up to {request_count} distinct entity-range histories; exact observation "
                "batching does not claim to merge different entity ranges."
            ),
            "safe_reuse": (
                "The engine reuses only exact revision/path blobs, exact content-hash parser "
                "results, exact revision/path rename chains, and exact revision/path/line-range "
                "Git -L results."
            ),
            "required_gate": (
                "Benchmark a deterministic stratified sample after repository/source "
                "materialization, then choose worker concurrency from measured p50/p95 runtime, "
                "memory, disk, and network behavior."
            ),
        },
        "generated_by": str(SCRIPT),
        "generated_by_sha256": sha256_file(SCRIPT),
        "full_process_run_launched": False,
    }
    atomic_text(args.json, json.dumps(report, indent=2, sort_keys=True) + "\n")

    rows = [
        "# Process metric workload estimate",
        "",
        "This is an exact cardinality audit plus arithmetic runtime scenarios; it is not a Git benchmark.",
        "",
        f"- Extractable ledger rows: **{len(frame):,}**",
        f"- Distinct process requests: **{request_count:,}**",
        f"- Exact repository/revision/path/language observations: **{observation_count:,}**",
        f"- Distinct repository/path/language keys: **{report['cardinality']['unique_repository_paths']:,}**",
        f"- Exact observation-scoped operations avoided by batching: **{reusable:,} ({reusable / request_count:.1%})**",
        f"- Requests in multi-request observation groups: **{report['cardinality']['requests_in_multi_request_observation_groups']:,}**",
        "",
        "## Arithmetic wall-time scenarios",
        "",
        "| Seconds per distinct entity history | Ideal workers | Wall hours | Wall days |",
        "|---:|---:|---:|---:|",
    ]
    for scenario in scenarios:
        rows.append(
            "| {assumed_seconds_per_distinct_git_line_history} | {ideal_concurrency} | "
            "{hours:.2f} | {days:.2f} |".format(**scenario)
        )
    rows.extend([
        "",
        "These figures assume perfect parallel scaling and exclude parsing, I/O, retries, and scheduling overhead.",
        f"At 10 seconds per distinct request, serial execution is {request_count * 10 / 86400:.2f} days; ideal 64-way execution is {request_count * 10 / 64 / 3600:.2f} hours.",
        f"At 60 seconds per request, serial execution is {request_count * 60 / 86400:.2f} days; ideal 64-way execution is {request_count * 60 / 64 / 3600:.2f} hours.",
        "",
        "## Exact optimization now implemented",
        "",
        "Requests sharing an exact repository, faulty revision, path, and language are co-located in one shard and one worker batch. Bounded caches reuse only exact blob, parser, rename, commit/diff, mailmap, and `git -L` keys. Different entity ranges are never merged, so entity-history semantics are unchanged. The expensive upper bound remains one `git -L` traversal per distinct entity range; a stratified real-repository benchmark is required before the full run.",
        "",
    ])
    atomic_text(args.markdown, "\n".join(rows))
    print(json.dumps({
        "rows": len(frame), "unique_process_requests": request_count,
        "unique_observation_files": observation_count,
        "observation_scoped_operations_avoided": reusable,
        "json": str(args.json), "markdown": str(args.markdown),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
