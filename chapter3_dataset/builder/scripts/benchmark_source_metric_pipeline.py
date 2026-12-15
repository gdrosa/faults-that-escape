#!/usr/bin/env python3
"""Benchmark source metric extraction and targeted project indexing.

This is a bounded capacity test, not a population metric run.  It samples
prepared source requests by deterministic extraction-request hash and runs one
exact revision from a configurable large repository for each language.  The
report includes population group counts, observed throughput, extrapolated
wall time, and an explicit launch recommendation consumed by the partition
runners.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from custom_static_metrics import EXPERIMENT, sha256_file


SCRIPT = Path(__file__).resolve()
STATIC_ENGINE = SCRIPT.with_name("custom_static_metrics.py")
PROJECT_ENGINE = SCRIPT.with_name("project_source_index.py")
DEFAULT_REQUESTS = EXPERIMENT / "data/production/source_metric_requests/faulty/shards"
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_REPOSITORIES = EXPERIMENT / "data/interim/repository_materialization_status.parquet"
DEFAULT_CACHE = EXPERIMENT / "cache/project_index_benchmark"
DEFAULT_REPORT = EXPERIMENT / "results/validation/source_metric_capacity_benchmark.json"
DEFAULT_OUTPUT = EXPERIMENT / "results/validation/source_metric_capacity_benchmark"
DEFAULT_REPRESENTATIVES = {
    "cpp": "apache/incubator-doris",
    "java": "jetbrains/intellij-community",
    "python": "pandas-dev/pandas",
}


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


def request_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.glob("shard-*-of-*.parquet"))
    if not paths:
        raise ValueError(f"no prepared source requests in {directory}")
    return paths


def hash_int(value: object) -> int:
    # Fifteen hexadecimal digits fit a signed int64, which keeps pandas'
    # deterministic nsmallest selection on a numeric dtype.
    return int(hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:15], 16)


def deterministic_static_sample(paths: Sequence[Path], per_language: int) -> pd.DataFrame:
    retained: dict[str, pd.DataFrame] = {}
    for path in paths:
        frame = pd.read_parquet(path).fillna("")
        frame["_benchmark_hash"] = frame.extraction_request_id.map(hash_int)
        for language in ("cpp", "java", "python"):
            candidates = frame[frame.language.astype(str).str.lower() == language]
            if candidates.empty:
                continue
            combined = pd.concat([retained.get(language, candidates.iloc[0:0]), candidates], ignore_index=True)
            retained[language] = combined.nsmallest(per_language, "_benchmark_hash")
    missing = [language for language in ("cpp", "java", "python") if len(retained.get(language, [])) < per_language]
    if missing:
        raise ValueError(f"insufficient benchmark rows for languages: {missing}")
    return pd.concat([retained[language] for language in ("cpp", "java", "python")], ignore_index=True).drop(
        columns=["_benchmark_hash"],
    )


def find_representative_rows(
    paths: Sequence[Path], representatives: dict[str, str],
) -> dict[str, dict[str, Any]]:
    retained: dict[str, tuple[int, dict[str, Any]]] = {}
    slug_to_language = {slug.lower(): language for language, slug in representatives.items()}
    for path in paths:
        frame = pd.read_parquet(path).fillna("")
        subset = frame[frame.repo_slug.astype(str).str.lower().isin(slug_to_language)]
        subset = subset[
            (subset.candidate_path.astype(str) != "")
            & (subset.function_name.astype(str) != "")
            & (subset.faulty_revision.astype(str) != "")
        ]
        for row in subset.to_dict(orient="records"):
            language = slug_to_language[str(row["repo_slug"]).lower()]
            if str(row.get("language", "")).lower() != language:
                continue
            score = hash_int(row["extraction_request_id"])
            if language not in retained or score < retained[language][0]:
                retained[language] = (score, row)
    missing = sorted(set(representatives) - set(retained))
    if missing:
        raise ValueError(f"no representative project request found for: {missing}")
    return {language: retained[language][1] for language in sorted(retained)}


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def directory_bytes(path: Path) -> int:
    completed = subprocess.run(
        ["du", "-sb", str(path)], check=False, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        return -1
    return int(completed.stdout.split()[0])


def canonical_group_counts(ledger_path: Path, repository_slugs: set[str]) -> dict[str, Any]:
    columns = [
        "row_id", "included_in_extractable_universe", "repo_slug",
        "faulty_revision", "language",
    ]
    frame = pd.read_parquet(ledger_path, columns=columns).fillna("")
    frame = frame[frame.included_in_extractable_universe.astype(bool)].copy()
    valid = frame[
        (frame.repo_slug.astype(str) != "")
        & (frame.faulty_revision.astype(str) != "")
        & (frame.language.astype(str) != "")
    ].copy()
    valid["repo_slug_normalized"] = valid.repo_slug.astype(str).str.lower()
    groups = valid.drop_duplicates(["repo_slug_normalized", "faulty_revision", "language"])
    available = groups[groups.repo_slug_normalized.isin(repository_slugs)]
    return {
        "canonical_rows": int(len(frame)),
        "canonical_unique_row_ids": int(frame.row_id.nunique()),
        "groups_with_repository_revision_language": int(len(groups)),
        "groups_in_materialized_repositories": int(len(available)),
        "groups_without_materialized_repository": int(len(groups) - len(available)),
        "distinct_repositories": int(groups.repo_slug_normalized.nunique()),
        "groups_by_language": groups.language.value_counts().sort_index().to_dict(),
        "materialized_groups_by_language": available.language.value_counts().sort_index().to_dict(),
        "caret_parent_groups": int(groups.faulty_revision.astype(str).str.contains("\\^", regex=True).sum()),
    }


def run_command(command: list[str], timeout: int | None = None) -> tuple[subprocess.CompletedProcess[str] | None, float, str]:
    started = time.monotonic()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        completed = subprocess.CompletedProcess(
            command, process.returncode, stdout=stdout, stderr=stderr,
        )
        return completed, time.monotonic() - started, "completed"
    except subprocess.TimeoutExpired as exc:
        # The engine may be waiting in git grep. Kill its process group so the
        # bounded benchmark never leaves an orphaned Git scan behind.
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return None, time.monotonic() - started, f"timeout_after_{timeout}s: {exc}"


def parse_representatives(values: Sequence[str]) -> dict[str, str]:
    result = dict(DEFAULT_REPRESENTATIVES)
    for value in values:
        language, separator, slug = value.partition("=")
        language = language.strip().lower()
        slug = slug.strip().lower()
        if not separator or language not in {"cpp", "java", "python"} or not slug:
            raise ValueError(f"invalid --representative {value!r}; expected language=owner/repo")
        result[language] = slug
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-dir", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--repository-status", type=Path, default=DEFAULT_REPOSITORIES)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--static-per-language", type=int, default=100)
    parser.add_argument("--static-workers-estimate", type=int, default=8)
    parser.add_argument("--project-workers-estimate", type=int, default=4)
    parser.add_argument("--project-timeout-seconds", type=int, default=300)
    parser.add_argument("--representative", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.static_per_language < 1:
        parser.error("--static-per-language must be positive")

    request_dir = args.request_dir.resolve()
    paths = request_paths(request_dir)
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            parser.error(f"{output_dir} is nonempty; use --overwrite for benchmark artifacts")
        allowed = {"static", "project", "static_sample.parquet", "project_benchmark_requests.parquet", "logs"}
        unexpected = sorted(path.name for path in output_dir.iterdir() if path.name not in allowed)
        if unexpected:
            parser.error(f"refusing benchmark overwrite with unexpected paths: {unexpected}")
        for child in list(output_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    logs = output_dir / "logs"
    logs.mkdir(exist_ok=True)

    repository_status_path = args.repository_status.resolve()
    repository_status = pd.read_parquet(repository_status_path).fillna("")
    available_statuses = {"cloned", "cached_verified"}
    available_rows = repository_status[
        repository_status.status.astype(str).isin(available_statuses)
    ].copy()
    available_slugs = set(available_rows.repo_slug.astype(str).str.lower())
    repo_records = {
        str(row["repo_slug"]).lower(): row
        for row in available_rows.to_dict(orient="records")
    }
    population = canonical_group_counts(args.ledger.resolve(), available_slugs)

    static_sample = deterministic_static_sample(paths, args.static_per_language)
    static_sample_path = output_dir / "static_sample.parquet"
    static_sample.to_parquet(static_sample_path, index=False)
    static_output = output_dir / "static"
    static_command = [
        sys.executable, str(STATIC_ENGINE), "--input", str(static_sample_path),
        "--output-dir", str(static_output), "--source-side", "faulty",
        "--shard-size", str(max(1, len(static_sample))), "--no-resume",
    ]
    static_completed, static_seconds, static_state = run_command(static_command)
    (logs / "static.stdout.log").write_text(
        static_completed.stdout if static_completed else "", encoding="utf-8",
    )
    (logs / "static.stderr.log").write_text(
        static_completed.stderr if static_completed else static_state, encoding="utf-8",
    )
    static_rows = read_jsonl(sorted(static_output.glob("part-*.jsonl"))) if static_output.is_dir() else []
    static_statuses = Counter(str(row.get("entity_match_status")) for row in static_rows)
    source_scopes = static_sample.source_scope.astype(str).value_counts().sort_index().to_dict()
    candidate_rows_per_side = sum(len(pd.read_parquet(path, columns=["row_id"])) for path in paths)
    static_rate = len(static_rows) / static_seconds if static_seconds > 0 else 0.0
    static_estimated_seconds = (
        2 * candidate_rows_per_side / static_rate / args.static_workers_estimate
        if static_rate > 0 else None
    )
    static_internal_errors = sum(
        row.get("parser_status") == "extractor_internal_error" for row in static_rows
    )

    representatives = parse_representatives(args.representative)
    representative_rows = find_representative_rows(paths, representatives)
    project_requests = pd.DataFrame([representative_rows[language] for language in sorted(representative_rows)])
    project_request_path = output_dir / "project_benchmark_requests.parquet"
    project_requests.to_parquet(project_request_path, index=False)
    project_results: list[dict[str, Any]] = []
    project_cache = args.cache_dir.resolve()
    for language, row in sorted(representative_rows.items()):
        slug = str(row["repo_slug"]).lower()
        one_path = output_dir / "project" / language / "request.parquet"
        one_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_parquet(one_path, index=False)
        one_output = output_dir / "project" / language / "output"
        command = [
            sys.executable, str(PROJECT_ENGINE), "--input", str(one_path),
            "--repository-status", str(repository_status_path),
            "--cache-dir", str(project_cache), "--output-dir", str(one_output),
            "--source-side", "faulty", "--index-mode", "targeted",
            "--limit-revisions", "1", "--no-resume",
        ]
        completed, seconds, state = run_command(command, args.project_timeout_seconds)
        (logs / f"project-{language}.stdout.log").write_text(
            completed.stdout if completed else "", encoding="utf-8",
        )
        (logs / f"project-{language}.stderr.log").write_text(
            completed.stderr if completed else state, encoding="utf-8",
        )
        output_rows = read_jsonl(sorted(one_output.glob("part-*.jsonl"))) if one_output.is_dir() else []
        manifest_paths = sorted(one_output.glob("run-*.manifest.json")) if one_output.is_dir() else []
        manifest = json.loads(manifest_paths[-1].read_text(encoding="utf-8")) if manifest_paths else {}
        diagnostics = output_rows[0].get("project_index_diagnostics", {}) if output_rows else {}
        repo_path_value = str(repo_records.get(slug, {}).get("repo_cache_path", ""))
        repo_path = Path(repo_path_value)
        if repo_path_value and not repo_path.is_absolute():
            repo_path = EXPERIMENT / repo_path
        project_results.append({
            "language": language, "repo_slug": slug,
            "repository_cache_bytes": directory_bytes(repo_path) if repo_path.is_dir() else -1,
            "requested_revision": str(row.get("faulty_revision", "")),
            "candidate_path": str(row.get("candidate_path", "")),
            "function_name": str(row.get("function_name", "")),
            "benchmark_selection": "minimum_sha256(extraction_request_id); benchmark-only, not canonical selection",
            "state": state, "exit_code": completed.returncode if completed else None,
            "wall_seconds": seconds, "output_rows": len(output_rows),
            "revision_group_statuses": manifest.get("revision_group_statuses", {}),
            "entity_match_status": output_rows[0].get("entity_match_status") if output_rows else None,
            "project_metric_status_counts": (
                dict(Counter(output_rows[0].get("project_metric_status_map", {}).values()))
                if output_rows else {}
            ),
            "tree_files": diagnostics.get("tree_files"),
            "parsed_files": diagnostics.get("parsed_files"),
            "parsed_file_fraction": diagnostics.get("parsed_file_fraction"),
            "query_count": diagnostics.get("query_count"),
            "query_cache_hits": diagnostics.get("query_cache_hits"),
            "query_status_counts": diagnostics.get("query_status_counts"),
            "query_error_count": len(diagnostics.get("query_errors", {})),
            "missing_blob_count": diagnostics.get("missing_blob_count"),
            "discovery_incomplete_reasons": diagnostics.get("discovery_incomplete_reasons", []),
        })

    completed_project = [
        item for item in project_results
        if item["state"] == "completed" and item["exit_code"] == 0 and item["output_rows"] == 1
    ]
    project_mean = (
        sum(item["wall_seconds"] for item in completed_project) / len(completed_project)
        if completed_project else None
    )
    projected_project_seconds = (
        population["groups_in_materialized_repositories"] * project_mean / args.project_workers_estimate
        if project_mean is not None else None
    )
    project_prerequisites_ok = (
        len(completed_project) == len(representatives)
        and all(item["query_error_count"] == 0 for item in completed_project)
    )
    # Three large repositories establish targeted-mode behavior, but are not a
    # sufficient distributional sample for approving ~149k revision groups.
    project_launch_recommended = False

    report = {
        "schema_version": 1, "engine": "benchmark_source_metric_pipeline",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "bounded_benchmark_only": True,
        "population": population,
        "static": {
            "sample_rows": len(static_sample),
            "sample_rows_by_language": static_sample.language.value_counts().sort_index().to_dict(),
            "sample_source_scope_counts": source_scopes,
            "wall_seconds": static_seconds, "rows_per_second_single_process": static_rate,
            "output_rows": len(static_rows), "entity_match_status_counts": dict(sorted(static_statuses.items())),
            "internal_error_rows": static_internal_errors,
            "candidate_rows_per_side": candidate_rows_per_side,
            "projected_both_sides_wall_seconds_at_workers": static_estimated_seconds,
            "workers_assumed": args.static_workers_estimate,
            "full_launch_recommended": (
                static_completed is not None and static_completed.returncode == 0
                and len(static_rows) == len(static_sample) and static_internal_errors == 0
            ),
            "command": static_command,
        },
        "project_index": {
            "mode": "targeted", "representatives": project_results,
            "successful_representatives": len(completed_project),
            "representative_prerequisites_ok": project_prerequisites_ok,
            "mean_seconds_per_large_repository_revision": project_mean,
            "projected_materialized_groups_wall_seconds_at_workers": projected_project_seconds,
            "workers_assumed": args.project_workers_estimate,
            "full_launch_recommended": project_launch_recommended,
            "launch_gate_reason": (
                "Three large-repository measurements are insufficient to extrapolate the highly "
                "skewed 148k-group workload; run a stratified revision benchmark after missing "
                "promised blobs/fixed-source prerequisites are materialized. Whole-tree mode is "
                "not authorized."
            ),
        },
        "artifacts": {
            "request_directory": str(request_dir),
            "static_sample": {"path": str(static_sample_path), "sha256": sha256_file(static_sample_path)},
            "project_benchmark_requests": {"path": str(project_request_path), "sha256": sha256_file(project_request_path)},
            "output_directory": str(output_dir),
            "repository_status": {"path": str(repository_status_path), "sha256": sha256_file(repository_status_path)},
        },
        "implementations": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(STATIC_ENGINE): sha256_file(STATIC_ENGINE),
            str(PROJECT_ENGINE): sha256_file(PROJECT_ENGINE),
        },
    }
    report_path = args.report.resolve()
    atomic_json(report, report_path)
    print(json.dumps({
        "report": str(report_path),
        "static_full_launch_recommended": report["static"]["full_launch_recommended"],
        "project_full_launch_recommended": report["project_index"]["full_launch_recommended"],
        "population_groups": population["groups_with_repository_revision_language"],
        "materialized_groups": population["groups_in_materialized_repositories"],
    }, indent=2, sort_keys=True))
    return 0 if report["static"]["full_launch_recommended"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
