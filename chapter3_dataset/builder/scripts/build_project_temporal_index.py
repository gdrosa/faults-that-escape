#!/usr/bin/env python3
"""Build resumable repository-temporal indexes for exact project metrics.

For each repository/language in a canonical project-request population this
stage unions the immutable source blob OIDs across all requested revisions,
verifies that the source-coverage stage materialized every blob, parses each
unique blob at most once into the shared content-addressed fact cache, and
builds a compact SQLite inverted index from lexical identifiers to blob OIDs.

Revision trees remain Git-exact snapshots.  Their tree/blob-set digests are
registered in the temporal database, so the project extractor can compose a
requested revision by intersecting identifier postings with its cached tree.
No source value from a released metric artifact is read.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from custom_static_metrics import EXPERIMENT, clean, sha256_file
from project_source_coverage import (
    request_paths,
    validate_partition_contract,
    load_tree,
)
from project_source_index import (
    BLOB_FACT_CACHE_VERSION,
    CONTRACT_PATH,
    ENGINE_VERSION,
    PROJECT_SEMANTICS_PATH,
    SCRIPT as PROJECT_ENGINE,
    SEMANTICS_PATH,
    TEMPORAL_INDEX_SCHEMA_VERSION,
    atomic_gzip_json,
    batch_blob_contents,
    blob_fact_cache_identity,
    blob_cache_path,
    git_blob_oid,
    group_requests,
    load_repository_status,
    lexical_identifier_strings,
    locally_available_tree_blobs,
    parse_blob,
    read_gzip_json,
    sha256_bytes,
    validate_source_coverage_manifest,
    split_project_request_prerequisites,
    validate_canonical_project_requests,
    canonical_terminal_status,
)
from repository_access_lock import (
    DEFAULT_REPOSITORY_ACCESS_LOCK,
    acquire_repository_access,
    hold_project_pipeline_guards,
)


SCRIPT = Path(__file__).resolve()
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
DEFAULT_REPOSITORIES = EXPERIMENT / "data/interim/repository_materialization_status.parquet"
DEFAULT_CACHE = EXPERIMENT / "cache/project_index"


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


def sha256_lines(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8", errors="surrogatepass"))
        digest.update(b"\n")
    return digest.hexdigest()


def sqlite_integrity(path: Path) -> bool:
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return connection.execute("PRAGMA quick_check").fetchone() == ("ok",)
        finally:
            connection.close()
    except sqlite3.Error:
        return False


def valid_job_manifest(
    manifest_path: Path, database_path: Path, *, union_blob_digest: str,
    revision_digest: str, language: str,
) -> dict[str, Any] | None:
    if not manifest_path.is_file() or not database_path.is_file():
        return None
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            value.get("complete") is not True
            or value.get("temporal_index_schema_version") != TEMPORAL_INDEX_SCHEMA_VERSION
            or value.get("project_engine_version") != ENGINE_VERSION
            or value.get("union_blob_digest") != union_blob_digest
            or value.get("revision_digest") != revision_digest
            or value.get("blob_fact_cache_identity")
            != blob_fact_cache_identity(language)
            or value.get("implementation", {}).get(str(SCRIPT))
            != sha256_file(SCRIPT)
            or value.get("implementation", {}).get(str(PROJECT_ENGINE))
            != sha256_file(PROJECT_ENGINE)
            or value.get("database", {}).get("sha256") != sha256_file(database_path)
            or not sqlite_integrity(database_path)
        ):
            return None
        return value
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def initialize_database(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=FILE;
        PRAGMA locking_mode=EXCLUSIVE;
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE blob_facts (
            blob_oid TEXT PRIMARY KEY,
            source_size_bytes INTEGER NOT NULL,
            identifier_count INTEGER NOT NULL,
            parse_status TEXT NOT NULL,
            facts_cache_path TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE identifier_postings (
            identifier TEXT NOT NULL,
            blob_oid TEXT NOT NULL,
            PRIMARY KEY (identifier, blob_oid)
        ) WITHOUT ROWID;
        CREATE TABLE revisions (
            resolved_revision TEXT PRIMARY KEY,
            tree_digest TEXT NOT NULL,
            source_path_count INTEGER NOT NULL,
            unique_blob_count INTEGER NOT NULL,
            blob_set_digest TEXT NOT NULL
        ) WITHOUT ROWID;
    """)


def write_metadata(connection: sqlite3.Connection, values: Mapping[str, Any]) -> None:
    connection.executemany(
        "INSERT INTO metadata(key, value) VALUES (?, ?)",
        [(str(key), json.dumps(value, sort_keys=True)) for key, value in values.items()],
    )


def build_one_index(job: Mapping[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    repo_slug = str(job["repo_slug"])
    language = str(job["language"])
    repo_path = Path(str(job["repo_cache_path"]))
    cache = Path(str(job["cache_dir"]))
    output_dir = Path(str(job["output_dir"]))
    blob_oids = sorted(set(map(str, job["blob_oids"])))
    revisions = list(job["revisions"])
    union_blob_digest = sha256_lines(blob_oids)
    revision_digest = sha256_lines(
        f"{item['resolved_revision']}\t{item['tree_digest']}\t{item['blob_set_digest']}"
        for item in sorted(revisions, key=lambda value: value["resolved_revision"])
    )
    slug_hash = sha256_bytes(repo_slug.lower().encode("utf-8"))[:20]
    database_path = (
        output_dir / "indexes" / slug_hash / language
        / f"{union_blob_digest[:24]}.sqlite"
    )
    manifest_path = database_path.with_suffix(".manifest.json")
    existing = valid_job_manifest(
        manifest_path, database_path, union_blob_digest=union_blob_digest,
        revision_digest=revision_digest, language=language,
    )
    if existing is not None:
        return {**existing, "cache_hit": True, "job_manifest": str(manifest_path)}

    availability_entries = [
        {"path": f"oid/{oid}", "blob_sha": oid} for oid in blob_oids
    ]
    available, availability = locally_available_tree_blobs(repo_path, availability_entries)
    missing = sorted(set(blob_oids) - available)
    if missing:
        raise RuntimeError(
            f"{repo_slug}/{language}: {len(missing)} temporal blobs unavailable; "
            f"sample={missing[:5]}"
        )

    database_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=database_path.name + ".", suffix=".tmp.sqlite",
        dir=database_path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_text)
    temporary.unlink(missing_ok=True)
    parse_statuses: Counter[str] = Counter()
    parser_cache_hits = parser_cache_misses = 0
    posting_rows = identifier_total = 0
    source_bytes = 0
    try:
        connection = sqlite3.connect(temporary)
        try:
            initialize_database(connection)
            connection.execute("BEGIN")
            for blob_oid, content in batch_blob_contents(repo_path, blob_oids):
                if git_blob_oid(content, len(blob_oid)) != blob_oid:
                    raise RuntimeError(f"Git blob identity mismatch: {repo_slug}/{blob_oid}")
                source_bytes += len(content)
                facts_path = blob_cache_path(cache, language, blob_oid)
                facts: dict[str, Any] = {}
                if facts_path.is_file():
                    raw = read_gzip_json(facts_path)
                    if (
                        raw.get("engine_version") == BLOB_FACT_CACHE_VERSION
                        and raw.get("cache_identity")
                        == blob_fact_cache_identity(language)
                        and raw.get("language") == language
                        and raw.get("blob_sha") == blob_oid
                    ):
                        facts = dict(raw.get("facts", {}))
                        parser_cache_hits += 1
                if not facts:
                    facts = parse_blob(content, language)
                    atomic_gzip_json(facts_path, {
                        "schema_version": 1,
                        "engine_version": BLOB_FACT_CACHE_VERSION,
                        "cache_identity": blob_fact_cache_identity(language),
                        "language": language,
                        "blob_sha": blob_oid,
                        "facts": facts,
                    })
                    parser_cache_misses += 1
                parse_status = str(facts.get("parse_status", "parser_error"))
                parse_statuses[parse_status] += 1
                identifiers = sorted(lexical_identifier_strings(content, language))
                identifier_total += len(identifiers)
                connection.execute(
                    "INSERT INTO blob_facts VALUES (?, ?, ?, ?, ?)",
                    (blob_oid, len(content), len(identifiers), parse_status, str(facts_path)),
                )
                connection.executemany(
                    "INSERT INTO identifier_postings VALUES (?, ?)",
                    ((identifier, blob_oid) for identifier in identifiers),
                )
                posting_rows += len(identifiers)
            for revision in revisions:
                connection.execute(
                    "INSERT OR REPLACE INTO revisions VALUES (?, ?, ?, ?, ?)",
                    (
                        revision["resolved_revision"], revision["tree_digest"],
                        int(revision["source_path_count"]),
                        int(revision["unique_blob_count"]),
                        revision["blob_set_digest"],
                    ),
                )
            write_metadata(connection, {
                "schema_version": TEMPORAL_INDEX_SCHEMA_VERSION,
                "project_engine_version": ENGINE_VERSION,
                "blob_fact_cache_identity": blob_fact_cache_identity(language),
                "repo_slug": repo_slug,
                "language": language,
                "repo_cache_path": str(repo_path),
                "union_blob_digest": union_blob_digest,
                "revision_digest": revision_digest,
                "unique_blob_count": len(blob_oids),
                "revision_count": len(revisions),
                "identifier_posting_count": posting_rows,
                "complete": True,
            })
            connection.commit()
            check = connection.execute("PRAGMA quick_check").fetchone()
            if check != ("ok",):
                raise RuntimeError(f"SQLite quick_check failed: {check}")
        finally:
            connection.close()
        os.replace(temporary, database_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    result = {
        "schema_version": 1,
        "engine": "repository_temporal_source_index_job",
        "complete": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_engine_version": ENGINE_VERSION,
        "temporal_index_schema_version": TEMPORAL_INDEX_SCHEMA_VERSION,
        "blob_fact_cache_identity": blob_fact_cache_identity(language),
        "repo_slug": repo_slug,
        "language": language,
        "repo_cache_path": str(repo_path),
        "union_blob_digest": union_blob_digest,
        "revision_digest": revision_digest,
        "unique_blob_count": len(blob_oids),
        "revision_count": len(revisions),
        "source_path_occurrences_across_revision_snapshots": int(
            sum(int(item["source_path_count"]) for item in revisions)
        ),
        "source_bytes_scanned_once_per_unique_blob": source_bytes,
        "identifier_posting_count": posting_rows,
        "identifier_occurrences_after_per_blob_deduplication": identifier_total,
        "parser_fact_cache_hits": parser_cache_hits,
        "parser_fact_cache_misses": parser_cache_misses,
        "parse_status_counts": dict(sorted(parse_statuses.items())),
        "availability": availability,
        "database": {
            "path": str(database_path), "sha256": sha256_file(database_path),
            "bytes": database_path.stat().st_size,
        },
        "wall_seconds": time.monotonic() - started,
        "cache_hit": False,
        "job_manifest": str(manifest_path),
        "implementation": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(PROJECT_ENGINE): sha256_file(PROJECT_ENGINE),
        },
    }
    atomic_json(manifest_path, result)
    return result


def plan_and_build_repository_language(
    *, repo_slug: str, language: str, repo_path_text: str,
    requested_revisions: Sequence[str], cache: Path, output_dir: Path,
) -> dict[str, Any]:
    """Stream exact trees into one blob union, then materialize its index."""
    blob_oids: set[str] = set()
    revisions: dict[str, dict[str, Any]] = {}
    tree_cache_hits = source_path_occurrences = 0
    for requested_revision in sorted(set(requested_revisions)):
        resolved, status, entries, cache_hit = load_tree(
            Path(repo_path_text), repo_slug, requested_revision, language, cache,
        )
        if status != "ok" or not entries:
            raise RuntimeError(
                f"tree prerequisite failed for {repo_slug}@{requested_revision}/{language}: {status}"
            )
        tree_cache_hits += int(cache_hit)
        source_path_occurrences += len(entries)
        oids = sorted({str(item["blob_sha"]) for item in entries})
        blob_oids.update(oids)
        revision_record = {
            "resolved_revision": resolved,
            "tree_digest": sha256_bytes(
                "\n".join(
                    f"{item['path']}\t{item['blob_sha']}" for item in entries
                ).encode("utf-8")
            ),
            "source_path_count": len(entries),
            "unique_blob_count": len(oids),
            "blob_set_digest": sha256_lines(oids),
        }
        observed = revisions.get(resolved)
        if observed is not None and observed != revision_record:
            raise RuntimeError(f"immutable revision tree changed: {repo_slug}@{resolved}")
        revisions[resolved] = revision_record
    result = build_one_index({
        "repo_slug": repo_slug, "language": language,
        "repo_cache_path": repo_path_text, "blob_oids": sorted(blob_oids),
        "revisions": sorted(revisions.values(), key=lambda item: item["resolved_revision"]),
        "cache_dir": str(cache), "output_dir": str(output_dir),
    })
    result["requested_revision_group_count"] = len(set(requested_revisions))
    result["planning_tree_cache_hit_count"] = tree_cache_hits
    result["planning_source_path_occurrences"] = source_path_occurrences
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-dir", type=Path, required=True)
    parser.add_argument("--canonical-project-requests", type=Path, required=True)
    parser.add_argument("--partition-manifest", type=Path, required=True)
    parser.add_argument("--source-coverage-manifest", type=Path, required=True)
    parser.add_argument("--repository-status", type=Path, default=DEFAULT_REPOSITORIES)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--repo-slug", action="append", default=[])
    parser.add_argument("--max-repositories", type=int)
    parser.add_argument("--full-pass", action="store_true")
    parser.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    parser.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.max_workers < 1:
        parser.error("--max-workers must be positive")
    if args.repository_lock_timeout_seconds < 0:
        parser.error("--repository-lock-timeout-seconds cannot be negative")
    if (
        args.full_pass
        and args.repository_access_lock.resolve()
        != DEFAULT_REPOSITORY_ACCESS_LOCK.resolve()
    ):
        parser.error("full temporal-index pass requires the canonical repository lock")
    if args.max_repositories is not None and args.max_repositories < 1:
        parser.error("--max-repositories must be positive")
    if args.full_pass and (args.repo_slug or args.max_repositories is not None):
        parser.error("--full-pass cannot be combined with repository limits")

    request_dir = args.request_dir.resolve()
    canonical = args.canonical_project_requests.resolve()
    partition_manifest = args.partition_manifest.resolve()
    repository_status = args.repository_status.resolve()
    coverage_manifest = args.source_coverage_manifest.resolve()
    paths = request_paths(request_dir)
    partition_validation = validate_partition_contract(
        canonical_requests=canonical, partition_manifest=partition_manifest,
        request_dir=request_dir, source_side=args.source_side,
    )
    if not partition_validation["valid"]:
        parser.error("partition validation failed: " + "; ".join(partition_validation["errors"][:10]))
    coverage_proof = validate_source_coverage_manifest(
        coverage_manifest, input_path=canonical, repository_status=repository_status,
        source_side=args.source_side,
    )
    frames = [pd.read_parquet(path).fillna("") for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    if args.full_pass:
        binding_errors = validate_canonical_project_requests(
            frame.to_dict(orient="records"), source_side=args.source_side,
        )
        if binding_errors:
            parser.error(
                "canonical project binding validation failed: "
                + json.dumps(binding_errors[:10], sort_keys=True)
            )
    repositories = load_repository_status(repository_status)
    groups, unavailable, terminal = split_project_request_prerequisites(
        frame.to_dict(orient="records"), repositories, args.source_side,
    )
    if unavailable:
        raise RuntimeError(
            f"temporal index prerequisites unavailable for {len(unavailable)} requests"
        )

    wanted = {value.strip().lower() for value in args.repo_slug}
    selected_repositories = sorted({key[0] for key in groups})
    if wanted:
        selected_repositories = [value for value in selected_repositories if value in wanted]
        absent = sorted(wanted - set(selected_repositories))
        if absent:
            parser.error(f"requested repositories absent from project requests: {absent}")
    if args.max_repositories is not None:
        selected_repositories = selected_repositories[:args.max_repositories]
    selected_set = set(selected_repositories)
    selected_groups = [key for key in sorted(groups) if key[0] in selected_set]
    candidate_run = len(selected_groups) != len(groups) or not args.full_pass

    cache = args.cache_dir.resolve()
    revisions_by_job: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    started = time.monotonic()
    for repo_slug, requested_revision, language, repo_path_text in selected_groups:
        job_key = (repo_slug, language, repo_path_text)
        revisions_by_job[job_key].append(requested_revision)

    output_dir = args.output_dir.resolve()
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(args.max_workers, max(1, len(revisions_by_job))),
    ) as pool:
        future_jobs = {
            pool.submit(
                plan_and_build_repository_language,
                repo_slug=key[0], language=key[1], repo_path_text=key[2],
                requested_revisions=revisions_by_job[key], cache=cache,
                output_dir=output_dir,
            ): key
            for key in sorted(revisions_by_job)
        }
        for future in concurrent.futures.as_completed(future_jobs):
            job = future_jobs[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({
                    "repo_slug": str(job[0]),
                    "language": str(job[1]),
                    "exception_type": type(exc).__name__, "error": str(exc)[:4000],
                })
    results.sort(key=lambda item: (item["repo_slug"], item["language"]))
    complete = bool(
        args.full_pass and not candidate_run and not failures
        and len(selected_groups) == len(groups)
        and all(item.get("complete") is True for item in results)
    )
    manifest = {
        "schema_version": 1,
        "engine": "repository_temporal_source_index",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_side": args.source_side,
        "complete": complete,
        "full_pass": bool(args.full_pass),
        "candidate_run": candidate_run,
        "project_engine_version": ENGINE_VERSION,
        "temporal_index_schema_version": TEMPORAL_INDEX_SCHEMA_VERSION,
        "blob_fact_cache_identities": {
            job_language: blob_fact_cache_identity(job_language)
            for job_language in sorted({key[1] for key in revisions_by_job})
        },
        "input_rows": len(frame),
        "canonical_terminal_prerequisite_rows": len(terminal),
        "canonical_terminal_status_counts": dict(sorted(Counter(
            canonical_terminal_status(row) for row in terminal
        ).items())),
        "selected_repository_count": len(selected_repositories),
        "selected_repo_language_index_count": len(revisions_by_job),
        "selected_revision_group_count": len(selected_groups),
        "resolved_revision_snapshot_count": sum(
            int(item.get("revision_count", 0)) for item in results
        ),
        "source_path_occurrences_across_snapshots": sum(
            int(item.get("planning_source_path_occurrences", 0)) for item in results
        ),
        "unique_blob_count_sum_per_repository_language": sum(
            int(item.get("unique_blob_count", 0)) for item in results
        ),
        "tree_cache_hit_count": sum(
            int(item.get("planning_tree_cache_hit_count", 0)) for item in results
        ),
        "job_failure_count": len(failures),
        "job_failures": failures,
        "wall_seconds": time.monotonic() - started,
        "repository_access": {
            "lock_path": str(args.repository_access_lock.resolve()),
            "mode": "shared", "timeout_seconds": args.repository_lock_timeout_seconds,
        },
        "inputs": {
            "canonical_project_requests": {
                "path": str(canonical), "sha256": sha256_file(canonical),
            },
            "partition_manifest": {
                "path": str(partition_manifest), "sha256": sha256_file(partition_manifest),
            },
            "request_shards": [
                {"path": str(path), "sha256": sha256_file(path)} for path in paths
            ],
            "repository_status": {
                "path": str(repository_status), "sha256": sha256_file(repository_status),
            },
            "source_coverage_manifest": {
                "path": str(coverage_manifest), "sha256": sha256_file(coverage_manifest),
            },
        },
        "source_coverage_proof": {
            "complete": coverage_proof.get("complete") is True,
            "source_coverage_complete": coverage_proof.get("source_coverage_complete") is True,
            "final_incomplete_revision_groups": coverage_proof.get("final_incomplete_revision_groups"),
            "final_missing_source_blob_path_occurrences": coverage_proof.get(
                "final_missing_source_blob_path_occurrences"
            ),
        },
        "partition_validation": partition_validation,
        "indexes": results,
        "implementation": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(PROJECT_ENGINE): sha256_file(PROJECT_ENGINE),
        },
        "contracts": {
            str(CONTRACT): sha256_file(CONTRACT),
            str(CONTRACT_PATH): sha256_file(CONTRACT_PATH),
            str(SEMANTICS_PATH): sha256_file(SEMANTICS_PATH),
            str(PROJECT_SEMANTICS_PATH): sha256_file(PROJECT_SEMANTICS_PATH),
        },
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "invariants": {
            "source_blobs_union_deduplicated_per_repository_language": True,
            "each_unique_blob_parsed_once_into_content_addressed_fact_cache": True,
            "identifier_postings_conservative_unicode_lexical_superset": True,
            "revision_snapshot_tree_and_blob_set_digests_registered": True,
            "exact_project_status_requires_registered_temporal_snapshot": True,
            "canonical_terminal_rows_require_no_temporal_snapshot": True,
        },
    }
    atomic_json(args.manifest.resolve(), manifest)
    print(json.dumps({
        "manifest": str(args.manifest.resolve()), "complete": complete,
        "indexes": len(results), "failures": len(failures),
        "unique_blob_count_sum": manifest["unique_blob_count_sum_per_repository_language"],
        "wall_seconds": manifest["wall_seconds"],
    }, indent=2, sort_keys=True))
    return 0 if (complete if args.full_pass else not failures) else 1


if __name__ == "__main__":
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument(
        "--repository-access-lock", type=Path,
        default=DEFAULT_REPOSITORY_ACCESS_LOCK,
    )
    probe.add_argument("--repository-lock-timeout-seconds", type=float, default=0.0)
    probe.add_argument("--full-pass", action="store_true")
    parsed, _ = probe.parse_known_args()
    with hold_project_pipeline_guards(parsed.full_pass):
        with acquire_repository_access(
            "shared", parsed.repository_access_lock,
            timeout_seconds=parsed.repository_lock_timeout_seconds,
        ):
            raise SystemExit(main())
