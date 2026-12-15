#!/usr/bin/env python3
"""Prepare deterministic, side-specific candidate metric request shards.

This stage joins the canonical ledger, expanded row/path candidates, and the
compact source-resolution status. It also emits the fixed-revision retrieval
request table. Candidate rows remain expanded; selection happens only after
exact entity extraction and never uses candidate rank as a tie-breaker.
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

from custom_static_metrics import EXPERIMENT, extraction_request_id, sha256_file


SCRIPT = Path(__file__).resolve()
LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
ROW_CANDIDATES = EXPERIMENT / "data/interim/row_source_candidates.parquet"
FAULTY_STATUS = EXPERIMENT / "data/interim/source_download_status.parquet"
FIXED_STATUS = EXPERIMENT / "data/interim/fixed_source_download_status.parquet"
FIXED_REQUESTS = EXPERIMENT / "data/interim/fixed_source_file_requests.parquet"
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
ENGINE_VERSION = "1.2.0"
CANDIDATE_MAPPING_COLUMNS = [
    "row_id", "source_request_id", "candidate_rank", "candidate_count",
    "candidate_path", "candidate_path_provenance",
]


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


def source_request_id(repo_url: str, revision: str, path: str) -> str:
    identity = "\x1f".join([clean(repo_url), clean(revision), clean(path).lstrip("/")])
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def partition_id(request_id: str, shard_count: int) -> int:
    digest = hashlib.sha256(request_id.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % shard_count


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp.parquet", dir=path.parent)
    os.close(fd)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_status(path: Path) -> pd.DataFrame:
    columns = [
        "source_request_id", "status", "cache_path", "sha256", "resolved_path",
        "resolved_revision", "blob_oid", "repo_cache_path", "error_code",
    ]
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    frame = pd.read_parquet(path)
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"source status lacks columns: {missing}")
    frame = frame[columns].fillna("")
    if frame.source_request_id.duplicated().any():
        duplicates = frame.loc[frame.source_request_id.duplicated(False), "source_request_id"].head(10).tolist()
        raise ValueError(f"source status has duplicate request IDs: {duplicates}")
    return frame


def expanded_candidates(ledger: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    required = set(CANDIDATE_MAPPING_COLUMNS)
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise ValueError(f"row candidate mapping lacks columns: {missing}")
    # A set-derived column list changes order with PYTHONHASHSEED and therefore
    # changes every Parquet byte/hash despite identical semantic rows.  Freeze
    # the schema order so request shards are genuinely reproducible and can be
    # bound byte-for-byte by the benchmark/launcher provenance chain.
    mapping = mapping[CANDIDATE_MAPPING_COLUMNS].copy()
    if mapping.duplicated(["row_id", "candidate_rank"]).any():
        raise ValueError("row candidate mapping duplicates row_id/candidate_rank")
    candidates = ledger.merge(mapping, on="row_id", how="left", validate="one_to_many")
    absent = candidates.source_request_id.isna()
    candidates.loc[absent, "source_request_id"] = ""
    candidates.loc[absent, "candidate_rank"] = 0
    candidates.loc[absent, "candidate_count"] = 0
    candidates.loc[absent, "candidate_path"] = candidates.loc[absent, "path"].fillna("")
    candidates.loc[absent, "candidate_path_provenance"] = "no_source_candidate"
    candidates["candidate_rank"] = candidates.candidate_rank.astype(int)
    candidates["candidate_count"] = candidates.candidate_count.astype(int)
    return candidates


def fixed_side_candidates(ledger: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Build fixed-revision paths independently of historical faulty paths.

    ``ledger.path`` is the path recorded at the fixing commit and is therefore
    the primary fixed-side request. Recovered faulty-revision candidates are
    retained as explicit fallbacks for datasets where no fixed path was
    recorded or no rename occurred. They are never allowed to overwrite the
    primary path or silently multiply a path-independent fixed-code snippet.
    """
    required = set(CANDIDATE_MAPPING_COLUMNS)
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise ValueError(f"row candidate mapping lacks columns: {missing}")
    if mapping.duplicated(["row_id", "candidate_rank"]).any():
        raise ValueError("row candidate mapping duplicates row_id/candidate_rank")
    grouped = {
        str(row_id): frame.sort_values(["candidate_rank", "candidate_path"], kind="stable")
        for row_id, frame in mapping.groupby("row_id", sort=False)
    }
    rows: list[dict[str, Any]] = []
    for ledger_row in ledger.to_dict(orient="records"):
        row_id = str(ledger_row["row_id"])
        historical = grouped.get(row_id)
        by_path: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        recorded_path = clean(ledger_row.get("path")).lstrip("/")
        if recorded_path:
            by_path[recorded_path] = {
                "path": recorded_path,
                "provenance": "recorded_fixed_revision_path",
                "faulty_source_request_ids": [],
                "faulty_candidate_ranks": [],
                "faulty_candidate_provenances": [],
                "snippet_owner": True,
            }
            order.append(recorded_path)
        else:
            # A single path-independent owner preserves fixed_code when no
            # full-file request resolves; it is not a path selection guess.
            by_path[""] = {
                "path": "", "provenance": "fixed_snippet_path_independent_fallback",
                "faulty_source_request_ids": [], "faulty_candidate_ranks": [],
                "faulty_candidate_provenances": [], "snippet_owner": True,
            }
            order.append("")
        if historical is not None:
            for item in historical.to_dict(orient="records"):
                path = clean(item.get("candidate_path")).lstrip("/")
                if not path:
                    continue
                if path not in by_path:
                    by_path[path] = {
                        "path": path,
                        "provenance": "faulty_revision_candidate_path_fallback",
                        "faulty_source_request_ids": [],
                        "faulty_candidate_ranks": [],
                        "faulty_candidate_provenances": [],
                        "snippet_owner": False,
                    }
                    order.append(path)
                record = by_path[path]
                source_id = clean(item.get("source_request_id"))
                if source_id:
                    record["faulty_source_request_ids"].append(source_id)
                record["faulty_candidate_ranks"].append(int(item.get("candidate_rank", 0) or 0))
                provenance = clean(item.get("candidate_path_provenance"))
                if provenance:
                    record["faulty_candidate_provenances"].append(provenance)
        count = len(order)
        for rank, path in enumerate(order, 1):
            item = by_path[path]
            rows.append({
                **ledger_row,
                # Kept only as lineage; fixed retrieval gets a new ID below.
                "source_request_id": "",
                "faulty_source_request_ids_json": json.dumps(
                    sorted(set(item["faulty_source_request_ids"])), separators=(",", ":"),
                ),
                "origin_faulty_candidate_ranks_json": json.dumps(
                    sorted(set(item["faulty_candidate_ranks"])), separators=(",", ":"),
                ),
                "origin_faulty_candidate_provenances_json": json.dumps(
                    sorted(set(item["faulty_candidate_provenances"])), separators=(",", ":"),
                ),
                "candidate_rank": rank, "candidate_count": count,
                "candidate_path": path,
                "fixed_requested_path": path,
                "candidate_path_provenance": item["provenance"],
                "fixed_candidate_path_provenance": item["provenance"],
                "fixed_snippet_fallback_owner": bool(item["snippet_owner"]),
            })
    frame = pd.DataFrame(rows)
    if frame.duplicated(["row_id", "candidate_path"]).any():
        raise AssertionError("fixed candidates duplicate row_id/path")
    return frame


def fixed_retrieval_requests(candidates: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in candidates.to_dict(orient="records"):
        path = clean(row.get("fixed_requested_path") or row.get("candidate_path"))
        revision = clean(row.get("fixing_commit_sha"))
        repo = clean(row.get("repo_url"))
        if not path or not revision or not repo:
            continue
        rows.append({
            "source_request_id": source_request_id(repo, revision, path),
            "language": clean(row.get("language")), "repo_url": repo,
            "repo_slug": clean(row.get("repo_slug")),
            "fixing_commit_sha": revision, "faulty_revision": revision,
            "faulty_revision_kind": "fixed_commit", "path": path,
        })
    frame = pd.DataFrame(rows, columns=[
        "source_request_id", "language", "repo_url", "repo_slug",
        "fixing_commit_sha", "faulty_revision", "faulty_revision_kind", "path",
    ])
    if frame.empty:
        return frame
    consistency = frame.groupby("source_request_id", dropna=False).agg(
        repo=("repo_url", "nunique"), revision=("faulty_revision", "nunique"), path=("path", "nunique")
    )
    if (consistency > 1).any(axis=None):
        raise ValueError("fixed source request ID collision")
    return frame.drop_duplicates("source_request_id").sort_values(
        ["language", "repo_slug", "faulty_revision", "path"], kind="stable",
    ).reset_index(drop=True)


def prepare_side(
    candidates: pd.DataFrame, status: pd.DataFrame, side: str,
) -> pd.DataFrame:
    frame = candidates.copy()
    frame["recorded_path"] = frame.path.fillna("").astype(str)
    if side == "fixed":
        frame["fixed_source_request_id"] = [
            source_request_id(row.repo_url, row.fixing_commit_sha, row.fixed_requested_path)
            if clean(row.repo_url) and clean(row.fixing_commit_sha) and clean(row.fixed_requested_path)
            else ""
            for row in frame.itertuples(index=False)
        ]
        join_key = "fixed_source_request_id"
    else:
        join_key = "source_request_id"
    renamed = status.rename(columns={
        "source_request_id": join_key,
        "status": "retrieval_status", "sha256": "retrieved_source_sha256",
        "resolved_path": "retrieved_resolved_path",
        "resolved_revision": "retrieved_resolved_revision",
        "blob_oid": "retrieved_blob_oid",
        "repo_cache_path": "retrieval_repo_cache_path",
        "error_code": "retrieval_error_code",
    })
    frame = frame.merge(renamed, on=join_key, how="left", validate="many_to_one")
    for column in renamed.columns:
        if column != join_key:
            frame[column] = frame[column].fillna("")
    requested_path_column = "fixed_requested_path" if side == "fixed" else "candidate_path"
    actual_path = frame.retrieved_resolved_path.where(
        frame.retrieved_resolved_path.astype(str).str.len() > 0, frame[requested_path_column],
    ).fillna("")
    frame["source_side"] = side
    frame["candidate_requested_path"] = frame.candidate_path.fillna("")
    frame["candidate_path"] = actual_path
    frame["path"] = actual_path
    if side == "fixed":
        frame["fixed_candidate_path"] = actual_path
        frame["fixed_path"] = actual_path
        frame["fixed_cache_path"] = frame.cache_path.fillna("")
        frame["fixed_revision"] = frame.fixing_commit_sha.fillna("")
    else:
        frame["cache_path"] = frame.cache_path.fillna("")
    has_cache = frame.cache_path.astype(str).str.len() > 0
    snippet_column = "fixed_code" if side == "fixed" else "faulty_code"
    if side == "fixed":
        # A path-independent fixed snippet is evaluated once only when no
        # fixed-revision full file resolved for the row. This prevents the same
        # snippet from producing one artificial exact match per path candidate.
        any_cache_for_row = has_cache.groupby(frame.row_id).transform("any")
        snippet_owner = frame.fixed_snippet_fallback_owner.astype(bool)
        frame.loc[~snippet_owner | (any_cache_for_row & ~has_cache), snippet_column] = ""
    has_snippet = frame[snippet_column].fillna("").astype(str).str.len() > 0
    frame["candidate_preparation_status"] = "source_unavailable"
    frame.loc[has_snippet, "candidate_preparation_status"] = "snippet_fallback"
    frame.loc[has_cache, "candidate_preparation_status"] = "full_file_cache_recorded"
    frame["source_scope"] = ""
    frame.loc[has_cache, "source_scope"] = "full_file"
    request_records = frame.to_dict(orient="records")
    frame["extraction_request_id"] = [
        extraction_request_id(record, side) for record in request_records
    ]
    if frame.duplicated(["extraction_request_id", "source_side"]).any():
        sample = frame.loc[
            frame.duplicated(["extraction_request_id", "source_side"], False),
            ["row_id", "extraction_request_id", "candidate_path"],
        ].head(10).to_dict(orient="records")
        raise ValueError(f"candidate extraction identity collision: {sample}")
    return frame.sort_values(
        ["row_id", "candidate_rank", "extraction_request_id"], kind="stable",
    ).reset_index(drop=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--row-candidates", type=Path, default=ROW_CANDIDATES)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--download-status", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, default=64)
    parser.add_argument("--emit-fixed-source-requests", type=Path)
    parser.add_argument("--include-nonextractable", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.shard_count < 1:
        parser.error("--shard-count must be positive")
    download_status = args.download_status or (
        FIXED_STATUS if args.source_side == "fixed" else FAULTY_STATUS
    )
    ledger = pd.read_parquet(args.ledger).fillna("")
    if ledger.row_id.duplicated().any():
        raise ValueError("ledger row_id is not unique")
    if not args.include_nonextractable:
        ledger = ledger[ledger.included_in_extractable_universe.astype(bool)].copy()
    mapping = pd.read_parquet(args.row_candidates).fillna("")
    faulty_candidates = expanded_candidates(ledger, mapping)
    fixed_candidates = fixed_side_candidates(ledger, mapping)
    candidates = fixed_candidates if args.source_side == "fixed" else faulty_candidates
    if args.emit_fixed_source_requests:
        fixed = fixed_retrieval_requests(fixed_candidates)
        atomic_parquet(fixed, args.emit_fixed_source_requests.resolve())
    prepared = prepare_side(candidates, load_status(download_status.resolve()), args.source_side)
    output_dir = args.output_dir.resolve()
    existing = sorted(output_dir.glob("shard-*-of-*.parquet")) if output_dir.is_dir() else []
    if existing and not args.overwrite:
        raise RuntimeError(f"{output_dir} contains {len(existing)} prepared shards; pass --overwrite explicitly")
    if args.overwrite:
        for path in existing:
            path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared["request_shard"] = [
        partition_id(value, args.shard_count) for value in prepared.extraction_request_id
    ]
    shard_records: list[dict[str, Any]] = []
    for shard, frame in prepared.groupby("request_shard", sort=True):
        path = output_dir / f"shard-{int(shard):03d}-of-{args.shard_count:03d}.parquet"
        atomic_parquet(frame.drop(columns=["request_shard"]), path)
        shard_records.append({
            "shard": int(shard), "path": str(path), "rows": len(frame),
            "sha256": sha256_file(path),
        })
    manifest = {
        "schema_version": 1, "engine": "prepare_metric_requests",
        "engine_version": ENGINE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_side": args.source_side, "shard_count": args.shard_count,
        "partition_formula": "uint64(sha256(extraction_request_id)[0:16],16) modulo shard_count",
        "canonical_rows": int(ledger.row_id.nunique()),
        "candidate_rows": len(prepared),
        "candidate_rows_by_status": prepared.candidate_preparation_status.value_counts().sort_index().to_dict(),
        "canonical_rows_with_multiple_candidates": int((prepared.groupby("row_id").size() > 1).sum()),
        "max_candidates_per_row": int(prepared.groupby("row_id").size().max()),
        "inputs": {
            "ledger": {"path": str(args.ledger.resolve()), "sha256": sha256_file(args.ledger.resolve())},
            "row_candidates": {"path": str(args.row_candidates.resolve()), "sha256": sha256_file(args.row_candidates.resolve())},
            "download_status": {
                "path": str(download_status.resolve()),
                "sha256": sha256_file(download_status.resolve()) if download_status.is_file() else None,
            },
        },
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "implementation": {"path": str(SCRIPT), "sha256": sha256_file(SCRIPT)},
        "shards": shard_records,
        "invariants": {
            "unique_extraction_request_id_side": not prepared.duplicated(["extraction_request_id", "source_side"]).any(),
            "every_canonical_row_has_candidate_or_synthetic_request": prepared.row_id.nunique() == ledger.row_id.nunique(),
            "candidate_rank_not_a_selection_rule": True,
        },
    }
    manifest_path = output_dir.parent / f"{args.source_side}_request_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(manifest_path), "canonical_rows": manifest["canonical_rows"],
        "candidate_rows": len(prepared), "written_shards": len(shard_records),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
