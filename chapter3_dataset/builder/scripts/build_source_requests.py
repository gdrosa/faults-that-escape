#!/usr/bin/env python3
"""Expand the source ledger into deduplicated faulty-file retrieval requests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
REQUESTS = EXPERIMENT / "data/interim/source_file_requests.parquet"
MAPPING = EXPERIMENT / "data/interim/row_source_candidates.parquet"
UNRESOLVED = EXPERIMENT / "results/coverage/source_request_unresolved.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request_id(repo: str, revision: str, path: str) -> str:
    value = "\x1f".join([repo, revision, path])
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def path_candidates(row: pd.Series) -> list[tuple[str, str]]:
    path = str(row.path or "").strip().lstrip("/")
    if path:
        return [(path, "recorded_path")]
    encoded = str(row.path_candidates_json or "").strip()
    if not encoded:
        return []
    try:
        values = json.loads(encoded)
    except json.JSONDecodeError:
        return []
    return [(str(value).strip().lstrip("/"), "diff_path_candidate") for value in values if str(value).strip()]


def main() -> None:
    if not LEDGER.is_file():
        raise FileNotFoundError(LEDGER)
    columns = [
        "row_id", "source_corpus", "language", "included_in_extractable_universe",
        "repo_url", "repo_slug", "fixing_commit_sha", "faulty_revision",
        "faulty_revision_kind", "path", "path_candidates_json", "function_name",
        "faulty_code_sha256",
    ]
    ledger = pd.read_parquet(LEDGER, columns=columns)
    ledger = ledger[ledger.included_in_extractable_universe].copy()

    mappings: list[dict] = []
    unresolved: list[dict] = []
    for row in ledger.itertuples(index=False):
        row_values = pd.Series(row._asdict())
        if not row.repo_url or not row.repo_slug:
            unresolved.append({"row_id": row.row_id, "source_corpus": row.source_corpus,
                               "reason": "missing_or_non_github_repository"})
            continue
        if not row.faulty_revision:
            unresolved.append({"row_id": row.row_id, "source_corpus": row.source_corpus,
                               "reason": "missing_faulty_revision"})
            continue
        candidates = path_candidates(row_values)
        if not candidates:
            unresolved.append({"row_id": row.row_id, "source_corpus": row.source_corpus,
                               "reason": "missing_path_and_diff_candidates"})
            continue
        for rank, (candidate, provenance) in enumerate(candidates, start=1):
            rid = request_id(row.repo_url, row.faulty_revision, candidate)
            mappings.append(
                {
                    "row_id": row.row_id,
                    "source_corpus": row.source_corpus,
                    "source_request_id": rid,
                    "candidate_rank": rank,
                    "candidate_count": len(candidates),
                    "candidate_path": candidate,
                    "candidate_path_provenance": provenance,
                    "function_name": row.function_name,
                    "faulty_code_sha256": row.faulty_code_sha256,
                }
            )

    mapping = pd.DataFrame(mappings)
    if mapping.empty:
        raise AssertionError("no source requests")
    requests = (
        mapping.merge(
            ledger[["row_id", "language", "repo_url", "repo_slug", "fixing_commit_sha",
                    "faulty_revision", "faulty_revision_kind"]],
            on="row_id", how="left", validate="many_to_one",
        )
        .rename(columns={"candidate_path": "path"})
        [["source_request_id", "language", "repo_url", "repo_slug", "fixing_commit_sha",
          "faulty_revision", "faulty_revision_kind", "path"]]
        .drop_duplicates(subset=["source_request_id"], keep="first")
        .sort_values(["language", "repo_slug", "faulty_revision", "path"], kind="stable")
        .reset_index(drop=True)
    )

    if requests.source_request_id.nunique() != len(requests):
        raise AssertionError("non-unique source_request_id")
    check_ids = [request_id(r.repo_url, r.faulty_revision, r.path) for r in requests.itertuples(index=False)]
    if check_ids != requests.source_request_id.tolist():
        raise AssertionError("request ID contract mismatch")

    REQUESTS.parent.mkdir(parents=True, exist_ok=True)
    UNRESOLVED.parent.mkdir(parents=True, exist_ok=True)
    mapping_tmp = MAPPING.with_suffix(".tmp.parquet")
    requests_tmp = REQUESTS.with_suffix(".tmp.parquet")
    unresolved_tmp = UNRESOLVED.with_suffix(".tmp.csv")
    for temporary in (mapping_tmp, requests_tmp, unresolved_tmp):
        temporary.unlink(missing_ok=True)
    mapping.sort_values(["row_id", "candidate_rank"], kind="stable").to_parquet(mapping_tmp, index=False)
    requests.to_parquet(requests_tmp, index=False)
    unresolved_frame = pd.DataFrame(unresolved, columns=["row_id", "source_corpus", "reason"])
    unresolved_frame.to_csv(unresolved_tmp, index=False)
    mapping_tmp.replace(MAPPING)
    requests_tmp.replace(REQUESTS)
    unresolved_tmp.replace(UNRESOLVED)

    request_counts = {
        language: int(value)
        for language, value in requests.groupby("language").size().sort_index().items()
    }
    mapped_rows = mapping.row_id.nunique()
    manifest = {
        "stage": "02_source_file_requests",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": rel(SCRIPT),
        "generated_by_sha256": sha256_file(SCRIPT),
        "inputs": {"ledger": {"path": rel(LEDGER), "sha256": sha256_file(LEDGER), "rows": len(ledger)}},
        "outputs": {
            "requests": {"path": rel(REQUESTS), "rows": len(requests), "sha256": sha256_file(REQUESTS)},
            "row_mapping": {"path": rel(MAPPING), "rows": len(mapping), "mapped_rows": mapped_rows,
                            "sha256": sha256_file(MAPPING)},
            "unresolved": {"path": rel(UNRESOLVED), "rows": len(unresolved_frame),
                           "sha256": sha256_file(UNRESOLVED)},
        },
        "request_counts_by_language": request_counts,
        "invariants": {
            "unique_request_ids": requests.source_request_id.nunique() == len(requests),
            "mapped_plus_unresolved_equals_extractable_rows": mapped_rows + len(unresolved_frame) == len(ledger),
            "multi_file_pyresbugs_diffs_expand_to_candidates_without_guessing": True,
        },
        "notes": [
            "A row may map to multiple diff-derived candidate files; exact snippet/entity matching selects at most one after retrieval.",
            "GitHub raw accepts first-parent expressions such as <fixing_sha>^; successful content is hashed and later pinned to a resolved commit.",
        ],
    }
    manifest_path = EXPERIMENT / "manifests/02_source_file_requests.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"requests": len(requests), "mapped_rows": mapped_rows,
                      "unresolved_rows": len(unresolved_frame), "by_language": request_counts}, indent=2))


if __name__ == "__main__":
    main()
