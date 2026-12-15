#!/usr/bin/env python3
"""Assign immutable source observations without dropping released rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
DEFAULT_INPUT = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_OBSERVATIONS = EXPERIMENT / "data/interim/observation_ledger.parquet"
DEFAULT_MAP = EXPERIMENT / "data/interim/row_observation_map.parquet"
DEFAULT_COVERAGE = EXPERIMENT / "results/coverage/observation_population_counts.csv"
DEFAULT_MANIFEST = EXPERIMENT / "manifests/07_observation_ledger.json"

IDENTITY_COLUMNS = [
    "language", "repo_slug", "fixing_commit_sha", "path", "function_name",
    "faulty_code_sha256",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_observation_id(values: list[str]) -> str:
    return hashlib.sha256("\0".join(values).encode("utf-8")).hexdigest()[:24]


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def json_values(values: pd.Series) -> str:
    return json.dumps(sorted(set(map(str, values))), ensure_ascii=False)


def resolved_label(values: pd.Series) -> str:
    labels = sorted(set(map(str, values)))
    return labels[0] if len(labels) == 1 else "conflict"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    parser.add_argument("--row-map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    ledger = pd.read_parquet(args.input).fillna("")
    rows = ledger[ledger.included_in_extractable_universe.astype(bool)].copy()
    if rows.row_id.duplicated().any():
        raise AssertionError("source row_id is not unique")
    for column in IDENTITY_COLUMNS:
        rows[column] = rows[column].astype(str)
    rows["observation_id"] = [
        make_observation_id(list(values))
        for values in rows[IDENTITY_COLUMNS].itertuples(index=False, name=None)
    ]

    grouped = rows.groupby("observation_id", sort=False, dropna=False)
    observations = grouped.agg(
        language=("language", "first"), repo_slug=("repo_slug", "first"),
        fixing_commit_sha=("fixing_commit_sha", "first"),
        faulty_revision=("faulty_revision", "first"), path=("path", "first"),
        function_name=("function_name", "first"),
        faulty_code_sha256=("faulty_code_sha256", "first"),
        canonical_row_id=("row_id", "min"), row_count=("row_id", "size"),
        source_corpus_count=("source_corpus", "nunique"),
        source_corpora_json=("source_corpus", json_values),
        label_values_json=("residuality", json_values),
        residuality=("residuality", resolved_label),
    ).reset_index()
    observations["label_status"] = observations.residuality.map(
        lambda value: "conflicting_source_labels" if value == "conflict"
        else ("resolved_label" if value in {"residual", "non_residual"} else "unresolved_label")
    )
    observations["included_in_labelled_analysis"] = observations.residuality.isin(
        ["residual", "non_residual"]
    )
    observations = observations.sort_values(["language", "observation_id"], kind="stable")

    metadata = observations[[
        "observation_id", "canonical_row_id", "row_count", "residuality", "label_status",
        "included_in_labelled_analysis",
    ]]
    row_map = rows[["row_id", "observation_id", "source_corpus", "source_row_number"]].merge(
        metadata, on="observation_id", how="left", validate="many_to_one"
    )
    row_map = row_map.sort_values(["observation_id", "row_id"], kind="stable")
    row_map["duplicate_rank"] = row_map.groupby("observation_id").cumcount() + 1
    if len(row_map) != len(rows) or row_map.row_id.nunique() != len(rows):
        raise AssertionError("row-to-observation merge changed cardinality")
    if set(row_map.observation_id) != set(observations.observation_id):
        raise AssertionError("observation key mismatch")

    atomic_parquet(observations, args.observations)
    atomic_parquet(row_map, args.row_map)
    coverage = (
        observations.groupby(["language", "residuality", "label_status"], dropna=False)
        .agg(observations=("observation_id", "size"), released_rows=("row_count", "sum"))
        .reset_index().sort_values(["language", "residuality"], kind="stable")
    )
    args.coverage.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = args.coverage.with_suffix(".tmp.csv")
    coverage.to_csv(temporary_csv, index=False)
    temporary_csv.replace(args.coverage)

    manifest: dict[str, Any] = {
        "stage": "observation_ledger", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": str(SCRIPT.relative_to(ROOT)), "generated_by_sha256": sha256_file(SCRIPT),
        "identity_columns": IDENTITY_COLUMNS,
        "input": {"path": str(args.input), "sha256": sha256_file(args.input), "rows": len(ledger)},
        "outputs": {
            "observations": {"path": str(args.observations), "sha256": sha256_file(args.observations), "rows": len(observations)},
            "row_map": {"path": str(args.row_map), "sha256": sha256_file(args.row_map), "rows": len(row_map)},
            "coverage": {"path": str(args.coverage), "sha256": sha256_file(args.coverage), "rows": len(coverage)},
        },
        "counts": {
            "extractable_released_rows": len(rows), "unique_observations": len(observations),
            "duplicate_released_rows": len(rows) - len(observations),
            "residual_observations": int(observations.residuality.eq("residual").sum()),
            "non_residual_observations": int(observations.residuality.eq("non_residual").sum()),
            "unknown_observations": int(observations.residuality.eq("unknown").sum()),
            "conflicting_label_observations": int(observations.residuality.eq("conflict").sum()),
        },
        "complete": True,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = args.manifest.with_suffix(".tmp.json")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary_manifest.replace(args.manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
