#!/usr/bin/env python3
"""Recover the released 4,505-row Python predictor cohort's source lineage.

The released predictor JSONL is a view assembled from two populations.  Its
``commit_sha`` has different meanings in those populations and is not a safe
universal row key.  This builder therefore links each member to the immutable
population ledger using exact source identity and records all candidates when
the released view discarded enough provenance to distinguish revisions.
"""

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
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_CANDIDATES = EXPERIMENT / "data/interim/python_predictor_membership_candidates.parquet"
DEFAULT_SUMMARY = EXPERIMENT / "data/interim/python_predictor_membership_summary.parquet"
DEFAULT_COVERAGE = EXPERIMENT / "results/coverage/python_predictor_membership.csv"
DEFAULT_MANIFEST = EXPERIMENT / "manifests/06_python_predictor_membership.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def observation_id(row: Any) -> str:
    payload = "\0".join(
        str(getattr(row, field, "") or "")
        for field in ("repo_slug", "faulty_revision", "path", "function_name", "faulty_code_sha256")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def candidate_index(frame: pd.DataFrame) -> tuple[dict[tuple[str, ...], list[Any]], dict[tuple[str, ...], list[Any]]]:
    exact: dict[tuple[str, ...], list[Any]] = {}
    global_identity: dict[tuple[str, ...], list[Any]] = {}
    for row in frame.itertuples(index=False):
        identity = (str(row.faulty_code_sha256), str(row.path), str(row.function_name))
        exact.setdefault((str(row.repo_slug), *identity), []).append(row)
        global_identity.setdefault(identity, []).append(row)
    return exact, global_identity


def revision_agrees(recorded: str, candidate: Any) -> bool:
    values = {
        str(candidate.fixing_commit_sha or ""),
        str(candidate.faulty_revision or ""),
        str(candidate.faulty_revision or "").removesuffix("^"),
    }
    return bool(recorded) and recorded in values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--candidates-output", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--coverage-output", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    ledger = pd.read_parquet(args.ledger).fillna("")
    predictor = ledger[ledger.source_corpus.astype(str).eq("python_released_predictor")].copy()
    external = ledger[ledger.source_corpus.astype(str).eq("python_bugsinpy_external")].copy()
    residual = ledger[ledger.source_corpus.astype(str).eq("python_pyresbugs_public")].copy()
    nonresidual = ledger[ledger.source_corpus.astype(str).eq("python_historical_comparison")].copy()
    nonresidual = nonresidual[nonresidual.included_in_extractable_universe.astype(bool)]

    if len(predictor) != 4_505 or predictor.row_id.nunique() != 4_505:
        raise AssertionError(f"expected 4,505 unique predictor rows, found {len(predictor)}")
    native = pd.to_numeric(predictor.native_index, errors="raise").astype(int)
    if sorted(native.tolist()) != list(range(1, 4_506)):
        raise AssertionError("predictor native indices are not exactly 1..4505")
    if len(external) != 505 or external.native_index.nunique() != 505:
        raise AssertionError("external BugsInPy ledger member is not exactly 505 rows")

    indexes = {
        "residual": candidate_index(residual),
        "non_residual": candidate_index(nonresidual),
    }
    external_by_native = {str(row.native_index): row for row in external.itertuples(index=False)}
    candidate_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for member in predictor.sort_values("source_row_number", kind="stable").itertuples(index=False):
        split = str(member.released_split)
        label = str(member.residuality)
        recorded = str(member.faulty_revision or "")
        pool: list[Any]
        link_rule: str
        if split == "test":
            target = external_by_native.get(str(member.native_index))
            if target is None:
                raise AssertionError(f"no external row for native index {member.native_index}")
            checks = (
                str(target.repo_slug) == str(member.repo_slug),
                str(target.fixing_commit_sha) == recorded,
                str(target.path) == str(member.path),
                str(target.function_name) == str(member.function_name),
                str(target.faulty_code_sha256) == str(member.faulty_code_sha256),
                str(target.residuality) == label,
            )
            if not all(checks):
                raise AssertionError(f"external sequence identity mismatch at {member.native_index}: {checks}")
            pool, link_rule = [target], "direct_external_sequence"
        else:
            exact, global_identity = indexes[label]
            identity = (str(member.faulty_code_sha256), str(member.path), str(member.function_name))
            repo_pool = exact.get((str(member.repo_slug), *identity), [])
            revision_pool = [row for row in repo_pool if revision_agrees(recorded, row)]
            if len(revision_pool) == 1:
                pool, link_rule = revision_pool, "exact_identity_and_recorded_revision"
            elif len(repo_pool) == 1:
                pool, link_rule = repo_pool, "exact_identity_recorded_revision_disagrees"
            elif repo_pool:
                pool, link_rule = repo_pool, "exact_identity_revision_ambiguous"
            else:
                cross_repo = global_identity.get(identity, [])
                if len(cross_repo) == 1:
                    pool, link_rule = cross_repo, "exact_identity_unique_repository_rename"
                elif cross_repo:
                    pool, link_rule = cross_repo, "exact_identity_cross_repository_ambiguous"
                else:
                    pool, link_rule = [], "unmatched"

        observations = {observation_id(row) for row in pool}
        if not pool:
            status = "unmatched"
        elif len(observations) == 1:
            status = "unique_observation" if len(pool) == 1 else "duplicate_rows_same_observation"
        else:
            status = "ambiguous_observation"
        selected = min((str(row.row_id) for row in pool), default="") if len(observations) == 1 else ""
        summary_rows.append({
            "predictor_row_id": member.row_id, "predictor_native_index": int(member.native_index),
            "released_split": split, "residuality": label, "recorded_revision": recorded,
            "recorded_repo_slug": member.repo_slug, "candidate_row_count": len(pool),
            "observation_count": len(observations), "membership_status": status,
            "link_rule": link_rule, "selected_population_row_id": selected,
        })
        ordered = sorted(pool, key=lambda row: (observation_id(row), str(row.row_id)))
        for rank, row in enumerate(ordered, start=1):
            candidate_rows.append({
                "predictor_row_id": member.row_id, "predictor_native_index": int(member.native_index),
                "released_split": split, "residuality": label, "membership_status": status,
                "link_rule": link_rule, "candidate_rank": rank,
                "candidate_population_row_id": row.row_id,
                "candidate_observation_id": observation_id(row),
                "candidate_source_corpus": row.source_corpus,
                "candidate_source_row_number": int(row.source_row_number),
                "candidate_repo_slug": row.repo_slug,
                "candidate_fixing_commit_sha": row.fixing_commit_sha,
                "candidate_faulty_revision": row.faulty_revision,
                "candidate_path": row.path, "candidate_function_name": row.function_name,
                "recorded_revision_agrees": revision_agrees(recorded, row),
                "recorded_repo_agrees": str(member.repo_slug) == str(row.repo_slug),
            })

    summary = pd.DataFrame(summary_rows).sort_values("predictor_native_index", kind="stable")
    candidates = pd.DataFrame(candidate_rows).sort_values(
        ["predictor_native_index", "candidate_rank"], kind="stable"
    )
    if len(summary) != 4_505 or summary.predictor_row_id.nunique() != 4_505:
        raise AssertionError("membership summary lost or duplicated predictor rows")
    if int(summary.observation_count.eq(0).sum()) != 0:
        raise AssertionError("at least one predictor member has no population lineage")
    if int(summary.membership_status.eq("ambiguous_observation").sum()) != 11:
        raise AssertionError("unexpected count of irreducibly ambiguous predictor members")
    if int(summary.selected_population_row_id.ne("").sum()) != 4_494:
        raise AssertionError("unexpected unique-observation membership count")

    atomic_parquet(candidates, args.candidates_output)
    atomic_parquet(summary, args.summary_output)
    coverage = (
        summary.groupby(["released_split", "residuality", "membership_status", "link_rule"], dropna=False)
        .size().rename("rows").reset_index().sort_values(
            ["released_split", "residuality", "membership_status", "link_rule"], kind="stable"
        )
    )
    args.coverage_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = args.coverage_output.with_suffix(".tmp.csv")
    coverage.to_csv(temporary_csv, index=False)
    temporary_csv.replace(args.coverage_output)

    manifest = {
        "stage": "python_predictor_membership",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": str(SCRIPT.relative_to(ROOT)),
        "generated_by_sha256": sha256_file(SCRIPT),
        "input": {"path": str(args.ledger), "sha256": sha256_file(args.ledger), "rows": len(ledger)},
        "outputs": {
            "candidates": {"path": str(args.candidates_output), "sha256": sha256_file(args.candidates_output), "rows": len(candidates)},
            "summary": {"path": str(args.summary_output), "sha256": sha256_file(args.summary_output), "rows": len(summary)},
            "coverage": {"path": str(args.coverage_output), "sha256": sha256_file(args.coverage_output), "rows": len(coverage)},
        },
        "counts": {
            "predictor_rows": len(summary), "candidate_links": len(candidates),
            "unique_observation_rows": int(summary.selected_population_row_id.ne("").sum()),
            "ambiguous_observation_rows": int(summary.membership_status.eq("ambiguous_observation").sum()),
            "unmatched_rows": int(summary.membership_status.eq("unmatched").sum()),
        },
        "invariants": {
            "native_indices_exact_1_through_4505": True,
            "external_sequence_identity_exact": True,
            "no_arbitrary_selection_across_observations": True,
            "all_members_have_population_lineage": True,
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
