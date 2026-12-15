#!/usr/bin/env python3
"""Construct and score the fresh post-remediation mechanism reference."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from agent_batch import codebook_vocab
from iid_validation import (
    atomic_json,
    atomic_jsonl,
    kappa,
    read_jsonl,
    sha256,
    unique_map,
    validate_review_entry,
    wilson,
)


ROOT = Path("remediation_iid400")
FACET = "fault_type"


def deterministic_odc_label(row: dict, codebook: dict) -> str:
    acronym_to_odc = codebook["prior_taxonomy"]["acronym_to_odc"]
    odc_to_fault_type = codebook["prior_taxonomy"]["odc_to_fault_type"]
    votes: Counter[str] = Counter()
    for acronym, count in row["source_acronym_counts"].items():
        odc = acronym_to_odc.get(acronym)
        if not odc:
            raise SystemExit(f"{row['record_id']}: acronym missing from frozen crosswalk: {acronym}")
        votes[odc_to_fault_type[odc]] += count
    maximum = max(votes.values())
    winners = [label for label, count in votes.items() if count == maximum]
    return winners[0] if len(winners) == 1 else "unknown"


def load_sample(root: Path) -> tuple[list[dict], dict, dict]:
    manifest_path = root / "validation_sample_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample_path = Path(manifest["sample"]["path"])
    if sha256(sample_path) != manifest["sample"]["sha256"]:
        raise SystemExit("validation sample hash mismatch")
    batch_info = manifest["batches"]
    batch_manifest_path = Path(batch_info["path"])
    if sha256(batch_manifest_path) != batch_info["sha256"]:
        raise SystemExit("validation batch manifest hash mismatch")
    batch_manifest = json.loads(batch_manifest_path.read_text(encoding="utf-8"))
    return read_jsonl(sample_path), manifest, batch_manifest


def validate_chunk(sample_path: Path, output_path: Path) -> tuple[list[dict], list[str]]:
    sample = read_jsonl(sample_path)
    output = read_jsonl(output_path) if output_path.is_file() else []
    errors: list[str] = []
    expected = [row["record_id"] for row in sample]
    actual = [row.get("record_id") for row in output]
    if actual != expected:
        return output, ["record IDs/order do not exactly match the sample chunk"]
    vocab = codebook_vocab()
    for index, (record, result) in enumerate(zip(sample, output), 1):
        if set(result) != {"record_id", FACET}:
            errors.append(f"line {index}: unexpected top-level keys")
        errors.extend(validate_review_entry(
            result.get(FACET), FACET, record,
            f"line {index}/{record['record_id']}", vocab,
        ))
    return output, errors


def cmd_validate_chunk(args: argparse.Namespace) -> None:
    rows, errors = validate_chunk(args.sample_chunk, args.output)
    if errors:
        raise SystemExit(
            f"invalid review chunk ({len(errors)} violations):\n"
            + "\n".join(errors[:100])
        )
    print(f"valid: {args.output} ({len(rows)} records)")


def validate_full(root: Path, path: Path) -> tuple[list[dict], list[str]]:
    sample, _, _ = load_sample(root)
    output = read_jsonl(path) if path.is_file() else []
    errors: list[str] = []
    if [row.get("record_id") for row in output] != [row["record_id"] for row in sample]:
        return output, ["record IDs/order do not exactly match the full sample"]
    vocab = codebook_vocab()
    for index, (record, result) in enumerate(zip(sample, output), 1):
        if set(result) != {"record_id", FACET}:
            errors.append(f"line {index}: unexpected top-level keys")
        errors.extend(validate_review_entry(
            result.get(FACET), FACET, record,
            f"line {index}/{record['record_id']}", vocab,
        ))
    return output, errors


def cmd_merge(args: argparse.Namespace) -> None:
    _, _, batch_manifest = load_sample(args.root)
    merged: list[dict] = []
    for chunk in batch_manifest["chunks"]:
        sample_path = Path(chunk["path"])
        if sha256(sample_path) != chunk["sha256"]:
            raise SystemExit(f"sample chunk hash mismatch: {sample_path}")
        output_path = args.chunks / sample_path.name
        rows, errors = validate_chunk(sample_path, output_path)
        if errors:
            raise SystemExit(
                f"invalid {output_path} ({len(errors)} violations):\n"
                + "\n".join(errors[:100])
            )
        merged.extend(rows)
    atomic_jsonl(args.out, merged)
    rows, errors = validate_full(args.root, args.out)
    if errors:
        raise SystemExit("merged output does not equal the full sample")
    print(f"valid merged review: {args.out} ({len(rows)} records), sha256={sha256(args.out)}")


def cmd_validate_review(args: argparse.Namespace) -> None:
    rows, errors = validate_full(args.root, args.review)
    if errors:
        raise SystemExit(
            f"invalid full review ({len(errors)} violations):\n"
            + "\n".join(errors[:100])
        )
    print(f"valid: {args.review} ({len(rows)} records)")


def cmd_agreement(args: argparse.Namespace) -> None:
    sample, sample_manifest, _ = load_sample(args.root)
    left, left_errors = validate_full(args.root, args.reviewer_a)
    right, right_errors = validate_full(args.root, args.reviewer_b)
    if left_errors or right_errors:
        raise SystemExit("both reviews must validate")
    a_labels = [row[FACET]["label"] for row in left]
    b_labels = [row[FACET]["label"] for row in right]
    matches = sum(a == b for a, b in zip(a_labels, b_labels))
    low, high = wilson(matches, len(sample))
    report = {
        "schema": "post-remediation-two-reviewer-agreement-v1",
        "interpretation": "pre-adjudication process reliability, not campaign accuracy",
        "sample": {"path": sample_manifest["sample"]["path"], "sha256": sample_manifest["sample"]["sha256"], "n": len(sample)},
        "reviewer_a": {"path": str(args.reviewer_a), "sha256": sha256(args.reviewer_a)},
        "reviewer_b": {"path": str(args.reviewer_b), "sha256": sha256(args.reviewer_b)},
        "fault_type": {
            "n": len(sample),
            "matches": matches,
            "disagreements": len(sample) - matches,
            "raw_agreement": matches / len(sample),
            "cohen_kappa": kappa(a_labels, b_labels),
            "wilson_95_interval": [low, high],
        },
    }
    atomic_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_disagreements(args: argparse.Namespace) -> None:
    sample, _, _ = load_sample(args.root)
    left, left_errors = validate_full(args.root, args.reviewer_a)
    right, right_errors = validate_full(args.root, args.reviewer_b)
    if left_errors or right_errors:
        raise SystemExit("both reviews must validate")
    rows = []
    for record, a, b in zip(sample, left, right):
        if args.deterministic_odc and record["mechanism_route"] == "pyresbugs_odc_crosswalk":
            continue
        if a[FACET]["label"] == b[FACET]["label"]:
            continue
        rows.append({
            "record_id": record["record_id"],
            "language": record["language"],
            "residuality": record["residuality"],
            "mechanism_route": record["mechanism_route"],
            "user": record["user"],
            "reviewer_a": a[FACET],
            "reviewer_b": b[FACET],
        })
    atomic_jsonl(args.out, rows)
    print(json.dumps({
        "records": len(rows),
        "facet_decisions": len(rows),
        "contains_campaign_labels": False,
        "path": str(args.out),
        "sha256": sha256(args.out),
    }, indent=2))


def cmd_build_adjudications(args: argparse.Namespace) -> None:
    sample_rows, _, _ = load_sample(args.root)
    sample = unique_map(sample_rows, args.root / "validation_sample_400.jsonl")
    a_rows, a_errors = validate_full(args.root, args.reviewer_a)
    b_rows, b_errors = validate_full(args.root, args.reviewer_b)
    if a_errors or b_errors:
        raise SystemExit("both reviews must validate")
    a = unique_map(a_rows, args.reviewer_a)
    b = unique_map(b_rows, args.reviewer_b)
    expected = {
        record_id for record_id in sample
        if not (
            args.deterministic_odc
            and sample[record_id]["mechanism_route"] == "pyresbugs_odc_crosswalk"
        )
        if a[record_id][FACET]["label"] != b[record_id][FACET]["label"]
    }
    choice_rows = read_jsonl(args.choices)
    choices = unique_map(choice_rows, args.choices)
    if set(choices) != expected:
        raise SystemExit(
            f"choice coverage mismatch: missing={sorted(expected-set(choices))[:5]}, "
            f"extra={sorted(set(choices)-expected)[:5]}"
        )
    vocab = codebook_vocab()
    output = []
    for record in sample_rows:
        record_id = record["record_id"]
        if record_id not in expected:
            continue
        choice_row = choices[record_id]
        if set(choice_row) != {"record_id", FACET}:
            raise SystemExit(f"{record_id}: choices require exactly record_id and fault_type")
        choice = choice_row[FACET]
        if choice == "a":
            selected = a[record_id][FACET]
        elif choice == "b":
            selected = b[record_id][FACET]
        elif isinstance(choice, dict):
            selected = choice
        else:
            raise SystemExit(f"{record_id}: choice must be a, b, or a full entry")
        errors = validate_review_entry(selected, FACET, record, f"choice/{record_id}", vocab)
        if errors:
            raise SystemExit("\n".join(errors))
        output.append({"record_id": record_id, FACET: selected})
    atomic_jsonl(args.out, output)
    print(f"valid adjudications: {len(output)} decisions, sha256={sha256(args.out)}")


def cmd_build_reference(args: argparse.Namespace) -> None:
    sample, sample_manifest, _ = load_sample(args.root)
    a_rows, a_errors = validate_full(args.root, args.reviewer_a)
    b_rows, b_errors = validate_full(args.root, args.reviewer_b)
    if a_errors or b_errors:
        raise SystemExit("both reviews must validate")
    a = unique_map(a_rows, args.reviewer_a)
    b = unique_map(b_rows, args.reviewer_b)
    adjudication_rows = read_jsonl(args.adjudications)
    adjudications = unique_map(adjudication_rows, args.adjudications)
    expected = {
        row["record_id"] for row in sample
        if not (
            args.deterministic_odc
            and row["mechanism_route"] == "pyresbugs_odc_crosswalk"
        )
        if a[row["record_id"]][FACET]["label"] != b[row["record_id"]][FACET]["label"]
    }
    if set(adjudications) != expected:
        raise SystemExit("adjudications do not cover every reviewer disagreement exactly")
    reference = []
    codebook = (
        json.loads(args.codebook.read_text(encoding="utf-8"))
        if args.deterministic_odc else None
    )
    deterministic_records = 0
    for row in sample:
        record_id = row["record_id"]
        label_a = a[record_id][FACET]["label"]
        label_b = b[record_id][FACET]["label"]
        if args.deterministic_odc and row["mechanism_route"] == "pyresbugs_odc_crosswalk":
            label = deterministic_odc_label(row, codebook)
            count_line = next(
                line for line in row["user"].splitlines()
                if line.startswith("PyResBugs Fault_Acronym counts for this fixing commit:")
            )
            decision = {
                "label": label,
                "confidence": "high",
                "evidence_quote": count_line if label != "unknown" else None,
                "evidence_source": "source_dataset" if label != "unknown" else None,
                "rationale": (
                    "The frozen acronym crosswalk and weighted strict-majority rule determine this label."
                    if label != "unknown"
                    else "The frozen acronym crosswalk produces a tie among mechanism families."
                ),
            }
            origin = "deterministic_pyresbugs_crosswalk"
            deterministic_records += 1
        elif label_a == label_b:
            decision = a[record_id][FACET]
            origin = "independent_reviewer_agreement"
        else:
            decision = adjudications[record_id][FACET]
            origin = "root_adjudication"
        reference.append({
            "record_id": record_id,
            "language": row["language"],
            "residuality": row["residuality"],
            "mechanism_route": row["mechanism_route"],
            FACET: {
                **decision,
                "reviewer_a_label": label_a,
                "reviewer_b_label": label_b,
                "reference_origin": origin,
            },
        })
    atomic_jsonl(args.out, reference)
    manifest = {
        "schema": "fresh-fully-adjudicated-mechanism-reference-v1",
        "reference_frozen_before_accuracy_comparison": True,
        "sample": {"path": sample_manifest["sample"]["path"], "sha256": sample_manifest["sample"]["sha256"], "n": len(sample)},
        "reviewer_a": {"path": str(args.reviewer_a), "sha256": sha256(args.reviewer_a)},
        "reviewer_b": {"path": str(args.reviewer_b), "sha256": sha256(args.reviewer_b)},
        "root_adjudications": {"path": str(args.adjudications), "sha256": sha256(args.adjudications), "records": len(adjudications)},
        "resolution": {
            "fault_type_disagreements": len(expected),
            "unresolved_disagreements": 0,
            "disagreements_count_as_campaign_errors": False,
            "deterministic_odc_reference_records": deterministic_records,
        },
        "reference": {"path": str(args.out), "sha256": sha256(args.out), "n": len(reference)},
    }
    atomic_json(args.manifest_out, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def metric(rows: list[dict]) -> dict:
    n = len(rows)
    matches = sum(row["match"] for row in rows)
    low, high = wilson(matches, n)
    return {
        "n": n,
        "matches": matches,
        "errors": n - matches,
        "accuracy": matches / n if n else None,
        "wilson_95_interval": [low, high] if n else None,
    }


def grouped(rows: list[dict], field: str) -> dict[str, dict]:
    return {
        value: metric([row for row in rows if str(row[field]) == value])
        for value in sorted({str(row[field]) for row in rows})
    }


def cmd_score(args: argparse.Namespace) -> None:
    sample, sample_manifest, _ = load_sample(args.root)
    remediated_path = args.root / "remediated_manifest.json"
    remediated = json.loads(remediated_path.read_text(encoding="utf-8"))
    ledger_path = Path(remediated["ledger"]["path"])
    if sha256(ledger_path) != remediated["ledger"]["sha256"]:
        raise SystemExit("remediated ledger hash mismatch")
    ledger = unique_map(read_jsonl(ledger_path), ledger_path)
    reference_manifest = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    if sha256(args.reference) != reference_manifest["reference"]["sha256"]:
        raise SystemExit("reference hash mismatch")
    reference_rows = read_jsonl(args.reference)
    if {row["record_id"] for row in reference_rows} != {row["record_id"] for row in sample}:
        raise SystemExit("reference identifiers do not equal sample identifiers")
    scored = []
    for reference in reference_rows:
        record_id = reference["record_id"]
        campaign_label = ledger[record_id][FACET]["label"]
        reference_label = reference[FACET]["label"]
        scored.append({
            "record_id": record_id,
            "language": reference["language"],
            "residuality": reference["residuality"],
            "mechanism_route": reference["mechanism_route"],
            "campaign_fault_type": campaign_label,
            "reference_fault_type": reference_label,
            "match": campaign_label == reference_label,
        })
    overall = metric(scored)
    if sample_manifest.get("development_exclusion"):
        estimand = (
            "exact fault_type accuracy on the previously unseen complement "
            "of the frozen balanced thesis subset"
        )
    else:
        estimand = "exact fault_type accuracy on the frozen balanced thesis subset"
    report = {
        "schema": "fresh-remediated-campaign-vs-adjudicated-reference-v1",
        "estimand": estimand,
        "confidence_method": "two-sided 95% Wilson score interval for a binomial proportion",
        "sampling": sample_manifest["sampling"],
        "development_exclusion": sample_manifest.get("development_exclusion"),
        "remediated_manifest": {"path": str(remediated_path), "sha256": sha256(remediated_path)},
        "frozen_ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)},
        "reference_manifest": {"path": str(args.reference_manifest), "sha256": sha256(args.reference_manifest)},
        "overall": overall,
        "by_language": grouped(scored, "language"),
        "by_residuality": grouped(scored, "residuality"),
        "by_route": grouped(scored, "mechanism_route"),
        "criteria": {
            "point_estimate_at_least_90_percent": overall["accuracy"] >= 0.90,
            "point_estimate_at_least_95_percent": overall["accuracy"] >= 0.95,
            "wilson_lower_bound_at_least_90_percent": overall["wilson_95_interval"][0] >= 0.90,
            "wilson_lower_bound_at_least_95_percent": overall["wilson_95_interval"][0] >= 0.95,
        },
        "confusions": {
            f"{reference} -> {campaign}": count
            for (reference, campaign), count in sorted(Counter(
                (row["reference_fault_type"], row["campaign_fault_type"])
                for row in scored if not row["match"]
            ).items())
        },
    }
    atomic_jsonl(args.scored_out, scored)
    report["scored_records"] = {"path": str(args.scored_out), "sha256": sha256(args.scored_out)}
    atomic_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_crosswalk_audit(args: argparse.Namespace) -> None:
    """Audit the pilot's source-derived route and issue a diagnostic erratum."""
    sample, sample_manifest, _ = load_sample(args.root)
    codebook = json.loads(args.codebook.read_text(encoding="utf-8"))
    remediated = json.loads((args.root / "remediated_manifest.json").read_text(encoding="utf-8"))
    ledger_path = Path(remediated["ledger"]["path"])
    if sha256(ledger_path) != remediated["ledger"]["sha256"]:
        raise SystemExit("remediated ledger hash mismatch")
    ledger = unique_map(read_jsonl(ledger_path), ledger_path)
    reference_manifest = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    if sha256(args.reference) != reference_manifest["reference"]["sha256"]:
        raise SystemExit("reference hash mismatch")
    reference = unique_map(read_jsonl(args.reference), args.reference)
    affected = []
    corrected_matches = 0
    route_n = route_matches = 0
    for record in sample:
        record_id = record["record_id"]
        campaign = ledger[record_id][FACET]["label"]
        if record["mechanism_route"] == "pyresbugs_odc_crosswalk":
            route_n += 1
            corrected_reference = deterministic_odc_label(record, codebook)
            if campaign == corrected_reference:
                route_matches += 1
            if reference[record_id][FACET]["label"] != corrected_reference:
                affected.append({
                    "record_id": record_id,
                    "published_reference": reference[record_id][FACET]["label"],
                    "deterministic_reference": corrected_reference,
                })
        else:
            corrected_reference = reference[record_id][FACET]["label"]
        corrected_matches += campaign == corrected_reference
    overall_low, overall_high = wilson(corrected_matches, len(sample))
    route_low, route_high = wilson(route_matches, route_n)
    report = {
        "schema": "pilot-crosswalk-reference-protocol-erratum-v1",
        "interpretation": "diagnostic protocol correction only; this pilot is not final validation",
        "cause": "the pilot reviewer prompt named but did not render the frozen acronym mapping",
        "sample": sample_manifest["sample"],
        "codebook": {"path": str(args.codebook), "sha256": sha256(args.codebook)},
        "original_reference": {"path": str(args.reference), "sha256": sha256(args.reference)},
        "crosswalk_route": {
            "n": route_n,
            "campaign_matches_deterministic_reference": route_matches,
            "accuracy": route_matches / route_n,
            "wilson_95_interval": [route_low, route_high],
            "invalid_published_reference_labels": len(affected),
        },
        "corrected_diagnostic_overall": {
            "n": len(sample),
            "matches": corrected_matches,
            "accuracy": corrected_matches / len(sample),
            "wilson_95_interval": [overall_low, overall_high],
        },
        "affected_records": affected,
    }
    atomic_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def add_reviewers(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("reviewer_a", type=Path)
    parser.add_argument("reviewer_b", type=Path)


def add_deterministic_odc(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--deterministic-odc", action="store_true")
    parser.add_argument("--codebook", type=Path, default=Path("codebook.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    validate_chunk_parser = sub.add_parser("validate-chunk")
    validate_chunk_parser.add_argument("sample_chunk", type=Path)
    validate_chunk_parser.add_argument("output", type=Path)
    validate_chunk_parser.set_defaults(func=cmd_validate_chunk)

    merge = sub.add_parser("merge")
    merge.add_argument("chunks", type=Path)
    merge.add_argument("--out", type=Path, required=True)
    merge.set_defaults(func=cmd_merge)

    validate_review = sub.add_parser("validate-review")
    validate_review.add_argument("review", type=Path)
    validate_review.set_defaults(func=cmd_validate_review)

    agreement = sub.add_parser("agreement")
    add_reviewers(agreement)
    agreement.add_argument("--out", type=Path, default=ROOT / "reviewer_agreement.json")
    agreement.set_defaults(func=cmd_agreement)

    disagreements = sub.add_parser("disagreements")
    add_reviewers(disagreements)
    add_deterministic_odc(disagreements)
    disagreements.add_argument("--out", type=Path, default=ROOT / "reviewer_disagreements.jsonl")
    disagreements.set_defaults(func=cmd_disagreements)

    adjudications = sub.add_parser("build-adjudications")
    add_reviewers(adjudications)
    add_deterministic_odc(adjudications)
    adjudications.add_argument("choices", type=Path)
    adjudications.add_argument("--out", type=Path, default=ROOT / "root_adjudications.jsonl")
    adjudications.set_defaults(func=cmd_build_adjudications)

    reference = sub.add_parser("build-reference")
    add_reviewers(reference)
    add_deterministic_odc(reference)
    reference.add_argument("adjudications", type=Path)
    reference.add_argument("--out", type=Path, default=ROOT / "adjudicated_reference.jsonl")
    reference.add_argument("--manifest-out", type=Path, default=ROOT / "reference_manifest.json")
    reference.set_defaults(func=cmd_build_reference)

    score = sub.add_parser("score")
    score.add_argument("--reference", type=Path, default=ROOT / "adjudicated_reference.jsonl")
    score.add_argument("--reference-manifest", type=Path, default=ROOT / "reference_manifest.json")
    score.add_argument("--scored-out", type=Path, default=ROOT / "scored_records.jsonl")
    score.add_argument("--out", type=Path, default=ROOT / "accuracy.json")
    score.set_defaults(func=cmd_score)

    crosswalk = sub.add_parser("crosswalk-audit")
    crosswalk.add_argument("--codebook", type=Path, default=Path("codebook.json"))
    crosswalk.add_argument("--reference", type=Path, default=ROOT / "adjudicated_reference.jsonl")
    crosswalk.add_argument("--reference-manifest", type=Path, default=ROOT / "reference_manifest.json")
    crosswalk.add_argument("--out", type=Path, default=ROOT / "protocol_erratum.json")
    crosswalk.set_defaults(func=cmd_crosswalk_audit)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
