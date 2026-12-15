#!/usr/bin/env python3
"""Build a blind adjudicated mechanism reference and validate classifier labels.

The reference-building command never reads campaign labels.  It accepts the
two independent reviews plus root adjudications for every disagreement.  The
scoring command is deliberately separate so that the reference can be frozen
and hashed before campaign output is exposed to the comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


Z95 = 1.959963984540054
VOCAB = {
    "state_or_resource_management",
    "checking_or_validation",
    "algorithm_or_logic",
    "interface_or_contract",
    "concurrency_or_ordering",
    "structure_or_capability",
    "not_a_fault",
    "unknown",
}
SUBSTANTIVE = VOCAB - {"not_a_fault", "unknown"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def unique_map(rows: list[dict], path: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for row in rows:
        record_id = row.get("record_id")
        if not isinstance(record_id, str):
            raise SystemExit(f"{path}: missing string record_id")
        if record_id in result:
            raise SystemExit(f"{path}: duplicate record_id {record_id}")
        result[record_id] = row
    return result


def source_text(user: str, source: str) -> str:
    marker = f"## {source}"
    if marker not in user:
        return ""
    section = user.split(marker, 1)[1]
    for next_marker in ("\n\n## commit_message", "\n\n## issue", "\n\n## advisory",
                        "\n\nClassify this record now"):
        section = section.split(next_marker, 1)[0]
    return section


def validate_evidence(record: dict, label: str, quote: object, source: object, where: str) -> None:
    if label not in VOCAB:
        raise SystemExit(f"{where}: invalid label {label!r}")
    if label == "unknown":
        if quote is not None or source is not None:
            raise SystemExit(f"{where}: unknown must have null quote/source")
        return
    if not isinstance(quote, str) or not quote:
        raise SystemExit(f"{where}: non-unknown label requires evidence quote")
    if source not in {"commit_message", "issue"}:
        raise SystemExit(f"{where}: invalid evidence source {source!r}")
    if quote not in source_text(record["user"], source):
        raise SystemExit(f"{where}: quote is not in declared source")


def cmd_build(args: argparse.Namespace) -> None:
    sample = read_jsonl(args.sample)
    sample_map = unique_map(sample, args.sample)
    a = unique_map(read_jsonl(args.annotator_a), args.annotator_a)
    b = unique_map(read_jsonl(args.annotator_b), args.annotator_b)
    adjudications = unique_map(read_jsonl(args.adjudications), args.adjudications)
    expected = set(sample_map)
    if set(a) != expected or set(b) != expected:
        raise SystemExit("annotator record IDs do not exactly equal the sample")
    disagreements = {
        record_id for record_id in expected
        if a[record_id]["fault_type"]["label"] != b[record_id]["fault_type"]["label"]
    }
    if set(adjudications) != disagreements:
        missing = sorted(disagreements - set(adjudications))
        extra = sorted(set(adjudications) - disagreements)
        raise SystemExit(f"adjudication coverage mismatch; missing={missing[:5]}, extra={extra[:5]}")

    reference: list[dict] = []
    for record in sample:
        record_id = record["record_id"]
        label_a = a[record_id]["fault_type"]["label"]
        label_b = b[record_id]["fault_type"]["label"]
        if record_id in disagreements:
            decision = adjudications[record_id]
            label = decision["adjudicated_label"]
            quote = decision.get("evidence_quote")
            source = decision.get("evidence_source")
            rationale = decision["adjudication_rationale"]
            origin = "root_adjudication"
        else:
            decision = a[record_id]["fault_type"]
            label = label_a
            quote = decision.get("evidence_quote")
            source = decision.get("evidence_source")
            rationale = decision["rationale"]
            origin = "independent_agreement"
        validate_evidence(record, label, quote, source, record_id)
        reference.append({
            "record_id": record_id,
            "language": record["language"],
            "residuality": record["residuality"],
            "project_group": record["project_group"],
            "reference_label": label,
            "reference_origin": origin,
            "annotator_a_label": label_a,
            "annotator_b_label": label_b,
            "evidence_quote": quote,
            "evidence_source": source,
            "rationale": rationale,
        })

    write_jsonl(args.out, reference)
    strata = Counter((row["residuality"], row["language"]) for row in reference)
    manifest = {
        "schema": "mechanism-adjudicated-reference-v1",
        "reference_frozen_before_campaign_comparison": True,
        "sample": {"path": str(args.sample), "sha256": sha256(args.sample), "n": len(sample)},
        "codebook": {"path": str(args.codebook), "sha256": sha256(args.codebook)},
        "annotator_a": {"path": str(args.annotator_a), "sha256": sha256(args.annotator_a)},
        "annotator_b": {"path": str(args.annotator_b), "sha256": sha256(args.annotator_b)},
        "root_adjudications": {
            "path": str(args.adjudications),
            "sha256": sha256(args.adjudications),
            "n": len(adjudications),
        },
        "construction": {
            "independent_agreements": len(sample) - len(disagreements),
            "independent_disagreements_fully_adjudicated": len(disagreements),
            "unresolved_disagreements": 0,
            "accuracy_denominator_uses_disagreement_count": False,
        },
        "reference": {
            "path": str(args.out),
            "sha256": sha256(args.out),
            "n": len(reference),
            "label_distribution": dict(sorted(Counter(row["reference_label"] for row in reference).items())),
            "strata": {f"{side}:{lang}": count for (side, lang), count in sorted(strata.items())},
        },
    }
    write_json(args.manifest, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denominator = 1 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2 * n)) / denominator
    radius = Z95 * math.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / denominator
    return centre - radius, centre + radius


def metric(rows: list[dict]) -> dict:
    n = len(rows)
    matches = sum(row["reference_label"] == row["campaign_label"] for row in rows)
    lower, upper = wilson(matches, n)
    return {
        "n": n,
        "matches": matches,
        "errors": n - matches,
        "accuracy": matches / n if n else None,
        "wilson_95_interval": [lower, upper] if n else None,
    }


def tree_sha256(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def campaign_map(path: Path, needed: set[str], require_complete: bool) -> tuple[dict[str, dict], dict]:
    result: dict[str, dict] = {}
    if path.is_dir():
        paths = sorted(candidate for candidate in path.glob("b*.jsonl") if candidate.is_file())
        if not paths:
            raise SystemExit(f"no published b*.jsonl ledgers under {path}")
        source_sha = tree_sha256(paths, path)
        source_kind = "validated published batch ledger"
    else:
        paths = [path]
        source_sha = sha256(path)
        source_kind = "assembled JSONL"
    total_records = 0
    seen_all: set[str] = set()
    for source_path in paths:
        with source_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                record_id = row.get("record_id")
                if not isinstance(record_id, str):
                    raise SystemExit(f"{source_path}:{line_number}: missing record_id")
                if record_id in seen_all:
                    raise SystemExit(f"{source_path}:{line_number}: duplicate classifier record_id {record_id}")
                seen_all.add(record_id)
                total_records += 1
                if record_id not in needed:
                    continue
                result[record_id] = row
    missing = needed - set(result)
    if require_complete and missing:
        raise SystemExit(f"campaign source is missing {len(missing)} reference records: {sorted(missing)[:5]}")
    return result, {
        "path": str(path),
        "kind": source_kind,
        "sha256": source_sha,
        "file_count": len(paths),
        "input_record_count": total_records,
        "reference_overlap": len(result),
        "reference_missing": len(missing),
    }


def stratum_counts(rows: list[dict]) -> dict[str, int]:
    counts = Counter(f"{row['residuality']}:{row['language']}" for row in rows)
    return dict(sorted(counts.items()))


def cmd_split(args: argparse.Namespace) -> None:
    """Materialize a frozen project-disjoint calibration/test partition."""
    sample = read_jsonl(args.sample)
    reference = read_jsonl(args.reference)
    predictions = read_jsonl(args.predictions)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    expected_sample_sha = config.get("sample_sha256")
    if expected_sample_sha != sha256(args.sample):
        raise SystemExit("split configuration does not match the sample SHA-256")

    sample_map = unique_map(sample, args.sample)
    reference_map = unique_map(reference, args.reference)
    prediction_map = unique_map(predictions, args.predictions)
    expected_ids = set(sample_map)
    if set(reference_map) != expected_ids or set(prediction_map) != expected_ids:
        raise SystemExit("reference and prediction record IDs must exactly equal the sample")

    calibration_projects = set(config.get("calibration_projects", []))
    if not calibration_projects:
        raise SystemExit("split configuration has no calibration projects")
    known_projects = {row["project_group"] for row in sample}
    unknown_projects = calibration_projects - known_projects
    if unknown_projects:
        raise SystemExit(f"split configuration contains unknown projects: {sorted(unknown_projects)}")

    calibration_sample = [row for row in sample if row["project_group"] in calibration_projects]
    test_sample = [row for row in sample if row["project_group"] not in calibration_projects]
    calibration_ids = {row["record_id"] for row in calibration_sample}
    test_ids = {row["record_id"] for row in test_sample}
    if calibration_ids & test_ids or calibration_ids | test_ids != expected_ids:
        raise SystemExit("calibration/test record partition is not exhaustive and disjoint")
    calibration_groups = {row["project_group"] for row in calibration_sample}
    test_groups = {row["project_group"] for row in test_sample}
    if calibration_groups & test_groups:
        raise SystemExit("calibration/test project groups overlap")
    expected_target = config.get("calibration_target")
    if expected_target and stratum_counts(calibration_sample) != expected_target:
        raise SystemExit(
            f"calibration stratum mismatch: got {stratum_counts(calibration_sample)}, "
            f"expected {expected_target}"
        )

    def ordered(source: dict[str, dict], subset: list[dict]) -> list[dict]:
        return [source[row["record_id"]] for row in subset]

    outputs = {
        "calibration_sample": (args.calibration_sample, calibration_sample),
        "calibration_reference": (args.calibration_reference, ordered(reference_map, calibration_sample)),
        "calibration_predictions": (args.calibration_predictions, ordered(prediction_map, calibration_sample)),
        "test_sample": (args.test_sample, test_sample),
        "test_reference": (args.test_reference, ordered(reference_map, test_sample)),
        "test_predictions": (args.test_predictions, ordered(prediction_map, test_sample)),
    }
    for path, rows in outputs.values():
        write_jsonl(path, rows)

    manifest = {
        "schema": "mechanism-method-calibration-test-manifest-v1",
        "configuration": {"path": str(args.config), "sha256": sha256(args.config)},
        "source": {
            "sample": {"path": str(args.sample), "sha256": sha256(args.sample)},
            "reference": {"path": str(args.reference), "sha256": sha256(args.reference)},
            "baseline_predictions": {"path": str(args.predictions), "sha256": sha256(args.predictions)},
        },
        "independence": {
            "record_disjoint": True,
            "project_group_disjoint": True,
            "calibration_projects": len(calibration_groups),
            "test_projects": len(test_groups),
        },
        "calibration": {
            "n": len(calibration_sample),
            "strata": stratum_counts(calibration_sample),
        },
        "test": {"n": len(test_sample), "strata": stratum_counts(test_sample)},
        "outputs": {
            name: {"path": str(path), "sha256": sha256(path), "n": len(rows)}
            for name, (path, rows) in outputs.items()
        },
    }
    write_json(args.split_manifest, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def cmd_score(args: argparse.Namespace) -> None:
    reference = read_jsonl(args.reference)
    ref_map = unique_map(reference, args.reference)
    campaign, campaign_meta = campaign_map(args.campaign, set(ref_map), args.require_complete)
    scored: list[dict] = []
    for ref in reference:
        record_id = ref["record_id"]
        if record_id not in campaign:
            continue
        entry = campaign[record_id].get("fault_type")
        label = entry.get("label") if isinstance(entry, dict) else None
        if label not in VOCAB:
            raise SystemExit(f"{record_id}: missing/invalid campaign fault_type label {label!r}")
        scored.append({**ref, "campaign_label": label, "match": label == ref["reference_label"]})

    by_language = {
        language: metric([row for row in scored if row["language"] == language])
        for language in sorted({row["language"] for row in scored})
    }
    by_residuality = {
        side: metric([row for row in scored if row["residuality"] == side])
        for side in sorted({row["residuality"] for row in scored})
    }
    by_stratum = {
        f"{side}:{language}": metric([
            row for row in scored
            if row["residuality"] == side and row["language"] == language
        ])
        for side, language in sorted({(row["residuality"], row["language"]) for row in scored})
    }
    by_reference_class = {
        label: metric([row for row in scored if row["reference_label"] == label])
        for label in sorted(VOCAB)
        if any(row["reference_label"] == label for row in scored)
    }
    substantive = [row for row in scored if row["reference_label"] in SUBSTANTIVE]
    confusion = Counter((row["reference_label"], row["campaign_label"]) for row in scored
                        if not row["match"])
    complete = len(scored) == len(reference)
    primary = metric(scored)
    primary_lower = primary["wilson_95_interval"][0] if primary["wilson_95_interval"] else None
    report = {
        "schema": "mechanism-classifier-vs-adjudicated-reference-v2",
        "estimand": "exact classifier-label accuracy against the independently reviewed, fully adjudicated reference",
        "confidence_method": "two-sided 95% Wilson score interval for a binomial proportion",
        "reference": {"path": str(args.reference), "sha256": sha256(args.reference)},
        "reference_manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
        "campaign": campaign_meta,
        "reference_n": len(reference),
        "primary_accuracy": primary,
        "accuracy_criteria": {
            "point_estimate_at_least_90_percent": (
                primary["accuracy"] is not None and primary["accuracy"] >= 0.90
            ),
            "point_estimate_at_least_95_percent": (
                primary["accuracy"] is not None and primary["accuracy"] >= 0.95
            ),
            "wilson_95_lower_bound_at_least_90_percent": (
                primary_lower is not None and primary_lower >= 0.90
            ),
            "wilson_95_lower_bound_at_least_95_percent": (
                primary_lower is not None and primary_lower >= 0.95
            ),
        },
        "coverage": {
            "reference_records": len(reference),
            "classified_records": len(scored),
            "missing_records": len(reference) - len(scored),
            "complete": complete,
        },
        "substantive_reference_cases": metric(substantive),
        "by_language": by_language,
        "by_residuality": by_residuality,
        "by_stratum": by_stratum,
        "by_reference_class": by_reference_class,
        "reference_distribution": dict(sorted(Counter(row["reference_label"] for row in scored).items())),
        "campaign_distribution": dict(sorted(Counter(row["campaign_label"] for row in scored).items())),
        "error_confusion": {
            f"{expected} -> {actual}": count
            for (expected, actual), count in sorted(confusion.items(), key=lambda item: (-item[1], item[0]))
        },
        "unresolved_reviewer_disagreements_in_denominator": 0,
        "interpretation": (
            "The Wilson interval estimates exact classifier-label accuracy against the frozen adjudicated "
            "reference for the evaluated records. Raw reviewer disagreements were resolved before scoring "
            "and are not counted as classifier errors. "
            + (
                "All reference records were classified, so the primary denominator is the full holdout. "
                if complete else
                "Coverage is incomplete, so the primary estimate applies only to the observed overlap. "
            )
            + "The result measures agreement with this model-adjudicated reference, not accuracy against an "
              "independent human gold standard."
        ),
    }
    write_json(args.out, report)
    if args.scored_out:
        write_jsonl(args.scored_out, scored)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-reference")
    build.add_argument("--sample", type=Path, default=Path("audit_v2/holdout_400.jsonl"))
    build.add_argument("--annotator-a", type=Path, default=Path("audit_v2/holdout_annotator_a.jsonl"))
    build.add_argument("--annotator-b", type=Path, default=Path("audit_v2/holdout_annotator_b.jsonl"))
    build.add_argument("--adjudications", type=Path, default=Path("audit_v2/holdout_root_adjudications.jsonl"))
    build.add_argument("--codebook", type=Path, default=Path("codebook.json"))
    build.add_argument("--out", type=Path, default=Path("audit_v2/holdout_adjudicated_reference.jsonl"))
    build.add_argument("--manifest", type=Path, default=Path("audit_v2/holdout_adjudicated_reference_manifest.json"))
    build.set_defaults(func=cmd_build)

    score = sub.add_parser("score")
    score.add_argument("--reference", type=Path, default=Path("audit_v2/holdout_adjudicated_reference.jsonl"))
    score.add_argument("--manifest", type=Path, default=Path("audit_v2/holdout_adjudicated_reference_manifest.json"))
    score.add_argument("--campaign", type=Path, default=Path("labels/agent"))
    score.add_argument("--require-complete", action="store_true")
    score.add_argument("--out", type=Path, default=Path("audit_v2/holdout_campaign_validation.json"))
    score.add_argument("--scored-out", type=Path, default=Path("audit_v2/holdout_campaign_scored.jsonl"))
    score.set_defaults(func=cmd_score)

    split = sub.add_parser("split-method-evaluation")
    split.add_argument("--sample", type=Path, default=Path("audit_v2/holdout_400.jsonl"))
    split.add_argument("--reference", type=Path, default=Path("audit_v2/holdout_adjudicated_reference.jsonl"))
    split.add_argument("--predictions", type=Path, default=Path("audit_v2/holdout_campaign_method_blind.jsonl"))
    split.add_argument("--config", type=Path, default=Path("audit_v2/method_evaluation_split.json"))
    split.add_argument("--calibration-sample", type=Path, default=Path("audit_v2/method_calibration_sample.jsonl"))
    split.add_argument("--calibration-reference", type=Path, default=Path("audit_v2/method_calibration_reference.jsonl"))
    split.add_argument("--calibration-predictions", type=Path, default=Path("audit_v2/method_calibration_baseline.jsonl"))
    split.add_argument("--test-sample", type=Path, default=Path("audit_v2/method_test_sample.jsonl"))
    split.add_argument("--test-reference", type=Path, default=Path("audit_v2/method_test_reference.jsonl"))
    split.add_argument("--test-predictions", type=Path, default=Path("audit_v2/method_test_baseline.jsonl"))
    split.add_argument("--split-manifest", type=Path, default=Path("audit_v2/method_evaluation_split_manifest.json"))
    split.set_defaults(func=cmd_split)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
