#!/usr/bin/env python3
"""Calibrate and evaluate the frozen mechanism codebook with two blind agents.

The old audit may be used only to construct a calibration set.  The reported
holdout excludes every old-audit record and every normalized project represented
there, so no tuned decision is recycled as evidence of generalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from agent_batch import codebook_vocab, validate_result
from build_prompts import build_system


Z95 = 1.959963984540054
CALIBRATION_SEED = 202608071
HOLDOUT_SEED = 202608072
FACET = "fault_type"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_project(prompt: dict) -> str:
    user = prompt["messages"][1]["content"]
    marker = "| project="
    project = user.split(marker, 1)[1].split("\n", 1)[0].strip() if marker in user else "unknown"
    return project.lower().removesuffix(".git").split("/")[-1]


def prompt_index(path: Path) -> dict[str, dict]:
    return {row["record_id"]: row for row in read_jsonl(path)}


def audit_row(prompt: dict) -> dict:
    user = re.sub(
        r"Classify this record now \([^\n]*\)\. Return only the JSON object\.$",
        "Classify this record now (fault_type). Return only the JSON object.",
        prompt["messages"][1]["content"],
    )
    return {
        "record_id": prompt["record_id"],
        "language": prompt["language"],
        "residuality": prompt["residuality"],
        "project_group": normalized_project(prompt),
        "facets": [FACET],
        "user": user,
    }


def write_sample(rows: list[dict], out: Path, metadata: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    codebook = json.loads(Path("codebook.json").read_text(encoding="utf-8"))
    system_path = out.with_name(out.stem + "_system.txt")
    system_path.write_text(build_system(codebook, [FACET]), encoding="utf-8")
    metadata.update({
        "sample_path": str(out),
        "sample_sha256": sha256(out),
        "system_path": str(system_path),
        "system_sha256": sha256(system_path),
        "codebook_version": codebook["version"],
        "codebook_sha256": sha256(Path("codebook.json")),
        "n": len(rows),
        "strata": {
            f"{side}:{language}": count
            for (side, language), count in sorted(Counter(
                (row["residuality"], row["language"]) for row in rows
            ).items())
        },
    })
    meta_path = out.with_name(out.stem + "_metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def cmd_calibration(args: argparse.Namespace) -> None:
    prompts = prompt_index(args.prompts)
    a = {row["record_id"]: row for row in read_jsonl(args.annotator_a)}
    b = {row["record_id"]: row for row in read_jsonl(args.annotator_b)}
    disagreements = [
        row for row in read_jsonl(args.disagreements)
        if row["facet"] == FACET and row["record_id"] in prompts
    ]
    # This selection is intentionally outcome-aware: it is training material,
    # never an evaluation sample.  Proportional allocation retains the actual
    # mix of unknown-threshold and boundary disagreements.
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in disagreements:
        rid = row["record_id"]
        pair = tuple(sorted((a[rid][FACET]["label"], b[rid][FACET]["label"])))
        groups[pair].append(row)
    rng = random.Random(args.seed)
    pool = sorted(disagreements, key=lambda row: row["record_id"])
    chosen = rng.sample(pool, min(args.n, len(pool)))
    rows = [audit_row(prompts[row["record_id"]]) for row in chosen]
    rng.shuffle(rows)
    write_sample(rows, args.out, {
        "schema": "mechanism-codebook-calibration-v1",
        "seed": args.seed,
        "selection": "fixed-seed sample of legacy mechanism disagreements; outcome-aware calibration only",
        "legacy_disagreement_population": len(disagreements),
        "legacy_pair_population": {" / ".join(pair): len(items) for pair, items in sorted(groups.items())},
    })


def cmd_holdout(args: argparse.Namespace) -> None:
    prompts = prompt_index(args.prompts)
    legacy_ids = {row["record_id"] for row in read_jsonl(args.legacy_sample)}
    calibration_ids = ({row["record_id"] for row in read_jsonl(args.calibration)}
                       if args.calibration.exists() else set())
    legacy_projects = {
        normalized_project(prompts[rid]) for rid in legacy_ids if rid in prompts
    }
    excluded_ids = legacy_ids | calibration_ids
    pools: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for prompt in prompts.values():
        key = (prompt.get("residuality"), prompt.get("language"))
        if FACET not in prompt.get("facets", []) or key not in args.quotas:
            continue
        if prompt["record_id"] in excluded_ids:
            continue
        if normalized_project(prompt) in legacy_projects:
            continue
        pools[key].append(prompt)

    rng = random.Random(args.seed)
    chosen: list[dict] = []
    availability = {}
    for key, quota in args.quotas.items():
        pool = sorted(pools[key], key=lambda row: row["record_id"])
        availability[f"{key[0]}:{key[1]}"] = len(pool)
        if len(pool) < quota:
            raise SystemExit(f"holdout stratum {key} has {len(pool)} records, needs {quota}")
        chosen.extend(rng.sample(pool, quota))
    rows = [audit_row(prompt) for prompt in chosen]
    rng.shuffle(rows)
    write_sample(rows, args.out, {
        "schema": "mechanism-independent-agent-holdout-v1",
        "seed": args.seed,
        "selection": "fixed-seed, project-disjoint from legacy calibration audit, stratified by residuality and language",
        "exclusions": {
            "legacy_record_ids": len(legacy_ids),
            "calibration_record_ids": len(calibration_ids),
            "normalized_legacy_projects": len(legacy_projects),
        },
        "eligible_after_exclusions": availability,
        "prespecified_primary_metric": "exact full-routing agreement including unknown and not_a_fault",
        "point_target": 0.95,
        "strong_confidence_gate": "two-sided Wilson 95% lower bound >= 0.95",
    })


def cmd_disagreement_sample(args: argparse.Namespace) -> None:
    sample = read_jsonl(args.sample)
    left = output_map(sample, args.a)
    right = output_map(sample, args.b)
    rows = [
        row for row in sample
        if left[row["record_id"]][FACET]["label"] != right[row["record_id"]][FACET]["label"]
    ]
    write_sample(rows, args.out, {
        "schema": "mechanism-codebook-disagreement-calibration-v1",
        "selection": "all independent disagreements from the preceding calibration round",
        "source_sample_sha256": sha256(args.sample),
        "source_annotator_a_sha256": sha256(args.a),
        "source_annotator_b_sha256": sha256(args.b),
        "calibration_only": True,
    })


def output_map(sample: list[dict], path: Path) -> dict[str, dict]:
    output = read_jsonl(path)
    expected = [row["record_id"] for row in sample]
    actual = [row.get("record_id") for row in output]
    if actual != expected:
        raise SystemExit(f"{path}: IDs/order differ (expected {len(expected)}, got {len(actual)})")
    return dict(zip(actual, output))


def validation_errors(sample_path: Path, output_path: Path) -> list[str]:
    sample = read_jsonl(sample_path)
    output = output_map(sample, output_path)
    vocab = codebook_vocab()
    errors: list[str] = []
    for index, row in enumerate(sample, 1):
        record = {"record_id": row["record_id"], "user": row["user"]}
        errors.extend(validate_result(
            output[row["record_id"]], record, (FACET,), vocab,
            f"line {index}/{row['record_id']}",
        ))
    return errors


def cmd_validate(args: argparse.Namespace) -> None:
    errors = validation_errors(args.sample, args.output)
    if errors:
        print(f"INVALID: {len(errors)} violations")
        print("\n".join(errors[:100]))
        raise SystemExit(1)
    print(f"valid: {args.output}")


def wilson(successes: int, n: int) -> tuple[float, float]:
    proportion = successes / n
    denominator = 1 + Z95 * Z95 / n
    centre = (proportion + Z95 * Z95 / (2 * n)) / denominator
    radius = Z95 * math.sqrt(
        proportion * (1 - proportion) / n + Z95 * Z95 / (4 * n * n)
    ) / denominator
    return centre - radius, centre + radius


def minimum_successes(n: int, target: float = 0.95) -> int | None:
    return next((k for k in range(n + 1) if wilson(k, n)[0] >= target), None)


def kappa(left: list[str], right: list[str]) -> float:
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    ca, cb = Counter(left), Counter(right)
    expected = sum(ca[label] * cb[label] for label in set(ca) | set(cb)) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def cmd_agreement(args: argparse.Namespace) -> None:
    for path in (args.a, args.b):
        errors = validation_errors(args.sample, path)
        if errors:
            raise SystemExit(f"{path} invalid: {errors[0]}")
    sample = read_jsonl(args.sample)
    a, b = output_map(sample, args.a), output_map(sample, args.b)
    left = [a[row["record_id"]][FACET]["label"] for row in sample]
    right = [b[row["record_id"]][FACET]["label"] for row in sample]
    matches = sum(x == y for x, y in zip(left, right))
    lower, upper = wilson(matches, len(sample))
    confusion = Counter(tuple(sorted((x, y))) for x, y in zip(left, right) if x != y)
    def group_metrics(indexes: list[int]) -> dict:
        same = sum(left[i] == right[i] for i in indexes)
        lo, hi = wilson(same, len(indexes))
        return {
            "n": len(indexes), "matches": same, "agreement": same / len(indexes),
            "wilson_95_interval": [lo, hi],
        }

    strata = {}
    for key in sorted(set((row["residuality"], row["language"]) for row in sample)):
        indexes = [i for i, row in enumerate(sample)
                   if (row["residuality"], row["language"]) == key]
        strata[f"{key[0]}:{key[1]}"] = group_metrics(indexes)
    languages = {
        language: group_metrics([i for i, row in enumerate(sample)
                                 if row["language"] == language])
        for language in sorted({row["language"] for row in sample})
    }
    residuality = {
        side: group_metrics([i for i, row in enumerate(sample)
                             if row["residuality"] == side])
        for side in sorted({row["residuality"] for row in sample})
    }
    report = {
        "schema": "mechanism-independent-agent-agreement-v1",
        "sample_sha256": sha256(args.sample),
        "annotator_a_sha256": sha256(args.a),
        "annotator_b_sha256": sha256(args.b),
        "n": len(sample),
        "matches": matches,
        "raw_agreement": matches / len(sample),
        "cohen_kappa": kappa(left, right),
        "wilson_95_interval": [lower, upper],
        "point_target_95_pass": matches / len(sample) >= 0.95,
        "wilson_lower_bound_95_pass": lower >= 0.95,
        "minimum_matches_for_wilson_lower_bound_95": minimum_successes(len(sample)),
        "annotator_distributions": {"a": Counter(left), "b": Counter(right)},
        "disagreement_pairs": {" / ".join(pair): count for pair, count in confusion.most_common()},
        "strata": strata,
        "languages": languages,
        "residuality": residuality,
        "interpretation": "Inter-agent reliability, not semantic accuracy or a human-validation substitute.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def parse_quotas(value: str) -> dict[tuple[str, str], int]:
    result = {}
    for item in value.split(","):
        side, language, count = item.split(":")
        result[(side, language)] = int(count)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    calibration = sub.add_parser("calibration-sample")
    calibration.add_argument("--prompts", type=Path, default=Path("data/prompts_mechanism_security_v20260807.jsonl"))
    calibration.add_argument("--annotator-a", type=Path, default=Path("audit/annotator_a.jsonl"))
    calibration.add_argument("--annotator-b", type=Path, default=Path("audit/annotator_b.jsonl"))
    calibration.add_argument("--disagreements", type=Path, default=Path("audit/disagreements.jsonl"))
    calibration.add_argument("--n", type=int, default=80)
    calibration.add_argument("--seed", type=int, default=CALIBRATION_SEED)
    calibration.add_argument("--out", type=Path, default=Path("audit_v2/calibration_80.jsonl"))
    calibration.set_defaults(func=cmd_calibration)

    holdout = sub.add_parser("holdout-sample")
    holdout.add_argument("--prompts", type=Path, default=Path("data/prompts_mechanism_security_v20260807.jsonl"))
    holdout.add_argument("--legacy-sample", type=Path, default=Path("audit/sample_400.jsonl"))
    holdout.add_argument("--calibration", type=Path, default=Path("audit_v2/calibration_80.jsonl"))
    holdout.add_argument("--quotas", type=parse_quotas,
                         default=parse_quotas("residual:cpp:25,residual:java:175,non_residual:cpp:67,non_residual:java:67,non_residual:python:66"))
    holdout.add_argument("--seed", type=int, default=HOLDOUT_SEED)
    holdout.add_argument("--out", type=Path, default=Path("audit_v2/holdout_400.jsonl"))
    holdout.set_defaults(func=cmd_holdout)

    disagreement = sub.add_parser("disagreement-sample")
    disagreement.add_argument("sample", type=Path)
    disagreement.add_argument("a", type=Path)
    disagreement.add_argument("b", type=Path)
    disagreement.add_argument("--out", type=Path,
                              default=Path("audit_v2/calibration_disagreements.jsonl"))
    disagreement.set_defaults(func=cmd_disagreement_sample)

    validate = sub.add_parser("validate")
    validate.add_argument("sample", type=Path)
    validate.add_argument("output", type=Path)
    validate.set_defaults(func=cmd_validate)

    agreement = sub.add_parser("agreement")
    agreement.add_argument("sample", type=Path)
    agreement.add_argument("a", type=Path)
    agreement.add_argument("b", type=Path)
    agreement.add_argument("--out", type=Path, default=Path("audit_v2/agreement.json"))
    agreement.set_defaults(func=cmd_agreement)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
