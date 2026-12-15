#!/usr/bin/env python3
"""Prepare and score a manual semantic audit of distilled evidence packets.

The audit population is the set of residual/non-residual commit-level prompts
that contain an evidence packet actually shown to the classifier. ``prepare``
draws a fixed-seed uniform sample without replacement and joins every sampled
packet back to its complete admissible repository evidence. The selected
protocol and rubric are frozen in the audit directory's manifest. The reviewer
then records one of three outcomes in ``review.tsv``:

* complete: all semantic propositions required by the selected rubric remain;
* sufficient_but_partial: a non-redundant detail is omitted, but the packet
  still supports the same decisions and confidence;
* insufficient: an omission can change a decision, its confidence, primary
  scope, or whether the record should be an abstention.

``report`` validates the review and reports Wilson 95% intervals for semantic
completeness and decision sufficiency. This script never assigns a review
outcome automatically.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from distill import _SENT_SPLIT, _strip_inline, n_words, strip_commit, strip_issue


ROOT = Path(__file__).resolve().parent
DEFAULT_AUDIT_DIR = ROOT / "semantic_packet_audit_iid400"
AUDIT_DIR = DEFAULT_AUDIT_DIR
SAMPLE_PATH = AUDIT_DIR / "sample_400.jsonl"
MANIFEST_PATH = AUDIT_DIR / "sample_manifest.json"
REVIEW_PATH = AUDIT_DIR / "review.tsv"
CODES_PATH = AUDIT_DIR / "manual_review_codes.json"
REPORT_PATH = AUDIT_DIR / "report.json"

DEFAULT_PROMPTS = ROOT / "data" / "prompts_augmented.jsonl"
DEFAULT_EVIDENCE = ROOT / "data" / "evidence_augmented.jsonl"
DEFAULT_SEED = 2026081101
DEFAULT_N = 400

OUTCOMES = {"complete", "sufficient_but_partial", "insufficient"}
CONFIDENCE = {"high", "medium", "low"}


def configure_audit_dir(path: Path) -> None:
    """Point all audit artefacts at ``path`` without changing input data."""
    global AUDIT_DIR, SAMPLE_PATH, MANIFEST_PATH, REVIEW_PATH, CODES_PATH, REPORT_PATH
    AUDIT_DIR = path if path.is_absolute() else ROOT / path
    SAMPLE_PATH = AUDIT_DIR / "sample_400.jsonl"
    MANIFEST_PATH = AUDIT_DIR / "sample_manifest.json"
    REVIEW_PATH = AUDIT_DIR / "review.tsv"
    CODES_PATH = AUDIT_DIR / "manual_review_codes.json"
    REPORT_PATH = AUDIT_DIR / "report.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    z2 = z * z
    centre = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total))
    half /= 1 + z2 / total
    return [centre - half, centre + half]


def worst_case_margin(population_n: int, sample_n: int) -> float:
    finite = math.sqrt((population_n - sample_n) / (population_n - 1))
    return 1.959963984540054 * math.sqrt(0.25 / sample_n) * finite


def prompt_population(path: Path) -> list[dict]:
    rows = []
    seen = set()
    for row in load_jsonl(path):
        if row.get("residuality") not in {"residual", "non_residual"}:
            continue
        if not row.get("facets"):
            continue
        record_id = row["record_id"]
        if record_id in seen:
            raise SystemExit(f"duplicate prompt record_id: {record_id}")
        seen.add(record_id)
        rows.append({
            "record_id": record_id,
            "language": row["language"],
            "residuality": row["residuality"],
            "facets": row["facets"],
        })
    return sorted(rows, key=lambda row: row["record_id"])


def evidence_for(path: Path, wanted: set[str]) -> dict[str, dict]:
    found = {}
    for row in load_jsonl(path):
        record_id = row.get("record_id")
        if record_id in wanted and record_id not in found:
            found[record_id] = row
    missing = wanted - found.keys()
    if missing:
        raise SystemExit(f"missing evidence for {len(missing)} records")
    return found


def admissible_issue(row: dict) -> str:
    if row.get("issue_link") == "suspect":
        return ""
    return str((row.get("issue") or {}).get("body") or "")


def prepare(args: argparse.Namespace) -> None:
    population = prompt_population(args.prompts)
    target_population_n = len(population)
    excluded_ids = set()
    exclude_sample = args.exclude_sample
    if exclude_sample and not exclude_sample.is_absolute():
        exclude_sample = ROOT / exclude_sample
    if exclude_sample:
        excluded_ids = {
            row["record_id"] for row in load_jsonl(exclude_sample)
        }
        population = [
            row for row in population if row["record_id"] not in excluded_ids
        ]
    if args.sample_n > len(population):
        raise SystemExit("sample exceeds population")
    draw = random.Random(args.seed).sample(population, args.sample_n)
    selected_ids = {row["record_id"] for row in draw}
    evidence = evidence_for(args.evidence, selected_ids)

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    sample_rows = []
    for index, selected in enumerate(draw, start=1):
        row = evidence[selected["record_id"]]
        raw_commit = str(row.get("commit_message") or "")
        raw_issue = admissible_issue(row)
        packet_commit = str(row.get("commit_message_heuristic") or "")
        packet_issue = str(row.get("issue_message_heuristic") or "")
        issue_labels = str((row.get("issue") or {}).get("labels") or "")
        sample_rows.append({
            "index": index,
            **selected,
            "project": row.get("project") or "",
            "fixing_commit": row.get("fixing_commit") or "",
            "full_evidence": {
                "commit_message": raw_commit,
                "issue_body": raw_issue,
                "issue_labels": issue_labels,
                "curated_bug_description": (row.get("descriptions") or {}).get("bug", ""),
                "advisory": row.get("cve_ids") or [],
            },
            "after_structural_removal": {
                "commit_message": strip_commit(raw_commit),
                "issue_body": strip_issue(raw_issue),
            },
            "evidence_packet": {
                "commit_message": packet_commit,
                "issue_body": packet_issue,
                # Labels and advisories bypass distillation and reach the
                # classifier unchanged; retain them here so the packet view is
                # an exact account of all natural-language prompt evidence.
                "issue_labels": issue_labels,
                "advisory": row.get("cve_ids") or [],
            },
            "character_counts": {
                "full": len(raw_commit) + len(raw_issue),
                "after_structural_removal": len(strip_commit(raw_commit)) + len(strip_issue(raw_issue)),
                "packet": len(packet_commit) + len(packet_issue),
            },
        })

    with SAMPLE_PATH.open("w", encoding="utf-8") as handle:
        for row in sample_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with REVIEW_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["index", "record_id", "outcome", "confidence", "note"])
        for row in sample_rows:
            writer.writerow([row["index"], row["record_id"], "", "", ""])

    strata = Counter(f"{r['residuality']}:{r['language']}" for r in draw)
    facets = Counter("+".join(r["facets"]) for r in draw)
    if args.protocol == "decision-scoped-v2":
        estimands = {
            "semantic_completeness": (
                "proportion of packets that retain every semantic proposition needed "
                "to determine the requested labels, confidence, primary scope, "
                "ambiguity, and abstention"
            ),
            "decision_sufficiency": (
                "proportion that retain enough information to support the same decisions "
                "and confidence as the complete admissible evidence"
            ),
        }
        rubric = {
            "complete": (
                "all decision-relevant semantic propositions are retained; omitted "
                "repetition, examples, reproduction detail, symptoms, and background "
                "do not count as semantic loss"
            ),
            "sufficient_but_partial": (
                "a non-redundant semantic detail about the same fault is omitted, but "
                "the labels, confidence, primary scope, rationale, and abstention do not change"
            ),
            "insufficient": (
                "an omission can change a label, confidence, primary scope, rationale, "
                "or abstention; uncertainty is coded conservatively as insufficient"
            ),
            "decision_sufficient": "complete or sufficient_but_partial",
        }
    else:
        estimands = {
            "semantic_completeness": (
                "proportion of classifier evidence packets that retain all non-redundant "
                "information relevant to fault type, security, scope, ambiguity, or abstention"
            ),
            "decision_sufficiency": (
                "proportion that retain enough information to support the same decisions "
                "and confidence as the complete admissible evidence"
            ),
        }
        rubric = {
            "complete": "all non-redundant decision-relevant information is retained",
            "sufficient_but_partial": "relevant context is omitted but the same decisions and confidence remain supported",
            "insufficient": "an omission can change a decision, confidence, primary scope, or abstention",
            "decision_sufficient": "complete or sufficient_but_partial",
        }

    manifest = {
        "schema": "manual-semantic-packet-audit-srswor-v1",
        "protocol": args.protocol,
        "estimands": estimands,
        "sampling": {
            "design": "uniform simple random sample without replacement",
            "seed_fixed_before_draw": args.seed,
            "population_n": target_population_n,
            "sampling_frame_n": len(population),
            "excluded_prior_sample_n": target_population_n - len(population),
            "sample_n": args.sample_n,
            "sampling_fraction": args.sample_n / len(population),
            "worst_case_95_percent_margin_with_fpc": worst_case_margin(
                len(population), args.sample_n),
            "strata": dict(sorted(strata.items())),
            "requested_facets": dict(sorted(facets.items())),
        },
        "scope": {
            "included": "residual and non-residual commit-level records with a non-empty classifier request",
            "excluded": "unknown-lifecycle records and deterministic ODC records with no classifier evidence packet",
        },
        "rubric": rubric,
        "predeclared_adequacy_rule": {
            "decision_sufficiency_point_estimate_at_least": 0.95,
            "decision_sufficiency_wilson_lower_bound_at_least": 0.90,
        },
        "inputs": {
            "prompts": {"path": str(args.prompts.relative_to(ROOT)), "sha256": sha256(args.prompts)},
            "evidence": {"path": str(args.evidence.relative_to(ROOT)), "sha256": sha256(args.evidence)},
            **({
                "excluded_sample": {
                    "path": str(exclude_sample.relative_to(ROOT)),
                    "sha256": sha256(exclude_sample),
                }
            } if exclude_sample else {}),
        },
        "outputs": {
            "sample": {"path": str(SAMPLE_PATH.relative_to(ROOT)), "sha256": sha256(SAMPLE_PATH)},
            "review_template_at_sampling": {
                "path": str(REVIEW_PATH.relative_to(ROOT)),
                "sha256": sha256(REVIEW_PATH),
            },
        },
    }
    dump_json(MANIFEST_PATH, manifest)
    print(json.dumps(manifest["sampling"], indent=2, sort_keys=True))


def sentence_difference(full: str, retained: str) -> list[str]:
    """Return sentence occurrences in ``full`` that do not occur in ``retained``."""
    full_sentences = [s.strip() for s in _SENT_SPLIT.split(full) if s.strip()]
    retained_counts = Counter(
        s.strip() for s in _SENT_SPLIT.split(retained) if s.strip())
    omitted = []
    for sentence in full_sentences:
        if retained_counts[sentence]:
            retained_counts[sentence] -= 1
        else:
            omitted.append(sentence)
    return omitted


def candidate_structural_removals(raw: str, stripped: str) -> list[str]:
    """Show prose-like raw lines absent after structural removal for review."""
    candidates = []
    for line in raw.splitlines():
        clean = _strip_inline(line).strip(" \t*->")
        if not clean or clean in stripped or n_words(clean) < 4:
            continue
        candidates.append(clean)
    return candidates


def render(args: argparse.Namespace) -> None:
    rows = list(load_jsonl(SAMPLE_PATH))
    start = max(1, args.start)
    end = min(len(rows), start + args.count - 1)
    for row in rows[start - 1:end]:
        print(f"\n===== {row['index']:03d} {row['record_id']} "
              f"{row['language']} {row['residuality']} =====")
        print(f"facets={','.join(row['facets'])} project={row['project']}")
        if args.compact:
            packet = row["evidence_packet"]
            stripped = row["after_structural_removal"]
            full = row["full_evidence"]
            omitted = sentence_difference(stripped["commit_message"], packet["commit_message"])
            omitted += sentence_difference(stripped["issue_body"], packet["issue_body"])
            structural = candidate_structural_removals(
                full["commit_message"], stripped["commit_message"])
            structural += candidate_structural_removals(
                full["issue_body"], stripped["issue_body"])
            print("\n--- PACKET ---")
            print("\n".join(x for x in (packet["commit_message"], packet["issue_body"]) if x)
                  or "(empty)")
            if packet["issue_labels"]:
                print(f"[issue labels: {packet['issue_labels']}]")
            if packet["advisory"]:
                print(f"[advisory: {', '.join(packet['advisory'])}]")
            print("\n--- OMITTED AFTER STRUCTURAL REMOVAL ---")
            print("\n".join(f"* {x}" for x in omitted) or "(none)")
            if not args.no_structural:
                print("\n--- PROSE-LIKE STRUCTURAL REMOVALS ---")
                print("\n".join(f"* {x}" for x in structural) or "(none)")
            continue
        print("\n--- COMPLETE COMMIT ---")
        print(row["full_evidence"]["commit_message"] or "(empty)")
        print("\n--- PACKET COMMIT ---")
        print(row["evidence_packet"]["commit_message"] or "(empty)")
        print("\n--- COMPLETE ISSUE ---")
        print(row["full_evidence"]["issue_body"] or "(empty)")
        print("\n--- PACKET ISSUE ---")
        print(row["evidence_packet"]["issue_body"] or "(empty)")
        if row["evidence_packet"]["issue_labels"]:
            print("\n--- ISSUE LABELS (preserved unchanged) ---")
            print(row["evidence_packet"]["issue_labels"])
        if row["full_evidence"]["advisory"]:
            print("\n--- ADVISORY (preserved separately) ---")
            print(", ".join(row["full_evidence"]["advisory"]))


def read_review() -> list[dict]:
    with REVIEW_PATH.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def apply_codes(_: argparse.Namespace) -> None:
    """Expand the manually recorded index sets into the record-level TSV."""
    sample = list(load_jsonl(SAMPLE_PATH))
    codes = json.loads(CODES_PATH.read_text(encoding="utf-8"))
    partial = set(codes["sufficient_but_partial_indices"])
    insufficient = set(codes["insufficient_indices"])
    medium = set(codes["medium_confidence_indices"])
    valid = {row["index"] for row in sample}
    mentioned = partial | insufficient | medium
    if partial & insufficient:
        raise SystemExit("partial and insufficient index sets overlap")
    if not mentioned <= valid:
        raise SystemExit(f"review codes contain invalid indices: {sorted(mentioned - valid)}")

    defaults = {
        "complete": codes["complete_default"],
        "sufficient_but_partial": codes["sufficient_but_partial_default"],
        "insufficient": codes["insufficient_default"],
    }
    notes = codes.get("notes", {})
    counts = Counter()
    with REVIEW_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["index", "record_id", "outcome", "confidence", "note"])
        for row in sample:
            index = row["index"]
            if index in insufficient:
                outcome = "insufficient"
            elif index in partial:
                outcome = "sufficient_but_partial"
            else:
                outcome = "complete"
            confidence = "medium" if index in medium else "high"
            note = notes.get(str(index), defaults[outcome])
            writer.writerow([index, row["record_id"], outcome, confidence, note])
            counts[outcome] += 1
    print(json.dumps(dict(sorted(counts.items())), indent=2))


def report(_: argparse.Namespace) -> None:
    sample = list(load_jsonl(SAMPLE_PATH))
    review = read_review()
    expected = {(str(row["index"]), row["record_id"]) for row in sample}
    observed = {(row["index"], row["record_id"]) for row in review}
    if len(review) != len(sample) or observed != expected:
        raise SystemExit("review rows do not match the frozen sample")
    for row in review:
        if row["outcome"] not in OUTCOMES:
            raise SystemExit(f"invalid or missing outcome for {row['record_id']}")
        if row["confidence"] not in CONFIDENCE:
            raise SystemExit(f"invalid or missing confidence for {row['record_id']}")

    total = len(review)
    outcome_counts = Counter(row["outcome"] for row in review)
    confidence_counts = Counter(row["confidence"] for row in review)
    complete = outcome_counts["complete"]
    sufficient = complete + outcome_counts["sufficient_but_partial"]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    adequacy = manifest["predeclared_adequacy_rule"]
    complete_ci = wilson(complete, total)
    sufficient_ci = wilson(sufficient, total)
    sample_by_key = {
        (str(row["index"]), row["record_id"]): row for row in sample
    }
    by_language = {}
    by_residuality = {}
    for group_name, field in (("language", "language"),
                              ("residuality", "residuality")):
        grouped = {}
        values = sorted({row[field] for row in sample})
        for value in values:
            members = [
                row for row in review
                if sample_by_key[(row["index"], row["record_id"])][field] == value
            ]
            counts = Counter(row["outcome"] for row in members)
            grouped[value] = {
                "n": len(members),
                "outcomes": dict(sorted(counts.items())),
                "decision_sufficient": len(members) - counts["insufficient"],
            }
        if group_name == "language":
            by_language = grouped
        else:
            by_residuality = grouped
    result = {
        "schema": "manual-semantic-packet-audit-report-v1",
        "protocol": manifest.get("protocol", "broad-context-v1"),
        "manifest": {
            "path": str(MANIFEST_PATH.relative_to(ROOT)),
            "sha256": sha256(MANIFEST_PATH),
        },
        "sample": {
            "path": str(SAMPLE_PATH.relative_to(ROOT)),
            "sha256": sha256(SAMPLE_PATH),
            "n": total,
        },
        "review": {
            "path": str(REVIEW_PATH.relative_to(ROOT)),
            "sha256": sha256(REVIEW_PATH),
            "manual_codes_path": str(CODES_PATH.relative_to(ROOT)),
            "manual_codes_sha256": sha256(CODES_PATH),
            "outcomes": dict(sorted(outcome_counts.items())),
            "confidence": dict(sorted(confidence_counts.items())),
        },
        "semantic_completeness": {
            "successes": complete,
            "total": total,
            "estimate": complete / total,
            "wilson_95_percent": complete_ci,
        },
        "decision_sufficiency": {
            "successes": sufficient,
            "total": total,
            "estimate": sufficient / total,
            "wilson_95_percent": sufficient_ci,
        },
        "descriptive_breakdown": {
            "by_language": by_language,
            "by_residuality": by_residuality,
        },
        "predeclared_adequacy_rule_met": (
            sufficient / total >= adequacy["decision_sufficiency_point_estimate_at_least"]
            and sufficient_ci[0] >= adequacy["decision_sufficiency_wilson_lower_bound_at_least"]
        ),
    }
    dump_json(REPORT_PATH, result)
    print(json.dumps(result, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR,
        help="directory for the frozen sample, review, and report",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    prep.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    prep.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prep.add_argument("--sample-n", type=int, default=DEFAULT_N)
    prep.add_argument("--exclude-sample", type=Path)
    prep.add_argument(
        "--protocol", choices=["broad-context-v1", "decision-scoped-v2"],
        default="broad-context-v1",
    )
    prep.set_defaults(func=prepare)

    show = sub.add_parser("render")
    show.add_argument("--start", type=int, default=1)
    show.add_argument("--count", type=int, default=10)
    show.add_argument("--compact", action="store_true")
    show.add_argument("--no-structural", action="store_true")
    show.set_defaults(func=render)

    score = sub.add_parser("report")
    score.set_defaults(func=report)

    expand = sub.add_parser("apply-codes")
    expand.set_defaults(func=apply_codes)

    args = parser.parse_args()
    configure_audit_dir(args.audit_dir)
    args.func(args)


if __name__ == "__main__":
    main()
