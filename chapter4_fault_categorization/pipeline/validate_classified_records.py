#!/usr/bin/env python3
"""Exhaustively validate enriched JSONL against the packaged input corpus."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterator, TextIO

from classify_all_records import evidence_record


FACETS = ("fault_type", "security")
LABELS = {
    "fault_type": {
        "state_or_resource_management",
        "checking_or_validation",
        "algorithm_or_logic",
        "interface_or_contract",
        "concurrency_or_ordering",
        "structure_or_capability",
        "not_a_fault",
        "unknown",
    },
    "security": {"security_relevant", "not_reported_as_security", "unknown"},
}
SOURCES = {"commit_message", "issue", "advisory"}
BASE_KEYS = {"label", "confidence", "evidence_quote", "evidence_source", "rationale"}
CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
CVE_FULL_RE = re.compile(r"CVE-\d{4}-\d{4,7}")
MISSING = object()


class DuplicateKeyError(ValueError):
    pass


def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise DuplicateKeyError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value}")


def open_input(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def parsed_lines(path: Path) -> Iterator[tuple[int, Any]]:
    with open_input(path) as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: blank line")
            try:
                obj = json.loads(
                    line,
                    object_pairs_hook=no_duplicate_keys,
                    parse_constant=reject_constant,
                )
            except (json.JSONDecodeError, DuplicateKeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid strict JSON: {exc}") from exc
            yield line_no, obj


def type_strict_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(type_strict_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(type_strict_equal(a, b) for a, b in zip(left, right))
    return left == right


def source_haystacks(rec: dict, source: str) -> list[str]:
    if source == "commit_message":
        value = rec.get("commit_message")
        return [value] if isinstance(value, str) else []
    if source == "issue":
        issue = rec.get("issue")
        if not isinstance(issue, dict):
            return []
        return [value for value in issue.values() if isinstance(value, str)]
    if source == "advisory":
        values = rec.get("cve_ids")
        return [value for value in values or [] if isinstance(value, str)]
    return []


def expected_cves(rec: dict) -> set[str]:
    found: set[str] = set()
    for value in rec.get("cve_ids") or []:
        if isinstance(value, str):
            found.update(match.upper() for match in CVE_RE.findall(value))
    commit = rec.get("commit_message")
    if isinstance(commit, str):
        commit = re.split(r"\n*\[buggy-commit message\]", commit, maxsplit=1, flags=re.IGNORECASE)[0]
        found.update(match.upper() for match in CVE_RE.findall(commit))
    if rec.get("issue_link") != "suspect" and isinstance(rec.get("issue"), dict):
        for value in rec["issue"].values():
            if isinstance(value, str):
                found.update(match.upper() for match in CVE_RE.findall(value))
    return found


def rationale_word_count(text: str) -> int:
    return len(re.findall(r"\S+", text, flags=re.UNICODE))


def validate_facet(rec: dict, facet: str, entry: Any, where: str, errors: list[str]) -> None:
    if not isinstance(entry, dict):
        errors.append(f"{where}.{facet}: classification is not an object")
        return
    expected_keys = BASE_KEYS | ({"cve_ids"} if facet == "security" else set())
    if set(entry) != expected_keys:
        errors.append(
            f"{where}.{facet}: keys {sorted(entry)} != expected {sorted(expected_keys)}"
        )
        return

    label = entry.get("label")
    if type(label) is not str or label not in LABELS[facet]:
        errors.append(f"{where}.{facet}.label: invalid label {label!r}")
    if entry.get("confidence") != "high":
        errors.append(f"{where}.{facet}.confidence: must equal 'high'")
    rationale = entry.get("rationale")
    if type(rationale) is not str:
        errors.append(f"{where}.{facet}.rationale: must be a string")
    else:
        words = rationale_word_count(rationale)
        if not 1 <= words <= 25:
            errors.append(f"{where}.{facet}.rationale: {words} words, expected 1..25")

    quote = entry.get("evidence_quote")
    source = entry.get("evidence_source")
    if label == "unknown":
        if quote is not None or source is not None:
            errors.append(f"{where}.{facet}: unknown must have null quote and source")
    else:
        if type(quote) is not str or not quote:
            errors.append(f"{where}.{facet}: non-unknown label requires a nonempty quote")
        if source not in SOURCES:
            errors.append(f"{where}.{facet}: invalid evidence source {source!r}")
        elif isinstance(quote, str) and quote:
            if not any(quote in haystack for haystack in source_haystacks(rec, source)):
                errors.append(f"{where}.{facet}: quote is not an exact substring of {source}")

    if facet == "security":
        cves = entry.get("cve_ids")
        if not isinstance(cves, list) or any(type(value) is not str for value in cves):
            errors.append(f"{where}.security.cve_ids: must be a string array")
            return
        if len(cves) != len(set(cves)):
            errors.append(f"{where}.security.cve_ids: duplicate identifiers")
        for value in cves:
            if not CVE_FULL_RE.fullmatch(value):
                errors.append(f"{where}.security.cve_ids: invalid canonical identifier {value!r}")
        expected = expected_cves(rec)
        if set(cves) != expected:
            errors.append(
                f"{where}.security.cve_ids: {sorted(cves)} != explicit {sorted(expected)}"
            )
        if expected and label != "security_relevant":
            errors.append(f"{where}.security: explicit CVE requires security_relevant")
        if label in {"unknown", "not_reported_as_security"} and cves:
            errors.append(f"{where}.security: {label} must have an empty cve_ids array")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data_dist/evidence.jsonl.gz")
    parser.add_argument("--output", default="data_dist_classified/evidence_classified.jsonl")
    parser.add_argument("--max-errors", type=int, default=100)
    args = parser.parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    errors: list[str] = []
    processing_errors: list[str] = []
    counts: Counter[tuple[str, str]] = Counter()
    strata: Counter[tuple[str, str]] = Counter()
    total = 0

    try:
        pairs = zip_longest(parsed_lines(input_path), parsed_lines(output_path), fillvalue=MISSING)
        for pair_no, pair in enumerate(pairs, 1):
            input_item, output_item = pair
            if input_item is MISSING:
                errors.append(f"output has an extra record at line {pair_no}")
                break
            if output_item is MISSING:
                errors.append(f"output ended before input at line {pair_no}")
                break
            input_line, rec = input_item
            output_line, enriched = output_item
            total += 1
            where = f"{output_path}:{output_line}:record={rec.get('record_id') if isinstance(rec, dict) else '?'}"
            if not isinstance(rec, dict) or not isinstance(enriched, dict):
                errors.append(f"{where}: input and output must both be objects")
                continue
            collided = sorted(set(rec) & set(FACETS))
            if collided:
                # Reported separately, not a violation: those fields are the input's
                # own.  The unchanged-original check below proves they were kept.
                processing_errors.append(f"{where}: pre-existing field(s) {', '.join(collided)}")
            if set(enriched) != set(rec) | set(FACETS):
                errors.append(f"{where}: output top-level keys do not equal original plus facets")
            original_projection = {key: enriched.get(key, MISSING) for key in rec}
            if not type_strict_equal(rec, original_projection):
                errors.append(f"{where}: at least one original field or value changed")
            if rec.get("record_id") != enriched.get("record_id"):
                errors.append(f"{where}: record order/identifier mismatch")
            view = evidence_record(rec)
            for facet in FACETS:
                if facet in rec:  # not ours to validate; reported above
                    continue
                validate_facet(view, facet, enriched.get(facet), where, errors)
                entry = enriched.get(facet)
                if isinstance(entry, dict) and isinstance(entry.get("label"), str):
                    counts[(facet, entry["label"])] += 1
            strata[(str(rec.get("language")), str(rec.get("residuality")))] += 1
            if len(errors) >= args.max_errors:
                break
    except (OSError, ValueError) as exc:
        errors.append(str(exc))

    if errors:
        print(f"validation failed with {len(errors)} reported violation(s):", file=sys.stderr)
        for error in errors[: args.max_errors]:
            print(f"- {error}", file=sys.stderr)
        return 1

    summary = {
        "validated_records": total,
        "input": str(input_path),
        "output": str(output_path),
        "processing_errors": processing_errors,
        "strata": {f"{lang}/{resid}": n for (lang, resid), n in sorted(strata.items())},
        "labels": {
            facet: {
                label: counts[(facet, label)]
                for label in sorted({lab for fac, lab in counts if fac == facet})
            }
            for facet in FACETS
        },
        "violations": 0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
