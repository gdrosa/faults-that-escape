#!/usr/bin/env python3
"""Derive only what the original human audit's summaries actually identify."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
SAMPLE = WORKSPACE / "residual-taxonomy-labeling/consensus_remediation/validation_sample_400.jsonl"
SUMMARY = ROOT / "human_summary.json"
SAMPLE_FIELDS = ("record_id", "language", "residuality", "mechanism_route")


def metadata():
    with SAMPLE.open(encoding="utf-8") as stream:
        return [{k: r[k] for k in SAMPLE_FIELDS} for r in
                (json.loads(line) for line in stream if line.strip())]


def wilson(matches, n):
    z = 1.959963984540054
    p = matches / n
    denominator = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denominator
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return [centre-radius, centre+radius]


def calculate():
    human = json.loads(SUMMARY.read_text())
    rows = metadata()
    cells = Counter((r["language"], r["residuality"], r["mechanism_route"]) for r in rows)
    assert len(rows) == len({r["record_id"] for r in rows}) == human["overall"]["n"]
    for language, summary in human["by_language"].items():
        assert sum(r["language"] == language for r in rows) == summary["n"]
    for route, summary in human["by_route"].items():
        assert sum(r["mechanism_route"] == route for r in rows) == summary["n"]
    assert sum(r["matches"] for r in human["by_language"].values()) == human["overall"]["matches"]
    assert sum(r["matches"] for r in human["by_route"].values()) == human["overall"]["matches"]
    mapped = [r for r in rows if r["mechanism_route"] == "pyresbugs_odc_crosswalk"]
    assert len(mapped) == 74 and all(r["language"] == "python" and r["residuality"] == "residual" for r in mapped)
    assert sum(r["language"] == "python" and r["residuality"] == "residual" for r in rows) == 74
    mapped_matches = human["by_route"]["pyresbugs_odc_crosswalk"]["matches"]
    python_matches = human["by_language"]["python"]["matches"]
    python_text_n = human["by_language"]["python"]["n"] - len(mapped)
    python_text_matches = python_matches - mapped_matches
    exact = {
        "python_residual_mapping": {"matches": mapped_matches, "n": len(mapped),
            "agreement": mapped_matches/len(mapped), "wilson_95": wilson(mapped_matches, len(mapped)),
            "derivation": "All mapped cases are Python residual cases; reported mapping matches = 74/74."},
        "python_non_residual_text": {"matches": python_text_matches, "n": python_text_n,
            "agreement": python_text_matches/python_text_n,
            "wilson_95": wilson(python_text_matches, python_text_n),
            "derivation": "(123 - 74) / (135 - 74) = 49/61; no new decisions."},
        "full_routing_micro_f1": {"value": human["overall"]["matches"]/len(rows),
            "condition": "Single-label eight-outcome evaluation, including unknown and not_a_fault; micro precision, recall and F1 equal full-routing accuracy. Not an extra validation."}
    }
    bounds = {}
    for language in ("cpp", "java"):
        total = human["by_language"][language]
        errors = total["n"] - total["matches"]
        for side in ("residual", "non_residual"):
            n = sum(r["language"] == language and r["residuality"] == side for r in rows)
            least_errors = max(0, errors - (total["n"] - n))
            most_errors = min(errors, n)
            bounds[f"{language}:{side}"] = {"n": n,
                "matches_min": n-most_errors, "matches_max": n-least_errors,
                "agreement_bounds": [(n-most_errors)/n, (n-least_errors)/n]}
    # Enumerate every C/C++ and Java error allocation that respects the published
    # language and route totals; no record receives an invented reference label.
    allocations = []
    cpp_errors = human["by_language"]["cpp"]["n"] - human["by_language"]["cpp"]["matches"]
    java_errors = human["by_language"]["java"]["n"] - human["by_language"]["java"]["matches"]
    for cr in range(cpp_errors+1):
        for jr in range(java_errors+1):
            error_counts = {"cpp:residual": cr, "cpp:non_residual": cpp_errors-cr,
                            "java:residual": jr, "java:non_residual": java_errors-jr,
                            "python:residual": 0, "python:non_residual": python_text_n-python_text_matches}
            matches = {}
            valid = True
            for key, errors in error_counts.items():
                language, side = key.split(":")
                n = sum(r["language"] == language and r["residuality"] == side for r in rows)
                if not 0 <= errors <= n:
                    valid = False
                matches[key] = n-errors
            if valid:
                allocations.append(matches)
    for side in ("residual", "non_residual"):
        n = sum(r["residuality"] == side for r in rows)
        totals = [sum(v for k, v in a.items() if k.endswith(":"+side)) for a in allocations]
        bounds[f"pooled:{side}"] = {"n": n, "matches_min": min(totals),
            "matches_max": max(totals), "agreement_bounds": [min(totals)/n, max(totals)/n]}
    return {
        "scope": "Algebraic inference from original human aggregate results; not a new audit or AI-imputed human labels.",
        "identity_assumption": human["identity_assumption"],
        "inputs_sha256": {str(p.relative_to(WORKSPACE)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (SAMPLE, SUMMARY,
                                    WORKSPACE / human["source_text"].split(",")[0],
                                    WORKSPACE / human["source_table"])},
        "sample_cells": {":".join(k): n for k, n in sorted(cells.items())},
        "exactly_derived": exact,
        "partial_identification_bounds_not_confidence_intervals": bounds,
        "number_of_feasible_class_error_allocations": len(allocations),
        "nonidentifiability_witnesses_hypothetical_not_observed": [allocations[0], allocations[-1]],
        "not_identified": ["Original human eight-category confusion matrices", "Category-specific precision/recall/macro-F1",
                           "Unique C/C++ and Java lifecycle-specific agreements", "Record-level human reference decisions"],
        "historical_results_changed": False,
    }


if __name__ == "__main__":
    result = calculate()
    with (ROOT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"exactly_derived": result["exactly_derived"],
                      "feasible_allocations": result["number_of_feasible_class_error_allocations"]}, indent=2))
