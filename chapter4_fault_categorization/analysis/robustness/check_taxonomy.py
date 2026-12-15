#!/usr/bin/env python3
"""Read-only reviewer diagnostics of the archived Chapter 4 analysis ledger."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LEDGER = ROOT / "residual-taxonomy-labeling/consensus_remediation/frozen_remediated_ledger.jsonl"
LABELS = ("algorithm_or_logic", "state_or_resource_management",
          "interface_or_contract", "checking_or_validation",
          "concurrency_or_ordering", "structure_or_capability")
EXPECTED = {
    "cpp": [[90, 70, 97, 57, 21, 6], [119, 176, 136, 77, 47, 8]],
    "java": [[131, 109, 139, 64, 53, 18], [79, 105, 148, 72, 73, 10]],
    "python": [[378, 139, 197, 111, 0, 68], [163, 72, 189, 140, 18, 12]],
}
SIDES = ("residual", "non_residual")
rows = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]
assert len(rows) == 5568
result = {"ledger_sha256": hashlib.sha256(LEDGER.read_bytes()).hexdigest(),
          "scope": "exploratory archived-label sensitivity, not lifecycle validation",
          "seed": 20261002, "bootstrap_replicates": 5000, "languages": {}}

def counts(rs):
    return [[sum(r["residuality"] == side and r["fault_type"]["label"] == k
                 for r in rs) for k in LABELS] for side in SIDES]

def difference(rs):
    c = counts(rs)
    if not all(sum(x) for x in c):
        return None
    return c[0][0] / sum(c[0]) - c[1][0] / sum(c[1])

def security_matrix(rs, projects):
    m = np.zeros((len(projects), 4))
    index = {p: i for i, p in enumerate(projects)}
    for r in rs:
        sec = r["security"]["label"]
        if sec not in ("security_relevant", "not_reported_as_security"):
            continue
        pos = (0 if r["residuality"] == "residual" else 2)
        pos += sec != "security_relevant"
        m[index[r["project_group"]], pos] += 1
    return m

def mh(cells):
    num = den = 0.
    for a, b, c, d in cells:
        n = a + b + c + d
        if n:
            num += a * d / n
            den += b * c / n
    return num / den if den else (math.inf if num else math.nan)

matrices = []
for lang in EXPECTED:
    rs = [r for r in rows if r["language"] == lang]
    assert counts(rs) == EXPECTED[lang], (lang, counts(rs))
    projects = sorted({r["project_group"] for r in rs})
    drops = {p: difference([r for r in rs if r["project_group"] != p])
             for p in projects}
    valid = {p: v for p, v in drops.items() if v is not None}
    nr, nn = map(sum, EXPECTED[lang])
    ar, an = EXPECTED[lang][0][0], EXPECTED[lang][1][0]
    diff = ar / nr - an / nn
    # Each switch has weight 1/n; use the larger weight first, up to capacity.
    actions = sorted([(1 / nr, ar), (1 / nn, nn - an)], reverse=True)
    remaining = diff
    threshold = 0
    for weight, capacity in actions:
        need = min(capacity, math.ceil((remaining - 1e-12) / weight))
        threshold += need
        remaining -= need * weight
        if remaining <= 1e-12:
            break
    coverage = []
    for side, route in sorted({(r["residuality"], r["mechanism_route"]) for r in rs}):
        cell = [r for r in rs if (r["residuality"], r["mechanism_route"]) == (side, route)]
        coverage.append({"side": side, "route": route, "n": len(cell),
                         "typed": sum(r["fault_type"]["label"] in LABELS for r in cell)})
    result["languages"][lang] = {
        "coverage": coverage, "algorithm_difference": diff,
        "leave_project_out_range": [min(valid.values()), max(valid.values())],
        "leave_project_out_details": drops,
        "projects": len(projects), "valid_project_deletions": len(valid),
        "min_adversarial_switches": threshold,
        "fraction_of_typed_records": threshold / (nr + nn),
    }
    matrices.append(security_matrix(rs, projects))

rng = np.random.default_rng(20261002)
draws = []
for _ in range(5000):
    cells = [m[rng.integers(0, len(m), len(m))].sum(axis=0) for m in matrices]
    value = mh(cells)
    if not math.isnan(value):
        draws.append(value)
result["security_project_bootstrap"] = {
    "point_mh_or": mh([m.sum(axis=0) for m in matrices]),
    "percentile_95": np.percentile(draws, [2.5, 97.5]).tolist(),
    "valid": len(draws), "infinite": sum(math.isinf(v) for v in draws),
    "failed": 5000 - len(draws),
}
OUT.joinpath("taxonomy_sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: {a: b for a, b in v.items() if a != "leave_project_out_details"}
                  for k, v in result["languages"].items()}, indent=2))
print(json.dumps(result["security_project_bootstrap"], indent=2))
