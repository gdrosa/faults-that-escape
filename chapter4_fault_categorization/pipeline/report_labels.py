#!/usr/bin/env python3
"""Turn the agent labels into the study's actual answer.

Per facet, the distribution over residual vs non-residual faults, in three
views that answer different questions:

  all        includes `unknown` -- the abstention rate is itself a finding, and
             hiding it would make a facet look decided when it is not;
  decided    `unknown` dropped -- "which fault types are most frequent" is a
             question about the faults that could be typed at all;
  high       only confidence == high -- the strict-certainty subset, obtainable
             from the calibrated run without a second pass, but biased: a race
             or a CVE gets named outright far more often than a wrong
             initialisation does.

Counts are per fixing commit (the labels are), never per corpus row.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

FACETS = ("fault_type", "security")
SIDES = ("residual", "non_residual", "unknown")


def load_labels(paths: list[Path]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in paths:
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                lab = json.loads(line)
                out[lab["record_id"]] = lab  # a re-labelled record wins
            except (json.JSONDecodeError, KeyError):
                pass
    return out


def sides_of(evidence: Path, wanted: set[str]) -> dict[str, str]:
    side: dict[str, str] = {}
    for line in evidence.open(encoding="utf-8"):
        rec = json.loads(line)
        if rec["record_id"] in wanted:
            side[rec["record_id"]] = rec.get("residuality") or "unknown"
    return side


def table(rows: Counter, title: str) -> None:
    total = sum(rows.values())
    if not total:
        return
    print(f"  {title} (n={total})")
    for label, n in rows.most_common():
        print(f"    {label:32} {n:6}  {100 * n / total:5.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="*", type=Path,
                    # Sidecars such as multi_fault_commits.jsonl are not
                    # codebook-shaped batch outputs and must not shadow them.
                    default=sorted(Path("labels/agent").glob("b*.jsonl")))
    ap.add_argument("--evidence", type=Path, default=Path("data/evidence_augmented.jsonl"))
    args = ap.parse_args()

    labels = load_labels(list(args.labels))
    if not labels:
        print("no labels yet")
        return 0
    side = sides_of(args.evidence, set(labels))

    counts: dict[tuple, Counter] = defaultdict(Counter)
    for rid, lab in labels.items():
        s = side.get(rid, "unknown")
        for facet in FACETS:
            entry = lab.get(facet)
            if not isinstance(entry, dict):
                continue
            value = str(entry.get("label", "")).strip().lower()
            counts[(facet, s, "all")][value] += 1
            if value != "unknown":
                counts[(facet, s, "decided")][value] += 1
            # "high confidence that it is unknown" is an abstention, not a
            # label, so the strict view counts only decided ones.
            if value != "unknown" and entry.get("confidence") == "high":
                counts[(facet, s, "high")][value] += 1

    print(f"{len(labels)} labelled commits "
          f"({', '.join(f'{s} {sum(1 for r in labels if side.get(r) == s)}' for s in SIDES)})\n")
    for facet in FACETS:
        print(f"=== {facet} ===")
        for s in SIDES:
            if not counts[(facet, s, "all")]:
                continue
            print(f" [{s}]")
            for view in ("all", "decided", "high"):
                table(counts[(facet, s, view)], view)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
