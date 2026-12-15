#!/usr/bin/env python3
"""Freeze paper targets and the exact locally available population inputs.

This stage does not manufacture rows for paper-level counts that are absent
from the public artifacts.  It records those deficits explicitly so the later
re-mining stage has a measurable completion target.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]

CPP_RESIDUAL = ROOT / "material/datasets/cpp/residual_post_release.csv"
CPP_NONRESIDUAL = ROOT / "material/datasets/pools/cppbugs_nores.csv"
JAVA_RESIDUAL = ROOT / "material/datasets/java/residual_post_release.csv"
JAVA_NONRESIDUAL = ROOT / "material/datasets/pools/JAVABUGS_ALL_NORES.csv"
PYTHON_ARCHIVE = ROOT / "material/source_archives/DSN2026_Python_rep_package.zip"
PYTHON_MEMBER = "rep_package/dataset/Python_res_nores_dataset.jsonl"

# Table I of the C/C++--Java paper and the exact released predictor artifact.
# The paper prose rounds these combined populations to roughly 10k residual
# and 200k non-residual function records.
TARGETS = {
    ("cpp", "residual"): 4_010,
    ("cpp", "non_residual"): 96_541,
    ("java", "residual"): 3_118,
    ("java", "non_residual"): 89_851,
    ("python", "residual"): 2_284,
    ("python", "non_residual"): 2_221,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_csv(path: Path, fields: list[str]) -> dict[str, Any]:
    header = list(pd.read_csv(path, nrows=0).columns)
    wanted = [field for field in fields if field in header]
    rows = 0
    counts: dict[str, collections.Counter[str]] = {
        field: collections.Counter() for field in wanted
    }
    for frame in pd.read_csv(path, usecols=wanted or [header[0]], chunksize=25_000, low_memory=False):
        rows += len(frame)
        for field in wanted:
            values = frame[field].fillna("<NA>").astype(str).str.strip()
            counts[field].update(values)
    return {
        "rows": rows,
        "columns": len(header),
        "header": header,
        "value_counts": {field: dict(sorted(counter.items())) for field, counter in counts.items()},
    }


def count_python_archive(path: Path) -> dict[str, Any]:
    labels: collections.Counter[int] = collections.Counter()
    splits: collections.Counter[str] = collections.Counter()
    origins: collections.Counter[str] = collections.Counter()
    rows = 0
    keys: set[str] | None = None
    with zipfile.ZipFile(path) as archive, archive.open(PYTHON_MEMBER) as handle:
        for raw in handle:
            record = json.loads(raw)
            rows += 1
            labels[int(record["bug_label"])] += 1
            splits[str(record.get("split"))] += 1
            origins[str(record.get("dataset_origin"))] += 1
            if keys is None:
                keys = set(record)
    return {
        "rows": rows,
        "columns": len(keys or set()),
        "bug_label_counts": dict(sorted(labels.items())),
        "split_counts": dict(sorted(splits.items())),
        "origin_counts": dict(sorted(origins.items())),
    }


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def main() -> None:
    inputs = {
        "cpp_residual": CPP_RESIDUAL,
        "cpp_nonresidual_candidate": CPP_NONRESIDUAL,
        "java_residual": JAVA_RESIDUAL,
        "java_nonresidual_candidate": JAVA_NONRESIDUAL,
        "python_predictor_archive": PYTHON_ARCHIVE,
    }
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    cpp_r = count_csv(CPP_RESIDUAL, ["project", "repo_url", "commit"])
    cpp_n = count_csv(CPP_NONRESIDUAL, ["label_residuo", "repo_url", "commit"])
    java_r = count_csv(JAVA_RESIDUAL, ["repo_url", "commit", "classification"])
    java_n = count_csv(
        JAVA_NONRESIDUAL,
        ["label_residuo_JAVARESNORES", "repo_url", "commit", "classification"],
    )
    python = count_python_archive(PYTHON_ARCHIVE)

    # "Available" here means physically present candidate rows.  It is not a
    # claim that blank C/C++ pool labels or Java unknown rows have passed the
    # lifecycle audit.
    local = {
        ("cpp", "residual"): cpp_r["rows"],
        ("cpp", "non_residual"): cpp_n["rows"],
        ("java", "residual"): java_r["rows"],
        ("java", "non_residual"): int(
            java_n["value_counts"].get("classification", {}).get("pre-release", 0)
        ),
        ("python", "residual"): int(python["bug_label_counts"].get(1, 0)),
        ("python", "non_residual"): int(python["bug_label_counts"].get(0, 0)),
    }

    inventory_rows: list[dict[str, Any]] = []
    for language, label in sorted(TARGETS):
        target = TARGETS[(language, label)]
        present = local[(language, label)]
        inventory_rows.append(
            {
                "language": language,
                "label": label,
                "paper_or_artifact_target_rows": target,
                "locally_available_candidate_rows": present,
                "unrecovered_rows": max(0, target - present),
                "over_target_candidate_rows": max(0, present - target),
                "target_met": present >= target,
            }
        )

    interim = EXPERIMENT / "data/interim"
    coverage = EXPERIMENT / "results/coverage"
    manifests = EXPERIMENT / "manifests"
    for directory in (interim, coverage, manifests):
        directory.mkdir(parents=True, exist_ok=True)

    inventory_path = interim / "population_inventory.csv"
    gap_path = coverage / "population_gap.csv"
    pd.DataFrame(inventory_rows).to_csv(inventory_path, index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(inventory_rows).to_csv(gap_path, index=False, quoting=csv.QUOTE_MINIMAL)

    total_target = collections.Counter[str]()
    total_local = collections.Counter[str]()
    for row in inventory_rows:
        total_target[row["label"]] += row["paper_or_artifact_target_rows"]
        total_local[row["label"]] += row["locally_available_candidate_rows"]

    manifest = {
        "stage": "00_population_inventory",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": rel(SCRIPT),
        "generated_by_sha256": sha256(SCRIPT),
        "inputs": {
            name: {"path": rel(path), "size": path.stat().st_size, "sha256": sha256(path)}
            for name, path in inputs.items()
        },
        "python_archive_member": PYTHON_MEMBER,
        "source_audits": {
            "cpp_residual": cpp_r,
            "cpp_nonresidual_candidate": cpp_n,
            "java_residual": java_r,
            "java_nonresidual_candidate": java_n,
            "python_predictor": python,
        },
        "targets": inventory_rows,
        "target_totals": dict(sorted(total_target.items())),
        "locally_available_candidate_totals": dict(sorted(total_local.items())),
        "outputs": {
            "inventory": {"path": rel(inventory_path), "sha256": sha256(inventory_path)},
            "gap_table": {"path": rel(gap_path), "sha256": sha256(gap_path)},
        },
        "invariants": {
            "combined_target_rows": sum(total_target.values()),
            "combined_target_residual": total_target["residual"],
            "combined_target_non_residual": total_target["non_residual"],
            "python_rows_equal_released_archive": python["rows"] == 4_505,
            "python_labels_sum_to_rows": sum(python["bug_label_counts"].values()) == python["rows"],
            "no_reported_count_materialized_without_source_row": True,
        },
        "caveats": [
            "The public C/C++--Java Zenodo package omits the full pre-release tables; local pool files are separate candidate snapshots and remain subject to row-level lifecycle audit.",
            "The public Java post-release file has 3,097 rows although Table I reports 3,118; the 21-row discrepancy remains an explicit recovery target.",
            "Blank C/C++ label_residuo values are not converted into verified non-residual labels by this stage.",
            "Java rows classified unknown are not counted as locally available non-residual records.",
        ],
    }
    manifest_path = manifests / "00_population_inventory.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"target_totals": manifest["target_totals"], "rows": inventory_rows}, indent=2))


if __name__ == "__main__":
    main()
