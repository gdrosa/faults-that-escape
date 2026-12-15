#!/usr/bin/env python3
"""Export a compact thesis table and reproducibility mirror from saved results."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import shutil

import run_ablation as experiment

HERE = Path(__file__).resolve().parent
LANGUAGES = {"cpp": "C/C++", "java": "Java", "python": "Python"}
POLICIES = {"balanced": "Balanced", "full": "Full", "full_class_weighted": "Full + weights",
            "always_nonresidual": "Always NR", "always_residual": "Always R"}


def main():
    manifest = json.loads((HERE / "results/manifest.json").read_text())
    assert manifest["complete"]
    rows = []
    table = ["% Generated from the verified 2026-10-09 structural sampling control.",
             r"\begingroup", r"\color{blue}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
             r"Language & Policy & $n_{\mathrm{train}}$ & Acc. & BA & $F_1$ & $F_{1,b}$ & $R$ & Sp. \\", r"\midrule"]
    for index, (language, label) in enumerate(LANGUAGES.items()):
        result = manifest["languages"][language]
        first = True
        for record in result["results"]:
            raw, balanced = record["metrics"]["ordinary"], record["metrics"]["class_balanced"]
            row = {"language": language, "policy": record["policy"],
                   "training_n": record["training"]["n"] if record["training"] else 0,
                   "test_nr": result["manifest"]["test"]["nr"], "test_r": result["manifest"]["test"]["r"],
                   **{k: raw[k] for k in ("accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "average_precision")},
                   "class_balanced_f1": balanced["f1"]}
            rows.append(row)
            if record["policy"] == "always_residual":
                continue  # Its identical balanced baseline is specified in the prose.
            count = str(row["training_n"]) if record["training"] else "---"
            cells = [label if first else "", POLICIES[record["policy"]], count,
                     *[f"{row[k]:.3f}" for k in ("accuracy", "balanced_accuracy", "f1", "class_balanced_f1", "recall", "specificity")]]
            table.append(" & ".join(cells) + r" \\")
            first = False
        if index < len(LANGUAGES)-1:
            table.append(r"\midrule")
    table += [r"\bottomrule", r"\end{tabular}", r"\endgroup", ""]
    text = "\n".join(table)
    (HERE / "results/table.tex").write_text(text)
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (HERE / "results/summary.csv").write_text(csv_buffer.getvalue())
    target = experiment.ROOT / "overleaf/revisions/experiments_20261009"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("protocol.md", "reconstruct_cohort.py", "run_ablation.py", "test_ablation.py", "verify_results.py", "export_results.py", "README.md"):
        shutil.copy2(HERE / name, target / name)
    for name in ("manifest.json", "summary.csv", "table.tex"):
        shutil.copy2(HERE / "results" / name, target / name)
    shutil.copy2(HERE / "results/table.tex", experiment.ROOT / "overleaf/mainmatter/5/tables/review_imbalance.tex")
    print(text)


if __name__ == "__main__":
    main()
