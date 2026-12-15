#!/usr/bin/env python3
"""Reproduce taxonomy counts, tests, cluster sensitivity, and LaTeX tables.

The default input is the immutable balanced ledger frozen after mechanism
remediation.  Residuality is inherited and read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, norm
from scipy.stats.contingency import odds_ratio


MECHANISMS = (
    "algorithm_or_logic",
    "state_or_resource_management",
    "interface_or_contract",
    "checking_or_validation",
    "concurrency_or_ordering",
    "structure_or_capability",
)
LANGUAGES = ("cpp", "java", "python")
SIDES = ("residual", "non_residual")
Z95 = 1.959963984540054
SEED = 20260808
BOOTSTRAPS = 5_000
DISPLAY = {
    "cpp": "C/C++",
    "java": "Java",
    "python": "Python",
    "algorithm_or_logic": "Algorithm/logic",
    "state_or_resource_management": "State/resource",
    "interface_or_contract": "Interface/contract",
    "checking_or_validation": "Checking/validation",
    "concurrency_or_ordering": "Concurrency/ordering",
    "structure_or_capability": "Structure/capability",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def wilson(successes: int, trials: int) -> list[float]:
    if trials == 0:
        return [math.nan, math.nan]
    proportion = successes / trials
    denominator = 1 + Z95 * Z95 / trials
    centre = (proportion + Z95 * Z95 / (2 * trials)) / denominator
    radius = Z95 * math.sqrt(
        proportion * (1 - proportion) / trials + Z95 * Z95 / (4 * trials * trials)
    ) / denominator
    return [centre - radius, centre + radius]


def holm(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=values.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    m = len(ordered)
    for rank, key in enumerate(ordered):
        candidate = min(1.0, (m - rank) * values[key])
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted


def mechanism_counts(rows: list[dict]) -> dict:
    counts = Counter()
    auxiliary = Counter()
    for row in rows:
        label = row["fault_type"]["label"]
        key = (row["language"], row["residuality"])
        if label in MECHANISMS:
            counts[(*key, label)] += 1
            auxiliary[(*key, "typed")] += 1
        auxiliary[(*key, label)] += 1
        auxiliary[(*key, "labelled")] += 1
    return {"typed": counts, "all": auxiliary}


def mechanism_tests(rows: list[dict]) -> dict:
    raw: dict[str, float] = {}
    output: dict[str, dict] = {}
    for language in LANGUAGES:
        table = np.array([
            [sum(
                row["language"] == language
                and row["residuality"] == side
                and row["fault_type"]["label"] == mechanism
                for row in rows
            ) for mechanism in MECHANISMS]
            for side in SIDES
        ], dtype=int)
        chi2, p, dof, expected = chi2_contingency(table, correction=False)
        n = int(table.sum())
        raw[language] = float(p)
        output[language] = {
            "table": table.tolist(),
            "n_residual": int(table[0].sum()),
            "n_non_residual": int(table[1].sum()),
            "chi_square": float(chi2),
            "degrees_of_freedom": int(dof),
            "raw_p": float(p),
            "cramers_v": math.sqrt(float(chi2) / n),
            "minimum_expected_cell": float(expected.min()),
        }
    adjusted = holm(raw)
    for language in LANGUAGES:
        output[language]["holm_p"] = adjusted[language]
    return output


def mechanism_cluster_bootstrap(rows: list[dict], replicates: int, seed: int) -> dict:
    result: dict[str, dict] = {}
    for language_index, language in enumerate(LANGUAGES):
        relevant = [
            row for row in rows
            if row["language"] == language
            and row["residuality"] in SIDES
            and row["fault_type"]["label"] in MECHANISMS
        ]
        projects = sorted({row["project_group"] for row in relevant})
        project_index = {project: index for index, project in enumerate(projects)}
        matrix = np.zeros((len(projects), len(SIDES), len(MECHANISMS)), dtype=float)
        side_index = {value: index for index, value in enumerate(SIDES)}
        mechanism_index = {value: index for index, value in enumerate(MECHANISMS)}
        for row in relevant:
            matrix[
                project_index[row["project_group"]],
                side_index[row["residuality"]],
                mechanism_index[row["fault_type"]["label"]],
            ] += 1
        point_counts = matrix.sum(axis=0)
        point = point_counts[0] / point_counts[0].sum() - point_counts[1] / point_counts[1].sum()
        rng = np.random.default_rng(seed + language_index)
        draws = np.full((replicates, len(MECHANISMS)), np.nan)
        for index in range(replicates):
            chosen = rng.integers(0, len(projects), size=len(projects))
            totals = matrix[chosen].sum(axis=0)
            if totals[0].sum() and totals[1].sum():
                draws[index] = totals[0] / totals[0].sum() - totals[1] / totals[1].sum()
        result[language] = {
            "projects": len(projects),
            "replicates": replicates,
            "valid_replicates": int(np.sum(~np.isnan(draws[:, 0]))),
            "residual_minus_non_residual_share": {
                mechanism: {
                    "point": float(point[position]),
                    "project_cluster_percentile_95": [
                        float(value) for value in np.nanpercentile(draws[:, position], [2.5, 97.5])
                    ],
                }
                for position, mechanism in enumerate(MECHANISMS)
            },
        }
    return result


def conditional_or(a: int, b: int, c: int, d: int) -> dict:
    result = odds_ratio([[a, b], [c, d]], kind="conditional")
    interval = result.confidence_interval(confidence_level=0.95)
    return {
        "odds_ratio": float(result.statistic),
        "exact_95_interval": [float(interval.low), float(interval.high)],
    }


def security_cell(rows: list[dict], language: str | None = None) -> tuple[int, int, int, int]:
    selected = [row for row in rows if language is None or row["language"] == language]
    a = sum(row["residuality"] == "residual" and row["security"]["label"] == "security_relevant" for row in selected)
    b = sum(row["residuality"] == "residual" and row["security"]["label"] == "not_reported_as_security" for row in selected)
    c = sum(row["residuality"] == "non_residual" and row["security"]["label"] == "security_relevant" for row in selected)
    d = sum(row["residuality"] == "non_residual" and row["security"]["label"] == "not_reported_as_security" for row in selected)
    return a, b, c, d


def security_statistics(rows: list[dict]) -> dict:
    raw: dict[str, float] = {}
    output: dict[str, dict] = {}
    cells: list[tuple[int, int, int, int]] = []
    for language in LANGUAGES:
        a, b, c, d = security_cell(rows, language)
        cells.append((a, b, c, d))
        p = float(fisher_exact([[a, b], [c, d]], alternative="two-sided").pvalue)
        raw[language] = p
        output[language] = {
            "security_residual": a,
            "decided_residual": a + b,
            "residual_prevalence": a / (a + b),
            "residual_wilson_95": wilson(a, a + b),
            "security_non_residual": c,
            "decided_non_residual": c + d,
            "non_residual_prevalence": c / (c + d),
            "non_residual_wilson_95": wilson(c, c + d),
            **conditional_or(a, b, c, d),
            "fisher_exact_p": p,
        }
    adjusted = holm(raw)
    for language in LANGUAGES:
        output[language]["holm_p"] = adjusted[language]

    a, b, c, d = security_cell(rows)
    output["all"] = {
        "security_residual": a,
        "decided_residual": a + b,
        "residual_prevalence": a / (a + b),
        "residual_wilson_95": wilson(a, a + b),
        "security_non_residual": c,
        "decided_non_residual": c + d,
        "non_residual_prevalence": c / (c + d),
        "non_residual_wilson_95": wilson(c, c + d),
        **conditional_or(a, b, c, d),
    }

    r_sum = sum(a_i * d_i / (a_i + b_i + c_i + d_i) for a_i, b_i, c_i, d_i in cells)
    s_sum = sum(b_i * c_i / (a_i + b_i + c_i + d_i) for a_i, b_i, c_i, d_i in cells)
    theta = r_sum / s_sum
    v1 = sum(
        (a_i + d_i) * a_i * d_i / (a_i + b_i + c_i + d_i) ** 2
        for a_i, b_i, c_i, d_i in cells
    ) / (2 * r_sum * r_sum)
    v2 = sum(
        ((a_i + d_i) * b_i * c_i + (b_i + c_i) * a_i * d_i)
        / (a_i + b_i + c_i + d_i) ** 2
        for a_i, b_i, c_i, d_i in cells
    ) / (2 * r_sum * s_sum)
    v3 = sum(
        (b_i + c_i) * b_i * c_i / (a_i + b_i + c_i + d_i) ** 2
        for a_i, b_i, c_i, d_i in cells
    ) / (2 * s_sum * s_sum)
    standard_error = math.sqrt(v1 + v2 + v3)
    z_value = math.log(theta) / standard_error
    output["mantel_haenszel"] = {
        "common_odds_ratio": theta,
        "robins_breslow_greenland_95_interval": [
            math.exp(math.log(theta) - Z95 * standard_error),
            math.exp(math.log(theta) + Z95 * standard_error),
        ],
        "two_sided_p": 2 * float(norm.sf(abs(z_value))),
    }
    return output


def fmt_int(value: int) -> str:
    return f"{value:,}"


def fmt_p(value: float) -> str:
    if value < 0.001:
        return "$<.001$"
    return f"{value:.3f}".lstrip("0")


def coverage_tex(rows: list[dict], eligible_strata: dict[str, int], counts: dict) -> str:
    eligible = {}
    for key, value in eligible_strata.items():
        side, language = key.split(":")
        eligible[(language, side)] = value
    lines = [
        "% Frozen analysis subset. Unit: unique fixing commit.",
        "\\small", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lrrr rrr@{}}", "\\toprule",
        " & \\multicolumn{3}{c}{Residual} & \\multicolumn{3}{c}{Non-residual} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
        "Language & Eligible & Frozen & Typed & Eligible & Frozen & Typed \\\\",
        "\\midrule",
    ]
    totals = Counter()
    for language in LANGUAGES:
        values = []
        for side in SIDES:
            e = eligible[(language, side)]
            labelled = counts["all"][(language, side, "labelled")]
            typed = counts["all"][(language, side, "typed")]
            values.extend((e, labelled, typed))
            totals[(side, "eligible")] += e
            totals[(side, "labelled")] += labelled
            totals[(side, "typed")] += typed
        lines.append(
            f"{DISPLAY[language]} & {fmt_int(values[0])} & {fmt_int(values[1])} "
            f"({100*values[1]/values[0]:.1f}\\%) & {fmt_int(values[2])} & "
            f"{fmt_int(values[3])} & {fmt_int(values[4])} ({100*values[4]/values[3]:.1f}\\%) "
            f"& {fmt_int(values[5])} \\\\"
        )
    lines.extend([
        "\\midrule",
        f"Total & {fmt_int(totals[('residual','eligible')])} & "
        f"{fmt_int(totals[('residual','labelled')])} "
        f"({100*totals[('residual','labelled')]/totals[('residual','eligible')]:.1f}\\%) & "
        f"{fmt_int(totals[('residual','typed')])} & "
        f"{fmt_int(totals[('non_residual','eligible')])} & "
        f"{fmt_int(totals[('non_residual','labelled')])} "
        f"({100*totals[('non_residual','labelled')]/totals[('non_residual','eligible')]:.1f}\\%) & "
        f"{fmt_int(totals[('non_residual','typed')])} \\\\ ",
        "\\bottomrule", "\\end{tabular}", "\\normalsize", "",
    ])
    return "\n".join(lines)


def eligibility_for_manifest(manifest: dict, manifest_path: Path) -> dict[str, int]:
    direct = manifest["population"].get("eligible_strata")
    if direct is not None:
        return direct
    prepare_info = manifest.get("prepare_manifest")
    if prepare_info is None:
        prepare_info = manifest.get("inputs", {}).get("source_prepare_manifest")
    if not isinstance(prepare_info, dict):
        raise SystemExit("manifest has no eligible-strata provenance")
    prepare_path = Path(prepare_info["path"])
    if sha256(prepare_path) != prepare_info["sha256"]:
        raise SystemExit("prepare manifest hash mismatch")
    prepare = json.loads(prepare_path.read_text(encoding="utf-8"))
    source_info = prepare["inputs"]["source_manifest"]
    source_path = Path(source_info["path"])
    if sha256(source_path) != source_info["sha256"]:
        raise SystemExit("source population manifest hash mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    return source["population"]["eligible_strata"]


def distribution_tex(counts: dict) -> str:
    typed = counts["typed"]
    lines = [
        "% Each cell is residual count (column %) above non-residual count (column %).",
        "\\scriptsize", "\\setlength{\\tabcolsep}{4.5pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
        "Mechanism & C/C++ & Java & Python & All \\\\", "\\midrule",
    ]
    side_totals = {
        (language, side): sum(typed[(language, side, mechanism)] for mechanism in MECHANISMS)
        for language in LANGUAGES for side in SIDES
    }
    all_totals = {
        side: sum(side_totals[(language, side)] for language in LANGUAGES)
        for side in SIDES
    }
    for mechanism in MECHANISMS:
        cells = []
        for language in LANGUAGES:
            r = typed[(language, "residual", mechanism)]
            nr = typed[(language, "non_residual", mechanism)]
            cells.append(
                f"\\shortstack{{R: {fmt_int(r)} ({100*r/side_totals[(language,'residual')]:.1f})"
                f"\\\\NR: {fmt_int(nr)} ({100*nr/side_totals[(language,'non_residual')]:.1f})}}"
            )
        r_all = sum(typed[(language, "residual", mechanism)] for language in LANGUAGES)
        nr_all = sum(typed[(language, "non_residual", mechanism)] for language in LANGUAGES)
        cells.append(
            f"\\shortstack{{R: {fmt_int(r_all)} ({100*r_all/all_totals['residual']:.1f})"
            f"\\\\NR: {fmt_int(nr_all)} ({100*nr_all/all_totals['non_residual']:.1f})}}"
        )
        lines.append(DISPLAY[mechanism] + "\n & " + "\n & ".join(cells) + " \\\\")
    typed_cells = [
        f"\\shortstack{{R: {fmt_int(side_totals[(language,'residual')])}"
        f"\\\\NR: {fmt_int(side_totals[(language,'non_residual')])}}}"
        for language in LANGUAGES
    ]
    typed_cells.append(
        f"\\shortstack{{R: {fmt_int(all_totals['residual'])}\\\\NR: {fmt_int(all_totals['non_residual'])}}}"
    )
    lines.extend([
        "\\midrule", "Typed commits\n & " + "\n & ".join(typed_cells) + " \\\\",
        "\\bottomrule", "\\end{tabular}", "\\normalsize",
        "\\renewcommand{\\arraystretch}{1.0}", "",
    ])
    return "\n".join(lines)


def tests_tex(tests: dict) -> str:
    lines = [
        "% Full-routing labels; typed mechanisms only in the contingency table.",
        "\\small", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
        "Language & $\\chi^2(5)$ & Holm $p$ & Cram\\'{e}r's $V$ & $n_{R}/n_{NR}$ \\\\",
        "\\midrule",
    ]
    for language in LANGUAGES:
        value = tests[language]
        lines.append(
            f"{DISPLAY[language]} & {value['chi_square']:.2f} & {fmt_p(value['holm_p'])} & "
            f"{value['cramers_v']:.3f} & {fmt_int(value['n_residual'])} / "
            f"{fmt_int(value['n_non_residual'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\normalsize", ""])
    return "\n".join(lines)


def security_tex(stats: dict) -> str:
    lines = [
        "% Conditional maximum-likelihood odds ratios and exact confidence intervals.",
        "\\scriptsize", "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
        "Language & Residual $n/N$ (\\%) & Non-residual $n/N$ (\\%) & OR [95\\% CI] & Holm $p$ \\\\",
        "\\midrule",
    ]
    for key in (*LANGUAGES, "all"):
        value = stats[key]
        name = DISPLAY.get(key, "All")
        lo, hi = value["exact_95_interval"]
        p = fmt_p(value["holm_p"]) if key != "all" else "---"
        lines.append(
            f"{name} & {value['security_residual']} / {fmt_int(value['decided_residual'])} "
            f"({100*value['residual_prevalence']:.1f}) & "
            f"{value['security_non_residual']} / {fmt_int(value['decided_non_residual'])} "
            f"({100*value['non_residual_prevalence']:.1f}) & "
            f"{value['odds_ratio']:.2f} [{lo:.2f}, {hi:.2f}] & {p} \\\\"
        )
        if key == "python":
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\normalsize", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("remediation_iid400/remediated_manifest.json"))
    parser.add_argument("--out", type=Path,
                        default=Path("analysis/taxonomy_results.json"))
    parser.add_argument("--tables-dir", type=Path,
                        default=Path("analysis/tables"))
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    ledger_path = Path(manifest["ledger"]["path"])
    if sha256(ledger_path) != manifest["ledger"]["sha256"]:
        raise SystemExit("ledger hash mismatch")
    rows = read_jsonl(ledger_path)
    if len(rows) != manifest["population"]["n"]:
        raise SystemExit("ledger count mismatch")
    eligible_strata = eligibility_for_manifest(manifest, args.manifest)

    counts = mechanism_counts(rows)
    tests = mechanism_tests(rows)
    cluster = mechanism_cluster_bootstrap(rows, args.bootstrap_replicates, args.seed)
    security = security_statistics(rows)
    result = {
        "schema": "frozen-taxonomy-analysis-v1",
        "unit": "distinct fixing commit",
        "population_manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
        "ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path), "n": len(rows)},
        "unknown_residuality_excluded_from_contrasts": sum(row["residuality"] == "unknown" for row in rows),
        "mechanism": {
            "labels": list(MECHANISMS),
            "tests": tests,
            "project_cluster_bootstrap": cluster,
        },
        "security": security,
    }
    write_json(args.out, result)
    write_text(args.tables_dir / "annotation_coverage.tex", coverage_tex(rows, eligible_strata, counts))
    write_text(args.tables_dir / "fault_type_distribution.tex", distribution_tex(counts))
    write_text(args.tables_dir / "mechanism_tests.tex", tests_tex(tests))
    write_text(args.tables_dir / "security_results.tex", security_tex(security))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
