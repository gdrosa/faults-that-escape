#!/usr/bin/env python3
"""Build a read-only security/zero-day overlay for the residual-fault study.

The released pre-/post-release labels are inputs and are never rewritten.  This
analysis adds three independent evidence layers:

1. security-class enrichment across the immutable residual/prerelease sample;
2. explicit CVEs already present in the residual PyResBugs corpus; and
3. source-level zero-day provenance for the three vulnerable-function corpora;
4. frozen NVD affected-version evidence for the DESSERT CVEs.

Run from any directory:

    python3 security_subclass/analyze.py

``TESI_ROOT`` may point at another copy of the thesis workspace.  Outputs are
written next to this script unless ``--out-dir`` is supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


LANGUAGES = ("cpp", "java", "python")
SIDES = ("residual", "prerelease")
SECURITY_CLASS = "Security"
SEED = 20260807
BOOTSTRAP_REPLICATES = 20_000
CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)


def default_tesi_root() -> Path:
    # .../tesi/residual-taxonomy-labeling/security_subclass/analyze.py
    return Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def non_nan_percentile(values: np.ndarray, percentiles: list[float]) -> list[float]:
    # Infinite odds ratios are valid bootstrap outcomes when a resample has no
    # pre-release security case. Retain them; only failed/NaN draws are absent.
    values = values[~np.isnan(values)]
    return [float(x) for x in np.percentile(values, percentiles)]


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> list[float]:
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    centre = proportion + z * z / (2.0 * trials)
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials)
    )
    return [(centre - radius) / denominator, (centre + radius) / denominator]


def weighted_security_cells(df: pd.DataFrame) -> dict[str, tuple[float, float, float, float]]:
    """Return language -> (security_R, total_R, security_PRE, total_PRE)."""
    cells: dict[str, tuple[float, float, float, float]] = {}
    for language in LANGUAGES:
        q = df[df["language"] == language]
        values: list[float] = []
        for side in SIDES:
            s = q[q["side"] == side]
            total = float(s["analysis_weight"].sum())
            security = float(s.loc[s["final_class"] == SECURITY_CLASS, "analysis_weight"].sum())
            values.extend((security, total))
        cells[language] = (values[0], values[1], values[2], values[3])
    return cells


def aggregate_security_statistics(
    cells: dict[str, tuple[float, float, float, float]],
) -> tuple[float, float, float]:
    """Equal-language RD, population-weighted RD, and stratified MH odds ratio."""
    language_differences: list[float] = []
    mh_numerator: list[float] = []
    mh_denominator: list[float] = []
    security_r = total_r = security_pre = total_pre = 0.0

    for language in LANGUAGES:
        a, n_r, c, n_pre = cells[language]
        b = n_r - a
        d = n_pre - c
        n = n_r + n_pre
        language_differences.append(a / n_r - c / n_pre)
        mh_numerator.append(a * d / n)
        mh_denominator.append(b * c / n)
        security_r += a
        total_r += n_r
        security_pre += c
        total_pre += n_pre

    equal_language_rd = float(np.mean(language_differences))
    population_rd = security_r / total_r - security_pre / total_pre
    denominator = sum(mh_denominator)
    mh_or = sum(mh_numerator) / denominator if denominator > 0 else math.inf
    return equal_language_rd, population_rd, mh_or


def project_matrices(df: pd.DataFrame) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Keep both lifecycle sides in one project cluster per language."""
    output: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for language in LANGUAGES:
        q = df[df["language"] == language]
        projects = sorted(q["project"].unique())
        project_index = {project: index for index, project in enumerate(projects)}
        matrices = {
            side: {
                "security": np.zeros(len(projects), dtype=float),
                "total": np.zeros(len(projects), dtype=float),
            }
            for side in SIDES
        }
        for row in q.itertuples(index=False):
            index = project_index[row.project]
            weight = float(row.analysis_weight)
            matrices[row.side]["total"][index] += weight
            if row.final_class == SECURITY_CLASS:
                matrices[row.side]["security"][index] += weight
        output[language] = matrices
    return output


def bootstrap_security(
    df: pd.DataFrame,
    replicates: int,
    seed: int,
) -> dict:
    """Paired project-cluster bootstrap, preserving both sides per project."""
    matrices = project_matrices(df)
    rng = np.random.default_rng(seed)
    draws = np.full((replicates, 3), np.nan, dtype=float)

    for replicate in range(replicates):
        cells: dict[str, tuple[float, float, float, float]] = {}
        for language in LANGUAGES:
            matrix = matrices[language]
            n_projects = len(matrix["residual"]["total"])
            indices = rng.integers(0, n_projects, size=n_projects)
            cells[language] = (
                float(matrix["residual"]["security"][indices].sum()),
                float(matrix["residual"]["total"][indices].sum()),
                float(matrix["prerelease"]["security"][indices].sum()),
                float(matrix["prerelease"]["total"][indices].sum()),
            )
        draws[replicate] = aggregate_security_statistics(cells)

    names = (
        "equal_language_risk_difference",
        "population_weighted_risk_difference",
        "mantel_haenszel_odds_ratio",
    )
    result: dict[str, dict] = {}
    points = aggregate_security_statistics(weighted_security_cells(df))
    for index, name in enumerate(names):
        values = draws[:, index]
        valid = values[~np.isnan(values)]
        result[name] = {
            "point": float(points[index]),
            "ci95_project_cluster_percentile": non_nan_percentile(values, [2.5, 97.5]),
            "ci90_project_cluster_percentile": non_nan_percentile(values, [5.0, 95.0]),
            "valid_replicates": int(len(valid)),
            "infinite_replicates": int(np.count_nonzero(np.isinf(valid))),
        }
    return result


def per_language_security(df: pd.DataFrame, class_summary: dict) -> dict:
    cells = weighted_security_cells(df)
    result: dict[str, dict] = {}
    for language, (security_r, total_r, security_pre, total_pre) in cells.items():
        stored = class_summary["pre_post_contrast"][language]["prevalence_diff"][SECURITY_CLASS]
        result[language] = {
            "weighted_security_residual": security_r,
            "weighted_total_residual": total_r,
            "weighted_security_prerelease": security_pre,
            "weighted_total_prerelease": total_pre,
            "residual_prevalence": security_r / total_r,
            "prerelease_prevalence": security_pre / total_pre,
            "risk_difference": security_r / total_r - security_pre / total_pre,
            "stored_project_cluster_ci90_risk_difference": [x / 100.0 for x in stored["ci90"]],
            "raw_security_residual": int(
                ((df["language"] == language)
                 & (df["side"] == "residual")
                 & (df["final_class"] == SECURITY_CLASS)).sum()
            ),
            "raw_security_prerelease": int(
                ((df["language"] == language)
                 & (df["side"] == "prerelease")
                 & (df["final_class"] == SECURITY_CLASS)).sum()
            ),
        }
    return result


def normalize_cves(value: object) -> list[str]:
    return sorted({match.upper() for match in CVE_RE.findall(str(value))})


def pyresbugs_cve_census(path: Path) -> dict:
    df = pd.read_excel(path)
    rows = df[df["CVE-ID"].map(lambda value: bool(normalize_cves(value)))].copy()
    cves: set[str] = set()
    for value in rows["CVE-ID"]:
        cves.update(normalize_cves(value))
    security_rows = df[df["Bug_Type"].astype(str).str.casefold() == "security"]
    return {
        "source": str(path),
        "explicit_cve_rows": int(len(rows)),
        "explicit_cve_fixing_commits": int(rows["Commit_sha"].astype(str).nunique()),
        "explicit_unique_cves": int(len(cves)),
        "explicit_cve_projects": int(rows["Project"].astype(str).nunique()),
        "source_security_fixing_commits": int(security_rows["Commit_sha"].astype(str).nunique()),
        "interpretation": (
            "These are source-explicit CVEs inside an existing residual corpus; "
            "no zero-day status is inferred from CVE assignment."
        ),
    }


def aggregate_cve_overlay(tesi_root: Path, nvd_lifecycle_path: Path) -> pd.DataFrame:
    dataset_root = tesi_root / "material/datasets/zeroday"
    nvd_lifecycle = pd.read_csv(nvd_lifecycle_path).set_index("cve_id")
    specifications = {
        "cpp": {
            "path": dataset_root / "cpp/zeroday_cpp.csv",
            "source": "DESSERT curated ex-zero-day",
            "project": "project",
            "commit": "commit_sha",
            "zero_day_status": "source_asserted_ex_zero_day",
            "residuality_overlay": "release_boundary_unverified",
            "evidence_grade": "curated_historical_zero_day_source",
        },
        "java": {
            "path": dataset_root / "java/zeroday_java.csv",
            "source": "MegaVul Java CVE",
            "project": "repo_name",
            "commit": "commit_hash",
            "zero_day_status": "unverified_general_cve",
            "residuality_overlay": "not_inferred",
            "evidence_grade": "before_fix_cve_function",
        },
        "python": {
            "path": dataset_root / "python/zeroday_python.csv",
            "source": "CVEfixes Python CVE",
            "project": "repo_url",
            "commit": None,
            "zero_day_status": "unverified_general_cve",
            "residuality_overlay": "not_inferred",
            "evidence_grade": "before_fix_cve_function",
        },
    }

    rows: list[dict] = []
    for language, specification in specifications.items():
        df = pd.read_csv(specification["path"], low_memory=False)
        for cve_id, group in df.groupby("cve_id", sort=True):
            normalized_cve = str(cve_id).upper()
            projects = group[specification["project"]].dropna().astype(str).nunique()
            commit_column = specification["commit"]
            commits = (
                group[commit_column].dropna().astype(str).nunique()
                if commit_column is not None
                else None
            )
            residuality_overlay = specification["residuality_overlay"]
            evidence_grade = specification["evidence_grade"]
            lifecycle_evidence_source = ""
            if language == "cpp":
                if normalized_cve not in nvd_lifecycle.index:
                    raise SystemExit(f"missing NVD lifecycle evidence for {normalized_cve}")
                lifecycle = nvd_lifecycle.loc[normalized_cve]
                residuality_overlay = lifecycle["residuality_overlay"]
                lifecycle_evidence_source = "NVD JSON 2.0 vulnerable CPE applicability"
                evidence_grade = (
                    "dessert_zero_day_plus_nvd_affected_version"
                    if residuality_overlay == "release_affected_zero_day"
                    else "dessert_zero_day_plus_nvd_product_only"
                )
            rows.append({
                "language": language,
                "cve_id": normalized_cve,
                "source": specification["source"],
                "vulnerable_function_rows": int(len(group)),
                "projects": int(projects),
                "fixing_commits": int(commits) if commits is not None else "",
                "security_status": "explicit_cve",
                "zero_day_status": specification["zero_day_status"],
                "residuality_overlay": residuality_overlay,
                "evidence_grade": evidence_grade,
                "lifecycle_evidence_source": lifecycle_evidence_source,
            })
    return pd.DataFrame(rows).sort_values(["language", "cve_id"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesi-root", type=Path, default=default_tesi_root())
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    tesi_root = args.tesi_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    class_dir = tesi_root / "material/labels/classes/data"
    input_paths = {
        "class_labels": class_dir / "class_final_labels.csv",
        "class_summary": class_dir / "class_summary.json",
        "pyresbugs": tesi_root / "material/source_archives/PyResBugs.xlsx",
        "cpp_cves": tesi_root / "material/datasets/zeroday/cpp/zeroday_cpp.csv",
        "java_cves": tesi_root / "material/datasets/zeroday/java/zeroday_java.csv",
        "python_cves": tesi_root / "material/datasets/zeroday/python/zeroday_python.csv",
        "zero_day_odc": tesi_root / "material/labels/odc/data/zeroday_odc_summary.json",
        "equivalence": tesi_root / "material/labels/odc/data/equivalence_rebuild_status.json",
        "nvd_lifecycle_overlay": Path(__file__).resolve().parent / "nvd_lifecycle_overlay.csv",
        "nvd_lifecycle_snapshot": Path(__file__).resolve().parent / "nvd_lifecycle_snapshot.json",
    }
    missing = [str(path) for path in input_paths.values() if not path.is_file()]
    if missing:
        raise SystemExit("missing required frozen input(s): " + ", ".join(missing))

    class_labels = pd.read_csv(input_paths["class_labels"])
    class_summary = json.loads(input_paths["class_summary"].read_text())
    odc_summary = json.loads(
        input_paths["zero_day_odc"].read_text()
    )
    equivalence = json.loads(
        input_paths["equivalence"].read_text()
    )
    nvd_lifecycle_snapshot = json.loads(
        input_paths["nvd_lifecycle_snapshot"].read_text()
    )

    observed_cells = class_labels.groupby(["language", "side"]).size().to_dict()
    expected_cells = {(language, side): 360 for language in LANGUAGES for side in SIDES}
    if observed_cells != expected_cells:
        raise SystemExit(f"unexpected immutable class-label cells: {observed_cells!r}")

    overlay = aggregate_cve_overlay(tesi_root, input_paths["nvd_lifecycle_overlay"])
    overlay.to_csv(out_dir / "cve_provenance_overlay.csv", index=False)

    source_asserted = overlay[overlay["zero_day_status"] == "source_asserted_ex_zero_day"]
    n_source_asserted = int(len(source_asserted))
    n_release_affected_zero_day = int(
        (source_asserted["residuality_overlay"] == "release_affected_zero_day").sum()
    )
    expected_overlay = {"cpp": 68, "java": 771, "python": 170}
    observed_overlay = {
        language: int((overlay["language"] == language).sum()) for language in LANGUAGES
    }
    if observed_overlay != expected_overlay:
        raise SystemExit(f"unexpected frozen CVE overlay counts: {observed_overlay!r}")
    security_audit = class_summary["audited_agreement"]["per_class"][SECURITY_CLASS]
    security_audit = {
        **security_audit,
        "wilson_95": wilson_interval(
            int(security_audit["agree"]), int(security_audit["audited_n"])
        ),
    }

    analysis = {
        "schema": "security-subclass-analysis-v3",
        "generated_by": "security_subclass/analyze.py",
        "seed": args.seed,
        "bootstrap_replicates": args.bootstrap_replicates,
        "input_sha256": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in input_paths.items()
        },
        "lifecycle_label_invariant": {
            "labels_modified": False,
            "statement": (
                "Existing residual/prerelease labels are immutable inputs. "
                "The CVE file is an independent provenance overlay."
            ),
        },
        "security_enrichment": {
            "unit": "fixing commit",
            "sample_records": int(len(class_labels)),
            "method": (
                "Inverse-probability weighted prevalence; both lifecycle sides retained "
                f"within each project; {args.bootstrap_replicates:,} paired project-cluster "
                "bootstrap replicates; "
                "language-standardized risk difference and Mantel-Haenszel common odds ratio."
            ),
            "per_language": per_language_security(class_labels, class_summary),
            "pooled_sensitivity": bootstrap_security(
                class_labels, args.bootstrap_replicates, args.seed
            ),
            "security_audit_agreement": security_audit,
            "label_validity_caveat": class_summary["caveats"][0],
        },
        "residual_cve_census": pyresbugs_cve_census(
            input_paths["pyresbugs"]
        ),
        "cve_overlay": {
            "rows": int(len(overlay)),
            "by_language": observed_overlay,
            "source_asserted_ex_zero_day_cves": n_source_asserted,
            "general_cves_with_unverified_zero_day_status": int(
                (overlay["zero_day_status"] == "unverified_general_cve").sum()
            ),
            "release_affected_zero_day_cves": n_release_affected_zero_day,
            "version_level_unverified_source_asserted_zero_day_cves": (
                n_source_asserted - n_release_affected_zero_day
            ),
            "nvd_version_evidence_coverage": nvd_lifecycle_snapshot[
                "version_evidence_coverage"
            ],
            "classification_rule": nvd_lifecycle_snapshot["classification_rule"],
            "release_boundary_caveat": (
                "DESSERT supplies historical zero-day provenance. NVD vulnerable-CPE "
                "applicability supplies concrete affected versions or version ranges "
                "for 65 of 68 CVEs; those 65 are classified only in this external "
                "overlay as release-affected zero-days. The remaining three have "
                "product-level CPEs without version evidence and remain unverified."
            ),
        },
        "zero_day_mechanism_overlay": {
            "cves": odc_summary["cves"],
            "families_observed": len(odc_summary["families"]),
            "family_counts": odc_summary["families"],
            "interpretation": odc_summary["interpretation"],
        },
        "cve_vs_nonsecurity_residual_process": {
            "fault_counts": {"cve_proxy": 162, "nonsecurity_residual": 314},
            "pooled_cliffs_delta": {
                metric: values["delta"]
                for metric, values in equivalence["results"]["pooled"].items()
            },
            "joint_equivalent": equivalence["joint_equivalent"],
            "strict_zero_day_verified_in_this_process_subset": equivalence[
                "construct_validity"
            ]["strict_zero_day_verified"],
            "interpretation": (
                "Negligible pooled point effects corroborate compatibility with the "
                "residual population, but the failed joint equivalence test is not "
                "evidence of statistical identity or set membership."
            ),
        },
        "supported_claim": (
            "Within residual faults, security relevance defines the cross-cutting "
            "subclass S_R = R intersection S. The frozen external overlay identifies "
            "65 DESSERT source-asserted zero-days with explicit NVD affected-version "
            "evidence; all 65 are release-affected members of S_R. Zero-day status is "
            "not a defect mechanism."
        ),
        "unsupported_claim": (
            "The data do not establish that all CVEs, the three version-unverified "
            "DESSERT cases, or the general Java and Python vulnerability cases crossed "
            "the thesis release boundary; nor do they imply statistical equivalence "
            "between zero-days and the full residual-fault population."
        ),
    }

    (out_dir / "security_subclass_results.json").write_text(
        json.dumps(analysis, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(analysis, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
