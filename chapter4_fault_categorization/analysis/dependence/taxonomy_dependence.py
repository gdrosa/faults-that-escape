#!/usr/bin/env python3
"""Joint project bootstrap with simultaneous category intervals."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEDGER = ROOT / "residual-taxonomy-labeling/consensus_remediation/frozen_remediated_ledger.jsonl"
LANGUAGES = ("cpp", "java", "python")
SIDES = ("residual", "non_residual")
LABELS = ("algorithm_or_logic", "state_or_resource_management", "interface_or_contract",
          "checking_or_validation", "concurrency_or_ordering", "structure_or_capability")
EXPECTED = np.array([[[90,70,97,57,21,6],[119,176,136,77,47,8]],
                     [[131,109,139,64,53,18],[79,105,148,72,73,10]],
                     [[378,139,197,111,0,68],[163,72,189,140,18,12]]])


def composition(cells):
    totals = cells.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        proportions = cells / totals[..., None]
    return proportions[..., 0, :] - proportions[..., 1, :]


def simultaneous(point, draws):
    good = np.isfinite(draws).all(axis=(1,2))
    values = draws[good]
    if len(values) < .99 * len(draws):
        raise ValueError("too many degenerate cluster samples")
    standard_error = values.std(axis=0, ddof=1)
    active = standard_error > 1e-12
    standardized = np.zeros_like(values)
    standardized[:, active] = np.abs(values[:, active] - point[active]) / standard_error[active]
    critical = float(np.quantile(standardized.max(axis=(1,2)), .95))
    return {"point": point.tolist(), "standard_error": standard_error.tolist(),
            "lower": np.maximum(-1, point-critical*standard_error).tolist(),
            "upper": np.minimum(1, point+critical*standard_error).tolist(),
            "critical": critical, "valid_draws": int(good.sum()), "degenerate_draws": int((~good).sum()),
            "family_size": int(active.sum()), "nominal_family_size": 18}


def main():
    rows = [json.loads(line) for line in LEDGER.read_text().splitlines() if line]
    assert len(rows) == 5568
    typed = [r for r in rows if r["fault_type"]["label"] in LABELS]
    projects = sorted({r["project_group"] for r in typed})
    project_index = {p: i for i,p in enumerate(projects)}
    cells = np.zeros((len(projects),3,2,6))
    for row in typed:
        cells[project_index[row["project_group"]], LANGUAGES.index(row["language"]),
              SIDES.index(row["residuality"]), LABELS.index(row["fault_type"]["label"])] += 1
    assert np.array_equal(cells.sum(axis=0), EXPECTED)
    paired = (cells.sum(axis=-1) > 0).all(axis=-1)
    pairs_per_language = paired.sum(axis=0)
    if np.any(pairs_per_language < 5):
        raise ValueError(f"insufficient mixed typed projects: {pairs_per_language}")
    within = composition(cells)
    within[~paired] = 0
    equal_point = within.sum(axis=0) / pairs_per_language[:,None]
    point = composition(cells.sum(axis=0))
    rng = np.random.default_rng(20261002)
    commit_draws, equal_draws = [], []
    for batch in range(10):
        weights = rng.multinomial(len(projects), np.full(len(projects), 1/len(projects)), size=1000)
        sampled = (weights @ cells.reshape(len(projects),-1)).reshape(-1,3,2,6)
        commit_draws.append(composition(sampled))
        denominators = weights @ paired.astype(float)
        numerators = (weights @ within.reshape(len(projects),-1)).reshape(-1,3,6)
        with np.errstate(divide="ignore", invalid="ignore"):
            equal_draws.append(numerators / denominators[:,:,None])
    commit_draws, equal_draws = np.concatenate(commit_draws), np.concatenate(equal_draws)
    result = {"ledger_sha256": hashlib.sha256(LEDGER.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "seed": 20261002, "replicates": 10000, "languages": LANGUAGES, "categories": LABELS,
              "total_typed_projects": len(projects), "paired_projects": pairs_per_language.tolist(),
              "typed_counts": EXPECTED.tolist(), "scope": "assigned typed commits, not verified lifecycle labels",
              "commit_weighted": simultaneous(point, commit_draws),
              "equal_paired_project": simultaneous(equal_point, equal_draws),
              "project_ids": projects,
              "projects_per_language": (cells.sum(axis=(2,3)) > 0).sum(axis=0).tolist(),
              "cross_language_projects": int(((cells.sum(axis=(2,3)) > 0).sum(axis=1)>1).sum())}
    out = HERE / "taxonomy"
    out.mkdir(exist_ok=False)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(out / "bootstrap.npz", commit=commit_draws, equal_project=equal_draws)
    for j,language in enumerate(LANGUAGES):
        print(language, "paired projects", pairs_per_language[j])
        for name in ("commit_weighted", "equal_paired_project"):
            r=result[name]
            print(name, "algorithm",r["point"][j][0],"simultaneous CI",r["lower"][j][0],r["upper"][j][0])
    print("critical values",result["commit_weighted"]["critical"],result["equal_paired_project"]["critical"])


if __name__ == "__main__":
    main()
