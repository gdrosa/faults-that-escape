#!/usr/bin/env python3
"""Freeze the declared campaign subset, draw a random sample, and score accuracy.

This is the validation design used by the thesis:

1. finish and mechanically validate the declared analysis subset;
2. freeze one canonical ledger, including PyResBugs ODC-derived mechanisms;
3. draw 400 records uniformly at random from that frozen population;
4. obtain two independent, campaign-blind reviews and adjudicate every
   label disagreement;
5. compare the already-frozen campaign labels with the adjudicated reference
   and report two-sided 95% Wilson intervals.

No calibration/test split is part of this design.  In particular, ``sample``
refuses to run until the declared subset is complete, frozen, and hashed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agent_batch import codebook_vocab, validate_result
from build_prompts import build_system, build_user, facets_for, iter_classifiable


Z95 = 1.959963984540054
DEFAULT_SEED = 2026080801
DEFAULT_N = 400
FACETS = ("fault_type", "security")
CONFIDENCE = {"high", "medium", "low"}
SOURCES = {
    "commit_message", "issue", "pull_request", "description", "advisory",
    "source_dataset",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def unique_map(rows: list[dict], path: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for line_number, row in enumerate(rows, 1):
        record_id = row.get("record_id") if isinstance(row, dict) else None
        if not isinstance(record_id, str):
            raise SystemExit(f"{path}:{line_number}: missing string record_id")
        if record_id in result:
            raise SystemExit(f"{path}:{line_number}: duplicate record_id {record_id}")
        result[record_id] = row
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def tree_digest(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def normalized_project(rec: dict) -> str:
    project = str(rec.get("project") or "unknown").lower().removesuffix(".git")
    return project.split("/")[-1]


def prompt_fingerprint(prompt: dict) -> str:
    value = {"facets": prompt["facets"], "messages": prompt["messages"]}
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def strip_request_line(user: str) -> str:
    return re.sub(
        r"\nClassify this record now \([^\n]*\)\. Return only the JSON object\.\s*$",
        "",
        user,
    ).rstrip()


def acronym_line(counts: Counter[str]) -> str:
    rendered = ", ".join(f"{name}={counts[name]}" for name in sorted(counts))
    return "PyResBugs Fault_Acronym counts for this fixing commit: " + rendered


def reviewer_user(base_user: str, counts: Counter[str] | None,
                  security_route: str) -> str:
    text = strip_request_line(base_user)
    if counts:
        text += "\n\n## source_dataset\n" + acronym_line(counts)
        text += (
            "\nDerive fault_type by mapping each acronym through "
            "codebook.prior_taxonomy and taking the strict majority; a tie is unknown."
        )
    if security_route == "no_substantive_report":
        text += (
            "\n\n## evidence_gate\nNo substantive natural-language report passed "
            "the frozen evidence gate; security is therefore unknown."
        )
    return text + (
        "\n\nClassify this record now (fault_type, security). "
        "Return only the JSON object."
    )


def campaign_labels(labels_dir: Path, prompts: dict[str, dict]) -> tuple[dict[str, dict], list[Path]]:
    paths = sorted(path for path in labels_dir.glob("b*.jsonl") if path.is_file())
    if not paths:
        raise SystemExit(f"no published b*.jsonl files under {labels_dir}")
    labels: dict[str, dict] = {}
    errors: list[str] = []
    vocab = codebook_vocab()
    for path in paths:
        for line_number, line in enumerate(path.open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc.msg}")
                continue
            record_id = row.get("record_id") if isinstance(row, dict) else None
            if not isinstance(record_id, str):
                errors.append(f"{path}:{line_number}: missing string record_id")
                continue
            if record_id in labels:
                errors.append(f"{path}:{line_number}: duplicate record_id {record_id}")
                continue
            prompt = prompts.get(record_id)
            if prompt is None:
                errors.append(f"{path}:{line_number}: record absent from frozen prompts")
                continue
            record = {
                "record_id": record_id,
                "user": prompt["messages"][1]["content"],
            }
            errors.extend(validate_result(
                row, record, tuple(prompt["facets"]), vocab,
                f"{path}:{line_number}/{record_id}",
            ))
            labels[record_id] = row
    if errors:
        raise SystemExit(
            f"published campaign is invalid ({len(errors)} violations):\n"
            + "\n".join(errors[:50])
        )
    return labels, paths


def source_dataset_entry(label: str, counts: Counter[str]) -> dict:
    return {
        "label": label,
        "confidence": "high",
        "evidence_quote": None if label == "unknown" else acronym_line(counts),
        "evidence_source": None if label == "unknown" else "source_dataset",
        "rationale": "PyResBugs acronym counts were mapped through the frozen ODC crosswalk and reduced by strict majority.",
    }


def gated_security_unknown() -> dict:
    return {
        "label": "unknown",
        "confidence": "high",
        "evidence_quote": None,
        "evidence_source": None,
        "rationale": "No substantive natural-language report passed the frozen evidence gate.",
        "cve_ids": [],
    }


def strata(rows: list[dict]) -> dict[str, int]:
    counts = Counter(
        f"{row['residuality']}:{row['language']}" for row in rows
    )
    return dict(sorted(counts.items()))


def label_distribution(rows: list[dict], facet: str) -> dict[str, int]:
    return dict(sorted(Counter(row[facet]["label"] for row in rows).items()))


def cmd_freeze(args: argparse.Namespace) -> None:
    prompt_rows = read_jsonl(args.prompts)
    prompts = unique_map(prompt_rows, args.prompts)
    labels, label_paths = campaign_labels(args.labels_dir, prompts)
    prompt_ids, label_ids = set(prompts), set(labels)
    missing, extra = prompt_ids - label_ids, label_ids - prompt_ids
    if extra or (args.scope == "full" and missing):
        raise SystemExit(
            "refusing to freeze an incomplete campaign: "
            f"prompts={len(prompt_ids)}, published={len(label_ids)}, "
            f"missing={len(missing)}, extra={len(extra)}; "
            f"first missing={sorted(missing)[:5]}"
        )

    # The PyResBugs source column is per fixed method.  Preserve all acronym
    # multiplicities so the commit-level strict-majority mapping is auditable.
    acronym_counts: dict[tuple[str, str], Counter[str]] = {}
    with args.evidence.open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            if not rec.get("fault_type_prior"):
                continue
            key = (str(rec.get("project") or ""),
                   str(rec.get("fixing_commit") or rec["record_id"]))
            acronym_counts.setdefault(key, Counter())[str(rec.get("odc_acronym") or "unknown")] += 1

    ledger: list[dict] = []
    direct_without_prompt = 0
    skipped_pending = 0
    eligible_strata: Counter[tuple[str, str]] = Counter()
    for rec, evidence in iter_classifiable(
        str(args.evidence), require="report", unit="commit"
    ):
        record_id = rec["record_id"]
        key = (str(rec.get("project") or ""),
               str(rec.get("fixing_commit") or record_id))
        requested_facets = facets_for(evidence)
        cell = (str(rec["language"]), str(rec.get("residuality") or "unknown"))
        eligible_strata[cell] += 1
        prompt = prompts.get(record_id)
        if requested_facets and prompt is None:
            raise SystemExit(f"{record_id}: classifiable request absent from prompts")
        if not requested_facets and prompt is not None:
            raise SystemExit(f"{record_id}: direct record unexpectedly has a prompt")
        if requested_facets and record_id not in labels:
            skipped_pending += 1
            continue

        prior = str(evidence.get("fault_type_prior") or "")
        counts = acronym_counts.get(key)
        if prior:
            if not counts:
                raise SystemExit(f"{record_id}: ODC prior has no acronym counts")
            fault_type = source_dataset_entry(prior, counts)
            mechanism_route = "pyresbugs_odc_crosswalk"
        else:
            fault_type = labels[record_id]["fault_type"]
            mechanism_route = "independent_text_classification"

        if requested_facets:
            security = labels[record_id]["security"]
            security_route = "independent_text_classification"
            base_user = prompt["messages"][1]["content"]
            fingerprint = prompt_fingerprint(prompt)
        else:
            direct_without_prompt += 1
            security = gated_security_unknown()
            security_route = "no_substantive_report"
            base_user = build_user(rec, evidence)
            fingerprint = None

        ledger.append({
            "record_id": record_id,
            "language": rec["language"],
            "residuality": rec.get("residuality") or "unknown",
            "project_group": normalized_project(rec),
            "mechanism_route": mechanism_route,
            "security_route": security_route,
            "source_acronym_counts": dict(sorted(counts.items())) if counts else None,
            "prompt_sha256": fingerprint,
            "review_user": reviewer_user(base_user, counts, security_route),
            "fault_type": fault_type,
            "security": security,
        })

    expected_ledger = (
        len(prompt_rows) + direct_without_prompt
        if args.scope == "full" else len(labels) + direct_without_prompt
    )
    if len(ledger) != expected_ledger:
        raise SystemExit("population accounting failed while assembling the ledger")
    if len({row["record_id"] for row in ledger}) != len(ledger):
        raise SystemExit("duplicate representative record_id in assembled ledger")

    # The declared subset requires at least 1,000 complete records in each
    # language/lifecycle cell.  If the eligible source frame itself is smaller,
    # all available records are required (C/C++ residual has 568).
    ledger_cells = Counter((row["language"], row["residuality"]) for row in ledger)
    target_cells = [
        (language, side)
        for language in ("cpp", "java", "python")
        for side in ("residual", "non_residual")
    ]
    if args.scope == "minimum-cell-subset":
        failures = []
        for cell in target_cells:
            available = eligible_strata[cell]
            required = min(args.minimum_per_cell, available)
            if ledger_cells[cell] < required:
                failures.append(
                    f"{cell[0]}:{cell[1]}={ledger_cells[cell]} < {required} "
                    f"(eligible={available})"
                )
        if failures:
            raise SystemExit(
                "declared minimum-cell subset is incomplete: " + "; ".join(failures)
            )

    ledger.sort(key=lambda row: row["record_id"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out_dir / "frozen_campaign_ledger.jsonl"
    manifest_path = args.out_dir / "population_manifest.json"
    atomic_jsonl(ledger_path, ledger)
    manifest = {
        "schema": "complete-campaign-freeze-v1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "unit_of_analysis": "one distinct fixing commit",
        "freeze_scope": args.scope,
        "eligibility": "natural-language report passed the frozen evidence gate, or PyResBugs supplied a source fault class",
        "analysis_subset_complete": True,
        "full_eligible_campaign_complete": len(missing) == 0,
        "campaign_labels_frozen_before_sampling": True,
        "inputs": {
            "evidence": {"path": str(args.evidence), "sha256": sha256(args.evidence)},
            "prompts": {"path": str(args.prompts), "sha256": sha256(args.prompts), "n": len(prompt_rows)},
            "codebook": {"path": str(args.codebook), "sha256": sha256(args.codebook)},
            "published_label_tree": {
                "path": str(args.labels_dir),
                "sha256": tree_digest(label_paths, args.labels_dir),
                "files": len(label_paths),
                "records": len(labels),
            },
        },
        "population": {
            "n": len(ledger),
            "definition": (
                "all mechanically valid published prompt labels at the scope freeze, "
                "plus every direct no-report PyResBugs ODC record"
                if args.scope == "minimum-cell-subset"
                else "all evidence-eligible fixing commits"
            ),
            "selection_independent_of_label_outcome": True,
            "source_eligible_n": sum(eligible_strata.values()),
            "prompt_frame_n": len(prompt_rows),
            "prompt_classified": len(labels),
            "prompt_pending_excluded": skipped_pending,
            "direct_odc_without_prompt": direct_without_prompt,
            "minimum_per_language_lifecycle_cell": (
                args.minimum_per_cell if args.scope == "minimum-cell-subset" else None
            ),
            "cell_exception_rule": (
                "when fewer than the requested minimum are eligible, include all eligible records"
                if args.scope == "minimum-cell-subset" else None
            ),
            "eligible_strata": {
                f"{side}:{language}": count
                for (language, side), count in sorted(eligible_strata.items())
            },
            "mechanism_routes": dict(sorted(Counter(row["mechanism_route"] for row in ledger).items())),
            "security_routes": dict(sorted(Counter(row["security_route"] for row in ledger).items())),
            "strata": strata(ledger),
            "fault_type_distribution": label_distribution(ledger, "fault_type"),
            "security_distribution": label_distribution(ledger, "security"),
        },
        "ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)},
    }
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def reviewer_system(codebook: dict) -> str:
    base = build_system(codebook, list(FACETS))
    route = """

=== FROZEN VALIDATION ROUTES ===
You are independently simulating a qualified human reviewer with software-testing
and software-security expertise. You are blind to the frozen campaign labels and
to the other reviewer. Do not read campaign label files.

For records containing a source_dataset section, derive fault_type solely by
mapping every PyResBugs Fault_Acronym through codebook.prior_taxonomy, then take
the strict majority over the displayed counts; a tie is unknown. The source
dataset is the methodology's mechanism evidence for those records.

For other records, apply the ordinary text-derived fault_type procedure. For
security, use only the natural-language report/advisory. If the evidence_gate
section says that no substantive report passed, security is unknown.

Return both facets for every record. A source-dataset mechanism may use
evidence_source=source_dataset and quote the displayed Fault_Acronym-count line.
Never use source_dataset to infer security.
"""
    return base + route


def load_frozen(args: argparse.Namespace) -> tuple[list[dict], dict, Path]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not manifest.get("analysis_subset_complete"):
        raise SystemExit("analysis-subset manifest is not marked complete")
    ledger_path = Path(manifest["ledger"]["path"])
    if sha256(ledger_path) != manifest["ledger"]["sha256"]:
        raise SystemExit("frozen ledger SHA-256 does not match its manifest")
    ledger = read_jsonl(ledger_path)
    if len(ledger) != manifest["population"]["n"]:
        raise SystemExit("frozen ledger row count does not match its manifest")
    return ledger, manifest, ledger_path


def worst_case_margin(n: int, population: int) -> float:
    correction = math.sqrt((population - n) / (population - 1))
    return Z95 * math.sqrt(0.25 / n) * correction


def cochran_fpc(population: int, margin: float = 0.05) -> float:
    n0 = Z95 * Z95 * 0.25 / (margin * margin)
    return n0 / (1 + (n0 - 1) / population)


def cmd_sample(args: argparse.Namespace) -> None:
    ledger, population_manifest, ledger_path = load_frozen(args)
    if args.n > len(ledger):
        raise SystemExit("sample size exceeds the frozen population")
    rng = random.Random(args.seed)
    chosen = rng.sample(ledger, args.n)
    sample = [{
        "record_id": row["record_id"],
        "language": row["language"],
        "residuality": row["residuality"],
        "project_group": row["project_group"],
        "mechanism_route": row["mechanism_route"],
        "security_route": row["security_route"],
        "source_acronym_counts": row["source_acronym_counts"],
        "user": row["review_user"],
    } for row in chosen]

    sample_path = args.out_dir / "iid_sample_400.jsonl"
    system_path = args.out_dir / "iid_sample_400_system.txt"
    sample_manifest_path = args.out_dir / "iid_sample_400_manifest.json"
    codebook = json.loads(args.codebook.read_text(encoding="utf-8"))
    atomic_jsonl(sample_path, sample)
    atomic_text(system_path, reviewer_system(codebook))
    sample_manifest = {
        "schema": "post-freeze-uniform-validation-sample-v1",
        "selection_order": "campaign ledger frozen and hashed before any sample record was selected",
        "population_manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
        "frozen_ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)},
        "sampling": {
            "design": "simple random sample without replacement; uniform; unstratified; no outcome-dependent exclusions",
            "iid_interpretation": "IID-style uniform random records; sampling fraction is reported explicitly",
            "seed_fixed_before_draw": args.seed,
            "algorithm": "Python random.Random(seed).sample over the frozen ledger sorted by record_id",
            "population_n": len(ledger),
            "sample_n": len(sample),
            "sampling_fraction": len(sample) / len(ledger),
            "duplicate_record_ids": 0,
            "strata": strata(sample),
        },
        "precision_justification": {
            "confidence_level": 0.95,
            "worst_case_two_sided_margin_with_finite_population_correction": worst_case_margin(len(sample), len(ledger)),
            "cochran_required_n_for_5_percent_margin_with_finite_population_correction": cochran_fpc(len(ledger)),
        },
        "blindness": {
            "sample_contains_campaign_labels": False,
            "reviewers_see_each_other": False,
            "reviewers_read_only_sample_system_and_codebook": True,
        },
        "sample": {"path": str(sample_path), "sha256": sha256(sample_path)},
        "system": {"path": str(system_path), "sha256": sha256(system_path)},
        "codebook": {"path": str(args.codebook), "sha256": sha256(args.codebook)},
    }
    atomic_json(sample_manifest_path, sample_manifest)
    print(json.dumps(sample_manifest, ensure_ascii=False, indent=2))


def cmd_make_review_batches(args: argparse.Namespace) -> None:
    manifest = json.loads(args.sample_manifest.read_text(encoding="utf-8"))
    sample_path = Path(manifest["sample"]["path"])
    if sha256(sample_path) != manifest["sample"]["sha256"]:
        raise SystemExit("sample SHA-256 does not match its manifest")
    sample = read_jsonl(sample_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for number, start in enumerate(range(0, len(sample), args.size)):
        rows = sample[start:start + args.size]
        path = args.out_dir / f"chunk_{number:03d}.jsonl"
        atomic_jsonl(path, rows)
        outputs.append({
            "number": number,
            "start_line": start + 1,
            "end_line": start + len(rows),
            "n": len(rows),
            "path": str(path),
            "sha256": sha256(path),
        })
    batch_manifest = {
        "schema": "blind-review-batches-v1",
        "source_sample": {"path": str(sample_path), "sha256": sha256(sample_path), "n": len(sample)},
        "chunk_size": args.size,
        "chunks": outputs,
    }
    atomic_json(args.out_dir / "manifest.json", batch_manifest)
    print(json.dumps(batch_manifest, ensure_ascii=False, indent=2))


def sections(user: str) -> dict[str, str]:
    found: dict[str, str] = {}
    pattern = re.compile(
        r"(?:^|\n)## ([a-z_]+)(?:[^\n]*)\n(.*?)(?=\n\n## [a-z_]+|\n\nClassify this record now|\Z)",
        re.DOTALL,
    )
    for name, text in pattern.findall(user):
        found[name] = text
    return found


def validate_review_entry(entry: object, facet: str, row: dict, where: str,
                          vocab: dict[str, set[str]]) -> list[str]:
    errors: list[str] = []
    if not isinstance(entry, dict):
        return [f"{where}/{facet}: entry is not an object"]
    expected = {"label", "confidence", "evidence_quote", "evidence_source", "rationale"}
    if facet == "security":
        expected.add("cve_ids")
    if set(entry) != expected:
        errors.append(f"{where}/{facet}: keys {sorted(entry)} != {sorted(expected)}")
    label = entry.get("label")
    if label not in vocab[facet]:
        errors.append(f"{where}/{facet}: invalid label {label!r}")
    if entry.get("confidence") not in CONFIDENCE:
        errors.append(f"{where}/{facet}: invalid confidence")
    rationale = entry.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append(f"{where}/{facet}: missing rationale")
    elif len(re.findall(r"\S+", rationale)) > 25:
        errors.append(f"{where}/{facet}: rationale exceeds 25 words")
    quote, source = entry.get("evidence_quote"), entry.get("evidence_source")
    if label == "unknown":
        if quote is not None or source is not None:
            errors.append(f"{where}/{facet}: unknown requires null quote/source")
    else:
        available = sections(row["user"])
        normalized_source = "issue" if source == "pull_request" else source
        if source not in SOURCES:
            errors.append(f"{where}/{facet}: invalid source {source!r}")
        elif not isinstance(quote, str) or not quote or quote not in available.get(str(normalized_source), ""):
            errors.append(f"{where}/{facet}: quote is not in declared source section")
        if facet == "security" and source == "source_dataset":
            errors.append(f"{where}/security: source_dataset cannot establish security")
    if facet == "security":
        cves = entry.get("cve_ids")
        if not isinstance(cves, list) or not all(isinstance(value, str) for value in cves):
            errors.append(f"{where}/security: cve_ids must be a string list")
    return errors


def validate_review(sample_path: Path, output_path: Path) -> tuple[list[dict], list[str]]:
    sample = read_jsonl(sample_path)
    output = read_jsonl(output_path)
    errors: list[str] = []
    expected_ids = [row["record_id"] for row in sample]
    actual_ids = [row.get("record_id") for row in output]
    if actual_ids != expected_ids:
        errors.append("record IDs/order do not exactly match the sample")
        return output, errors
    vocab = codebook_vocab()
    for index, (record, result) in enumerate(zip(sample, output), 1):
        if set(result) != {"record_id", *FACETS}:
            errors.append(f"line {index}: unexpected top-level keys")
        for facet in FACETS:
            errors.extend(validate_review_entry(
                result.get(facet), facet, record,
                f"line {index}/{record['record_id']}", vocab,
            ))
    return output, errors


def cmd_validate_review(args: argparse.Namespace) -> None:
    output, errors = validate_review(args.sample, args.output)
    if errors:
        raise SystemExit(f"invalid review ({len(errors)} violations):\n" + "\n".join(errors[:100]))
    print(f"valid: {args.output} ({len(output)} records, both facets complete)")


def cmd_merge_review(args: argparse.Namespace) -> None:
    manifest_path = args.sample_chunks / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    merged: list[dict] = []
    for chunk in manifest["chunks"]:
        sample_path = Path(chunk["path"])
        if sha256(sample_path) != chunk["sha256"]:
            raise SystemExit(f"sample chunk hash mismatch: {sample_path}")
        output_path = args.review_chunks / sample_path.name
        if not output_path.is_file():
            raise SystemExit(f"missing review chunk: {output_path}")
        output, errors = validate_review(sample_path, output_path)
        if errors:
            raise SystemExit(
                f"invalid review chunk {output_path} ({len(errors)} violations):\n"
                + "\n".join(errors[:100])
            )
        merged.extend(output)
    source_sample = Path(manifest["source_sample"]["path"])
    expected = [row["record_id"] for row in read_jsonl(source_sample)]
    actual = [row["record_id"] for row in merged]
    if actual != expected:
        raise SystemExit("merged review order does not equal the original sample")
    atomic_jsonl(args.out, merged)
    print(f"valid merged review: {args.out} ({len(merged)} records), sha256={sha256(args.out)}")


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    proportion = successes / n
    denominator = 1 + Z95 * Z95 / n
    centre = (proportion + Z95 * Z95 / (2 * n)) / denominator
    radius = Z95 * math.sqrt(
        proportion * (1 - proportion) / n + Z95 * Z95 / (4 * n * n)
    ) / denominator
    return centre - radius, centre + radius


def kappa(left: list[str], right: list[str]) -> float | None:
    if not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    ca, cb = Counter(left), Counter(right)
    expected = sum(ca[label] * cb[label] for label in set(ca) | set(cb)) / (len(left) ** 2)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def agreement_metric(left: list[str], right: list[str]) -> dict:
    matches = sum(a == b for a, b in zip(left, right))
    low, high = wilson(matches, len(left))
    return {
        "n": len(left), "matches": matches, "disagreements": len(left) - matches,
        "raw_agreement": matches / len(left) if left else None,
        "cohen_kappa": kappa(left, right),
        "wilson_95_interval": [low, high] if left else None,
    }


def cmd_agreement(args: argparse.Namespace) -> None:
    sample = read_jsonl(args.sample)
    a_rows, a_errors = validate_review(args.sample, args.reviewer_a)
    b_rows, b_errors = validate_review(args.sample, args.reviewer_b)
    if a_errors or b_errors:
        raise SystemExit("review outputs must validate before agreement is computed")
    report = {
        "schema": "two-independent-reviewer-agreement-v1",
        "interpretation": "process reliability before adjudication; not campaign accuracy",
        "sample": {"path": str(args.sample), "sha256": sha256(args.sample), "n": len(sample)},
        "reviewer_a": {"path": str(args.reviewer_a), "sha256": sha256(args.reviewer_a)},
        "reviewer_b": {"path": str(args.reviewer_b), "sha256": sha256(args.reviewer_b)},
        "facets": {},
    }
    for facet in FACETS:
        left = [row[facet]["label"] for row in a_rows]
        right = [row[facet]["label"] for row in b_rows]
        report["facets"][facet] = agreement_metric(left, right)
    atomic_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_make_disagreements(args: argparse.Namespace) -> None:
    sample = read_jsonl(args.sample)
    a_rows, a_errors = validate_review(args.sample, args.reviewer_a)
    b_rows, b_errors = validate_review(args.sample, args.reviewer_b)
    if a_errors or b_errors:
        raise SystemExit("review outputs must validate before disagreements are materialized")
    disagreements = []
    for record, left, right in zip(sample, a_rows, b_rows):
        facets = {}
        for facet in FACETS:
            if left[facet]["label"] != right[facet]["label"]:
                facets[facet] = {"reviewer_a": left[facet], "reviewer_b": right[facet]}
        if facets:
            disagreements.append({
                "record_id": record["record_id"],
                "language": record["language"],
                "residuality": record["residuality"],
                "mechanism_route": record["mechanism_route"],
                "security_route": record["security_route"],
                "user": record["user"],
                "disagreements": facets,
            })
    atomic_jsonl(args.out, disagreements)
    summary = {
        "records": len(disagreements),
        "fault_type": sum("fault_type" in row["disagreements"] for row in disagreements),
        "security": sum("security" in row["disagreements"] for row in disagreements),
        "path": str(args.out),
        "sha256": sha256(args.out),
        "contains_campaign_labels": False,
    }
    print(json.dumps(summary, indent=2))


def cmd_build_adjudications(args: argparse.Namespace) -> None:
    sample = unique_map(read_jsonl(args.sample), args.sample)
    a = unique_map(read_jsonl(args.reviewer_a), args.reviewer_a)
    b = unique_map(read_jsonl(args.reviewer_b), args.reviewer_b)
    choices = unique_map(read_jsonl(args.choices), args.choices)
    expected: dict[str, set[str]] = {}
    for record_id in sample:
        facets = {
            facet for facet in FACETS
            if a[record_id][facet]["label"] != b[record_id][facet]["label"]
        }
        if facets:
            expected[record_id] = facets
    if set(choices) != set(expected):
        raise SystemExit(
            "choice coverage does not equal reviewer disagreements; "
            f"missing={sorted(set(expected)-set(choices))[:5]}, "
            f"extra={sorted(set(choices)-set(expected))[:5]}"
        )
    vocab = codebook_vocab()
    output = []
    for record_id in sample:
        if record_id not in expected:
            continue
        choice_row = choices[record_id]
        if set(choice_row) != {"record_id", *expected[record_id]}:
            raise SystemExit(f"{record_id}: choice keys do not equal disagreed facets")
        result = {"record_id": record_id}
        for facet in expected[record_id]:
            choice = choice_row[facet]
            if isinstance(choice, str) and choice in {"a", "b"}:
                selected = a[record_id][facet] if choice == "a" else b[record_id][facet]
            elif isinstance(choice, dict):
                selected = choice
            else:
                raise SystemExit(f"{record_id}/{facet}: choice must be a, b, or full entry")
            errors = validate_review_entry(
                selected, facet, sample[record_id], f"choice/{record_id}", vocab
            )
            if errors:
                raise SystemExit("\n".join(errors))
            result[facet] = selected
        output.append(result)
    atomic_jsonl(args.out, output)
    print(
        f"valid root adjudications: {args.out} ({len(output)} records, "
        f"{sum(len(row)-1 for row in output)} facet decisions), sha256={sha256(args.out)}"
    )


def cmd_build_reference(args: argparse.Namespace) -> None:
    sample = read_jsonl(args.sample)
    sample_map = unique_map(sample, args.sample)
    a_rows, a_errors = validate_review(args.sample, args.reviewer_a)
    b_rows, b_errors = validate_review(args.sample, args.reviewer_b)
    if a_errors or b_errors:
        raise SystemExit("review outputs must validate before reference construction")
    a = unique_map(a_rows, args.reviewer_a)
    b = unique_map(b_rows, args.reviewer_b)
    adjudication_rows = read_jsonl(args.adjudications)
    adjudications = unique_map(adjudication_rows, args.adjudications)
    vocab = codebook_vocab()
    disagreements: dict[str, set[str]] = {}
    for record_id in sample_map:
        facets = {
            facet for facet in FACETS
            if a[record_id][facet]["label"] != b[record_id][facet]["label"]
        }
        if facets:
            disagreements[record_id] = facets
    if set(adjudications) != set(disagreements):
        raise SystemExit(
            "adjudication record coverage does not equal reviewer disagreements; "
            f"missing={sorted(set(disagreements)-set(adjudications))[:5]}, "
            f"extra={sorted(set(adjudications)-set(disagreements))[:5]}"
        )

    reference: list[dict] = []
    for record in sample:
        record_id = record["record_id"]
        output = {
            "record_id": record_id,
            "language": record["language"],
            "residuality": record["residuality"],
            "project_group": record["project_group"],
            "mechanism_route": record["mechanism_route"],
            "security_route": record["security_route"],
        }
        for facet in FACETS:
            label_a = a[record_id][facet]["label"]
            label_b = b[record_id][facet]["label"]
            if label_a == label_b:
                decision = a[record_id][facet]
                origin = "independent_reviewer_agreement"
            else:
                adjudication = adjudications[record_id]
                expected_keys = {"record_id", *disagreements[record_id]}
                if set(adjudication) != expected_keys:
                    raise SystemExit(
                        f"{record_id}: adjudication keys do not equal disagreed facets"
                    )
                decision = adjudication.get(facet)
                errors = validate_review_entry(
                    decision, facet, record, f"adjudication/{record_id}", vocab
                )
                if errors:
                    raise SystemExit("\n".join(errors))
                origin = "root_adjudication"
            output[facet] = {
                **decision,
                "reviewer_a_label": label_a,
                "reviewer_b_label": label_b,
                "reference_origin": origin,
            }
        reference.append(output)

    atomic_jsonl(args.out, reference)
    manifest = {
        "schema": "fully-adjudicated-iid-reference-v1",
        "reference_frozen_before_accuracy_comparison": True,
        "sample": {"path": str(args.sample), "sha256": sha256(args.sample), "n": len(sample)},
        "reviewer_a": {"path": str(args.reviewer_a), "sha256": sha256(args.reviewer_a)},
        "reviewer_b": {"path": str(args.reviewer_b), "sha256": sha256(args.reviewer_b)},
        "root_adjudications": {
            "path": str(args.adjudications), "sha256": sha256(args.adjudications),
            "records": len(adjudications),
            "facet_decisions": sum(len(value) for value in disagreements.values()),
        },
        "resolution": {
            "fault_type_disagreements": sum("fault_type" in value for value in disagreements.values()),
            "security_disagreements": sum("security" in value for value in disagreements.values()),
            "unresolved_disagreements": 0,
            "disagreements_count_as_campaign_errors": False,
        },
        "reference": {"path": str(args.out), "sha256": sha256(args.out), "n": len(reference)},
    }
    atomic_json(args.manifest_out, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def accuracy_metric(rows: list[dict], facet: str) -> dict:
    n = len(rows)
    matches = sum(row[f"campaign_{facet}"] == row[f"reference_{facet}"] for row in rows)
    low, high = wilson(matches, n)
    return {
        "n": n,
        "matches": matches,
        "errors": n - matches,
        "accuracy": matches / n if n else None,
        "wilson_95_interval": [low, high] if n else None,
    }


def grouped_metrics(rows: list[dict], facet: str, field: str) -> dict[str, dict]:
    values = sorted({str(row[field]) for row in rows})
    return {
        value: accuracy_metric([row for row in rows if str(row[field]) == value], facet)
        for value in values
    }


def cmd_score(args: argparse.Namespace) -> None:
    ledger, population_manifest, ledger_path = load_frozen(args)
    ledger_map = unique_map(ledger, ledger_path)
    reference = read_jsonl(args.reference)
    reference_map = unique_map(reference, args.reference)
    sample_manifest = json.loads(args.sample_manifest.read_text(encoding="utf-8"))
    reference_manifest = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    if sha256(args.reference) != reference_manifest["reference"]["sha256"]:
        raise SystemExit("reference SHA-256 does not match its manifest")
    sample_path = Path(sample_manifest["sample"]["path"])
    sample_ids = {row["record_id"] for row in read_jsonl(sample_path)}
    if set(reference_map) != sample_ids:
        raise SystemExit("reference IDs do not exactly equal the frozen sample IDs")
    if not sample_ids <= set(ledger_map):
        raise SystemExit("sample contains records outside the frozen campaign ledger")

    scored: list[dict] = []
    for reference_row in reference:
        record_id = reference_row["record_id"]
        campaign = ledger_map[record_id]
        row = {
            "record_id": record_id,
            "language": reference_row["language"],
            "residuality": reference_row["residuality"],
            "mechanism_route": reference_row["mechanism_route"],
            "security_route": reference_row["security_route"],
        }
        for facet in FACETS:
            row[f"campaign_{facet}"] = campaign[facet]["label"]
            row[f"reference_{facet}"] = reference_row[facet]["label"]
            row[f"{facet}_match"] = row[f"campaign_{facet}"] == row[f"reference_{facet}"]
        scored.append(row)

    report = {
        "schema": "frozen-campaign-vs-iid-adjudicated-reference-v1",
        "estimand": "exact-label accuracy of the frozen classification methodology on the declared analysis subset",
        "confidence_method": "two-sided 95% Wilson score interval for a binomial proportion",
        "sampling": sample_manifest["sampling"],
        "population_manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
        "frozen_ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)},
        "reference_manifest": {"path": str(args.reference_manifest), "sha256": sha256(args.reference_manifest)},
        "reference": {"path": str(args.reference), "sha256": sha256(args.reference), "n": len(reference)},
        "facets": {},
    }
    for facet in FACETS:
        primary = accuracy_metric(scored, facet)
        lower = primary["wilson_95_interval"][0]
        report["facets"][facet] = {
            "overall": primary,
            "by_language": grouped_metrics(scored, facet, "language"),
            "by_residuality": grouped_metrics(scored, facet, "residuality"),
            "by_route": grouped_metrics(
                scored, facet,
                "mechanism_route" if facet == "fault_type" else "security_route",
            ),
            "criteria": {
                "point_estimate_at_least_90_percent": primary["accuracy"] >= 0.90,
                "point_estimate_at_least_95_percent": primary["accuracy"] >= 0.95,
                "wilson_lower_bound_at_least_90_percent": lower >= 0.90,
                "wilson_lower_bound_at_least_95_percent": lower >= 0.95,
            },
            "confusions": {
                f"{ref} -> {campaign}": count
                for (ref, campaign), count in sorted(Counter(
                    (row[f"reference_{facet}"], row[f"campaign_{facet}"])
                    for row in scored if not row[f"{facet}_match"]
                ).items())
            },
        }
    atomic_jsonl(args.scored_out, scored)
    report["scored_records"] = {
        "path": str(args.scored_out), "sha256": sha256(args.scored_out)
    }
    atomic_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def add_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path,
                        default=Path("audit_iid400/population_manifest.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    freeze = sub.add_parser("freeze", help="assemble and hash the declared analysis ledger")
    freeze.add_argument("--evidence", type=Path, default=Path("data/evidence_augmented.jsonl"))
    freeze.add_argument("--prompts", type=Path,
                        default=Path("data/prompts_mechanism_security_v20260807.jsonl"))
    freeze.add_argument("--labels-dir", type=Path, default=Path("labels/agent"))
    freeze.add_argument("--codebook", type=Path, default=Path("codebook.json"))
    freeze.add_argument("--out-dir", type=Path, default=Path("audit_iid400"))
    freeze.add_argument(
        "--scope", choices=("minimum-cell-subset", "full"),
        default="minimum-cell-subset",
        help="freeze the >=1k-per-cell analysis subset, or require every eligible prompt",
    )
    freeze.add_argument("--minimum-per-cell", type=int, default=1000)
    freeze.set_defaults(func=cmd_freeze)

    sample = sub.add_parser("sample", help="draw 400 records only after the complete freeze")
    add_common_paths(sample)
    sample.add_argument("--codebook", type=Path, default=Path("codebook.json"))
    sample.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sample.add_argument("--n", type=int, default=DEFAULT_N)
    sample.add_argument("--out-dir", type=Path, default=Path("audit_iid400"))
    sample.set_defaults(func=cmd_sample)

    batches = sub.add_parser("make-review-batches", help="split the blind sample into attention-safe chunks")
    batches.add_argument("--sample-manifest", type=Path,
                         default=Path("audit_iid400/iid_sample_400_manifest.json"))
    batches.add_argument("--size", type=int, default=50)
    batches.add_argument("--out-dir", type=Path,
                         default=Path("audit_iid400/review_batches"))
    batches.set_defaults(func=cmd_make_review_batches)

    validate = sub.add_parser("validate-review", help="validate one independent review")
    validate.add_argument("output", type=Path)
    validate.add_argument("--sample", type=Path,
                          default=Path("audit_iid400/iid_sample_400.jsonl"))
    validate.set_defaults(func=cmd_validate_review)

    merge = sub.add_parser("merge-review", help="validate and merge one reviewer's chunks")
    merge.add_argument("review_chunks", type=Path)
    merge.add_argument("--sample-chunks", type=Path,
                       default=Path("audit_iid400/review_batches"))
    merge.add_argument("--out", type=Path, required=True)
    merge.set_defaults(func=cmd_merge_review)

    agreement = sub.add_parser("agreement", help="report pre-adjudication reviewer reliability")
    agreement.add_argument("reviewer_a", type=Path)
    agreement.add_argument("reviewer_b", type=Path)
    agreement.add_argument("--sample", type=Path,
                           default=Path("audit_iid400/iid_sample_400.jsonl"))
    agreement.add_argument("--out", type=Path,
                           default=Path("audit_iid400/reviewer_agreement.json"))
    agreement.set_defaults(func=cmd_agreement)

    disagreements = sub.add_parser("make-disagreements", help="materialize reviewer differences without campaign labels")
    disagreements.add_argument("reviewer_a", type=Path)
    disagreements.add_argument("reviewer_b", type=Path)
    disagreements.add_argument("--sample", type=Path,
                               default=Path("audit_iid400/iid_sample_400.jsonl"))
    disagreements.add_argument("--out", type=Path,
                               default=Path("audit_iid400/reviewer_disagreements.jsonl"))
    disagreements.set_defaults(func=cmd_make_disagreements)

    adjudications = sub.add_parser("build-adjudications", help="materialize root choices for all reviewer differences")
    adjudications.add_argument("reviewer_a", type=Path)
    adjudications.add_argument("reviewer_b", type=Path)
    adjudications.add_argument("choices", type=Path)
    adjudications.add_argument("--sample", type=Path,
                               default=Path("audit_iid400/iid_sample_400.jsonl"))
    adjudications.add_argument("--out", type=Path,
                               default=Path("audit_iid400/root_adjudications.jsonl"))
    adjudications.set_defaults(func=cmd_build_adjudications)

    reference = sub.add_parser("build-reference", help="freeze all agreement/adjudication decisions")
    reference.add_argument("reviewer_a", type=Path)
    reference.add_argument("reviewer_b", type=Path)
    reference.add_argument("adjudications", type=Path)
    reference.add_argument("--sample", type=Path,
                           default=Path("audit_iid400/iid_sample_400.jsonl"))
    reference.add_argument("--out", type=Path,
                           default=Path("audit_iid400/adjudicated_reference.jsonl"))
    reference.add_argument("--manifest-out", type=Path,
                           default=Path("audit_iid400/reference_manifest.json"))
    reference.set_defaults(func=cmd_build_reference)

    score = sub.add_parser("score", help="compare frozen labels with the adjudicated reference")
    add_common_paths(score)
    score.add_argument("--sample-manifest", type=Path,
                       default=Path("audit_iid400/iid_sample_400_manifest.json"))
    score.add_argument("--reference", type=Path,
                       default=Path("audit_iid400/adjudicated_reference.jsonl"))
    score.add_argument("--reference-manifest", type=Path,
                       default=Path("audit_iid400/reference_manifest.json"))
    score.add_argument("--out", type=Path,
                       default=Path("audit_iid400/accuracy.json"))
    score.add_argument("--scored-out", type=Path,
                       default=Path("audit_iid400/scored_records.jsonl"))
    score.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
