#!/usr/bin/env python3
"""Blindly reclassify the balanced thesis subset's text-derived mechanisms.

The remediation is deliberately separate from ``audit_iid400``.  That first
audit diagnosed an execution problem; its labels and adjudications are never
inputs to this campaign.  The workflow is:

1. select the declared six language/lifecycle cells using only identifiers and
   inherited lifecycle metadata;
2. package only codebook text and record evidence for two blind workers;
3. mechanically validate every worker result; and
4. freeze a new ledger while preserving inherited residuality, all security
   labels, and the deterministic PyResBugs ODC mechanisms byte-for-byte.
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
from build_prompts import build_system
from iid_validation import Z95, atomic_json, atomic_jsonl, atomic_text, read_jsonl, sha256


DEFAULT_OUT = Path("remediation_iid400")
SOURCE_MANIFEST = Path("audit_iid400/population_manifest.json")
CODEBOOK = Path("codebook.json")
SELECTION_SEED = 2026080802
VALIDATION_SEED = 2026080803
TARGET_PER_CELL = 1000
CHUNK_SIZE = 50
LANGUAGES = ("cpp", "java", "python")
SIDES = ("residual", "non_residual")


def tree_digest(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def strip_request(user: str) -> str:
    return re.sub(
        r"\n\nClassify this record now \([^\n]*\)\. Return only the JSON object\.\s*$",
        "",
        user,
    ).rstrip()


def mechanism_user(user: str) -> str:
    return strip_request(user) + (
        "\n\nClassify this record now (fault_type). Return only the JSON object."
    )


def remediation_system(codebook: dict) -> str:
    return build_system(codebook, ["fault_type"]) + """

=== FROZEN REMEDIATION EXECUTION ===
Apply the codebook literally to fault_type only.  This is a blind fresh pass:
do not read any prior campaign label, audit result, reviewer output, reference,
or scored record.  Use only this system prompt and each record's displayed
natural-language evidence.  Classify the corrective mechanism, not the failure
symptom.  Apply every precedence, boundary, evidence, primary-scope, and
annotation-procedure rule before using unknown.  Return exactly record_id and
fault_type.  A non-unknown decision requires one verbatim contiguous quote from
the declared source; an unknown decision requires null quote and source.
"""


def validation_system(codebook: dict) -> str:
    neutral = json.loads(json.dumps(codebook))
    neutral["research_question"] = (
        "What fault mechanisms occur in residual and non-residual candidate records?"
    )
    neutral["unit"] = "one candidate software change identified by its fixing commit"
    prior = codebook["prior_taxonomy"]
    crosswalk = json.dumps({
        "acronym_to_odc": prior["acronym_to_odc"],
        "odc_to_fault_type": prior["odc_to_fault_type"],
    }, ensure_ascii=False, sort_keys=True, indent=2)
    return build_system(neutral, ["fault_type"]) + """

=== FROZEN POST-REMEDIATION VALIDATION ROUTES ===
You are an independent reviewer with software-testing, dependability, defect-
taxonomy, and software-security expertise.  You are blind to the remediated
campaign label and the other reviewer.  Do not read campaign, audit, reference,
or scored files.

For a record with a source_dataset section, derive fault_type solely by mapping
every displayed PyResBugs Fault_Acronym through codebook.prior_taxonomy and
taking the strict majority over the displayed counts; a tie is unknown.  Use
evidence_source=source_dataset and quote the displayed count line for a
non-unknown label.  For every other record, apply the ordinary text-derived
fault_type procedure.  Return exactly record_id and fault_type.

The complete frozen mapping follows.  Do not infer or substitute a mapping:
""" + crosswalk + "\n"


def load_source(manifest_path: Path) -> tuple[list[dict], dict, Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ledger_path = Path(manifest["ledger"]["path"])
    if sha256(ledger_path) != manifest["ledger"]["sha256"]:
        raise SystemExit("source ledger hash does not match its frozen manifest")
    rows = read_jsonl(ledger_path)
    if len(rows) != manifest["population"]["n"]:
        raise SystemExit("source ledger count does not match its manifest")
    return rows, manifest, ledger_path


def selected_rows(rows: list[dict], seed: int) -> list[dict]:
    selected: list[dict] = []
    for language in LANGUAGES:
        for side in SIDES:
            cell = sorted(
                (row for row in rows
                 if row["language"] == language and row["residuality"] == side),
                key=lambda row: row["record_id"],
            )
            required = min(TARGET_PER_CELL, len(cell))
            if required == len(cell):
                chosen = cell
            else:
                rng = random.Random(f"{seed}:{language}:{side}")
                chosen = rng.sample(cell, required)
            selected.extend(chosen)
    selected.sort(key=lambda row: row["record_id"])
    return selected


def target_counts(rows: list[dict]) -> dict[str, int]:
    return {
        f"{row_side}:{language}": sum(
            row["language"] == language and row["residuality"] == row_side
            for row in rows
        )
        for language in LANGUAGES for row_side in SIDES
    }


def cmd_prepare(args: argparse.Namespace) -> None:
    rows, source_manifest, ledger_path = load_source(args.source_manifest)
    target = selected_rows(rows, args.seed)
    expected = {
        "residual:cpp": 568,
        "non_residual:cpp": 1000,
        "residual:java": 1000,
        "non_residual:java": 1000,
        "residual:python": 1000,
        "non_residual:python": 1000,
    }
    counts = target_counts(target)
    if counts != expected:
        raise SystemExit(f"target cells differ from the declared scope: {counts}")
    if len({row["record_id"] for row in target}) != len(target):
        raise SystemExit("duplicate target identifiers")

    independent = [
        row for row in target
        if row["mechanism_route"] == "independent_text_classification"
    ]
    odc = [row for row in target if row["mechanism_route"] == "pyresbugs_odc_crosswalk"]
    if len(target) != 5568 or len(independent) != 4568 or len(odc) != 1000:
        raise SystemExit(
            f"route accounting failed: target={len(target)}, text={len(independent)}, odc={len(odc)}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    target_path = args.out_dir / "target_source_ledger.jsonl"
    blind_path = args.out_dir / "blind_text_records.jsonl"
    system_path = args.out_dir / "classification_system.txt"
    batch_dir = args.out_dir / "classification_batches"
    output_dir = args.out_dir / "worker_outputs"
    batch_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    atomic_jsonl(target_path, target)
    blind = [
        {
            "record_id": row["record_id"],
            "language": row["language"],
            "residuality": row["residuality"],
            "project_group": row["project_group"],
            "user": mechanism_user(row["review_user"]),
        }
        for row in independent
    ]
    atomic_jsonl(blind_path, blind)
    codebook = json.loads(args.codebook.read_text(encoding="utf-8"))
    system = remediation_system(codebook)
    atomic_text(system_path, system)

    chunks = []
    for number, start in enumerate(range(0, len(blind), args.chunk_size)):
        records = blind[start:start + args.chunk_size]
        owner = "worker_a" if number % 2 == 0 else "worker_b"
        path = batch_dir / f"chunk_{number:03d}.json"
        output = output_dir / f"chunk_{number:03d}.jsonl"
        batch = {
            "schema": "blind-mechanism-remediation-batch-v1",
            "batch_id": f"chunk_{number:03d}",
            "owner": owner,
            "facets": ["fault_type"],
            "system": system,
            "output": str(output),
            "records": [
                {"record_id": row["record_id"], "user": row["user"]}
                for row in records
            ],
        }
        atomic_json(path, batch)
        chunks.append({
            "number": number,
            "owner": owner,
            "n": len(records),
            "path": str(path),
            "sha256": sha256(path),
            "output": str(output),
        })

    batch_manifest_path = args.out_dir / "classification_batches_manifest.json"
    batch_manifest = {
        "schema": "blind-mechanism-remediation-batches-v1",
        "chunk_size": args.chunk_size,
        "records": len(blind),
        "workers": dict(sorted(Counter(chunk["owner"] for chunk in chunks).items())),
        "chunks": chunks,
    }
    atomic_json(batch_manifest_path, batch_manifest)
    manifest = {
        "schema": "balanced-mechanism-remediation-prepare-v1",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection": {
            "rule": "fixed-seed simple random selection within each language/lifecycle cell, using only record_id, language, and inherited residuality",
            "seed_fixed_before_selection": args.seed,
            "target_per_cell": TARGET_PER_CELL,
            "exception": "include all eligible records when a cell contains fewer than 1,000",
            "outcome_fields_used": [],
            "inherited_residuality_modified": False,
            "counts": counts,
        },
        "scope": {
            "records": len(target),
            "independent_text_to_reclassify": len(independent),
            "pyresbugs_odc_preserved": len(odc),
            "security_labels_preserved": len(target),
        },
        "blindness": {
            "blind_input_contains_prior_fault_type": False,
            "blind_input_contains_security": False,
            "blind_input_contains_audit_or_reference_labels": False,
        },
        "inputs": {
            "source_manifest": {"path": str(args.source_manifest), "sha256": sha256(args.source_manifest)},
            "source_ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)},
            "codebook": {"path": str(args.codebook), "sha256": sha256(args.codebook)},
        },
        "outputs": {
            "target_source_ledger": {"path": str(target_path), "sha256": sha256(target_path)},
            "blind_text_records": {"path": str(blind_path), "sha256": sha256(blind_path)},
            "classification_system": {"path": str(system_path), "sha256": sha256(system_path)},
            "batch_manifest": {"path": str(batch_manifest_path), "sha256": sha256(batch_manifest_path)},
        },
    }
    atomic_json(args.out_dir / "prepare_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def validate_worker_batch(batch_path: Path, output_path: Path) -> tuple[list[dict], list[str]]:
    batch = json.loads(batch_path.read_text(encoding="utf-8"))
    raw = output_path.read_text(encoding="utf-8").splitlines() if output_path.is_file() else []
    lines = [line for line in raw if line.strip()]
    errors: list[str] = []
    if len(lines) != len(batch["records"]):
        errors.append(f"line count {len(lines)} != {len(batch['records'])}")
    output: list[dict] = []
    vocab = codebook_vocab()
    for index, record in enumerate(batch["records"]):
        if index >= len(lines):
            break
        try:
            result = json.loads(lines[index])
        except json.JSONDecodeError as exc:
            errors.append(f"line {index + 1}: invalid JSON: {exc.msg}")
            continue
        output.append(result)
        errors.extend(validate_result(
            result, record, ("fault_type",), vocab,
            f"line {index + 1}/{record['record_id']}",
        ))
    return output, errors


def load_batch_manifest(args: argparse.Namespace) -> dict:
    prepare = json.loads((args.out_dir / "prepare_manifest.json").read_text(encoding="utf-8"))
    batch_info = prepare["outputs"]["batch_manifest"]
    batch_path = Path(batch_info["path"])
    if sha256(batch_path) != batch_info["sha256"]:
        raise SystemExit("classification batch manifest hash mismatch")
    return json.loads(batch_path.read_text(encoding="utf-8"))


def cmd_status(args: argparse.Namespace) -> None:
    manifest = load_batch_manifest(args)
    complete = valid_records = invalid = 0
    by_owner: Counter[tuple[str, str]] = Counter()
    for chunk in manifest["chunks"]:
        output_path = Path(chunk["output"])
        if not output_path.is_file():
            by_owner[(chunk["owner"], "pending")] += 1
            continue
        complete += 1
        rows, errors = validate_worker_batch(Path(chunk["path"]), output_path)
        if errors:
            invalid += 1
            by_owner[(chunk["owner"], "invalid")] += 1
        else:
            valid_records += len(rows)
            by_owner[(chunk["owner"], "valid")] += 1
    print(json.dumps({
        "chunks_total": len(manifest["chunks"]),
        "chunks_present": complete,
        "chunks_invalid": invalid,
        "valid_records": valid_records,
        "by_owner": {f"{owner}:{state}": n for (owner, state), n in sorted(by_owner.items())},
    }, indent=2))


def cmd_validate_batch(args: argparse.Namespace) -> None:
    batch = json.loads(args.batch.read_text(encoding="utf-8"))
    output_path = Path(batch["output"])
    rows, errors = validate_worker_batch(args.batch, output_path)
    if errors:
        raise SystemExit(
            f"invalid: {output_path} ({len(errors)} violations):\n"
            + "\n".join(errors[:100])
        )
    print(f"valid: {output_path} ({len(rows)} records)")


def cmd_freeze(args: argparse.Namespace) -> None:
    prepare_path = args.out_dir / "prepare_manifest.json"
    prepare = json.loads(prepare_path.read_text(encoding="utf-8"))
    target_info = prepare["outputs"]["target_source_ledger"]
    target_path = Path(target_info["path"])
    if sha256(target_path) != target_info["sha256"]:
        raise SystemExit("target source ledger hash mismatch")
    target = read_jsonl(target_path)
    batch_manifest = load_batch_manifest(args)

    replacements: dict[str, dict] = {}
    output_paths: list[Path] = []
    for chunk in batch_manifest["chunks"]:
        batch_path = Path(chunk["path"])
        if sha256(batch_path) != chunk["sha256"]:
            raise SystemExit(f"batch hash mismatch: {batch_path}")
        output_path = Path(chunk["output"])
        if not output_path.is_file():
            raise SystemExit(f"missing worker output: {output_path}")
        rows, errors = validate_worker_batch(batch_path, output_path)
        if errors:
            raise SystemExit(
                f"invalid worker output {output_path} ({len(errors)} errors):\n"
                + "\n".join(errors[:50])
            )
        output_paths.append(output_path)
        for row in rows:
            record_id = row["record_id"]
            if record_id in replacements:
                raise SystemExit(f"duplicate worker output: {record_id}")
            replacements[record_id] = row["fault_type"]

    independent_ids = {
        row["record_id"] for row in target
        if row["mechanism_route"] == "independent_text_classification"
    }
    if set(replacements) != independent_ids:
        raise SystemExit("worker replacement coverage does not equal text-derived target records")

    remediated = []
    odc_preserved = security_preserved = 0
    for source in target:
        row = dict(source)
        if row["record_id"] in replacements:
            row["fault_type"] = replacements[row["record_id"]]
        else:
            odc_preserved += 1
            if row["fault_type"] != source["fault_type"]:
                raise SystemExit("ODC mechanism changed")
        if row["security"] != source["security"]:
            raise SystemExit("security label changed")
        security_preserved += 1
        remediated.append(row)

    ledger_path = args.out_dir / "frozen_remediated_ledger.jsonl"
    atomic_jsonl(ledger_path, remediated)
    manifest = {
        "schema": "frozen-balanced-remediated-ledger-v1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_frozen_before_validation_sampling": True,
        "prepare_manifest": {"path": str(prepare_path), "sha256": sha256(prepare_path)},
        "worker_outputs": {
            "files": len(output_paths),
            "records": len(replacements),
            "tree_sha256": tree_digest(output_paths, args.out_dir / "worker_outputs"),
            "mechanically_valid": True,
        },
        "preservation": {
            "inherited_residuality_modified": False,
            "security_labels_preserved": security_preserved,
            "pyresbugs_odc_mechanisms_preserved": odc_preserved,
        },
        "population": {
            "n": len(remediated),
            "strata": target_counts(remediated),
            "mechanism_routes": dict(sorted(Counter(row["mechanism_route"] for row in remediated).items())),
            "fault_type_distribution": dict(sorted(Counter(row["fault_type"]["label"] for row in remediated).items())),
            "security_distribution": dict(sorted(Counter(row["security"]["label"] for row in remediated).items())),
        },
        "ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)},
    }
    atomic_json(args.out_dir / "remediated_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def margin_fpc(n: int, population: int) -> float:
    return Z95 * math.sqrt(0.25 / n) * math.sqrt((population - n) / (population - 1))


def cmd_sample(args: argparse.Namespace) -> None:
    manifest_path = args.out_dir / "remediated_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ledger_path = Path(manifest["ledger"]["path"])
    if sha256(ledger_path) != manifest["ledger"]["sha256"]:
        raise SystemExit("remediated ledger hash mismatch")
    ledger = read_jsonl(ledger_path)
    if len(ledger) != manifest["population"]["n"]:
        raise SystemExit("remediated ledger count mismatch")
    excluded_ids: set[str] = set()
    exclusion_info = None
    if args.exclude_ids is not None:
        excluded_rows = read_jsonl(args.exclude_ids)
        excluded_ids = {row["record_id"] for row in excluded_rows}
        if len(excluded_ids) != len(excluded_rows):
            raise SystemExit("duplicate record IDs in exclusion file")
        missing = excluded_ids - {row["record_id"] for row in ledger}
        if missing:
            raise SystemExit(f"exclusion IDs are outside the ledger: {sorted(missing)[:5]}")
        exclusion_info = {
            "path": str(args.exclude_ids),
            "sha256": sha256(args.exclude_ids),
            "n": len(excluded_ids),
            "reason": "previously scored pilot records reserved for protocol development",
        }
    sampling_frame = [row for row in ledger if row["record_id"] not in excluded_ids]
    if args.n > len(sampling_frame):
        raise SystemExit("sample size exceeds the post-exclusion sampling frame")
    sample = random.Random(args.seed).sample(sampling_frame, args.n)
    sample_rows = [
        {
            "record_id": row["record_id"],
            "language": row["language"],
            "residuality": row["residuality"],
            "project_group": row["project_group"],
            "mechanism_route": row["mechanism_route"],
            "source_acronym_counts": row["source_acronym_counts"],
            "user": mechanism_user(row["review_user"]),
        }
        for row in sample
    ]
    sample_path = args.out_dir / "validation_sample_400.jsonl"
    system_path = args.out_dir / "validation_system.txt"
    chunks_dir = args.out_dir / "validation_batches"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    atomic_jsonl(sample_path, sample_rows)
    codebook = json.loads(args.codebook.read_text(encoding="utf-8"))
    atomic_text(system_path, validation_system(codebook))
    chunks = []
    for number, start in enumerate(range(0, len(sample_rows), args.chunk_size)):
        rows = sample_rows[start:start + args.chunk_size]
        path = chunks_dir / f"chunk_{number:03d}.jsonl"
        atomic_jsonl(path, rows)
        chunks.append({
            "number": number,
            "n": len(rows),
            "path": str(path),
            "sha256": sha256(path),
        })
    chunks_manifest_path = chunks_dir / "manifest.json"
    atomic_json(chunks_manifest_path, {
        "schema": "fresh-blind-mechanism-validation-batches-v1",
        "sample": {"path": str(sample_path), "sha256": sha256(sample_path), "n": len(sample_rows)},
        "chunks": chunks,
    })
    strata = dict(sorted(Counter(
        f"{row['residuality']}:{row['language']}" for row in sample_rows
    ).items()))
    sample_manifest = {
        "schema": "fresh-post-remediation-srs-validation-v1",
        "selection_order": "remediated ledger frozen and hashed before sampling",
        "remediated_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
        "frozen_ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)},
        "sampling": {
            "design": "uniform simple random sample without replacement",
            "seed_fixed_before_draw": args.seed,
            "target_ledger_n": len(ledger),
            "population_n": len(sampling_frame),
            "sample_n": len(sample_rows),
            "sampling_fraction": len(sample_rows) / len(sampling_frame),
            "duplicate_record_ids": len(sample_rows) - len({row["record_id"] for row in sample_rows}),
            "overlap_with_excluded_ids": sum(row["record_id"] in excluded_ids for row in sample_rows),
            "strata": strata,
        },
        "development_exclusion": exclusion_info,
        "precision": {
            "confidence_level": 0.95,
            "worst_case_two_sided_margin_with_fpc": margin_fpc(len(sample_rows), len(sampling_frame)),
        },
        "blindness": {
            "sample_contains_campaign_labels": False,
            "reviewers_see_each_other": False,
        },
        "sample": {"path": str(sample_path), "sha256": sha256(sample_path)},
        "system": {"path": str(system_path), "sha256": sha256(system_path)},
        "batches": {"path": str(chunks_manifest_path), "sha256": sha256(chunks_manifest_path)},
    }
    atomic_json(args.out_dir / "validation_sample_manifest.json", sample_manifest)
    print(json.dumps(sample_manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--codebook", type=Path, default=CODEBOOK)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--seed", type=int, default=SELECTION_SEED)
    prepare.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    prepare.set_defaults(func=cmd_prepare)

    status = sub.add_parser("status")
    status.set_defaults(func=cmd_status)

    validate = sub.add_parser("validate-batch")
    validate.add_argument("batch", type=Path)
    validate.set_defaults(func=cmd_validate_batch)

    freeze = sub.add_parser("freeze")
    freeze.set_defaults(func=cmd_freeze)

    sample = sub.add_parser("sample")
    sample.add_argument("--seed", type=int, default=VALIDATION_SEED)
    sample.add_argument("--n", type=int, default=400)
    sample.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    sample.add_argument("--exclude-ids", type=Path)
    sample.set_defaults(func=cmd_sample)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
