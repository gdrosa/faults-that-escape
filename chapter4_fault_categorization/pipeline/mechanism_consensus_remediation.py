#!/usr/bin/env python3
"""Build a consensus-remediated mechanism ledger from two blind passes.

The first blind pass is immutable input.  This workflow obtains one new blind
text classification per record, accepts exact pass agreement, and requires an
expert adjudication for every disagreement.  PyResBugs ODC labels are derived
and checked mechanically.  Inherited residuality and security are never
changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agent_batch import codebook_vocab, validate_result
from build_prompts import build_system
from iid_validation import atomic_json, atomic_jsonl, atomic_text, read_jsonl, sha256
from mechanism_remediation import mechanism_user, target_counts, tree_digest


ROOT = Path("consensus_remediation")
SOURCE_ROOT = Path("remediation_iid400")
CODEBOOK = Path("codebook.json")
CHUNK_SIZE = 50
ADJUDICATION_CHUNK_SIZE = 50


def expert_system(codebook: dict) -> str:
    neutral = json.loads(json.dumps(codebook))
    neutral["research_question"] = (
        "What fault mechanisms occur in residual and non-residual candidate records?"
    )
    neutral["unit"] = "one candidate software change identified by its fixing commit"
    return build_system(neutral, ["fault_type"]) + """

=== SECOND BLIND MECHANISM PASS ===
You are a software-testing, dependability, defect-taxonomy, and software-
security researcher.  Classify fault_type from only the displayed evidence.
You are blind to every prior label, reviewer decision, score, and reference.

Before returning the JSON, silently apply this proof gate in decision-tree
order.  A label is available only if the evidence supplies its required facts:
- concurrency: operation A, explicit synchronization/readiness/ordering, and B;
- interface: producer, crossing item/representation, and consumer;
- checking: predicate, protected operation, and accept/reject/detect effect;
- state/resource: named stored entity/resource and update/lifecycle operation;
- structure/capability: a stated prior obligation, invariant, or regression;
- algorithm/logic: an explicit calculation, selection, parsing,
  transformation, iteration, transition, or ordinary-control operation;
- not-a-fault: positive non-corrective intent and no aligned repaired runtime
  or compile-time misbehaviour.

Vocabulary alone is not proof: "sync" does not establish concurrency; a URI or
allocation noun does not establish state management; API/format words do not
establish an interface without all three boundary roles.  A generic fix,
symptom, exception, wrong output, or performance complaint is unknown unless
the same evidence states a qualifying corrective operation or causal fact.
Conversely, do not abstain when such a fact is explicit.  Return exactly one
record_id and fault_type object.  Every non-unknown result needs a verbatim
contiguous evidence quote; unknown needs null quote and source.
"""


def adjudication_system(codebook: dict) -> str:
    return expert_system(codebook) + """

=== CONSENSUS ADJUDICATION ===
Two blind passes disagreed.  Decide the record anew from the codebook and
displayed evidence.  Candidate labels and their rationales are arguments, not
votes; neither has priority.  You may choose either candidate or a different
codebook label.  Return only record_id and the final fault_type object.
"""


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def protected_digest(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["record_id"]):
        payload = {
            "record_id": row["record_id"],
            "residuality": row["residuality"],
            "security": row["security"],
        }
        digest.update(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def load_target(source_root: Path) -> tuple[list[dict], dict, Path]:
    prepare_path = source_root / "prepare_manifest.json"
    prepare = read_manifest(prepare_path)
    info = prepare["outputs"]["target_source_ledger"]
    target_path = Path(info["path"])
    if sha256(target_path) != info["sha256"]:
        raise SystemExit("target source ledger hash mismatch")
    rows = read_jsonl(target_path)
    if len(rows) != 5568:
        raise SystemExit(f"expected 5,568 target records, found {len(rows)}")
    return rows, prepare, prepare_path


def validate_batch(batch_path: Path, output_path: Path) -> tuple[list[dict], list[str]]:
    batch = read_manifest(batch_path)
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


def batch_manifest(root: Path, name: str) -> tuple[dict, Path]:
    path = root / name
    return read_manifest(path), path


def load_outputs(manifest: dict) -> tuple[dict[str, dict], list[Path]]:
    rows: dict[str, dict] = {}
    paths: list[Path] = []
    for chunk in manifest["chunks"]:
        batch_path = Path(chunk["path"])
        if sha256(batch_path) != chunk["sha256"]:
            raise SystemExit(f"batch hash mismatch: {batch_path}")
        output_path = Path(chunk["output"])
        result, errors = validate_batch(batch_path, output_path)
        if errors:
            raise SystemExit(
                f"invalid output {output_path} ({len(errors)} violations):\n"
                + "\n".join(errors[:100])
            )
        paths.append(output_path)
        for row in result:
            if row["record_id"] in rows:
                raise SystemExit(f"duplicate output: {row['record_id']}")
            rows[row["record_id"]] = row["fault_type"]
    return rows, paths


def cmd_prepare(args: argparse.Namespace) -> None:
    target, source_prepare, source_prepare_path = load_target(args.source_root)
    text_rows = [row for row in target if row["mechanism_route"] == "independent_text_classification"]
    if len(text_rows) != 4568:
        raise SystemExit(f"expected 4,568 text records, found {len(text_rows)}")
    args.root.mkdir(parents=True, exist_ok=True)
    batches_dir = args.root / "classification_batches"
    outputs_dir = args.root / "worker_outputs"
    batches_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    codebook = read_manifest(args.codebook)
    system = expert_system(codebook)
    system_path = args.root / "classification_system.txt"
    atomic_text(system_path, system)
    blind_path = args.root / "blind_text_records.jsonl"
    blind = [{
        "record_id": row["record_id"],
        "language": row["language"],
        "residuality": row["residuality"],
        "project_group": row["project_group"],
        "user": mechanism_user(row["review_user"]),
    } for row in text_rows]
    atomic_jsonl(blind_path, blind)
    chunks = []
    for number, start in enumerate(range(0, len(blind), args.chunk_size)):
        records = blind[start:start + args.chunk_size]
        path = batches_dir / f"chunk_{number:03d}.json"
        output = outputs_dir / f"chunk_{number:03d}.jsonl"
        owner = "worker_a" if number % 2 == 0 else "worker_b"
        atomic_json(path, {
            "schema": "blind-second-mechanism-pass-batch-v1",
            "batch_id": f"chunk_{number:03d}",
            "owner": owner,
            "facets": ["fault_type"],
            "system": system,
            "output": str(output),
            "records": [{"record_id": row["record_id"], "user": row["user"]} for row in records],
        })
        chunks.append({
            "number": number, "owner": owner, "n": len(records),
            "path": str(path), "sha256": sha256(path), "output": str(output),
        })
    batches_manifest_path = args.root / "classification_batches_manifest.json"
    atomic_json(batches_manifest_path, {
        "schema": "blind-second-mechanism-pass-batches-v1",
        "chunk_size": args.chunk_size,
        "records": len(blind),
        "chunks": chunks,
    })
    manifest = {
        "schema": "consensus-remediation-prepare-v1",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "second independent blind text pass after diagnostic validation",
        "pilot_is_development_only": True,
        "scope": {
            "balanced_target": len(target),
            "text_records": len(text_rows),
            "deterministic_odc_records": len(target) - len(text_rows),
            "strata": target_counts(target),
        },
        "preservation": {
            "inherited_residuality_modified": False,
            "security_modified": False,
            "odc_mechanism_modified": False,
        },
        "blindness": {
            "second_pass_contains_first_pass_labels": False,
            "second_pass_contains_pilot_or_reference_labels": False,
        },
        "inputs": {
            "source_prepare_manifest": {"path": str(source_prepare_path), "sha256": sha256(source_prepare_path)},
            "target_source_ledger": source_prepare["outputs"]["target_source_ledger"],
            "codebook": {"path": str(args.codebook), "sha256": sha256(args.codebook)},
        },
        "outputs": {
            "blind_text_records": {"path": str(blind_path), "sha256": sha256(blind_path)},
            "system": {"path": str(system_path), "sha256": sha256(system_path)},
            "batch_manifest": {"path": str(batches_manifest_path), "sha256": sha256(batches_manifest_path)},
        },
    }
    atomic_json(args.root / "prepare_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    manifest, _ = batch_manifest(args.root, args.manifest_name)
    counts: Counter[str] = Counter()
    records = 0
    for chunk in manifest["chunks"]:
        output = Path(chunk["output"])
        if not output.is_file():
            counts["pending"] += 1
            continue
        rows, errors = validate_batch(Path(chunk["path"]), output)
        if errors:
            counts["invalid"] += 1
        else:
            counts["valid"] += 1
            records += len(rows)
    print(json.dumps({"chunks": dict(counts), "valid_records": records}, indent=2))


def cmd_validate_batch(args: argparse.Namespace) -> None:
    batch = read_manifest(args.batch)
    output = Path(batch["output"])
    rows, errors = validate_batch(args.batch, output)
    if errors:
        raise SystemExit("\n".join(errors[:100]))
    print(f"valid: {output} ({len(rows)} records)")


def load_first_pass(source_root: Path) -> tuple[dict[str, dict], dict, list[Path]]:
    manifest_path = source_root / "classification_batches_manifest.json"
    manifest = read_manifest(manifest_path)
    rows, paths = load_outputs(manifest)
    return rows, manifest, paths


def cmd_prepare_adjudication(args: argparse.Namespace) -> None:
    target, _, _ = load_target(args.source_root)
    by_id = {row["record_id"]: row for row in target}
    first, first_manifest, first_paths = load_first_pass(args.source_root)
    second_manifest, second_manifest_path = batch_manifest(args.root, "classification_batches_manifest.json")
    consensus_prepare = read_manifest(args.root / "prepare_manifest.json")
    if sha256(second_manifest_path) != consensus_prepare["outputs"]["batch_manifest"]["sha256"]:
        raise SystemExit("second-pass manifest differs from the frozen prepare manifest")
    source_prepare = read_manifest(args.source_root / "prepare_manifest.json")
    first_manifest_path = args.source_root / "classification_batches_manifest.json"
    if sha256(first_manifest_path) != source_prepare["outputs"]["batch_manifest"]["sha256"]:
        raise SystemExit("first-pass manifest differs from its frozen prepare manifest")
    second, second_paths = load_outputs(second_manifest)
    if set(first) != set(second) or len(first) != 4568:
        raise SystemExit("the two blind passes do not cover the same 4,568 records")
    agreements: list[dict] = []
    disagreements: list[dict] = []
    for record_id in sorted(first):
        if first[record_id]["label"] == second[record_id]["label"]:
            agreements.append({"record_id": record_id, "fault_type": second[record_id]})
        else:
            source = by_id[record_id]
            disagreements.append({
                "record_id": record_id,
                "language": source["language"],
                "project_group": source["project_group"],
                "user": mechanism_user(source["review_user"]),
                "candidate_a": first[record_id],
                "candidate_b": second[record_id],
            })
    agreements_path = args.root / "pass_agreements.jsonl"
    disagreements_path = args.root / "pass_disagreements.jsonl"
    atomic_jsonl(agreements_path, agreements)
    atomic_jsonl(disagreements_path, disagreements)
    codebook = read_manifest(args.codebook)
    system = adjudication_system(codebook)
    system_path = args.root / "adjudication_system.txt"
    atomic_text(system_path, system)
    batches_dir = args.root / "adjudication_batches"
    outputs_dir = args.root / "adjudication_outputs"
    batches_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for number, start in enumerate(range(0, len(disagreements), args.chunk_size)):
        records = disagreements[start:start + args.chunk_size]
        path = batches_dir / f"chunk_{number:03d}.json"
        output = outputs_dir / f"chunk_{number:03d}.jsonl"
        atomic_json(path, {
            "schema": "two-pass-mechanism-adjudication-batch-v1",
            "batch_id": f"chunk_{number:03d}",
            "owner": "sol_adjudicator",
            "facets": ["fault_type"],
            "system": system,
            "output": str(output),
            "records": records,
        })
        chunks.append({
            "number": number, "owner": "sol_adjudicator", "n": len(records),
            "path": str(path), "sha256": sha256(path), "output": str(output),
        })
    manifest_path = args.root / "adjudication_batches_manifest.json"
    atomic_json(manifest_path, {
        "schema": "two-pass-mechanism-adjudication-batches-v1",
        "records": len(disagreements),
        "chunk_size": args.chunk_size,
        "chunks": chunks,
    })
    report = {
        "schema": "two-blind-pass-agreement-v1",
        "first_pass": {
            "manifest": {"path": str(first_manifest_path), "sha256": sha256(first_manifest_path)},
            "records": len(first),
            "tree_sha256": tree_digest(first_paths, args.source_root / "worker_outputs"),
        },
        "second_pass": {
            "manifest": {"path": str(second_manifest_path), "sha256": sha256(second_manifest_path)},
            "records": len(second),
            "tree_sha256": tree_digest(second_paths, args.root / "worker_outputs"),
        },
        "agreement": {
            "matches": len(agreements),
            "disagreements": len(disagreements),
            "rate": len(agreements) / len(first),
        },
        "outputs": {
            "agreements": {"path": str(agreements_path), "sha256": sha256(agreements_path)},
            "disagreements": {"path": str(disagreements_path), "sha256": sha256(disagreements_path)},
            "adjudication_system": {"path": str(system_path), "sha256": sha256(system_path)},
            "adjudication_batches": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
        },
    }
    atomic_json(args.root / "pass_agreement_manifest.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def expected_odc_label(row: dict, codebook: dict) -> str:
    acronym_to_odc = codebook["prior_taxonomy"]["acronym_to_odc"]
    odc_to_label = codebook["prior_taxonomy"]["odc_to_fault_type"]
    votes: Counter[str] = Counter()
    for acronym, count in row["source_acronym_counts"].items():
        odc = acronym_to_odc.get(acronym)
        if not odc:
            raise SystemExit(f"{row['record_id']}: unmapped acronym {acronym}")
        votes[odc_to_label[odc]] += count
    highest = max(votes.values())
    winners = [label for label, count in votes.items() if count == highest]
    return winners[0] if len(winners) == 1 else "unknown"


def cmd_freeze(args: argparse.Namespace) -> None:
    target, source_prepare, source_prepare_path = load_target(args.source_root)
    codebook = read_manifest(args.codebook)
    consensus_prepare_path = args.root / "prepare_manifest.json"
    consensus_prepare = read_manifest(consensus_prepare_path)
    if sha256(args.codebook) != consensus_prepare["inputs"]["codebook"]["sha256"]:
        raise SystemExit("codebook differs from the consensus prepare manifest")
    if sha256(source_prepare_path) != consensus_prepare["inputs"]["source_prepare_manifest"]["sha256"]:
        raise SystemExit("source prepare manifest differs from consensus preparation")
    target_info = consensus_prepare["inputs"]["target_source_ledger"]
    if sha256(Path(target_info["path"])) != target_info["sha256"]:
        raise SystemExit("target source ledger differs from consensus preparation")
    first_manifest_path = args.source_root / "classification_batches_manifest.json"
    if sha256(first_manifest_path) != source_prepare["outputs"]["batch_manifest"]["sha256"]:
        raise SystemExit("first-pass manifest differs from its frozen source preparation")
    first, _, _ = load_first_pass(args.source_root)
    second_manifest, second_manifest_path = batch_manifest(args.root, "classification_batches_manifest.json")
    if sha256(second_manifest_path) != consensus_prepare["outputs"]["batch_manifest"]["sha256"]:
        raise SystemExit("second-pass manifest differs from consensus preparation")
    second, second_paths = load_outputs(second_manifest)
    expected_text_ids = {
        row["record_id"] for row in target
        if row["mechanism_route"] == "independent_text_classification"
    }
    if len(expected_text_ids) != 4568 or set(first) != expected_text_ids or set(second) != expected_text_ids:
        raise SystemExit("both blind passes must exactly cover the 4,568 target text records")
    disagreements = {record_id for record_id in first if first[record_id]["label"] != second[record_id]["label"]}
    pass_agreement_path = args.root / "pass_agreement_manifest.json"
    pass_agreement = read_manifest(pass_agreement_path)
    if sha256(first_manifest_path) != pass_agreement["first_pass"]["manifest"]["sha256"]:
        raise SystemExit("first-pass manifest differs from the pass-agreement freeze")
    if sha256(second_manifest_path) != pass_agreement["second_pass"]["manifest"]["sha256"]:
        raise SystemExit("second-pass manifest differs from the pass-agreement freeze")
    adjudication_manifest, adjudication_manifest_path = batch_manifest(args.root, "adjudication_batches_manifest.json")
    if sha256(adjudication_manifest_path) != pass_agreement["outputs"]["adjudication_batches"]["sha256"]:
        raise SystemExit("adjudication manifest differs from the pass-agreement freeze")
    adjudicated, adjudication_paths = load_outputs(adjudication_manifest)
    if set(adjudicated) != disagreements:
        raise SystemExit("adjudications do not cover every pass disagreement exactly")
    final_text = {
        record_id: (adjudicated[record_id] if record_id in disagreements else second[record_id])
        for record_id in first
    }
    frozen: list[dict] = []
    odc_checked = security_checked = 0
    for source in target:
        row = dict(source)
        if source["mechanism_route"] == "independent_text_classification":
            row["fault_type"] = final_text[source["record_id"]]
        else:
            expected = expected_odc_label(source, codebook)
            if source["fault_type"]["label"] != expected:
                raise SystemExit(f"{source['record_id']}: frozen ODC label differs from mechanical crosswalk")
            odc_checked += 1
        if row["security"] != source["security"] or row["residuality"] != source["residuality"]:
            raise SystemExit(f"{source['record_id']}: protected label changed")
        security_checked += 1
        frozen.append(row)
    ledger_path = args.root / "frozen_remediated_ledger.jsonl"
    protected_before = protected_digest(target)
    protected_after = protected_digest(frozen)
    if protected_after != protected_before:
        raise SystemExit("protected residuality/security digest changed")
    atomic_jsonl(ledger_path, frozen)
    manifest = {
        "schema": "frozen-balanced-consensus-remediated-ledger-v1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_frozen_before_final_validation_sampling": True,
        "pilot_used_only_for_protocol_development": True,
        "inputs": {
            "source_prepare_manifest": {"path": str(source_prepare_path), "sha256": sha256(source_prepare_path)},
            "consensus_prepare_manifest": {"path": str(consensus_prepare_path), "sha256": sha256(consensus_prepare_path)},
            "pass_agreement_manifest": {"path": str(pass_agreement_path), "sha256": sha256(pass_agreement_path)},
            "codebook": {"path": str(args.codebook), "sha256": sha256(args.codebook)},
        },
        "consensus": {
            "text_records": len(first),
            "pass_agreements": len(first) - len(disagreements),
            "pass_disagreements_adjudicated": len(disagreements),
            "unresolved": 0,
            "second_pass_tree_sha256": tree_digest(second_paths, args.root / "worker_outputs"),
            "adjudication_tree_sha256": tree_digest(adjudication_paths, args.root / "adjudication_outputs"),
        },
        "preservation": {
            "inherited_residuality_modified": False,
            "security_labels_preserved": security_checked,
            "pyresbugs_odc_labels_mechanically_verified_and_preserved": odc_checked,
            "protected_fields_sha256_before": protected_before,
            "protected_fields_sha256_after": protected_after,
        },
        "population": {
            "n": len(frozen),
            "strata": target_counts(frozen),
            "mechanism_routes": dict(sorted(Counter(row["mechanism_route"] for row in frozen).items())),
            "fault_type_distribution": dict(sorted(Counter(row["fault_type"]["label"] for row in frozen).items())),
            "security_distribution": dict(sorted(Counter(row["security"]["label"] for row in frozen).items())),
        },
        "ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)},
    }
    atomic_json(args.root / "remediated_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--codebook", type=Path, default=CODEBOOK)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    prepare.set_defaults(func=cmd_prepare)

    status = sub.add_parser("status")
    status.add_argument("--manifest-name", default="classification_batches_manifest.json")
    status.set_defaults(func=cmd_status)

    validate = sub.add_parser("validate-batch")
    validate.add_argument("batch", type=Path)
    validate.set_defaults(func=cmd_validate_batch)

    adjudication = sub.add_parser("prepare-adjudication")
    adjudication.add_argument("--chunk-size", type=int, default=ADJUDICATION_CHUNK_SIZE)
    adjudication.set_defaults(func=cmd_prepare_adjudication)

    freeze = sub.add_parser("freeze")
    freeze.set_defaults(func=cmd_freeze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
