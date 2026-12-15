#!/usr/bin/env python3
"""Cut the prompt set into agent-sized batches and track what is already done.

Same requests build_prompts.py exports for vLLM, packaged for an annotator that
reads files instead of an OpenAI endpoint: one system prompt per batch (records
are grouped by the facet set they are asked for, so the batch has exactly one)
plus the rendered user messages.

Batches are drawn from a fixed shuffle, so any prefix of them is a random
sample of the corpus rather than whatever happened to sort first -- a
half-finished campaign still yields an unbiased distribution.

    python3 agent_batch.py split --size 60
    python3 agent_batch.py status
    python3 agent_batch.py audit
    python3 agent_batch.py reconcile --previous-prompts <snapshot>.jsonl
    python3 agent_batch.py validate data/agent_batches/<batch>.json
    python3 agent_batch.py validate data/agent_batches/<batch>.json --promote
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

BATCHES = Path("data/agent_batches")
LABELS = Path("labels/agent")
STAGING = LABELS / "staging"
SEED = 20260806
FACETS = ("fault_type", "security")
CONFIDENCE = {"high", "medium", "low"}
SOURCES = {"commit_message", "issue", "pull_request", "description", "advisory"}
SECTION_RE = re.compile(
    r"(?:^|\n)## (commit_message|issue|advisory)([^\n]*\n.*?)"
    r"(?=\n## (?:commit_message|issue|advisory)(?:[^\n]*)\n|"
    r"\nClassify this record now|\Z)",
    re.DOTALL,
)


def label_paths() -> list[Path]:
    """Batch outputs only; campaign sidecars are not completed assignments."""
    return sorted(path for path in LABELS.glob("b*.jsonl") if path.is_file())


def done_ids() -> set[str]:
    """record_ids already labelled, so a re-split resumes instead of repeating."""
    ids = set()
    for path in label_paths():
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    ids.add(json.loads(line)["record_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return ids


def batch_name(number: int, facets: tuple[str, ...], rows: list[dict]) -> str:
    """Return a stable name that cannot alias a different batch after resume.

    Numeric-only names are unsafe because ``split`` removes completed records
    before reshuffling.  The next split can therefore reuse ``b0010`` for a
    different set of commits while ``labels/agent/b0010.jsonl`` still contains
    valid work from the earlier split.  Including the assignment digest makes
    an existing output path mean the same record sequence every time.
    """
    assignment = {
        "facets": list(facets),
        "record_ids": [row["record_id"] for row in rows],
    }
    encoded = json.dumps(assignment, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    return f"b{number:04d}_{digest}"


def cmd_split(args: argparse.Namespace) -> int:
    rows = [json.loads(l) for l in args.prompts.open(encoding="utf-8") if l.strip()]
    done = done_ids()
    todo = [r for r in rows if r["record_id"] not in done]
    random.Random(SEED).shuffle(todo)

    BATCHES.mkdir(parents=True, exist_ok=True)
    LABELS.mkdir(parents=True, exist_ok=True)
    STAGING.mkdir(parents=True, exist_ok=True)
    for stale in BATCHES.glob("*.json"):
        stale.unlink()

    # One system prompt per batch: group first, then cut.  The only two groups
    # are mechanism plus security, and PyResBugs security-only records whose
    # fault type comes from the dataset column.
    groups: dict[tuple[str, ...], list[dict]] = {}
    for r in todo:
        groups.setdefault(tuple(r["facets"]), []).append(r)

    chunks = []
    for facets, rows_g in sorted(groups.items()):
        system = rows_g[0]["messages"][0]["content"]
        for i in range(0, len(rows_g), args.size):
            chunks.append((facets, system, rows_g[i:i + args.size]))
    # Grouping put every PyResBugs batch before every other one, which would
    # make the first wave 3,107 python residual records and nothing else.
    # Shuffling the cut batches restores the property that any prefix of the
    # numbering is a sample of the whole corpus.
    random.Random(SEED).shuffle(chunks)

    written = Counter()
    for n, (facets, system, chunk) in enumerate(chunks):
        name = batch_name(n, facets, chunk)
        path = BATCHES / f"{name}.json"
        path.write_text(json.dumps({
            "batch_id": name,
            "facets": list(facets),
            # Workers cannot publish directly.  The coordinator validates this
            # file, then atomically moves it one directory up for done_ids()
            # and report_labels.py to count it.
            "output": str(STAGING / f"{name}.jsonl"),
            "system": system,
            "records": [{"record_id": r["record_id"],
                         "user": r["messages"][1]["content"]} for r in chunk],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        written[facets] += len(chunk)
    n = len(chunks)

    print(f"{len(rows)} requests, {len(done)} already labelled, {len(todo)} to go")
    for facets, count in written.items():
        print(f"  {count:6} records asked for {', '.join(facets)}")
    print(f"{n} batches of <= {args.size} in {BATCHES}/")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    prompt_ids = {
        json.loads(line)["record_id"]
        for line in args.prompts.open(encoding="utf-8") if line.strip()
    }
    total = len(prompt_ids)
    done = done_ids()
    covered = prompt_ids & done
    labels = Counter()
    conf = Counter()
    for path in label_paths():
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            try:
                lab = json.loads(line)
            except json.JSONDecodeError:
                continue
            if lab.get("record_id") not in prompt_ids:
                continue
            for facet in FACETS:
                entry = lab.get(facet)
                if isinstance(entry, dict):
                    labels[(facet, entry.get("label"))] += 1
                    conf[(facet, entry.get("confidence"))] += 1
    pending = 0
    for path in BATCHES.glob("*.json"):
        try:
            batch = json.loads(path.read_text(encoding="utf-8"))
            ids = {row["record_id"] for row in batch["records"]}
        except (json.JSONDecodeError, KeyError, TypeError):
            pending += 1
            continue
        pending += bool(ids - done)
    print(f"{len(covered)}/{total} records labelled "
          f"({100 * len(covered) / max(total, 1):.1f}%), "
          f"{pending} batches still without an output file")
    for facet in FACETS:
        rows = sorted(((v, k[1]) for k, v in labels.items() if k[0] == facet), reverse=True)
        print(f"  {facet}: " + ", ".join(f"{name} {count}" for count, name in rows))
    return 0


def codebook_vocab() -> dict[str, set[str]]:
    codebook = json.loads(Path("codebook.json").read_text(encoding="utf-8"))
    return {facet: set(codebook["facets"][facet]["labels"])
            for facet in FACETS}


def validate_result(result: object, record: dict, facets: tuple[str, ...],
                    vocab: dict[str, set[str]], prefix: str) -> list[str]:
    """Validate one codebook result against the exact prompt it answered."""
    errors: list[str] = []
    if not isinstance(result, dict):
        return [f"{prefix}: result is not an object"]
    expected_id = record.get("record_id")
    actual_id = result.get("record_id")
    if actual_id != expected_id:
        errors.append(f"{prefix}: record_id {actual_id!r} != {expected_id!r}")
    expected_keys = {"record_id", *facets}
    if set(result) != expected_keys:
        errors.append(f"{prefix}: keys {sorted(result)} != {sorted(expected_keys)}")

    user = str(record.get("user") or "")
    sections = {name: text for name, text in SECTION_RE.findall(user)}
    for facet in facets:
        entry = result.get(facet)
        if not isinstance(entry, dict):
            errors.append(f"{prefix}/{facet}: entry is not an object")
            continue
        expected_entry_keys = {
            "label", "confidence", "evidence_quote", "evidence_source", "rationale"
        }
        if facet == "security":
            expected_entry_keys.add("cve_ids")
        if set(entry) != expected_entry_keys:
            errors.append(
                f"{prefix}/{facet}: keys {sorted(entry)} != {sorted(expected_entry_keys)}"
            )
        label = entry.get("label")
        confidence = entry.get("confidence")
        quote = entry.get("evidence_quote")
        source = entry.get("evidence_source")
        rationale = entry.get("rationale")
        if label not in vocab[facet]:
            errors.append(f"{prefix}/{facet}: label {label!r} is outside the codebook")
        if confidence not in CONFIDENCE:
            errors.append(f"{prefix}/{facet}: invalid confidence {confidence!r}")
        if not isinstance(rationale, str) or not rationale.strip():
            errors.append(f"{prefix}/{facet}: rationale is missing")
        elif len(re.findall(r"\S+", rationale)) > 25:
            errors.append(f"{prefix}/{facet}: rationale exceeds 25 words")
        if label == "unknown":
            if quote is not None or source is not None:
                errors.append(f"{prefix}/{facet}: unknown must have null quote/source")
        else:
            if not isinstance(quote, str) or not quote or quote not in user:
                errors.append(f"{prefix}/{facet}: quote is not a verbatim substring")
            if source not in SOURCES:
                errors.append(f"{prefix}/{facet}: invalid evidence source {source!r}")
            elif isinstance(quote, str) and quote:
                section_name = "issue" if source == "pull_request" else source
                section = sections.get(section_name)
                if section is not None and quote not in section:
                    errors.append(
                        f"{prefix}/{facet}: quote is not in the declared {source} section"
                    )
        if facet == "security" and "cve_ids" in entry:
            cves = entry["cve_ids"]
            if not isinstance(cves, list) or not all(isinstance(cve, str) for cve in cves):
                errors.append(f"{prefix}/{facet}: cve_ids must be a string list")
    return errors


def validate_batch(batch_path: Path, output_path: Path) -> list[str]:
    """Mechanically validate one worker result against its immutable manifest."""
    errors: list[str] = []
    try:
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read batch: {exc}"]
    try:
        records = batch["records"]
        facets = tuple(batch["facets"])
    except (KeyError, TypeError) as exc:
        return [f"invalid batch manifest: missing {exc}"]
    if not facets or any(facet not in FACETS for facet in facets):
        errors.append(f"invalid facet set: {facets!r}")

    try:
        raw_lines = [line for line in output_path.read_text(encoding="utf-8").splitlines()
                     if line.strip()]
    except OSError as exc:
        return errors + [f"cannot read output: {exc}"]
    if len(raw_lines) != len(records):
        errors.append(f"line count {len(raw_lines)} != expected {len(records)}")

    vocab = codebook_vocab()
    seen: set[str] = set()
    for index, (line, record) in enumerate(zip(raw_lines, records), 1):
        prefix = f"line {index} ({record.get('record_id', '?')})"
        try:
            result = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{prefix}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(result, dict):
            errors.append(f"{prefix}: result is not an object")
            continue
        actual_id = result.get("record_id")
        if isinstance(actual_id, str) and actual_id in seen:
            errors.append(f"{prefix}: duplicate record_id")
        if isinstance(actual_id, str):
            seen.add(actual_id)
        errors.extend(validate_result(result, record, facets, vocab, prefix))
    return errors


def cmd_validate(args: argparse.Namespace) -> int:
    if args.batch is None:
        raise SystemExit("validate requires a batch manifest path")
    batch = json.loads(args.batch.read_text(encoding="utf-8"))
    output = args.output or Path(batch["output"])
    errors = validate_batch(args.batch, output)
    if errors:
        print(f"INVALID: {len(errors)} violation(s)", file=sys.stderr)
        for error in errors[:50]:
            print(f"  {error}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... {len(errors) - 50} more", file=sys.stderr)
        return 1
    print(f"valid: {output} ({len(batch['records'])} records)")
    if args.promote:
        try:
            in_staging = output.resolve().parent == STAGING.resolve()
        except OSError:
            in_staging = False
        if not in_staging:
            raise SystemExit(f"refusing to promote a non-staging path: {output}")
        destination = LABELS / output.name
        if destination.exists():
            raise SystemExit(f"refusing to overwrite validated output: {destination}")
        output.replace(destination)
        print(f"promoted: {destination}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Validate every published batch by record ID against the current prompts."""
    prompts: dict[str, tuple[dict, tuple[str, ...]]] = {}
    for line_number, line in enumerate(args.prompts.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        try:
            prompt = json.loads(line)
            record_id = prompt["record_id"]
            user = prompt["messages"][1]["content"]
            facets = tuple(prompt["facets"])
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise SystemExit(f"invalid prompt line {line_number}: {exc}")
        prompts[record_id] = ({"record_id": record_id, "user": user}, facets)

    vocab = codebook_vocab()
    errors: list[str] = []
    seen: dict[str, Path] = {}
    validated = 0
    for path in label_paths():
        for line_number, line in enumerate(path.open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            prefix = f"{path}:{line_number}"
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{prefix}: invalid JSON: {exc.msg}")
                continue
            if not isinstance(result, dict) or not isinstance(result.get("record_id"), str):
                errors.append(f"{prefix}: result has no string record_id")
                continue
            record_id = result["record_id"]
            if record_id in seen:
                errors.append(f"{prefix}: duplicate record_id already in {seen[record_id]}")
                continue
            seen[record_id] = path
            prompt = prompts.get(record_id)
            if prompt is None:
                errors.append(f"{prefix}: record_id {record_id!r} is absent from current prompts")
                continue
            record, facets = prompt
            errors.extend(validate_result(result, record, facets, vocab,
                                          f"{prefix} ({record_id})"))
            validated += 1

    multi_path = LABELS / "multi_fault_commits.jsonl"
    multi_count = 0
    multi_seen: set[str] = set()
    if multi_path.is_file():
        for line_number, line in enumerate(multi_path.open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            prefix = f"{multi_path}:{line_number}"
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{prefix}: invalid JSON: {exc.msg}")
                continue
            record_id = item.get("record_id") if isinstance(item, dict) else None
            if not isinstance(record_id, str) or record_id not in prompts:
                errors.append(f"{prefix}: unknown or missing record_id {record_id!r}")
                continue
            if record_id in multi_seen:
                errors.append(f"{prefix}: duplicate multi-fault record_id")
            multi_seen.add(record_id)
            classifications = item.get("classifications")
            if not isinstance(classifications, list) or len(classifications) < 2:
                errors.append(f"{prefix}: classifications must contain at least two faults")
                continue
            record, _ = prompts[record_id]
            user = record["user"]
            sections = {name: text for name, text in SECTION_RE.findall(user)}
            pairs: set[tuple[str, str]] = set()
            for index, classification in enumerate(classifications, 1):
                where = f"{prefix}/classifications/{index}"
                if not isinstance(classification, dict):
                    errors.append(f"{where}: classification is not an object")
                    continue
                expected = {"fault_type", "evidence_quote", "evidence_source"}
                if set(classification) != expected:
                    errors.append(f"{where}: keys {sorted(classification)} != {sorted(expected)}")
                label = classification.get("fault_type")
                quote = classification.get("evidence_quote")
                source = classification.get("evidence_source")
                if label not in vocab["fault_type"] or label == "unknown":
                    errors.append(f"{where}: invalid explicit fault_type {label!r}")
                if not isinstance(quote, str) or not quote or quote not in user:
                    errors.append(f"{where}: quote is not a verbatim substring")
                if source not in SOURCES:
                    errors.append(f"{where}: invalid evidence source {source!r}")
                elif isinstance(quote, str) and quote:
                    section_name = "issue" if source == "pull_request" else source
                    section = sections.get(section_name)
                    if section is not None and quote not in section:
                        errors.append(f"{where}: quote is not in the declared {source} section")
                pair = (str(label), str(quote))
                if pair in pairs:
                    errors.append(f"{where}: duplicate fault/quote pair")
                pairs.add(pair)
            multi_count += 1

    print(f"audited {validated} published labels against {len(prompts)} prompts")
    print(f"audited {multi_count} explicit multi-fault sidecar records")
    if errors:
        print(f"INVALID: {len(errors)} violation(s)", file=sys.stderr)
        for error in errors[:100]:
            print(f"  {error}", file=sys.stderr)
        if len(errors) > 100:
            print(f"  ... {len(errors) - 100} more", file=sys.stderr)
        return 1
    print("valid: no schema, duplicate, vocabulary, quote, or source violations")
    return 0


def prompt_fingerprints(path: Path) -> dict[str, str]:
    """Hash exactly what an agent sees, keyed by the stable representative ID."""
    fingerprints: dict[str, str] = {}
    for line_number, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        try:
            prompt = json.loads(line)
            record_id = prompt["record_id"]
            assignment = {
                "facets": prompt["facets"],
                "messages": prompt["messages"],
            }
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise SystemExit(f"invalid prompt line {line_number} in {path}: {exc}")
        encoded = json.dumps(assignment, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        fingerprints[record_id] = hashlib.sha256(encoded).hexdigest()
    return fingerprints


def result_record_id(line: str) -> str | None:
    try:
        result = json.loads(line)
    except json.JSONDecodeError:
        return None
    record_id = result.get("record_id") if isinstance(result, dict) else None
    return record_id if isinstance(record_id, str) else None


def cmd_reconcile(args: argparse.Namespace) -> int:
    """Find published labels invalidated by a refreshed evidence snapshot."""
    if args.previous_prompts is None:
        raise SystemExit("reconcile requires --previous-prompts")
    previous = prompt_fingerprints(args.previous_prompts)
    current = prompt_fingerprints(args.prompts)
    published = done_ids()

    unchanged = {rid for rid in published
                 if rid in previous and rid in current and previous[rid] == current[rid]}
    changed = {rid for rid in published
               if rid in previous and rid in current and previous[rid] != current[rid]}
    removed = published - set(current)
    unknown_origin = (published & set(current)) - set(previous)
    stale = changed | removed | unknown_origin
    pending = set(current) - published
    new_prompts = set(current) - set(previous)

    print(f"previous prompts: {len(previous)}")
    print(f"current prompts:  {len(current)} ({len(new_prompts)} new)")
    print(f"published labels: {len(published)}")
    print(f"reusable labels:  {len(unchanged)}")
    print(f"stale labels:     {len(stale)} "
          f"({len(changed)} changed, {len(removed)} removed, "
          f"{len(unknown_origin)} unknown origin)")
    print(f"pending after reconciliation: {len(pending | (stale & set(current)))}")
    if not args.apply_reconcile or not stale:
        return 0

    campaign_digest = hashlib.sha256(
        "\n".join(f"{rid}:{current[rid]}" for rid in sorted(current)).encode("utf-8")
    ).hexdigest()[:12]
    backup = LABELS / "superseded" / (
        f"{args.previous_prompts.stem}_to_{campaign_digest}"
    )
    if backup.exists():
        raise SystemExit(f"refusing to reuse reconciliation backup: {backup}")
    backup.mkdir(parents=True)

    removed_by_file: dict[str, list[str]] = {}
    for path in label_paths():
        lines = [line for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        dropped = [rid for line in lines
                   if (rid := result_record_id(line)) in stale]
        if not dropped:
            continue
        shutil.copy2(path, backup / path.name)
        kept = [line for line in lines if result_record_id(line) not in stale]
        temp = path.with_name(path.name + ".reconcile.tmp")
        temp.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        temp.replace(path)
        removed_by_file[str(path)] = dropped

    multi_path = LABELS / "multi_fault_commits.jsonl"
    if multi_path.is_file():
        lines = [line for line in multi_path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        dropped = [rid for line in lines
                   if (rid := result_record_id(line)) in stale]
        if dropped:
            shutil.copy2(multi_path, backup / multi_path.name)
            kept = [line for line in lines if result_record_id(line) not in stale]
            temp = multi_path.with_name(multi_path.name + ".reconcile.tmp")
            temp.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
            temp.replace(multi_path)
            removed_by_file[str(multi_path)] = dropped

    manifest = {
        "previous_prompts": str(args.previous_prompts),
        "current_prompts": str(args.prompts),
        "current_campaign_digest": campaign_digest,
        "unchanged": sorted(unchanged),
        "changed": sorted(changed),
        "removed": sorted(removed),
        "unknown_origin": sorted(unknown_origin),
        "removed_by_file": removed_by_file,
    }
    (backup / "reconciliation.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"recoverable originals and manifest: {backup}")
    print(f"removed {sum(len(ids) for path, ids in removed_by_file.items() if path != str(multi_path))} "
          "stale primary labels; rerun split to queue their current prompts")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["split", "status", "audit", "validate", "reconcile"])
    ap.add_argument("batch", nargs="?", type=Path,
                    help="batch manifest for the validate command")
    ap.add_argument("--prompts", type=Path, default=Path("data/prompts_augmented.jsonl"))
    ap.add_argument("--size", type=int, default=60)
    ap.add_argument("--output", type=Path,
                    help="override the output path declared by the batch")
    ap.add_argument("--promote", action="store_true",
                    help="after validation, atomically publish a staging output")
    ap.add_argument("--previous-prompts", type=Path,
                    help="prompt snapshot used by published labels")
    ap.add_argument("--apply-reconcile", action="store_true",
                    help="recoverably remove stale labels before a final re-split")
    args = ap.parse_args()
    if args.cmd == "split":
        return cmd_split(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "audit":
        return cmd_audit(args)
    if args.cmd == "reconcile":
        return cmd_reconcile(args)
    return cmd_validate(args)


if __name__ == "__main__":
    sys.exit(main())
