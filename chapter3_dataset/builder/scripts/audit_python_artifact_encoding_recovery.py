#!/usr/bin/env python3
"""Audit exact Python matches recoverable from artifact quote encoding.

This is deliberately a read-only diagnostic for a completed or bounded static
metric run.  It never changes prepared requests, source caches, baseline
outputs, or canonical selections.  The only write is the requested JSON
report.  Recovery evidence is exact: a reversible RFC-4180-style quote
undoubling followed by either exact normalized tokens or an exact Python AST
fingerprint with only docstring indentation canonicalized.  Candidate order,
rank, proximity, and fuzzy similarity are never used.
"""

from __future__ import annotations

import argparse
import ast
import copy
import glob
import inspect
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
import pyarrow.parquet as pq

from custom_static_metrics import (
    EXPERIMENT,
    canonical_name,
    clean,
    normalized_python_tokens,
    python_candidates,
    requested_class_hint,
    sha256_bytes,
    sha256_file,
    simple_name,
    source_material_for_record,
)


SCRIPT = Path(__file__).resolve()
ENGINE = SCRIPT.with_name("custom_static_metrics.py")
CONTRACT = EXPERIMENT / "config/paper_metric_union.yaml"
SEMANTICS = EXPERIMENT / "config/source_metric_semantics.yaml"
NORMALIZATION_ID = "python_rfc4180_quote_undouble_ast_docstring_prefix_v2"
SOURCE_CACHE_MAX_ENTRIES = 8
PREFIX_MIN_TOKENS = 20
PREFIX_MIN_NONSPACE_CHARACTERS = 80


def atomic_json(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def expand_paths(values: Sequence[str], suffix: str) -> list[Path]:
    result: set[Path] = set()
    for value in values:
        path = Path(value)
        if path.is_dir():
            result.update(path.rglob(f"*{suffix}"))
        else:
            result.update(Path(item) for item in glob.glob(value))
    return sorted(path.resolve() for path in result if path.is_file())


def metric_records(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
        if path.suffix == ".parquet":
            yield from pd.read_parquet(path).fillna("").to_dict(orient="records")
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object")
                yield value


def reversible_quote_undouble(source: str) -> tuple[str | None, str]:
    """Reverse one all-field CSV quote-doubling layer with a round-trip proof."""
    runs = list(re.finditer(r'"+', source))
    if not runs:
        return None, "no_double_quote_encoding_evidence"
    if any(len(match.group(0)) % 2 for match in runs):
        return None, "quote_runs_not_uniformly_even"
    decoded = re.sub(
        r'"+', lambda match: '"' * (len(match.group(0)) // 2), source,
    )
    if decoded.replace('"', '""') != source:
        return None, "quote_undoubling_roundtrip_failed"
    return decoded, "reversible_quote_undoubling_roundtrip"


def python_ast_fingerprint(node: ast.AST) -> str:
    """Exact AST fingerprint under the frozen snippet/docstring convention.

    Python AST function nodes include decorators even though the source segment
    used by the baseline entity matcher starts at ``def``.  Decorators are
    consequently omitted on both sides.  Only attached docstring indentation
    is canonicalized with ``inspect.cleandoc``; executable nodes, signatures,
    annotations, literal values, and nested declarations remain exact.
    """
    normalized = copy.deepcopy(node)
    for item in ast.walk(normalized):
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            item.decorator_list = []
        body = getattr(item, "body", None)
        if (
            isinstance(body, list) and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body[0].value.value = inspect.cleandoc(body[0].value.value)
    return ast.dump(normalized, annotate_fields=True, include_attributes=False)


def request_records(paths: Sequence[Path], needed: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    required = {
        "extraction_request_id", "row_id", "language", "source_scope",
        "function_name", "fixed_function_name", "method_name", "entity_name",
        "entity_qualified_name", "fixed_entity_qualified_name", "class_name",
        "fixed_class_name", "enclosing_class_qualified_name",
        "fixed_enclosing_class_qualified_name", "faulty_code", "fixed_code",
        "entity_source", "snippet", "candidate_path", "fixed_candidate_path",
        "cache_path", "source_file", "source_path", "source_cache_path",
        "cached_source_path", "faulty_source_path", "fixed_source_file",
        "fixed_source_path", "fixed_cache_path", "fixed_source_cache_path",
        "fixed_cached_source_path", "faulty_file_source", "file_source",
        "full_source", "source_text", "source_code", "fixed_file_source",
        "fixed_full_source", "file_source_fixed",
    }
    for path in paths:
        available = set(pq.read_schema(path).names)
        frame = pd.read_parquet(path, columns=sorted(required & available)).fillna("")
        if "extraction_request_id" not in frame:
            raise ValueError(f"request shard lacks extraction_request_id: {path}")
        selected = frame[frame.extraction_request_id.astype(str).isin(needed)]
        for row in selected.to_dict(orient="records"):
            request_id = str(row["extraction_request_id"])
            if request_id in result:
                raise ValueError(f"duplicate prepared request ID: {request_id}")
            result[request_id] = row
    return result


def request_source_group_key(
    request: Mapping[str, Any], side: str, request_id: str,
) -> tuple[str, str]:
    """Group requests by source locator so the bounded AST cache is effective."""
    columns = (
        (
            "fixed_source_file", "fixed_source_path", "fixed_cache_path",
            "fixed_source_cache_path", "fixed_cached_source_path",
        )
        if side == "fixed"
        else (
            "source_file", "source_path", "cache_path", "source_cache_path",
            "cached_source_path", "faulty_source_path",
        )
    )
    locator = next((clean(request.get(column)) for column in columns if clean(request.get(column))), "")
    if not locator:
        # Embedded full-file inputs are uncommon in production. Hash their
        # content rather than using it as a potentially huge sort key.
        full_columns = (
            ("fixed_file_source", "fixed_full_source", "file_source_fixed")
            if side == "fixed"
            else ("faulty_file_source", "file_source", "full_source", "source_text", "source_code")
        )
        embedded = next((clean(request.get(column)) for column in full_columns if clean(request.get(column))), "")
        locator = "embedded:" + sha256_bytes(
            embedded.encode("utf-8", errors="surrogatepass")
        ) if embedded else "unavailable:"
    return locator, request_id


def requested_name(record: Mapping[str, Any], side: str) -> str:
    if side == "fixed":
        value = (
            record.get("fixed_function_name") or record.get("function_name")
            or record.get("method_name") or record.get("entity_name")
        )
    else:
        value = record.get("function_name") or record.get("method_name") or record.get("entity_name")
    return simple_name(value)


def requested_qualified(record: Mapping[str, Any], side: str) -> str:
    value = (
        record.get("fixed_entity_qualified_name") if side == "fixed"
        else record.get("entity_qualified_name")
    )
    return canonical_name(value)


def requested_class(record: Mapping[str, Any], side: str) -> str:
    if side == "fixed":
        value = (
            record.get("fixed_class_name")
            or record.get("fixed_enclosing_class_qualified_name")
            or record.get("enclosing_class_qualified_name")
            or record.get("class_name")
        )
        explicit = canonical_name(value)
        if explicit:
            return explicit
        qualified = requested_qualified(record, side)
        return qualified.rsplit(".", 1)[0] if "." in qualified else ""
    return requested_class_hint(record)


def exact_name_scope_match(
    candidate: Any, *, simple: str, qualified: str, enclosing_class: str,
) -> bool:
    """Require exact, case-sensitive declaration identity evidence.

    Python file candidates do not carry their importable module prefix. A
    recorded module-qualified name is accepted only when it ends in the exact
    in-file qualified declaration (on a dot boundary). Class hints follow the
    same rule. This is deterministic namespace reconciliation, not fuzzy or
    suffix-name matching.
    """
    if not simple or candidate.simple_name != simple:
        return False
    candidate_q = canonical_name(candidate.qualified_name)
    candidate_class = canonical_name(candidate.class_qualified_name)
    if qualified and not (
        candidate_q == qualified or qualified.endswith("." + candidate_q)
    ):
        return False
    if enclosing_class and not (
        candidate_class == enclosing_class
        or (
            candidate_class
            and enclosing_class.endswith("." + candidate_class)
        )
    ):
        return False
    return True


def audit_candidate(
    output: Mapping[str, Any], request: Mapping[str, Any], side: str,
    source_cache: dict[tuple[str, str], tuple[list[Any] | None, str]],
) -> dict[str, Any]:
    request_id = str(output.get("extraction_request_id") or "")
    snippet_column = "fixed_code" if side == "fixed" else "faulty_code"
    raw_snippet = clean(request.get(snippet_column))
    decoded, transform_status = reversible_quote_undouble(raw_snippet)
    base = {
        "row_id": str(output.get("row_id") or ""),
        "source_side": side,
        "parent_extraction_request_id": request_id,
        "language": str(output.get("language") or ""),
        "baseline_entity_match_status": str(output.get("entity_match_status") or ""),
        "baseline_entity_match_evidence": str(output.get("entity_match_evidence") or ""),
        "normalization_id": NORMALIZATION_ID,
        "normalization_status": transform_status,
        "raw_snippet_sha256": sha256_bytes(raw_snippet.encode("utf-8", errors="surrogatepass")),
        "decoded_snippet_sha256": (
            sha256_bytes(decoded.encode("utf-8", errors="surrogatepass")) if decoded is not None else None
        ),
        "requested_simple_name": requested_name(request, side),
        "requested_qualified_name": requested_qualified(request, side),
        "requested_class_hint": requested_class(request, side),
        "candidate_path": str(
            request.get("fixed_candidate_path") if side == "fixed"
            else request.get("candidate_path") or ""
        ),
    }
    if decoded is None:
        return {**base, "recovery_status": "normalization_not_applicable"}

    material = source_material_for_record(request, side, "python")
    source, scope = material.text, material.scope
    retrieval_status, locator = material.retrieval_status, material.locator
    source_sha = sha256_bytes(material.raw_bytes) if material.present else ""
    expected_sha = str(output.get("source_sha256") or "")
    base.update({
        "source_scope": scope, "source_retrieval_status": retrieval_status,
        "source_input_locator": locator, "source_sha256": source_sha or None,
        "baseline_source_sha256": expected_sha or None,
    })
    if not material.present or scope != "full_file":
        return {**base, "recovery_status": "full_source_unavailable"}
    expected_locator = str(output.get("source_input_locator") or "")
    base["baseline_source_input_locator"] = expected_locator or None
    if not expected_sha or not expected_locator:
        return {**base, "recovery_status": "baseline_source_identity_missing"}
    if source_sha != expected_sha:
        return {**base, "recovery_status": "source_hash_changed_since_baseline"}
    if str(Path(locator).resolve()) != str(Path(expected_locator).resolve()):
        return {**base, "recovery_status": "source_locator_changed_since_baseline"}

    cache_key = (locator, source_sha)
    if cache_key not in source_cache:
        try:
            tree = ast.parse(source, type_comments=True)
            source_cache[cache_key] = (
                python_candidates(
                    tree, source, source_bytes=material.raw_bytes,
                    source_encoding=material.encoding,
                ),
                "ok",
            )
        except (SyntaxError, ValueError, TypeError) as exc:
            source_cache[cache_key] = (None, f"{type(exc).__name__}: {exc}")
        # Candidate objects retain complete ASTs.  The full population contains
        # many thousands of distinct files, so an unbounded cache grows by
        # gigabytes and makes the otherwise streaming recovery unsafe.  FIFO
        # eviction changes only reuse/performance, never matching semantics.
        while len(source_cache) > SOURCE_CACHE_MAX_ENTRIES:
            source_cache.pop(next(iter(source_cache)))
    candidates, parse_status = source_cache[cache_key]
    base["source_parse_status"] = parse_status
    if candidates is None:
        return {**base, "recovery_status": "source_parse_error"}

    target_name = base["requested_simple_name"]
    target_qualified = base["requested_qualified_name"]
    target_class = base["requested_class_hint"]
    if not target_name:
        return {**base, "recovery_status": "requested_name_missing"}
    snippet_tokens = normalized_python_tokens(decoded)
    token_matches = [
        candidate for candidate in candidates
        if exact_name_scope_match(
            candidate, simple=target_name, qualified=target_qualified,
            enclosing_class=target_class,
        )
        and snippet_tokens
        and snippet_tokens in {candidate.normalized_full, candidate.normalized_body}
    ]
    base["exact_token_candidate_count"] = len(token_matches)
    if len(token_matches) == 1:
        candidate = token_matches[0]
        evidence = "reversible_quote_undoubling+exact_normalized_tokens+requested_name"
        return {
            **base, "recovery_status": "recovered_unique_exact",
            "recovery_mode": "exact_normalized_tokens",
            "recovery_evidence": evidence,
            "recovered_entity_qualified_name": candidate.qualified_name,
            "recovered_enclosing_class_qualified_name": candidate.class_qualified_name,
            "recovered_entity_start_line": candidate.start_line,
            "recovered_entity_end_line": candidate.end_line,
            "recovered_entity_start_byte": candidate.start_byte,
            "recovered_entity_end_byte": candidate.end_byte,
        }
    if len(token_matches) > 1:
        return {**base, "recovery_status": "duplicate_exact_token_candidates"}

    # Some legacy Python artifacts truncate a method immediately before a
    # nested declaration.  A long, exact declaration-prefix may identify the
    # authoritative source entity, but only under the same exact name/class
    # constraints and only when unique. This is an overlay identification rule,
    # never a claim that the artifact contains the complete entity.
    nonspace_characters = len(re.sub(r"\s+", "", decoded))
    prefix_matches = [
        candidate for candidate in candidates
        if exact_name_scope_match(
            candidate, simple=target_name, qualified=target_qualified,
            enclosing_class=target_class,
        )
        and len(snippet_tokens) >= PREFIX_MIN_TOKENS
        and nonspace_characters >= PREFIX_MIN_NONSPACE_CHARACTERS
        and len(snippet_tokens) < len(candidate.normalized_authoritative)
        and candidate.normalized_authoritative[:len(snippet_tokens)] == snippet_tokens
    ]
    base.update({
        "prefix_token_count": len(snippet_tokens),
        "prefix_nonspace_character_count": nonspace_characters,
        "exact_prefix_candidate_count": len(prefix_matches),
        "prefix_min_tokens": PREFIX_MIN_TOKENS,
        "prefix_min_nonspace_characters": PREFIX_MIN_NONSPACE_CHARACTERS,
    })
    if len(prefix_matches) == 1:
        candidate = prefix_matches[0]
        return {
            **base, "recovery_status": "recovered_unique_exact",
            "recovery_mode": "exact_prefix_of_authoritative_entity",
            "recovery_evidence": (
                "reversible_quote_undoubling+"
                "exact_prefix_of_authoritative_entity+requested_name"
            ),
            "recovered_entity_qualified_name": candidate.qualified_name,
            "recovered_enclosing_class_qualified_name": candidate.class_qualified_name,
            "recovered_entity_start_line": candidate.start_line,
            "recovered_entity_end_line": candidate.end_line,
            "recovered_entity_start_byte": candidate.start_byte,
            "recovered_entity_end_byte": candidate.end_byte,
        }
    if len(prefix_matches) > 1:
        return {**base, "recovery_status": "duplicate_exact_prefix_candidates"}

    try:
        snippet_tree = ast.parse(decoded, type_comments=True)
        snippet_candidates = [
            candidate for candidate in python_candidates(snippet_tree, decoded)
            if exact_name_scope_match(
                candidate, simple=target_name, qualified=target_qualified,
                enclosing_class=target_class,
            )
        ]
    except (SyntaxError, ValueError, TypeError) as exc:
        return {
            **base, "recovery_status": "decoded_snippet_parse_error",
            "decoded_snippet_parse_status": f"{type(exc).__name__}: {exc}",
        }
    base["decoded_requested_entity_count"] = len(snippet_candidates)
    if len(snippet_candidates) != 1:
        return {**base, "recovery_status": "decoded_snippet_entity_not_unique"}
    fingerprint = python_ast_fingerprint(snippet_candidates[0].node)
    ast_matches = [
        candidate for candidate in candidates
        if exact_name_scope_match(
            candidate, simple=target_name, qualified=target_qualified,
            enclosing_class=target_class,
        )
        and python_ast_fingerprint(candidate.node) == fingerprint
    ]
    base["exact_ast_candidate_count"] = len(ast_matches)
    if len(ast_matches) == 1:
        candidate = ast_matches[0]
        evidence = (
            "reversible_quote_undoubling+exact_python_ast+"
            "docstring_cleandoc+requested_name"
        )
        return {
            **base, "recovery_status": "recovered_unique_exact",
            "recovery_mode": "exact_python_ast_docstring_cleandoc",
            "recovery_evidence": evidence,
            "recovered_entity_qualified_name": candidate.qualified_name,
            "recovered_enclosing_class_qualified_name": candidate.class_qualified_name,
            "recovered_entity_start_line": candidate.start_line,
            "recovered_entity_end_line": candidate.end_line,
            "recovered_entity_start_byte": candidate.start_byte,
            "recovered_entity_end_byte": candidate.end_byte,
        }
    return {
        **base,
        "recovery_status": (
            "duplicate_exact_ast_candidates" if ast_matches else "decoded_no_exact_match"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-shards", nargs="+", required=True)
    parser.add_argument("--metric-shards", nargs="+", required=True)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--eligible-status", action="append", default=[],
        help="Baseline status to audit (default: ambiguous_entity only)",
    )
    args = parser.parse_args(argv)
    eligible_statuses = set(args.eligible_status or ["ambiguous_entity"])
    metric_paths = expand_paths(args.metric_shards, ".jsonl")
    metric_paths += [
        path for path in expand_paths(args.metric_shards, ".parquet")
        if path not in metric_paths
    ]
    request_paths = expand_paths(args.request_shards, ".parquet")
    if not metric_paths or not request_paths:
        parser.error("no metric or request shards matched")

    rows_with_exact: set[str] = set()
    eligible_outputs: list[dict[str, Any]] = []
    metric_rows = 0
    status_counts: Counter[str] = Counter()
    for output in metric_records(metric_paths):
        metric_rows += 1
        if str(output.get("source_side") or "faulty") != args.source_side:
            raise ValueError("metric output source side differs from --source-side")
        status = str(output.get("entity_match_status") or "")
        language = str(output.get("language") or "").lower()
        status_counts[f"{language}:{status}"] += 1
        row_id = str(output.get("row_id") or "")
        if status == "matched_exact":
            rows_with_exact.add(row_id)
        if language == "python" and status in eligible_statuses:
            eligible_outputs.append(output)

    eligible_before_row_guard = len(eligible_outputs)
    eligible_outputs = [
        output for output in eligible_outputs
        if str(output.get("row_id") or "") not in rows_with_exact
    ]
    needed = {str(output.get("extraction_request_id") or "") for output in eligible_outputs}
    requests = request_records(request_paths, needed)
    missing = sorted(needed - set(requests))
    if missing:
        raise ValueError(f"{len(missing)} eligible outputs lack prepared requests: {missing[:10]}")

    eligible_outputs.sort(key=lambda output: request_source_group_key(
        requests[str(output["extraction_request_id"])], args.source_side,
        str(output["extraction_request_id"]),
    ))

    source_cache: dict[tuple[str, str], tuple[list[Any] | None, str]] = {}
    records = [
        audit_candidate(output, requests[str(output["extraction_request_id"])], args.source_side, source_cache)
        for output in eligible_outputs
    ]
    recovery_counts = Counter(str(record["recovery_status"]) for record in records)
    evidence_counts = Counter(
        str(record.get("recovery_evidence") or "") for record in records
        if record.get("recovery_evidence")
    )
    recovered_identities = Counter(
        (
            str(record.get("row_id") or ""),
            str(record.get("source_input_locator") or ""),
            str(record.get("source_sha256") or ""),
            str(record.get("recovered_entity_qualified_name") or ""),
            int(record.get("recovered_entity_start_byte") or 0),
            int(record.get("recovered_entity_end_byte") or 0),
        )
        for record in records if record["recovery_status"] == "recovered_unique_exact"
    )
    report = {
        "schema_version": 1,
        "engine": "audit_python_artifact_encoding_recovery",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only_audit": True,
        "baseline_run_complete": False,
        "source_side": args.source_side,
        "normalization_id": NORMALIZATION_ID,
        "selection_policy": (
            "Audit only Python rows with no matched_exact baseline candidate. Reverse exactly "
            "one quote-doubling layer only when re-doubling is byte-identical. Accept only one "
            "requested-name entity by exact normalized tokens, exact AST fingerprint with "
            "docstring indentation canonicalized, or a unique exact authoritative-declaration "
            f"prefix of at least {PREFIX_MIN_TOKENS} tokens and "
            f"{PREFIX_MIN_NONSPACE_CHARACTERS} nonspace characters. Never use fuzzy similarity, candidate rank, "
            "path order, or first/last selection."
        ),
        "metric_rows_audited": metric_rows,
        "baseline_status_counts": dict(sorted(status_counts.items())),
        "eligible_python_candidate_rows": len(records),
        "eligible_python_canonical_rows": len({record["row_id"] for record in records}),
        "rows_excluded_because_another_candidate_matched_exact": (
            eligible_before_row_guard - len(records)
        ),
        "recovery_status_counts": dict(sorted(recovery_counts.items())),
        "recovery_evidence_counts": dict(sorted(evidence_counts.items())),
        "recovered_unique_exact_candidates": recovery_counts["recovered_unique_exact"],
        "recovered_unique_exact_canonical_rows": len({
            record["row_id"] for record in records
            if record["recovery_status"] == "recovered_unique_exact"
        }),
        "duplicate_recovered_identity_count": sum(
            count > 1 for count in recovered_identities.values()
        ),
        "unique_source_files_parsed": len({
            (record.get("source_input_locator"), record.get("source_sha256"))
            for record in records
            if record.get("source_input_locator") and record.get("source_sha256")
        }),
        "source_candidate_cache_max_entries": SOURCE_CACHE_MAX_ENTRIES,
        "prefix_min_tokens": PREFIX_MIN_TOKENS,
        "prefix_min_nonspace_characters": PREFIX_MIN_NONSPACE_CHARACTERS,
        "inputs": {
            "request_shards": [
                {"path": str(path), "sha256": sha256_file(path)} for path in request_paths
            ],
            "metric_shards": [
                {"path": str(path), "sha256": sha256_file(path)} for path in metric_paths
            ],
        },
        "implementation": {str(SCRIPT): sha256_file(SCRIPT)},
        "frozen_extractor": {str(ENGINE): sha256_file(ENGINE)},
        "contracts": {
            str(CONTRACT): sha256_file(CONTRACT), str(SEMANTICS): sha256_file(SEMANTICS),
        },
        "records": records,
    }
    atomic_json(report, args.report.resolve())
    print(json.dumps({
        "report": str(args.report.resolve()), "metric_rows_audited": metric_rows,
        "eligible_python_candidate_rows": len(records),
        "recovered_unique_exact_candidates": recovery_counts["recovered_unique_exact"],
        "recovery_status_counts": dict(sorted(recovery_counts.items())),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
