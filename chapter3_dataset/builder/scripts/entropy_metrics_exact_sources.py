#!/usr/bin/env python3
"""Train and score KenLM only from canonical exact entity byte spans.

This is the authoritative post-selection entropy stage.  It deliberately does
not read ``faulty_code``/``fixed_code`` from the source ledger and it never
reuses the earlier snippet-trained models.  Instead, both canonical source
tables are hash-verified, each selected full file is read from its frozen local
locator, and the parser-recorded entity byte span is checked against its
SHA-256 before normalization.  Rows without such evidence stay null with an
explicit status.

The already published repository-disjoint fold assignment is an immutable
input.  For every language/fold, a new fifth-order KenLM model is trained only
on exact fixed entities outside the held-out fold, then exact faulty and fixed
entities in the fold are scored.  All intermediate and final artifacts are
atomic and content-bound for safe resumption.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import tokenize
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
import yaml

from entropy_metrics import (
    DEFAULT_BOOST,
    DEFAULT_KENLM,
    Runtime,
    normalize_snippet,
    python_dependency_info,
    run_command,
    score_side,
    sha256_file,
    validate_runtime,
    write_corpus,
)


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
NORMALIZER_SCRIPT = SCRIPT.with_name("entropy_metrics.py")
DEFAULT_FAULTY = EXPERIMENT / "data/processed/canonical_source_metrics_faulty.parquet"
DEFAULT_FIXED = EXPERIMENT / "data/processed/canonical_source_metrics_fixed.parquet"
DEFAULT_FAULTY_MANIFEST = EXPERIMENT / "manifests/canonical_source_metrics_faulty.json"
DEFAULT_FIXED_MANIFEST = EXPERIMENT / "manifests/canonical_source_metrics_fixed.json"
DEFAULT_FOLDS = EXPERIMENT / "data/interim/entropy_metrics/fold_assignments.parquet"
DEFAULT_SEMANTICS = EXPERIMENT / "config/entropy_metric_semantics.yaml"
DEFAULT_PIPELINE = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
DEFAULT_ASSEMBLY = EXPERIMENT / "config/final_dataset_assembly.yaml"
DEFAULT_WORK = EXPERIMENT / "data/production/entropy_exact_sources"
DEFAULT_OUTPUT = EXPERIMENT / "data/processed/canonical_entropy_metrics.parquet"
DEFAULT_MANIFEST = EXPERIMENT / "manifests/canonical_entropy_metrics.json"
LANGUAGES = ("cpp", "java", "python")
SOURCE_COLUMNS = {
    "row_id", "source_side", "language", "selection_status", "source_scope",
    "source_input_locator", "source_sha256", "source_size_bytes",
    "entity_match_status", "matched_entity_start_byte", "matched_entity_end_byte",
    "matched_entity_source_sha256",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value: Any) -> str:
    return sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp.parquet", dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_text)
    try:
        frame.to_parquet(temporary, index=False, compression="zstd")
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def declared_path_matches(declared: Any, expected: Path) -> bool:
    text = clean(declared)
    if not text:
        return False
    path = Path(text)
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, EXPERIMENT / path, ROOT / path]
    for candidate in candidates:
        try:
            if candidate.resolve() == expected.resolve():
                return True
        except OSError:
            continue
    return expected.resolve().as_posix().endswith("/" + text.replace("\\", "/").lstrip("./"))


def validate_selector_manifest(path: Path, source: Path, side: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if value.get("engine") != "select_metric_candidates":
        errors.append("engine differs")
    if value.get("complete") is not True:
        errors.append("complete is not true")
    if value.get("source_side") != side:
        errors.append("source side differs")
    output = value.get("outputs", {}).get("canonical_source_metrics", {})
    if not declared_path_matches(output.get("path"), source):
        errors.append("canonical source output path differs")
    if clean(output.get("sha256")) != sha256_file(source):
        errors.append("canonical source output hash differs")
    invariants = value.get("invariants", {})
    for name in (
        "one_canonical_row_per_ledger_row", "unique_row_id_source_side",
        "project_requests_only_for_unique_exact_selection", "candidate_rank_not_used",
    ):
        if invariants.get(name) is not True:
            errors.append(f"selector invariant {name} is not true")
    if errors:
        raise ValueError(f"invalid canonical {side} selector manifest: " + "; ".join(errors))
    return value


def validate_source_frame(path: Path, side: str) -> pd.DataFrame:
    columns = set(pd.read_parquet(path, columns=[]).columns)
    # pandas does not expose the schema when columns=[] on every engine.
    if not columns:
        import pyarrow.parquet as pq

        columns = set(pq.ParquetFile(path).schema_arrow.names)
    missing = SOURCE_COLUMNS - columns
    if missing:
        raise ValueError(f"canonical {side} source lacks columns: {sorted(missing)}")
    frame = pd.read_parquet(path, columns=sorted(SOURCE_COLUMNS)).copy()
    if frame["row_id"].astype(str).duplicated().any():
        raise ValueError(f"canonical {side} source duplicates row_id")
    observed_sides = set(frame["source_side"].fillna("").astype(str))
    if observed_sides != {side}:
        raise ValueError(f"canonical {side} source side values differ: {observed_sides}")
    frame["row_id"] = frame["row_id"].astype(str)
    return frame.set_index("row_id", drop=False)


def validate_fold_assignments(
    path: Path, *, expected_hash: str, folds: int,
) -> pd.DataFrame:
    observed_hash = sha256_file(path)
    if expected_hash and observed_hash != expected_hash:
        raise ValueError(
            f"frozen fold assignment hash differs: {observed_hash} != {expected_hash}"
        )
    frame = pd.read_parquet(path).copy()
    required = {"row_id", "language", "repo_slug", "entropy_fold"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"fold assignment lacks columns: {sorted(missing)}")
    frame["row_id"] = frame["row_id"].astype(str)
    frame["language"] = frame["language"].astype(str).str.lower()
    frame["repo_slug"] = frame["repo_slug"].astype(str)
    if frame["row_id"].duplicated().any():
        raise ValueError("fold assignment duplicates row_id")
    if set(frame["language"]) - set(LANGUAGES):
        raise ValueError("fold assignment contains unsupported languages")
    numeric = pd.to_numeric(frame["entropy_fold"], errors="coerce")
    if numeric.isna().any() or (numeric % 1 != 0).any():
        raise ValueError("fold assignment contains non-integral folds")
    frame["entropy_fold"] = numeric.astype(int)
    if not frame["entropy_fold"].between(0, folds - 1).all():
        raise ValueError("fold assignment is outside the semantic fold range")
    if frame.groupby(["language", "repo_slug"])["entropy_fold"].nunique().max() != 1:
        raise ValueError("a repository crosses entropy folds")
    for language, part in frame.groupby("language"):
        if set(part["entropy_fold"]) != set(range(folds)):
            raise ValueError(f"{language} does not populate every entropy fold")
    return frame.sort_values("row_id", kind="stable").reset_index(drop=True)


def optional_integer(value: Any) -> int | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or not numeric.is_integer():
        return None
    return int(numeric)


def locator_path(locator: Any) -> Path | None:
    text = clean(locator)
    if not text or text.startswith(("embedded:", "git:", "http://", "https://")):
        return None
    if text.startswith("file://"):
        text = text[7:]
    raw = Path(text)
    candidates = [raw] if raw.is_absolute() else [EXPERIMENT / raw, ROOT / raw, Path.cwd() / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


@lru_cache(maxsize=1024)
def read_bound_source(
    path_text: str, expected_sha256: str, expected_size: int, size: int, mtime_ns: int,
) -> bytes:
    path = Path(path_text)
    current = path.stat()
    if current.st_size != size or current.st_mtime_ns != mtime_ns:
        raise RuntimeError("source changed during exact-entity read")
    raw = path.read_bytes()
    if len(raw) != expected_size:
        raise ValueError("source_size_mismatch")
    if sha256_bytes(raw) != expected_sha256:
        raise ValueError("source_sha256_mismatch")
    return raw


@dataclass(frozen=True)
class ExactEntity:
    lines: list[str]
    status: str
    entity_sha256: str | None
    source_locator: str | None
    normalization: str | None
    source_bytes: int | None
    entity_bytes: int | None


def exact_entity_from_row(
    row: Mapping[str, Any], *, language: str, canonical_success_status: str,
) -> ExactEntity:
    selection = clean(row.get("selection_status"))
    if selection != canonical_success_status:
        return ExactEntity([], f"canonical_selection:{selection or 'missing'}", None, None, None, None, None)
    if clean(row.get("entity_match_status")) != "matched_exact":
        return ExactEntity([], "canonical_entity_not_matched_exact", None, None, None, None, None)
    if clean(row.get("source_scope")) != "full_file":
        return ExactEntity([], "canonical_source_not_full_file", None, None, None, None, None)
    path = locator_path(row.get("source_input_locator"))
    if path is None:
        return ExactEntity([], "canonical_source_locator_unavailable", None, None, None, None, None)
    expected_sha = clean(row.get("source_sha256"))
    expected_size = optional_integer(row.get("source_size_bytes"))
    if len(expected_sha) != 64 or expected_size is None or expected_size < 0:
        return ExactEntity([], "canonical_source_identity_invalid", None, str(path), None, None, None)
    try:
        stat = path.stat()
        raw = read_bound_source(
            str(path), expected_sha, expected_size, stat.st_size, stat.st_mtime_ns,
        )
    except ValueError as exc:
        return ExactEntity([], str(exc), None, str(path), None, None, None)
    except (OSError, RuntimeError) as exc:
        return ExactEntity([], f"canonical_source_read_error:{type(exc).__name__}", None, str(path), None, None, None)
    start = optional_integer(row.get("matched_entity_start_byte"))
    end = optional_integer(row.get("matched_entity_end_byte"))
    if start is None or end is None or start < 0 or end <= start or end > len(raw):
        return ExactEntity([], "canonical_entity_span_invalid", None, str(path), None, len(raw), None)
    entity = raw[start:end]
    entity_sha = sha256_bytes(entity)
    if entity_sha != clean(row.get("matched_entity_source_sha256")):
        return ExactEntity([], "canonical_entity_sha256_mismatch", entity_sha, str(path), None, len(raw), len(entity))
    try:
        if language == "python":
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            text = entity.decode(encoding, errors="strict")
            decode_status = f"python_declared_encoding:{encoding}"
        else:
            text = entity.decode("utf-8", errors="surrogateescape")
            decode_status = "utf8_surrogateescape_exact_bytes"
        lines, normalization = normalize_snippet(text, language)
    except (LookupError, SyntaxError, UnicodeDecodeError) as exc:
        return ExactEntity(
            [], f"canonical_entity_decode_error:{type(exc).__name__}", entity_sha,
            str(path), None, len(raw), len(entity),
        )
    if not lines:
        return ExactEntity(
            [], "empty_normalized_exact_entity", entity_sha, str(path),
            f"{decode_status}|{normalization}", len(raw), len(entity),
        )
    return ExactEntity(
        lines, "ok_exact_entity_source", entity_sha, str(path),
        f"{decode_status}|{normalization}", len(raw), len(entity),
    )


def preparation_identity(
    *, language: str, source_bindings: Mapping[str, Mapping[str, Any]],
    fold_binding: Mapping[str, Any], protocol_binding: Mapping[str, Any],
    canonical_success_status: str,
    normalization_runtime_info: Mapping[str, Any],
) -> str:
    return canonical_hash({
        "engine": "entropy_metrics_exact_sources",
        "language": language,
        "canonical_sources": source_bindings,
        "fold_assignment": fold_binding,
        "protocol": protocol_binding,
        "canonical_success_status": canonical_success_status,
        "normalization_runtime": normalization_runtime_info,
        "implementation": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(NORMALIZER_SCRIPT): sha256_file(NORMALIZER_SCRIPT),
        },
    })


def prepare_language(
    *, language: str, assignments: pd.DataFrame,
    faulty: pd.DataFrame, fixed: pd.DataFrame,
    canonical_success_status: str, output_dir: Path,
    identity: str, normalization_runtime_info: Mapping[str, Any], force: bool,
) -> tuple[Path, Path, dict[str, Any]]:
    prepared_path = output_dir / "prepared" / f"{language}.parquet"
    manifest_path = output_dir / "prepared" / f"{language}.manifest.json"
    part = assignments[assignments["language"].eq(language)].sort_values(
        "row_id", kind="stable"
    )
    expected_implementation = {
        str(SCRIPT): sha256_file(SCRIPT),
        str(NORMALIZER_SCRIPT): sha256_file(NORMALIZER_SCRIPT),
    }
    if prepared_path.is_file() and manifest_path.is_file() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("complete") is True
            and existing.get("stage") == "exact_entity_source_preparation"
            and existing.get("language") == language
            and existing.get("preparation_identity") == identity
            and int(existing.get("rows", -1)) == len(part)
            and existing.get("implementation") == expected_implementation
            and existing.get("normalization_runtime") == dict(normalization_runtime_info)
            and declared_path_matches(
                existing.get("output", {}).get("path"), prepared_path,
            )
            and existing.get("output", {}).get("sha256") == sha256_file(prepared_path)
            and int(existing.get("output", {}).get("rows", -1)) == len(part)
        ):
            return prepared_path, manifest_path, existing
        raise RuntimeError(
            f"incompatible prepared exact entities at {prepared_path}; use --force deliberately"
        )
    records: list[dict[str, Any]] = []
    status_counts: dict[str, Counter[str]] = {
        "faulty": Counter(), "fixed": Counter(),
    }
    for assignment in part.to_dict(orient="records"):
        row_id = str(assignment["row_id"])
        faulty_entity = exact_entity_from_row(
            faulty.loc[row_id].to_dict(), language=language,
            canonical_success_status=canonical_success_status,
        )
        fixed_entity = exact_entity_from_row(
            fixed.loc[row_id].to_dict(), language=language,
            canonical_success_status=canonical_success_status,
        )
        status_counts["faulty"][faulty_entity.status] += 1
        status_counts["fixed"][fixed_entity.status] += 1
        records.append({
            "row_id": row_id, "language": language,
            "repo_slug": str(assignment["repo_slug"]),
            "fold": int(assignment["entropy_fold"]),
            "faulty_lines": faulty_entity.lines,
            "fixed_lines": fixed_entity.lines,
            "faulty_source_status": faulty_entity.status,
            "fixed_source_status": fixed_entity.status,
            "faulty_entity_sha256": faulty_entity.entity_sha256,
            "fixed_entity_sha256": fixed_entity.entity_sha256,
            "faulty_source_locator": faulty_entity.source_locator,
            "fixed_source_locator": fixed_entity.source_locator,
            "faulty_normalization": faulty_entity.normalization,
            "fixed_normalization": fixed_entity.normalization,
            "faulty_source_bytes": faulty_entity.source_bytes,
            "fixed_source_bytes": fixed_entity.source_bytes,
            "faulty_entity_bytes": faulty_entity.entity_bytes,
            "fixed_entity_bytes": fixed_entity.entity_bytes,
        })
    frame = pd.DataFrame(records)
    if len(frame) != len(part) or frame["row_id"].nunique() != len(part):
        raise AssertionError("exact entity preparation cardinality mismatch")
    atomic_parquet(frame, prepared_path)
    manifest = {
        "schema_version": 1, "stage": "exact_entity_source_preparation",
        "created_at_utc": utcnow(), "complete": True,
        "language": language, "preparation_identity": identity,
        "rows": len(frame),
        "status_counts": {
            side: dict(sorted(counts.items())) for side, counts in status_counts.items()
        },
        "output": {
            "path": str(prepared_path), "sha256": sha256_file(prepared_path),
            "rows": len(frame),
        },
        "implementation": expected_implementation,
        "normalization_runtime": dict(normalization_runtime_info),
        "invariants": {
            "ledger_snippet_columns_read": False,
            "exact_full_file_hash_verified_before_slicing": True,
            "entity_byte_span_sha256_verified": True,
            "missing_or_unverifiable_entities_are_explicit_null_candidates": True,
        },
    }
    atomic_json(manifest_path, manifest)
    return prepared_path, manifest_path, manifest


def fold_identity(
    *, preparation_identity_value: str, prepared_sha256: str,
    runtime_info: Mapping[str, Any], language: str, fold: int,
    parameters: Mapping[str, Any], test_row_ids: Sequence[str],
) -> str:
    return canonical_hash({
        "preparation_identity": preparation_identity_value,
        "prepared_sha256": prepared_sha256,
        "runtime": runtime_info, "language": language, "fold": fold,
        "parameters": parameters,
        "test_row_ids_sha256": sha256_bytes(
            ("\n".join(test_row_ids) + "\n").encode("utf-8")
        ),
        "implementation": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(NORMALIZER_SCRIPT): sha256_file(NORMALIZER_SCRIPT),
        },
    })


def valid_fold(
    manifest_path: Path, rows_path: Path, model_path: Path, identity: str, *,
    language: str, fold: int, preparation_identity_value: str,
    prepared_sha256: str, parameters: Mapping[str, Any], expected_rows: int,
) -> bool:
    if not (manifest_path.is_file() and rows_path.is_file() and model_path.is_file()):
        return False
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        return bool(
            value.get("complete") is True
            and value.get("stage") == "exact_entity_entropy_fold"
            and value.get("language") == language
            and int(value.get("fold", -1)) == fold
            and value.get("fold_identity") == identity
            and value.get("preparation_identity") == preparation_identity_value
            and value.get("prepared_sha256") == prepared_sha256
            and value.get("parameters") == dict(parameters)
            and value.get("outputs", {}).get("rows", {}).get("sha256")
            == sha256_file(rows_path)
            and int(value.get("outputs", {}).get("rows", {}).get("rows", -1))
            == expected_rows
            and value.get("outputs", {}).get("model", {}).get("sha256")
            == sha256_file(model_path)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def run_fold(
    rows: list[dict[str, Any]], *, language: str, fold: int,
    output_dir: Path, runtime: Runtime, runtime_info: Mapping[str, Any],
    preparation_identity_value: str, prepared_sha256: str,
    parameters: Mapping[str, Any], memory: str, force: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    fold_dir = output_dir / "models" / language / f"fold-{fold:02d}"
    rows_path = output_dir / "folds" / language / f"fold-{fold:02d}.parquet"
    model_path = fold_dir / "exact-fixed-entities.binary"
    manifest_path = fold_dir / "manifest.json"
    fold_dir.mkdir(parents=True, exist_ok=True)
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    test_indices = [index for index, row in enumerate(rows) if int(row["fold"]) == fold]
    train_indices = [
        index for index, row in enumerate(rows)
        if int(row["fold"]) != fold
        and row["fixed_source_status"] == "ok_exact_entity_source"
        # len(): a prepared Parquet round-trip yields a numpy array here, whose
        # truth value is ambiguous; the test is "entity has at least one line".
        and len(row["fixed_lines"]) > 0
    ]
    test_ids = [str(rows[index]["row_id"]) for index in test_indices]
    identity = fold_identity(
        preparation_identity_value=preparation_identity_value,
        prepared_sha256=prepared_sha256, runtime_info=runtime_info,
        language=language, fold=fold, parameters=parameters,
        test_row_ids=test_ids,
    )
    if valid_fold(
        manifest_path, rows_path, model_path, identity,
        language=language, fold=fold,
        preparation_identity_value=preparation_identity_value,
        prepared_sha256=prepared_sha256, parameters=parameters,
        expected_rows=len(test_indices),
    ) and not force:
        return pd.read_parquet(rows_path), json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    if any(path.exists() for path in (manifest_path, rows_path, model_path)) and not force:
        raise RuntimeError(f"incompatible exact entropy fold at {fold_dir}; use --force deliberately")
    if not test_indices:
        raise RuntimeError(f"no held-out rows for {language} fold {fold}")
    if not train_indices:
        raise RuntimeError(f"no exact fixed-entity training rows for {language} fold {fold}")

    work = Path(tempfile.mkdtemp(prefix=f"exact-entropy-{language}-{fold:02d}-", dir=fold_dir))
    try:
        corpus = work / "exact-fixed-training.txt"
        arpa = work / "exact-fixed.arpa"
        temporary_model = work / "exact-fixed.binary"
        lmplz_error = work / "lmplz.stderr"
        build_output = work / "build.stdout"
        build_error = work / "build.stderr"
        corpus_lines, corpus_hash = write_corpus(rows, train_indices, corpus)
        if corpus_lines == 0:
            raise RuntimeError(f"empty exact fixed corpus for {language} fold {fold}")
        environment = runtime.environment()
        run_command(
            [str(runtime.lmplz), "-o", str(parameters["order"]), "-S", memory,
             "--discount_fallback"],
            stdin=corpus, stdout=arpa, stderr=lmplz_error, environment=environment,
        )
        run_command(
            [str(runtime.build_binary), "trie", str(arpa), str(temporary_model)],
            stdin=None, stdout=build_output, stderr=build_error, environment=environment,
        )
        faulty_scores, faulty_evidence = score_side(
            rows, test_indices, "faulty", temporary_model, runtime.query, work,
            environment, float(parameters["percentile"]),
        )
        fixed_scores, fixed_evidence = score_side(
            rows, test_indices, "fixed", temporary_model, runtime.query, work,
            environment, float(parameters["percentile"]),
        )
        records: list[dict[str, Any]] = []
        for index in test_indices:
            row = rows[index]
            faulty_value, faulty_oov = faulty_scores[index]
            fixed_value, fixed_oov = fixed_scores[index]
            for side, value in (("faulty", faulty_value), ("fixed", fixed_value)):
                source_status = str(row[f"{side}_source_status"])
                if source_status == "ok_exact_entity_source" and value is None:
                    raise RuntimeError(
                        f"KenLM produced no score for eligible {side} row {row['row_id']}"
                    )
                if value is not None and (not math.isfinite(value) or value < -1e-12):
                    raise RuntimeError(
                        f"KenLM produced invalid entropy for {side} row {row['row_id']}: {value}"
                    )
            faulty_status = (
                "ok_exact_entity_source"
                if faulty_value is not None
                else str(row["faulty_source_status"])
            )
            fixed_status = (
                "ok_exact_entity_source"
                if fixed_value is not None
                else str(row["fixed_source_status"])
            )
            records.append({
                "row_id": row["row_id"], "language": language,
                "repo_slug": row["repo_slug"], "entropy_fold": fold,
                "entropy": faulty_value, "entropy_fixed": fixed_value,
                "entropy_repair_delta": (
                    fixed_value - faulty_value
                    if faulty_value is not None and fixed_value is not None else None
                ),
                "entropy_status": faulty_status,
                "entropy_fixed_status": fixed_status,
                "entropy_model_id": identity,
                "entropy_faulty_line_count": len(row["faulty_lines"]),
                "entropy_fixed_line_count": len(row["fixed_lines"]),
                "entropy_faulty_oov_tokens": faulty_oov,
                "entropy_fixed_oov_tokens": fixed_oov,
                "entropy_faulty_normalization": row["faulty_normalization"],
                "entropy_fixed_normalization": row["fixed_normalization"],
                "entropy_faulty_entity_sha256": row["faulty_entity_sha256"],
                "entropy_fixed_entity_sha256": row["fixed_entity_sha256"],
            })
        output = pd.DataFrame(records).sort_values("row_id", kind="stable")
        atomic_parquet(output, rows_path)
        temporary_model.replace(model_path)
        manifest = {
            "schema_version": 1, "stage": "exact_entity_entropy_fold",
            "created_at_utc": utcnow(), "complete": True,
            "language": language, "fold": fold, "fold_identity": identity,
            "preparation_identity": preparation_identity_value,
            "prepared_sha256": prepared_sha256,
            "parameters": dict(parameters),
            "training": {
                "eligible_exact_fixed_entity_rows": len(train_indices),
                "normalized_lines": corpus_lines, "corpus_sha256": corpus_hash,
            },
            "testing": {
                "rows": len(test_indices),
                "repositories": len({rows[index]["repo_slug"] for index in test_indices}),
                "faulty": faulty_evidence, "fixed": fixed_evidence,
            },
            "commands": {
                "lmplz": [str(runtime.lmplz), "-o", str(parameters["order"]),
                           "-S", memory, "--discount_fallback"],
                "build_binary": [str(runtime.build_binary), "trie", "<arpa>", "<binary>"],
                "query": [str(runtime.query), "-v", "sentence", "<binary>"],
            },
            "outputs": {
                "rows": {"path": str(rows_path), "sha256": sha256_file(rows_path),
                         "rows": len(output)},
                "model": {"path": str(model_path), "sha256": sha256_file(model_path),
                          "bytes": model_path.stat().st_size},
            },
            "logs": {
                "lmplz_stderr_sha256": sha256_file(lmplz_error),
                "build_stdout_sha256": sha256_file(build_output),
                "build_stderr_sha256": sha256_file(build_error),
                "arpa_sha256": sha256_file(arpa),
            },
        }
        atomic_json(manifest_path, manifest)
        return output, manifest
    finally:
        shutil.rmtree(work, ignore_errors=True)


def frozen_fold_binding(assembly_path: Path, fold_path: Path) -> str:
    value = yaml.safe_load(assembly_path.read_text(encoding="utf-8"))
    root_value = value.get("experiment_root")
    root = (
        resolve_path(assembly_path.parent, root_value)
        if root_value else assembly_path.parent.parent.resolve()
    )
    spec = value.get("inputs", {}).get("entropy", {})
    declared = resolve_path(root, spec.get("fold_assignments", ""))
    expected_hash = clean(spec.get("fold_assignments_sha256"))
    if declared != fold_path.resolve():
        raise ValueError("assembly configuration binds a different fold assignment path")
    if len(expected_hash) != 64:
        raise ValueError("assembly configuration lacks a frozen fold assignment SHA-256")
    return expected_hash


def validate_publication_targets(
    *, candidate_run: bool, prepare_only: bool, output: Path, manifest: Path,
) -> None:
    """Keep partial-language runs away from the canonical publication paths."""

    if prepare_only or not candidate_run:
        return
    canonical_targets = {
        DEFAULT_OUTPUT.resolve(): "canonical output",
        DEFAULT_MANIFEST.resolve(): "canonical manifest",
    }
    conflicts = [
        label for path, label in canonical_targets.items()
        if output.resolve() == path or manifest.resolve() == path
    ]
    if conflicts:
        raise ValueError(
            "partial --language entropy runs cannot publish to "
            + " or ".join(conflicts)
            + "; provide both --output and --manifest under a non-canonical "
              "candidate directory"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faulty-source", type=Path, default=DEFAULT_FAULTY)
    parser.add_argument("--fixed-source", type=Path, default=DEFAULT_FIXED)
    parser.add_argument("--faulty-manifest", type=Path, default=DEFAULT_FAULTY_MANIFEST)
    parser.add_argument("--fixed-manifest", type=Path, default=DEFAULT_FIXED_MANIFEST)
    parser.add_argument("--fold-assignments", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--semantics", type=Path, default=DEFAULT_SEMANTICS)
    parser.add_argument("--pipeline-contract", type=Path, default=DEFAULT_PIPELINE)
    parser.add_argument("--assembly-config", type=Path, default=DEFAULT_ASSEMBLY)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--kenlm-bin", type=Path, default=DEFAULT_KENLM)
    parser.add_argument("--boost-lib", type=Path, default=DEFAULT_BOOST)
    parser.add_argument("--memory", default="20%")
    parser.add_argument("--language", action="append", choices=LANGUAGES)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    for name in (
        "faulty_source", "fixed_source", "faulty_manifest", "fixed_manifest",
        "fold_assignments", "semantics", "pipeline_contract", "assembly_config",
    ):
        path = getattr(args, name).resolve()
        if not path.is_file():
            parser.error(f"--{name.replace('_', '-')} is absent: {path}")
        setattr(args, name, path)
    semantics = yaml.safe_load(args.semantics.read_text(encoding="utf-8"))
    protocol = semantics.get("protocol", {})
    required_protocol = {
        "model_family": "modified_kneser_ney_kenlm",
        "model_partition": "language", "training_side": "fixed",
        "split_unit": "canonical_repository",
    }
    for name, expected in required_protocol.items():
        if protocol.get(name) != expected:
            raise ValueError(f"entropy semantic protocol {name} differs")
    folds = int(protocol.get("folds", 0))
    seed = int(protocol.get("seed", -1))
    order = int(protocol.get("order", 0))
    percentile = float(protocol.get("percentile", -1))
    if folds < 2 or order < 1 or not 0 <= percentile <= 100:
        raise ValueError("entropy semantic model parameters are invalid")
    pipeline = yaml.safe_load(args.pipeline_contract.read_text(encoding="utf-8"))
    canonical_success_status = clean(
        pipeline.get("selection", {}).get("canonical_success_status")
    )
    if not canonical_success_status:
        raise ValueError("pipeline contract lacks canonical source success status")
    expected_fold_hash = frozen_fold_binding(args.assembly_config, args.fold_assignments)
    assignments = validate_fold_assignments(
        args.fold_assignments, expected_hash=expected_fold_hash, folds=folds,
    )
    faulty = validate_source_frame(args.faulty_source, "faulty")
    fixed = validate_source_frame(args.fixed_source, "fixed")
    expected_ids = set(assignments["row_id"])
    if set(faulty.index) != expected_ids or set(fixed.index) != expected_ids:
        raise ValueError("canonical source row IDs differ from frozen fold population")
    assignment_languages = assignments.set_index("row_id")["language"]
    for side, frame in (("faulty", faulty), ("fixed", fixed)):
        observed = frame["language"].astype(str).str.lower()
        mismatched = observed.ne(assignment_languages.reindex(frame.index))
        if mismatched.any():
            raise ValueError(f"canonical {side} source language differs from folds")
    selector_manifests = {
        "faulty": validate_selector_manifest(args.faulty_manifest, args.faulty_source, "faulty"),
        "fixed": validate_selector_manifest(args.fixed_manifest, args.fixed_source, "fixed"),
    }
    source_bindings = {
        side: {
            "path": str(source_path), "sha256": sha256_file(source_path),
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "canonical_success_status": canonical_success_status,
        }
        for side, source_path, manifest_path in (
            ("faulty", args.faulty_source, args.faulty_manifest),
            ("fixed", args.fixed_source, args.fixed_manifest),
        )
    }
    fold_binding = {
        "path": str(args.fold_assignments), "sha256": sha256_file(args.fold_assignments),
        "rows": len(assignments),
    }
    protocol_binding = {
        "path": str(args.semantics), "sha256": sha256_file(args.semantics),
    }
    selected_languages = args.language or list(LANGUAGES)
    if len(selected_languages) != len(set(selected_languages)):
        raise ValueError("--language values must be unique")
    candidate_run = set(selected_languages) != set(LANGUAGES)
    validate_publication_targets(
        candidate_run=candidate_run, prepare_only=bool(args.prepare_only),
        output=args.output, manifest=args.manifest,
    )
    normalization_runtime = python_dependency_info()
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    prepared: dict[str, tuple[Path, Path, dict[str, Any], str]] = {}
    for language in selected_languages:
        identity = preparation_identity(
            language=language, source_bindings=source_bindings,
            fold_binding=fold_binding, protocol_binding=protocol_binding,
            canonical_success_status=canonical_success_status,
            normalization_runtime_info=normalization_runtime,
        )
        prepared_path, prepared_manifest_path, prepared_manifest = prepare_language(
            language=language, assignments=assignments, faulty=faulty, fixed=fixed,
            canonical_success_status=canonical_success_status,
            output_dir=args.work_dir, identity=identity,
            normalization_runtime_info=normalization_runtime, force=args.force,
        )
        prepared[language] = (
            prepared_path, prepared_manifest_path, prepared_manifest, identity,
        )
    preparation_summary = {
        language: {
            "path": str(item[0]), "sha256": sha256_file(item[0]),
            "manifest_path": str(item[1]), "manifest_sha256": sha256_file(item[1]),
            "rows": int(item[2]["rows"]), "status_counts": item[2]["status_counts"],
            "preparation_identity": item[3],
        }
        for language, item in prepared.items()
    }
    preflight = {
        "schema_version": 1, "stage": "exact_entity_entropy_preflight",
        "created_at_utc": utcnow(), "candidate_run": candidate_run,
        "entity_source_policy": "canonical_exact_matched_byte_spans_only",
        "training_source_policy": "exact_fixed_entities_outside_heldout_fold",
        "canonical_source_inputs": source_bindings,
        "fold_assignment_input": fold_binding, "protocol": protocol_binding,
        "pipeline_contract": {
            "path": str(args.pipeline_contract),
            "sha256": sha256_file(args.pipeline_contract),
        },
        "assembly_config": {
            "path": str(args.assembly_config), "sha256": sha256_file(args.assembly_config),
            "frozen_fold_sha256": expected_fold_hash,
        },
        "selected_languages": selected_languages,
        "prepared_exact_entities": preparation_summary,
        "parameters": {
            "folds": folds, "seed": seed, "order": order,
            "percentile": percentile, "memory": args.memory,
            "split_unit": protocol["split_unit"],
            "model_partition": protocol["model_partition"],
            "training_side": protocol["training_side"],
        },
        "implementation": {
            str(SCRIPT): sha256_file(SCRIPT),
            str(NORMALIZER_SCRIPT): sha256_file(NORMALIZER_SCRIPT),
        },
        "normalization_runtime": normalization_runtime,
        "invariants": {
            "ledger_snippet_artifact_read": False,
            "interim_snippet_models_read": False,
            "fold_assignments_recomputed": False,
            "exact_entity_sources_null_when_unverifiable": True,
        },
        "prepared_only": bool(args.prepare_only),
    }
    atomic_json(args.work_dir / "preflight.json", preflight)
    if args.prepare_only:
        print(json.dumps(preflight, indent=2, sort_keys=True))
        return 0

    runtime = Runtime(
        args.kenlm_bin.resolve() / "lmplz",
        args.kenlm_bin.resolve() / "build_binary",
        args.kenlm_bin.resolve() / "query",
        args.boost_lib.resolve(),
    )
    runtime_info = validate_runtime(runtime)
    parameters = preflight["parameters"]
    outputs: list[pd.DataFrame] = []
    fold_manifests: list[dict[str, Any]] = []
    for language in selected_languages:
        prepared_path, _, _, identity = prepared[language]
        language_rows = pd.read_parquet(prepared_path).to_dict(orient="records")
        prepared_sha = sha256_file(prepared_path)
        for fold in range(folds):
            print(
                f"[{utcnow()}] exact-source entropy {language} fold {fold + 1}/{folds}",
                flush=True,
            )
            output, fold_manifest = run_fold(
                language_rows, language=language, fold=fold,
                output_dir=args.work_dir, runtime=runtime,
                runtime_info=runtime_info,
                preparation_identity_value=identity,
                prepared_sha256=prepared_sha, parameters=parameters,
                memory=args.memory, force=args.force,
            )
            outputs.append(output)
            fold_manifests.append(fold_manifest)
    combined = pd.concat(outputs, ignore_index=True).sort_values("row_id", kind="stable")
    expected_output = assignments[
        assignments["language"].isin(selected_languages)
    ]
    if len(combined) != len(expected_output) or combined["row_id"].nunique() != len(expected_output):
        raise AssertionError("exact entropy output cardinality mismatch")
    if set(combined["row_id"].astype(str)) != set(expected_output["row_id"].astype(str)):
        raise AssertionError("exact entropy output row IDs differ from frozen folds")
    args.output = args.output.resolve()
    atomic_parquet(combined, args.output)
    complete = bool(
        not candidate_run and len(combined) == len(assignments)
        and all(value.get("complete") is True for value in fold_manifests)
    )
    manifest = {
        **preflight,
        "schema_version": 2, "engine": "entropy_metrics_exact_sources",
        "stage": "canonical_exact_entity_entropy", "created_at_utc": utcnow(),
        "complete": complete, "prepared_only": False, "runtime": runtime_info,
        "outputs": {
            "metrics": {"path": str(args.output), "sha256": sha256_file(args.output),
                        "rows": len(combined)},
            "fold_assignments": fold_binding,
        },
        "fold_models": [{
            "language": value["language"], "fold": value["fold"],
            "fold_identity": value["fold_identity"],
            "manifest_path": str(
                args.work_dir / "models" / value["language"]
                / f"fold-{int(value['fold']):02d}" / "manifest.json"
            ),
            "manifest_sha256": sha256_file(
                args.work_dir / "models" / value["language"]
                / f"fold-{int(value['fold']):02d}" / "manifest.json"
            ),
            "model": value["outputs"]["model"],
        } for value in fold_manifests],
        "status_counts": {
            "entropy_status": {
                str(key): int(count) for key, count in
                combined["entropy_status"].value_counts(dropna=False).sort_index().items()
            },
            "entropy_fixed_status": {
                str(key): int(count) for key, count in
                combined["entropy_fixed_status"].value_counts(dropna=False).sort_index().items()
            },
        },
        "non_null": {
            "entropy": int(combined["entropy"].notna().sum()),
            "entropy_fixed": int(combined["entropy_fixed"].notna().sum()),
            "entropy_repair_delta": int(combined["entropy_repair_delta"].notna().sum()),
        },
        "invariants": {
            **preflight["invariants"],
            "new_models_trained_from_exact_fixed_entities": True,
            "all_scores_use_heldout_repository_fold_model": True,
            "all_output_rows_follow_frozen_fold_assignment": True,
            "numeric_missing_values_zero_filled": False,
            "released_numeric_metrics_read": False,
            "released_numeric_metrics_used": False,
            "understand_used": False,
        },
    }
    args.manifest = args.manifest.resolve()
    atomic_json(args.manifest, manifest)
    print(json.dumps({
        "manifest": str(args.manifest), "complete": complete,
        "rows": len(combined), "non_null": manifest["non_null"],
    }, indent=2, sort_keys=True))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
