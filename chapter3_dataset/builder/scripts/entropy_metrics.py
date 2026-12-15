#!/usr/bin/env python3
"""Leakage-controlled KenLM naturalness metrics for the full population.

The released papers use incompatible entropy provenance.  This implementation
applies the open C/C++--Java fixed-code protocol to every language, with models
partitioned by language and folds grouped by repository.  It invokes the
released open KenLM command-line tools directly; the optional Python binding is
not required.

The primary ``entropy`` value is the 90th percentile of normalized faulty-code
line cross-entropies under a fifth-order model trained only on fixed snippets
outside the row's repository fold.  ``entropy_fixed`` and the paired repair
delta are emitted as auditable companions.  Empty or failed inputs remain null.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
import yaml


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
DEFAULT_LEDGER = EXPERIMENT / "data/interim/source_record_ledger.parquet"
DEFAULT_SEMANTICS = EXPERIMENT / "config/entropy_metric_semantics.yaml"
DEFAULT_OUTPUT = EXPERIMENT / "data/interim/entropy_metrics"
DEFAULT_KENLM = Path("/mnt/ssd/giuseppe/fault_pred/new_training/dataset/kenlm/build/bin")
DEFAULT_BOOST = EXPERIMENT / "tools/boost-1.83/usr/lib/x86_64-linux-gnu"
LANGUAGES = ("cpp", "java", "python")
TOTAL_RE = re.compile(r"^Total:\s+(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+OOV:\s+(\d+)\s*$")
NUMBER_RE = re.compile(r"(?<![\w$])(?:0[xX][0-9A-Fa-f]+|0[bB][01]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)(?![\w$])")
TOKEN_RE = re.compile(
    r"<STR>|<NUM>|[A-Za-z_$][A-Za-z0-9_$]*|"
    r">>>=|<<=|>>=|===|!==|>>>|::|->\*|->|\.\*|\+\+|--|==|!=|<=|>=|&&|\|\||"
    r"\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|\?\?|\?\.|=>|\.\.\.|[^\s]"
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"unsupported ledger format: {path}")


def source_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value)
    return "" if text.strip().lower() in {"", "nan", "none", "null"} else text


def _identifier_character(value: str) -> bool:
    return bool(value) and (value.isalnum() or value in {"_", "$"})


def _append_physical_newlines(output: list[str], value: str) -> None:
    """Retain line boundaries while discarding literal/comment contents."""

    index = 0
    while index < len(value):
        if value[index] == "\r" and index + 1 < len(value) and value[index + 1] == "\n":
            output.append("\r\n")
            index += 2
        elif value[index] in {"\r", "\n"}:
            output.append(value[index])
            index += 1
        else:
            index += 1


def _java_text_block_end(code: str, index: int) -> int | None:
    """Return the end of a lexically valid Java text block starting at index."""

    if not code.startswith('"""', index):
        return None
    # JLS 3.10.6 requires a line terminator after optional opening whitespace.
    opening_end = index + 3
    cursor = opening_end
    while cursor < len(code) and code[cursor] in {" ", "\t", "\f"}:
        cursor += 1
    if cursor >= len(code) or code[cursor] not in {"\r", "\n"}:
        return None
    cursor += 1
    if code[cursor - 1] == "\r" and cursor < len(code) and code[cursor] == "\n":
        cursor += 1
    while cursor < len(code):
        if code.startswith('"""', cursor):
            slash_count = 0
            before = cursor - 1
            while before >= opening_end and code[before] == "\\":
                slash_count += 1
                before -= 1
            if slash_count % 2 == 0:
                return cursor + 3
        cursor += 1
    # A parser-accepted exact entity should never reach this branch. Consuming
    # to EOF is nevertheless fail-closed: malformed literal contents cannot
    # leak into the language-model corpus as ordinary tokens.
    return len(code)


def _cpp_raw_string_end(code: str, index: int) -> int | None:
    """Return the end of a C/C++ raw string, including an encoding prefix."""

    if index and _identifier_character(code[index - 1]):
        return None
    marker = next(
        (value for value in ("u8R\"", "uR\"", "UR\"", "LR\"", "R\"")
         if code.startswith(value, index)),
        None,
    )
    if marker is None:
        return None
    delimiter_start = index + len(marker)
    cursor = delimiter_start
    while cursor < len(code) and code[cursor] != "(":
        char = code[cursor]
        if cursor - delimiter_start >= 16 or char.isspace() or char in {"\\", ")"}:
            return None
        cursor += 1
    if cursor >= len(code) or code[cursor] != "(":
        return None
    delimiter = code[delimiter_start:cursor]
    closing = ")" + delimiter + '"'
    end = code.find(closing, cursor + 1)
    return len(code) if end < 0 else end + len(closing)


def _ordinary_literal_opening(
    code: str, index: int, *, language: str | None,
) -> tuple[int, str] | None:
    """Return (quote_index, quote) for a plain or C/C++ prefixed literal."""

    if language in {"c", "cpp"}:
        if index and _identifier_character(code[index - 1]):
            prefixes: tuple[str, ...] = ()
        else:
            prefixes = ("u8", "u", "U", "L")
        for prefix in prefixes:
            quote_index = index + len(prefix)
            if code.startswith(prefix, index) and quote_index < len(code) \
                    and code[quote_index] in {"'", '"'}:
                return quote_index, code[quote_index]
    if code[index] in {"'", '"'}:
        return index, code[index]
    return None


def _ordinary_literal_end(code: str, quote_index: int, quote: str) -> int:
    cursor = quote_index + 1
    while cursor < len(code):
        if code[cursor] == "\\" and cursor + 1 < len(code):
            cursor += 2
        elif code[cursor] == quote:
            return cursor + 1
        else:
            cursor += 1
    return len(code)


def _generic_without_comments_and_strings(
    code: str, *, hash_comments: bool, language: str | None = None,
) -> str:
    """Remove comments/literals with language-aware lexical boundaries.

    Java text blocks and C/C++ raw strings can legally contain quote and
    comment delimiters. Treating them as ordinary quoted strings leaks literal
    contents and can discard following code. This scanner recognizes those
    constructs, including C/C++ encoding prefixes, before handling comments.
    Every physical newline inside removed material is preserved.
    """

    output: list[str] = []
    index = 0
    while index < len(code):
        char = code[index]
        nxt = code[index + 1] if index + 1 < len(code) else ""

        if language == "java":
            end = _java_text_block_end(code, index)
            if end is not None:
                output.extend((" ", "<STR>", " "))
                _append_physical_newlines(output, code[index:end])
                index = end
                continue
        if language in {"c", "cpp"}:
            end = _cpp_raw_string_end(code, index)
            if end is not None:
                output.extend((" ", "<STR>", " "))
                _append_physical_newlines(output, code[index:end])
                index = end
                continue

        opening = _ordinary_literal_opening(code, index, language=language)
        if opening is not None:
            quote_index, quote = opening
            end = _ordinary_literal_end(code, quote_index, quote)
            output.extend((" ", "<STR>", " "))
            _append_physical_newlines(output, code[index:end])
            index = end
            continue

        if char == "/" and nxt == "/":
            end = code.find("\n", index + 2)
            end = len(code) if end < 0 else end
            _append_physical_newlines(output, code[index:end])
            index = end
        elif char == "/" and nxt == "*":
            closing = code.find("*/", index + 2)
            end = len(code) if closing < 0 else closing + 2
            _append_physical_newlines(output, code[index:end])
            index = end
        elif hash_comments and char == "#":
            end = code.find("\n", index + 1)
            end = len(code) if end < 0 else end
            _append_physical_newlines(output, code[index:end])
            index = end
        else:
            output.append(char)
            index += 1
    return "".join(output)


def _tokens_to_lines(tokens: Iterable[tuple[int, str]]) -> list[str]:
    by_line: dict[int, list[str]] = defaultdict(list)
    for line_number, token in tokens:
        if token:
            by_line[int(line_number)].append(token)
    return [" ".join(by_line[number]) for number in sorted(by_line) if by_line[number]]


def normalize_python(code: str) -> tuple[list[str], str]:
    items: list[tuple[int, str]] = []
    ignored = {
        tokenize.ENCODING, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT,
        tokenize.NEWLINE, tokenize.NL, tokenize.COMMENT,
    }
    fstring_depth = 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            # Python 3.12+ exposes f-strings as a token stream whose MIDDLE
            # tokens may themselves contain physical newlines.  The frozen
            # protocol replaces string literals wholesale, so collapse the
            # complete f-string (including interpolations) to one placeholder
            # instead of leaking literal contents/newlines into KenLM input.
            if token.type == tokenize.FSTRING_START:
                if fstring_depth == 0:
                    items.append((token.start[0], "<STR>"))
                fstring_depth += 1
                continue
            if token.type == tokenize.FSTRING_END:
                fstring_depth = max(0, fstring_depth - 1)
                continue
            if fstring_depth:
                continue
            if token.type in ignored:
                continue
            if token.type == tokenize.STRING:
                value = "<STR>"
            elif token.type == tokenize.NUMBER:
                value = "<NUM>"
            elif token.type == tokenize.ERRORTOKEN and token.string.isspace():
                continue
            else:
                value = token.string.strip()
            if value:
                items.append((token.start[0], value))
        return _tokens_to_lines(items), "python_tokenize"
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # Historical snippets are often incomplete.  The fallback remains
        # deterministic and is explicitly exposed in the row provenance.
        return normalize_generic(code, hash_comments=True), "python_lexical_fallback"


def normalize_generic(
    code: str, *, hash_comments: bool = False, language: str | None = None,
) -> list[str]:
    stripped = _generic_without_comments_and_strings(
        code, hash_comments=hash_comments, language=language,
    )
    lines: list[str] = []
    for raw in stripped.splitlines():
        replaced = NUMBER_RE.sub(" <NUM> ", raw)
        tokens = TOKEN_RE.findall(replaced)
        if tokens:
            lines.append(" ".join(tokens))
    return lines


def normalize_snippet(code: Any, language: str) -> tuple[list[str], str]:
    text = source_text(code)
    if not text:
        return [], "empty_source"
    if language == "python":
        return normalize_python(text)
    if language in {"cpp", "c", "java"}:
        return normalize_generic(text, language=language), "c_style_lexical"
    return normalize_generic(text, hash_comments=True), "generic_lexical"


def deterministic_group_folds(groups: Sequence[str], folds: int, seed: int) -> tuple[np.ndarray, dict[str, int]]:
    if folds < 2:
        raise ValueError("fold count must be at least two")
    counts: dict[str, int] = defaultdict(int)
    for group in groups:
        counts[str(group)] += 1
    if len(counts) < folds:
        raise ValueError(f"{len(counts)} groups cannot populate {folds} folds")

    def tie_key(group: str) -> str:
        return sha256_text(f"{seed}\0{group}")

    ordered = sorted(counts, key=lambda group: (-counts[group], tie_key(group), group))
    fold_sizes = [0] * folds
    mapping: dict[str, int] = {}
    for group in ordered:
        target = min(range(folds), key=lambda number: (fold_sizes[number], number))
        mapping[group] = target
        fold_sizes[target] += counts[group]
    assignments = np.asarray([mapping[str(group)] for group in groups], dtype=np.int16)
    return assignments, mapping


def parse_query_totals(path: Path, expected: int) -> tuple[list[float], list[int]]:
    values: list[float] = []
    oovs: list[int] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            match = TOTAL_RE.match(line.strip())
            if not match:
                raise ValueError(f"unexpected KenLM query output at {path}:{number}: {line[:200]!r}")
            values.append(float(match.group(1)))
            oovs.append(int(match.group(2)))
    if len(values) != expected:
        raise ValueError(f"KenLM returned {len(values)} sentence scores; expected {expected}")
    return values, oovs


def aggregate_entropy(log10_probabilities: Sequence[float], token_counts: Sequence[int], percentile: float) -> float | None:
    if len(log10_probabilities) != len(token_counts):
        raise ValueError("probability/token cardinality mismatch")
    values = [
        -float(probability) * math.log2(10.0) / (int(tokens) + 2)
        for probability, tokens in zip(log10_probabilities, token_counts)
        if int(tokens) > 0 and math.isfinite(float(probability))
    ]
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), percentile))


def executable_version(path: Path, args: list[str]) -> str:
    result = subprocess.run([str(path), *args], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=30, check=False)
    return result.stdout.strip()[:4000]


def run_command(
    command: list[str], *, stdin: Path | None, stdout: Path, stderr: Path,
    environment: dict[str, str], timeout: float | None = None,
) -> None:
    with (stdin.open("rb") if stdin else open(os.devnull, "rb")) as input_handle, \
         stdout.open("wb") as output_handle, stderr.open("wb") as error_handle:
        result = subprocess.run(command, stdin=input_handle, stdout=output_handle, stderr=error_handle,
                                env=environment, timeout=timeout, check=False)
    if result.returncode:
        tail = stderr.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n{tail}")


def write_corpus(rows: Sequence[dict[str, Any]], train_indices: Iterable[int], path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    with path.open("wb") as handle:
        for index in train_indices:
            for line in rows[index]["fixed_lines"]:
                encoded = (line + "\n").encode("utf-8", errors="replace")
                handle.write(encoded)
                digest.update(encoded)
                count += 1
        handle.flush()
        os.fsync(handle.fileno())
    return count, digest.hexdigest()


def write_query_input(
    rows: Sequence[dict[str, Any]], test_indices: Iterable[int], side: str, path: Path,
) -> tuple[list[tuple[int, int, int]], int, str]:
    mapping: list[tuple[int, int, int]] = []
    digest = hashlib.sha256()
    line_cursor = 0
    with path.open("wb") as handle:
        for index in test_indices:
            lines = rows[index][f"{side}_lines"]
            start = line_cursor
            for line in lines:
                encoded = (line + "\n").encode("utf-8", errors="replace")
                handle.write(encoded)
                digest.update(encoded)
                line_cursor += 1
            mapping.append((index, start, line_cursor))
        handle.flush()
        os.fsync(handle.fileno())
    return mapping, line_cursor, digest.hexdigest()


def score_side(
    rows: list[dict[str, Any]], test_indices: list[int], side: str, model: Path, query: Path,
    work: Path, environment: dict[str, str], percentile: float,
) -> tuple[dict[int, tuple[float | None, int | None]], dict[str, Any]]:
    query_input = work / f"{side}.query.txt"
    query_output = work / f"{side}.query.out"
    query_error = work / f"{side}.query.err"
    mapping, line_count, input_hash = write_query_input(rows, test_indices, side, query_input)
    if line_count:
        run_command([str(query), "-v", "sentence", str(model)], stdin=query_input,
                    stdout=query_output, stderr=query_error, environment=environment)
        probabilities, oovs = parse_query_totals(query_output, line_count)
    else:
        probabilities, oovs = [], []
        query_output.write_text("", encoding="utf-8")
        query_error.write_text("", encoding="utf-8")

    scored: dict[int, tuple[float | None, int | None]] = {}
    for index, start, end in mapping:
        tokens = [len(line.split()) for line in rows[index][f"{side}_lines"]]
        value = aggregate_entropy(probabilities[start:end], tokens, percentile)
        scored[index] = (
            value,
            int(sum(oovs[start:end])) if value is not None else None,
        )
    evidence = {
        "side": side,
        "query_lines": line_count,
        "query_input_sha256": input_hash,
        "query_output_sha256": sha256_file(query_output),
        "query_stderr_sha256": sha256_file(query_error),
        "rows": len(mapping),
        "rows_with_score": sum(value is not None for value, _ in scored.values()),
        "total_oov_tokens": int(sum(
            value for _, value in scored.values() if value is not None
        )),
    }
    return scored, evidence


@dataclass(frozen=True)
class Runtime:
    lmplz: Path
    build_binary: Path
    query: Path
    boost: Path

    def environment(self) -> dict[str, str]:
        value = os.environ.copy()
        previous = value.get("LD_LIBRARY_PATH", "")
        value["LD_LIBRARY_PATH"] = str(self.boost) + (":" + previous if previous else "")
        value.update({"LC_ALL": "C", "LANG": "C"})
        return value


def python_dependency_info() -> dict[str, Any]:
    """Content/version provenance for normalization and numeric aggregation."""

    executable = Path(sys.executable).resolve()
    packages: dict[str, dict[str, str | None]] = {}
    for distribution in ("numpy", "pandas", "pyarrow", "PyYAML"):
        try:
            installed = importlib.metadata.distribution(distribution)
            record = installed.read_text("RECORD")
            packages[distribution] = {
                "version": installed.version,
                "installed_record_sha256": (
                    sha256_text(record) if record is not None else None
                ),
            }
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = {
                "version": "not_installed", "installed_record_sha256": None,
            }
    return {
        "implementation": platform.python_implementation(),
        "version": platform.python_version(),
        "version_detail": sys.version,
        "executable": {
            "path": str(executable),
            "sha256": sha256_file(executable) if executable.is_file() else None,
        },
        "platform": platform.platform(),
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
        "packages": packages,
    }


def runtime_library_inventory(directory: Path) -> list[dict[str, Any]]:
    """Hash the small pinned runtime directory used by KenLM's executables."""

    records: list[dict[str, Any]] = []
    for path in sorted(directory.iterdir(), key=lambda item: item.name):
        if path.is_file():
            records.append({
                "name": path.name,
                "path": str(path.resolve()),
                "sha256": sha256_file(path.resolve()),
                "bytes": path.resolve().stat().st_size,
            })
    return records


def dynamic_library_inventory(
    executable: Path, environment: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Resolve and hash the bounded shared-library closure reported by ldd."""

    completed = subprocess.run(
        ["ldd", str(executable)], env=dict(environment), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"cannot inventory dynamic dependencies for {executable}: "
            + completed.stdout[-2000:]
        )
    paths: set[Path] = set()
    for raw in completed.stdout.splitlines():
        line = raw.strip()
        if "=> not found" in line:
            raise RuntimeError(f"unresolved dynamic dependency for {executable}: {line}")
        candidate = ""
        if "=>" in line:
            candidate = line.split("=>", 1)[1].strip().split(" ", 1)[0]
        elif line.startswith("/"):
            candidate = line.split(" ", 1)[0]
        if candidate:
            path = Path(candidate).resolve()
            if path.is_file():
                paths.add(path)
    return [{
        "path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size,
    } for path in sorted(paths, key=lambda value: str(value))]


def validate_runtime(runtime: Runtime) -> dict[str, Any]:
    for path in (runtime.lmplz, runtime.build_binary, runtime.query):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"missing executable KenLM tool: {path}")
    if not runtime.boost.is_dir():
        raise FileNotFoundError(f"missing pinned Boost runtime: {runtime.boost}")
    environment = runtime.environment()
    probe = subprocess.run([str(runtime.lmplz), "--help"], env=environment, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=False)
    # KenLM's Boost program-options entrypoint intentionally returns 1 after
    # printing help, so success is established by the recognizable option
    # inventory rather than a Unix zero exit code.
    if "--discount_fallback" not in probe.stdout or "--order" not in probe.stdout:
        raise RuntimeError(f"lmplz runtime preflight failed: {probe.stdout[-4000:]}")
    def executable_record(path: Path) -> dict[str, Any]:
        return {
            "path": str(path), "sha256": sha256_file(path),
            "dynamic_libraries": dynamic_library_inventory(path, environment),
        }

    query_record = executable_record(runtime.query)
    query_record["version"] = executable_version(runtime.query, [])
    return {
        "lmplz": executable_record(runtime.lmplz),
        "build_binary": executable_record(runtime.build_binary),
        "query": query_record,
        "boost_runtime": {
            "path": str(runtime.boost),
            "files": runtime_library_inventory(runtime.boost),
        },
        "python_runtime": python_dependency_info(),
        "deterministic_environment": {"LC_ALL": "C", "LANG": "C"},
    }


def prepare_rows(frame: pd.DataFrame, language: str, folds: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    subset = frame[frame["language"].astype(str).str.lower().eq(language)].copy()
    subset = subset.sort_values("row_id", kind="stable").reset_index(drop=True)
    assignments, group_mapping = deterministic_group_folds(subset["repo_slug"].astype(str).tolist(), folds, seed)
    rows: list[dict[str, Any]] = []
    for position, row in enumerate(subset.to_dict(orient="records")):
        faulty_lines, faulty_normalizer = normalize_snippet(row.get("faulty_code"), language)
        fixed_lines, fixed_normalizer = normalize_snippet(row.get("fixed_code"), language)
        rows.append({
            "row_id": str(row["row_id"]), "language": language,
            "repo_slug": str(row["repo_slug"]), "fold": int(assignments[position]),
            "faulty_lines": faulty_lines, "fixed_lines": fixed_lines,
            "faulty_normalization_status": faulty_normalizer,
            "fixed_normalization_status": fixed_normalizer,
        })
    return rows, group_mapping


def expected_fold_identity(
    input_hash: str, semantics_hash: str, script_hash: str, runtime_info: dict[str, Any],
    language: str, fold: int, parameters: dict[str, Any], row_ids: Sequence[str],
) -> str:
    payload = {
        "input_sha256": input_hash, "semantics_sha256": semantics_hash,
        "script_sha256": script_hash, "runtime": runtime_info,
        "language": language, "fold": fold, "parameters": parameters,
        "row_ids_sha256": sha256_text("\n".join(row_ids) + "\n"),
    }
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def valid_completed_fold(manifest_path: Path, output_path: Path, model_path: Path, identity: str) -> bool:
    if not (manifest_path.is_file() and output_path.is_file() and model_path.is_file()):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return (
            manifest.get("complete") is True
            and manifest.get("fold_identity") == identity
            and manifest["outputs"]["rows"]["sha256"] == sha256_file(output_path)
            and manifest["outputs"]["model"]["sha256"] == sha256_file(model_path)
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def run_fold(
    rows: list[dict[str, Any]], *, language: str, fold: int, output_dir: Path,
    runtime: Runtime, runtime_info: dict[str, Any], input_hash: str, semantics_hash: str,
    script_hash: str, parameters: dict[str, Any], memory: str, force: bool,
) -> pd.DataFrame:
    fold_dir = output_dir / "models" / language / f"fold-{fold:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "folds" / language / f"fold-{fold:02d}.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_path = fold_dir / "fixed-code.binary"
    manifest_path = fold_dir / "manifest.json"
    test_indices = [index for index, row in enumerate(rows) if row["fold"] == fold]
    train_indices = [index for index, row in enumerate(rows) if row["fold"] != fold and row["fixed_lines"]]
    row_ids = [rows[index]["row_id"] for index in test_indices]
    identity = expected_fold_identity(input_hash, semantics_hash, script_hash, runtime_info,
                                      language, fold, parameters, row_ids)
    if valid_completed_fold(manifest_path, output_path, model_path, identity) and not force:
        return pd.read_parquet(output_path)
    if any(path.exists() for path in (manifest_path, output_path, model_path)) and not force:
        raise RuntimeError(f"incompatible partial/completed entropy fold at {fold_dir}; use --force deliberately")

    work = Path(tempfile.mkdtemp(prefix=f"entropy-{language}-{fold:02d}-", dir=str(fold_dir)))
    try:
        corpus = work / "fixed-training.txt"
        arpa = work / "fixed-code.arpa"
        temporary_model = work / "fixed-code.binary"
        lmplz_error = work / "lmplz.stderr"
        build_output = work / "build.stdout"
        build_error = work / "build.stderr"
        corpus_lines, corpus_hash = write_corpus(rows, train_indices, corpus)
        if corpus_lines == 0:
            raise RuntimeError(f"no eligible fixed-code training lines for {language} fold {fold}")
        environment = runtime.environment()
        run_command(
            [str(runtime.lmplz), "-o", str(parameters["order"]), "-S", memory, "--discount_fallback"],
            stdin=corpus, stdout=arpa, stderr=lmplz_error, environment=environment,
        )
        run_command(
            [str(runtime.build_binary), "trie", str(arpa), str(temporary_model)],
            stdin=None, stdout=build_output, stderr=build_error, environment=environment,
        )
        faulty, faulty_evidence = score_side(
            rows, test_indices, "faulty", temporary_model, runtime.query, work,
            environment, float(parameters["percentile"]),
        )
        fixed, fixed_evidence = score_side(
            rows, test_indices, "fixed", temporary_model, runtime.query, work,
            environment, float(parameters["percentile"]),
        )

        records: list[dict[str, Any]] = []
        for index in test_indices:
            row = rows[index]
            faulty_value, faulty_oov = faulty[index]
            fixed_value, fixed_oov = fixed[index]
            if faulty_value is None:
                status = "empty_faulty_normalization"
            else:
                status = "ok"
            records.append({
                "row_id": row["row_id"], "language": language, "repo_slug": row["repo_slug"],
                "entropy_fold": fold, "entropy": faulty_value, "entropy_fixed": fixed_value,
                "entropy_repair_delta": (
                    fixed_value - faulty_value if faulty_value is not None and fixed_value is not None else None
                ),
                "entropy_status": status,
                "entropy_fixed_status": "ok" if fixed_value is not None else "empty_fixed_normalization",
                "entropy_faulty_line_count": len(row["faulty_lines"]),
                "entropy_fixed_line_count": len(row["fixed_lines"]),
                "entropy_faulty_oov_tokens": faulty_oov,
                "entropy_fixed_oov_tokens": fixed_oov,
                "entropy_faulty_normalization": row["faulty_normalization_status"],
                "entropy_fixed_normalization": row["fixed_normalization_status"],
                "entropy_model_id": identity,
            })
        output = pd.DataFrame(records).sort_values("row_id", kind="stable")
        atomic_parquet(output, output_path)
        temporary_model.replace(model_path)
        manifest = {
            "stage": "entropy_metric_fold", "created_at_utc": utcnow(), "complete": True,
            "fold_identity": identity, "language": language, "fold": fold,
            "parameters": parameters,
            "training": {"eligible_rows": len(train_indices), "normalized_lines": corpus_lines,
                         "corpus_sha256": corpus_hash},
            "testing": {"rows": len(test_indices), "repositories": len({rows[i]['repo_slug'] for i in test_indices}),
                        "faulty": faulty_evidence, "fixed": fixed_evidence},
            "commands": {
                "lmplz": [str(runtime.lmplz), "-o", str(parameters["order"]), "-S", memory,
                           "--discount_fallback"],
                "build_binary": [str(runtime.build_binary), "trie", "<arpa>", "<binary>"],
                "query": [str(runtime.query), "-v", "sentence", "<binary>"],
            },
            "logs": {
                "lmplz_stderr_sha256": sha256_file(lmplz_error),
                "build_stdout_sha256": sha256_file(build_output),
                "build_stderr_sha256": sha256_file(build_error),
                "arpa_sha256": sha256_file(arpa),
            },
            "outputs": {
                "rows": {"path": str(output_path), "sha256": sha256_file(output_path), "count": len(output)},
                "model": {"path": str(model_path), "sha256": sha256_file(model_path),
                          "bytes": model_path.stat().st_size},
            },
        }
        atomic_json(manifest_path, manifest)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--semantics", type=Path, default=DEFAULT_SEMANTICS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--kenlm-bin", type=Path, default=DEFAULT_KENLM)
    parser.add_argument("--boost-lib", type=Path, default=DEFAULT_BOOST)
    parser.add_argument("--language", action="append", choices=LANGUAGES)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--percentile", type=float, default=90.0)
    parser.add_argument("--memory", default="20%")
    parser.add_argument("--limit", type=int, help="Deterministic per-language smoke subset only.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    semantics = yaml.safe_load(args.semantics.read_text(encoding="utf-8"))
    if semantics["protocol"]["model_partition"] != "language":
        raise ValueError("semantic contract requires language-partitioned models")
    if not 0.0 <= args.percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    runtime = Runtime(args.kenlm_bin / "lmplz", args.kenlm_bin / "build_binary",
                      args.kenlm_bin / "query", args.boost_lib)
    runtime_info = validate_runtime(runtime)
    frame = read_table(args.ledger)
    required = {"row_id", "language", "repo_slug", "faulty_code", "fixed_code",
                "included_in_extractable_universe"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"ledger lacks required columns: {sorted(missing)}")
    frame = frame[frame["included_in_extractable_universe"].fillna(False).astype(bool)].copy()
    if frame["row_id"].astype(str).duplicated().any():
        raise ValueError("ledger row_id is not globally unique")
    languages = args.language or list(LANGUAGES)
    frame = frame[frame["language"].astype(str).str.lower().isin(languages)].copy()
    if args.limit is not None:
        frame = frame.sort_values(["language", "row_id"], kind="stable").groupby("language", sort=False).head(args.limit)

    input_hash = sha256_file(args.ledger)
    semantics_hash = sha256_file(args.semantics)
    script_hash = sha256_file(SCRIPT)
    parameters = {
        "folds": args.folds, "seed": args.seed, "order": args.order,
        "percentile": args.percentile, "memory": args.memory, "limit_per_language": args.limit,
        "split_unit": "repo_slug", "model_partition": "language", "training_side": "fixed",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignment_parts: list[pd.DataFrame] = []
    prepared: dict[str, tuple[list[dict[str, Any]], dict[str, int]]] = {}
    for language in languages:
        rows, group_mapping = prepare_rows(frame, language, args.folds, args.seed)
        prepared[language] = (rows, group_mapping)
        assignment_parts.append(pd.DataFrame({
            "row_id": [row["row_id"] for row in rows], "language": language,
            "repo_slug": [row["repo_slug"] for row in rows],
            "entropy_fold": [row["fold"] for row in rows],
        }))
    assignments = pd.concat(assignment_parts, ignore_index=True)
    if assignments.groupby(["language", "repo_slug"])["entropy_fold"].nunique().max() != 1:
        raise AssertionError("repository crosses entropy folds")
    assignment_path = args.output_dir / "fold_assignments.parquet"
    atomic_parquet(assignments.sort_values("row_id", kind="stable"), assignment_path)

    preflight = {
        "stage": "entropy_metric_preflight", "created_at_utc": utcnow(),
        "generated_by": str(SCRIPT.relative_to(ROOT)), "generated_by_sha256": script_hash,
        "inputs": {"ledger": {"path": str(args.ledger), "sha256": input_hash, "rows": len(frame)},
                   "semantics": {"path": str(args.semantics), "sha256": semantics_hash}},
        "runtime": runtime_info, "parameters": parameters,
        "fold_assignments": {"path": str(assignment_path), "sha256": sha256_file(assignment_path),
                             "rows": len(assignments)},
        "language_counts": {str(k): int(v) for k, v in assignments.language.value_counts().sort_index().items()},
        "fold_counts": {
            language: {str(k): int(v) for k, v in part.entropy_fold.value_counts().sort_index().items()}
            for language, part in assignments.groupby("language", sort=True)
        },
        "prepared_only": bool(args.prepare_only),
    }
    atomic_json(args.output_dir / "preflight.json", preflight)
    if args.prepare_only:
        print(json.dumps(preflight, indent=2), flush=True)
        return

    outputs: list[pd.DataFrame] = []
    for language in languages:
        rows, _ = prepared[language]
        for fold in range(args.folds):
            print(f"[{utcnow()}] entropy {language} fold {fold + 1}/{args.folds}", flush=True)
            outputs.append(run_fold(
                rows, language=language, fold=fold, output_dir=args.output_dir,
                runtime=runtime, runtime_info=runtime_info, input_hash=input_hash,
                semantics_hash=semantics_hash, script_hash=script_hash,
                parameters=parameters, memory=args.memory, force=args.force,
            ))
    combined = pd.concat(outputs, ignore_index=True).sort_values("row_id", kind="stable")
    if len(combined) != len(frame) or combined.row_id.nunique() != len(frame):
        raise AssertionError(f"entropy output cardinality mismatch: {len(combined)} vs {len(frame)}")
    output_path = args.output_dir / "entropy_metrics.parquet"
    atomic_parquet(combined, output_path)
    manifest = {
        **preflight, "stage": "entropy_metrics", "created_at_utc": utcnow(), "complete": True,
        "prepared_only": False,
        "outputs": {
            "metrics": {"path": str(output_path), "sha256": sha256_file(output_path), "rows": len(combined)},
            "fold_assignments": {"path": str(assignment_path), "sha256": sha256_file(assignment_path)},
        },
        "status_counts": {str(k): int(v) for k, v in combined.entropy_status.value_counts().sort_index().items()},
        "non_null": {"entropy": int(combined.entropy.notna().sum()),
                     "entropy_fixed": int(combined.entropy_fixed.notna().sum()),
                     "entropy_repair_delta": int(combined.entropy_repair_delta.notna().sum())},
    }
    atomic_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
