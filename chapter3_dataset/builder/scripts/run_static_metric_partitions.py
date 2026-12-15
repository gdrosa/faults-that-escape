#!/usr/bin/env python3
"""Run prepared source-metric partitions in isolated resumable workers.

Each prepared Parquet shard is read exactly once by one custom extractor
process and writes to its own output directory.  Candidate runs require an
explicit partition subset.  A population run additionally requires the
``--full-pass`` acknowledgement and a benchmark report that approves the
static launch.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from custom_static_metrics import (
    CONTRACT_PATH as PAPER_CONTRACT,
    EXPERIMENT,
    SEMANTICS_PATH,
    sha256_file,
)


SCRIPT = Path(__file__).resolve()
ENGINE = SCRIPT.with_name("custom_static_metrics.py")
BENCHMARK = SCRIPT.with_name("benchmark_static_partitions.py")
VALIDATOR = SCRIPT.with_name("validate_static_metric_shards.py")
CONTRACT = EXPERIMENT / "config/metric_pipeline_artifacts.yaml"
SHARD_RE = re.compile(r"shard-(\d+)-of-(\d+)\.parquet$")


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


def discover(input_dir: Path) -> list[tuple[int, int, Path]]:
    result: list[tuple[int, int, Path]] = []
    for path in sorted(input_dir.glob("shard-*-of-*.parquet")):
        match = SHARD_RE.fullmatch(path.name)
        if not match:
            continue
        result.append((int(match.group(1)), int(match.group(2)), path.resolve()))
    if not result:
        raise ValueError(f"no prepared Parquet shards in {input_dir}")
    totals = {total for _, total, _ in result}
    indices = [index for index, _, _ in result]
    if len(totals) != 1 or len(indices) != len(set(indices)):
        raise ValueError("prepared shard names have mixed totals or duplicate indices")
    expected = next(iter(totals))
    if sorted(indices) != list(range(expected)):
        raise ValueError(f"prepared shard set is incomplete: found {len(indices)} of {expected}")
    return result


def benchmark_approved(
    path: Path, *, source_side: str, request_items: Sequence[tuple[int, int, Path]],
) -> tuple[bool, list[str]]:
    """Fail closed unless the benchmark binds this exact reviewed launch."""

    value = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if value.get("engine") != "benchmark_static_partitions":
        errors.append("benchmark engine mismatch")
    if value.get("bounded_benchmark_only") is not True:
        errors.append("benchmark bounded-run declaration missing")
    if value.get("source_side") != source_side:
        errors.append("benchmark source side mismatch")
    if value.get("full_launch_recommended") is not True:
        errors.append("benchmark does not approve a full launch")
    grammar = value.get("grammar_smoke", {})
    if grammar.get("valid") is not True or grammar.get("source_proof_complete") is not True:
        errors.append("four-language grammar/source-proof smoke is not valid")
    if grammar.get("languages") != ["c", "cpp", "java", "python"]:
        errors.append("grammar smoke language set differs")
    current_contracts = {
        str(CONTRACT): sha256_file(CONTRACT),
        str(PAPER_CONTRACT): sha256_file(PAPER_CONTRACT),
        str(SEMANTICS_PATH): sha256_file(SEMANTICS_PATH),
    }
    if value.get("contracts") != current_contracts:
        errors.append("benchmark contract hashes differ from current reviewed contracts")
    current_implementations = {
        str(BENCHMARK): sha256_file(BENCHMARK),
        str(SCRIPT): sha256_file(SCRIPT),
        str(ENGINE): sha256_file(ENGINE),
        str(VALIDATOR): sha256_file(VALIDATOR),
    }
    if value.get("implementations") != current_implementations:
        errors.append("benchmark implementation hashes differ from current reviewed tools")
    expected_inputs = {
        str(item[2].resolve()): sha256_file(item[2].resolve()) for item in request_items
    }
    declared_inputs = {
        str(Path(str(item.get("path", ""))).resolve()): str(item.get("sha256", ""))
        for item in value.get("inputs", []) if isinstance(item, dict)
    }
    if declared_inputs != expected_inputs:
        errors.append("benchmark request shard path/hash set differs from launch inputs")
    scaling = value.get("end_to_end_scaling", [])
    if not scaling or any(
        item.get("validation_exit_code") != 0
        or item.get("validation", {}).get("valid") is not True
        or item.get("validation", {}).get("source_proof_complete") is not True
        for item in scaling
    ):
        errors.append("benchmark scaling runs lack complete independent source proof")
    return not errors, errors


def run_one(
    item: tuple[int, int, Path], *, output_root: Path, log_dir: Path,
    source_side: str, shard_size: int, resume: bool,
) -> dict[str, Any]:
    index, total, input_path = item
    name = f"shard-{index:03d}-of-{total:03d}"
    output_dir = output_root / name
    command = [
        sys.executable, str(ENGINE), "--input", str(input_path),
        "--output-dir", str(output_dir), "--source-side", source_side,
        "--shard-size", str(shard_size), "--resume" if resume else "--no-resume",
    ]
    started = time.monotonic()
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    wall_seconds = time.monotonic() - started
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{name}.stdout.log"
    stderr_path = log_dir / f"{name}.stderr.log"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    return {
        "partition": index, "partition_total": total,
        "input": {"path": str(input_path), "sha256": sha256_file(input_path)},
        "output_dir": str(output_dir), "command": command,
        "exit_code": completed.returncode, "wall_seconds": wall_seconds,
        "stdout_log": str(stdout_path), "stderr_log": str(stderr_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-side", choices=("faulty", "fixed"), required=True)
    parser.add_argument("--max-workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--partition-id", type=int, action="append", default=[])
    parser.add_argument("--limit-partitions", type=int)
    parser.add_argument("--full-pass", action="store_true")
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.max_workers < 1 or args.shard_size < 1:
        parser.error("--max-workers and --shard-size must be positive")
    if args.limit_partitions is not None and args.limit_partitions < 1:
        parser.error("--limit-partitions must be positive")

    all_items = discover(args.input_dir.resolve())
    selected = all_items
    if args.partition_id:
        requested = set(args.partition_id)
        selected = [item for item in selected if item[0] in requested]
        missing = sorted(requested - {item[0] for item in selected})
        if missing:
            parser.error(f"partition IDs do not exist: {missing}")
    if args.limit_partitions is not None:
        selected = selected[:args.limit_partitions]
    selecting_subset = len(selected) != len(all_items)
    if not args.full_pass and not (args.partition_id or args.limit_partitions is not None):
        parser.error("candidate runs require --partition-id or --limit-partitions")
    if args.full_pass:
        if selecting_subset:
            parser.error("--full-pass cannot be combined with a partition subset")
        if args.benchmark_report is None or not args.benchmark_report.is_file():
            parser.error("--full-pass requires --benchmark-report")
        approved, benchmark_errors = benchmark_approved(
            args.benchmark_report.resolve(), source_side=args.source_side,
            request_items=all_items,
        )
        if not approved:
            parser.error("benchmark gate failed: " + "; ".join(benchmark_errors))

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    log_dir = output_root / "_logs"
    started_utc = datetime.now(timezone.utc).isoformat()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.max_workers, len(selected))) as pool:
        futures = [
            pool.submit(
                run_one, item, output_root=output_root, log_dir=log_dir,
                source_side=args.source_side, shard_size=args.shard_size,
                resume=args.resume,
            )
            for item in selected
        ]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    results.sort(key=lambda item: item["partition"])
    failed = [item for item in results if item["exit_code"] != 0]
    manifest = {
        "schema_version": 1, "engine": "run_static_metric_partitions",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_utc": started_utc, "source_side": args.source_side,
        "candidate_run": not args.full_pass, "full_pass": bool(args.full_pass),
        "all_partition_count": len(all_items), "selected_partition_count": len(selected),
        "successful_partition_count": len(results) - len(failed),
        "failed_partition_count": len(failed),
        "complete": args.full_pass and not failed and len(selected) == len(all_items),
        "max_workers": args.max_workers, "resume": bool(args.resume),
        "results": results,
        "benchmark_report": (
            {"path": str(args.benchmark_report.resolve()), "sha256": sha256_file(args.benchmark_report.resolve())}
            if args.benchmark_report else None
        ),
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "implementations": {
            str(SCRIPT): sha256_file(SCRIPT), str(ENGINE): sha256_file(ENGINE),
        },
    }
    manifest_path = (
        args.manifest.resolve() if args.manifest
        else output_root / "partition_run_manifest.json"
    )
    atomic_json(manifest, manifest_path)
    print(json.dumps({
        "manifest": str(manifest_path), "selected_partitions": len(selected),
        "successful_partitions": len(results) - len(failed),
        "failed_partitions": len(failed), "complete": manifest["complete"],
    }, indent=2, sort_keys=True))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
