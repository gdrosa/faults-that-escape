#!/usr/bin/env python3
"""Launch one explicitly bounded, cache-resumable issue API batch safely.

This wrapper is a no-op unless ``--execute`` is present. Tokens are accepted
only through the environment and are never placed in argv or printed. Each
successful batch is followed by the strictly offline inventory, so reruns skip
immutable cached responses and expose the remaining endpoint plan.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
EXTRACTOR = SCRIPT.with_name("issue_lifecycle_metrics.py")
MAX_DEFAULT_BATCH = 4_000


def clean(value: str | None) -> str:
    return (value or "").strip()


def token_readiness() -> tuple[bool, dict[str, object]]:
    single = bool(clean(os.environ.get("GITHUB_TOKEN")))
    multiple = bool([item for item in os.environ.get("GITHUB_TOKENS", "").split(",") if item.strip()])
    token_file_text = clean(os.environ.get("GITHUB_TOKENS_FILE"))
    token_file = Path(token_file_text).expanduser() if token_file_text else None
    file_exists = bool(token_file and token_file.is_file())
    file_nonempty = False
    file_permissions_private = None
    if file_exists and token_file is not None:
        file_nonempty = any(line.strip() for line in token_file.read_text(encoding="utf-8").splitlines())
        file_permissions_private = not bool(stat.S_IMODE(token_file.stat().st_mode) & 0o077)
    ready = single or multiple or bool(file_exists and file_nonempty and file_permissions_private)
    return ready, {
        "GITHUB_TOKEN_present": single,
        "GITHUB_TOKENS_present": multiple,
        "GITHUB_TOKENS_FILE_present": bool(token_file_text),
        "GITHUB_TOKENS_FILE_exists": file_exists,
        "GITHUB_TOKENS_FILE_nonempty": file_nonempty,
        "GITHUB_TOKENS_FILE_permissions_private": file_permissions_private,
        "token_values_reported": False,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--request-limit", type=int, required=True,
        help=f"hard request cap for this batch (normally 1..{MAX_DEFAULT_BATCH})",
    )
    result.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    result.add_argument("--timeout", type=float, default=30.0)
    result.add_argument(
        "--allow-over-4000", action="store_true",
        help="permit a larger explicit cap; rate headers still halt the batch",
    )
    result.add_argument(
        "--execute", action="store_true",
        help="actually run; without this flag the launcher only validates and prints a redacted plan",
    )
    return result


def main() -> int:
    args = parser().parse_args()
    if args.request_limit <= 0:
        raise SystemExit("--request-limit must be positive")
    if args.request_limit > MAX_DEFAULT_BATCH and not args.allow_over_4000:
        raise SystemExit(
            f"request limit exceeds the conservative {MAX_DEFAULT_BATCH}-request guard; "
            "pass --allow-over-4000 only after reviewing current rate headers"
        )
    if args.timeout <= 0:
        raise SystemExit("--timeout must be positive")
    token_ready, token_status = token_readiness()
    command = [
        sys.executable, str(EXTRACTOR), "extract", "--online",
        "--network-request-limit", str(args.request_limit),
        "--workers", str(args.workers), "--timeout", str(args.timeout),
    ]
    report = {
        "execute_requested": args.execute,
        "request_limit": args.request_limit,
        "workers": args.workers,
        "token_readiness": token_status,
        "token_ready": token_ready,
        "command_without_secrets": command,
        "resume_contract": (
            "Rerun the same launcher after reviewing the refreshed offline plan; immutable "
            "cache hits are skipped and the hard cap applies anew to that process."
        ),
        "automatic_wait_or_retry": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not args.execute:
        return 0
    if not token_ready:
        raise SystemExit(
            "execution refused: set GITHUB_TOKEN, GITHUB_TOKENS, or a private (mode 0600) "
            "GITHUB_TOKENS_FILE; token values must not be command-line arguments"
        )
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(command, cwd=EXPERIMENT, env=environment, check=False)
    if result.returncode != 0:
        return int(result.returncode)
    # Refresh the exact gap plan with networking disabled. This makes every
    # subsequent invocation resumable without guessing what the prior batch did.
    inventory = subprocess.run(
        [sys.executable, str(EXTRACTOR), "inventory"],
        cwd=EXPERIMENT, env=environment, check=False,
    )
    return int(inventory.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
