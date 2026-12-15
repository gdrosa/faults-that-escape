#!/usr/bin/env python3
"""Freeze NVD affected-version evidence for the DESSERT zero-day CVEs.

This script creates a provenance overlay only.  It never reads or writes the
thesis residual/prerelease label files.  A DESSERT CVE is marked as a
release-affected zero-day only when the NVD configuration contains at least one
vulnerable CPE with either a concrete version or an explicit version boundary.

The yearly NVD JSON 2.0 feed hashes are recorded so that the evidence snapshot
can be identified even though NVD updates its feeds over time.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


NVD_FEED_TEMPLATE = "https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-{year}.json.gz"
VERSION_BOUND_KEYS = (
    "versionStartIncluding",
    "versionStartExcluding",
    "versionEndIncluding",
    "versionEndExcluding",
)
PLACEHOLDER_VERSIONS = {"", "*", "-", "na", "n/a"}


def default_tesi_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_meta(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if separator:
            result[key.strip()] = value.strip()
    return result


def download(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "residual-taxonomy-nvd-overlay/1.0"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def split_cpe(criteria: str) -> list[str]:
    """Split a CPE 2.3 name without splitting backslash-escaped colons."""
    return re.split(r"(?<!\\):", criteria)


def has_version_evidence(match: dict) -> bool:
    if any(str(match.get(key, "")).casefold() not in PLACEHOLDER_VERSIONS
           for key in VERSION_BOUND_KEYS):
        return True
    parts = split_cpe(str(match.get("criteria", "")))
    version = parts[5].casefold() if len(parts) > 5 else ""
    return version not in PLACEHOLDER_VERSIONS


def vulnerable_matches(configurations: list[dict]) -> list[dict]:
    matches: list[dict] = []

    def visit(nodes: list[dict], inherited_negation: bool = False) -> None:
        for node in nodes or []:
            negated = inherited_negation ^ bool(node.get("negate", False))
            if not negated:
                matches.extend(
                    match for match in (node.get("cpeMatch") or [])
                    if match.get("vulnerable") is True
                )
            visit(node.get("nodes") or [], negated)

    for configuration in configurations or []:
        visit(configuration.get("nodes") or [])
    return matches


def wilson_interval(successes: int, trials: int) -> list[float]:
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    centre = proportion + z * z / (2.0 * trials)
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / trials
        + z * z / (4.0 * trials * trials)
    )
    return [(centre - radius) / denominator, (centre + radius) / denominator]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesi-root", type=Path, default=default_tesi_root())
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    tesi_root = args.tesi_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dessert_path = tesi_root / "material/datasets/zeroday/cpp/zeroday_cpp.csv"

    dessert: dict[str, dict[str, set[str] | int]] = {}
    with dessert_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cve_id = row["cve_id"].upper()
            item = dessert.setdefault(
                cve_id,
                {"projects": set(), "commits": set(), "function_rows": 0},
            )
            item["projects"].add(row["project"])
            item["commits"].add(row["commit_sha"])
            item["function_rows"] += 1

    by_year: dict[str, set[str]] = defaultdict(set)
    for cve_id in dessert:
        by_year[cve_id.split("-")[1]].add(cve_id)

    records: dict[str, dict] = {}
    feed_manifest: dict[str, dict] = {}
    for year, wanted in sorted(by_year.items()):
        url = NVD_FEED_TEMPLATE.format(year=year)
        compressed = download(url)
        uncompressed = gzip.decompress(compressed)
        actual_sha256 = hashlib.sha256(uncompressed).hexdigest()
        meta_url = url.removesuffix(".json.gz") + ".meta"
        meta = parse_meta(download(meta_url).decode("utf-8"))
        expected_sha256 = meta.get("sha256", "").casefold()
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise SystemExit(
                f"NVD {year} feed changed during retrieval: "
                f"expected {expected_sha256}, obtained {actual_sha256}"
            )
        feed_manifest[year] = {
            "url": url,
            "last_modified": meta.get("lastModifiedDate"),
            "uncompressed_sha256": actual_sha256,
            "compressed_bytes": len(compressed),
            "uncompressed_bytes": len(uncompressed),
        }
        feed = json.loads(uncompressed)
        for wrapper in feed.get("vulnerabilities", []):
            record = wrapper.get("cve", {})
            if record.get("id") in wanted:
                records[record["id"]] = record

    missing = sorted(set(dessert) - set(records))
    if missing:
        raise SystemExit("DESSERT CVEs absent from NVD snapshot: " + ", ".join(missing))

    overlay_rows: list[dict] = []
    match_rows: list[dict] = []
    for cve_id in sorted(dessert):
        record = records[cve_id]
        matches = vulnerable_matches(record.get("configurations") or [])
        versioned = [match for match in matches if has_version_evidence(match)]
        verified = bool(versioned)
        metadata = dessert[cve_id]
        overlay_rows.append({
            "cve_id": cve_id,
            "dessert_projects": len(metadata["projects"]),
            "dessert_fixing_commits": len(metadata["commits"]),
            "dessert_vulnerable_function_rows": metadata["function_rows"],
            "zero_day_provenance": "dessert_source_asserted_historical_zero_day",
            "nvd_vuln_status": record.get("vulnStatus", ""),
            "nvd_published": record.get("published", ""),
            "nvd_last_modified": record.get("lastModified", ""),
            "nvd_vulnerable_cpe_matches": len(matches),
            "nvd_versioned_vulnerable_cpe_matches": len(versioned),
            "affected_version_evidence": verified,
            "residuality_overlay": (
                "release_affected_zero_day" if verified
                else "release_boundary_unverified"
            ),
            "security_subclass_membership": (
                "verified_S_R_member" if verified else "not_inferred"
            ),
            "nvd_feed_year": cve_id.split("-")[1],
        })
        for match in matches:
            match_rows.append({
                "cve_id": cve_id,
                "criteria": match.get("criteria", ""),
                "match_criteria_id": match.get("matchCriteriaId", ""),
                "version_start_including": match.get("versionStartIncluding", ""),
                "version_start_excluding": match.get("versionStartExcluding", ""),
                "version_end_including": match.get("versionEndIncluding", ""),
                "version_end_excluding": match.get("versionEndExcluding", ""),
                "affected_version_evidence": has_version_evidence(match),
            })

    verified = sum(row["affected_version_evidence"] for row in overlay_rows)
    snapshot = {
        "schema": "dessert-nvd-lifecycle-overlay-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "security_subclass/fetch_nvd_lifecycle.py",
        "dessert_source": str(dessert_path),
        "dessert_source_sha256": hashlib.sha256(dessert_path.read_bytes()).hexdigest(),
        "nvd_feed_manifest": feed_manifest,
        "counts": {
            "dessert_source_asserted_zero_day_cves": len(overlay_rows),
            "nvd_records_found": len(records),
            "release_affected_zero_day_cves": verified,
            "version_level_unverified_cves": len(overlay_rows) - verified,
        },
        "version_evidence_coverage": {
            "numerator": verified,
            "denominator": len(overlay_rows),
            "proportion": verified / len(overlay_rows),
            "wilson_95": wilson_interval(verified, len(overlay_rows)),
            "interpretation": (
                "Coverage of the fixed DESSERT CVE collection by explicit NVD "
                "affected-version evidence; not a population-sampling interval."
            ),
        },
        "classification_rule": (
            "DESSERT source-asserted zero-day provenance plus at least one NVD "
            "vulnerable CPE with a concrete version or explicit version boundary."
        ),
        "lifecycle_label_invariant": {
            "existing_labels_modified": False,
            "statement": (
                "This external overlay does not read or rewrite the inherited "
                "residual/prerelease label files."
            ),
        },
    }

    overlay_fields = list(overlay_rows[0])
    with (out_dir / "nvd_lifecycle_overlay.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=overlay_fields)
        writer.writeheader()
        writer.writerows(overlay_rows)

    match_fields = list(match_rows[0])
    with (out_dir / "nvd_affected_version_evidence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=match_fields)
        writer.writeheader()
        writer.writerows(match_rows)

    (out_dir / "nvd_lifecycle_snapshot.json").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(snapshot, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
