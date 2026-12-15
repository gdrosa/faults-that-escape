#!/usr/bin/env python3
"""Riporta, per ogni partizione, gli intervalli di gruppi non coperti da alcun
manifesto: cioe' esattamente il lavoro che non e' stato dimostrato.

Serve a chiudere il run dicendo cosa manca con precisione, invece che a stima.
"""
import json
from pathlib import Path
import pyarrow.parquet as pq

REQ = Path("data/production/project_metric_request_shards/faulty")
OUT = Path("data/production/project_metric_outputs/faulty")


def covered(partition_dir: Path) -> tuple[list[tuple[int, int]], bool]:
    spans, full = [], False
    manifests = list(partition_dir.glob("run-*.manifest.json"))
    for sub in partition_dir.iterdir():
        if sub.is_dir() and sub.name.startswith("w"):
            manifests.extend(sub.glob("run-*.manifest.json"))
    for path in manifests:
        sel = json.loads(path.read_text(encoding="utf-8"))["selection"]
        start, limit = sel["start_group"], sel["limit_revisions"]
        if limit is None:
            full = True
            continue
        spans.append((start, start + limit))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged, full


total_missing = 0
for f in sorted(REQ.glob("shard-*-of-032.parquet")):
    pid = f.name.split("-")[1]
    exp = pq.ParquetFile(f).metadata.num_rows
    d = OUT / f"shard-{pid}-of-032"
    if not d.exists():
        print(f"shard-{pid}: MAI AVVIATA, {exp} righe attese")
        total_missing += exp
        continue
    prod = sum(1 for p in d.rglob("part-*.jsonl") for _ in p.open("rb"))
    if prod >= exp:
        continue
    merged, full = covered(d)
    total_missing += exp - prod
    tail = merged[-1][1] if merged else 0
    print(f"shard-{pid}: {prod}/{exp} righe, mancano {exp - prod}"
          f" | coperto fino al gruppo {tail}"
          f" | intervalli {merged[:4]}{' ...' if len(merged) > 4 else ''}"
          f"{' | FULL-PASS' if full else ''}")
print(f"\ntotale righe non prodotte: {total_missing}")
