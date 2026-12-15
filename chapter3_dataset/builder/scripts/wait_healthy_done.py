#!/usr/bin/env python3
"""Esce quando le sole partizioni incomplete sono quelle patologiche.

Segnala il momento in cui conviene riavviare l'orchestratore con una finestra
corta dedicata a 006 e 011, invece di controllare a mano ogni ora.
"""
import time
from pathlib import Path
import pyarrow.parquet as pq

SICK = {"006", "011"}
req = Path("data/production/project_metric_request_shards/faulty")
out = Path("data/production/project_metric_outputs/faulty")

while True:
    open_healthy = []
    for f in sorted(req.glob("shard-*-of-032.parquet")):
        pid = f.name.split("-")[1]
        if pid in SICK:
            continue
        exp = pq.ParquetFile(f).metadata.num_rows
        d = out / f"shard-{pid}-of-032"
        prod = sum(1 for p in d.rglob("part-*.jsonl") for _ in p.open("rb")) if d.exists() else 0
        if prod < exp:
            open_healthy.append((pid, exp - prod))
    if not open_healthy:
        print("TRANSIZIONE: tutte le partizioni sane sono complete, restano solo 006 e 011")
        break
    time.sleep(600)
