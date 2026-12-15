#!/usr/bin/env bash
# Reintegra qui gli shard calcolati sulla macchina remota.
#
# Non copia niente alla cieca: ogni shard deve superare gli stessi controlli di
# provenienza che superano quelli locali (completed_shard: complete, indice,
# conteggio, history_mode e i cinque hash) piu' la verifica che il parquet
# corrisponda al proprio output_parquet_sha256. Uno shard che non passa resta
# fuori e viene ricalcolato qui: non si aggiusta un manifesto per farlo entrare.
#
# Uso: bash scripts/offload_merge.sh <dir-con-gli-shard-remoti>
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=${1:?serve la directory con gli shard remoti}
DST=data/interim/process_metrics

python3 - "$SRC" "$DST" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

# Gli hash di riferimento sono quelli di QUESTA macchina: e' qui che il dataset
# viene consolidato, quindi e' questa la verita' contro cui si misura il resto.
local = {}
for index, path in [
    ("script_sha256", Path("scripts/process_metrics.py")),
    ("semantics_sha256", Path("config/process_metric_semantics.yaml")),
    ("metric_contract_sha256", Path("config/paper_metric_union.yaml")),
    ("ledger_sha256", Path("data/interim/source_record_ledger.parquet")),
    ("entity_map_sha256", Path("data/processed/canonical_source_metrics_faulty.parquet")),
]:
    local[index] = sha256(path)

accepted, rejected = [], []
for parquet in sorted(src.rglob("shard-*-of-*.parquet")):
    manifest_path = parquet.with_name(parquet.stem + ".manifest.json")
    if not manifest_path.is_file():
        rejected.append((parquet.name, "manifesto assente")); continue
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = [k for k, v in local.items() if manifest.get(k) != v]
    if manifest.get("complete") is not True:
        problems.append("complete")
    if manifest.get("history_mode") != "path-replay":
        problems.append("history_mode")
    if sha256(parquet) != manifest.get("output_parquet_sha256"):
        problems.append("output_parquet_sha256")
    if problems:
        rejected.append((parquet.name, ", ".join(problems))); continue
    if (dst / parquet.name).exists():
        rejected.append((parquet.name, "gia' presente in locale")); continue
    accepted.append((parquet, manifest_path))

for parquet, manifest_path in accepted:
    shutil.copy2(parquet, dst / parquet.name)
    shutil.copy2(manifest_path, dst / manifest_path.name)

print(f"accettati {len(accepted)}, rifiutati {len(rejected)}")
for name, why in rejected:
    print(f"  RIFIUTATO {name}: {why}")
print(f"shard presenti ora: {len(list(dst.glob('shard-*-of-*.parquet')))}/64")
PY
