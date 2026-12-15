#!/usr/bin/env bash
# Produzione process metrics, passata completa sui 64 shard.
# 8 worker esterni invece dei 16 possibili: la macchina e' la postazione di
# lavoro dell'utente e deve restare usabile. Tetto di memoria generoso ma non
# totale: memory.high troppo basso strozza i motori (lezione della fase project,
# +47% alzandolo da 20 a 23 GiB), memory.max evita che si mangino tutto.
# --engine-workers non e' vincolato dal gate (benchmark_approval valida solo il
# conteggio esterno). A 10x1 restavano 10 core fermi su 20: i thread interni
# servono a occuparli. Sono thread nello stesso processo, quindi il guadagno
# dipende da quanto tempo si passa nei sottoprocessi git, che il GIL lo
# rilasciano. I tetti salgono con il secondo thread: ogni worker tiene stato
# thread-local suo.
set -uo pipefail
cd "$(dirname "$0")/.."
# Il tetto ha due modi di sbagliare, e vanno tenuti presenti entrambi.
#
# TROPPO BASSO: con MemoryHigh=18G la corsa e' rimasta incollata al tetto per
# otto ore sui repo grandi (intellij-community, kotlin): page cache reclamata a
# 684 KB, 184 milioni di eventi memory.high, throughput da 2.700 a 191 righe/h.
#
# TROPPO ALTO: a 25G il cgroup arriva a 22,4 GB di cui quasi tutto page cache, e
# il reclaim GLOBALE, per non buttare via cache calda, sfratta invece l'anon
# inattivo -- cioe' i processi dell'utente. Il 2026-08-28 questo ha messo 2,8 GB
# di roba sua su swap mentre memory.swap.current del cgroup restava 0: non erano
# i worker a swappare, erano i suoi programmi. Sintomo: swap-in a 1.700-2.400
# KB/s con swap-out a zero.
#
# 17G e' il punto misurato fra i due: swap-in crollato a 46-102 KB/s, swap in
# drenaggio, e il ritmo NON e' peggiorato (5.246 righe/h subito dopo la stretta,
# il valore piu' alto misurato). Il costo e' l'attesa I/O, dal 2% al 29%, che
# pero' non si traduce in righe perse. Il max resta a 28G di proposito: e' il
# limite duro oltre il quale scatta l'OOM killer, e non serve stringerlo perche'
# il lavoro lo fa "high" tenendo il cgroup a 17.
#
# Se si alza questo default, si rimette la macchina dell'utente in swap.
workers=${1:-6}
engine=${2:-1}
high=${3:-14G}
max=${4:-20G}
# Niente opzione di range qui: --full-pass e --shard-index si escludono
# (selected = range(64) if full_pass else shard_index) e solo --full-pass
# valorizza benchmark_path, quindi una corsa a sottoinsieme scrive
# benchmark:None nel fingerprint e non riprende piu' lo stato esistente.
# Per dividere il lavoro con un'altra macchina non serve: questa resta in
# --full-pass e salta da sola gli shard gia' completi, compresi quelli
# rientrati da fuori con offload_merge.sh.
exec systemd-run --user --scope --unit=processprod.scope \
  -p MemoryHigh="$high" -p MemoryMax="$max" -p MemorySwapMax=0 \
  nice -n 5 ionice -c2 -n6 \
  python3 -u scripts/run_process_metric_shards.py --full-pass \
    --history-cache-dir cache/process_path_history_prod \
    --max-workers "$workers" --engine-workers "$engine"
