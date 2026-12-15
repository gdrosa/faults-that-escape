"""Human-audit toolkit for the taxonomy campaign.

Subcommands
  benchmark-sample
             draw the benchmark records and render the exact prompt for each,
             ready to be annotated into the archived legacy benchmark.
  sample     draw the stratified human-annotation sample (default n=400:
             half residual, half non-residual, language-proportional within
             each side, fixed seed) -> audit_sample.csv with empty label
             columns; give one copy to each annotator.
  agreement  compare two independently filled copies: raw agreement and
             Cohen's kappa per facet, plus the list of disagreeing ids.
  benchmark  compare a model-output labels.jsonl against the reference
             annotations (the archived legacy benchmark):
             per-facet raw agreement and Cohen's kappa, agreement on the
             high-confidence subset, top confusions, disagreement CSV.
  validate   mechanically check a model-output labels.jsonl against
             evidence.jsonl: schema, label vocabulary, and the requirement
             that every evidence_quote is a verbatim substring of the
             supplied evidence. Non-verbatim quotes invalidate the label.

The gate stays as in the codebook: model output is instrument output;
agreement between two automated annotators is reliability, not validity;
only the human audit validates.
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict

import os as _os
import sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)
from build_prompts import (CODEBOOK, DATA, FACETS, distilled,  # noqa: E402
                           build_user, facets_for, iter_classifiable)

SEED = 20260804
# labels that assert an absence: nothing in the text can be quoted for them
NO_QUOTE = {"unknown", "not_reported_as_security"}


def load_evidence(path):
    recs = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        recs[r["record_id"]] = r
    return recs


def cohen_kappa(a, b):
    assert len(a) == len(b) and a
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def _allocate(pools, n):
    # largest-remainder allocation so strata sum exactly to n
    total = sum(len(p) for p in pools.values()) or 1
    quota = {k: n * len(p) / total for k, p in pools.items()}
    counts = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - counts[k], reverse=True):
        if sum(counts.values()) < n:
            counts[k] += 1
    return counts


# Benchmark strata. The audit sample splits residual against non-residual
# because that is the comparison the thesis makes. The benchmark answers a
# different question -- does the model reproduce the reference labels -- so it
# is allocated over the corpora that exercise the prompt, with the fault_type
# deciding ones (everything except PyResBugs, whose class comes from a column)
# carrying most of the budget.
BENCH_STRATA = {("residual", "cpp"): 40, ("residual", "java"): 40,
                ("non_residual", "python"): 40, ("unknown", "java"): 15,
                ("residual", "python"): 15}


def cmd_benchmark_sample(args):
    pools = defaultdict(list)
    for rec, ev in iter_classifiable(args.evidence):
        if not facets_for(ev):
            continue     # fault_type comes from a column and nothing else is asked
        pools[(rec.get("residuality", "residual"), rec["language"])].append((rec, ev))
    rng = random.Random(SEED + 1)          # disjoint draw from the audit sample
    chosen = []
    for stratum, n in sorted(BENCH_STRATA.items()):
        pool = pools.get(stratum, [])
        chosen += rng.sample(pool, min(n, len(pool)))
    rng.shuffle(chosen)
    with open(args.out, "w", encoding="utf-8") as fh:
        for rec, ev in chosen:
            fh.write(json.dumps({
                "record_id": rec["record_id"],
                "language": rec["language"],
                "residuality": rec.get("residuality", "residual"),
                "facets": facets_for(ev),
                "odc_acronym": rec.get("odc_acronym", ""),
                "fault_type_prior": ev["fault_type_prior"],
                "prompt": build_user(rec, ev)}, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {len(chosen)} records")
    for k in sorted(BENCH_STRATA):
        print(f"  {k[0]:13} {k[1]:8} {sum(1 for r, _ in chosen if (r.get('residuality','residual'), r['language']) == k)}")
    print("Annotate each record against the codebook and write the reference "
          "labels to the explicitly selected benchmark path.")


def cmd_sample(args):
    # exactly the records the campaign labels: same gate, same commit unit
    recs = [rec for rec, _ in iter_classifiable(args.evidence)]
    rng = random.Random(SEED)
    # residual labels carry the thesis claims, so the audit spends half its
    # budget on them even though they are ~8% of the corpus; within each
    # side, allocation is proportional by language.
    sides = {"residual": defaultdict(list), "non_residual": defaultdict(list)}
    for r in recs:
        # records of unknown residuality are labelled but belong to neither
        # side of the comparison, so auditing them proves nothing about either
        side = r.get("residuality", "residual")
        if side in sides:
            sides[side][r["language"]].append(r)
    chosen = []
    for side, by_lang in sides.items():
        counts = _allocate(by_lang, args.n // 2)
        for lang, pool in sorted(by_lang.items()):
            chosen += rng.sample(pool, min(counts[lang], len(pool)))
    rng.shuffle(chosen)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["record_id", "language", "residuality", "project", "evidence_completeness",
                    "commit_message_head", "issue_url"]
                   + FACETS + ["justification", "notes"])
        for r in chosen:
            head = " ".join((r["commit_message"] or
                             " ".join(r.get("descriptions", {}).values())).split())[:160]
            w.writerow([r["record_id"], r["language"],
                        r.get("residuality", "residual"), r["project"],
                        r["evidence_completeness"], head,
                        r.get("issue", {}).get("url", "")]
                       + [""] * (len(FACETS) + 2))
    strata = Counter((r.get("residuality", "residual"), r["language"]) for r in chosen)
    print(f"wrote {args.out}: {len(chosen)} records")
    for k in sorted(strata):
        print(f"  {k[0]:13} {k[1]:8} {strata[k]}")
    print("Annotators label the three facet columns using the codebook "
          "vocabulary, quote justifying text, and never leave a cell empty "
          "(use unknown when the text does not decide the facet).")


def cmd_agreement(args):
    def read(path):
        out = {}
        for row in csv.DictReader(open(path, encoding="utf-8")):
            out[row["record_id"]] = {f: row[f].strip().lower() for f in FACETS}
        return out
    A, B = read(args.a), read(args.b)
    common = sorted(set(A) & set(B))
    if not common:
        sys.exit("no common record_ids between the two files")
    print(f"{len(common)} records annotated by both")
    print(f"{'facet':17} {'raw':>7} {'kappa':>7}  disagreements")
    for f in FACETS:
        a = [A[i][f] for i in common]
        b = [B[i][f] for i in common]
        labeled = [(x, y, i) for x, y, i in zip(a, b, common) if x and y]
        if not labeled:
            print(f"{f:17} {'-':>7} {'-':>7}  (no labels yet)")
            continue
        aa, bb, ids = zip(*labeled)
        po, k = cohen_kappa(list(aa), list(bb))
        dis = [i for x, y, i in labeled if x != y]
        print(f"{f:17} {100*po:>6.1f}% {k:>7.3f}  {len(dis)}"
              + (f"  e.g. {', '.join(dis[:5])}" if dis else ""))


def _norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def evidence_haystack(rec):
    """What the model was actually shown -- distilled text, not the raw record.

    Quoting from the raw evidence would pass validation for text the model
    never received, so the haystack is the rendered user message itself.
    """
    ev = distilled(rec)
    return _norm(build_user(rec, ev) if ev else "")


def cmd_validate(args):
    cb = json.load(open(CODEBOOK, encoding="utf-8"))
    vocab = {f: set(cb["facets"][f]["labels"]) for f in FACETS}
    recs = load_evidence(args.evidence)
    n = bad_schema = 0
    label_ok = Counter()
    quote_bad = Counter()
    offenders = []
    for line in open(args.labels, encoding="utf-8"):
        n += 1
        try:
            lab = json.loads(line)
            rid = lab["record_id"]
            rec = recs[rid]
        except (json.JSONDecodeError, KeyError):
            bad_schema += 1
            continue
        hay = evidence_haystack(rec)
        # a facet the record was never asked for is legitimately absent
        asked = set(facets_for(distilled(rec)) or []) | {
            f for f in FACETS
            if (lab.get(f) or {}).get("evidence_source") == "dataset_column"}
        for f in FACETS:
            if f not in asked and f not in lab:
                continue
            entry = lab.get(f) or {}
            lv = str(entry.get("label", "")).strip().lower()
            if lv not in vocab[f]:
                bad_schema += 1
                offenders.append((rid, f, "label-not-in-vocab", lv))
                continue
            q = entry.get("evidence_quote")
            # a label the source dataset states in a column is not quoted from
            # text, and no model produced it
            if lv in NO_QUOTE or entry.get("evidence_source") == "dataset_column":
                label_ok[f] += 1
                continue
            if not q or _norm(str(q)) not in hay:
                quote_bad[f] += 1
                offenders.append((rid, f, "quote-not-verbatim", str(q)[:80]))
            else:
                label_ok[f] += 1
    print(f"validated {n} label records against {len(recs)} evidence records")
    print(f"schema/vocab violations: {bad_schema}")
    for f in FACETS:
        print(f"  {f:17} ok={label_ok[f]:>5}  invalid_quote={quote_bad[f]}")
    if offenders:
        out = args.labels.rsplit(".", 1)[0] + "_violations.csv"
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["record_id", "facet", "problem", "detail"])
            w.writerows(offenders)
        print(f"violations written to {out} "
              f"(these labels are invalid and must fall back to unknown)")


def load_labels(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        try:
            lab = json.loads(line)
            out[lab["record_id"]] = lab
        except (json.JSONDecodeError, KeyError):
            pass
    return out


def compare_to_benchmark(labels_path, benchmark_path, out_csv=None):
    bench = load_labels(benchmark_path)
    model = load_labels(labels_path)
    common = sorted(set(bench) & set(model))
    print(f"benchmark comparison: {len(common)}/{len(bench)} benchmark records labeled")
    if not common:
        return
    stale = [f for f in FACETS if not any(f in bench[r] for r in common)]
    if stale:
        print(f"SKIPPED: {benchmark_path} predates the current codebook "
              f"(no {', '.join(stale)} annotations). Re-annotate the audit "
              f"sample under the current facets before comparing.")
        return
    rows = []
    print(f"{'facet':17} {'n':>4} {'raw':>7} {'kappa':>7} {'raw@hi':>7}  top confusions (bench->model)")
    for f in FACETS:
        pairs = []
        for rid in common:
            b = (bench[rid].get(f) or {})
            m = (model[rid].get(f) or {})
            bl = str(b.get("label", "")).strip().lower()
            ml = str(m.get("label", "")).strip().lower()
            if bl and ml:
                pairs.append((rid, bl, ml, str(b.get("confidence", ""))))
        if not pairs:
            print(f"{f:17} {'-':>4}")
            continue
        po, k = cohen_kappa([p[1] for p in pairs], [p[2] for p in pairs])
        hi = [p for p in pairs if p[3] == "high"]
        hi_po = (sum(p[1] == p[2] for p in hi) / len(hi)) if hi else float("nan")
        conf = Counter((p[1], p[2]) for p in pairs if p[1] != p[2])
        top = "; ".join(f"{a}->{b} x{n}" for (a, b), n in conf.most_common(3))
        print(f"{f:17} {len(pairs):>4} {100*po:>6.1f}% {k:>7.3f} {100*hi_po:>6.1f}%  {top}")
        # abstention discipline vs labeling capability, reported separately
        ABST = {"unknown"}
        ba = sum(p[1] in ABST for p in pairs) / len(pairs)
        ma = sum(p[2] in ABST for p in pairs) / len(pairs)
        both = [p for p in pairs if p[1] not in ABST and p[2] not in ABST]
        braw = (100 * sum(p[1] == p[2] for p in both) / len(both)) if both else float("nan")
        print(f"{'':17} abstention: bench {100*ba:.0f}% vs model {100*ma:.0f}%; "
              f"both-assigned n={len(both)} raw={braw:.1f}%")
        rows += [(rid, f, bl, ml) for rid, bl, ml, _ in pairs if bl != ml]
    if out_csv and rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["record_id", "facet", "benchmark_label", "model_label"])
            w.writerows(rows)
        print(f"{len(rows)} facet disagreements -> {out_csv}")
    print("Reminder: the benchmark is a Claude reference annotation, not the "
          "human audit; agreement here is a model-vs-reference figure.")


def cmd_benchmark(args):
    out_csv = args.labels.rsplit(".", 1)[0] + "_benchmark_disagreements.csv"
    compare_to_benchmark(args.labels, args.benchmark, out_csv)


def _selftest():
    po, k = cohen_kappa(list("aabb"), list("aabb"))
    assert po == 1.0 and k == 1.0
    po, k = cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])
    assert po == 0.5 and abs(k) < 1e-9
    po, k = cohen_kappa(["a"] * 7 + ["b"] * 3, ["a"] * 5 + ["b"] * 2 + ["a"] * 2 + ["b"])
    assert 0 < k < 1
    assert _norm("A  b\n c") == "a b c"
    print("audit_tools selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    bs = sub.add_parser("benchmark-sample")
    bs.add_argument("--evidence", default=f"{DATA}/evidence.jsonl")
    bs.add_argument("--out", default=f"{DATA}/benchmark_todo.jsonl")
    bs.set_defaults(fn=cmd_benchmark_sample)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--evidence", default=f"{DATA}/evidence.jsonl")
    s.add_argument("--out", default=f"{DATA}/audit_sample.csv")
    s.set_defaults(fn=cmd_sample)
    g = sub.add_parser("agreement")
    g.add_argument("a")
    g.add_argument("b")
    g.set_defaults(fn=cmd_agreement)
    v = sub.add_parser("validate")
    v.add_argument("labels")
    v.add_argument("--evidence", default=f"{DATA}/evidence.jsonl")
    v.set_defaults(fn=cmd_validate)
    b = sub.add_parser("benchmark")
    b.add_argument("labels")
    b.add_argument(
        "--benchmark",
        default=_os.path.join(
            _HERE, "data_dist", "legacy_activation_20260807",
            "benchmark_claude.jsonl"
        ),
    )
    b.set_defaults(fn=cmd_benchmark)
    t = sub.add_parser("selftest")
    t.set_defaults(fn=lambda a: _selftest())
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
