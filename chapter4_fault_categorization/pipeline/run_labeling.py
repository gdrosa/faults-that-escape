"""Run an open-weights model over the taxonomy evidence with vLLM.

Renders one chat per evidence record (system prompt from the codebook, user
message from build_prompts.build_user), decodes with a JSON schema derived
from the codebook so labels cannot leave the vocabulary, and writes one JSON
line per record. Sharding and resume make it safe for SLURM arrays: a shard
only processes its slice, and records already present in the output file are
skipped on restart.

Typical cluster use
  python3 run_labeling.py --model zai-org/GLM-4.6 --tp 8 \
      --evidence data/evidence.jsonl --out labels/glm46.jsonl --shard 3/8

Smoke test without GPUs
  python3 run_labeling.py --dry-run --limit 2

After the run, ALWAYS validate quotes mechanically:
  python3 audit_tools.py validate labels/glm46.jsonl --evidence data/evidence.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_prompts import (build_system, build_user, iter_classifiable,  # noqa: E402
                           facets_for, CODEBOOK, FACETS, SOURCES)


def json_schema(cb, facets=None):
    facets = facets or FACETS

    def facet_schema(name):
        entry = {
            "type": "object",
            "properties": {
                "label": {"type": "string",
                          "enum": sorted(cb["facets"][name]["labels"])},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "evidence_quote": {"type": ["string", "null"], "maxLength": 400},
                "evidence_source": {"type": ["string", "null"], "enum": SOURCES + [None]},
                "rationale": {"type": "string", "maxLength": 250},
            },
            "required": ["label", "confidence", "evidence_quote",
                         "evidence_source", "rationale"],
            "additionalProperties": False,
        }
        if name == "security":
            entry["properties"]["cve_ids"] = {
                "type": "array", "items": {"type": "string", "maxLength": 20},
                "maxItems": 10}
        return entry
    return {
        "type": "object",
        "properties": {
            "record_id": {"type": "string", "maxLength": 30},
            **{f: facet_schema(f) for f in facets},
        },
        "required": ["record_id"] + list(facets),
        "additionalProperties": False,
    }


def column_facet(rec):
    """fault_type taken from the source dataset's own column, not from a model."""
    return {"label": rec["_ev"]["fault_type_prior"],
            "confidence": "high",
            "evidence_quote": None,
            "evidence_source": "dataset_column",
            "rationale": f"source dataset states {rec.get('odc_acronym', '')}"}


def label_from_column(rec, model):
    """A record with a stated fault class but no report text: nothing to ask."""
    lab = {"record_id": rec["record_id"], "model": model,
           "fault_type": column_facet(rec)}
    for f in FACETS:
        if f != "fault_type":
            lab[f] = {"label": "unknown", "confidence": "high",
                      "evidence_quote": None, "evidence_source": None,
                      "rationale": "no report text available for this facet"}
    return lab


def iter_records(args):
    """Classifiable records only: no report text, no classification attempt.

    The gate runs before sharding so shards stay balanced, and it is the same
    gate build_prompts applies, so exported prompts and in-process runs cover
    exactly the same records.
    """
    langs = set(args.filter_language.split(",")) if args.filter_language else None
    resid = set(args.filter_residuality.split(",")) if args.filter_residuality else None
    idx = 0
    for rec, ev in iter_classifiable(args.evidence, args.require, args.unit,
                                     residuality=resid):
        if langs and rec["language"] not in langs:
            continue
        rec["_ev"] = ev
        if args.shard:
            k, n = args.shard.split("/")
            if idx % int(n) != int(k):
                idx += 1
                continue
        idx += 1
        yield rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--evidence", required=False,
                    default=os.path.join(os.path.dirname(CODEBOOK), "data", "evidence.jsonl"))
    ap.add_argument("--out", default="labels.jsonl")
    ap.add_argument("--shard", help="k/N: process records where i %% N == k")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--filter-language", help="comma list: python,cpp,java")
    ap.add_argument("--filter-residuality", help="comma list: residual,non_residual,unknown")
    ap.add_argument("--require", choices=["report", "issue"], default="report",
                    help="evidence a record must carry to be labelled at all: "
                         "report (linked issue text or curated bug description) "
                         "or issue (linked issue text only)")
    ap.add_argument("--unit", choices=["commit", "function"], default="commit",
                    help="commit: one fault per fixing commit (codebook unit); "
                         "function: one per corpus row, duplicates included")
    ap.add_argument("--certainty", choices=["calibrated", "strict"], default="calibrated",
                    help="calibrated: label whenever the evidence supports it; "
                         "strict: label only what one quoted sentence states "
                         "outright, everything else unknown")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--gpu-mem-util", type=float, default=0.92)
    ap.add_argument("--chunk", type=int, default=1024,
                    help="records per flush (resume granularity)")
    ap.add_argument("--dump-schema", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="render messages, no model, print instead of write")
    ap.add_argument("--test", action="store_true",
                    help="label only the 147 legacy benchmark records and report "
                         "agreement on the retained facets")
    ap.add_argument("--benchmark",
                    default=os.path.join(
                        os.path.dirname(os.path.abspath(__file__)), "data_dist",
                        "legacy_activation_20260807", "benchmark_claude.jsonl"
                    ))
    args = ap.parse_args()

    cb = json.load(open(CODEBOOK, encoding="utf-8"))
    # two request variants: the full facet set, and the reduced one for records
    # whose fault class the source dataset already states
    variants = {tuple(fs): (build_system(cb, list(fs), args.certainty),
                            json_schema(cb, fs))
                for fs in (tuple(FACETS), tuple(f for f in FACETS if f != "fault_type"))}
    system, schema = variants[tuple(FACETS)]
    if args.dump_schema:
        print(json.dumps(schema, indent=1))
        return

    bench_ids = None
    if args.test:
        from audit_tools import load_labels
        bench_ids = set(load_labels(args.benchmark))
        if args.out == "labels.jsonl":
            args.out = "labels/test_" + os.path.basename(args.model).replace("/", "_") + ".jsonl"
        print(f"--test: restricting to {len(bench_ids)} benchmark records")

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["record_id"])
            except (json.JSONDecodeError, KeyError):
                pass
        print(f"resume: {len(done)} records already in {args.out}")

    todo, direct = [], []
    for rec in iter_records(args):
        if bench_ids is not None and rec["record_id"] not in bench_ids:
            continue
        if rec["record_id"] in done:
            continue
        (todo if facets_for(rec["_ev"]) else direct).append(rec)
        if args.limit and len(todo) >= args.limit:
            break
    print(f"{len(todo)} records to label, {len(direct)} labelled from the "
          f"dataset column alone (records without --require={args.require} "
          f"evidence and without a stated fault class are never sent)")
    if not (todo or direct):
        return

    if args.dry_run:
        for rec in todo[:2]:
            fs = tuple(facets_for(rec["_ev"]))
            print("=" * 70)
            print(f"[system] {len(variants[fs][0])} chars | facets asked: {list(fs)}")
            print(build_user(rec, rec["_ev"]))
        for rec in direct[:1]:
            print("=" * 70)
            print(f"[no request] {rec['record_id']}: "
                  + json.dumps(label_from_column(rec, args.model)))
        print("=" * 70)
        print("dry-run: no model loaded, nothing written")
        return

    # heavyweight imports only when actually running
    from vllm import LLM, SamplingParams

    def sampling(schema):
        # schema-constrained decoding across vLLM versions: >=0.10 uses
        # structured_outputs/StructuredOutputsParams, older uses
        # guided_decoding/GuidedDecodingParams
        try:
            from vllm.sampling_params import StructuredOutputsParams
            c = {"structured_outputs": StructuredOutputsParams(json=schema)}
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            c = {"guided_decoding": GuidedDecodingParams(json=schema)}
        return SamplingParams(temperature=0.0, max_tokens=args.max_tokens, **c)

    llm = LLM(model=args.model, tensor_parallel_size=args.tp,
              max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem_util,
              trust_remote_code=True)
    params = {fs: sampling(sch) for fs, (_, sch) in variants.items()}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_ok = n_err = 0
    with open(args.out, "a", encoding="utf-8") as out, \
         open(args.out + ".errors", "a", encoding="utf-8") as errs:
        for rec in direct:
            out.write(json.dumps(label_from_column(rec, args.model),
                                 ensure_ascii=False) + "\n")
            n_ok += 1
        for i in range(0, len(todo), args.chunk):
            chunk = todo[i:i + args.chunk]
            # one call per facet variant: the schemas differ
            groups = {}
            for r in chunk:
                groups.setdefault(tuple(facets_for(r["_ev"])), []).append(r)
            for fs, batch in groups.items():
                sys_prompt = variants[fs][0]
                convs = [[{"role": "system", "content": sys_prompt},
                          {"role": "user", "content": build_user(r, r["_ev"])}]
                         for r in batch]
                results = llm.chat(convs, params[fs], use_tqdm=True)
                for rec, res in zip(batch, results):
                    text = res.outputs[0].text.strip()
                    try:
                        lab = json.loads(text)
                    except json.JSONDecodeError:
                        errs.write(json.dumps({"record_id": rec["record_id"],
                                               "raw": text[:2000]}) + "\n")
                        n_err += 1
                        continue
                    lab["record_id"] = rec["record_id"]  # authoritative
                    lab["model"] = args.model
                    if "fault_type" not in fs:
                        lab["fault_type"] = column_facet(rec)
                    out.write(json.dumps(lab, ensure_ascii=False) + "\n")
                    n_ok += 1
            out.flush()
            errs.flush()
            print(f"progress: {min(i + args.chunk, len(todo))}/{len(todo)} "
                  f"ok={n_ok} err={n_err}")
    print(f"done: ok={n_ok} err={n_err} -> {args.out}")
    if os.path.exists(args.benchmark):
        from audit_tools import compare_to_benchmark
        compare_to_benchmark(args.out, args.benchmark,
                             args.out.rsplit(".", 1)[0] + "_benchmark_disagreements.csv")


if __name__ == "__main__":
    main()
