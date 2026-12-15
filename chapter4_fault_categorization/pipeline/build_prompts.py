"""Build one standard chat request per classifiable bug from evidence.jsonl.

Output is standard OpenAI-style chat JSONL, one request per line:

  {"record_id": ..., "language": ..., "residuality": ...,
   "messages": [{"role": "system", "content": <fixed system prompt>},
                {"role": "user",   "content": <per-record evidence>}]}

The same fixed system prompt is used for every request (also written to
system_prompt.txt for reference), so the file works as-is with vLLM,
`vllm serve`, or any OpenAI-compatible endpoint. Facet definitions, label
vocabularies, and protocol rules are rendered from the campaign codebook so
prompt and codebook cannot drift. run_labeling.py builds the identical
messages in-process; this exporter exists for inspection and for API use.

Two things keep the campaign honest and are enforced here, not in the prompt:

  gate     a record without natural-language report evidence (linked issue
           text or a curated fault description) is never sent to the model.
           A bare commit message, or a code pair, cannot decide a fault type;
           asking anyway just produces confident noise in the distribution.
  distil   what is sent is the distilled evidence (distill.py), not the raw
           dump: template scaffolding, stack frames, logs and config blocks
           removed, then the most fault-discriminating sentences kept.

Usage
  python3 build_prompts.py [--language python|cpp|java] [--limit N]
"""
import argparse
import json

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from distill import distil_commit, distil_issue, informative  # noqa: E402

ROOT = _os.environ.get("TESI_ROOT", "/mnt/ssd/giuseppe/tesi")
_HERE = _os.path.dirname(_os.path.abspath(__file__))
# repo layout keeps codebook.json beside the scripts; thesis layout under material/
CODEBOOK = (_os.path.join(_HERE, "codebook.json")
            if _os.path.exists(_os.path.join(_HERE, "codebook.json"))
            else f"{ROOT}/material/labels/taxonomy/codebook.json")
DATA = _os.environ.get("TAXONOMY_DATA",
                       _os.path.join(_os.path.dirname(CODEBOOK), "data"))

FACETS = ["fault_type", "security"]
SOURCES = ["commit_message", "issue", "advisory"]
# report: linked issue text, or the curated bug description of PyResBugs
# issue:  linked issue text only (nothing but a real report is trusted)
REQUIRE = "report"

# Confidence is annotation protocol rather than codebook vocabulary: it drives
# the high-confidence agreement figures in the audit, so it lives here.
CONFIDENCE = {
    "high": "the evidence states the fault or condition explicitly",
    "medium": "the evidence strongly implies it but does not state it",
    "low": "the label rests on a plausible reading of indirect wording",
    "rule": "if you would need to guess, the label is unknown, not low confidence",
}

# calibrated: label whenever the evidence supports it, and say how strongly.
# strict:     label only what a single quoted sentence states outright.
#
# Strict trades recall for precision and the trade is steep: hand-annotating
# the 147 benchmark records under the calibrated regime produced 116 assigned
# fault types, of which only 21 would survive the strict test. What it buys is
# that every assigned label is readable off one sentence; what it costs is that
# the surviving labels are not a random sample of the corpus -- mechanisms that
# reporters name outright (a race, a leak, a CVE) survive far more often than
# ones they leave implicit, so the shape of a strict distribution reflects how
# faults get written about as much as how often they occur.
CERTAINTY = "calibrated"

STRICT_RULES = [
    "Assign a label ONLY when the evidence states it outright. In every other "
    "case the label is unknown. unknown is the default, not the fallback.",
    "Apply this test before assigning any label. Choose the single verbatim "
    "quote you would cite. Read that quote alone, with the rest of the "
    "evidence covered. If the quote by itself does not name the fault "
    "mechanism or the security claim, the answer "
    "is unknown -- no matter how strongly the surrounding text suggests it.",
    "If a second label of the same facet is also defensible from that quote, "
    "the answer is unknown. Not the better of the two: unknown.",
    "Do not chain inferences. A crash does not establish a missing check, a "
    "leak does not establish a lifetime fault, a version-specific failure does "
    "not establish an interface fault, and a fix that adds a check does not "
    "establish that the missing check was the fault.",
    "Do not use the fault type, the project, the language, or your own "
    "knowledge of how such bugs usually work. Only the supplied sentences.",
    "Every assigned label must carry confidence \"high\". If you would write "
    "\"medium\" or \"low\", write unknown instead.",
]

SHAPE = ('{"label": "...", "confidence": "high|medium|low", '
         '"evidence_quote": "<verbatim substring or null>", '
         '"evidence_source": "%s|null", '
         '"rationale": "<at most 25 words>"}' % "|".join(SOURCES))


def response_schema_text(facets):
    lines = ['{', '  "record_id": "<copy from the task>",']
    for i, f in enumerate(facets):
        extra = ', plus "cve_ids": [...]' if f == "security" else ""
        body = SHAPE if i == 0 else "{... same shape%s ...}" % extra
        lines.append(f'  "{f}": {body}' + ("," if i < len(facets) - 1 else ""))
    return "\n".join(lines + ["}"])


def build_system(cb, facets=None, certainty=CERTAINTY):
    facets = facets or FACETS
    parts = [
        "You are an expert annotator of software faults for a dependability "
        "study. The unit of analysis is " + cb["unit"] + ". The study asks: "
        + cb["research_question"],
        f"You classify one fault at a time along {len(facets)} independent "
        "facets, using ONLY the evidence supplied in the task. You never use "
        "outside knowledge about the project, and you never guess.",
        "\n=== GENERAL RULES ===",
    ]
    # a rule about a facet nobody is asking about only confuses the model
    def relevant(rule):
        r = rule.lower()
        mentioned = {f for f in FACETS if f in r or f.replace("_", " ") in r}
        return not mentioned or (mentioned & set(facets))
    parts += [f"{i}. {r}" for i, r in
              enumerate([r for r in cb["general_rules"] if relevant(r)], 1)]
    if "fault_type" not in facets:
        parts.append("The fault type of this corpus is already established "
                     "from its source dataset and is not asked of you. "
                     "Classify only the facets listed below.")

    for name, f in cb["facets"].items():
        if name not in facets:
            continue
        parts.append(f"\n=== FACET: {name} ===")
        parts.append(f["question"])
        for lab, d in f["labels"].items():
            parts.append(f"\n[{lab}] {d['definition']}")
            if d.get("indicators"):
                parts.append("  typical wording: " + "; ".join(d["indicators"]))
            if d.get("examples"):
                parts.append("  examples: " + " | ".join(d["examples"]))
        for key in ("precedence_rules", "boundary_rules", "evidence_rules",
                    "primary_scope_rules", "annotation_procedure", "rules"):
            if f.get(key):
                parts.append(f"\n{key.replace('_', ' ')} for {name}:")
                parts += [f"- {r}" for r in f[key]]

    if certainty == "strict":
        parts.append("\n=== WHEN TO ASSIGN A LABEL AT ALL ===")
        parts += [f"{i}. {r}" for i, r in enumerate(STRICT_RULES, 1)]
        parts.append(
            "Certain, so assign: \"Fix race condition on tab handle\" gives "
            "concurrency_or_ordering. \"The pointer p is moved after each "
            "call, which results in the miscalculation of the length of left "
            "bytes\" gives algorithm_or_logic.")
        parts.append(
            "Not certain, so unknown: \"Fix core dump in BloomFilter when the "
            "right table contains null\" (a crash and the input that triggers "
            "it, not a mechanism). \"Fix buffer size calculation\" (the wrong "
            "size may be the arithmetic or the allocation). \"Support "
            "Providers for IvyPublication\" (added capability, or a required "
            "one that was missing). Any record whose commit message and issue "
            "describe different problems.")
    else:
        parts.append("\n=== CONFIDENCE ===")
        parts += [f"- {k}: {CONFIDENCE[k]}" for k in ("high", "medium", "low")]
        parts.append("Rule: " + CONFIDENCE["rule"])

    parts += [
        "\n=== EVIDENCE ===",
        "The evidence has been distilled from the original commit message and "
        "issue report: template boilerplate, stack traces, logs and code "
        "blocks were removed and the most informative sentences kept. Absence "
        "of a statement in the distilled evidence means the report did not "
        "make that statement clearly; it is a reason for unknown, never a "
        "reason to infer. No source diff is provided: this taxonomy is "
        "text-derived by design.",
        "The commit message describes the change that fixed THIS fault and is "
        "the primary evidence. The linked issue is corroborating context and "
        "is often broader than the fix -- a tracking task, a feature request, "
        "or a report of several problems. When the issue describes work the "
        "commit message does not, classify the fault the commit message "
        "describes; if only the issue is specific and the commit message is "
        "generic, the issue may still be used, but the two must be about the "
        "same problem. If they clearly concern different problems, the "
        "fault_type is unknown.",
        "\n=== OUTPUT ===",
        "Return exactly one JSON object, no prose, matching:",
        response_schema_text(facets),
        "evidence_quote MUST be a verbatim contiguous substring of the "
        "supplied evidence (it is checked mechanically; a non-verbatim quote "
        "invalidates the label), and evidence_source MUST name the section it "
        "came from. For unknown labels use null quote and null source.",
    ]
    return "\n".join(parts)


def distilled(rec, require=REQUIRE):
    """Evidence actually shown to the model, or None if the record is not classifiable.

    Reads the heuristic fields materialised by extract_evidence.py and falls
    back to computing them, so an older evidence.jsonl still works.
    """
    issue = rec.get("issue", {}) or {}
    if "issue_message_heuristic" in rec:
        msg, iss = rec["commit_message_heuristic"], rec["issue_message_heuristic"]
    else:
        msg = distil_commit(rec.get("commit_message", ""))
        iss = distil_issue(issue.get("body", ""))
    # An issue opened after the fix landed cannot be the issue the fix closes:
    # its text describes some other bug and is worse than no evidence at all.
    if rec.get("issue_link") == "suspect":
        iss = ""
    ev = {
        "commit_message": msg,
        "issue": iss,
        "issue_labels": issue.get("labels", ""),
        "advisory": ", ".join(rec.get("cve_ids", [])),
        # PyResBugs states the fault class in a column; asking the model for it
        # would only re-derive what the dataset already knows.
        "fault_type_prior": rec.get("fault_type_prior", ""),
    }
    curated = (rec.get("descriptions") or {}).get("bug", "")
    ev["has_report"] = bool(informative(iss)
                            or (require == "report" and curated and informative(msg)))
    # A stated fault class counts towards the distribution on its own, so such
    # a record is kept even when its text cannot support the other facets.
    return ev if (ev["has_report"] or ev["fault_type_prior"]) else None


def facets_for(ev):
    """Which facets the model is asked for.

    Empty means no request at all: the fault class comes from the dataset
    column and there is no report text to decide anything else from.
    """
    if not ev["has_report"]:
        return []
    return [f for f in FACETS if not (f == "fault_type" and ev["fault_type_prior"])]


def iter_classifiable(path, require=REQUIRE, unit="commit",
                      language=None, residuality=None):
    """Yield (record, distilled evidence) for every record worth labelling.

    unit="commit" collapses the corpus to the codebook's unit of analysis, one
    fault per fixing commit. The residual CSVs carry one row per function the
    fix touched -- 3,966 cpp rows are 568 commits -- so counting labels per row
    would let a single wide fix contribute thirty times to the distribution.
    Rows of one commit share their commit message and issue verbatim, so the
    dropped rows would also have been thirty identical model calls.
    """
    seen = set()
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        if language and rec["language"] != language:
            continue
        if residuality and rec.get("residuality", "residual") not in residuality:
            continue
        ev = distilled(rec, require)
        if ev is None:
            continue
        if unit == "commit":
            key = (rec["project"], rec.get("fixing_commit") or rec["record_id"])
            if key in seen:
                continue
            seen.add(key)
            rec = dict(rec, function_name="")  # arbitrary among the fix's functions
        yield rec, ev


def build_user(rec, ev=None):
    ev = ev or distilled(rec)
    L = [f"# Record {rec['record_id']} | language={rec['language']} "
         f"| project={rec['project'] or 'unknown'}"]
    if rec.get("function_name"):
        L.append(f"Fixed function: {rec['function_name']}")

    L.append("\n## commit_message")
    L.append(ev["commit_message"] or "(no commit message is available)")

    L.append("\n## issue" + (f" (labels: {ev['issue_labels']})" if ev["issue_labels"] else ""))
    L.append(ev["issue"] or "(no linked issue text is available)")

    if ev["advisory"]:
        L.append("\n## advisory")
        L.append(ev["advisory"])

    facets = facets_for(ev)
    L.append(f"\nClassify this record now ({', '.join(facets)}). "
             "Return only the JSON object.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", choices=["python", "cpp", "java"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--evidence", default=f"{DATA}/evidence.jsonl")
    ap.add_argument("--out", default=f"{DATA}/prompts.jsonl")
    ap.add_argument("--require", choices=["report", "issue"], default=REQUIRE,
                    help="report: linked issue text or a curated bug description; "
                         "issue: linked issue text only (drops all of PyResBugs)")
    ap.add_argument("--unit", choices=["commit", "function"], default="commit",
                    help="commit: one fault per fixing commit (codebook unit); "
                         "function: one per corpus row, duplicates included")
    ap.add_argument("--certainty", choices=["calibrated", "strict"], default=CERTAINTY,
                    help="calibrated: label whenever the evidence supports it; "
                         "strict: label only what one quoted sentence states "
                         "outright, everything else unknown")
    args = ap.parse_args()

    cb = json.load(open(CODEBOOK, encoding="utf-8"))
    # one fixed system prompt per facet set: the full one, and the reduced one
    # for corpora whose fault class is already a column
    systems = {tuple(fs): build_system(cb, list(fs), args.certainty)
               for fs in (tuple(FACETS), tuple(f for f in FACETS if f != "fault_type"))}
    with open(f"{DATA}/system_prompt.txt", "w", encoding="utf-8") as fh:
        fh.write(systems[tuple(FACETS)])

    total = {}
    for line in open(args.evidence, encoding="utf-8"):
        rec = json.loads(line)
        if args.language and rec["language"] != args.language:
            continue
        s = (rec.get("residuality", "residual"), rec["language"])
        total[s] = total.get(s, 0) + 1

    n, n_prior, n_direct, kept = 0, 0, 0, {}
    with open(args.out, "w", encoding="utf-8") as out:
        for rec, ev in iter_classifiable(args.evidence, args.require, args.unit,
                                         language=args.language):
            s = (rec.get("residuality", "residual"), rec["language"])
            kept[s] = kept.get(s, 0) + 1
            facets = facets_for(ev)
            if not facets:
                n_direct += 1        # label is the dataset column, no request
                continue
            row = {"record_id": rec["record_id"],
                   "language": rec["language"],
                   "residuality": rec.get("residuality", "residual"),
                   "facets": facets,
                   "messages": [
                       {"role": "system", "content": systems[tuple(facets)]},
                       {"role": "user", "content": build_user(rec, ev)}]}
            if ev["fault_type_prior"]:
                row["fault_type_prior"] = ev["fault_type_prior"]
                row["odc_acronym"] = rec.get("odc_acronym", "")
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            n_prior += bool(ev["fault_type_prior"])
            if args.limit and n >= args.limit:
                break
    print(f"wrote {n} prompts to {args.out} "
          f"(--require={args.require} --unit={args.unit} "
          f"--certainty={args.certainty})")
    print(f"  {n_prior} of them state fault_type in the source dataset and are "
          f"asked only for {', '.join(f for f in FACETS if f != 'fault_type')}")
    print(f"  {n_direct} more faults need no request at all: fault_type comes "
          f"from the dataset column and there is no report text for the rest")
    print(f"system prompt in {DATA}/system_prompt.txt")
    print(f"{'residuality':14} {'language':9} {'rows':>8} {'classified':>11} {'%':>6}")
    for s in sorted(total):
        k = kept.get(s, 0)
        print(f"{s[0]:14} {s[1]:9} {total[s]:>8} {k:>11} {100*k/total[s]:>5.1f}%")


if __name__ == "__main__":
    main()
