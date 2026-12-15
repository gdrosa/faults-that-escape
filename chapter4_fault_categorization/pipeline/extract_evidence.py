"""Assemble per-bug evidence records for the residual-fault taxonomy campaign.

Reads the three frozen residual corpora and writes one JSON line per bug with
everything a classifier (human or model) may use: full commit title and body,
linked issue/report text, parsed issue/PR references, prior source
annotations, a unified fix diff, and advisory keyword hits with their
verbatim matched text. Fully offline: no network access, frozen files only.

Sources (residual)
  python  material/source_archives/PyResBugs.xlsx      (5,006 pairs; curated
          NL descriptions at three levels; no commit message exists offline)
  cpp     material/datasets/cpp/residual_post_release.csv   (4,010 rows)
  java    material/datasets/java/residual_post_release.csv  (3,097 rows;
          diff reconstructed from the faulty/fixed pair with difflib)
Sources (non-residual)
  python  material/datasets/python/prerelease_contrast_augment.csv (7,540
          pre-release pairs with commit message, issue text, and code pair).
          The 134k historical pool is EXCLUDED: it stores a single code
          snapshot without the fixing change, so the correction-defined
          facets are undecidable by construction.
  cpp     material/datasets/pools/cppbugs_nores.csv     (70,426 rows, code
          pair only: no commit message, no issue text)
  java    material/datasets/pools/JAVABUGS_ALL_NORES.csv (71,828 rows,
          commit message + sparse issue text + code pair)
Exact duplicate (commit, path, function) rows in the pools are skipped.

Usage
  python3 extract_evidence.py [--subset residual|nonresidual|all]
                              [--out .../evidence.jsonl]
  TESI_ROOT overrides the material root for other machines.
"""
import argparse
import difflib
import json
import os
import sys
from collections import Counter
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taxonomy_keywords import scan, extract_refs, extract_cves  # noqa: E402
from distill import distil_commit, distil_issue  # noqa: E402

ROOT = os.environ.get("TESI_ROOT", "/mnt/ssd/giuseppe/tesi")
CAPS = {"commit_message": 4000, "issue_body": 6000, "description": 2000,
        "diff": 5000, "diff_lines": 120}
_HERE = os.path.dirname(os.path.abspath(__file__))
CODEBOOK = json.load(open(os.path.join(_HERE, "codebook.json"), encoding="utf-8"))
# G-SWFIT acronym -> ODC family (Duraes and Madeira 2006) -> codebook
# fault_type, for corpora that already carry the fault class as a column
# (PyResBugs). See codebook.prior_taxonomy.
_PT = CODEBOOK["prior_taxonomy"]
ODC_MAP = {a: _PT["odc_to_fault_type"].get(fam, "unknown")
           for a, fam in _PT["acronym_to_odc"].items()}


def clean(v, cap=None):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).replace("\r\n", "\n").strip()
    if s.lower() in ("nan", "none", "null", "n/a"):
        return ""
    if s.endswith(".0") and s[:-2].isdigit():  # pandas float artifact on ids
        s = s[:-2]
    if "\\n" in s and "\n" not in s:  # sheet-serialized newlines, no real ones
        s = s.replace("\\n", "\n").replace("\\t", "    ")
    if cap and len(s) > cap:
        s = s[:cap] + "\n[...truncated...]"
    return s


def cap_diff(diff):
    lines = diff.split("\n")
    if len(lines) > CAPS["diff_lines"]:
        diff = "\n".join(lines[:CAPS["diff_lines"]]) + "\n[...diff truncated...]"
    if len(diff) > CAPS["diff"]:
        diff = diff[:CAPS["diff"]] + "\n[...diff truncated...]"
    return diff


def unified(faulty, fixed):
    if not (faulty and fixed):
        return ""
    return "\n".join(difflib.unified_diff(
        faulty.split("\n"), fixed.split("\n"),
        fromfile="faulty", tofile="fixed", lineterm="", n=2))


def norm_repo(u):
    return clean(u).lower().replace("https://github.com/", "").rstrip("/").removesuffix(".git")


def link_suspect(commit_date, issue_created_at):
    """True when the linked issue was opened after the fixing commit landed.

    Such a pair cannot be a fix-for-issue link, so the issue text is evidence
    about some other bug. Only decidable where both timestamps survive in the
    source corpus (python non-residual); '' means undecidable, not clean.
    """
    try:  # both are ISO-8601; tolerate one day of timezone/rebase skew
        c = datetime.fromisoformat(commit_date.replace("Z", "+00:00"))
        i = datetime.fromisoformat(issue_created_at.replace("Z", "+00:00"))
    except ValueError:
        return ""
    return "suspect" if (i - c).total_seconds() > 86400 else "plausible"


def make_record(rid, language, project, commit, function_name, path,
                commit_message, issue, descriptions, prior, diff,
                residuality="residual", commit_date="", odc_acronym="",
                fault_type_prior=""):
    nl_fields = {"commit_message": commit_message}
    if issue.get("body"):
        nl_fields["issue_body"] = issue["body"]
    if issue.get("labels"):
        nl_fields["issue_labels"] = issue["labels"]
    for k, v in descriptions.items():
        nl_fields["description_" + k] = v
    for k in ("bug_type", "impact"):
        if prior.get(k):
            nl_fields["prior_" + k] = prior[k]
    nl_fields = {k: v for k, v in nl_fields.items() if v}

    cves = extract_cves(dict(nl_fields, cve_field=prior.get("cve_id", "")))
    if issue.get("body"):
        completeness = "message_and_report"
    elif descriptions:
        completeness = "curated_descriptions"
    elif commit_message:
        completeness = "message_only"
    elif diff:
        completeness = "code_pair_only"
    else:
        completeness = "minimal"
    return {
        "record_id": rid,
        "language": language,
        "residuality": residuality,
        "project": project,
        "fixing_commit": commit,
        "function_name": function_name,
        "path": path,
        "commit_message": commit_message,
        # the heuristic's output, materialised so it can be inspected and
        # reused without re-running distill.py (see distill.py --verify)
        "commit_message_heuristic": distil_commit(commit_message),
        "commit_date": commit_date,
        "issue": {k: v for k, v in issue.items() if v},
        "issue_message_heuristic": distil_issue(issue.get("body", "")),
        "issue_link": link_suspect(commit_date, issue.get("created_at", "")),
        "odc_acronym": odc_acronym,
        "fault_type_prior": fault_type_prior,
        "descriptions": descriptions,
        "prior_annotations": {k: v for k, v in prior.items() if v},
        "refs": extract_refs(nl_fields),
        "cve_ids": cves,
        "diff": diff,
        "keyword_hits": scan(nl_fields),
        "evidence_completeness": completeness,
    }


def odc_by_commit(df):
    """Commit-level fault_type from the per-row ODC column.

    PyResBugs labels one injected fault per (bug, method), so a fix touching
    several methods carries several acronyms: 533 of its 3,248 commits map to
    more than one fault_type. The unit of analysis is the commit, so the label
    is the strict majority among its rows; without one the codebook's own rule
    applies -- two equally plausible fault types means unknown.
    """
    out = {}
    for sha, rows in df.groupby("Commit_sha"):
        c = Counter(ODC_MAP.get(clean(a), "unknown") for a in rows["Fault_Acronym"])
        top = c.most_common()
        out[sha] = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "unknown"
    return out


def iter_python():
    df = pd.read_excel(f"{ROOT}/material/source_archives/PyResBugs.xlsx")
    commit_odc = odc_by_commit(df)
    for i, r in df.iterrows():
        yield make_record(
            rid=f"python-{i:05d}",
            language="python",
            project=clean(r.get("Project")),
            commit=clean(r.get("Commit_sha")),
            function_name=clean(r.get("Fixed_Method"))[:200],
            path="",  # function file path is not preserved in the workbook
            # Bug_Description is the text of the fixing commit, so it is used
            # as the commit message. The implementation / contextual /
            # high_level levels are fault-INJECTION instructions that name the
            # Fault_Acronym verbatim; the acronym is read from its own column
            # instead, so those three levels are dropped here.
            commit_message=clean(r.get("Bug_Description"), CAPS["description"]),
            issue={},
            descriptions={"bug": clean(r.get("Bug_Description"), CAPS["description"])},
            odc_acronym=clean(r.get("Fault_Acronym"))[:20],
            fault_type_prior=commit_odc.get(r.get("Commit_sha"), ""),
            prior={"bug_type": clean(r.get("Bug_Type")),
                   "fault_acronym": clean(r.get("Fault_Acronym")),
                   "impact": clean(r.get("Impact")),
                   "cve_id": clean(r.get("CVE-ID")),
                   "source_url": clean(r.get("Url"))[:300],
                   "test_files": clean(r.get("Test_File_Path"))[:300]},
            diff=cap_diff(clean(r.get("Diff_patch"))),
        )


def iter_cpp():
    df = pd.read_csv(f"{ROOT}/material/datasets/cpp/residual_post_release.csv",
                     low_memory=False)
    for i, r in df.iterrows():
        msg = clean(r.get("fix_commit_message"), CAPS["commit_message"])
        bug_msg = clean(r.get("bug_commit_message"), 800)
        if bug_msg and bug_msg != msg:
            msg = msg + ("\n\n[buggy-commit message]\n" + bug_msg if msg else bug_msg)
        yield make_record(
            rid=f"cpp-{i:05d}",
            language="cpp",
            project=clean(r.get("project")),
            commit=clean(r.get("commit")),
            function_name=clean(r.get("function_name") or r.get("function_name_from_diff"))[:200],
            path=clean(r.get("path"))[:300],
            commit_message=msg,
            issue={"url": clean(r.get("linked_issue_url"))[:300],
                   "number": clean(r.get("linked_issue_number_final") or r.get("linked_issue_number")),
                   "body": clean(r.get("issue_full_body"), CAPS["issue_body"]),
                   "labels": clean(r.get("issue_labels"), 300),
                   "created_at": clean(r.get("issue_created_at"))[:25],
                   "author": clean(r.get("issue_author"))[:80]},
            descriptions={},
            prior={},
            diff=cap_diff(clean(r.get("diff_patch"))),
        )


def iter_java():
    df = pd.read_csv(f"{ROOT}/material/datasets/java/residual_post_release.csv",
                     low_memory=False)
    for i, r in df.iterrows():
        msg = clean(r.get("fix_commit_message"), CAPS["commit_message"])
        alt = clean(r.get("msg"), CAPS["commit_message"])
        if not msg:
            msg = alt
        diff = unified(clean(r.get("faulty_code")), clean(r.get("fault_free_code")))
        yield make_record(
            rid=f"java-{i:05d}",
            language="java",
            project=norm_repo(r.get("repo_url")),
            commit=clean(r.get("commit")),
            function_name=clean(r.get("function_name"))[:200],
            path=clean(r.get("path"))[:300],
            commit_message=msg,
            issue={"url": clean(r.get("linked_issue_url"))[:300],
                   "number": clean(r.get("linked_issue_number_final") or r.get("linked_issue_number")),
                   "body": clean(r.get("issue_full_body"), CAPS["issue_body"]),
                   "labels": clean(r.get("issue_labels") or r.get("labels"), 300),
                   "created_at": clean(r.get("issue_created_at"))[:25],
                   "author": clean(r.get("issue_author"))[:80]},
            descriptions={},
            prior={},
            diff=cap_diff(diff),
        )


def iter_python_nonres():
    df = pd.read_csv(f"{ROOT}/material/datasets/python/prerelease_contrast_augment.csv",
                     low_memory=False)
    for i, r in df.iterrows():
        yield make_record(
            rid=f"pynr-{i:05d}",
            language="python",
            project=norm_repo(r.get("repo_url") or r.get("repo_full_name")),
            commit=clean(r.get("commit")),
            function_name=clean(r.get("function_name"))[:200],
            path=clean(r.get("path"))[:300],
            commit_message=clean(r.get("msg"), CAPS["commit_message"]),
            issue={"url": clean(r.get("linked_issue_url"))[:300],
                   "body": clean(r.get("issue_full_body"), CAPS["issue_body"]),
                   "labels": clean(r.get("issue_labels"), 300),
                   "created_at": clean(r.get("issue_created_at"))[:25],
                   "author": clean(r.get("issue_author"))[:80]},
            descriptions={},
            prior={"classification": clean(r.get("classification")),
                   "release_tag": clean(r.get("release_tag"))[:80]},
            diff=cap_diff(unified(clean(r.get("faulty_code")),
                                  clean(r.get("fault_free_code")))),
            residuality="non_residual",
            commit_date=clean(r.get("date"))[:25],
        )


def _iter_pool(path_csv, prefix, language, msg_col=None, issue=False):
    seen = set()
    n_dup = 0
    for chunk in pd.read_csv(path_csv, low_memory=False, chunksize=4000):
        for i, r in chunk.iterrows():
            key = (clean(r.get("commit")), clean(r.get("path")),
                   clean(r.get("function_name")))
            if key in seen:
                n_dup += 1
                continue
            seen.add(key)
            cls = clean(r.get("classification")) if issue else ""
            iss = {}
            if issue:
                iss = {"url": clean(r.get("linked_issue_url"))[:300],
                       "body": clean(r.get("issue_full_body"), CAPS["issue_body"]),
                       "labels": clean(r.get("issue_labels") or r.get("labels"), 300),
                       "created_at": clean(r.get("issue_created_at"))[:25],
                       "author": clean(r.get("issue_author"))[:80]}
            yield make_record(
                rid=f"{prefix}-{i:06d}",
                language=language,
                project=norm_repo(r.get("repo_url")),
                commit=key[0],
                function_name=key[2][:200],
                path=key[1][:300],
                commit_message=clean(r.get(msg_col), CAPS["commit_message"]) if msg_col else "",
                issue=iss,
                descriptions={},
                prior={k: v for k, v in {
                    "classification": cls,
                    "label_residuo": clean(r.get("label_residuo")),
                    "pr_title": clean(r.get("pr_title"))[:200] if issue else "",
                }.items() if v},
                diff=cap_diff(unified(clean(r.get("faulty_code")),
                                      clean(r.get("fault_free_code")))),
                residuality="unknown" if cls == "unknown" else "non_residual",
            )
    if n_dup:
        print(f"  [{prefix}] skipped {n_dup} duplicate (commit,path,function) rows")


def iter_cpp_nonres():
    yield from _iter_pool(f"{ROOT}/material/datasets/pools/cppbugs_nores.csv",
                          "cppnr", "cpp")


def iter_java_nonres():
    yield from _iter_pool(f"{ROOT}/material/datasets/pools/JAVABUGS_ALL_NORES.csv",
                          "javanr", "java",
                          msg_col="fix_commit_message", issue=True)


RESIDUAL = [("python", iter_python), ("cpp", iter_cpp), ("java", iter_java)]
NONRESIDUAL = [("python-nr", iter_python_nonres), ("cpp-nr", iter_cpp_nonres),
               ("java-nr", iter_java_nonres)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/material/labels/taxonomy/data/evidence.jsonl")
    ap.add_argument("--subset", choices=["residual", "nonresidual", "all"], default="all")
    args = ap.parse_args()
    sources = {"residual": RESIDUAL, "nonresidual": NONRESIDUAL,
               "all": RESIDUAL + NONRESIDUAL}[args.subset]

    stats = {}
    with open(args.out, "w", encoding="utf-8") as fh:
        for lang, it in sources:
            s = {"n": 0, "with_report": 0, "with_diff": 0, "with_refs": 0, "with_cve": 0,
                 "suspect_link": 0,
                 "hit_facets": {"symptom": 0, "fault_type": 0, "security": 0}}
            for rec in it():
                rec["descriptions"] = {k: v for k, v in rec["descriptions"].items() if v}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                s["n"] += 1
                if rec["issue"].get("body") or rec["descriptions"]:
                    s["with_report"] += 1
                if rec["issue_link"] == "suspect":
                    s["suspect_link"] += 1
                if rec["diff"]:
                    s["with_diff"] += 1
                if rec["refs"]:
                    s["with_refs"] += 1
                if rec["cve_ids"]:
                    s["with_cve"] += 1
                for f in {h["facet"] for h in rec["keyword_hits"]}:
                    s["hit_facets"][f] += 1
            stats[lang] = s

    print(f"wrote {args.out}")
    print(f"{'lang':7} {'n':>6} {'report%':>8} {'diff%':>6} {'refs%':>6} {'cve':>5}"
          f" {'badlink':>8} {'symp%':>6} {'type%':>6} {'sec%':>5}")
    for lang, s in stats.items():
        n = s["n"]
        hf = s["hit_facets"]
        print(f"{lang:7} {n:>6} {100*s['with_report']/n:>7.1f}% {100*s['with_diff']/n:>5.1f}%"
              f" {100*s['with_refs']/n:>5.1f}% {s['with_cve']:>5} {s['suspect_link']:>8}"
              f" {100*hf['symptom']/n:>5.1f}% {100*hf['fault_type']/n:>5.1f}%"
              f" {100*hf['security']/n:>4.1f}%")


if __name__ == "__main__":
    main()
