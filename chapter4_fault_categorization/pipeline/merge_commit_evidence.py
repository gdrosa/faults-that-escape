#!/usr/bin/env python3
"""Fold fetched commit messages and issues back into an augmented corpus.

Writes a new corpus rather than touching `data_dist/evidence.jsonl.gz`, so the
packaged distribution keeps verifying against its SHA256SUMS.

Two things make this more than a field copy:

* the packaged commit messages are truncated, and the classifier matches against
  the distilled `*_heuristic` views, so a replaced message must be re-distilled;
* an issue is only evidence about *this* fault.  Bare "#123" references are
  dropped (django tracks on Trac, old cpython on bpo, and GitHub serves an
  unrelated pull request under that number), as are pull requests and issues
  opened after the fix landed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from datetime import datetime

from distill import distil_commit, distil_issue
from fetch_commit_evidence import repo_of
from taxonomy_keywords import extract_cves, extract_refs, scan

TRUSTED_REFS = {"url", "closing_keyword", "gh_prefix"}

# Repos where a bare "#123" is a ticket in someone else's tracker: django on
# Trac, cpython on bpo before 2022.  Everywhere else the number really is a
# GitHub one, and the checks in usable_issues() carry the risk -- 62% of bare
# references turn out to be pull requests and are dropped on that ground alone.
EXTERNAL_TRACKERS = {"django/django", "python/cpython"}

# A pull request body is an author describing their own change, not a user
# reporting a failure, so it is a weaker report than an issue and never
# displaces one.  It is the only report most non-residual fixes have.
MIN_PR_BODY = 40


def link_suspect(commit_date: str, issue_created_at: str) -> str:
    """Copy of extract_evidence.link_suspect, which is behind a pandas import.

    True when the linked issue was opened after the fixing commit landed: such a
    pair cannot be a fix-for-issue link.  '' means undecidable, not clean.
    """
    try:  # both are ISO-8601; tolerate one day of timezone/rebase skew
        c = datetime.fromisoformat((commit_date or "").replace("Z", "+00:00"))
        i = datetime.fromisoformat((issue_created_at or "").replace("Z", "+00:00"))
    except ValueError:
        return ""
    return "suspect" if (i - c).total_seconds() > 86400 else "plausible"


def open_corpus(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def load_fetched(path: Path) -> dict[tuple[str, str], dict]:
    found: dict[tuple[str, str], dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                key = (rec["repo"], rec["fixing_commit"])
                # A retried commit appears twice; never let the failed attempt
                # shadow the successful one.
                if rec.get("error") and found.get(key) and not found[key].get("error"):
                    continue
                found[key] = rec
    return found


def usable_issues(fetched: dict, stats: Counter) -> list[dict]:
    """Issues that plausibly describe the fault this commit fixed."""
    keep = []
    for issue in fetched.get("issues") or []:
        if issue.get("ref_source") not in TRUSTED_REFS and issue.get("repo") in EXTERNAL_TRACKERS:
            stats["issue dropped: bare reference into another tracker"] += 1
            continue
        if issue.get("is_pull_request"):
            stats["issue dropped: is a pull request"] += 1
            continue
        if not (issue.get("body") or "").strip():
            stats["issue dropped: empty body"] += 1
            continue
        if link_suspect(fetched.get("commit_date") or "", issue.get("created_at") or "") == "suspect":
            stats["issue dropped: opened after the fix"] += 1
            continue
        keep.append(issue)
    return keep


def rescan(rec: dict) -> None:
    """Re-run the keyword heuristic over the record's current evidence.

    keyword_hits, refs and cve_ids are all derived from the natural-language
    fields at extraction time (extract_evidence.make_record), so restoring a
    commit message or attaching a report invalidates all three.  Left alone, an
    empty keyword_hits reads as "the heuristic found nothing here" when it
    really means "the heuristic never saw this text" -- the two are opposite
    findings for a corpus statistic.  Records the merge did not touch keep the
    dataset's own values.
    """
    issue = rec.get("issue") if isinstance(rec.get("issue"), dict) else {}
    descriptions = rec.get("descriptions") if isinstance(rec.get("descriptions"), dict) else {}
    prior = rec.get("prior_annotations") if isinstance(rec.get("prior_annotations"), dict) else {}
    fields = {
        "commit_message": rec.get("commit_message"),
        "issue_body": issue.get("body"),
        "issue_labels": issue.get("labels"),
        **{f"description_{k}": v for k, v in descriptions.items()},
        **{f"prior_{k}": prior.get(k) for k in ("bug_type", "impact")},
    }
    fields = {k: v for k, v in fields.items() if isinstance(v, str) and v}
    rec["keyword_hits"] = scan(fields)
    rec["refs"] = extract_refs(fields)
    rec["cve_ids"] = extract_cves(dict(fields, cve_field=prior.get("cve_id") or ""))


def augment(rec: dict, fetched: dict, stats: Counter) -> dict:
    out = dict(rec)
    provenance: dict[str, object] = {"repo": fetched["repo"], "fixing_commit": fetched["fixing_commit"]}

    full = (fetched.get("commit_message") or "").strip()
    if full and full != (rec.get("commit_message") or "").strip() and len(full) > len(rec.get("commit_message") or ""):
        out["commit_message"] = full
        out["commit_message_heuristic"] = distil_commit(full)
        provenance["commit_message"] = "github"
        stats["commit message replaced"] += 1

    if not ((rec.get("issue") or {}).get("body") or "").strip():
        usable = usable_issues(fetched, stats)
        if usable:
            # One issue, never a concatenation: merging two reports would build a
            # description no single source states.
            issue = max(usable, key=lambda i: len(i.get("body") or ""))
            body = issue["body"]
            out["issue"] = {k: v for k, v in {
                "url": f"https://github.com/{issue['repo']}/issues/{issue['number']}",
                "number": str(issue["number"]),
                "body": body,
                "labels": ", ".join(issue.get("labels") or []),
                "created_at": issue.get("created_at") or "",
            }.items() if v}
            out["issue_message_heuristic"] = distil_issue(body)
            out["issue_link"] = link_suspect(fetched.get("commit_date") or "", issue.get("created_at") or "")
            out["evidence_completeness"] = "message_and_report"
            provenance["issue"] = f"github#{issue['number']} via {issue['ref_source']}"
            stats["issue added"] += 1
        else:
            # A "Fixes #123" that turned out to be a pull request was already
            # downloaded and dropped above; it is the same kind of report the
            # /pulls endpoint returns, so it belongs in the same pool.
            referenced = [i for i in fetched.get("issues") or []
                          if i.get("is_pull_request")
                          and not (i.get("ref_source") not in TRUSTED_REFS
                                   and i.get("repo") in EXTERNAL_TRACKERS)]
            pool = (fetched.get("pull_requests") or []) + referenced
            pr = max((p for p in pool if len((p.get("body") or "").strip()) >= MIN_PR_BODY),
                     key=lambda p: len(p.get("body") or ""), default=None)
            if pr:
                body = pr["body"].strip()
                pr_repo = pr.get("repo") or fetched["repo"]
                # The title stays out of `body`: quotes are checked against that
                # field, and the packaged strata never put a title in it.
                out["issue"] = {
                    "url": f"https://github.com/{pr_repo}/pull/{pr['number']}",
                    "number": str(pr["number"]),
                    "title": pr.get("title") or "",
                    "body": body,
                }
                out["issue_message_heuristic"] = distil_issue(body)
                out["issue_link"] = "plausible"  # the pull request contains this commit
                out["evidence_completeness"] = "message_and_pull_request"
                provenance["issue"] = f"github-pr#{pr['number']} (pull request body)"
                stats["pull request body used as the report"] += 1

    if len(provenance) > 2:
        rescan(out)
        stats["keyword heuristic re-run"] += 1
        out["augmentation"] = provenance
        stats["records augmented"] += 1
    return out


def _selftest() -> None:
    rec = {"commit_message": "Fix race condition in the reader. Fixes #7. See CVE-2020-1234.",
           "issue": {"body": "Segfaults intermittently under heavy load", "labels": "bug"},
           "descriptions": {}, "prior_annotations": {"cve_id": "CVE-2019-9999"}}
    rescan(rec)
    seen = {(h["facet"], h["hint"], h["field"]) for h in rec["keyword_hits"]}
    assert ("fault_type", "concurrency_or_ordering", "commit_message") in seen, seen
    assert rec["cve_ids"] == ["CVE-2019-9999", "CVE-2020-1234"], rec["cve_ids"]
    assert rec["refs"] == {"closing_refs": ["7"]}, rec["refs"]
    # An untouched record must keep the dataset's own values, not be re-derived.
    stats: Counter[str] = Counter()
    kept = augment({"commit_message": "x", "issue": {"body": "y"}, "keyword_hits": ["original"]},
                   {"repo": "a/b", "fixing_commit": "c", "commit_message": "x"}, stats)
    assert kept["keyword_hits"] == ["original"], kept
    assert link_suspect("2020-01-02T00:00:00Z", "2020-01-09T00:00:00Z") == "suspect"
    assert link_suspect("2020-01-09T00:00:00Z", "2020-01-02T00:00:00Z") == "plausible"
    print("merge_commit_evidence selftest OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="check the heuristic rescan, make no changes")
    ap.add_argument("--corpus", type=Path, default=Path("data_dist/evidence.jsonl.gz"))
    ap.add_argument("--fetched", type=Path, default=Path("data/commit_evidence.jsonl"))
    ap.add_argument("--output", type=Path, default=Path("data/evidence_augmented.jsonl"))
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return 0

    fetched = load_fetched(args.fetched)
    stats: Counter[str] = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + ".tmp")

    total = 0
    cover: Counter[tuple[str, str]] = Counter()
    with open_corpus(args.corpus) as src, temp.open("w", encoding="utf-8", newline="\n") as out:
        for line in src:
            rec = json.loads(line)
            total += 1
            key = (repo_of(rec) or "", (rec.get("fixing_commit") or "").strip())
            hit = fetched.get(key)
            if hit and not hit.get("error"):
                rec = augment(rec, hit, stats)
            elif hit:
                stats["fetch errored, record left as is"] += 1
            else:
                stats["no fetched data for this commit"] += 1
            group = rec.get("residuality") or "unknown"
            has_commit = bool((rec.get("commit_message") or "").strip())
            has_report = bool(((rec.get("issue") or {}).get("body") or "").strip())
            cover[(group, "records")] += 1
            cover[(group, "commit_message")] += has_commit
            cover[(group, "report")] += has_report
            cover[(group, "both")] += has_commit and has_report
            out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(args.output)

    coverage = {}
    for group in sorted({g for g, _ in cover}):
        n = cover[(group, "records")]
        coverage[group] = {"records": n, **{
            what: f"{cover[(group, what)]} ({100 * cover[(group, what)] / n:.1f}%)"
            for what in ("commit_message", "report", "both")}}

    print(json.dumps({
        "records": total,
        "fetched_commits": len(fetched),
        "output": str(args.output),
        "coverage": coverage,
        "stats": dict(sorted(stats.items())),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
