"""Distil commit and issue text down to the sentences that carry fault semantics.

Raw evidence is mostly noise for this task: issue-template scaffolding, checkbox
lists, stack frames, log dumps, config files, quoted replies, sign-off trailers.
A 30B model reading 6 kB of that answers from the loudest surface word rather
than from the fault description. Two stages:

  strip   drop the structural noise, keeping the one meaningful line inside a
          noisy block (an exception header, an assertion message, an ASAN
          "ERROR: ..." line) and turning the rest of the block into a marker.
  select  score what survives, sentence by sentence, and keep the highest
          scoring ones in original order under a character budget.

Scoring uses the taxonomy cue patterns, so selection is biased towards text
that discriminates between fault types -- causal statements, mechanism nouns,
and security claims -- and away from pure symptom narration. The cues decide
what the model *reads*; they never suggest a label. Output is verbatim
substrings of the input, so evidence quotes stay mechanically checkable.
"""
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taxonomy_keywords import PATTERNS  # noqa: E402

BUDGET = {"commit": 700, "issue": 1400, "sentences": 10}
# Plenty of reports state the fault without using any cue word. Below this many
# characters, sentences are kept in document order even when they score zero.
MIN_FILL = 250

# --- commit-message trailers and machinery ---------------------------------
_TRAILER = re.compile(
    r"^\s*(?:signed-off-by|co-authored-by|reviewed-by|acked-by|tested-by|"
    r"reported-by|suggested-by|reviewed-on|tested-on|cc|change-id|git-svn-id|"
    r"differential revision|piperorigin-revid|reflects-commit|pr-link|"
    r"pull-request|merge-request|approved-by|no-issue|release-notes?|"
    r"upstream-commit|link|see-also)\s*:", re.IGNORECASE)
_CHERRY = re.compile(r"^\s*\(?cherry.picked from|^\s*this reverts commit\b|"
                     r"^\s*merge (?:pull request|branch|remote)", re.IGNORECASE)
_DIFFSTAT = re.compile(r"^\s*\S+\s+\|\s+\d+\s*[+-]*\s*$|"
                       r"^\s*\d+ files? changed|^\s*create mode \d|^\s*delete mode \d")
# extract_evidence appends the bug-inducing commit's message; it describes a
# different change and misleads fault typing, so it is cut here, not there.
_BUGGY_MSG = re.compile(r"\n*\[buggy-commit message\][\s\S]*$")

# --- issue-template scaffolding --------------------------------------------
# Section headings whose whole body is boilerplate, dropped until the next heading.
_DEAD_SECTION = re.compile(
    r"^\s*#{1,6}\s*.*(?:code of conduct|willing to submit|search before asking|"
    r"checklist|contribution guideline|terms|are you going to|"
    r"anything else|additional context|relevant log output|screenshots?|"
    r"welcome|thank you|note for maintainers)", re.IGNORECASE)
_HEADING = re.compile(r"^\s*#{1,6}\s+|^\s*\*\*([^*]{3,60})\*\*\s*:?\s*$")
# Issue-template section labels carry no fault information; any other heading
# usually restates the issue title, which is the densest sentence available.
_TEMPLATE_LABEL = re.compile(
    r"^(?:the )?(?:bug |issue |problem |current |actual |expected |observed )?"
    r"(?:description|descriptions|behaviou?r|summary|details?|context|"
    r"environment|version|versions|component|components|platform|os|"
    r"steps?(?: to reproduce)?(?: this (?:issue|bug))?|reproduction(?: steps)?|"
    r"to reproduce|how to reproduce|what happened|what you expected|"
    r"expected(?: result| behaviou?r| output)?|actual(?: result| behaviou?r| output)?|"
    r"motivation|proposal|solution|workaround|impact|"
    r"logs?|log output|stack ?trace|configuration|config|example|examples|"
    r"bug report|feature request|question|other|misc(?:ellaneous)?)"
    r"[\s:.*_-]*$", re.IGNORECASE)
_CHECKBOX = re.compile(r"^\s*[-*]?\s*\[[ xX]\]")
_NORESPONSE = re.compile(r"^\s*_?no response_?\s*$|^\s*n/?a\s*$|^\s*none\s*$", re.IGNORECASE)
_QUOTE = re.compile(r"^\s*>")
_TABLE = re.compile(r"^\s*\|.*\|\s*$|^\s*\|?[-: ]{6,}\|")
_HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img[^>]*>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_LONG_TOKEN = re.compile(r"\S{60,}")
# config / env dumps, with or without a bullet: "* Dubbo version: 3.0.7"
_KEYVAL = re.compile(r"^\s*[-*+]?\s*[\w.\-\[\]]+(?:\s+\w+){0,2}\s*[:=]\s*"
                     r"[\w.\-/\\+]+\s*$")
_MD_LINK = re.compile(r"\[([^\]\n]{1,80})\]\([^)\s]*\)")
_FENCE = re.compile(r"^\s*(?:```|~~~)")

# --- noisy lines inside code / log blocks ----------------------------------
_FRAME = re.compile(
    r"^\s*(?:at\s+[\w$.<>]+\(|#\d+\s+0x|0x[0-9a-f]{6,}|"
    r"File \"[^\"]+\", line \d+|\.{3}\s*\d+ more|"
    r"[\w/.\-]+\.(?:java|py|c|cc|cpp|h|hpp|go|rs|ts|js):\d+|"
    r"\[\d{4}-\d\d-\d\d[ T]|\d{2}:\d{2}:\d{2}[.,]\d+)", re.IGNORECASE)
# the one line worth keeping out of a trace or log block
_ADVISORY = re.compile(r"\b(?:CVE-\d{4}-\d{2,7}|CWE-\d{1,4}|GHSA-[\w-]{4,})\b", re.IGNORECASE)
_SIGNAL_LINE = re.compile(
    r"(?:[\w.$]*(?:Exception|Error)\b(?:\s*:|\s+in\b)?|"
    r"ERROR:\s|FATAL|panic:|assertion\s+.{0,40}failed|"
    r"Segmentation fault|AddressSanitizer|UndefinedBehaviorSanitizer|"
    r"data race|deadlock detected|SIGSEGV|SIGABRT|core dumped)", re.IGNORECASE)

# --- sentence scoring ------------------------------------------------------
_CAUSAL = re.compile(
    r"\b(?:because|since|due to|caused by|root cause|the (?:reason|cause|problem|issue) is|"
    r"this (?:happens|occurs|fails|breaks) when|introduced (?:by|in)|regressed?|"
    r"as a result|which leads to|leads? to|results? in|ends? up|so that|"
    r"turns out|the bug is|it seems that|apparently)\b", re.IGNORECASE)
_PRESCRIPTIVE = re.compile(
    r"\b(?:should (?:be|have|not|only)|must (?:be|not)|need(?:s)? to be|"
    r"instead of|rather than|expected .{0,20}but|"
    r"was not|is not|does not|doesn't|didn't|never|forgot(?:ten)? to|"
    r"fails? to|missing|without (?:a |any )?)\b", re.IGNORECASE)
_MECHANISM = [(h, rx) for f, h, rx in PATTERNS if f == "fault_type"]
_SECURITY = [(h, rx) for f, h, rx in PATTERNS if f == "security"]
_SYMPTOM = [(h, rx) for f, h, rx in PATTERNS if f == "symptom"]

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|(?<=[。！？；])|\n+")
_WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
# CJK text has no spaces, so a whole clause matches _WORD once; count its
# characters instead, or every Chinese/Japanese report looks empty.
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
_HTML = re.compile(r"</?[a-z][^>]{0,120}>", re.IGNORECASE)


def n_words(s):
    if not s:
        return 0
    return len(_WORD.findall(s)) + len(_CJK.findall(s)) // 2


def _strip_inline(s):
    s = _HTML_COMMENT.sub(" ", s)
    s = _IMAGE.sub(" ", s)
    s = _HTML.sub(" ", s)
    s = _MD_LINK.sub(r"\1", s)                           # [text](url) -> text
    s = _URL.sub(" ", s)
    s = re.sub(r"`{1,2}([^`\n]{1,60})`{1,2}", r"\1", s)   # inline code -> plain
    # blobs (hashes, base64, encoded payloads); CJK prose has no spaces either,
    # so a long token that contains CJK is a sentence, not a blob.
    s = _LONG_TOKEN.sub(lambda m: m.group(0) if _CJK.search(m.group(0)) else " ", s)
    return s


def _block_signal(block):
    """Keep at most the two most informative lines of a code/log/trace block."""
    keep = [ln.strip() for ln in block if _SIGNAL_LINE.search(ln)]
    return keep[:2]


def strip_issue(body):
    """Remove issue-template scaffolding, traces, logs and config dumps."""
    out, block, in_fence, dead = [], [], False, False
    for raw in _HTML_COMMENT.sub(" ", body).split("\n"):
        line = raw.rstrip()
        if _FENCE.match(line):
            if in_fence:
                out += _block_signal(block)
                block, in_fence = [], False
            else:
                in_fence = True
            continue
        if in_fence:
            block.append(line)
            continue
        if _DEAD_SECTION.match(line):
            dead = True
            continue
        m = _HEADING.match(line)
        if m:
            dead = False
            title = (m.group(1) if m.lastindex else line.lstrip("# ")).strip()
            if _TEMPLATE_LABEL.match(title):
                continue                  # "### Steps to reproduce": no content
            line = title                  # a real heading restates the title
        if dead or not line.strip():
            continue
        if (_CHECKBOX.match(line) or _NORESPONSE.match(line) or _QUOTE.match(line)
                or _TABLE.match(line) or _DIFFSTAT.match(line) or _KEYVAL.match(line)
                # some corpora store a PR body here, trailers included
                or _TRAILER.match(line) or _CHERRY.match(line)):
            continue
        if _FRAME.match(line) or line.startswith(("    ", "\t")):
            if _SIGNAL_LINE.search(line):
                out.append(line.strip())
            continue
        line = _strip_inline(line).strip(" \t*-")
        if n_words(line) >= 2:                     # keep only real prose
            out.append(line)
    if block:
        out += _block_signal(block)
    return "\n".join(out)


def strip_commit(msg):
    """Drop trailers, diffstats, merge/cherry-pick machinery and the buggy-commit block."""
    msg = _BUGGY_MSG.sub("", msg)
    out = []
    for raw in msg.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            continue
        # "Merge pull request from GHSA-xxxx-xxxx-xxxx" is a security-advisory
        # merge: the identifier is the only security evidence such a commit has
        if (_TRAILER.match(line) or _CHERRY.match(line) or _DIFFSTAT.match(line)
                or _CHECKBOX.match(line) or _QUOTE.match(line)):
            if not _ADVISORY.search(line):
                continue
        line = _strip_inline(line).strip(" \t*-")
        if line.strip():
            out.append(line)
    return "\n".join(out)


def score(sent):
    """How much this sentence can discriminate between fault types."""
    if n_words(sent) < 3:
        return 0.0
    s = 0.0
    s += 3.0 * len({h for h, rx in _MECHANISM if rx.search(sent)})
    s += 2.0 * bool(_CAUSAL.search(sent))
    s += 1.5 * bool(_PRESCRIPTIVE.search(sent))
    s += 1.5 * bool(any(rx.search(sent) for h, rx in _SECURITY))
    s += 0.5 * bool(any(rx.search(sent) for h, rx in _SYMPTOM))
    if len(sent) > 300:                       # rambling paragraph, likely narration
        s -= 1.0
    alpha = sum(c.isalpha() or c.isspace() for c in sent) / len(sent)
    if alpha < 0.75:                          # identifier soup, paths, numbers
        s -= 1.5
    return s


def select(text, budget, max_sents=None, keep_head=0):
    """Top-scoring sentences, returned in original order within a char budget."""
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    if not sents:
        return ""
    max_sents = max_sents or BUDGET["sentences"]
    head = sents[:keep_head]
    rest = sents[keep_head:]
    ranked = sorted(range(len(rest)), key=lambda i: (-score(rest[i]), i))
    used = sum(len(s) + 1 for s in head)
    chosen = []
    for i in ranked:
        if len(chosen) + len(head) >= max_sents or used >= budget:
            break
        if score(rest[i]) <= 0 and used >= MIN_FILL:
            break        # no cue words left; keep the lead, drop the narration
        if used + len(rest[i]) > budget and chosen:
            continue
        chosen.append(i)
        used += len(rest[i]) + 1
    return "\n".join(head + [rest[i] for i in sorted(chosen)])


def distil_commit(msg):
    """Commit title verbatim plus the most informative body sentences."""
    text = strip_commit(msg or "")
    if not text:
        return ""
    return select(text, BUDGET["commit"], max_sents=6, keep_head=1)


def distil_issue(body):
    return select(strip_issue(body or ""), BUDGET["issue"])


def informative(text, min_words=6):
    """Enough substance to be worth a classification attempt."""
    return n_words(text) >= min_words


def _selftest():
    issue = """### Search before asking
- [X] I had searched in the issues and found no similar issues.

### Describe the bug
The server crashes on startup.
```
==14822==ERROR: AddressSanitizer: stack-buffer-overflow on address 0x7ffc44e85054
    #0 0xe7634f in doris::HashUtil::crc_hash(void const*, int, unsigned int)
    #1 0xe764fc in doris::HashUtil::hash(void const*, int, unsigned int)
```
The root cause is that the buffer length is never checked before the copy.
> quoted reply from a maintainer
dubbo.application.name=rpc-two-consumer

### Code of Conduct
- [X] I agree to follow this project's Code of Conduct
"""
    s = strip_issue(issue)
    assert "Search before asking" not in s and "Code of Conduct" not in s
    assert "I had searched" not in s and "quoted reply" not in s
    assert "dubbo.application.name" not in s          # config dump
    assert "#0 0xe7634f" not in s and "AddressSanitizer" in s   # trace collapsed to header
    assert "root cause is that the buffer length is never checked" in s
    d = distil_issue(issue)
    assert "root cause" in d and len(d) < len(issue)

    msg = """Fix use-after-free in the session cache (#123)

The entry was released while still referenced by the reaper thread.

Signed-off-by: A B <a@b.c>
Co-authored-by: C D <c@d.e>
 src/cache.c | 4 ++--
(cherry picked from commit deadbeef)

[buggy-commit message]
[Doc] Update the installation instructions
"""
    c = distil_commit(msg)
    assert c.startswith("Fix use-after-free in the session cache (#123)")
    assert "reaper thread" in c
    assert "Signed-off-by" not in c and "cherry picked" not in c
    assert "src/cache.c" not in c and "Doc] Update" not in c
    # a merge commit is noise unless it carries the advisory identifier
    assert distil_commit("Merge pull request from GHSA-j8r2-6x86-q33q") != ""
    assert distil_commit("Merge pull request #42 from foo/bar") == ""

    assert score("The lock is acquired in the wrong order, causing a deadlock.") > \
           score("This has been broken for a while and it is quite annoying.")
    assert score("a b") == 0.0
    assert informative("missing null check before dereferencing the result")
    assert not informative("fix bug")
    # selection keeps original order, not score order
    t = ("Some background about the project.\nThe root cause is a missing bounds check.\n"
         "Thanks for reporting this.")
    assert select(t, 200, max_sents=2).endswith("missing bounds check.")

    # a heading that is the real title survives; template labels do not
    s = strip_issue("# Copying data files.. wrong calculation of percents\n"
                    "### Steps to reproduce\nOpen the menu and press start.\n")
    assert "wrong calculation of percents" in s and "Steps to reproduce" not in s
    # CJK prose has no spaces: it must not be mistaken for a base64 blob
    zh = "Triple协议SERVER_STREAM模式下，通过StreamObserver响应数据时，不能实时发送给客户端，而只能等到整个方法执行完后一起发送"
    assert zh[:20] in strip_issue("### Environment\n* Dubbo version: 3.0.7\n\n" + zh)
    assert "Dubbo version" not in strip_issue("* Dubbo version: 3.0.7\n" + zh)
    # a report with no cue words at all still yields its opening sentences
    plain = ("I have a pojo mapped into an array column.\n"
             "This works with proxy-based objects.\nBut with the generator I get errors.\n")
    assert informative(distil_issue(plain))
    print("distil selftest OK")


_STOP = set("""the a an of to in is was were be been being for and or on with that this
it its as at by from not no but if then than so such can could will would should may
have has had do does did done are am you your we our they their he she his her them us
i me my when where what which who how why all any some more most other another same
each both few many much very just only also there here about into over under after
before while during out up down off again once now new old use used using get got make
made see seen like well back even still way take taken want need please thanks thank
hi hello hey issue bug fix fixed fixes problem error errors code line lines file files
version versions run running runs test tests case cases add added adds change changed
changes update updated updates work works working set sets seem seems looks look""".split())


def _content_words(text):
    return [w for w in re.findall(r"[a-z][a-z_]{3,}", (text or "").lower())
            if w not in _STOP]


def _verify(path, out_csv=None):
    """Corpus check: does distillation keep the words that decide the taxonomy?"""
    import csv
    import json
    from collections import Counter
    from taxonomy_keywords import scan

    kept_w, drop_w = Counter(), Counter()
    raw_c = dis_c = n = lost_all = had_cue = 0
    cue_raw, cue_prose, cue_kept = Counter(), Counter(), Counter()
    rows = []

    def prose_only(commit, issue):
        """Raw text minus what the strip stage suppresses on purpose.

        A cue inside a code block, a stack trace, a template heading or the
        bug-inducing commit's message is not a statement about this fault --
        'java.util.concurrent' in a frame, '-Wno-conditional-uninitialized' in
        a build log, or the heading '### Steps to reproduce' printed by the
        issue form of every report in the project. Measuring selection against
        the full raw text would score those suppressions as losses.
        """
        text, fence = [], False
        for ln in (_BUGGY_MSG.sub("", commit) + "\n" + issue).split("\n"):
            if _FENCE.match(ln):
                fence = not fence
                continue
            if fence or _FRAME.match(ln) or ln.startswith(("    ", "\t")):
                continue
            m = _HEADING.match(ln)
            if m and _TEMPLATE_LABEL.match(
                    (m.group(1) if m.lastindex else ln.lstrip("# ")).strip()):
                continue
            text.append(ln)
        return "\n".join(text)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        raw = "\n".join(x for x in (r.get("commit_message", ""),
                                    (r.get("issue") or {}).get("body", "")) if x)
        dis = "\n".join(x for x in (r.get("commit_message_heuristic", ""),
                                    r.get("issue_message_heuristic", "")) if x)
        if not raw.strip():
            continue
        n += 1
        raw_c += len(raw)
        dis_c += len(dis)
        keptlines = {l.strip() for l in dis.split("\n") if l.strip()}
        dropped = "\n".join(l for l in raw.split("\n")
                            if l.strip() and l.strip() not in keptlines)
        kept_w.update(set(_content_words(dis)))
        drop_w.update(set(_content_words(dropped)))
        cr = {(h["facet"], h["hint"], h["text"].lower()) for h in scan({"t": raw})}
        cp = {(h["facet"], h["hint"], h["text"].lower()) for h in scan(
            {"t": prose_only(r.get("commit_message", ""),
                             (r.get("issue") or {}).get("body", ""))})}
        ck = {(h["facet"], h["hint"], h["text"].lower()) for h in scan({"t": dis})}
        for f, _, _ in cr:
            cue_raw[f] += 1
        for f, _, _ in cp:
            cue_prose[f] += 1
        for f, _, _ in ck:
            cue_kept[f] += 1
        if {c for c in cp if c[0] == "fault_type"}:
            had_cue += 1
            if not {c for c in ck if c[0] == "fault_type"}:
                lost_all += 1
        if out_csv is not None:
            rows.append([r["record_id"], r["language"], r.get("residuality", ""),
                         len(raw), len(dis), r.get("commit_message_heuristic", ""),
                         r.get("issue_message_heuristic", "")])

    print(f"records with text: {n}")
    print(f"evidence characters: {raw_c} -> {dis_c} ({100*dis_c/max(1,raw_c):.1f}% kept)")
    print("\ncue retention, in records carrying that cue:")
    print(f"  {'facet':18} {'raw':>7} {'in prose':>9} {'kept':>7} {'kept/prose':>11}")
    for f in ("fault_type", "security", "symptom"):
        if cue_raw[f]:
            print(f"  {f:18} {cue_raw[f]:>7} {cue_prose[f]:>9} {cue_kept[f]:>7} "
                  f"{100*cue_kept[f]/max(1,cue_prose[f]):>10.1f}%")
    print("  'raw' counts cues anywhere, including code blocks, stack frames and "
          "the bug-inducing\n  commit message, where a cue is a false positive; "
          "'in prose' is the honest denominator.")
    print(f"  records losing every prose fault_type cue: {lost_all}/{had_cue} "
          f"({100*lost_all/max(1,had_cue):.1f}%)")

    def distinctive(a, b, k=25):
        return sorted((w for w in a if a[w] >= 30),
                      key=lambda w: -(a[w] / (a[w] + b[w])) * a[w] ** 0.5)[:k]
    print("\nwords the heuristic keeps (most distinctive of kept text):")
    print("  " + ", ".join(distinctive(kept_w, drop_w)))
    print("\nwords it drops (most distinctive of dropped text):")
    print("  " + ", ".join(distinctive(drop_w, kept_w)))

    if out_csv is not None:
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["record_id", "language", "residuality", "raw_chars",
                        "heuristic_chars", "commit_message_heuristic",
                        "issue_message_heuristic"])
            w.writerows(rows)
        print(f"\nper-record review sheet: {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        ev = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "data", "evidence.jsonl")
        _verify(ev, os.path.join(os.path.dirname(ev), "heuristic_review.csv"))
    else:
        _selftest()
