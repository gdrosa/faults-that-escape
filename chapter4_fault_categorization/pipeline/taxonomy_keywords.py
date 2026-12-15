"""Curated keyword heuristic for the residual-fault taxonomy campaign.

Patterns are grouped by codebook facet and carry the coordinate they hint at.
They are scanned over natural-language evidence only (commit messages, issue
text, curated descriptions), never over source code or diffs, so that surface
forms in code (e.g. exception class names in an unrelated hunk) cannot fire.

The hits are NOT shown to the classifier. Suggesting a label to the model
makes the resulting distribution a picture of these regexes rather than of the
corpus, which is exactly the number the study is trying to measure. They are
used for two things only: corpus statistics, and scoring which sentences of
the raw evidence survive into the prompt (distill.py).
"""
import re

# (facet, hint, pattern) -- compiled case-insensitively below. Facets and
# hints follow codebook.json; "symptom" is deliberately not a facet there
# (a symptom does not determine a fault type) but is scored weakly when
# selecting evidence sentences.
_RAW = [
    # ---- symptom (weak evidence: observed failure, not fault mechanism) ----
    ("symptom", "crash", r"segmentation fault|segfault|core dump(?:ed)?|stack overflow"),
    ("symptom", "crash", r"\bcrash(?:es|ed|ing)?\b|\babort(?:s|ed|ing)?\b|\bpanic(?:s|ked)?\b"),
    ("symptom", "crash", r"unhandled exception|uncaught exception|fatal error|assertion fail(?:s|ed|ure)?"),
    ("symptom", "crash", r"NullPointerException|\bNPE\b|null pointer dereference|IndexOutOfBounds|ArrayIndexOutOf"),
    ("symptom", "crash", r"\bTraceback \(most recent call last\)|raises? an? (?:\w+)?(?:Error|Exception)"),
    ("symptom", "hang", r"\bhang(?:s|ed|ing)?\b|\bdeadlock(?:s|ed)?\b|\bfreez(?:e|es|ing)\b|\bfrozen\b"),
    ("symptom", "hang", r"\bstuck\b|infinite loop|never (?:return|complete|terminate|finish)e?s?|\blivelock\b"),
    ("symptom", "hang", r"\btime[sd]? ?out\b|\btimeout\b|no(?:t)? respond(?:s|ing)?|unresponsive"),
    ("symptom", "wrong_output", r"(?:wrong|incorrect|invalid|bad|unexpected) (?:result|value|output|answer|data|behaviou?r|response)"),
    ("symptom", "wrong_output", r"\bcorrupt(?:s|ed|ion)?\b|data loss|silently (?:fail|ignore|drop|wrong)|\bgarbage\b"),
    ("symptom", "degradation", r"performance (?:regression|degradation|issue|problem)|\bslow(?:er|down|ness)?\b|high (?:cpu|memory) usage"),
    ("symptom", "degradation", r"out of memory|\bOOM\b|too many open files|disk (?:full|space)|resource exhaustion"),
    # ---- fault_type ------------------------------------------------------
    ("fault_type", "checking_or_validation", r"missing (?:check|validation|guard|test for|verification)|(?:check|validation) (?:is |was )?missing"),
    ("fault_type", "checking_or_validation", r"(?:null|none|nil|empty|bounds?|range|overflow|underflow|length|size) check|sanity check|validate[sd]? (?:the )?input"),
    ("fault_type", "checking_or_validation", r"edge case|corner case|boundary condition|does ?n[o']t (?:check|validate|verify|handle)|fail(?:s|ed)? to (?:check|validate|handle)"),
    ("fault_type", "checking_or_validation", r"error handling|exception handling|(?:unhandled|ignored|unchecked) (?:error|exception|return)|return (?:value|code) (?:is |was )?(?:not checked|ignored)"),
    ("fault_type", "state_or_resource_management", r"(?:wrong|incorrect|bad|stale) (?:value|constant|default|initiali[sz]ation|flag|state|field)"),
    ("fault_type", "state_or_resource_management", r"\buninitiali[sz]ed\b|not (?:properly )?initiali[sz]ed|initiali[sz](?:e|ation) (?:bug|issue|error|missing)|missing (?:initiali[sz]ation|reset)"),
    ("fault_type", "state_or_resource_management", r"use[- ]after[- ]free|double[- ]free|dangling (?:pointer|reference)|memory leak|resource leak|not (?:released|freed|closed)|leak(?:s|ed|ing)? (?:memory|the buffer|resources|connections)"),
    ("fault_type", "state_or_resource_management", r"\btypo\b|copy[- ]paste error|wrong variable|(?:reset|clear)(?:s|ted)? (?:the )?(?:state|flag|counter)|object lifetime|ownership"),
    ("fault_type", "algorithm_or_logic", r"logic (?:error|bug|issue|flaw)|wrong (?:logic|condition|branch|order of|comparison|operator)"),
    ("fault_type", "algorithm_or_logic", r"loop (?:condition|bound|termination)|inverted (?:condition|logic|check)|wrong (?:algorithm|formula|calculation)"),
    ("fault_type", "algorithm_or_logic", r"off[- ]by[- ]one|\bmiscalculat|\bmis-?comput|rounding error|precision loss|incorrect (?:state transition|parsing|computation)"),
    ("fault_type", "interface_or_contract", r"\bAPI\b|wrong (?:argument|parameter|signature)|argument (?:order|type|count)|parameter (?:order|type|mismatch)"),
    ("fault_type", "interface_or_contract", r"return (?:value|type|code) (?:is |was )?(?:wrong|incorrect|misused)|(?:incompatible|mismatched) (?:type|format|interface|protocol|version|schema)"),
    ("fault_type", "interface_or_contract", r"\bcallback\b|calling convention|contract (?:violation|breach)|misuse[sd]? (?:of )?(?:the )?(?:api|library|function)|(?:serialization|encoding|byte order|endian)"),
    ("fault_type", "concurrency_or_ordering", r"race condition|\bdata race\b|\brace\b|\bconcurren(?:t|cy)\b|thread[- ]?safe(?:ty)?"),
    ("fault_type", "concurrency_or_ordering", r"\block(?:s|ed|ing)?\b|\bmutex\b|\bsemaphore\b|\batomic(?:ity|ally)?\b|\bsynchroniz(?:e|ed|ation)\b|\bvolatile\b"),
    ("fault_type", "concurrency_or_ordering", r"(?:missing|wrong|double) (?:lock|unlock|synchronization)|lock (?:order(?:ing)?|contention)|critical section|out of order|ordering (?:issue|problem|bug)"),
    ("fault_type", "structure_or_capability", r"not (?:yet )?implemented|missing (?:feature|functionality|support|handling of|method|class)|unsupported\b"),
    ("fault_type", "structure_or_capability", r"add support for|should (?:also )?support|no way to|(?:missing|incorrect) (?:relationship|association|invariant)"),
    # ---- security ------------------------------------------------------
    ("security", "security_relevant", r"CVE-\d{4}-\d{2,7}|CWE-\d{1,4}|security advisor(?:y|ies)|\bGHSA-[\w-]{4,}\b"),
    ("security", "security_relevant", r"\bvulnerab(?:le|ility|ilities)\b|\bexploit(?:s|ed|able)?\b|\battack(?:er|s)?\b|\bmalicious\b"),
    ("security", "security_relevant", r"buffer overflow|heap overflow|stack smashing|use[- ]after[- ]free|double[- ]free|out[- ]of[- ]bounds (?:read|write|access)"),
    ("security", "security_relevant", r"(?:sql|command|code|shell|script) injection|\bXSS\b|cross[- ]site|\bCSRF\b|\bSSRF\b|\bRCE\b|path traversal|directory traversal"),
    ("security", "security_relevant", r"denial of service|\bDoS\b|privilege escalation|(?:auth(?:entication|orization)?|permission|access[- ]control) (?:bypass|check|flaw|issue)"),
    ("security", "security_relevant", r"\bsaniti[sz](?:e|ed|ation)|(?:unescaped|unsanitized) input|information (?:disclosure|leak)|hard[- ]?coded (?:password|key|secret|credential)"),
    ("security", "security_relevant", r"\bcryptograph(?:y|ic)\b|weak (?:cipher|hash|random)|insecure (?:default|deserialization|random)|certificate (?:validation|verification)"),
]

PATTERNS = [(facet, hint, re.compile(pat, re.IGNORECASE)) for facet, hint, pat in _RAW]

CVE_RE = re.compile(r"CVE-\d{4}-\d{2,7}", re.IGNORECASE)

# Issue / PR reference extraction (rule: "look for issue or PR references").
_REF_RES = {
    "closing_refs": re.compile(r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s*:?\s*#(\d+)", re.IGNORECASE),
    "hash_refs": re.compile(r"(?<![\w&])#(\d{2,8})\b"),
    "gh_refs": re.compile(r"\bGH-(\d+)\b", re.IGNORECASE),
    "url_refs": re.compile(r"https?://github\.com/[\w.-]+/[\w.-]+/(?:issues|pull)/(\d+)"),
    # JIRA-style keys; CVE/CWE/GHSA/GH and similar identifier prefixes excluded.
    "tracker_keys": re.compile(r"\b(?!(?:CVE|CWE|GHSA|GH|SHA|UTF|ISO)-)[A-Z][A-Z0-9]{1,9}-\d{1,6}\b"),
}


def scan(fields, max_per_facet=12):
    """fields: {field_name: text}. Returns deduplicated advisory hits."""
    hits, seen, per_facet = [], set(), {}
    for field, text in fields.items():
        if not text:
            continue
        for facet, hint, rx in PATTERNS:
            for m in rx.finditer(text):
                key = (facet, hint, m.group(0).lower())
                if key in seen or per_facet.get(facet, 0) >= max_per_facet:
                    continue
                seen.add(key)
                per_facet[facet] = per_facet.get(facet, 0) + 1
                hits.append({"facet": facet, "hint": hint,
                             "text": m.group(0), "field": field})
    return hits


def extract_refs(fields):
    """Issue/PR references found in the natural-language evidence."""
    refs = {}
    for name, rx in _REF_RES.items():
        vals = []
        for text in fields.values():
            if text:
                vals += rx.findall(text)
        if vals:
            refs[name] = sorted(set(vals))
    return refs


def extract_cves(fields):
    vals = set()
    for text in fields.values():
        if text:
            vals |= {c.upper() for c in CVE_RE.findall(text)}
    return sorted(vals)


def _selftest():
    h = scan({"issue_body": "Segmentation fault when parsing; race condition under load. "
                            "Missing null check in the parser. CVE-2023-1234 assigned."})
    got = {(x["facet"], x["hint"]) for x in h}
    assert ("symptom", "crash") in got
    assert ("fault_type", "concurrency_or_ordering") in got
    assert ("fault_type", "checking_or_validation") in got
    assert ("security", "security_relevant") in got
    assert {f for f, _, _ in _RAW} == {"symptom", "fault_type", "security"}
    r = extract_refs({"msg": "Fixes #123, see GH-77 and PROJ-9 and "
                             "https://github.com/a/b/issues/45"})
    assert r["closing_refs"] == ["123"] and r["gh_refs"] == ["77"]
    assert extract_refs({"m": "Closes-Bug: #1307878"})["hash_refs"] == ["1307878"]
    assert r["tracker_keys"] == ["PROJ-9"] and r["url_refs"] == ["45"]
    assert extract_cves({"m": "cve-2021-44228 twice CVE-2021-44228"}) == ["CVE-2021-44228"]
    assert extract_refs({"m": "CVE-2021-44228"}).get("tracker_keys") is None
    print("taxonomy_keywords selftest OK --", len(PATTERNS), "patterns")


if __name__ == "__main__":
    _selftest()
