#!/usr/bin/env python3
"""Strict, evidence-only enrichment for every record in the packaged corpus.

This intentionally does not use the repository's model runner: that runner
filters records, collapses commits, and imports a source-dataset prior.  The
task for this workspace instead requires one output object for every input
line, unchanged original fields, high-confidence quote-isolated labels only,
and no diff or prior-taxonomy inference.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, TextIO


FACETS = ("fault_type", "security")
CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
FLAGS = re.IGNORECASE | re.UNICODE


@dataclass(frozen=True)
class Rule:
    label: str
    pattern: re.Pattern[str]
    rationale: str
    rule_id: str


@dataclass(frozen=True)
class EvidenceSource:
    name: str
    view: str
    raw: str


@dataclass(frozen=True)
class Hit:
    label: str
    quote: str
    source: str
    rationale: str
    rule_id: str


def rx(label: str, pattern: str, rationale: str, rule_id: str) -> Rule:
    return Rule(label, re.compile(pattern, FLAGS), rationale, rule_id)


# These expressions deliberately require an explicit mechanism.  Broad cue
# words such as API, lock, callback, edge case, typo, and version never label a
# record on their own.
FAULT_RULES: tuple[Rule, ...] = (
    # concurrency_or_ordering (highest mechanism precedence)
    rx("concurrency_or_ordering", r"\brace[-\s]+conditions?\b",
       "The quote explicitly identifies a race condition.", "ft_concurrency_race"),
    rx("concurrency_or_ordering",
       r"\b(?:fix(?:es|ed|ing)?|avoid(?:s|ed|ing)?|prevent(?:s|ed|ing)?)\b[^\n.;]{0,70}\braces?\b|"
       r"\braces?\s+(?:between|during|in|when|situation|window|hangs?)\b|\bseveral\s+races\b|"
       r"\bcauses?\s+(?:a\s+)?race\b",
       "The quote explicitly identifies a race between operations.", "ft_concurrency_race_named"),
    rx("concurrency_or_ordering", r"\bdata race\b",
       "The quote explicitly identifies a data race.", "ft_concurrency_data_race"),
    rx("concurrency_or_ordering", r"\bdeadlock(?:s|ed|ing)?\b",
       "The quote explicitly identifies deadlock behavior.", "ft_concurrency_deadlock"),
    rx("concurrency_or_ordering",
       r"\b(?:missing|incorrect|wrong|inconsistent)\s+(?:mutex|lock(?:ing)?|synchroni[sz]ation)\b",
       "The quote explicitly identifies incorrect synchronization.", "ft_concurrency_sync"),
    rx("concurrency_or_ordering",
       r"\b(?:lock|mutex)\s+(?:acquisition\s+)?order(?:ing)?\s+(?:is\s+)?(?:wrong|incorrect|inconsistent)\b|"
       r"\b(?:wrong|incorrect|inconsistent)\s+(?:lock|mutex)\s+(?:acquisition\s+)?order(?:ing)?\b",
       "The quote explicitly identifies incorrect lock ordering.", "ft_concurrency_lock_order"),
    rx("concurrency_or_ordering",
       r"\bnot\s+thread[- ]?safe\b|\bthread[- ]?safety\s+(?:bug|issue|violation|problem)\b|"
       r"\b(?:fix(?:es|ed|ing)?|make|makes|made)\b[^\n.;]{0,60}\bthread[- ]?safe(?:ty)?\b",
       "The quote explicitly identifies a thread-safety fault.", "ft_concurrency_threadsafe"),
    rx("concurrency_or_ordering", r"\bnon[- ]atomic\b|\batomicity\s+(?:bug|issue|violation|problem)\b",
       "The quote explicitly identifies an atomicity fault.", "ft_concurrency_atomic"),
    rx("concurrency_or_ordering",
       r"\b(?:lock|mutex)\s+(?:is|was)?\s*not\s+released\b|"
       r"\b(?:fails?\s+to|failed\s+to|does\s+not|doesn't)\s+release\s+(?:the\s+)?(?:lock|mutex)\b",
       "The quote explicitly identifies a lock-release fault.", "ft_concurrency_lock_release"),
    rx("concurrency_or_ordering",
       r"\b(?:synchroni[sz]ation|concurrency|concurrent ordering|asynchronous ordering)\s+"
       r"(?:bugs?|bugfix|errors?|issues?|faults?|problems?)\b|\bconcurrency[- ]bugfix\b|"
       r"\bconcurrent\s+access\s+(?:issues?|problems?|bugs?|faults?)\b",
       "The quote explicitly identifies a synchronization or ordering fault.", "ft_concurrency_named"),
    rx("concurrency_or_ordering",
       r"\b(?:locking|file[- ]locking)\s+(?:bugs?|issues?|faults?|problems?|regressions?)\b|"
       r"\b(?:fix(?:es|ed|ing)?)\s+locking\s+in\b|"
       r"\b(?:there\s+)?(?:was|is)n't\s+any\s+(?:file[- ]?)?locking\b|"
       r"\ba\s+lock\s+is\s+needed\s+to\s+protect\b",
       "The quote explicitly identifies missing or faulty locking.", "ft_concurrency_locking_named"),

    # interface_or_contract
    rx("interface_or_contract",
       r"\b(?:wrong|incorrect)\s+(?:[\w.-]+\s+){0,3}(?:argument|parameter)\b",
       "The quote explicitly identifies a wrong argument or parameter.", "ft_interface_wrong_arg"),
    rx("interface_or_contract", r"\bmissing\s+(?:required\s+)?(?:argument|parameter)\b",
       "The quote explicitly identifies a missing argument or parameter.", "ft_interface_missing_arg"),
    rx("interface_or_contract",
       r"\b(?:argument|parameter)\s+(?:order|type|count)\s+(?:is|was|are|were)?\s*"
       r"(?:wrong|incorrect|invalid|mismatched)\b|"
       r"\b(?:wrong|incorrect|invalid|mismatched)\s+(?:argument|parameter)\s+(?:order|type|count)\b",
       "The quote explicitly identifies an argument-contract mismatch.", "ft_interface_arg_contract"),
    rx("interface_or_contract",
       r"\b(?:pass|passes|passed|passing|forward|forwards|forwarded|supply|supplies|supplied)\s+"
       r"(?:the\s+)?(?:wrong|incorrect)\s+(?:[\w.-]+\s+){0,4}(?:argument|parameter|value)\b",
       "The quote explicitly identifies incorrect data passed across a boundary.", "ft_interface_pass"),
    rx("interface_or_contract", r"\b(?:wrong|incorrect)\s+(?:API|function|method)\s+call\b|\bcalls?\s+the\s+wrong\s+(?:API|function|method)\b",
       "The quote explicitly identifies a wrong call across an interface.", "ft_interface_call"),
    rx("interface_or_contract",
       r"\b(?:API|function|method)\s+return\s+(?:value|type|code)\s+(?:is|was)?\s*misused\b|"
       r"\bmisus(?:e|es|ed|ing)\s+(?:the\s+)?(?:API|function|method)\s+return\s+(?:value|code)\b",
       "The quote explicitly identifies misuse of a returned value.", "ft_interface_return_misuse"),
    rx("interface_or_contract",
       r"\b(?:schema|protocol|file[- ]format|serialization|encoding)\s+"
       r"(?:mismatch|incompatibility|violation|is\s+(?:wrong|incorrect|incompatible))\b|"
       r"\b(?:mismatched|incompatible|wrong|incorrect)\s+(?:schema|protocol|file[- ]format)\b|"
       r"\b(?:function|method|API)\s+signature\s+(?:mismatch|is\s+(?:wrong|incorrect|incompatible))\b|"
       r"\b(?:wrong|incorrect|incompatible)\s+(?:function|method|API)\s+signature\b",
       "The quote explicitly identifies a boundary contract mismatch.", "ft_interface_mismatch"),
    rx("interface_or_contract", r"\bcontract\s+(?:breach|violation|mismatch)\b|\bviolat(?:e|es|ed|ing)\s+(?:the\s+)?(?:API|protocol|contract)\b",
       "The quote explicitly identifies a contract violation.", "ft_interface_contract"),
    rx("interface_or_contract",
       r"\b(?:wrong|incorrect)\s+(?:byte order|endianness|endian(?:ness)?|serialization|encoding)\b|"
       r"\b(?:seriali[sz]|encod|decod)(?:e|es|ed|ing)\s+[^\n.;]{0,80}\s+incorrectly\b|"
       r"\bincorrectly\s+(?:seriali[sz]|encod|decod)(?:e|es|ed|ing)\b",
       "The quote explicitly identifies incorrect boundary encoding.", "ft_interface_encoding"),
    rx("interface_or_contract",
       r"\b(?:should|must)\s+not\s+be\s+included\s+[^\n.;]{0,80}\bpassed\s+to\b",
       "The quote explicitly identifies incorrect data passed to a function.", "ft_interface_passed_contract"),
    rx("interface_or_contract",
       r"\breturn\s+type\s+of\s+[^\n;]{1,80}?\s+changed\b|\b(?:API|function|method)\s+return\s+type\s+changed\b",
       "The quote explicitly identifies a changed return contract.", "ft_interface_return_changed"),
    rx("interface_or_contract",
       r"\b(?:the\s+)?method\s+(?:is|was)\s+reading\s+(?:the\s+)?[^\n.;]{1,70}\s+attribute\s+instead\s+of\s+"
       r"(?:the\s+)?[^\n.;]{1,70}\s+attribute\b",
       "The quote explicitly identifies the wrong field read across a format boundary.", "ft_interface_attribute"),
    rx("interface_or_contract",
       r"\b(?:protocol|response|request|serialized|encoded)\b[^\n.;]{0,80}\b(?:keys?|values?|fields?)\b[^\n.;]{0,50}\bwrong\s+order\b|"
       r"\bwrong\s+order\s+(?:of|for)\s+(?:the\s+)?(?:keys?|values?|fields?)\b[^\n.;]{0,80}\b(?:protocol|response|request|serialization|encoding)\b",
       "The quote explicitly identifies boundary fields in the wrong order.", "ft_interface_field_order"),
    rx("interface_or_contract",
       r"\b(?:request|response|payload|object|data|command|body)\b[^\n.;]{0,70}\b"
       r"(?:was|is|were|are)?\s*(?:not|never)\s+(?:JSON[- ]?)?(?:encod(?:e|ed)|seriali[sz](?:e|ed))\b|"
       r"\b(?:wasn't|was\s+not|isn't|is\s+not|weren't|were\s+not)\s+(?:JSON[- ]?)?encod(?:e|ed|ing)\s+"
       r"(?:the\s+)?(?:request|response|payload|object|data|command|body)\b[^.;]{0,45}\b(?:to|as)\s+JSON\b|"
       r"\b(?:seriali[sz]ation|encoding)\b[^\n.;]{0,70}\b(?:does\s+not|doesn't|did\s+not|didn't|fails?\s+to)\s+"
       r"(?:handle\s+)?(?:escaping|preserving|encoding|decoding)\b",
       "The quote explicitly identifies omitted boundary encoding or serialization.", "ft_interface_missing_encoding"),
    rx("interface_or_contract",
       r"\b(?:incorrectly|incorectly|wrongly)\s+(?:seriali[sz](?:e|ed|ing)?|encod(?:e|ed|ing)?)\b|"
       r"\b(?:struct|object|record|data)\b[^.;]{0,80}\b(?:incorrectly|incorectly|wrongly)\s+(?:being\s+)?dumped\s+to\s+disk\b[^.;]{0,80}\b(?:endian|padding|format)\w*\b|"
       r"\b(?:incorrect|improper|broken)\s+seriali[sz]ation\b|\bserialization\s+bug\b",
       "The quote explicitly identifies incorrect boundary serialization.", "ft_interface_serialization"),
    rx("interface_or_contract",
       r"\b(?:loss|lost|dropp(?:ed|ing)|truncat(?:e|es|ed|ing|ion))\b[^\n.;]{0,70}\b(?:encoding|encoded|serialization|serialized|byte)\b|"
       r"\b(?:encoding|encoded|serialization|serialized)\b[^\n.;]{0,70}\b(?:loss|lost|dropp(?:ed|ing)|truncat(?:e|es|ed|ing|ion))\b",
       "The quote explicitly identifies data lost during boundary encoding.", "ft_interface_encoding_loss"),
    rx("interface_or_contract",
       r"\b(?:argument|parameter)\s+order\s+bug\b|"
       r"\b(?:called|calling|calls)\b[^.;]{0,70}\bwith\b[^.;]{0,70}\b(?:state|argument|parameter|value)\b[^.;]{0,40}\b(?:it|which)\s+(?:does\s+not|doesn't|cannot|can't)\s+handle\b|"
       r"\b(?:needed|needs|required)\s+to\s+pass\s+(?:along\s+)?(?:the\s+)?[^\n.;]{0,50}\b(?:argument|parameter)\b",
       "The quote explicitly identifies an incorrect or omitted call argument.", "ft_interface_call_argument"),
    rx("interface_or_contract",
       r"\b(?:encoding|charset)\b[^\n.;]{0,45}\b(?:was|is)\s+(?:not\s+used|ignored)\s+when\s+(?:writing|reading|serializing|encoding)\b|"
       r"\bignores?\s+(?:the\s+)?(?:encoding|charset)\b[^\n.;]{0,45}\b(?:writing|reading|writer|reader)\b",
       "The quote explicitly identifies an ignored encoding contract.", "ft_interface_ignored_encoding"),
    rx("interface_or_contract",
       r"\bdoes\s+not\s+(?:properly\s+)?resolve\s+[^\n.;]{0,60}\bexpressions?\b|"
       r"\b(?:documented|JavaDoc|API)\b[^\n.;]{0,80}\bshould\s+support\b[^\n.;]{0,80}\b(?:implementation|method)\b[^\n.;]{0,80}\bdoes\s+not\b",
       "The quote explicitly identifies failure to honor an interface contract.", "ft_interface_resolution"),
    rx("interface_or_contract",
       r"\bapplied\s+lower\(\)\s+to\s+(?:the\s+)?header(?:'s)?\s+value,?\s+but\s+[^.;]{1,70}\s+didn't\b|"
       r"\b(?:HTTP|protocol)\b[^\n.;]{0,60}\b(?:header|field)\b[^\n.;]{0,70}\b(?:normalized|lowercased)\b[^\n.;]{0,70}\b(?:one|another|reader|writer)\b[^\n.;]{0,70}\bnot\b",
       "The quote explicitly identifies inconsistent protocol-field interpretation.", "ft_interface_protocol_normalization"),
    rx("interface_or_contract",
       r"\bwhat\s+the\b[^.;]{0,100}\bneeds?\s+is\b[^.;]{0,80}\bbut\s+actually\s+gets?\b|"
       r"\b(?:method|function|interface)\b[^.;]{0,100}\bneeds?\b[^.;]{0,70}\bbut\b[^.;]{0,50}\bgets?\b",
       "The quote explicitly identifies the wrong value supplied to an interface.", "ft_interface_needs_gets"),
    rx("interface_or_contract",
       r"\bpasses?\s+(?:them|it|the\s+[\w.-]+)\s+to\s+[\w.:-]+\s+which\s+accepts?\s+[\w.:-]+"
       r"[^\n.;]{0,70}\bleading\s+to\s+(?:undefined|incorrect|wrong)(?:\s+behavio[u]?r|\s+results?|\s+output)?\b|"
       r"\bincorrectly\s+sending\s+authentication\s+tokens?\s+to\s+[^\n.;]{1,70}\s+as\s+headers?\b",
       "The quote explicitly identifies incompatible or incorrect data crossing a component boundary.", "ft_interface_boundary_data"),

    # checking_or_validation
    rx("checking_or_validation",
       r"\bmissing\s+(?:a\s+)?(?:(?:null|nil|none|bounds?|range|length|size|input|state|permission|return[- ]value|error)\s+)?"
       r"(?:check|validation|predicate)\b",
       "The quote explicitly identifies a missing check or validation.", "ft_check_missing"),
    rx("checking_or_validation",
       r"\b(?:check|validation|guard|predicate|condition)\s+(?:is|was|are|were)\s+"
       r"(?:missing|incorrect|wrong|inverted|broken)\b|"
       r"\b(?:incorrect|wrong|inverted|broken|faulty)\s+(?:bounds?\s+|range\s+|length\s+|size\s+|input\s+|state\s+)?"
       r"(?:check|validation|guard|predicate|condition)\b",
       "The quote explicitly identifies an incorrect check or predicate.", "ft_check_incorrect"),
    rx("checking_or_validation",
       r"\b(?:does\s+not|doesn't|did\s+not|didn't|fails?\s+to|failed\s+to|never)\s+"
       r"(?:check|validate|verify)\b[^\n.;]{0,100}",
       "The quote explicitly states that required checking was not performed.", "ft_check_not_checked"),
    rx("checking_or_validation",
       r"\b(?:does\s+not|doesn't|did\s+not|didn't|fails?\s+to|failed\s+to|never)\s+handle\s+"
       r"(?:an?\s+|the\s+)?(?:error|exception|failure|out[- ]of[- ]memory|invalid\s+[^\s.;]+|null|nil|none)\b[^\n.;]{0,70}",
       "The quote explicitly states that an error condition was not handled.", "ft_check_not_handled"),
    rx("checking_or_validation",
       r"\b(?:error|exception|return\s+value|return\s+code)\s+(?:is|was|are|were)?\s*"
       r"(?:not|never)\s+(?:checked|handled)\b",
       "The quote explicitly identifies an unchecked or unhandled result.", "ft_check_result"),
    rx("checking_or_validation", r"\b(?:ignored|unchecked)\s+(?:error|exception|return\s+value|return\s+code)\b",
       "The quote explicitly identifies an ignored error or return value.", "ft_check_ignored"),
    rx("checking_or_validation", r"\b(?:incorrect|broken|missing)\s+(?:error|exception)\s+handling\b",
       "The quote explicitly identifies missing or incorrect error handling.", "ft_check_unhandled"),
    rx("checking_or_validation",
       r"\bunhandled\s+(?:errors?|exceptions?|failures?)\b|"
       r"\b(?:error|exception)\s+handling\b[^\n;]{0,70}\b(?:too\s+(?:narrow|broad)|incorrect|wrong|broken)\b|"
       r"\b(?:is|was|are|were)\s+not\s+(?:properly\s+)?handling\s+(?:the\s+)?(?:error|exception|failure)\b",
       "The quote explicitly identifies an unhandled or mishandled error.", "ft_check_handling_named"),
    rx("checking_or_validation",
       r"\b(?:bounds?|range|length|size|null)\s+check(?:ing)?\s+(?:bugs?|issues?|faults?|problems?)\b|"
       r"\b(?:array|buffer|sequence|list)\b[^\n.;]{0,100}\baccess(?:ed|ing)?\s+out\s+of\s+bounds\s+before\s+(?:the\s+)?bounds?\s+check\b|"
       r"\baccess(?:ed|ing)?\s+(?:the\s+)?(?:array|buffer|sequence|list)\s+out\s+of\s+bounds\s+before\s+(?:the\s+)?bounds?\s+check\b|"
       r"\bdoesn't\s+have\s+(?:a\s+)?null\s+check\b",
       "The quote explicitly identifies a missing or faulty safety check.", "ft_check_bounds_named"),
    rx("checking_or_validation",
       r"\b(?:(?:is|was|are|were)\s+not|isn['’]?t|wasn['’]?t|aren['’]?t|weren['’]?t)\s+"
       r"(?:properly\s+)?checking\s+(?:the\s+)?(?:result|return\s+(?:status|value|code)|error\s+code)\b",
       "The quote explicitly identifies an unchecked operation result.", "ft_check_result_action"),
    rx("checking_or_validation",
       r"\brestricted\b[^.;]{0,90}\btoo\s+much\b[^.;]{0,140}\bshould\s+be\s+restricted\s+only\s+when\b",
       "The quote explicitly states that a restriction was applied under the wrong condition.", "ft_check_overrestriction"),
    rx("checking_or_validation",
       r"\b(?:failure|error|exception)\b[^\n.;]{0,70}\bmust\s+be\s+treated\s+as\s+(?:a\s+)?fatal\s+exception\b",
       "The quote explicitly identifies the required error-handling decision.", "ft_check_fatal"),
    rx("checking_or_validation",
       r"\b(?:exception|error)\b[^\n.;]{0,170}\b(?:is|are|was|were|we\s+are)\s+not\s+handling\s+it\s+properly\b|"
       r"\bupper\s+bound\s+check(?:ing)?\b[^.;]{0,140}\buses?\b[^.;]{0,80}\binstead\s+of\b",
       "The quote explicitly identifies an incorrect check or error-handling decision.", "ft_check_decision_detail"),
    rx("checking_or_validation", r"\b(?:out[- ]of[- ]range|invalid)\s+[^\n.;]{0,50}\s+(?:is|was)\s+not\s+(?:rejected|validated|checked)\b",
       "The quote explicitly identifies missing validation of invalid input.", "ft_check_invalid"),
    rx("checking_or_validation",
       r"\b(?:D?CHECK|assert(?:ion)?)\b[^\n.;]{0,80}\b(?:has|had|will\s+have|would\s+have|won't\s+have|does\s+not\s+have)?\s*"
       r"(?:no\s+effect|not\s+active|disabled)\s+in\s+(?:a\s+)?release\s+(?:mode|build)\b|"
       r"\b(?:D?CHECK|assert(?:ion)?)\b[^\n.;]{0,80}\bwon't\s+effect\s+in\s+release\s+mode\b",
       "The quote explicitly identifies a check absent from release execution.", "ft_check_release_assert"),

    # state_or_resource_management
    rx("state_or_resource_management", r"\buninitiali[sz]ed\b|\b(?:not|never)\s+(?:properly\s+)?initiali[sz]ed\b",
       "The quote explicitly identifies uninitialized state.", "ft_state_uninitialized"),
    rx("state_or_resource_management", r"\bmissing\s+(?:initiali[sz]ation|reset|resource cleanup)\b",
       "The quote explicitly identifies missing initialization or reset.", "ft_state_missing_init"),
    rx("state_or_resource_management", r"\bmissing\s+(?:[\w.-]+\s+){1,3}initiali[sz]ation\b|\bincorrect\s+initiali[sz]ation\b",
       "The quote explicitly identifies missing or incorrect initialization.", "ft_state_named_init"),
    rx("state_or_resource_management",
       r"\b(?:memory|resource|file[- ]descriptor|fd|handle|socket|connection|subscription|process)\s+leak(?:s|ed|ing)?\b|"
       r"\bmem(?:ory)?[- ]?leak(?:s|ed|ing)?\b|"
       r"\bleak(?:s|ed|ing)?\s+(?:memory|resources?|file[- ]descriptors?|fds?|handles?|sockets?|connections?|subscriptions?|processes?)\b|"
       r"\bleaking\s+[\"']?dangling[\"']?\s+processes?\b",
       "The quote explicitly identifies a resource leak.", "ft_state_leak"),
    rx("state_or_resource_management", r"\buse[- ]after[- ]free\b|\bdouble[- ]free\b|\bdangling\s+(?:pointer|reference)\b",
       "The quote explicitly identifies an invalid resource lifetime.", "ft_state_lifetime"),
    rx("state_or_resource_management",
       r"\b(?:resource|buffer|file|file[- ]descriptor|fd|socket|connection|handle|subscription|process|allocation)\s+"
       r"(?:is|was|are|were)?\s*(?:not|never)\s+(?:freed|released|closed|disposed|cancelled|canceled|deallocated)\b",
       "The quote explicitly identifies a resource that was not released.", "ft_state_not_released"),
    rx("state_or_resource_management",
       r"\b(?:does\s+not|doesn't|did\s+not|didn't|fails?\s+to|failed\s+to|never)\s+"
       r"(?:free|release|close|dispose|cancel|deallocate)\s+(?:the\s+)?"
       r"(?:resource|buffer|file|socket|connection|handle|subscription|process|allocation|upstream)\b",
       "The quote explicitly identifies failure to release a resource.", "ft_state_release_action"),
    rx("state_or_resource_management",
       r"\b(?:does\s+not|doesn't|do\s+not|don't|did\s+not|didn't|fails?\s+to|failed\s+to|never)\s+cancel\s+"
       r"(?:it|them|the\s+upstream|the\s+subscription|upstream|subscriptions?)\b[^\n.;]{0,100}",
       "The quote explicitly identifies a subscription or upstream resource not cancelled.", "ft_state_cancel"),
    rx("state_or_resource_management",
       r"\bcancellables?\b[^\n.;]{0,100}\b(?:is|are|was|were)?\s*never\s+(?:called|invoked)\b",
       "The quote explicitly identifies cleanup callbacks that are never invoked.", "ft_state_cancellable"),
    rx("state_or_resource_management",
       r"\b(?:wrong|incorrect|stale)\s+(?:internal\s+)?(?:state|flag|field|default|constant|counter|cached?\s+value|variable)\b",
       "The quote explicitly identifies incorrect program state.", "ft_state_wrong_state"),
    rx("state_or_resource_management",
       r"\b(?:state|flag|field|counter|reference)\s+(?:is|was|are|were)\s+"
       r"(?:not|incorrectly|wrongly)\s+(?:updated|reset|cleared|set|assigned|stored)\b",
       "The quote explicitly identifies an incorrect state update.", "ft_state_update"),
    rx("state_or_resource_management",
       r"\b(?:incorrectly|wrongly)\s+(?:updates?|resets?|clears?|sets?|assigns?|initiali[sz]es?|stores?)\s+"
       r"(?:the\s+)?(?:state|flag|field|counter|value|reference)\b",
       "The quote explicitly identifies an incorrect state update.", "ft_state_action"),
    rx("state_or_resource_management",
       r"\b(?:lack|absence)\s+of\s+(?:a\s+)?reset\b|"
       r"\bwithout\s+(?:this|the)\s+reset\b[^.;]{0,170}\bassumed\s+(?:the\s+)?existing\s+value\b|"
       r"\busing\s+(?:a\s+|the\s+)?(?:wrong|incorrect)\s+value\s+for\s+[^\n.;]{1,70}",
       "The quote explicitly identifies missing reset or an assigned wrong value.", "ft_state_reset_value"),
    rx("state_or_resource_management",
       r"\b(?:source|publisher|upstream)\b[^\n.;]{0,70}\b(?:not|never)\s+(?:been\s+)?unsubscribed\b|"
       r"\b(?:does\s+not|doesn't|did\s+not|didn't|fails?\s+to)\s+(?:unsubscribe|dispose)\s+(?:the\s+)?(?:source|publisher|upstream)\b",
       "The quote explicitly identifies an unreleased upstream resource.", "ft_state_unsubscribe"),
    rx("state_or_resource_management", r"\bobject\s+(?:ownership|lifetime)\s+(?:bug|fault|issue|problem|is\s+incorrect)\b",
       "The quote explicitly identifies incorrect object ownership or lifetime.", "ft_state_ownership"),
    rx("state_or_resource_management",
       r"\bmasked\s+value\s+replaces\s+the\s+password\s+in\s+the\s+original\s+command\b",
       "The quote explicitly identifies unintended modification of the original command state.", "ft_state_original_mutation"),

    # structure_or_capability
    rx("structure_or_capability",
       r"\bmissing\s+required\s+(?:functionality|capability|support|method|relationship|association|invariant)\b",
       "The quote explicitly identifies a missing required capability or structure.", "ft_structure_missing_required"),
    rx("structure_or_capability",
       r"\brequired\s+(?:functionality|capability|support|case|method|relationship|association|invariant)\s+"
       r"(?:is|was)\s+(?:missing|unsupported|not\s+implemented)\b",
       "The quote explicitly identifies an unsupported required capability.", "ft_structure_required_absent"),
    rx("structure_or_capability",
       r"\b(?:fails?\s+to|does\s+not|doesn't)\s+implement\s+(?:the\s+)?required\s+"
       r"(?:functionality|capability|method|interface|invariant)\b",
       "The quote explicitly identifies missing required responsibility.", "ft_structure_required_impl"),
    rx("structure_or_capability",
       r"\b(?:missing|incorrect|broken)\s+(?:structural\s+)?(?:relationship|association|invariant)\b",
       "The quote explicitly identifies an incorrect structural relationship.", "ft_structure_relation"),
    rx("structure_or_capability",
       r"\b(?:required\s+)?(?:method|function|operation)\b[^\n.;]{0,70}\b(?:is|was|are|were)\s+not\s+implemented\b|"
       r"\b(?:method|function|operation)\s+not\s+implemented\b|\b__\w+__\s+was\s+not\s+implemented\b",
       "The quote explicitly identifies an unimplemented function or method.", "ft_structure_method_absent"),
    rx("structure_or_capability",
       r"\bdid\s+not\s+add\s+support\s+for\b[\s\S]{0,180}\bthis\s+is\s+required\s+to\s+support\b",
       "The quote explicitly identifies omitted required support.", "ft_structure_required_support"),

    # algorithm_or_logic (fallback mechanism)
    rx("algorithm_or_logic", r"\boff[- ]by[- ]one\b",
       "The quote explicitly identifies off-by-one logic.", "ft_logic_off_by_one"),
    rx("algorithm_or_logic", r"\b(?:logic|algorithm)\s+(?:error|bug|fault|flaw)\b|\b(?:logic|algorithm)\s+is\s+(?:wrong|incorrect|broken)\b",
       "The quote explicitly identifies incorrect logic or algorithm.", "ft_logic_named"),
    rx("algorithm_or_logic",
       r"\b(?:wrong|incorrect)\s+(?:algorithm|formula|calculation|computation|arithmetic|state\s+transition|control\s+flow|"
       r"loop\s+(?:condition|bound|termination)|parsing\s+logic|sorting\s+logic)\b",
       "The quote explicitly identifies an incorrect computation or control flow.", "ft_logic_wrong"),
    rx("algorithm_or_logic",
       r"\b(?:algorithm|formula|calculation|computation|state\s+transition|control\s+flow|loop\s+(?:condition|bound|termination))\s+"
       r"(?:is|was)\s+(?:wrong|incorrect|broken)\b",
       "The quote explicitly identifies an incorrect computation or control flow.", "ft_logic_reverse"),
    rx("algorithm_or_logic", r"\bmiscalculat(?:e|es|ed|ing|ion)\b|\bmis-?comput(?:e|es|ed|ing|ation)\b",
       "The quote explicitly identifies a miscalculation.", "ft_logic_miscalculation"),
    rx("algorithm_or_logic", r"\brounding\s+error\b|\bprecision\s+loss\b",
       "The quote explicitly identifies a numerical computation fault.", "ft_logic_numeric"),
    rx("algorithm_or_logic", r"\binfinite\s+loop\b|\bloop\s+(?:skips?|misses?)\s+[^\n.;]{1,80}",
       "The quote explicitly identifies incorrect loop behavior.", "ft_logic_loop"),
    rx("algorithm_or_logic",
       r"\b(?:incorrectly|wrongly)\s+(?:calculat(?:e|es|ed|ing)|comput(?:e|es|ed|ing)|pars(?:e|es|ed|ing)|sort(?:s|ed|ing)|transform(?:s|ed|ing))\b",
       "The quote explicitly identifies incorrect local processing.", "ft_logic_processing"),
    rx("algorithm_or_logic", r"\bincorrect\s+parsing\s+of\b",
       "The quote explicitly identifies an incorrect parsing operation.", "ft_logic_incorrect_parsing"),
)


NONFAULT_TITLE_RULES: tuple[Rule, ...] = (
    rx("not_a_fault", r"^Squashed\s+['\"]deps/[^'\"]+['\"]\s+changes\b",
       "The commit explicitly vendors dependency changes.", "ft_nonfault_vendor"),
    rx("not_a_fault", r"^Revert\b",
       "The commit explicitly reverts an earlier change.", "ft_nonfault_revert"),
    rx("not_a_fault", r"^\[UT\](?:\[[^\]]+\])*|^UT(?:\s*[:(]|\b)",
       "The commit explicitly describes unit-test work.", "ft_nonfault_ut"),
    rx("not_a_fault", r"^(?:\[[^\]]+\]\s*)?(?:docs?|documentation)(?:\s*[:(]|\b)",
       "The commit explicitly describes documentation-only work.", "ft_nonfault_docs_prefix"),
    rx("not_a_fault", r"^(?:\[[^\]]+\]\s*)?(?:test|tests|testing|tst)(?:\s*[:(]|\b)",
       "The commit explicitly describes test work.", "ft_nonfault_test_prefix"),
    rx("not_a_fault", r"^(?:\[[^\]]+\]\s*)?(?:refactor|refactoring)(?:\s*[:(]|\b)",
       "The commit explicitly describes refactoring.", "ft_nonfault_refactor_prefix"),
    rx("not_a_fault", r"^(?:\[[^\]]+\]\s*)?(?:chore|style|lint)(?:\s*[:(]|\b)",
       "The commit explicitly describes cleanup or style work.", "ft_nonfault_chore_prefix"),
    rx("not_a_fault", r"^(?:\[[^\]]+\]\s*)?(?:build|ci|packaging)\s*:",
       "The commit explicitly describes build, CI, packaging, or release work.", "ft_nonfault_build_prefix"),
    rx("not_a_fault", r"^(?:\[[^\]]+\]\s*)?(?:enh|feat|feature)(?:\s*[:(]|\b)",
       "The commit explicitly describes an enhancement or feature.", "ft_nonfault_feature_prefix"),
    rx("not_a_fault", r"\b(?:add|adds|added|adding|implement|implements|implemented|implementing)\s+(?:new\s+)?support\s+for\b",
       "The commit explicitly adds support for a capability.", "ft_nonfault_add_support"),
    rx("not_a_fault", r"^(?:add|adds|added|adding)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:feature|option|command|API|capability)\b",
       "The commit explicitly adds a feature or capability.", "ft_nonfault_add_feature"),
    rx("not_a_fault", r"^(?:add|adds|added|adding)\s+(?:a\s+|an\s+|the\s+)?[^\n]{0,70}\b(?:verification|detector|warning)\b",
       "The commit explicitly adds a diagnostic capability.", "ft_nonfault_add_diagnostic"),
    rx("not_a_fault", r"^(?:implement|implements|implemented|implementing)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:feature|command|capability)\b",
       "The commit explicitly implements a feature or capability.", "ft_nonfault_implement"),
    rx("not_a_fault", r"^(?:refactor|restructure)\b",
       "The commit explicitly describes restructuring or cleanup.", "ft_nonfault_refactor"),
    rx("not_a_fault", r"^(?:rename|renames|renamed|renaming)\b",
       "The commit explicitly describes renaming.", "ft_nonfault_rename"),
    rx("not_a_fault", r"^(?:update|updates|updated|updating)\s+(?:the\s+)?(?:docs?|documentation|README|comments?|changelog|examples?)\b",
       "The commit explicitly updates documentation or examples.", "ft_nonfault_update_docs"),
    rx("not_a_fault",
       r"^(?:fix|fixes|fixed|correct|corrects|corrected)\b[^\n]{0,100}\b(?:docstring|documentation|README|comment)\b",
       "The commit explicitly corrects documentation or comments.", "ft_nonfault_fix_docs"),
    rx("not_a_fault", r"^(?:add|adds|added|adding|update|updates|updated|updating|improve|improves|improved|improving|fix|fixes|fixed)\s+"
       r"(?:the\s+)?(?:unit\s+|integration\s+|regression\s+)?tests?\b",
       "The commit explicitly changes tests.", "ft_nonfault_tests"),
    rx("not_a_fault", r"^(?:bump|bumps|bumped|update|updates|updated|upgrade|upgrades|upgraded)\s+"
       r"(?:the\s+)?(?:dependency|dependencies|package|packages|version)\b",
       "The commit explicitly changes dependencies or packaging.", "ft_nonfault_dependencies"),
    rx("not_a_fault", r"^(?:remove|removes|removed|removing|deprecate|deprecates|deprecated|deprecating)\s+"
       r"(?:obsolete|deprecated|unused|unneeded|dead|legacy)\b",
       "The commit explicitly removes or deprecates working functionality.", "ft_nonfault_remove"),
    rx("not_a_fault", r"^(?:fix|fixes|fixed)\s+(?:code\s+style|code\s+formatting|source\s+formatting|lint(?:ing)?|checkstyle|compiler\s+warnings?|static[- ]analysis\s+warnings?)\b",
       "The commit explicitly addresses style or warning-only work.", "ft_nonfault_warning"),
)


NONFAULT_ANYWHERE_RULES: tuple[Rule, ...] = (
    rx("not_a_fault", r"\bwithout\s+(?:any\s+)?chang(?:e|es|ing)\s+(?:the\s+)?behaviou?r\b|\bno\s+behaviou?r(?:al)?\s+change\b",
       "The quote explicitly states behavior is unchanged.", "ft_nonfault_no_behavior"),
    rx("not_a_fault", r"\b(?:documentation|comments?|tests?|build|CI)\s+only\b|\b(?:documentation|test|build)[- ]only\b",
       "The quote explicitly states the change is non-runtime-only work.", "ft_nonfault_only"),
    rx("not_a_fault",
       r"\b(?:method|function|class)\s+is\s+not\s+useful\b|\bshouldn't\s+break\b[^\n.;]{0,45}\bduring\s+runtime\b|"
       r"\bno\s+runtime\s+(?:impact|change|breakage)\b",
       "The quote explicitly states the removed element is unnecessary or has no runtime impact.", "ft_nonfault_no_runtime"),
)


SECURITY_POSITIVE_RULES: tuple[Rule, ...] = (
    rx("security_relevant", r"\bCVE-\d{4}-\d{4,7}\b|\bCWE-\d{1,5}\b|\bGHSA-[0-9a-z-]{8,}\b",
       "The quote explicitly provides a security identifier.", "sec_identifier"),
    rx("security_relevant",
       r"\bsecurity[ \t]+advisory\b|\bsecurity[ \t]+(?:issues?|bugs?|faults?|fix(?:es)?|vulnerabilit(?:y|ies)|impact|reasons?|"
       r"announcements?|threats?|properties)\b|\bsecure\s+issue\b",
       "The quote explicitly reports security relevance.", "sec_named"),
    rx("security_relevant", r"\bFix\s+PAM\s+auth\s+CVE\b",
       "The quote explicitly reports that the change fixes a CVE.", "sec_named_cve"),
    rx("security_relevant",
       r"\[(?:type[: -]?)?security\]|\btype[-:]\s*security\b|(?:^|[,;]\s*)security(?:$|\s*[,;])",
       "The quote explicitly tags the record as security-related.", "sec_tag"),
    rx("security_relevant", r"\bvulnerab(?:le|ility|ilities)\b",
       "The quote explicitly reports a vulnerability.", "sec_vulnerability"),
    rx("security_relevant", r"\bexploitable\b|\b(?:security|vulnerability|attacker|attack|malicious|remote)\b[^\n.;]{0,70}\bexploit(?:ed|s|ation)?\b|"
       r"\battacker[- ]controlled\b|\bmalicious\s+(?:user|actor|client|input|request|file|payload)\b|"
       r"\ballow(?:s|ed|ing)?\s+an\s+attacker\s+to\b|\ban\s+attacker\s+(?:can|could)\b",
       "The quote explicitly reports exploit or attacker relevance.", "sec_exploit"),
    rx("security_relevant", r"\b(?:authentication|authorization|auth|permission|access[- ]control)\s+bypass\b|\bbypass(?:es|ed|ing)?\s+(?:authentication|authorization|access[- ]control)\b",
       "The quote explicitly reports an authentication or authorization bypass.", "sec_bypass"),
    rx("security_relevant",
       r"\bprivilege\s+escalation\s+(?:vulnerability|attack|exploit|flaw|issue)\b|\binformation\s+disclosure\b|"
       r"\bunauthori[sz]ed\s+(?:access|modification|read|write|disclosure)\b",
       "The quote explicitly reports a security-property violation.", "sec_property"),
    rx("security_relevant", r"\b(?:SQL|command|code|shell|script|template|CRLF|argument)\s+injection\b|\bpath\s+traversal\b|\bdirectory\s+traversal\b|"
       r"\b(?:fix|prevent|patch|address|bypass|vulnerability|attack)\w*\b[^\n.;]{0,50}\b(?:XSS|CSRF|SSRF|RCE)\b|"
       r"\b(?:XSS|CSRF|SSRF|RCE)\b[^\n.;]{0,50}\b(?:vulnerability|attack|bypass|issue|flaw)\b",
       "The quote explicitly reports an injection or traversal vulnerability.", "sec_injection"),
    rx("security_relevant",
       r"\b(?:attacker[- ]controlled|malicious)\s+denial\s+of\s+service\b|"
       r"\b(?:potential\s+)?denial[- ]of[- ]service\s+(?:attack|attack\s+point|vulnerability|vector)\b|"
       r"\bDOS\s+(?:attack|vulnerability|vector)\b",
       "The quote explicitly reports security-relevant denial of service.", "sec_dos"),
    rx("security_relevant",
       r"\bhard[- ]coded\s+(?:password|secret|credential|private\s+key)\b|"
       r"\binsecure\s+(?:default|deseriali[sz]ation|randomness|credential|permission|redirect|password\s+hasher|"
       r"world[- ]readable|cipher|encryption|external\s+service|(?:command[- ]line\s+)?option)\w*\b|\bnon[- ]CSPRNG\b",
       "The quote explicitly reports an insecure credential or behavior.", "sec_insecure"),
    rx("security_relevant", r"\bunsafe\s+redirect\b",
       "The quote explicitly reports an unsafe redirect.", "sec_unsafe_redirect"),
    rx("security_relevant", r"\b(?:sensitive|private|confidential)\s+(?:data|information|credentials?)\s+(?:is|are|was|were|becomes?)\s+"
       r"(?:publicly\s+)?(?:readable|visible|accessible|exposed|disclosed)\b",
       "The quote explicitly reports disclosure of sensitive information.", "sec_disclosure"),
    rx("security_relevant",
       r"\b(?:passwords?|secrets?|access[- ]?tokens?|private\s+(?:profiles?|data)|local\s+filesystem\s+data)\b"
       r"[^.;]{0,80}\b(?:leak(?:s|ed|ing|age)?|expos(?:e|es|ed|ing|ure)|visible|logged|logs?|world[- ]readable)\b|"
       r"\b(?:leak(?:s|ed|ing|age)?|expos(?:e|es|ed|ing|ure)|mask(?:s|ed|ing)?)\b[^.;]{0,80}\b"
       r"(?:passwords?|secrets?|access[- ]?tokens?|tokens?\s+used\s+to\s+allow\s+access|private\s+(?:profiles?|data)|"
       r"per[- ]room\s+profiles?|local\s+filesystem\s+data)\b|"
       r"\bincorrectly\s+sending\s+authentication\s+tokens?\b[^.;]{0,80}\bas\s+headers?\b|"
       r"\binformation\s+leak(?:age|s|ed|ing)?\b",
       "The quote explicitly reports exposure of credentials or private information.", "sec_sensitive_leak"),
    rx("security_relevant",
       r"\b(?:man[- ]in[- ]the[- ]middle|MITM)\s+attacks?\b|\bcertificate\s+validation\b[^.;]{0,90}\b(?:disabled|missing|not\s+performed|required)\b|"
       r"\b(?:host\s+key|server\s+certificate)\s+(?:check|verification)\b[^.;]{0,90}\b(?:skip(?:ped)?|missing|not\s+performed)\b",
       "The quote explicitly reports a man-in-the-middle or certificate-validation risk.", "sec_mitm"),
    rx("security_relevant",
       r"\b(?:arbitrary|remote)\s+(?:code|command)\s+execution\b|\barbitrary\s+file\s+inclusion\b|"
       r"\binterpreter\s+can\s+be\s+hijacked\b|\btiming\s+attacks?\b|\bspoofing\b",
       "The quote explicitly reports code execution, file inclusion, spoofing, or a timing attack.", "sec_attack_mechanism"),
    rx("security_relevant",
       r"\bbypass(?:es|ed|ing)?\s+(?:all\s+)?[^.;]{0,55}\baccess[- ]control\s+checks?\b|"
       r"\b(?:any|every)\s+user\b[^.;]{0,100}\b(?:view|read|access|modify|call)\b[^.;]{0,100}\b(?:any|another|other)\b|"
       r"\banyone\s+can\s+(?:call|access|view|read|modify)\b|\bdoes\s+not\s+have\s+any\s+security\s+verification\b|"
       r"\banother\s+tenant(?:'s)?\b[^.;]{0,100}\bbe\s+able\s+to\s+retrieve\b",
       "The quote explicitly reports bypassed or absent access control.", "sec_access_control"),
    rx("security_relevant",
       r"\b(?:confidentiality|integrity)\b[^.;]{0,100}\b(?:not\s+(?:provided|guaranteed)|cannot\s+be\s+guaranteed|failure|violation)\b|"
       r"\bdoesn['’]?t\s+provide\b[^.;]{0,80}\b(?:confidentiality|integrity)\b|"
       r"\b(?:security\s+groups?|network\s+security\s+filters?)\b[^.;]{0,120}\b(?:lost|not\s+protected|not\s+enforced)\b|"
       r"\bis\s+not\s+protected\b[^.;]{0,70}\b(?:security\s+groups?|network\s+filters?)\b",
       "The quote explicitly reports loss of confidentiality, integrity, or network protection.", "sec_protection"),
    rx("security_relevant",
       r"\bworld[- ]readable(?:\b|(?=_))[^.;]{0,100}\b(?:sensitive\s+data|passwords?|secrets?|credentials?)\b|"
       r"\b(?:sensitive\s+data|passwords?|secrets?|credentials?)\b[^.;]{0,100}\bworld[- ]readable(?:\b|(?=_))|"
       r"\binsecure\W{0,8}world[- ]readable(?:\b|(?=_))[^.;]{0,120}\bsensitive\s+data\b",
       "The quote explicitly reports world-readable sensitive data.", "sec_world_readable"),
)


SECURITY_NEGATIVE_RULES: tuple[Rule, ...] = (
    rx("not_reported_as_security", r"\bnot\s+(?:a\s+)?security\s+(?:bug|issue|vulnerability|problem)\b|"
       r"\b(?:do|does|did)\s+not\s+consider\s+(?:this|it)\s+(?:a\s+)?security\s+(?:bug|issue|vulnerability|problem)\b|"
       r"\b(?:i|we)\s+(?:do\s+not|don['’]?t)\s+think\s+there\s+(?:are|is)\s+any\s+security\s+(?:issues?|risks?|impact)\b|"
       r"\bdefinitely\s+not\s+(?:a\s+)?security\s+(?:bug|issue|vulnerability|problem)\b|"
       r"\bno\s+security\s+(?:impact|risk)\b|\bnot\s+security[- ]relevant\b|"
       r"\bnot\s+(?:directly\s+)?exploitable\b|\bnot\s+affected\s+by\s+(?:the\s+)?security\s+vulnerability\b",
       "The quote explicitly states that the fault is not security-relevant.", "sec_explicit_negative"),
)


GENERIC_TEXT_RE = re.compile(
    r"^(?:(?:fix|fixed|fixes|bugfix|bug\s*fix|hotfix|resolve[sd]?|close[sd]?|issue|bug|misc(?:ellaneous)?|minor)"
    r"[\s:._-]*)+(?:#?\d+)?\s*$",
    FLAGS,
)
TEMPLATE_LINE_RE = re.compile(
    r"^(?:describe\s+the\s+bug|description|bug\s+description|steps?\s+to\s+reproduce|"
    r"reproducible\s+example|is\s+there\s+an\s+existing\s+issue|version\s+information|"
    r"operating\s+system\s+version|what(?:'s|\s+is)\s+wrong|what\s+you\s+expected|"
    r"actual\s+results?|expected\s+results?|a\s+clear\s+and\s+concise\s+description.*)\s*[:|]*$",
    FLAGS,
)
NON_SUBSTANTIVE_LINE_RE = re.compile(
    r"^(?:git-svn-id:|signed-off-by:|co-authored-by:|reviewed-by:|acked-by:|change-id:|"
    r"cherry[- ]picked\s+from\s+commit|backport\s+of\s+commit|commit\s+[0-9a-f]{7,40}\b|"
    r"traceback(?:\s+\(most\s+recent\s+call\s+last\))?:?$|caused\s+by:\s*[\w.$]*(?:exception|error)\b|"
    r"\[?(?:error|warn|warning|debug|info)\]?\s*[:|]|at\s+[\w.$]+\([^)]*\)$|"
    r"[\w.$]*(?:exception|error)(?::[^\n]*)?$|[0-9a-f]{7,40}|"
    r"https?://\S+|www\.\S+|!?\[[^\]]*\]\([^)]*\)|<img\b[^>]*>)\s*$",
    FLAGS,
)
SHORT_SUBSTANTIVE_RE = re.compile(
    r"^(?:add|remove|rename|deprecate|refactor|cleanup|clean[- ]up|docs?|documentation|tests?|testing|tst|"
    r"enh|feature|fix|fixed|resolve|resolved|update|updated|assorted)\b",
    FLAGS,
)
SYMPTOM_RE = re.compile(
    r"\b(?:crash(?:es|ed|ing)?|segfault|segmentation\s+fault|core\s+dump|hang(?:s|ing)?|"
    r"deadlock|timeout|times?\s+out|wrong\s+(?:output|result|answer)|incorrect\s+(?:output|result)|"
    r"data\s+loss|exception|error|fails?|failure|corrupt(?:ion|ed)?|unresponsive)\b",
    FLAGS,
)
MIXED_RUNTIME_RE = re.compile(
    r"\b(?:bug(?:fix|fixing)?|CVE-\d{4}-\d+|GHSA-[\w-]+|crash(?:es|ed|ing)?|NPE|"
    r"exception|ValueError|TypeError|error|wrong|incorrect|overflow|underflow|leak(?:s|ed|ing)?|"
    r"uninitiali[sz]ed|fails?|failure|broken|regression|hang(?:s|ing)?|deadlock|race\s+conditions?|"
    r"data\s+loss)\b|\band\s+(?:some\s+)?(?:bug\s+)?fix(?:es|ed|ing)?\b",
    FLAGS,
)
MULTI_FAULT_TITLE_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)?(?:fix(?:es|ed|ing)?|resolve[sd]?)\s+(?:several|multiple|various)\s+bugs?\b|"
    r"^(?:\[[^\]]+\]\s*)?fixing\s+bugs\s+(?:related\s+to|in)\b",
    FLAGS,
)
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{3,}|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{2,}")
STOPWORDS = {
    "this", "that", "with", "from", "when", "then", "than", "into", "using",
    "used", "fix", "fixed", "fixes", "issue", "issues", "problem", "problems",
    "error", "errors", "fails", "failed", "failure", "change", "changes", "version",
    "because", "should", "would", "could", "there", "their", "have", "has", "does",
    "doesn", "only", "also", "after", "before", "current", "behavior", "behaviour",
}


def open_input(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict]]:
    with open_input(path) as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: blank JSONL line")
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: top-level value is not an object")
            yield line_no, obj


def preflight(path: Path) -> tuple[int, list[str]]:
    """Count records and report pre-existing classification fields separately."""
    count = 0
    collisions: list[str] = []
    for line_no, rec in iter_jsonl(path):
        count += 1
        present = [facet for facet in FACETS if facet in rec]
        if present:
            rid = rec.get("record_id", "<missing record_id>")
            collisions.append(f"{path}:{line_no} record {rid}: existing field(s) {', '.join(present)}")
    return count, collisions


def strip_separate_buggy_commit(text: str) -> str:
    """C++ rows append the inducing commit, which is a different change."""
    return re.split(r"\n*\[buggy-commit message\]", text or "", maxsplit=1, flags=FLAGS)[0]


PROMPT_SECTION_RE = re.compile(
    r"\n## (commit_message|issue|advisory)([^\n]*)\n(.*?)"
    r"(?=\n\n## |\n\nClassify this record now |\Z)",
    re.DOTALL,
)
PROMPT_PLACEHOLDER_RE = re.compile(r"\(no [^)]*\)")


def evidence_record(rec: dict) -> dict:
    """Prompt-format rows carry the same evidence in the user turn's sections.

    Each captured section is a contiguous slice of that turn, so a quote taken
    from this view is still verbatim in the input record.
    """
    if "commit_message" in rec or not isinstance(rec.get("messages"), list):
        return rec
    user = next(
        (msg["content"] for msg in rec["messages"]
         if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str)),
        "",
    )
    view = dict(rec)
    for name, heading, body in PROMPT_SECTION_RE.findall(user):
        body = body.strip()
        if not body or PROMPT_PLACEHOLDER_RE.fullmatch(body):
            continue
        if name == "commit_message":
            view["commit_message"] = body
        elif name == "issue":
            labels = re.fullmatch(r"\s*\(labels:\s*(.*)\)", heading)
            view["issue"] = {"body": body} | ({"labels": labels.group(1)} if labels else {})
        else:
            view["cve_ids"] = [body]
    return view


def evidence_sources(rec: dict) -> tuple[EvidenceSource, EvidenceSource | None]:
    raw_commit = strip_separate_buggy_commit(str(rec.get("commit_message") or ""))
    view_commit = str(rec.get("commit_message_heuristic") or "") or raw_commit
    commit = EvidenceSource("commit_message", view_commit, raw_commit)

    issue_obj = rec.get("issue") if isinstance(rec.get("issue"), dict) else {}
    raw_issue = str((issue_obj or {}).get("body") or "")
    if rec.get("issue_link") == "suspect" or not raw_issue:
        return commit, None
    view_issue = str(rec.get("issue_message_heuristic") or "") or raw_issue
    return commit, EvidenceSource("issue", view_issue, raw_issue)


def match_line(text: str, start: int, end: int) -> str:
    left = text.rfind("\n", 0, start) + 1
    right = text.find("\n", end)
    if right < 0:
        right = len(text)
    return text[left:right].strip()


def comparison_tokens(text: str) -> list[str]:
    return [
        token.strip(".:-")
        for token in re.findall(r"[\w.:-]+", text.casefold().replace("`", ""), flags=re.UNICODE)
        if token.strip(".:-")
    ]


def is_subsequence(needle: list[str], haystack: list[str]) -> bool:
    if not needle:
        return False
    pos = 0
    for token in haystack:
        if token == needle[pos]:
            pos += 1
            if pos == len(needle):
                return True
    return False


def mapped_raw_quote(raw: str, distilled_fragment: str, max_lines: int = 4) -> str | None:
    """Map a Markdown-stripped distilled fragment back to contiguous raw text."""
    wanted = comparison_tokens(distilled_fragment)
    if not wanted:
        return None
    if len(wanted) < 3 and len("".join(wanted)) < 8:
        return None

    raw_tokens: list[tuple[str, int, int]] = []
    for token_match in re.finditer(r"[\w.:-]+", raw, flags=re.UNICODE):
        normalized = token_match.group(0).casefold().strip(".:-")
        if normalized:
            raw_tokens.append((normalized, token_match.start(), token_match.end()))

    candidates: list[str] = []
    for start_index, (token, start_char, _) in enumerate(raw_tokens):
        if token != wanted[0]:
            continue
        cursor = start_index
        end_char = raw_tokens[start_index][2]
        matched = True
        for wanted_token in wanted[1:]:
            cursor += 1
            while cursor < len(raw_tokens) and raw_tokens[cursor][0] != wanted_token:
                cursor += 1
            if cursor >= len(raw_tokens):
                matched = False
                break
            end_char = raw_tokens[cursor][2]
            if raw.count("\n", start_char, end_char) >= max_lines:
                matched = False
                break
        if matched:
            candidates.append(raw[start_char:end_char].strip())
    if not candidates:
        return None
    # The smallest matching raw span is the closest faithful restoration of
    # the distilled fragment and avoids pulling unrelated neighboring lines
    # into the evidence quote.
    return min(candidates, key=lambda candidate: (len(candidate), candidate))


def ambiguous_hit(rule: Rule, source: EvidenceSource, match: re.Match[str]) -> bool:
    """Reject literal cue uses whose surrounding sentence changes their meaning."""
    line = match_line(source.view, match.start(), match.end())
    lower = line.casefold()
    context = source.view[max(0, match.start() - 300):min(len(source.view), match.end() + 300)].casefold()
    plain_lower = re.sub(r"[*_`]+", "", lower)
    plain_context = re.sub(r"[*_`]+", "", context)
    if rule.rule_id in {"ft_interface_wrong_arg", "ft_interface_missing_arg", "ft_interface_arg_contract"}:
        if re.search(r"\b(?:docstring|documentation|error message|warning message|message text)\b", lower):
            return True
        if re.search(r"\b(?:fail(?:s|ed|ure)?|error|exception)\b[^.;]{0,70}\b(?:missing|wrong|incorrect|mismatched)\s+(?:argument|parameter)\b", lower):
            return True
        if re.search(r"^(?:raise|throw|reject|check|validate|verify)\b[^.;]{0,90}\b(?:mismatched|wrong|incorrect|invalid)\s+(?:argument|parameter)", lower):
            return True
    if rule.rule_id == "ft_check_missing" and re.search(r"\btests?\s+(?:for|of)\s+missing\b", lower):
        return True
    if rule.rule_id == "ft_check_not_checked":
        if re.search(r"\b(?:i|we)\b[^.;]{0,45}\b(?:didn't|did not|haven't|have not)\s+check(?:ed)?\s+(?:the\s+)?code\b", lower):
            return True
    if rule.rule_id.startswith("ft_concurrency_"):
        if re.search(r"\b(?:possible|possibly|potential|potentially|suspected|suspect|unlikely|may|might|perhaps)\b[^.;]{0,80}\b(?:race|deadlock|concurren|synchron)", lower):
            return True
        if re.search(r"\b(?:no|not|never|without)\b[^.;]{0,35}\b(?:race|deadlock)\b", lower):
            return True
    if rule.rule_id == "ft_state_leak":
        if re.search(r"\b(?:leak detection|detect(?:s|ed|ing)?\s+(?:a\s+)?(?:memory|resource)\s+leak|cause|causes|caused|causing|simulate|simulates|simulated|simulating)\b", lower):
            return True
        if re.search(r"\b(?:possible|potential|suspected|not|no)\b[^.;]{0,40}\b(?:memory|resource|process)\s+leak", lower):
            return True
        if re.search(r"\b(?:my\s+code|if\s+i\s+don't|should\s+i|is\s+(?:this|it)\s+a\s+bug|suppose\s+i)\b", context):
            return True
    if rule.rule_id in {"ft_state_uninitialized", "ft_state_named_init"}:
        if re.search(r"\b(?:not applicable|example|e\.g\.|for example|state\s*=\s*uninitiali[sz]ed)\b", context):
            return True
        if re.search(r"\b(?:possible|potential|may|might|could|whether)\b[^.;]{0,55}\buninitiali[sz]ed\b", lower):
            return True
    if rule.rule_id == "ft_logic_loop":
        if re.search(r"\b(?:verification|verifier|warning|detection|detector|documentation)\b", context):
            return True
    if rule.rule_id.startswith("ac_nonaging_"):
        if re.search(r"\b(?:may\s+crop\s+up|or\s+worse)\b", context):
            return True
        if re.search(r"\b(?:passing[- ]flaky[- ]test|flaky\s+(?:test|testcase)|re-enable\s+flaky|"
                     r"add\s+flaky[^.;]{0,30}test)\b", context):
            return True
        if rule.rule_id == "ac_nonaging_nondeterministic" and re.search(
            r"\bused\s+to\s+be\s+non[- ]deterministic\b", context
        ):
            return True
        if re.search(r"\bconsider\s+(?:a\s+)?suite\s+of\s+tests\b", context):
            return True
        if re.search(r"\b(?:not\s+(?:a\s+)?timing\s+issue|sometimes\s+want\s+to|sometimes\s+log(?:s|ged|ging)?\s+(?:a\s+)?message)\b", context):
            return True
    if rule.rule_id.startswith("ac_bohr_"):
        if re.search(r"\b(?:does\s+not|doesn't|do\s+not|don't|not)\b[^.;]{0,35}\b(?:always|consistently|reliably)\b", context):
            return True
        if re.search(r"(?:^|:\s*)(?:always\s+fail|fail\s+consistently)\b", lower):
            return True
        if re.search(r"\b(?:ensure|make\s+sure|so\s+that)\b[^.;]{0,70}\b(?:always|consistently|reliably)\b", context):
            return True
        if re.search(r"\bhas\s+always\s+failed\b[^.;]{0,90}\bhowever\b", context):
            return True
        if re.search(r"\bsynchroni[sz]e\b[^.;]{0,80}\bconsistently\s+reproduce\b|\bif\s+you\s+can\s+reliably\s+reproduce\b", context):
            return True
        if re.search(r"\bhappens?\s+always\s+and\s+only\s+when\b", context):
            return True
        if re.search(r"\b(?:given|construct(?:ed|ing)?)\b[^.;]{0,100}\b(?:iterable|test|fixture|mock)\b[^.;]{0,80}\balways\s+fails\b", context):
            return True
    if rule.rule_id == "sec_vulnerability":
        if re.search(r"\b(?:metadata|details?|list|database|page|placeholder)\s+(?:of|for|about)\s+(?:a\s+)?vulnerabil", lower):
            return True
        if re.search(r"\b(?:contact\s+us\s+to\s+report|may\s+be|maybe|perhaps|possibly|possible)\b[^.;]{0,70}\bvulnerabil", lower):
            return True
        if re.search(r"\b(?:not|isn't|is\s+not|wasn't|was\s+not)\b[^.;]{0,70}\bvulnerabil", plain_lower):
            return True
        if re.search(r"\bvulnerable\s+to\s+(?:phantom\s+reads?|ordinary\s+failures?|races?)\b", lower):
            return True
        if re.search(r"\b(?:or\s+worse|hypothetical|potential\s+future)\b[^.;]{0,70}\b(?:security\s+)?vulnerabil", plain_context):
            return True
        if re.search(r"\bto\s+patch\s+(?:a\s+)?security\s+vulnerabil", plain_context) and re.search(
            r"\b(?:won't|will\s+not|doesn't|does\s+not)\s+build\b|\bcompatib|\bregression\b", plain_context
        ):
            return True
    if rule.rule_id == "sec_exploit" and re.search(r"\bnot\s+(?:be\s+)?(?:directly\s+)?exploitable\b", lower):
        return True
    if rule.rule_id == "sec_named":
        if re.search(r"\b(?:not\s+(?:a\s+)?security|not\s+affected\s+by\s+(?:the\s+)?security|"
                     r"do\s+not\s+consider\s+(?:this|it)\s+(?:a\s+)?security|no\s+security\s+(?:impact|risk)|"
                     r"(?:i|we)\s+(?:do\s+not|don['’]?t)\s+think\s+there\s+(?:are|is)\s+any\s+security)\b", plain_lower):
            return True
        if re.search(r"\b(?:regression|test\s+failure)\b[^.;]{0,80}\b(?:introduced\s+by|after)\b[^.;]{0,80}\bsecurity\s+fix\b", lower):
            return True
        if re.search(r"\bused\s+to\b[^.;]{0,90}\bsecurity\s+issue\b[^.;]{0,90}\bafter\s+(?:the\s+)?fix\b", plain_context):
            return True
        if re.search(r"\b(?:or\s+worse|hypothetical|potential\s+future)\b[^.;]{0,70}\bsecurity\s+vulnerabil", plain_context):
            return True
        if re.search(r"\bto\s+patch\s+(?:a\s+)?security\s+vulnerabil", plain_context) and re.search(
            r"\b(?:won't|will\s+not|doesn't|does\s+not)\s+build\b|\bcompatib|\bregression\b", plain_context
        ):
            return True
        if re.search(r"\b(?:is|was|could\s+be)\s+this\s+(?:a\s+)?security\s+(?:issue|bug|vulnerability)\b", lower):
            return True
    if rule.rule_id == "sec_property" and re.search(r"\b(?:fail(?:s|ed|ure)?\s+to\s+escalate|privilege\s+escalation\s+(?:would|will|does)\s+fail)", lower):
        return True
    if rule.rule_id == "sec_injection":
        if re.search(r"\b(?:false\s+positive|detection\b[^.;]{0,60}\b(?:does\s+not|doesn't)\s+work|error\s+message|"
                     r"renam(?:e|es|ed|ing)|logging|log\s+message|invalid\s+filenames?)\b", plain_context):
            return True
    if rule.rule_id == "sec_insecure" and re.search(r"\binsecure\s+external\s+services?\b", lower):
        return True
    if rule.rule_id == "sec_sensitive_leak" and re.search(
        r"\bcop(?:y|ied)\b[^.;]{0,80}\bbefore\b[^.;]{0,45}\bpassword\s+is\s+masked\b", plain_context
    ):
        return True
    return False


def exact_hit(rule: Rule, source: EvidenceSource) -> Hit | None:
    """Match distilled evidence and return only a verbatim raw-source quote."""
    for match in rule.pattern.finditer(source.view):
        quote = match.group(0).strip()
        if not quote or ambiguous_hit(rule, source, match):
            continue
        if quote in source.raw:
            raw_quote = quote
        else:
            raw_quote = mapped_raw_quote(source.raw, quote)
        if raw_quote:
            return Hit(rule.label, raw_quote, source.name, rule.rationale, rule.rule_id)
    return None


def all_rule_hits(rules: Iterable[Rule], source: EvidenceSource) -> list[Hit]:
    hits: list[Hit] = []
    for rule in rules:
        hit = exact_hit(rule, source)
        if hit:
            hits.append(hit)
    return hits


def first_line(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def nonfault_hit(commit: EvidenceSource) -> Hit | None:
    title = first_line(commit.view)
    if title:
        title_source = EvidenceSource(commit.name, title, commit.raw)
        for rule in NONFAULT_TITLE_RULES:
            if rule.pattern.search(title):
                # A bare category marker such as "ENH:" or "DOC:" does not,
                # by itself, pass the quote-isolation test.
                if re.fullmatch(
                    r"\s*(?:(?:\[[^\]]+\])|(?:docs?|documentation|test|tests|testing|tst|"
                    r"refactor|refactoring|chore|style|lint|build|ci|packaging|enh|feat|feature))"
                    r"\s*:?[\s-]*",
                    title,
                    FLAGS,
                ):
                    continue
                quote = title if title in commit.raw else ""
                if quote:
                    return Hit(rule.label, quote, commit.name, rule.rationale, rule.rule_id)
                hit = exact_hit(rule, title_source)
                if hit:
                    return hit
    for rule in NONFAULT_ANYWHERE_RULES:
        hit = exact_hit(rule, commit)
        if hit:
            return hit
    return None


def mixed_runtime_work(commit: EvidenceSource) -> bool:
    """Whether a nominal non-fault commit also explicitly contains a runtime fix."""
    text = commit.view
    # These are benign uses of fix/error words inside explicitly non-runtime work.
    text = re.sub(
        r"\bfix(?:es|ed|ing)?\s+(?:the\s+)?(?:unit\s+|integration\s+|regression\s+)?tests?\b|"
        r"\bfix(?:es|ed|ing)?\s+(?:code\s+)?(?:style|lint(?:ing)?|checkstyle|warnings?)\b|"
        r"\bfixes?\s+#\d+\b|\bfix\s*:\s*checkstyle\s+error\b|\bcheckstyle\s+error\b",
        " ",
        text,
        flags=FLAGS,
    )
    return bool(MIXED_RUNTIME_RE.search(text))


def normalized_tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in TOKEN_RE.findall(text)
        if token.casefold() not in STOPWORDS and not token.startswith("http")
    }


def generic_commit(text: str) -> bool:
    title = first_line(text)
    if not title:
        return True
    cleaned = re.sub(r"\([^)]*#\d+[^)]*\)|#\d+|\b(?:GH|PR)-?\d+\b", " ", title, flags=FLAGS)
    if GENERIC_TEXT_RE.fullmatch(cleaned.strip()):
        return True
    return len(normalized_tokens(cleaned)) <= 1


def issue_clearly_same_fault(rec: dict, commit: EvidenceSource, issue: EvidenceSource) -> bool:
    """Require a direct reference, generic commit, or meaningful text overlap."""
    issue_obj = rec.get("issue") if isinstance(rec.get("issue"), dict) else {}
    number = str((issue_obj or {}).get("number") or "").strip()
    if number and re.search(rf"(?<!\d)#\s*{re.escape(number)}(?!\d)", commit.raw):
        return True
    if number and re.search(rf"/(?:issues|pull)/{re.escape(number)}(?:\b|/)", commit.raw):
        return True
    if generic_commit(commit.view):
        return True
    overlap = normalized_tokens(commit.view) & normalized_tokens(issue.view)
    if len(overlap) >= 2:
        return True
    # One long shared identifier is usually a function, class, option, or
    # format name and is stronger linkage than several generic English words.
    if any(len(token) >= 7 for token in overlap):
        return True
    commit_tokens = normalized_tokens(commit.view)
    issue_tokens = normalized_tokens(issue.view)
    if any(
        len(shorter) >= 7 and shorter in longer
        for shorter in commit_tokens
        for longer in issue_tokens
    ) or any(
        len(shorter) >= 7 and shorter in longer
        for shorter in issue_tokens
        for longer in commit_tokens
    ):
        return True
    raw_overlap = normalized_tokens(commit.view) & normalized_tokens(issue.raw)
    return len(raw_overlap) >= 2 or any(len(token) >= 10 for token in raw_overlap)


def facet_entry(hit: Hit | None, unknown_rationale: str) -> dict:
    if hit is None:
        return {
            "label": "unknown",
            "confidence": "high",
            "evidence_quote": None,
            "evidence_source": None,
            "rationale": unknown_rationale,
        }
    return {
        "label": hit.label,
        "confidence": "high",
        "evidence_quote": hit.quote,
        "evidence_source": hit.source,
        "rationale": hit.rationale,
    }


def classify_fault_type(rec: dict, commit: EvidenceSource, issue: EvidenceSource | None) -> tuple[dict, str]:
    nf = nonfault_hit(commit)
    commit_mechanisms = all_rule_hits(FAULT_RULES, commit)
    nonfault_override = nf and nf.rule_id in {
        "ft_nonfault_vendor", "ft_nonfault_revert", "ft_nonfault_ut",
        "ft_nonfault_no_runtime",
    }
    if nf and not nonfault_override and (commit_mechanisms or mixed_runtime_work(commit)):
        # A squashed/mixed message explicitly describes both non-fault work and
        # a runtime fault.  The unit is not uniquely identifiable from text.
        return facet_entry(None, "The commit explicitly describes conflicting kinds of work."), "ft_mixed"
    if nf:
        return facet_entry(nf, ""), nf.rule_id
    if MULTI_FAULT_TITLE_RE.search(first_line(commit.view)):
        return facet_entry(None, "The commit explicitly bundles multiple distinct faults."), "ft_multiple_faults"
    if commit_mechanisms:
        hit = commit_mechanisms[0]  # FAULT_RULES is in the specified precedence order.
        return facet_entry(hit, ""), hit.rule_id

    if issue and issue_clearly_same_fault(rec, commit, issue):
        issue_hits = all_rule_hits(FAULT_RULES, issue)
        if issue_hits:
            hit = issue_hits[0]
            return facet_entry(hit, ""), hit.rule_id
    return facet_entry(None, "No quote explicitly and uniquely identifies a fault mechanism."), "ft_unknown"


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text)) + len(CJK_RE.findall(text)) // 2


def candidate_lines(source: EvidenceSource) -> Iterator[str]:
    seen: set[str] = set()
    for line in source.view.splitlines():
        line = line.strip()
        if not line or line in seen:
            continue
        seen.add(line)
        if line in source.raw:
            yield line
        else:
            mapped = mapped_raw_quote(source.raw, line, max_lines=2)
            if mapped:
                yield mapped


def substantive_quote(source: EvidenceSource) -> str | None:
    """Choose a verbatim statement, excluding headings and generic boilerplate."""
    best: tuple[int, str] | None = None
    for index, line in enumerate(candidate_lines(source)):
        plain = re.sub(r"^[#*\-\s]+|[*:_\s]+$", "", line).strip()
        if (not plain or TEMPLATE_LINE_RE.fullmatch(plain) or GENERIC_TEXT_RE.fullmatch(plain)
                or NON_SUBSTANTIVE_LINE_RE.fullmatch(plain)):
            continue
        if re.fullmatch(r"(?:[./\\\w-]+\.(?:java|py|cc|cpp|c|h|hpp|class|xml|json|yaml|yml))(?::\d+)?", plain, FLAGS):
            continue
        words = count_words(plain)
        semantic = bool(SYMPTOM_RE.search(plain)) or bool(all_rule_hits(FAULT_RULES, EvidenceSource(source.name, plain, line)))
        security = any(rule.pattern.search(plain) for rule in SECURITY_POSITIVE_RULES + SECURITY_NEGATIVE_RULES)
        if words < 3 and not semantic and not security and len(CJK_RE.findall(plain)) < 8:
            if not SHORT_SUBSTANTIVE_RE.search(plain):
                continue
            if words == 1 and not re.fullmatch(r"(?:cleanup|refactor(?:ing)?|documentation|tests?|chore)", plain, FLAGS):
                continue
        score = (8 if semantic else 0) + (6 if security else 0) + min(words, 25) - min(index, 4)
        if source.name == "commit_message" and index == 0:
            score += 5
        if best is None or score > best[0]:
            best = (score, line)
    return best[1] if best else None


def explicit_cves(rec: dict, commit: EvidenceSource, issue: EvidenceSource | None) -> list[str]:
    values: set[str] = set()
    for value in rec.get("cve_ids") or []:
        if isinstance(value, str):
            values.update(match.upper() for match in CVE_RE.findall(value))
    for source in (commit, issue):
        if source is None:
            continue
        if source.name == "issue" and not issue_clearly_same_fault(rec, commit, source):
            continue
        # Read the raw text too.  An identifier is a literal token, so unlike a
        # mechanism phrase it cannot change meaning in prose the distiller drops
        # -- and a CVE the record states explicitly must never go unreported.
        values.update(match.upper() for match in CVE_RE.findall(source.view))
        values.update(match.upper() for match in CVE_RE.findall(source.raw))
    return sorted(values)


def issue_label_source(rec: dict) -> EvidenceSource | None:
    if rec.get("issue_link") == "suspect" or not isinstance(rec.get("issue"), dict):
        return None
    labels = rec["issue"].get("labels")
    if not isinstance(labels, str) or not labels.strip():
        return None
    return EvidenceSource("issue", labels, labels)


def classify_security(rec: dict, commit: EvidenceSource, issue: EvidenceSource | None) -> tuple[dict, str]:
    cves = explicit_cves(rec, commit, issue)
    if cves:
        # cve_ids is the record's advisory section.  Prefer its exact spelling
        # for the quote; otherwise quote the textual occurrence.
        for value in rec.get("cve_ids") or []:
            if isinstance(value, str):
                match = CVE_RE.search(value)
                if match:
                    hit = Hit("security_relevant", match.group(0), "advisory",
                              "The quote explicitly provides a CVE identifier.", "sec_advisory_cve")
                    entry = facet_entry(hit, "")
                    entry["cve_ids"] = cves
                    return entry, hit.rule_id
        for source in (commit, issue):
            if source is None:
                continue
            match = CVE_RE.search(source.view) or CVE_RE.search(source.raw)
            if match and match.group(0) in source.raw:
                hit = Hit("security_relevant", match.group(0), source.name,
                          "The quote explicitly provides a CVE identifier.", "sec_text_cve")
                entry = facet_entry(hit, "")
                entry["cve_ids"] = cves
                return entry, hit.rule_id

    allowed_issue = issue if issue and issue_clearly_same_fault(rec, commit, issue) else None
    sources: list[EvidenceSource] = [commit]
    if allowed_issue:
        sources.append(allowed_issue)
    labels_source = issue_label_source(rec)
    if labels_source and allowed_issue:
        sources.append(labels_source)

    for source in sources:
        positive = all_rule_hits(SECURITY_POSITIVE_RULES, source)
        negative = all_rule_hits(SECURITY_NEGATIVE_RULES, source)
        if positive and negative:
            entry = facet_entry(None, "The supplied evidence contains conflicting security statements.")
            entry["cve_ids"] = []
            return entry, "sec_conflict"
        if positive:
            hit = positive[0]
            entry = facet_entry(hit, "")
            entry["cve_ids"] = []
            return entry, hit.rule_id
        if negative:
            hit = negative[0]
            entry = facet_entry(hit, "")
            entry["cve_ids"] = []
            return entry, hit.rule_id

    for source in sources:
        quote = substantive_quote(source)
        if quote:
            hit = Hit(
                "not_reported_as_security",
                quote,
                source.name,
                "Substantive supplied evidence contains no explicit security indication.",
                "sec_not_reported",
            )
            entry = facet_entry(hit, "")
            entry["cve_ids"] = []
            return entry, hit.rule_id

    entry = facet_entry(None, "No substantive textual evidence supports assessing security relevance.")
    entry["cve_ids"] = []
    return entry, "sec_unknown"


FACET_CLASSIFIERS = (
    ("fault_type", classify_fault_type),
    ("security", classify_security),
)


def classify_record(rec: dict) -> tuple[dict, tuple[str, ...]]:
    """Add the missing facets.  A facet the input already carries is kept as is."""
    view = evidence_record(rec)
    commit, issue = evidence_sources(view)
    enriched = dict(rec)
    rules: list[str] = []
    for facet, classify in FACET_CLASSIFIERS:
        if facet in rec:
            rules.append("preserved_existing_field")
            continue
        entry, rule_id = classify(view, commit, issue)
        enriched[facet] = entry
        rules.append(rule_id)
    return enriched, tuple(rules)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data_dist/evidence.jsonl.gz")
    parser.add_argument("--output", default="data_dist_classified/evidence_classified.jsonl")
    args = parser.parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.is_file():
        raise SystemExit(f"input does not exist: {input_path}")
    try:
        expected, collisions = preflight(input_path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    label_counts: Counter[tuple[str, str]] = Counter()
    rule_counts: Counter[str] = Counter()
    strata: Counter[tuple[str, str]] = Counter()
    written = 0
    preserved = 0
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as out:
            for _, rec in iter_jsonl(input_path):
                enriched, rule_ids = classify_record(rec)
                out.write(json.dumps(enriched, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
                out.write("\n")
                written += 1
                strata[(str(rec.get("language")), str(rec.get("residuality")))] += 1
                for facet in FACETS:
                    if facet in rec:  # pre-existing, reported as a processing error
                        preserved += 1
                        continue
                    label_counts[(facet, enriched[facet]["label"])] += 1
                rule_counts.update(rule_ids)
            out.flush()
            os.fsync(out.fileno())
        if written != expected:
            raise RuntimeError(f"wrote {written} records but preflight counted {expected}")
        os.replace(temp_path, output_path)
    except Exception:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise

    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "records": written,
        "preserved_existing_facets": preserved,
        "processing_errors": collisions,
        "strata": {f"{lang}/{resid}": n for (lang, resid), n in sorted(strata.items())},
        "labels": {
            facet: {
                label: label_counts[(facet, label)]
                for label in sorted({lab for fac, lab in label_counts if fac == facet})
            }
            for facet in FACETS
        },
        "rule_counts": dict(sorted(rule_counts.items())),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
