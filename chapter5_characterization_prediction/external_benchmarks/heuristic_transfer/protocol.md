# Full-benchmark DSN heuristic transfer (frozen before label inspection)

Apply the available Python DSN classifier to every existing ManyBugs (185)
and Defects4J (833) catalogue entry, with a one-to-one overlay onto the already
extracted metric observations (92 and 532). Do not extract functions, synthesize
negative examples, duplicate observations, optimize rules against model scores,
or use the 36 manually reviewed cases as an admission gate. Original files stay
unchanged. Those reviewed cases are a retrospective diagnostic, not a random
validation sample or a source of replacement labels.

The available DSN implementation is frozen byte-for-byte. Its `classify_bug`
function and the subsequent no-linked-issue override are both replayed. This is
not a claim of bit-identical historical BugsInPy reproduction: that JSONL lacks
the enrichment/cache snapshot and some reason strings differ from this source.

Two input-resolution tracks are recorded, before looking at predictive scores:

* `github_release`: literal GitHub first-release lookup and decision rules,
  including the source's `created_at` convention and missing-release defaults.
* `portable`: same decision function and no-issue override; the release resolver
  may additionally use primary historical publication evidence. An earliest-known
  release is only an upper bound: it can disprove an issue-before-first-release
  inference for a later issue, but cannot prove that an earlier issue predates
  the actual first release. No invented contributor identities across trackers.

Metadata adapters use original report descriptions, not titles, comments, fixes,
or curated verdicts. GitHub fields map directly. Jira issue type/labels and
affected versions map to labels; an affected version is a stable-version label
only when it is marked released and its release date is no later than the report.
Otherwise explicit snapshot/alpha/beta/rc qualifiers remain prerelease hints.
Jira fix versions are not falsely treated as GitHub milestone state. PHP's
reported version maps to a stable affects label only for an unqualified numeric
version; explicit prerelease qualifiers remain labels. Google Code uses the
original comment numbered zero and native labels. Foreign reporter IDs are
retained in provenance, but not equated to GitHub handles or declared external.
Unavailable/unparseable reports are recorded, not silently reported as evidence.

All decisions, reasons, input availability, release resolution and default usage
are exported, including unknown. The complete naturally distributed cohort is
primary. A secondary balanced view may downsample whole dependency groups with
a fixed seed/hash ordering, never relabel rows or use model predictions for
selection. Both the full and balanced denominators must be reported. A heuristic
label is not a manually certified lifecycle fact. Existing source-label validity
warnings and historical BugsInPy labels remain unchanged.
