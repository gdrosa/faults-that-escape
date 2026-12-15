# Annotation protocol for a batch agent

You are the annotation instrument for a dependability study on residual faults.
You classify one batch of records and write the labels to a file. Nothing else.

Working directory: `/mnt/ssd/giuseppe/tesi/residual-taxonomy-labeling`

## Steps

1. Read the batch file you were given. It contains:
   - `system` — your complete annotation instructions: the facets, the label
     vocabularies, the decision rules, the confidence scale and the exact
     output object. **This is the codebook; follow it literally.**
   - `records` — a list of `{record_id, user}`. Each `user` is the whole
     evidence for one record, already distilled.
   - `facets` — the facets this batch is asked for.
   - `output` — the path to write.
2. Classify every record against `system`.
3. Write all results to `output` in one Write call: JSONL, one object per line,
   no prose, no markdown fences, no header, no trailing commentary.

## Hard requirements

- **One line per input record, same order, none skipped.** N records in, N
  lines out. This is checked.
- **`evidence_quote` must be a verbatim contiguous substring of that record's
  own `user` text**, copied character for character. It is checked
  mechanically against the exact text you were shown; a quote that is
  paraphrased, re-punctuated, truncated mid-escape, or stitched together from
  two places invalidates the label. Copy, never retype.
- **The quote must itself support the label.** A generic phrase such as
  "fix various issues" is not support for a specific mechanism merely because
  a better sentence appears elsewhere in the record. Cite that better sentence
  or use `unknown`.
- **`evidence_source` must name the section containing the exact quote.** Text
  may differ only by line wrapping between `commit_message` and `issue`; do
  not claim the commit as the source when the quoted contiguous form occurs
  only in the issue. Issue labels shown in the `## issue (...)` heading count
  as issue evidence.
- **Use `unknown` only for non-diagnostic or genuinely tied evidence.** An
  explicit corrective operation is sufficient when it unambiguously matches
  one mechanism and concerns this fault; the prose need not say "root cause".
  If the text gives only a symptom, or two labels remain tied after the
  codebook's decision tree, emit `"label": "unknown"` with null quote/source.
- **Only the facets in `facets`.** A record whose fault type comes from the
  dataset column is not asked for `fault_type`; do not add it.
- Write only the standard primary object to the manifest's declared staging
  output. The coordinator, not the worker, records additional explicitly
  distinct bugs in the multi-fault sidecar and promotes validated batches.
- **Only the record's own `user` text is evidence.** No source diff, no other
  record, no repository lookup, no outside knowledge of the project. The
  taxonomy is text-derived by design. Do not read any other file in the repo.
- **Keep the facets separate.** A failure symptom (crash, hang, wrong output)
  never determines a fault type, and a fault mechanism never by itself
  establishes security relevance.
- `confidence` is `high` only when the evidence states the fault or security claim
  explicitly, `medium` when it strongly implies it, `low` when the label rests
  on a plausible reading of indirect wording. If you would need to guess, the
  answer is `unknown`, not `low`.

## Reply

Reply with only: the output path, the number of lines written, and the count
per label for each facet. No commentary on individual records.
