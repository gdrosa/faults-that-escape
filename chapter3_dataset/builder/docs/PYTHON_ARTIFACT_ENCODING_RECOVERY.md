# Post-baseline Python artifact-encoding recovery

This pass is intentionally separate from the frozen production extractor. It
targets a specific released-artifact defect: some Python snippets preserve a
CSV field's quote escaping in the value itself (`""text""` and six quotes for
a triple-quoted string). It is not a fuzzy matching pass and cannot authorize
first/last/rank selection.

## Exact recovery rule

A baseline candidate is eligible only when all of these conditions hold:

1. the language is Python and the baseline candidate did not match exactly;
2. no other baseline candidate for the same canonical row matched exactly;
3. a full source file is available and its SHA-256 equals the hash recorded by
   the baseline extraction;
4. every contiguous double-quote run in the snippet has even length, one layer
   is halved, and doubling every decoded quote reproduces the original snippet
   byte-for-byte;
5. the decoded snippet identifies exactly one source entity with the requested
   simple name using either:
   - exact normalized full/body tokens; or
   - an exact `ast.dump(..., include_attributes=False)` fingerprint. For this
   second comparison, decorators are omitted on both sides because the
     baseline entity source begins at `def`, and only attached docstring
     indentation is canonicalized with `inspect.cleandoc`. Signatures,
     annotations, executable nodes, non-docstring literals, and nested
     declarations remain exact.
   - a long exact token prefix of the authoritative declaration: at least 20
     normalized tokens and 80 non-whitespace characters, shorter than the full
     entity, beginning at the declaration, satisfying the same exact requested
     name/class scope, and matching exactly one candidate. This covers legacy
     artifacts truncated immediately before a nested declaration; it does not
     claim that the artifact snippet is complete.

Zero or multiple matches remain unresolved. Similarity scores, nearest spans,
candidate rank, path order, and first/last matches are forbidden.

## Production integration after the baseline finishes

For each side independently:

1. Run `audit_python_artifact_encoding_recovery.py` over every frozen baseline
   request/output shard. Set `baseline_run_complete=true` only in a subsequent
   preparer after the baseline partition manifest and validator both prove
   completeness; the bounded audit deliberately writes `false`.
2. Materialize a recovery audit Parquet keyed by
   `(parent_extraction_request_id, source_side)`. Preserve raw/decoded snippet
   hashes, source locator/hash, recovered qualified name, exact line/byte span,
   normalization ID, and evidence.
3. Generate one sparse derived result only for each `recovered_unique_exact`
   record, leaving baseline requests and metric shards byte-identical. For
   token/AST matches, rerun with the reversibly decoded snippet. For prefix
   matches, rerun with the exact authoritative entity bytes sliced from the
   hash-bound source at the audited span.
4. Run the unchanged frozen static extractor in memory and validate every
   result normally. Every derived result must be
   `matched_exact`, reproduce the audited entity identity/span/hash, and carry
   the same frozen extractor/contract digests.
5. Materialize a complete overlay with sparse replacements and run canonical
   selection against that overlay. Selection still requires exactly one exact candidate across all
   evidence. If two derived candidates identify different entities—or if any
   unexpected baseline exact result exists—the canonical row stays ambiguous.
   The selection manifest must hash the recovery audit and both request/output
   sets.

The same procedure applies to faulty and fixed sides. Repair eligibility still
requires `selection_status=selected_unique_exact` independently on both sides.
The implementation keeps at most eight parsed-source entries and sorts eligible
requests by source locator, bounding memory without changing match semantics.

## Bounded early audit

The first four atomically completed faulty output parts contained 4,000
candidate outputs (3,999 canonical row IDs). There were 173 ambiguous Python
candidates, all on distinct canonical rows, all with blank class metadata and
full-file caches; none had another exact candidate for its row.

- 150/173 snippets had a reversible one-layer quote-doubling encoding;
- 70 became one exact requested-name entity by normalized full/body tokens;
- another 40 became one exact requested-name entity by the frozen AST/docstring
  canonical form;
- total strict recovery: 110/173 (63.6%);
- 23 had no applicable reversible quote transform, 13 decoded snippets did not
  parse, and 27 decoded snippets had no exact source AST match;
- no duplicate exact-token match, duplicate exact-AST match, or duplicated
  recovered source identity was observed.

These figures are diagnostic only. The complete post-baseline audit, its input
hashes, and a clean rerun are required before any recovered candidate enters a
canonical dataset.
