# Process/history metric formula audit

Date: 2026-08-13  
Scope: the complete 25-field process/history union used by the two DSN papers  
Implementation: `scripts/process_metrics.py` (`custom-git-entity-history` 2.1.0)

## Primary evidence

| Evidence | SHA-256 |
|---|---|
| *What Makes Software Bugs Escape Testing?* PDF | `9ad235ecb357ffc40ccc3d9378c5922138fcaaf58bed79c9cccb55be8568f349` |
| *Will It Break in Production?* PDF | `6d0cb02f7853fc0c62ae9b5ec75b282122903d46d89bff962bd9610250aa2775` |
| C/C++/Java replication ZIP | `0abf295f3862c484ba658a79ef2cb35bd886b916595ed1f5c744be1e50d6fee6` |
| Python replication ZIP | `63a5d0b5ee7b9f0a14f417d7e3cef1cf8e032541f749cda1b0db5268c4585f78` |
| Python `ProcessMetricsAnalyzer.py` archive member | `b1c81add7cefd5f6549658d93ffdde95bd96a34389386c0e38a5c6519a32ede9` |
| Python `calculate_process_metrics.py` archive member | `dfa16afba1048bfe8fe810ec656a6fd1a846273a8f5f91edc9a4a8e4c7a3c236` |
| C/C++ `compute_process_metrics.py` archive member | `956fbb57354f32ca2b59aab4388b76328eb3e39a3700a118dc34fafdbae31afe` |
| Java `process_metrics_analyzer.py` archive member | `d7b828bc006f076e04fee9a5b9caffc6313eb984a92ff8d38e41cb1604e7a480` |

The characterization paper's Table II declares 21 process metrics. The Python
prediction paper's Table I declares 25: it adds Fix Commits, Total Modified
Statements, Distinct Commit Names, and Average Code Churn per Author. The
implemented set is set-equal to those 25 canonical IDs.

## Frozen history semantics

- Each row is rooted at its resolved observation commit. A later cutoff is
  never filtered to derive an earlier path history.
- Canonical production requires a raw-byte-validated
  `selected_unique_exact` entity map entry. Other rows receive explicit nulls;
  parser/name fallback is unavailable in canonical production.
- Ordinary lineage continuation requires the same identity. Cross-name
  similarity is legal only on an exact first-parent diff edge and within the
  mapped old-line window, with a unique score of at least 0.60 and margin of at
  least 0.05.
- File renames use a custom raw-tree walker. It performs bounded explicit blob
  materialization and bidirectionally unique matching on proven first-parent
  tree edges while independently traversing reachable DAG branches; it does not
  use `git --follow` or diffcore rename detection.
- Neither paper specifies merge handling. All three released language
  implementations enumerate the ordinary reachable history and compare each
  touching commit to `parents[0]`. The frozen unification therefore traverses
  the exact-cutoff reachable DAG (not a first-parent-only mainline), makes a
  merge transparent when the entity result equals any parent, and otherwise
  counts the merge-resolution edit against the first parent.
- Git source blobs remain raw bytes for hashes, byte spans, and caches.
  `surrogateescape` is only a reversible parser view.

## Complete 25-metric audit

`N` is the number of distinct physical entity-touch commits, `m_add_i` and
`m_del_i` are entity-line additions/deletions for touch `i`, `f_add_i` and
`f_del_i` are whole tracked-file additions/deletions, and `A` is the number of
canonical authors. `obs_time` is the observation commit's committer timestamp.

| ID | Paper acronym | Authoritative formula/unit | Audit result |
|---|---|---|---|
| `process_age_days` | AGE | `floor((obs_time - min(touch_time_i))/86400)` days | PASS-CORRECTED: paper meaning retained; released wall-clock dependence removed. |
| `process_bug_density` | BD | `process_fix_commits / N` | PASS: frozen classifier and denominator are explicit. |
| `process_fix_commits` | FC | Distinct touches classified by `bug-message-v1` | PASS: prediction-paper field; refactor-only messages excluded. |
| `process_avg_codechurn` | ACCH | `mean(m_add_i + m_del_i)` | PASS-ALIAS: exactly equals AMLC. |
| `process_max_codechurn` | MCCH | `max(m_add_i + m_del_i)` | PASS-ALIAS: exactly equals MMLC. |
| `process_total_codechurn` | TCCH | `sum(m_add_i + m_del_i)` | PASS-ALIAS: exactly equals TMC. |
| `process_total_modified_statements` | TMS | For each touch, union changed old AST spans and changed new AST spans across all non-equal opcodes, count `max(|old|,|new|)`, then sum across touches | PASS-CORRECTED: released field is initialized but never incremented; multi-hunk and old/new duplicates are eliminated. |
| `process_total_commits` | TC | `N` distinct tracked commit SHAs | PASS. |
| `process_commits_count` | CMC | `N` | PASS-ALIAS: exact equality with TC is enforced. |
| `process_max_commit_loc_changes` | MCLC | `max(f_add_i + f_del_i)` | PASS: whole tracked-file first-parent diff for entity touches. |
| `process_avg_commit_loc_changes` | ACLC | `mean(f_add_i + f_del_i)` | PASS. |
| `process_total_commit_churn` | TCC | `sum(f_add_i) + sum(f_del_i)` | PASS-DERIVED. |
| `process_commit_churn_added` | CCA | `sum(f_add_i)` physical lines | PASS. |
| `process_commit_churn_deleted` | CCD | `sum(f_del_i)` physical lines | PASS. |
| `process_change_pattern_count` | CPC | Number of distinct UTC calendar `YYYY-MM` buckets containing touches | PASS: matches the released analyzer's change-pattern key. |
| `process_method_churn_added` | MCA | `sum(m_add_i)` physical entity lines | PASS. |
| `process_method_churn_deleted` | MCD | `sum(m_del_i)` physical entity lines | PASS. |
| `process_total_method_churn` | TMC | `MCA + MCD` | PASS-DERIVED. |
| `process_avg_method_loc_changes` | AMLC | `mean(m_add_i + m_del_i)` | PASS. |
| `process_max_method_loc_changes` | MMLC | `max(m_add_i + m_del_i)` | PASS. |
| `process_distinct_authors` | DA | `A`, after observation-revision `.mailmap` canonicalization | PASS-HARDENED: raw aliases and canonical IDs are retained as evidence. |
| `process_avg_developer_experience` | ADE | Mean of per-author `clip(.3*commit + .2*period + .2*recency + .2*method_churn + .1*file_churn,0,1)` scores | PASS-CORRECTED: released weights retained; all time components use `obs_time`, not extraction day. |
| `process_distinct_commit_names` | DCN | `N` distinct tracked SHAs | PASS-ALIAS: exact equality with TC is enforced. |
| `process_avg_commits_per_author` | ACA | `N / A` | PASS-DERIVED; null if `A=0`. |
| `process_avg_code_churn_per_author` | ACCA | `TMC / A` | PASS-CORRECTED: implements the intended per-author entity churn. The released analyzer's misnamed `TCC/N` value is preserved separately as `process_avg_code_churn_per_author_released`, with its own status, for prediction sensitivity. |

All averages use the physical-touch population rather than calendar commits
that changed only another entity. All compatibility equalities and sum
identities are enforced both in the extractor and the canonical consolidator.

## Status and provenance gate

Every canonical row contains one status for each of the 25 fields. A failed
history row contains no partial numeric process values. TMS alone may be null
with `statement_parse_incomplete`; author-dependent values alone may be null
when `.mailmap` syntax cannot be parsed authoritatively. Integrity failures
(entity-map hash/span mismatch, failed object materialization, unexpected
exception) prevent canonical publication. Non-exact canonical entity rows are
terminal `entity_map_not_exact` rows with explicit nulls.

Every row also binds these frozen policy IDs:

- `exact-observation-cutoff-reachable-dag-no-cross-cutoff-derivation-v2`
- `transparent-if-entity-matches-any-parent-else-first-parent-resolution`
- `same-identity-or-validated-rename-edge-fail-closed`
- `custom-first-parent-raw-tree-dag-unique-similarity-v3`
- `raw-git-bytes-sha256-utf8-surrogateescape-roundtrip`
- `distinct-ast-statement-spans-per-commit-v1`
- `bug-message-v1`

The six semantic policy columns are respectively
`process_history_scope_policy`, `process_merge_policy`,
`process_entity_lineage_policy`, `process_file_rename_policy`,
`process_source_bytes_policy`, and `process_tms_policy`. Rows additionally bind
`process_checkpoint_group_id`, `process_extractor_script_sha256`, and
`process_metric_contract_sha256`; the corresponding evidence transaction hashes
its complete row/evidence payload so a torn, stale, or modified checkpoint
cannot be resumed.

## Regression evidence

The focused suite covers all four languages, exact cutoffs, future-commit
exclusion, raw non-UTF-8 bytes, canonical-map failure, same-name
reintroduction, cross-name rejection, validated entity renames, custom file
rename walking without `--follow`, clean and conflict-resolution merges,
distinct-statement TMS, churn identities, mailmap aliases, checkpoints,
repository locks, production provenance, and fail-closed consolidation.

The frozen focused gate is:

```text
pytest -q tests/test_process_metrics.py \
  tests/test_process_metric_production.py \
  tests/test_consolidate_process_metrics.py
40 passed in 6.26s
```

The repository-wide compatibility run completed with 263 passing tests and one
failure in an independently owned static-extractor expectation (the extractor
returned the newer, more specific
`matched_identifier_only_code_conflict` status where that test still expected
`entity_evidence_conflict`). No process/history test failed.

Frozen implementation hashes:

| Artifact | SHA-256 |
|---|---|
| `scripts/process_metrics.py` | `8e0d3c229f030bfb8b373738efa5732754e9f1e18f430c82575e1501433bede7` |
| `config/process_metric_semantics.yaml` | `d3e4be119512b68f1368adb19e171bb1287b1b8b93bf860c0ff41e4c8c23ca3e` |
| `config/paper_metric_union.yaml` | `d1f42d46a0c8b7e09eac5970b4548e8f267562d23d5ff5134d9f30ff19635333` |
| `scripts/consolidate_process_metrics.py` | `c61165a93919898b96209588d99340d67db2aa93da437d3788f41363f985e621` |
| `scripts/benchmark_process_path_batches.py` | `83d5d344822499419509643d126cedbb83ed969cf8a14e39693654a3b8b682ed` |
| `scripts/validate_process_path_replay_equivalence.py` | `0ff3ceac2ba629c436616027edc56a42a38b4659a95ea19c1bdb855b202cc16b` |
| `scripts/run_process_metric_shards.py` | `04df3a09f553d49e888c64830823da4cebb873485365bb48554ee4acb9827095` |

Production extraction remains intentionally blocked until the complete,
hash-attested canonical faulty entity map exists and a benchmark generated by
the exact current code/semantics hashes approves the launch.
