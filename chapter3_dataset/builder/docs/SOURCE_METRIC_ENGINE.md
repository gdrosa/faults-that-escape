# Custom source-metric engine

`scripts/custom_static_metrics.py` is the authoritative within-file source
metric pass. It uses Python `ast`/`tokenize` and the `tree-sitter-cpp` and
`tree-sitter-java` grammars. It does not import a proprietary analyzer, open
one of its databases, or copy a released source-metric value.

The metric inventory comes from `config/paper_metric_union.yaml`; executable
semantics that the papers left implicit are frozen in
`config/source_metric_semantics.yaml`. The program refuses to start if its
implemented function, file, and class column set differs from the contract.

## Input contract

Accepted files are JSONL, CSV, and Parquet. Every row should contain `row_id`,
`language`, an entity name, and one of:

- an embedded full file: `faulty_file_source`, `file_source`, `full_source`,
  `source_text`, or `source_code`;
- a local full-file cache reference: `source_file`, `source_path`,
  `cache_path`, `source_cache_path`, `cached_source_path`, or
  `faulty_source_path`;
- an entity fallback: `faulty_code`, `entity_source`, or `snippet`.

The fixed side has corresponding `fixed_file_source`, `fixed_full_source`,
`file_source_fixed`, `fixed_source_file`, `fixed_source_path`,
`fixed_cache_path`, `fixed_source_cache_path`, `fixed_cached_source_path`, and
`fixed_code` inputs and is selected with `--source-side fixed`.
The repository-materialization status uses experiment-relative `cache_path`
values such as `cache/source_files/...`; those are resolved against this
experiment directory and the absolute resolved path is emitted as
`source_input_locator`.

An entity fallback can populate function metrics, but its file and class
metrics are always null with `source_scope_insufficient`. A full file is
required for those scopes. Source retrieval is deliberately outside this
program; no network downloader is hidden in the metric pass.

Entity matching is exact and evidence ordered. Fully qualified names and
enclosing classes take priority, followed by exact comment-free token equality
and then a unique simple name. Duplicate remaining candidates produce
`ambiguous_entity`; candidate order and fuzzy similarity are never used.
For Java and C++, artifact callable signatures are stripped and omitted
package/namespace prefixes are reconciled only as exact dot-component suffixes
of the parsed identity. The enclosing class must satisfy that same suffix rule:
an outer-class hint never authorizes selecting a nested-class method.
If ordinary Java token matching fails because a released snippet collapsed
inter-token whitespace, a Java-only recovery removes comments and whitespace
outside literals from both the snippet and candidate. String, character, and
text-block contents remain exact, all name/class evidence remains mandatory,
and exactly one candidate must match. This recovery is not applied to C/C++.

The output distinguishes three evidence tiers. `matched_exact` in a full file
is the sole canonical entity binding and the only tier eligible for project,
process-history, or entropy joins. `artifact_snippet_metrics_only` independently
parses the side-specific released snippet and, only on a clean unique exact
match, retains function metrics with `_artifact_snippet` column statuses and
separate snippet hashes/spans; it never supplies class or project metrics.
`matched_identifier_only_code_conflict` is a Java sensitivity tier for one
declaration selected by exact requested class/name in a clean full-file parse
despite contradictory snippet code. Its within-file values carry
`_identifier_only_code_conflict` statuses and a separate evidence span/hash;
canonical `matched_entity_*` fields remain null. Full-file file metrics are
independent of all three entity tiers.

## Output and resumption

Example smoke run:

```bash
python scripts/custom_static_metrics.py \
  --input data/interim/source_record_ledger.parquet \
  --output-dir data/interim/source_metric_shards \
  --limit 100 --shard-size 25
```

Outputs are atomic `part-NNNNNN.jsonl` shards. Each row contains every source
metric column, `metric_status_map`, `family_status_map`, entity-match evidence,
parser status, source locator/hash/byte size, and deterministic matched-entity
line/UTF-8-byte spans and SHA-256. Those compact fields let downstream entropy
passes recover the exact entity without duplicating full source text. A run
manifest hashes the input, both contracts, the
implementation, every new shard, and records parser/runtime versions.
Non-exact tiers additionally carry explicit `function_metric_evidence_tier`,
`file_metric_evidence_tier`, `class_metric_evidence_tier`, and
`exact_entity_downstream_eligibility` fields. Their separate snippet/evidence
spans are never aliases of `matched_entity_*`.

`--resume` is on by default. Existing shards are reused only when their
manifest has the same input hash, source side, contract hashes, and
implementation hash. This prevents a changed extractor from being silently
mixed with old results. Use a new empty output directory for a changed run.

Validate shards with:

```bash
python scripts/validate_static_metric_shards.py \
  data/interim/source_metric_shards \
  --report results/validation/source_metric_shards.json
```

The validator checks schema/status completeness, no numeric substitution for
missing metrics, applicability, NPATH/log identities, Halstead identities,
statement bounds, nonnegative counts, duplicate row sides, matched-entity
span/hash coherence, and the boundary between within-file and project-index metrics.

## Deliberate project-index boundary

For an exact full-source entity, the within-file pass leaves the following
authoritative columns null until a whole-project index at the same repository
revision is available. Non-exact tiers are terminally ineligible and carry an
explicit exact-full-source-binding-required status instead:

- `product_fan_in`, `product_fan_out`, and `product_componentreuse`;
- `class_countdeclmethodall`, `class_countclassderived`,
  `class_countclasscoupled`, `class_maxinheritancetree`.

It emits syntactic callees and immediate-base/local-member diagnostics, but
does not place these lower bounds into the authoritative project-wide columns.
The exact-revision pass implements `product_componentreuse` for all three
languages as repeated incoming resolved call/reference sites. This is a
documented cross-language operationalization of the
[official SciTools C/C++ definition](https://docs.scitools.com/metrics/ComponentReuse.html)
needed to reproduce the union of the papers; fan-in remains distinct callers.

## Tests

`tests/test_custom_static_metrics.py` uses Python, Java, C++, and C fixtures. It
covers exact and ambiguous matching, component-boundary package/namespace
suffixes, literal-safe Java artifact whitespace recovery, duplicate and
nested-class rejection, qualified-class selection, an out-of-class
C++ definition, direct class metrics, NPATH/cyclomatic behavior, base-10 path
logging, language/scope applicability, parse failure nulls, cache-path input,
fixed-side matching and cache input, compact entity spans/hashes, candidate-safe
resume IDs, atomic shards, provenance, validation, and strict resumption.
