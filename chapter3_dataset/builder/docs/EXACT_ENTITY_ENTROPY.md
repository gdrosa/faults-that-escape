# Exact-entity entropy

`scripts/entropy_metrics_exact_sources.py` is the only entropy producer accepted
by final assembly. The earlier artifact under `data/interim/entropy_metrics/`
preserves the published fold assignment, but its snippet-trained models and
scores are interim evidence and are never read by this stage.

For each side, the stage consumes the post-selection canonical source table.
It accepts a row only when selection is uniquely exact, the source is a full
file at a local immutable locator, the file bytes reproduce their SHA-256 and
size, and the parser-recorded entity byte span reproduces its entity SHA-256.
All other rows remain null with the precise failed prerequisite in the status
column. It does not fall back to `faulty_code` or `fixed_code` from the ledger.

The repository-disjoint assignment in
`data/interim/entropy_metrics/fold_assignments.parquet` is hash-frozen by
`config/final_dataset_assembly.yaml`. For each language and fold, a fresh KenLM
model is trained only from eligible exact fixed entities outside the held-out
fold, then the faulty and fixed exact entities in that fold are scored. The
model, corpus hash, query evidence, prepared exact-entity table, and both
canonical source inputs are all content-bound in manifests.

Literal normalization is language-aware. Java text blocks and C/C++ raw or
encoding-prefixed strings are replaced atomically, so quote/comment markers in
literal bodies cannot leak into the corpus; physical newline boundaries remain
intact. The manifest also binds the Python/package installation records, KenLM
executables, pinned Boost files, and resolved shared libraries. Missing scores
carry null diagnostics rather than zero-like OOV counts.

Final assembly independently recomputes preparation and fold identities from
the current implementation hashes, exact prepared-file hashes, frozen held-out
row IDs, protocol parameters, and runtime record. A partial `--language` run
must use explicit non-canonical output and manifest paths and is never accepted
as the canonical artifact.

After both canonical source selections are complete, run:

```bash
python scripts/entropy_metrics_exact_sources.py
```

The final outputs are
`data/processed/canonical_entropy_metrics.parquet` and
`manifests/canonical_entropy_metrics.json`; resumable preparation and fold
artifacts live under `data/production/entropy_exact_sources/`.
