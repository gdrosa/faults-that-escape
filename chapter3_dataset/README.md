# Chapter 3: Dataset

## `ledger/`

`source_record_ledger.parquet` is the integration ledger. It has one row per function-level record of the source collections, with the record's source, lifecycle label, label status, repository, fixing commit, file, and function. It contains 152,097 of the 294,351 ledger rows. The 142,254 rows of the restricted C/C++ and Java non-residual pools are withheld. The faulty and fixed code bodies are omitted because the source packages provide them. The `faulty_code_sha256` and `fixed_code_sha256` columns verify the recovered bodies.

| `source_corpus` | Language | Rows | Source | Included |
|---|---|---:|---|---|
| `python_pyresbugs_public` | Python | 5,006 | PyResBugs | Yes |
| `python_historical_comparison` | Python | 134,016 | Residual-prediction study, comparison pool | Yes |
| `python_released_predictor` | Python | 4,505 | Residual-prediction replication package | Yes |
| `python_bugsinpy_external` | Python | 505 | BugsInPy labels of the residual-prediction study | Yes |
| `cpp_dsn_residual` | C/C++ | 4,010 | Escaped-bug study, post-release records | Yes |
| `cpp_released_nonresidual_sample_only` | C/C++ | 10 | Escaped-bug study, pre-release sample | Yes |
| `cpp_local_nonresidual_candidates` | C/C++ | 70,426 | Complete non-residual pool | No |
| `java_dsn_residual` | Java | 3,097 | Escaped-bug study, post-release records | Yes |
| `java_released_nonresidual_sample_only` | Java | 948 | Escaped-bug study, pre-release sample | Yes |
| `java_local_nonresidual_candidates` | Java | 71,828 | Complete non-residual pool | No |

`source_ledger_counts.csv` gives the row counts of all corpora, including the withheld ones, by residuality and label status. `observation_population_counts.csv` gives the counts after records that describe the same function change are merged into observations.

## `builder/`

The population builder and the metric extractors. Key entry points in `scripts/`:

| Script | Role |
|---|---|
| `inventory_populations.py` | Inventories the source collections and their expected sizes |
| `build_source_ledger.py` | Builds the source record ledger |
| `build_source_requests.py`, `download_faulty_sources.py`, `materialize_repositories.py`, `resolve_sources_from_repositories.py`, `finalize_fixed_source_resolution.py` | Recover the faulty and fixed source files |
| `issue_lifecycle_metrics.py` | Links fixes to issues and measures issue lifecycles |
| `build_observation_ledger.py` | Merges records into observations |
| `custom_static_metrics.py`, `process_metrics.py`, `entropy_metrics.py`, `entropy_metrics_exact_sources.py` | Product, process, and entropy metric extractors |
| `assemble_final_datasets.py`, `validate_final_datasets.py`, `final_artifact_audit.py` | Assembly, validation, and audit of the metric views |
| `run_full_population_analysis.py` | Characterization and prediction on the assembled views |

`config/` holds the frozen contracts, such as the metric union and the analysis protocol. `docs/` holds the workspace documentation; start from `docs/README.md` and `docs/METRIC_PRODUCTION_RUNBOOK.md`. `tests/` holds the unit tests. The shell scripts orchestrate long runs on the author's machines, and the absolute paths in `config/` refer to the author's workspace.
