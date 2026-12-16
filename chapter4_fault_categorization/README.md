# Chapter 4: Categorizing Residual Faults

`codebook.json` defines the two facets, fault type and security relevance, with their categories and decision rules. The prompts and the guided-decoding schema are generated from it.

## `ledger/`

`fault_type_ledger.jsonl` holds the frozen classification ledger of the study population. The population has 5,568 fixing commits: all 568 eligible C/C++ residual commits and 1,000 commits in each other language and lifecycle cell. The file contains the 3,568 records that do not come from the restricted pools: 568 C/C++ residual, 1,000 Java residual, 1,000 Python residual, and 1,000 Python non-residual. Each record carries:

- `review_user`: the evidence packet that the classifier received;
- `fault_type` and `security`: the label, confidence, and supporting verbatim quote;
- `mechanism_route` and `security_route`: whether a label comes from text classification or from an inherited ODC mechanism.

`records.csv` maps every `record_id` to its project, fixing commit, function, and path. Email addresses in the evidence text are masked as `<email>`; `prompt_sha256` refers to the original packets.

## `pipeline/`

| Files | Role |
|---|---|
| `extract_evidence.py`, `fetch_commit_evidence.py`, `merge_commit_evidence.py` | Build the evidence records and recover full commit and issue or pull-request text |
| `distill.py`, `taxonomy_keywords.py` | Evidence-distillation heuristic that produces the packets |
| `build_prompts.py`, `run_labeling.py`, `classify_all_records.py`, `start_classification.sh`, `slurm/` | Model-assisted classification |
| `agent_batch.py`, `agent_protocol.md` | File-based annotation batches |
| `validate_classified_records.py`, `audit_tools.py` | Mechanical checks, such as verbatim quotes and label vocabulary |
| `mechanism_remediation.py`, `mechanism_consensus_remediation.py`, `mechanism_audit.py` | Consensus remediation campaign |
| `iid_validation.py`, `adjudicated_validation.py`, `remediation_validation.py` | Sampling, adjudication, and scoring of the archived validation labels |
| `semantic_packet_audit.py` | Evidence-packet audits |
| `taxonomy_analysis.py`, `report_labels.py` | Composition analysis and reports |

## `validation/`

| Folder | Content |
|---|---|
| `classification/` | Consensus campaign of the frozen ledger, which compares two blinded classification passes and adjudicates their disagreements, and the archived adjudicated labels of the 400 audited records. Chapter 4 uses these labels in the sensitivity analysis to alternative audit labels (RQ2): their aggregate agreement reproduces the reported audit totals, although individual decisions need not match the human adjudication |
| `packet_audit_development/`, `packet_audit_confirmatory/` | Development and confirmatory audits of whether the evidence packets retain the information needed for the classification decisions (RQ1): protocol, sample, decisions, and report |
| `human_audit_metrics/` | Exact counts and rates derived from the aggregate results of the human validation reported in Chapter 4 (RQ1), including the agreement by language and annotation route |

Aggregate files cover the complete samples. Row-level files omit the records drawn from the restricted pools: for example, 257 of the 400 validation records remain.

## `analysis/`

`composition/` holds the fault-type and security composition by language and lifecycle class. `robustness/` holds the leave-one-project-out, minimum category-switch, and project-bootstrap diagnostics. `dependence/` holds the joint project bootstrap, which gives simultaneous intervals for the category shares while accounting for project clustering.

## `security/`

`zero_day_release_evidence/` holds the zero-day release-evidence catalogue: candidate CVEs from the ex-zero-day collection and the in-the-wild tracker, their affected-version evidence, and the scripts that build and verify the catalogue from public sources. `subclass_overlay/` relates security-relevant faults to vulnerability records and NVD affected-version statements.
