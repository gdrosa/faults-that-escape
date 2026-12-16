# Understanding Faults That Escape: thesis material

Data and code produced for the PhD thesis *Understanding Faults That Escape: Characterization, Prediction, and Emulation of Residual Software Defects* (Giuseppe De Rosa, IMT School for Advanced Studies Lucca, PhD Program in Cybersecurity, 2026).

Residual faults escape pre-release verification and are found after a release. This repository holds the material produced specifically for Chapters 3 to 5 of the thesis: the integration ledger and population builder, the fault-type labels with their codebook and evidence packets, the zero-day release-evidence catalogue, and the re-analysis scripts and outputs. Appendix A of the thesis lists the artifacts of every chapter.

## Contents

| Folder | Thesis chapter | Content |
|---|---|---|
| [`chapter3_dataset/`](chapter3_dataset/) | 3, Dataset | Source record ledger integrating the source collections; population builder and metric extractors |
| [`chapter4_fault_categorization/`](chapter4_fault_categorization/) | 4, Categorizing Residual Faults | Codebook, labeling pipeline, frozen fault-type and security labels with evidence packets, validation and robustness analyses, security analyses, zero-day release-evidence catalogue |
| [`chapter5_characterization_prediction/`](chapter5_characterization_prediction/) | 5, Characterizing and Predicting Residual Faults | Prediction within represented projects, under class imbalance, and on external benchmarks, with the controls added during the thesis revision |

Each folder has a README that describes its files.

## Related artifacts

The thesis also uses material released with its publications.

| Artifact | Location | Access |
|---|---|---|
| PyResBugs | [dessertlab/PyResBugs](https://github.com/dessertlab/PyResBugs) | Open |
| Escaped-bug study, C/C++ and Java | [10.5281/zenodo.19251318](https://doi.org/10.5281/zenodo.19251318) | Open |
| Residual-prediction study, Python | [10.5281/zenodo.17816714](https://doi.org/10.5281/zenodo.17816714) | Open |
| Complete C/C++ and Java non-residual pools | [10.5281/zenodo.21771968](https://doi.org/10.5281/zenodo.21771968) | Restricted while the associated paper is under revision |
| BugGen replication package (Chapter 6) | [10.5281/zenodo.19814625](https://doi.org/10.5281/zenodo.19814625) | Restricted while the associated paper is under revision |

## What is withheld

Material that belongs to papers under revision is not redistributed here: the BugGen fault-injection material of Chapter 6, and every row drawn from the complete C/C++ and Java non-residual pools. Consequently:

- the source record ledger omits the 142,254 pool rows, whose counts remain in `chapter3_dataset/ledger/source_ledger_counts.csv`;
- the fault-type ledger and the row-level validation files omit the 2,000 C/C++ and Java non-residual records sampled from the pools;
- the prediction folders contain code and aggregate results, but not the row-level training and test populations, which include pool rows.

Aggregate result files (counts, agreement, effect sizes, model metrics) cover the complete study populations. The withheld rows are available on request, as are the restricted records.

## Running the tests

Run `pytest` from the repository root or from any folder; the tests were run with Python 3.13 and pytest 9, with the packages that each folder's code imports. Tests that read withheld rows, namely the prediction cohorts and the complete Chapter 4 validation sample, are skipped with that reason, as is one Chapter 3 test that hashes the source papers of the analysis protocol; [`conftest.py`](conftest.py) lists them.

Some scripts and configuration files refer to the author's workspace through absolute or workspace-relative paths, and rerunning a complete stage requires its inputs. The archive paths of `chapter5_characterization_prediction/revision_controls/run_prediction.py` and `chapter5_characterization_prediction/imbalance_control/run_ablation.py` are adapted to this layout so that their tests run.

## Licenses

Code is released under the MIT License ([LICENSE](LICENSE)). Data and documentation are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Records derived from third-party sources, such as commit messages, issue reports, and vulnerability feeds, remain subject to the terms of those sources.

## Citation

See [CITATION.cff](CITATION.cff).
