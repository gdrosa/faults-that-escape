# Chapter 5: Characterizing and Predicting Residual Faults

Each folder holds code, protocol, and aggregate results of one prediction setting. Row-level training and test populations are not included because they contain rows of the restricted C/C++ and Java pools.

| Folder | Setting |
|---|---|
| `represented_projects/` | Prediction within represented projects, the primary RQ4 experiment. `report_v1/` has the results and the LaTeX tables; `final_v1/` and `refine_v1/` have the model-selection grids. `README.md` qualifies the interpretation of the archived results, and `ARCHIVE_README.md` documents the original run |
| `imbalance_control/` | Class-imbalance control on the broader reconstructed populations, with unweighted, class-weighted, and balanced training against constant baselines |
| `external_benchmarks/heuristic_transfer/` | Transfer of the published residuality heuristic and models to the ManyBugs and Defects4J catalogues. `results/replay/` has the labeled benchmark cases and their metrics |
| `external_benchmarks/supervised_adaptation/` | Generalization to external benchmarks and target-supervised adaptation |
| `revision_controls/` | Controls added during the thesis revision: fold-isolated and fixed-policy replays of the represented-project experiment, and the same-collection control (`within_collection.py`) |
| `tables/` | `prepare_review.py` renders the chapter tables from these outputs. `render_receipt.json` records the SHA-256 digest of every input |

The characterization summaries behind RQ1 to RQ3 (PCA, distribution comparisons, and entropy) are not part of this release. Their digests are listed in `tables/render_receipt.json`, and their values are reported in the thesis.
