# Original human audit: exact counts for all languages

The metric is the agreement between the campaign classification and the adjudicated human reference reported in the thesis. The deterministic route checks the correspondence with the source annotation; it is not a second, independent semantic interpretation.

| Language | All cases | Text route | Deterministic route |
|---|---:|---:|---:|
| C/C++ | 97/119 (81.51%) | 97/119 (81.51%) | N/A (0 cases) |
| Java | 122/146 (83.56%) | 122/146 (83.56%) | N/A (0 cases) |
| Python | 123/135 (91.11%) | 49/61 (80.33%) | 74/74 (100.00%) |
| Total | 342/400 (85.50%) | 268/326 (82.21%) | 74/74 (100.00%) |

The counts are exact integers. Percentages are ratios rounded to two decimal places. For Python, the text-route detail is (123 - 74)/(135 - 74) = 49/61. For C/C++ and Java, all cases follow the text route; the deterministic route does not apply, which is different from zero agreement.

## Detail by assigned class: data availability

| Language | Assigned class | Agreement |
|---|---|---:|
| C/C++ | Residual | N/A; 46 cases |
| C/C++ | Non-residual | N/A; 73 cases |
| Java | Residual | N/A; 76 cases |
| Java | Non-residual | N/A; 70 cases |
| Python | Residual | 74/74 (100.00%) |
| Python | Non-residual | 49/61 (80.33%) |

N/A means that the human numerator is missing: the cell size is known, but its agreement is not. No hypothetical allocation of errors is reported as a result. The human confusion matrices by fault type, and the corresponding precision, recall, and macro-F1, cannot be reconstructed for any of the three languages from the available aggregates alone.

## Provenance

The agreement counts come from the human account in the thesis, confirmed by the author. The cell composition uses only the metadata of the archived sample with seed 2026080804; its identity with the reported human sample is the explicit assumption already documented in `human_summary.json`. The totals by language and route match exactly. No agent decisions and no decisions of the new AI audit are used. No human result is replaced or imputed.
