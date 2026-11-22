# Validation parameter search

Each of SGPO, GRPO-S, GTPO and AEPO receives six settings on seed42. Select overall exact VALID NDCG@10 at the fixed600-step checkpoint. Freeze coefficients before TEST evaluation across seeds42–46. GRPO and GSPO retain the shared training settings.

| Method | Coefficient | VALID NDCG@10 | Selected |
|---|---:|---:|---|
| SGPO | 1 | 0.091676525 |  |
| SGPO | 2 | 0.092594226 | Yes |
| SGPO | 2.5 | 0.092251931 |  |
| SGPO | 3 | 0.092263997 |  |
| SGPO | 4 | 0.092450835 |  |
| SGPO | 5 | 0.092334611 |  |
| GRPO-S | 0 | 0.092058996 |  |
| GRPO-S | 0.1 | 0.092078690 |  |
| GRPO-S | 0.25 | 0.092150206 |  |
| GRPO-S | 0.5 | 0.091985579 |  |
| GRPO-S | 0.75 | 0.092103292 |  |
| GRPO-S | 1 | 0.092329719 | Yes |
| GTPO | 0 | 0.092058996 | Yes |
| GTPO | 0.1 | 0.092044287 |  |
| GTPO | 0.25 | 0.091963834 |  |
| GTPO | 0.5 | 0.091944768 |  |
| GTPO | 0.75 | 0.091930249 |  |
| GTPO | 1 | 0.091857719 |  |
| AEPO | 0 | 0.091661228 |  |
| AEPO | 0.1 | 0.091873453 |  |
| AEPO | 0.2 | 0.092034432 |  |
| AEPO | 0.3 | 0.091904636 |  |
| AEPO | 0.5 | 0.092284743 |  |
| AEPO | 0.75 | 0.092323139 | Yes |
