# Validation parameter search

Each of SGPO, GRPO-S, GTPO and AEPO receives six settings on seed42. Select overall exact VALID NDCG@10 at the fixed600-step checkpoint. Freeze coefficients before TEST evaluation across seeds42–46. GRPO and GSPO retain the shared training settings.

| Method | Coefficient | VALID NDCG@10 | Selected |
|---|---:|---:|---|
| SGPO | 1 | 0.165361182 |  |
| SGPO | 2 | 0.167126746 |  |
| SGPO | 2.5 | 0.168068112 | Yes |
| SGPO | 3 | 0.167355969 |  |
| SGPO | 4 | 0.167520314 |  |
| SGPO | 5 | 0.166711695 |  |
| GRPO-S | 0 | 0.165572046 |  |
| GRPO-S | 0.1 | 0.165648346 |  |
| GRPO-S | 0.25 | 0.165619199 |  |
| GRPO-S | 0.5 | 0.165971082 | Yes |
| GRPO-S | 0.75 | 0.165729663 |  |
| GRPO-S | 1 | 0.165572317 |  |
| GTPO | 0 | 0.165572046 |  |
| GTPO | 0.1 | 0.165687339 | Yes |
| GTPO | 0.25 | 0.165518984 |  |
| GTPO | 0.5 | 0.165391220 |  |
| GTPO | 0.75 | 0.165416531 |  |
| GTPO | 1 | 0.165461543 |  |
| AEPO | 0 | 0.165354544 |  |
| AEPO | 0.1 | 0.165355911 |  |
| AEPO | 0.2 | 0.165354163 |  |
| AEPO | 0.3 | 0.165410782 |  |
| AEPO | 0.5 | 0.165903690 | Yes |
| AEPO | 0.75 | 0.165838160 |  |
