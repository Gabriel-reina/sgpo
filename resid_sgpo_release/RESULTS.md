# Five-seed RL results

Overall TEST results with exact item matching, beam20 and600updates. Each entry is mean ± sample standard deviation over seeds42–46. HR is percent; NDCG and MRR are raw values. Best mean values within each configuration are bold. Four methods each search six coefficient settings on seed42 VALID NDCG@10; selected coefficients are fixed across the five TEST runs.

## REG4Rec-style six-position parallel SID — Industrial

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO | 9.190382 ± 0.045746 | 11.696448 ± 0.052669 | 13.518641 ± 0.075458 | 0.068882 ± 0.000165 | 0.077140 ± 0.000289 | 0.081772 ± 0.000325 | 0.061114 ± 0.000204 | 0.064612 ± 0.000267 | 0.065898 ± 0.000274 |
| GSPO | 9.190382 ± 0.045746 | 11.692036 ± 0.054037 | 13.518641 ± 0.075458 | 0.068880 ± 0.000169 | 0.077123 ± 0.000302 | 0.081764 ± 0.000333 | 0.061112 ± 0.000207 | 0.064603 ± 0.000274 | 0.065890 ± 0.000280 |
| SGPO | **9.918376 ± 0.072498** | **12.812707 ± 0.080150** | **15.305537 ± 0.120224** | **0.072898 ± 0.000329** | **0.082368 ± 0.000336** | **0.088717 ± 0.000372** | **0.064052 ± 0.000252** | **0.068027 ± 0.000250** | **0.069793 ± 0.000244** |
| GRPO-S | 9.384514 ± 0.126343 | 11.921465 ± 0.173424 | 13.920141 ± 0.255844 | 0.070208 ± 0.000859 | 0.078547 ± 0.001062 | 0.083617 ± 0.001278 | 0.062244 ± 0.000767 | 0.065765 ± 0.000870 | 0.067166 ± 0.000928 |
| GTPO | 9.335981 ± 0.091491 | 11.886168 ± 0.153950 | 13.818663 ± 0.177583 | 0.069986 ± 0.000761 | 0.078377 ± 0.000968 | 0.083272 ± 0.001008 | 0.062107 ± 0.000707 | 0.065653 ± 0.000795 | 0.067003 ± 0.000801 |
| AEPO | 9.296272 ± 0.045746 | 11.797926 ± 0.066913 | 13.637767 ± 0.095397 | 0.069357 ± 0.000403 | 0.077583 ± 0.000467 | 0.082266 ± 0.000607 | 0.061407 ± 0.000460 | 0.064881 ± 0.000490 | 0.066184 ± 0.000540 |

[Validation searches](reg4rec-style/industrial/references/search.md) · [Per-seed results and paired tests](reg4rec-style/industrial/references/results.md)

## REG4Rec-style six-position parallel SID — Office

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO | 9.934238 ± 0.079060 | 12.412659 ± 0.103776 | 15.392520 ± 0.105792 | 0.082760 ± 0.000672 | 0.090882 ± 0.000662 | 0.098444 ± 0.000668 | 0.077268 ± 0.000642 | 0.080683 ± 0.000620 | 0.082772 ± 0.000615 |
| GSPO | 9.926017 ± 0.075508 | 12.408549 ± 0.090049 | 15.392520 ± 0.105792 | 0.082683 ± 0.000686 | 0.090819 ± 0.000671 | 0.098392 ± 0.000679 | 0.077191 ± 0.000672 | 0.080613 ± 0.000654 | 0.082706 ± 0.000644 |
| SGPO | **10.402795 ± 0.055143** | **12.786683 ± 0.036762** | **15.737772 ± 0.090049** | **0.085280 ± 0.000520** | **0.092948 ± 0.000489** | **0.100437 ± 0.000426** | **0.079082 ± 0.000579** | **0.082224 ± 0.000558** | **0.084293 ± 0.000528** |
| GRPO-S | 10.098644 ± 0.062671 | 12.581176 ± 0.118412 | 15.462392 ± 0.077713 | 0.083709 ± 0.000335 | 0.091806 ± 0.000396 | 0.099103 ± 0.000189 | 0.077984 ± 0.000260 | 0.081367 ± 0.000234 | 0.083375 ± 0.000175 |
| GTPO | 10.098644 ± 0.062671 | 12.581176 ± 0.118412 | 15.462392 ± 0.077713 | 0.083709 ± 0.000335 | 0.091806 ± 0.000396 | 0.099103 ± 0.000189 | 0.077984 ± 0.000260 | 0.081367 ± 0.000234 | 0.083375 ± 0.000175 |
| AEPO | 10.032881 ± 0.071781 | 12.515413 ± 0.074097 | 15.487053 ± 0.053590 | 0.083334 ± 0.000546 | 0.091435 ± 0.000390 | 0.098978 ± 0.000374 | 0.077699 ± 0.000503 | 0.081086 ± 0.000412 | 0.083171 ± 0.000405 |

[Validation searches](reg4rec-style/office/references/search.md) · [Per-seed results and paired tests](reg4rec-style/office/references/results.md)

## TIGER-style four-position serial SID — Industrial

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO | 9.799250 ± 0.100369 | 11.758218 ± 0.067995 | 14.436356 ± 0.081951 | 0.082135 ± 0.001056 | 0.088408 ± 0.000925 | 0.095150 ± 0.000780 | 0.076903 ± 0.001120 | 0.079456 ± 0.001063 | 0.081291 ± 0.001020 |
| GSPO | 9.794838 ± 0.104642 | 11.753805 ± 0.068707 | 14.440768 ± 0.080453 | 0.082120 ± 0.001076 | 0.088395 ± 0.000938 | 0.095160 ± 0.000793 | 0.076896 ± 0.001129 | 0.079451 ± 0.001066 | 0.081293 ± 0.001021 |
| SGPO | **9.984558 ± 0.124402** | **11.992058 ± 0.063556** | **14.718729 ± 0.083130** | **0.083496 ± 0.000576** | **0.089955 ± 0.000379** | **0.096814 ± 0.000413** | **0.078101 ± 0.000463** | **0.080749 ± 0.000412** | **0.082613 ± 0.000417** |
| GRPO-S | 9.883080 ± 0.066181 | 11.780278 ± 0.058366 | 14.520185 ± 0.092811 | 0.082769 ± 0.000601 | 0.088851 ± 0.000646 | 0.095767 ± 0.000642 | 0.077462 ± 0.000633 | 0.079941 ± 0.000672 | 0.081834 ± 0.000668 |
| GTPO | 9.874255 ± 0.074157 | 11.837635 ± 0.103001 | 14.542246 ± 0.130884 | 0.082675 ± 0.000821 | 0.088960 ± 0.000920 | 0.095771 ± 0.000731 | 0.077373 ± 0.000858 | 0.079930 ± 0.000904 | 0.081784 ± 0.000834 |
| AEPO | 9.869843 ± 0.109860 | 11.736157 ± 0.054037 | 14.529009 ± 0.063556 | 0.082595 ± 0.000888 | 0.088595 ± 0.000723 | 0.095632 ± 0.000709 | 0.077272 ± 0.000842 | 0.079727 ± 0.000787 | 0.081647 ± 0.000783 |

[Validation searches](tiger-style/industrial/references/search.md) · [Per-seed results and paired tests](tiger-style/industrial/references/results.md)

## TIGER-style four-position serial SID — Office

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO | 11.541307 ± 0.065955 | 13.444307 ± 0.076066 | 15.898068 ± 0.045024 | 0.097341 ± 0.000210 | 0.103481 ± 0.000247 | 0.109674 ± 0.000204 | 0.091319 ± 0.000165 | 0.093844 ± 0.000196 | 0.095539 ± 0.000189 |
| GSPO | 11.541307 ± 0.065955 | 13.444307 ± 0.076066 | 15.902178 ± 0.042117 | 0.097356 ± 0.000207 | 0.103497 ± 0.000235 | 0.109699 ± 0.000168 | 0.091339 ± 0.000129 | 0.093866 ± 0.000157 | 0.095562 ± 0.000144 |
| SGPO | **12.055076 ± 0.018381** | **13.793670 ± 0.064005** | **16.247431 ± 0.051582** | **0.100369 ± 0.000210** | **0.105969 ± 0.000380** | **0.112186 ± 0.000332** | **0.093663 ± 0.000268** | **0.095961 ± 0.000337** | **0.097674 ± 0.000316** |
| GRPO-S | 11.582409 ± 0.095952 | 13.477189 ± 0.036762 | 15.959721 ± 0.098129 | 0.097620 ± 0.000349 | 0.103742 ± 0.000259 | 0.109996 ± 0.000282 | 0.091557 ± 0.000258 | 0.094081 ± 0.000261 | 0.095786 ± 0.000233 |
| GTPO | 11.574188 ± 0.085230 | 13.497739 ± 0.039530 | 15.992602 ± 0.088869 | 0.097595 ± 0.000367 | 0.103802 ± 0.000222 | 0.110078 ± 0.000290 | 0.091554 ± 0.000281 | 0.094108 ± 0.000247 | 0.095814 ± 0.000247 |
| AEPO | 11.545417 ± 0.086460 | 13.518290 ± 0.080122 | 15.959721 ± 0.053590 | 0.097361 ± 0.000343 | 0.103738 ± 0.000252 | 0.109885 ± 0.000113 | 0.091332 ± 0.000181 | 0.093962 ± 0.000122 | 0.095636 ± 0.000064 |

[Validation searches](tiger-style/office/references/search.md) · [Per-seed results and paired tests](tiger-style/office/references/results.md)

## SGPO component ablations — REG4Rec-style, Industrial

Overall TEST results, seed 42, 600 updates, exact item matching and beam 20. HR is percent; NDCG and MRR are raw values.

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGPO | **9.971321** | 12.883300 | 15.199647 | **0.073187** | **0.082695** | 0.088602 | **0.064266** | **0.068245** | **0.069892** |
| w/o exploitation | 9.574233 | 12.199426 | 14.692257 | 0.068791 | 0.077493 | 0.083862 | 0.059776 | 0.063491 | 0.065275 |
| w/o exploration | 3.309067 | 7.985881 | 10.324289 | 0.019673 | 0.034547 | 0.040545 | 0.015339 | 0.021341 | 0.023034 |
| w/o stability control | 9.949261 | 12.795058 | 15.133466 | 0.072108 | 0.081536 | 0.087456 | 0.062913 | 0.066936 | 0.068565 |
| w/o annealing | 9.883080 | **12.905361** | **15.332010** | 0.072613 | 0.082520 | **0.088657** | 0.063806 | 0.067976 | 0.069660 |

SGPO achieves the best result on 6 of 9 metrics.

**Ablation definitions.** w/o exploitation restores the uniform sequence advantage for positive-advantage trajectories; w/o exploration does so for negative-advantage trajectories. w/o stability control fixes the adaptive reshaping scale to λ=1. w/o annealing holds the reshaping bound at its initial value, c=4, throughout training.

**Sequence ratio.** For fast, lightweight training, each freshly sampled rollout batch receives one optimizer update; current and sampling policies therefore coincide when the loss is evaluated, making sequence- and token-ratio SGPO updates gradient-equivalent under this implementation. Industrial GR training can instead reuse each rollout batch for multiple optimizer updates, allowing importance ratios to depart from one and making sequence-level ratio control consequential.

**Training scale.** Adaptive scaling is designed to regulate token-level reshaping magnitude, while annealing progressively reduces reshaping over training. These mechanisms are motivated by long training horizons, large interaction corpora and strongly initialized industrial recommenders; the short Amazon training setup may attenuate their benefits.
