# SGPO

**English** · [简体中文](README.zh-CN.md)

## Public implementation and production training

The SID construction and generative recommendation (GR) backbone code used in the paper comes from our production recommender. That system serves a substantial share of live traffic and is an important source of company revenue, so we cannot release those two parts of the codebase.

To make SGPO reproducible and easier to build on, we release experiment code, results, and model checkpoints. For SID-based recommendation, we train SIDs from MiniOneRec’s public item embeddings and use a lightweight Transformer encoder–decoder. We compare RL methods across SID configurations and datasets and include component ablations and SFT + RL experiments. We also evaluate SGPO on Rec-R1 query generation for document retrieval to test how it transfers beyond SID-based recommendation. The experiment links below lead to results and reproduction instructions.

Production training uses a PS-worker architecture and wide-beam search. Generating rollouts is expensive, so each batch can be reused for multiple updates. That is where we observed gradient spikes with GRPO. The public implementation runs the same type of SID retrieval task with a smaller model and a simpler training loop.

[sgpo_core](sgpo_core/) · Reusable SGPO algorithm code for sequence-level ratios, advantage reshaping, and stability control.

## Shallow clone and resources

```sh
git clone --depth 1 https://github.com/Gabriel-reina/sgpo.git
cd sgpo
```

Retrieve large-SID inputs and archived weights as needed using the [download instructions](resid_sgpo_release/large-sid/industrial/README.md). Run `python setup_inputs.py --help` for other experiment resources.

## Main results from the public repository

### Industrial · Large-SID REG4Rec

TEST scores (%) for the released checkpoints. See the [full three-run report and statistical tests](resid_sgpo_release/large-sid/industrial/REG4Rec-RESULTS.md).

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrain | 9.5081 | 12.3759 | 14.6702 | 7.0239 | 7.9587 | 8.5416 | 6.1924 | 6.5824 | 6.7441 |
| GRPO | 9.2433 | 12.1112 | 14.3393 | 7.0085 | 7.9439 | 8.5102 | 6.2545 | 6.6453 | 6.8025 |
| GSPO | 8.7580 | 11.2067 | 12.5524 | 6.7020 | 7.5041 | 7.8514 | 6.0067 | 6.3437 | 6.4429 |
| GRPO-S | 9.3316 | 12.0450 | 14.3614 | 7.0568 | 7.9449 | 8.5372 | 6.2916 | 6.6644 | 6.8306 |
| GTPO | 9.3095 | 12.1112 | 14.3393 | 6.9982 | 7.9115 | 8.4789 | 6.2214 | 6.6026 | 6.7605 |
| AEPO | 9.2654 | 12.0891 | 14.2731 | 7.0066 | 7.9301 | 8.4862 | 6.2460 | 6.6333 | 6.7880 |
| SAPO | 8.7801 | 11.2067 | 12.5303 | 6.7087 | 7.5034 | 7.8448 | 6.0085 | 6.3424 | 6.4399 |
| SGPO | **9.7507** | **12.7068** | **15.3320** | **7.1796** | **8.1272** | **8.7882** | **6.3214** | **6.7077** | **6.8879** |

#### Component ablations

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGPO | **9.7507** | **12.7068** | 15.3320 | **7.1796** | **8.1272** | **8.7882** | **6.3214** | **6.7077** | **6.8879** |
| w/o exploitation | 9.3095 | 12.0891 | 14.0084 | 7.0063 | 7.9272 | 8.4193 | 6.2295 | 6.6224 | 6.7612 |
| w/o exploration | 8.0521 | 9.9713 | 11.1185 | 6.1791 | 6.8135 | 7.1051 | 5.5405 | 5.8101 | 5.8911 |
| w/o stability control | 8.9345 | 11.6920 | 13.7216 | 6.5474 | 7.4509 | 7.9666 | 5.7493 | 6.1293 | 6.2723 |
| w/o annealing | 9.5522 | 12.5303 | **15.5747** | 6.9149 | 7.8707 | 8.6348 | 6.0335 | 6.4239 | 6.6308 |
| w/o sequence ratio | 9.3316 | 12.1994 | 14.6481 | 6.9466 | 7.8816 | 8.5031 | 6.1460 | 6.5363 | 6.7083 |
| With entropy | 8.8021 | 11.3170 | 12.6406 | 6.6975 | 7.5210 | 7.8614 | 5.9865 | 6.3323 | 6.4289 |

#### Sequence-ratio controls

SGPO leads all three controls on all nine metrics. [Full results](resid_sgpo_release/large-sid/industrial/REG4Rec-RESULTS.md#sequence-ratio-controls) [Reproduce and download checkpoints](resid_sgpo_release/large-sid/industrial/README.md#reg4rec-sequence-ratio-controls).

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGPO | **9.7507** | **12.7068** | **15.3320** | **7.1796** | **8.1272** | **8.7882** | **6.3214** | **6.7077** | **6.8879** |
| GRPO-S + sequence ratio | 8.9786 | 11.5597 | 13.0377 | 6.7814 | 7.6243 | 8.0046 | 6.0416 | 6.3943 | 6.5023 |
| GTPO + sequence ratio | 8.9345 | 11.4053 | 12.8833 | 6.7647 | 7.5740 | 7.9533 | 6.0332 | 6.3732 | 6.4804 |
| AEPO + sequence ratio | 8.8904 | 11.3391 | 12.6848 | 6.7140 | 7.5185 | 7.8679 | 5.9802 | 6.3196 | 6.4205 |

Under the public training setup, adding sequence ratios to GRPO-S, GTPO, and AEPO yields no consistent gain. In our PS-worker production setup, we observed gradient spikes with token-level ratios. However, the public ablation shows why the sequence ratio still matters for SGPO itself: replacing it with token-level ratios lowers all nine metrics.

#### How SGPO differs from existing RL methods

1. **RL training commonly encourages exploration. SGPO treats advantages asymmetrically: positive advantages encourage exploitation, and negative advantages encourage exploration.** Entropy-guided methods such as GTPO, GRPO-S, and AEPO use entropy to allocate update weight and guide exploration. SGPO handles positive- and negative-advantage paths differently. It reinforces high-confidence tokens on positive paths to exploit choices that worked, and penalizes high-confidence tokens on negative paths to give alternatives a chance to enter the beam.
2. **Entropy is commonly used to guide exploration in RL, but SGPO uses the selected token’s log probability instead of entropy to reshape advantages.** GTPO, GRPO-S, and AEPO use entropy to measure uncertainty over the token distribution. SID beam search ranks paths by the accumulated log probabilities of the selected tokens. Two distributions with the same entropy can give the chosen token very different probabilities, so SGPO uses that token’s log probability to redistribute advantage.
3. **Token-level ratios are common in RL. SGPO uses a sequence-level ratio while retaining token-level advantages.** GRPO-style methods compute a ratio per token. GSPO uses a sequence-level ratio and a sequence-level advantage. SGPO shares one ratio across the path and assigns different advantages to its tokens. This controls the update weight for the complete SID while giving specific feedback to the decisions that affect beam ranking.

The ablations support SGPO’s component choices. Full SGPO achieves the best results on most metrics across multiple runs, with gains from each component varying by metric.


### Rec-R1

Mean scores over four runs at step 599. [Rec-R1](qgen_sgpo_release/README.md)

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO | **0.11827** | 0.14817 | **0.17658** | 0.08619 | 0.09574 | 0.10298 | 0.07548 | 0.07935 | 0.08136 |
| GSPO | 0.11562 | 0.14701 | 0.17624 | 0.08211 | 0.09221 | 0.09970 | 0.07092 | 0.07505 | 0.07716 |
| SGPO | 0.11822 | **0.14855** | 0.17437 | **0.08807** | **0.09783** | **0.10441** | **0.07800** | **0.08200** | **0.08383** |

## Experiment index

### Core experiments: results and reproduction

- **Large-SID REG4Rec RL** · [Industrial results](resid_sgpo_release/large-sid/industrial/REG4Rec-RESULTS.md) · [Run and restore checkpoints](resid_sgpo_release/large-sid/industrial/README.md#reg4rec)
- **Large-SID TIGER RL** · [Industrial results](resid_sgpo_release/large-sid/industrial/TIGER-RESULTS.md) · [Reproduction](resid_sgpo_release/large-sid/industrial/README.md#tiger)
- **Rec-R1** · [Results](qgen_sgpo_release/README.md#results-four-seeds-step599-val-4532) · [Reproduction](qgen_sgpo_release/README.md#reproduction)

### Other experiments: results and reproduction

- **REG4Rec backbone-depth robustness** · [Results](resid_sgpo_release/large-sid/industrial/backbone-depth/RESULTS.md) · [Reproduction and optional checkpoints](resid_sgpo_release/large-sid/industrial/backbone-depth/README.md)

- **Small-SID REG4Rec RL** · Industrial [results](resid_sgpo_release/reg4rec-style/industrial/references/results.md) / [reproduction](resid_sgpo_release/reg4rec-style/industrial/README.md) · Office [results](resid_sgpo_release/reg4rec-style/office/references/results.md) / [reproduction](resid_sgpo_release/reg4rec-style/office/README.md) · [Industrial ablations](resid_sgpo_release/RESULTS.md#sgpo-component-ablations--reg4rec-style-industrial)
- **Small-SID TIGER RL** · Industrial [results](resid_sgpo_release/tiger-style/industrial/references/results.md) / [reproduction](resid_sgpo_release/tiger-style/industrial/README.md) · Office [results](resid_sgpo_release/tiger-style/office/references/results.md) / [reproduction](resid_sgpo_release/tiger-style/office/README.md)
- **Small-SID REG4Rec SFT + RL** · Industrial [results](resid_sgpo_release/sft%2Brl/reg4rec-style/industrial/references/results.md) / [reproduction](resid_sgpo_release/sft%2Brl/reg4rec-style/industrial/README.md) · Office [results](resid_sgpo_release/sft%2Brl/reg4rec-style/office/references/results.md) / [reproduction](resid_sgpo_release/sft%2Brl/reg4rec-style/office/README.md)
- **Small-SID TIGER SFT + RL** · Industrial [results](resid_sgpo_release/sft%2Brl/tiger-style/industrial/references/results.md) / [reproduction](resid_sgpo_release/sft%2Brl/tiger-style/industrial/README.md) · Office [results](resid_sgpo_release/sft%2Brl/tiger-style/office/references/results.md) / [reproduction](resid_sgpo_release/sft%2Brl/tiger-style/office/README.md)

## Checkpoints and downloads

| Experiment | Available checkpoints | Download |
|---|---|---|
| Large-SID REG4Rec · Industrial | 37: one starting model, 21 RL models, 15 ablations. The main branch includes 12 key result checkpoints. | Shallow clone for main-branch weights. [Asset-branch commands](resid_sgpo_release/large-sid/industrial/README.md) for the rest. |
| Large-SID TIGER · Industrial | 22 models, including one starting model and 21 RL models. | [Asset-branch commands](resid_sgpo_release/large-sid/industrial/README.md) |
| Small-SID REG4Rec · Industrial | 13: one shared starting model, six RL models, six SFT + RL models. | `python setup_inputs.py --experiment rl-reg4rec-industrial` · `python setup_inputs.py --experiment sft-reg4rec-industrial` |
| Small-SID REG4Rec · Office | 13: one shared starting model, six RL models, six SFT + RL models. | `python setup_inputs.py --experiment rl-reg4rec-office` · `python setup_inputs.py --experiment sft-reg4rec-office` |
| Small-SID TIGER · Industrial | 13: one shared starting model, six RL models, six SFT + RL models. | `python setup_inputs.py --experiment rl-tiger-industrial` · `python setup_inputs.py --experiment sft-tiger-industrial` |
| Small-SID TIGER · Office | 13: one shared starting model, six RL models, six SFT + RL models. | `python setup_inputs.py --experiment rl-tiger-office` · `python setup_inputs.py --experiment sft-tiger-office` |
| Rec-R1 | Data, run code, and results. Set `QGEN_PRETRAIN` to the starting model. Training writes `checkpoint-599`. | [Rec-R1 setup](qgen_sgpo_release/README.md#reproduction) |

The SID experiments provide **111 checkpoints** in total. Run `python setup_inputs.py --list` to list the existing download targets.

## Acknowledgements

We gratefully acknowledge the following open-source projects, which this release benefits from:

- [Rec-R1](qgen_sgpo_release/) provided the foundation for the query-generation experiments.
- [ROLL](https://github.com/alibaba/ROLL): an efficient and user-friendly scaling library for reinforcement learning with large language models.
- [MiniOneRec](https://github.com/AkaliKong/MiniOneRec): an open-source framework for scaling generative recommendation.
- [ReSID](https://github.com/FuCongResearchSquad/ReSID): a recommendation-native semantic ID framework for recsys-native encoding and semantic quantization.

## Citation

If you find our work useful, please cite:

```bibtex
@inproceedings{
zou2026stable,
title={Stable and Granular Policy Optimization for Generative Recommendation},
author={Muyu Zou and Haibo Xing and Hao Deng and Zhezheng Hao and Jinxin Hu and Jiawei Chen and Yun Chen and Yu Zhang and Xiaoyi Zeng},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=KqTAFaifPA}
}
```
