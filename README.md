# SGPO: Stable and Granular Policy Optimization

## Public Implementation and Experimental Setup

The SID construction and GR backbone code used in the paper comes from our commercial production system, which serves a substantial share of live traffic and contributes materially to business revenue. We therefore cannot release that code. We release the core SGPO algorithm and provide a separate public implementation: we train SIDs from item embeddings released by MiniOneRec and use a small, standard Transformer encoder–decoder as the GR backbone. The release includes training and evaluation scripts and experiment records, with data and model checkpoints available through the download tool.

### Public experiments

All methods share the same initialization, reward, sampling procedure, and training budget. Each method requiring coefficient tuning receives six configurations. We select the configuration with the highest validation NDCG@10 and freeze it for TEST. The main RL comparison reports five random seeds. Additional SFT + RL experiments report seed42.

For AEPO, GTPO, and GRPO-S, we retain each method’s core advantage-weighting rule and apply it within the same SID-generation training loop, with shared SID-specific handling. This lets us directly compare different advantage-weighting mechanisms in GR.

To keep the experiments inexpensive to run, the public implementation performs one optimizer update per freshly sampled rollout batch. At the time of that update, the current policy is identical to the sampling policy, so both token-level and sequence-level importance ratios equal one. Under our implementation, GRPO and GSPO consequently have the same policy gradient, which explains their similar results and gradient curves.

These experiments focus on token-level advantage reshaping. Replacing SGPO’s sequence ratio with token ratios also gives the same policy gradient under this protocol, so we do not run a redundant ablation. SAPO, which focuses on soft gating of importance ratios, is not included in this comparison. Reusing each rollout batch for multiple updates would provide a more informative setting for comparing ratio-based mechanisms.

All RL methods start from the same supervised checkpoint and are compared under shared training conditions. We also release the common initialization so that users can evaluate it directly or use it for further training.

### Differences from production training

Our production recommender uses a parameter-server (PS)-worker architecture: parameter servers hold large embedding tables, while GPU workers train the model. GR generates candidates through large-beam tree search, making rollout refresh expensive. Production training therefore reuses precomputed trajectories and their old-policy log-probabilities across multiple updates. Compared with LLM RL setups that refresh rollouts frequently, this allows a larger gap to develop between the current and sampling policies.

As training proceeds, the current policy moves away from the policy that generated the trajectories. A token with a very small old-policy probability can then acquire a large token-level importance ratio, giving individual positions excessive update weights. We observed pronounced gradient spikes and fluctuations with GRPO in production training. This motivated SGPO’s use of a sequence-level ratio, which shares an update weight across the trajectory.

SID retrieval also differs from ordinary text generation. Beam search retains only a small set of item paths. Confident tokens on positive-advantage trajectories need reinforcement, while confident tokens on negative-advantage trajectories need stronger penalties. SGPO therefore combines the sequence-level ratio with token-level advantage reshaping based on confidence and the sign of the trajectory advantage.

Adaptive scaling controls the magnitude of this reshaping, while annealing reduces its strength later in training. Production runs differ from the public experiments in training duration, data scale, and model initialization, and these conditions affect the benefits of each mechanism. The smaller Amazon datasets and shorter runs provide an accessible setting for evaluating and reproducing SGPO.

## Download code, data and checkpoints

```bash
git clone --depth 1 https://github.com/Gabriel-reina/sgpo.git
cd sgpo
python setup_inputs.py
```

The Git checkout contains code, configurations and experiment records. Data and model weights are downloaded separately, with fixed SHA-256 checksums. Choose only the experiment you want:

```bash
python setup_inputs.py --experiment rl-reg4rec-industrial
python setup_inputs.py --experiment rl-tiger-office
```

For training, download the dataset and common base checkpoint:

```bash
python setup_inputs.py --experiment rl-reg4rec-industrial --purpose train
```

Use `--all` to download all released resources. `--check` verifies the requested files without downloading them.

## SID-based RL experiments

The SID-based comparison spans **two backbones × two datasets**: for each of the **REG4Rec-style parallel six-position** and **TIGER-style serial four-position** SID families we run both Amazon **Industrial_and_Scientific** and **Office_Products**, giving four independent configurations.

Within every configuration we compare **six RL methods** — GRPO, GSPO, **SGPO**, GRPO-S, GTPO and AEPO — under an identical supervised initialization, reward, rollout and optimization protocol. Every method with tunable coefficients (SGPO, GRPO-S, GTPO and AEPO) is grid-searched over six coefficient settings on seed42 VALID overall exact NDCG@10 at step600; the selected coefficients are frozen and reported on TEST across seeds 42–46, together with best-versus-runner-up paired two-sided t-tests. GRPO and GSPO are evaluated at their fixed common settings. Full numbers are in [`resid_sgpo_release/RESULTS.md`](resid_sgpo_release/RESULTS.md).

## Repository map

```text
SGPO/
├── README.md
├── LICENSE
├── tools/                         # resource downloads and checksums
├── tests/                         # resource-download tests
├── sgpo_core/                     # core policy objectives
├── resid_sgpo_release/
│   ├── README.md
│   ├── RESULTS.md                 # RL comparisons, ablations and SFT + RL
│   ├── data/                      # shared CSVs, restored by the downloader
│   ├── reg4rec-style/
│   │   ├── industrial/
│   │   └── office/
│   ├── tiger-style/
│   │   ├── industrial/
│   │   └── office/
│   └── sft+rl/
│       ├── reg4rec-style/{industrial,office}/
│       └── tiger-style/{industrial,office}/
└── qgen_sgpo_release/
    ├── README.md
    ├── qgen_sgpo/
    ├── examples/
    ├── data/                      # JSONL files, restored by the downloader
    ├── patches/
    └── tools/
```

Each original RL directory (`reg4rec-style` / `tiger-style` × `industrial` / `office`) uses the layout below. SFT + RL directories reuse the shared data, SID mappings and base weights; see their dataset READMEs.

```text
industrial/ or office/
  README.md
  train.py / tune.py / run_all.py
  evaluate.py / statistics.py / verify.py
  rollout.py / objectives.py / entropy_objectives.py
  runtime.py / config.json / requirements.txt
  data/                               # configuration-specific SID mapping
  resid_gr/                           # Transformer GR and exact retrieval
  checkpoints/
    base/gr.pt                        # shared supervised initialization
    seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt
    index.json                        # weight hashes and selected coefficients
  references/                         # VALID searches, selected parameters, per-seed TEST and statistics
  tests/
```

## Checkpoint locations

Run the download command for the selected RL experiment before evaluation. The commands restore weights to the paths below.

The original RL checkpoint downloads contain **28 `.pt` files**: one supervised base and six final seed42 RL models for each of the four configurations. Each released RL checkpoint is the actual 600-step model used in the five-seed comparison.

| Experiment | Starting-weight paths | Final-weight paths | Newly trained checkpoints |
|---|---|---|---|
| REG4Rec-style / Industrial | `resid_sgpo_release/reg4rec-style/industrial/checkpoints/base/gr.pt` | `resid_sgpo_release/reg4rec-style/industrial/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt` | the directory passed to `train.py --output` |
| REG4Rec-style / Office | `resid_sgpo_release/reg4rec-style/office/checkpoints/base/gr.pt` | `resid_sgpo_release/reg4rec-style/office/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt` | the directory passed to `train.py --output` |
| TIGER-style / Industrial | `resid_sgpo_release/tiger-style/industrial/checkpoints/base/gr.pt` | `resid_sgpo_release/tiger-style/industrial/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt` | the directory passed to `train.py --output` |
| TIGER-style / Office | `resid_sgpo_release/tiger-style/office/checkpoints/base/gr.pt` | `resid_sgpo_release/tiger-style/office/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt` | the directory passed to `train.py --output` |
| Rec-R1-style | base model path set by `QGEN_PRETRAIN` | trained model directories selected in the evaluation command | `qgen_sgpo_release/checkpoints/<exp_name>/checkpoint-599/` |

From any leaf directory, the command `python train.py --method sgpo --seed 42 --output runs/sgpo-seed42` saves `sgpo-step100.pt` through `sgpo-step600.pt`, validation metrics and training logs under that output directory. The comparison uses `sgpo-step600.pt`. Only seed42 writes checkpoint files; all five seeds retain logs, validation histories and `test-final600.json`.

## Additional experiment: SFT + RL

SFT + RL adds supervised cross entropy to the policy objective. These seed42 experiments use w=0.3 for REG4Rec-style and w=1 for TIGER-style. Reproduction commands, validation searches and TEST results are linked from [the ReSID guide](resid_sgpo_release/README.md#additional-experiment-sft--rl). The four tables follow the RL comparisons and component ablations in [RESULTS.md](resid_sgpo_release/RESULTS.md). Final weights are restored to `resid_sgpo_release/sft+rl/{style}/{dataset}/checkpoints/seed42/`.

## Start here

SID-based experiments first:

- SID-based experiments: [`resid_sgpo_release/README.md`](resid_sgpo_release/README.md).
- Five-seed results: [`resid_sgpo_release/RESULTS.md`](resid_sgpo_release/RESULTS.md).
- REG4Rec-style Industrial: [reproduction](resid_sgpo_release/reg4rec-style/industrial/README.md) · [VALID search](resid_sgpo_release/reg4rec-style/industrial/references/search.md) · [results](resid_sgpo_release/reg4rec-style/industrial/references/results.md).
- REG4Rec-style Office: [reproduction](resid_sgpo_release/reg4rec-style/office/README.md) · [VALID search](resid_sgpo_release/reg4rec-style/office/references/search.md) · [results](resid_sgpo_release/reg4rec-style/office/references/results.md).
- TIGER-style Industrial: [reproduction](resid_sgpo_release/tiger-style/industrial/README.md) · [VALID search](resid_sgpo_release/tiger-style/industrial/references/search.md) · [results](resid_sgpo_release/tiger-style/industrial/references/results.md).
- TIGER-style Office: [reproduction](resid_sgpo_release/tiger-style/office/README.md) · [VALID search](resid_sgpo_release/tiger-style/office/references/search.md) · [results](resid_sgpo_release/tiger-style/office/references/results.md).

Then the rest of the release:

- Core algorithm: [`sgpo_core/README.md`](sgpo_core/README.md).
- Rec-R1 experiments: [`qgen_sgpo_release/README.md`](qgen_sgpo_release/README.md).

## Git history

Use `git clone --depth 1 https://github.com/Gabriel-reina/sgpo.git` for a lightweight checkout. Data and weights are no longer tracked in the current tree; older commits remain available. Download resources with `setup_inputs.py`.

## Acknowledgements

We gratefully acknowledge the following open-source projects, which this release benefits from:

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
