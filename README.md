# SGPO: Stable and Granular Policy Optimization

## Repository map

```text
SGPO/
├── README.md                          # navigation and checkpoint locations
├── LICENSE
├── sgpo_core/                         # policy-optimization core for SID models
│   ├── README.md
│   └── sgpo/rl.py                     # reward, GRPO, GSPO and SGPO objectives
├── resid_sgpo_release/                # SID-based RL experiments
│   ├── README.md                     # shared protocol and reproduction guide
│   ├── RESULTS.md                    # five-seed results for all six RL methods
│   ├── data/                         # shared TRAIN/VALID/TEST splits
│   │   ├── industrial/{train,valid,test}.csv
│   │   └── office/{train,valid,test}.csv
│   ├── reg4rec-style/                # backbone: parallel six-position SIDs
│   │   ├── industrial/               # Amazon Industrial_and_Scientific
│   │   └── office/                   # Amazon Office_Products
│   └── tiger-style/                  # backbone: serial four-position TIGER SIDs
│       ├── industrial/
│       └── office/
└── qgen_sgpo_release/                # Rec-R1-style query-generation experiments
    ├── README.md                     # environment, training and evaluation
    ├── qgen_sgpo/                    # policy objective and BM25 reward workers
    ├── examples/                     # method configs and launch scripts
    ├── data/                         # product corpus and train/valid/test JSONL
    ├── patches/                      # ROLL integration patch
    └── tools/                        # model download and environment checks
```

Each of the four leaf directories (`reg4rec-style` / `tiger-style` × `industrial` / `office`) is self-contained and follows the same layout:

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

## SID-based RL experiments

The SID-based comparison spans **two backbones × two datasets**: for each of the **REG4Rec-style parallel six-position** and **TIGER-style serial four-position** SID families we run both Amazon **Industrial_and_Scientific** and **Office_Products**, giving four independent configurations.

Within every configuration we compare **six RL methods** — GRPO, GSPO, **SGPO**, GRPO-S, GTPO and AEPO — under an identical supervised initialization, reward, rollout and optimization protocol. Every method with tunable coefficients (SGPO, GRPO-S, GTPO and AEPO) is grid-searched over six coefficient settings on seed42 VALID overall exact NDCG@10 at step600; the selected coefficients are frozen and reported on TEST across seeds 42–46, together with best-versus-runner-up paired two-sided t-tests. GRPO and GSPO are evaluated at their fixed common settings. Full numbers are in [`resid_sgpo_release/RESULTS.md`](resid_sgpo_release/RESULTS.md).

## Checkpoint locations

The SID-based release contains **28 `.pt` files**: one supervised base and six final seed42 RL models for each of the four configurations. Each shipped RL checkpoint is the actual 600-step model used in the five-seed comparison.

| Experiment | Shipped starting weights | Shipped final RL weights | Newly trained checkpoints |
|---|---|---|---|
| REG4Rec-style / Industrial | `resid_sgpo_release/reg4rec-style/industrial/checkpoints/base/gr.pt` | `resid_sgpo_release/reg4rec-style/industrial/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt` | the directory passed to `train.py --output` |
| REG4Rec-style / Office | `resid_sgpo_release/reg4rec-style/office/checkpoints/base/gr.pt` | `resid_sgpo_release/reg4rec-style/office/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt` | the directory passed to `train.py --output` |
| TIGER-style / Industrial | `resid_sgpo_release/tiger-style/industrial/checkpoints/base/gr.pt` | `resid_sgpo_release/tiger-style/industrial/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt` | the directory passed to `train.py --output` |
| TIGER-style / Office | `resid_sgpo_release/tiger-style/office/checkpoints/base/gr.pt` | `resid_sgpo_release/tiger-style/office/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt` | the directory passed to `train.py --output` |
| Rec-R1-style | base model path set by `QGEN_PRETRAIN` | trained model directories selected in the evaluation command | `qgen_sgpo_release/checkpoints/<exp_name>/checkpoint-599/` |

From any leaf directory, the command `python train.py --method sgpo --seed 42 --output runs/sgpo-seed42` saves `sgpo-step100.pt` through `sgpo-step600.pt`, `sgpo-best.pt`, validation metrics and training logs under that output directory. The comparison uses `sgpo-step600.pt`. Only seed42 writes checkpoint files; all five seeds retain logs, validation histories and `test-final600.json`.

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
