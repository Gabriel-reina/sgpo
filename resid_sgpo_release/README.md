# SID-based policy optimization

[RESULTS.md](RESULTS.md) contains the RL comparisons, component ablations and SFT + RL results. The four SFT + RL tables follow the ablations; validation searches are linked below.

```text
resid_sgpo_release/
  README.md
  RESULTS.md
  data/
    industrial/{train,valid,test}.csv
    office/{train,valid,test}.csv
  reg4rec-style/
    industrial/
    office/
  tiger-style/
    industrial/
    office/
  sft+rl/
    reg4rec-style/
      industrial/
      office/
    tiger-style/
      industrial/
      office/
```

## Download resources

From the repository root, run `python setup_inputs.py --experiment sft-reg4rec-industrial` or choose another experiment with `--list`. Use `--purpose train` for shared data and the base checkpoint, or the default `--purpose evaluate` to include the six final weights.

## SFT + RL

| SID configuration | Dataset | w | Reproduction | VALID search | TEST results |
|---|---|---:|---|---|---|
| REG4Rec-style | Industrial | 0.3 | [README](sft+rl/reg4rec-style/industrial/README.md) | [Search](sft+rl/reg4rec-style/industrial/references/search.md) | [Results](sft+rl/reg4rec-style/industrial/references/results.md) |
| REG4Rec-style | Office | 0.3 | [README](sft+rl/reg4rec-style/office/README.md) | [Search](sft+rl/reg4rec-style/office/references/search.md) | [Results](sft+rl/reg4rec-style/office/references/results.md) |
| TIGER-style | Industrial | 1 | [README](sft+rl/tiger-style/industrial/README.md) | [Search](sft+rl/tiger-style/industrial/references/search.md) | [Results](sft+rl/tiger-style/industrial/references/results.md) |
| TIGER-style | Office | 1 | [README](sft+rl/tiger-style/office/README.md) | [Search](sft+rl/tiger-style/office/references/search.md) | [Results](sft+rl/tiger-style/office/references/results.md) |

The loss is SFT cross entropy + w policy loss + 0.001 reference KL. Four coefficient-based methods each search six configurations on seed42, selecting by final VALID NDCG@10 at600updates. All methods share the reward, rollout budget and optimizer settings within each configuration. Evaluation uses exact beam20.

SFT + RL reuses the existing shared CSVs, SID mappings and base checkpoints. Its six final method weights per configuration are stored in `sft+rl/{style}/{dataset}/checkpoints/seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt`. The package contains24 final RL weights. Each dataset README provides commands for training, searching and evaluating.

## RL experiments

Existing RL experiments remain in [reg4rec-style/industrial](reg4rec-style/industrial/README.md), [reg4rec-style/office](reg4rec-style/office/README.md), [tiger-style/industrial](tiger-style/industrial/README.md) and [tiger-style/office](tiger-style/office/README.md). Each includes its own training setup, search records, results and checkpoints.
