# SID-based policy optimization

The main experiments compare six RL methods—GRPO, GSPO, SGPO, GRPO-S, GTPO and AEPO—across two SID configurations and two datasets. [RESULTS.md](RESULTS.md) presents the five-seed RL comparisons and component ablations, followed by additional SFT + RL results.

## RL experiments

All methods share the starting checkpoint, reward, sampling procedure and training budget within each configuration. SGPO, GRPO-S, GTPO and AEPO each search six coefficient settings on seed42 VALID NDCG@10 at step600. The selected settings are evaluated on TEST across seeds42–46, with means, sample standard deviations and paired tests.

| SID configuration | Dataset | Reproduction | VALID search | Five-seed TEST and statistics |
|---|---|---|---|---|
| REG4Rec-style, parallel six-position | Industrial | [README](reg4rec-style/industrial/README.md) | [Search](reg4rec-style/industrial/references/search.md) | [Results](reg4rec-style/industrial/references/results.md) |
| REG4Rec-style, parallel six-position | Office | [README](reg4rec-style/office/README.md) | [Search](reg4rec-style/office/references/search.md) | [Results](reg4rec-style/office/references/results.md) |
| TIGER-style, serial four-position | Industrial | [README](tiger-style/industrial/README.md) | [Search](tiger-style/industrial/references/search.md) | [Results](tiger-style/industrial/references/results.md) |
| TIGER-style, serial four-position | Office | [README](tiger-style/office/README.md) | [Search](tiger-style/office/references/search.md) | [Results](tiger-style/office/references/results.md) |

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

From the repository root, run `python setup_inputs.py --experiment rl-reg4rec-industrial` or choose another experiment with `--list`. Use `--purpose train` for shared data and the base checkpoint, or the default `--purpose evaluate` to include the six final weights.

## Additional experiment: SFT + RL

| SID configuration | Dataset | w | Reproduction | VALID search | TEST results |
|---|---|---:|---|---|---|
| REG4Rec-style | Industrial | 0.3 | [README](sft+rl/reg4rec-style/industrial/README.md) | [Search](sft+rl/reg4rec-style/industrial/references/search.md) | [Results](sft+rl/reg4rec-style/industrial/references/results.md) |
| REG4Rec-style | Office | 0.3 | [README](sft+rl/reg4rec-style/office/README.md) | [Search](sft+rl/reg4rec-style/office/references/search.md) | [Results](sft+rl/reg4rec-style/office/references/results.md) |
| TIGER-style | Industrial | 1 | [README](sft+rl/tiger-style/industrial/README.md) | [Search](sft+rl/tiger-style/industrial/references/search.md) | [Results](sft+rl/tiger-style/industrial/references/results.md) |
| TIGER-style | Office | 1 | [README](sft+rl/tiger-style/office/README.md) | [Search](sft+rl/tiger-style/office/references/search.md) | [Results](sft+rl/tiger-style/office/references/results.md) |

The loss is SFT cross entropy + w policy loss + 0.001 reference KL. These seed42 experiments use the same six-setting validation search and exact beam20 evaluation. They reuse the shared CSVs, SID mappings and base checkpoints; final weights are in `sft+rl/{style}/{dataset}/checkpoints/seed42/`. Each dataset README provides the commands and complete records.
