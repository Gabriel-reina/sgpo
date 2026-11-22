# SID-based policy optimization

[Five-seed results](RESULTS.md) summarizes all six RL methods for both SID families and both datasets. Each dataset directory contains independent code, fixed inputs, validation searches, five-seed TEST results, statistics and seed42 model weights.

```text
resid_sgpo_release/
  README.md
  RESULTS.md
  LICENSE
  reg4rec-style/
    industrial/
    office/
  tiger-style/
    industrial/
    office/
```

## Experiments

| SID family | Dataset | Reproduction | VALID search | Five-seed TEST and statistics |
|---|---|---|---|---|
| Parallel six-position | Industrial | [README](reg4rec-style/industrial/README.md) | [Search](reg4rec-style/industrial/references/search.md) | [Results](reg4rec-style/industrial/references/results.md) |
| Parallel six-position | Office | [README](reg4rec-style/office/README.md) | [Search](reg4rec-style/office/references/search.md) | [Results](reg4rec-style/office/references/results.md) |
| Serial TIGER four-position | Industrial | [README](tiger-style/industrial/README.md) | [Search](tiger-style/industrial/references/search.md) | [Results](tiger-style/industrial/references/results.md) |
| Serial TIGER four-position | Office | [README](tiger-style/office/README.md) | [Search](tiger-style/office/references/search.md) | [Results](tiger-style/office/references/results.md) |

## Shared protocol

Methods:GRPO,GSPO,SGPO,GRPO-S,GTPO,AEPO. Each tuned method receives six coefficient settings on seed42 VALID overall exact NDCG@10 at step600. Freeze the selected settings for TEST on seeds42–46. Eight unrestricted autoregressive samples per request,temperature1,batch32,one update per rollout,lr1e-5,KL.001,clip.1,gradient clipping.5. Evaluation uses exact beam20. Paired two-sided t-tests use the five matched seeds,df4,unadjusted p<.05.

Parallel SIDs use the correct-position fraction as reward. TIGER SIDs use (correct first-three-token count + fully correct four-token indicator)/4; SGPO,GRPO-S,GTPO,AEPO reshape only the first three semantic positions and keep the original sequence advantage at the suffix. GRPO and GSPO retain their standard objectives. The collision suffix is a group-local identifier, so an equal suffix across different semantic paths is not semantic evidence.

## Dataset files and checkpoints

Shared split files are stored once per dataset:

```text
data/
  industrial/{train,valid,test}.csv
  office/{train,valid,test}.csv
```

Each CSV contains `user_id`, `history_item_id` and `item_id`; SID mappings remain local to each configuration. Each of the four leaf directories has the following layout:

```text
industrial/ or office/
  README.md
  train.py / tune.py / run_all.py
  evaluate.py / statistics.py / verify.py
  rollout.py / objectives.py / entropy_objectives.py
  runtime.py / config.json / requirements.txt
  data/                              # configuration-specific SID mapping
  resid_gr/                          # Transformer GR and retrieval
  checkpoints/
    base/gr.pt                       # shared initialization
    seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt
    index.json                       # weight hashes and coefficients
  references/
    search.md                        # all24VALID trials per dataset/SID family
    validation_search.json
    selected_parameters.json
    results.md                       # per-seed results,mean±SD,t and p
    statistics.json
    expected_metrics.json
    seed42/ ... seed46/               # logs,VALID histories,TEST metrics
  tests/
```

Only seed42 final RL weights and each shared initialization are shipped:28checkpoint files in total. Other seeds retain logs and metrics. Fresh training writes weights only for seed42.

From the selected leaf directory:

```bash
python -m pip install -r requirements.txt
python verify.py
python -m unittest discover -s tests
python evaluate.py --all --split test --output runs/evaluation
python statistics.py --output runs/reference-statistics
python tune.py --output runs/search --workers 4
python run_all.py --selection runs/search/selected_parameters.json --output runs/final --workers 4
python statistics.py --runs runs/final --output runs/statistics
```
