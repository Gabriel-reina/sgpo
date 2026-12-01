# Industrial: six-method policy optimization

From the repository root, download this experiment with:

```bash
python setup_inputs.py --experiment rl-reg4rec-industrial
```

Use `--purpose train` to download only the shared data and base weights.


The Amazon Industrial_and_Scientific experiment uses a Transformer encoder–decoder with fixed parallel6×16 SIDs. Six advantage/policy objectives share the same initialization, reward, rollout and common training settings. Four method-specific coefficients are selected by six-setting VALID searches; the main comparison reports TEST results over seeds42–46 at600updates.

## Install and verify

```bash
python -m pip install -r requirements.txt
python verify.py
python -m unittest discover -s tests
```

Reference runtime: Python3.9, PyTorch2.8.0, NumPy2.0.2, SciPy1.13.1; CPU FP32. Inputs resolve relative to this dataset directory.

## Evaluate the six seed42 checkpoints

```bash
python evaluate.py --all --split test --output runs/evaluation
python statistics.py --output runs/reference-statistics
```

The evaluator checks all generated metrics against `references/expected_metrics.json` for TEST. Main tables report overall exact HR/NDCG/MRR@5/10/20 on 4533TEST requests. Exact/partial matching, all/head/tail groups, accuracy and coverage at1/5/10/20/50/100/200 are also retained. The shipped RL weights are actual600-step seed42models.

## Train with selected coefficients

```bash
python train.py --method sgpo --seed 42 --output runs/seed42-sgpo --evaluate-test
python run_all.py --output runs/final --workers 3
python statistics.py --runs runs/final --output runs/final-statistics
```

Methods: `grpo`, `gspo`, `sgpo`, `gtpo`, `grpo_s`, `aepo`. Defaults use this dataset's selected coefficients from `config.json`. `run_all.py` trains all30method/seed combinations and evaluates TEST at the final600-step model. Only seed42writes checkpoint files; all seeds save training logs, validation histories and `test-final600.json`.

## Reproduce the six-setting searches

```bash
python tune.py --output runs/search --workers 3
python run_all.py --selection runs/search/selected_parameters.json --output runs/selected-final --workers 3
python statistics.py --runs runs/selected-final --output runs/selected-statistics
```

`tune.py` trains six coefficient settings per tuned method using seed42 and evaluates VALID only. It selects the largest overall exact NDCG@10 at step600; ties within1e-12 prefer the configured reference coefficient, then the smaller value. SGPO searches initial c={1, 2, 2.5, 3, 4, 5}; GRPO-S and GTPO alpha={0, 0.1, 0.25, 0.5, 0.75, 1}; AEPO alpha={0, 0.1, 0.2, 0.3, 0.5, 0.75}. GRPO and GSPO keep fixed common settings. `--coefficient` on `train.py` is initial c for SGPO and alpha for entropy-based objectives.

Selected coefficients: SGPO c=4; GRPO-S alpha=0.75; GTPO alpha=0; AEPO alpha=0.75.

## Shared settings

Each update uses32TRAIN requests and8autoregressive current-policy samples per request at temperature1, with repeated sequences retained and no catalog constraint during sampling. Reward is the correct-position fraction. Advantages are standardized within each request; one optimizer update follows each rollout batch. AdamW uses lr1e-5,20-step warmup, cosine600,weight_decay0,clip0.1,KL0.001against the fixed supervised model, and gradient clipping0.5. Dropout is disabled. Evaluation uses legal beam20. Partial matching ranks by minimum Hamming distance, earliest supporting beam and item ID. Frequency groups use TRAIN target counts: tail1–6,middle7–11,head≥12,zero separate.

## Results and files

`references/search.md` lists all24VALID trials and the selected coefficients. `references/results.md` contains every seed, mean±sample standard deviation, and best-versus-runner-up two-sided paired t-tests across five matched seeds,df4,unadjusted p<0.05. `references/statistics.json` stores numeric statistics. `references/expected_metrics.json` and `references/seed*/` contain full TEST metrics and validation histories.

```text
industrial/
  train.py / tune.py / run_all.py
  rollout.py / objectives.py / entropy_objectives.py
  evaluate.py / statistics.py / verify.py
  runtime.py / config.json
  data/                            # SID mapping
  resid_gr/
  checkpoints/
    base/gr.pt
    seed42/{grpo,gspo,sgpo,gtpo,grpo_s,aepo}.pt
    index.json
  references/
    search.md
    validation_search.json
    selected_parameters.json
    results.md
    statistics.json
    expected_metrics.json
    seed42/ ... seed46/
      grpo/ ... aepo/
        training.jsonl
        valid-checkpoints.json
        test-final600.json
  tests/
```

`checkpoints/base/gr.pt` initializes every run. The six final RL weights are under `checkpoints/seed42/`. Checkpoint hashes are in `checkpoints/index.json`. Training outputs go to `--output`; seed42weights are saved every100updates.

Shared TRAIN/VALID/TEST CSV files are under `../../data/industrial/`. They contain user IDs, history item IDs and target item IDs. The local `data/` directory contains this configuration's SID mapping.
