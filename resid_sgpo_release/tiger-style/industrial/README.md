# Industrial: six-method RL with TIGER-style SIDs

From the repository root, download this experiment with:

```bash
python setup_inputs.py --experiment rl-tiger-industrial
```

Use `--purpose train` to download only the shared data and base weights.


Three RQ-VAE semantic tokens plus one collision-disambiguation token, using a shared Transformer encoder–decoder. Six methods share the supervised initialization, TRAIN/VALID/TEST splits, reward, rollout and common optimization settings. Main results are overall exact HR/NDCG/MRR@5/10/20, TEST, beam20, seeds42–46.

**Reward and advantages.** All six methods use reward (correct semantic-token count + indicator of a fully correct four-token SID)/4; SGPO, GRPO-S, GTPO and AEPO reshape only the first three semantic positions, while the disambiguation position uses the original sequence advantage and GRPO/GSPO retain their standard objectives. This treats semantic evidence separately from the collision-group-local identifier, whose repeated value across different semantic paths does not indicate item similarity.

## Reproduce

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

Python3.9, PyTorch2.8.0, NumPy2.0.2, SciPy1.13.1; CPU FP32. Run commands from this dataset directory. All input paths are relative. Evaluation checks shipped seed42 weights against the recorded TEST metrics. The supervised checkpoint includes the original EOS input representation; rollouts, reward, policy loss, KL and matching use the four item-SID positions.

SGPO searches initial c={1,2,2.5,3,4,5}; GRPO-S and GTPO alpha={0,.1,.25,.5,.75,1}; AEPO alpha={0,.1,.2,.3,.5,.75}. Every tuned method receives six settings. Select seed42 overall exact VALID NDCG@10 at step600; ties within1e-12 use the configured reference coefficient then the smaller value. Selected: SGPO c=2, GRPO-S alpha=1, GTPO alpha=0, AEPO alpha=0.75. All selections are fixed across seeds42–46.

Shared settings:600updates;32requests per update;8unconstrained autoregressive samples from the current model at temperature1; duplicates retained; one optimizer update per rollout; dropout disabled. AdamW lr1e-5,20-step warmup,cosine schedule,weight decay0,clip.1,KL.001 against the frozen supervised model,gradient clipping.5. TRAIN-only target counts define any retained raw group metrics.

## Files and checkpoints

```text
industrial/
  README.md
  train.py / tune.py / run_all.py
  evaluate.py / statistics.py / verify.py
  rollout.py / objectives.py / entropy_objectives.py
  runtime.py / config.json / requirements.txt
  data/                            # SID mapping
  resid_gr/                        # ordinary Transformer GR and exact retrieval
  checkpoints/
    base/gr.pt                     # shared supervised initialization
    seed42/{grpo,gspo,sgpo,grpo_s,gtpo,aepo}.pt
    index.json                     # checkpoint hashes and selected coefficients
  references/
    search.md / validation_search.json / selected_parameters.json
    results.md / statistics.json / expected_metrics.json
    seed42/ ... seed46/             # training logs, VALID histories and TEST metrics
  tests/
```

Only the supervised base and six final seed42 RL checkpoints are shipped. Fresh training saves weights only for seed42. All five seeds retain logs, validation histories and final TEST metrics. `references/search.md` contains all24validation trials; `references/results.md` contains each seed, mean±sample SD and best-versus-runner-up paired two-sided t-tests over five matched seeds,df4,unadjusted p<.05. Each seed uses the same 4533 TEST requests.

Shared TRAIN/VALID/TEST CSV files are under `../../data/industrial/`. They contain user IDs, history item IDs and target item IDs. The local `data/` directory contains this configuration's SID mapping.
