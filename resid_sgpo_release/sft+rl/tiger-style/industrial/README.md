# tiger-style: Industrial

From the repository root, download this experiment with:

```bash
python setup_inputs.py --experiment sft-tiger-industrial
```

Use `--purpose train` to download only the shared data and base weights.


Loss = SFT cross entropy + 1 policy loss + 0.001 reference KL. Seed42,600 updates, exact beam20. Selected coefficients: {"sgpo": 2.0, "grpo_s": 0.0, "gtpo": 0.1, "aepo": 0.5}.

All six methods share initialization, reward, rollout and optimizer settings. Reward is (correct first-three-position count + fully correct four-token indicator)/4. SGPO, GRPO-S, GTPO and AEPO reshape only the first three semantic positions; the collision suffix uses the original sequence advantage. Policy loss, KL and SFT use four item tokens; EOS is excluded. Each request receives eight unrestricted autoregressive samples at temperature1, followed by one optimizer update. AdamW uses lr1e-5,batch32,warmup20,cosine600,weight_decay0,gradient clipping0.5 and policy clipping0.1. Dropout is disabled. SGPO anneals its bound to1 over600updates.

Shared files resolve from the `resid_sgpo_release/` root: CSV splits in `data/industrial/`, SID mapping in `tiger-style/industrial/data/`, and base checkpoint in `tiger-style/industrial/checkpoints/base/gr.pt`. The six selected final weights are in local `checkpoints/seed42/`. Search grids,24VALID results and selected coefficients are in `references/`. Final metrics and training logs are under `references/seed42/`.

```bash
python -m pip install -r requirements.txt
python verify.py
python -m unittest discover -s tests
python evaluate.py --all --split test --output runs/evaluation
python train.py --method sgpo --seed 42 --output runs/sgpo --evaluate-test
python run_all.py --output runs/final --workers 4
python tune.py --output runs/search --workers 4
```

Each coefficient-based method searches six settings on final VALID NDCG@10. Training evaluates VALID at600; selected models are evaluated on TEST. Main results report overall HR/NDCG/MRR@5/10/20.
