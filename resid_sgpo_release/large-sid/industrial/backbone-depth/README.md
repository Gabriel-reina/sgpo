# Backbone-depth robustness

See the [results](RESULTS.md) for all three depths. See the [Industrial run instructions](../README.md#reg4rec) for two layers and the shared input download. Four and six layers each have one starting checkpoint and seven final RL checkpoints in the optional depth asset commit.

From the repository root, set `SGPO_ASSET_REMOTE` to the published asset repository URL or its Git remote name. The [asset hosting instructions](../README.md#asset-hosting) describe the layout. Fetch one depth as follows.

```sh
git fetch --depth=1 "${SGPO_ASSET_REMOTE:-origin}" experiment-assets-reg4rec-depth
git restore --source=FETCH_HEAD --worktree -- resid_sgpo_release/large-sid/industrial/backbone-depth/checkpoints/depth-6
```

After restoring the shared inputs, run these commands from this directory. The first evaluates a saved checkpoint and the second retrains the RL method with the fixed six-layer settings. Use `--depth 4` with the four-layer checkpoints. Each output path should be new.

```sh
python reproduce.py --depth 6 --method sgpo --output sgpo-depth6-test.json
python reproduce.py --depth 6 --method sgpo --output sgpo-depth6-run --train
```
