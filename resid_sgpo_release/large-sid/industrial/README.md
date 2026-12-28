# Industrial large-SID experiments

See the [REG4Rec results](REG4Rec-RESULTS.md) and [TIGER results](TIGER-RESULTS.md). The REG4Rec directory contains VALID selection, TEST results and five component ablations. TIGER uses the transferred method coefficients and learning rate 9e-6.

From the repository root, retrieve the archived inputs and checkpoints before running the code.

```sh
git fetch --depth=1 "${SGPO_ASSET_REMOTE:-origin}" experiment-assets-large-sid
git restore --source=FETCH_HEAD --worktree --pathspec-from-file=resid_sgpo_release/large-sid/industrial/ASSETS.txt
```


## REG4Rec

The saved grid and selection are in [selection.json](REG4Rec/fair-search-v1/selection.json). After restoring inputs, evaluate a saved checkpoint from this directory with:

```sh
python REG4Rec/fair-search-v1/code/eval_test.py REG4Rec/fair-search-v1/seed44-sgpo-1.5/sgpo-step600.pt REG4Rec/inputs/data reg4rec-eval.json
```

## TIGER

[TIGER TEST results](TIGER-RESULTS.md) use the transferred method coefficients. After restoring inputs, a training and TEST evaluation invocation from this directory is:

```sh
python TIGER-9e-6/code/train.py --checkpoint TIGER-9e-6/pretrain/best.pt --method sgpo --seed 42 --lr 9e-6 --kl .003 --clip .05 --interval 64 --coefficient 1.5 --output tiger-sgpo-run --evaluate-test
```

## REG4Rec sequence-ratio controls

See the [three-run TEST results](REG4Rec-RESULTS.md#sequence-ratio-controls). The fixed settings for all nine runs are in [jobs.json](REG4Rec/sequence-ratio/jobs.json). From the repository root, fetch the optional checkpoints:

```sh
git fetch --depth=1 "${SGPO_ASSET_REMOTE:-origin}" experiment-assets-reg4rec-ratio
git restore --source=FETCH_HEAD --worktree -- resid_sgpo_release/large-sid/industrial/REG4Rec/sequence-ratio/checkpoints
```

After restoring the shared REG4Rec inputs above, run these commands from this directory. The first evaluates the archived checkpoint. The second reproduces training and final TEST evaluation for the same configuration.

```sh
python REG4Rec/fair-search-v1/code/eval_test.py REG4Rec/sequence-ratio/checkpoints/seed44-grpo_s/grpo_s-step600.pt REG4Rec/inputs/data ratio-grpo-s-test.json
python REG4Rec/sequence-ratio/code/train_final.py --checkpoint REG4Rec/inputs/base.pt --data REG4Rec/inputs/data --method grpo_s --seed 44 --coefficient 0.1 --lr 2e-5 --kl 0.01 --clip 0.05 --interval 64 --positions 8 --output ratio-grpo-s-run --evaluate-test
```

## Asset hosting

The public code repository is sufficient for browsing the reports and running code against local inputs. Optional large-SID assets can be hosted in a separate Git repository. Set `SGPO_ASSET_REMOTE` to its URL or Git remote name before running the fetch commands. The asset repository must expose the branches named in those commands.
