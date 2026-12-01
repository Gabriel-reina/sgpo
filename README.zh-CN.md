# SGPO

代码、配置和实验结果保存在当前仓库。数据和权重从固定提交自动下载，并校验 SHA-256。

```bash
git clone --depth 1 https://github.com/Gabriel-reina/sgpo.git
cd sgpo
python setup_inputs.py
```

只运行一组实验时，也可以只下载对应资源：

```bash
python setup_inputs.py --experiment sft-reg4rec-industrial
cd resid_sgpo_release/sft+rl/reg4rec-style/industrial
python verify.py
python evaluate.py --all --split test --output runs/evaluation
```

- `sgpo_core/`：核心算法。
- `qgen_sgpo_release/`：Rec-R1 实验。
- `resid_sgpo_release/`：SID 生成式推荐实验。
- `resid_sgpo_release/RESULTS.md`：汇总结果与消融。
- `resid_sgpo_release/sft+rl/`：联合训练的代码、搜参记录与结果。

每个实验目录中的 README 提供训练和评估命令。权重自动恢复到对应的 `checkpoints/` 目录，两个数据集的划分共享在 `resid_sgpo_release/data/` 中。
