# SGPO

本仓库主要比较六种 RL 方法在两种 SID 配置、两个数据集上的表现，汇报五个 seed 的结果与消融。SFT+RL 作为补充实验放在后面。

代码、配置和实验结果保存在当前仓库。数据和权重从固定提交自动下载，并校验 SHA-256。

```bash
git clone --depth 1 https://github.com/Gabriel-reina/sgpo.git
cd sgpo
python setup_inputs.py
```

只运行一组实验时，也可以只下载对应资源：

```bash
python setup_inputs.py --experiment rl-reg4rec-industrial
cd resid_sgpo_release/reg4rec-style/industrial
python verify.py
python evaluate.py --all --split test --output runs/evaluation
```

- `sgpo_core/`：核心算法。
- `qgen_sgpo_release/`：Rec-R1 实验。
- `resid_sgpo_release/`：SID 生成式推荐实验。
- `resid_sgpo_release/RESULTS.md`：汇总结果与消融。
- `resid_sgpo_release/sft+rl/`：补充的联合训练实验。

每个实验目录中的 README 提供训练和评估命令。权重自动恢复到对应的 `checkpoints/` 目录，两个数据集的划分共享在 `resid_sgpo_release/data/` 中。

## 致谢

感谢以下开源项目：

- [ROLL](https://github.com/alibaba/ROLL)：面向大语言模型强化学习的高效、易用扩展库。
- [MiniOneRec](https://github.com/AkaliKong/MiniOneRec)：开源生成式推荐框架。
- [ReSID](https://github.com/FuCongResearchSquad/ReSID)：推荐原生的 Semantic ID 框架。

## 引用

如果我们的工作对你有帮助，欢迎引用：

```bibtex
@inproceedings{
zou2026stable,
title={Stable and Granular Policy Optimization for Generative Recommendation},
author={Muyu Zou and Haibo Xing and Hao Deng and Zhezheng Hao and Jinxin Hu and Jiawei Chen and Yun Chen and Yu Zhang and Xiaoyi Zeng},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=KqTAFaifPA}
}
```
