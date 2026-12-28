# SGPO

[English](README.md) · **简体中文**

## 公开实现与生产环境

论文中的 SID 构建与生成式推荐（GR）骨干代码来自公司的生产推荐系统。这套系统承担了大量线上流量，也是公司重要的收入来源，因此这两部分代码无法公开。

为了让读者能复现 SGPO 的结果，并在此基础上继续研究，我们公开了多套实验、运行代码和模型权重。在 SID 生成式推荐上，我们使用 MiniOneRec 发布的商品向量训练 SID，用轻量的 Transformer encoder–decoder 搭建 GR 骨干，在不同 SID 配置和数据集上比较多种 RL 方法，并提供组件消融和 SFT + RL 实验。我们还提供了 Rec-R1 的查询生成与文档检索实验，用来检验 SGPO 能否推广到 SID 推荐之外的生成式检索任务。各实验入口都指向结果和复现说明。

生产环境使用 PS-worker 架构和宽 beam 搜索，生成一批轨迹的成本较高，因此会复用轨迹做多次更新。我们在这种设置下观察到 GRPO 的梯度尖峰。公开版保留 SID 生成式检索任务，采用更容易运行的模型和训练流程。

[sgpo_core](sgpo_core/) · 核心算法目录，包含 SGPO 的 sequence-level ratio、优势重塑和稳定性控制。

## 浅克隆与资源下载

```sh
git clone --depth 1 https://github.com/Gabriel-reina/sgpo.git
cd sgpo
```

大 SID 输入和归档权重按需下载，见[下载步骤](resid_sgpo_release/large-sid/industrial/README.md)。其他实验资源用 `python setup_inputs.py --help` 查看。

## 公开代码仓库核心结果

### Industrial · Large-SID REG4Rec

下表为随主分支提供的 checkpoint 的 TEST 结果（%）。[完整三次运行与统计检验](resid_sgpo_release/large-sid/industrial/REG4Rec-RESULTS.md)。

| 方法 | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrain | 9.5081 | 12.3759 | 14.6702 | 7.0239 | 7.9587 | 8.5416 | 6.1924 | 6.5824 | 6.7441 |
| GRPO | 9.2433 | 12.1112 | 14.3393 | 7.0085 | 7.9439 | 8.5102 | 6.2545 | 6.6453 | 6.8025 |
| GSPO | 8.7580 | 11.2067 | 12.5524 | 6.7020 | 7.5041 | 7.8514 | 6.0067 | 6.3437 | 6.4429 |
| GRPO-S | 9.3316 | 12.0450 | 14.3614 | 7.0568 | 7.9449 | 8.5372 | 6.2916 | 6.6644 | 6.8306 |
| GTPO | 9.3095 | 12.1112 | 14.3393 | 6.9982 | 7.9115 | 8.4789 | 6.2214 | 6.6026 | 6.7605 |
| AEPO | 9.2654 | 12.0891 | 14.2731 | 7.0066 | 7.9301 | 8.4862 | 6.2460 | 6.6333 | 6.7880 |
| SAPO | 8.7801 | 11.2067 | 12.5303 | 6.7087 | 7.5034 | 7.8448 | 6.0085 | 6.3424 | 6.4399 |
| SGPO | **9.7507** | **12.7068** | **15.3320** | **7.1796** | **8.1272** | **8.7882** | **6.3214** | **6.7077** | **6.8879** |

#### 组件消融

| 方法 | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGPO | **9.7507** | **12.7068** | 15.3320 | **7.1796** | **8.1272** | **8.7882** | **6.3214** | **6.7077** | **6.8879** |
| w/o exploitation | 9.3095 | 12.0891 | 14.0084 | 7.0063 | 7.9272 | 8.4193 | 6.2295 | 6.6224 | 6.7612 |
| w/o exploration | 8.0521 | 9.9713 | 11.1185 | 6.1791 | 6.8135 | 7.1051 | 5.5405 | 5.8101 | 5.8911 |
| w/o stability control | 8.9345 | 11.6920 | 13.7216 | 6.5474 | 7.4509 | 7.9666 | 5.7493 | 6.1293 | 6.2723 |
| w/o annealing | 9.5522 | 12.5303 | **15.5747** | 6.9149 | 7.8707 | 8.6348 | 6.0335 | 6.4239 | 6.6308 |
| w/o sequence ratio | 9.3316 | 12.1994 | 14.6481 | 6.9466 | 7.8816 | 8.5031 | 6.1460 | 6.5363 | 6.7083 |
| With entropy | 8.8021 | 11.3170 | 12.6406 | 6.6975 | 7.5210 | 7.8614 | 5.9865 | 6.3323 | 6.4289 |

#### 序列级比率对照

SGPO 在九项指标上均优于三个对照。[完整结果](resid_sgpo_release/large-sid/industrial/REG4Rec-RESULTS.md#sequence-ratio-controls) [复现与下载权重](resid_sgpo_release/large-sid/industrial/README.md#reg4rec-sequence-ratio-controls).

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGPO | **9.7507** | **12.7068** | **15.3320** | **7.1796** | **8.1272** | **8.7882** | **6.3214** | **6.7077** | **6.8879** |
| GRPO-S + sequence ratio | 8.9786 | 11.5597 | 13.0377 | 6.7814 | 7.6243 | 8.0046 | 6.0416 | 6.3943 | 6.5023 |
| GTPO + sequence ratio | 8.9345 | 11.4053 | 12.8833 | 6.7647 | 7.5740 | 7.9533 | 6.0332 | 6.3732 | 6.4804 |
| AEPO + sequence ratio | 8.8904 | 11.3391 | 12.6848 | 6.7140 | 7.5185 | 7.8679 | 5.9802 | 6.3196 | 6.4205 |

在公开训练环境中，给 GRPO-S、GTPO 和 AEPO 加上序列级比率，收益并不稳定。在采用 PS-worker 的生产训练中，我们观察到逐 token 比率会伴随梯度尖峰。不过，在公开实验里，序列级比率对 SGPO 本身依然重要：把它换成逐 token 比率后，九项指标全部下降。

#### SGPO 与现有 RL 方法的区别

1. **RL 训练通常会鼓励探索。SGPO 采用非对称设计：正 advantage 鼓励 exploitation，负 advantage 鼓励 exploration。** GTPO、GRPO-S 和 AEPO 等熵引导方法通过熵分配更新权重，为探索提供信号。SGPO 对正优势和负优势轨迹采用不同的规则。在正优势轨迹上，进一步强化高置信度 token，利用已经找到的好路径（exploitation）。在负优势轨迹上，更强地惩罚高置信度 token，让其他路径有机会进入 beam（exploration）。
2. **熵是 RL 中引导探索的常用信号，但 SGPO 并不使用熵，而是使用所选 token 的对数概率来重塑 advantage。** GTPO、GRPO-S 和 AEPO 用熵衡量分布的不确定性。SID beam search 按所选 token 的累积 log-prob 排序，两个熵相同的分布也可能给所选 token 完全不同的概率。SGPO 因此直接用这一步所选 token 的 log-prob 来分配优势。
3. **RL 中常用 token-level ratio。SGPO 使用 sequence-level ratio，同时保留 token-level advantage。** GRPO 类方法为每个 token 算 ratio，GSPO 则用序列级 ratio 和序列级 advantage。SGPO 让整条路径共享一个 sequence ratio，同时给各位置不同的 token-level advantage。这样可以控制整条 SID 路径的更新幅度，也能强化或纠正影响 beam 排名的具体 token。

消融结果支持 SGPO 的组件设计。完整 SGPO 在多个 seed 上的大多数指标中表现最好，各组件的收益随指标而变化。


### Rec-R1

四次运行的均值，step 599。 [Rec-R1](qgen_sgpo_release/README.md)

| Method | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO | **0.11827** | 0.14817 | **0.17658** | 0.08619 | 0.09574 | 0.10298 | 0.07548 | 0.07935 | 0.08136 |
| GSPO | 0.11562 | 0.14701 | 0.17624 | 0.08211 | 0.09221 | 0.09970 | 0.07092 | 0.07505 | 0.07716 |
| SGPO | 0.11822 | **0.14855** | 0.17437 | **0.08807** | **0.09783** | **0.10441** | **0.07800** | **0.08200** | **0.08383** |

## 完整实验入口

### 核心实验结果和运行入口

- **Large-SID REG4Rec RL** · [Industrial results](resid_sgpo_release/large-sid/industrial/REG4Rec-RESULTS.md) · [Run and restore checkpoints](resid_sgpo_release/large-sid/industrial/README.md#reg4rec)
- **Large-SID TIGER RL** · [Industrial results](resid_sgpo_release/large-sid/industrial/TIGER-RESULTS.md) · [Reproduction](resid_sgpo_release/large-sid/industrial/README.md#tiger)
- **Rec-R1** · [Results](qgen_sgpo_release/README.md#results-four-seeds-step599-val-4532) · [Reproduction](qgen_sgpo_release/README.md#reproduction)

### 其他实验结果和运行入口

- **REG4Rec 骨干深度鲁棒性** · [结果](resid_sgpo_release/large-sid/industrial/backbone-depth/RESULTS.md) · [复现及按需下载权重](resid_sgpo_release/large-sid/industrial/backbone-depth/README.md)

- **Small-SID REG4Rec RL** · Industrial [结果](resid_sgpo_release/reg4rec-style/industrial/references/results.md) / [复现](resid_sgpo_release/reg4rec-style/industrial/README.md) · Office [结果](resid_sgpo_release/reg4rec-style/office/references/results.md) / [复现](resid_sgpo_release/reg4rec-style/office/README.md) · [Industrial 消融](resid_sgpo_release/RESULTS.md#sgpo-component-ablations--reg4rec-style-industrial)
- **Small-SID TIGER RL** · Industrial [结果](resid_sgpo_release/tiger-style/industrial/references/results.md) / [复现](resid_sgpo_release/tiger-style/industrial/README.md) · Office [结果](resid_sgpo_release/tiger-style/office/references/results.md) / [复现](resid_sgpo_release/tiger-style/office/README.md)
- **Small-SID REG4Rec SFT + RL** · Industrial [结果](resid_sgpo_release/sft%2Brl/reg4rec-style/industrial/references/results.md) / [复现](resid_sgpo_release/sft%2Brl/reg4rec-style/industrial/README.md) · Office [结果](resid_sgpo_release/sft%2Brl/reg4rec-style/office/references/results.md) / [复现](resid_sgpo_release/sft%2Brl/reg4rec-style/office/README.md)
- **Small-SID TIGER SFT + RL** · Industrial [结果](resid_sgpo_release/sft%2Brl/tiger-style/industrial/references/results.md) / [复现](resid_sgpo_release/sft%2Brl/tiger-style/industrial/README.md) · Office [结果](resid_sgpo_release/sft%2Brl/tiger-style/office/references/results.md) / [复现](resid_sgpo_release/sft%2Brl/tiger-style/office/README.md)

## Checkpoint 与下载方式

| 实验 | 可用 checkpoint | 下载 |
|---|---|---|
| Large-SID REG4Rec · Industrial | 37 个：1 个起点、21 个主实验、15 个消融。主分支含最主要的 12 个结果权重。 | 浅克隆获取主分支权重，其余见 [资产分支下载命令](resid_sgpo_release/large-sid/industrial/README.md) |
| Large-SID TIGER · Industrial | 22 个，含 1 个起点、21 个主实验模型。 | [资产分支下载命令](resid_sgpo_release/large-sid/industrial/README.md) |
| Small-SID REG4Rec · Industrial | 13 个：1 个共享起点、6 个 RL、6 个 SFT + RL。 | `python setup_inputs.py --experiment rl-reg4rec-industrial` · `python setup_inputs.py --experiment sft-reg4rec-industrial` |
| Small-SID REG4Rec · Office | 13 个：1 个共享起点、6 个 RL、6 个 SFT + RL。 | `python setup_inputs.py --experiment rl-reg4rec-office` · `python setup_inputs.py --experiment sft-reg4rec-office` |
| Small-SID TIGER · Industrial | 13 个：1 个共享起点、6 个 RL、6 个 SFT + RL。 | `python setup_inputs.py --experiment rl-tiger-industrial` · `python setup_inputs.py --experiment sft-tiger-industrial` |
| Small-SID TIGER · Office | 13 个：1 个共享起点、6 个 RL、6 个 SFT + RL。 | `python setup_inputs.py --experiment rl-tiger-office` · `python setup_inputs.py --experiment sft-tiger-office` |
| Rec-R1 | 提供数据、运行代码和结果。初始模型通过 `QGEN_PRETRAIN` 指定，训练生成 `checkpoint-599`。 | [Rec-R1 setup](qgen_sgpo_release/README.md#reproduction) |

SID 实验共提供 **111 个 checkpoint**。列出已有资源入口可运行 `python setup_inputs.py --list`。

## 致谢

感谢以下开源项目：

- [Rec-R1](qgen_sgpo_release/) 提供了查询生成实验的基础。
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
