# final-v1 实验归档

本目录按“代码与提交脚本完整归档、结果只保留每条实验线的最终版本”整理。

## 研究逻辑

共享预测器均为同一 Chemprop 模型，生成模型与强化学习组合如下：

| 类别 | 模型/设置 | 归档位置 |
|---|---|---|
| 原始对照 | GCN + RNN + REINFORCE + Chemprop（原始运行：`gpu_rl_vgae_soft_congen_18`） | `results/model_comparison/original_gcn_rnn_reinforce_chemprop/` |
| 完整模型 | GAT + Transformer + PPO + Chemprop，Mahalanobis 门控 0.7 | `results/model_comparison/full_gat_transformer_ppo_chemprop/` |
| 消融 1 | GAT + RNN + REINFORCE | `results/ablation/gat_rnn_reinforce/` |
| 消融 2 | GCN + Transformer + REINFORCE | `results/ablation/gcn_transformer_reinforce/` |
| 消融 3 | GCN + RNN + PPO | `results/ablation/gcn_rnn_ppo/` |
| 外部模型 | REINVENT4 | `results/external_baselines/reinvent4/` |
| 外部模型 | GraphDiT | `results/external_baselines/graphdit/` |

完整模型包含 seed 42、515、702 三个最终运行。seed 515 和 702 用于随机种子稳健性验证。

## Mahalanobis 门控敏感性

敏感性结果位于 `results/mahalanobis_sensitivity/`：

- `gate_0.6/`：运行名 `rl_30_maha_property_quantity_gate06`，配置 `gate_tighten_q=0.4`。
- `gate_0.7/`：最终采用版本 `rl_25_maha_property_quantity`，配置 `gate_tighten_q=0.3`。
- `gate_0.8/`：运行名 `rl_31_maha_property_quantity_gate08`，配置 `gate_tighten_q=0.2`。

这里的 0.6/0.7/0.8 是门控保留覆盖率，因此与 `gate_tighten_q` 满足 `coverage = 1 - gate_tighten_q`。

## DFT 验证

`results/dft_validation/` 只保留最终汇总表、状态表、完成分子表和最终图，不包含 Gaussian 临时文件、scratch、逐任务日志或中间计算目录：

- `full_model/`：完整模型 rl25；
- `original_model/`：原始框架 `gpu_rl_vgae_soft_congen_18` 的候选分子重新筛选后，重新执行的 Top-100 Gaussian DFT 计算；最终统计采用成功完成且可解析的 99/100 个分子；
- `reinvent4/`；
- `graphdit/`。

## GraphDiT 来源与 checkpoint 说明

GraphDiT 外部基线基于 Liu 等人公开的
[Graph-DiT](https://github.com/liugangcode/Graph-DiT) 实现进行 OPV 数据适配；对应论文为
[Graph Diffusion Transformers for Multi-Conditional Molecular Generation](https://arxiv.org/abs/2401.13858)。
上游源码默认下载至 `external/Graph-DiT/`（该目录不纳入本仓库），本工作的 OPV 数据准备、训练、采样与分析脚本位于
`baselines/graphdit_opv/` 和 `submit_scripts/external_baselines/graphdit/`。

本工作训练得到的 OPV GraphDiT 最终权重原始归档路径为
`results/external_baselines/graphdit/final_run/checkpoints/opv_graphdit/last.ckpt`。
该文件约 530 MB，GitHub 版本不直接收录；需要重新获得权重时，可使用
`baselines/graphdit_opv/submit_graphdit_train.sh` 或
`baselines/graphdit_opv/submit_graphdit_pipeline.sh` 基于上述上游源码和本项目配置重新训练。
最终生成分子、统计表、图片和 DFT 验证汇总仍保留在 `results/external_baselines/graphdit/`
与 `results/dft_validation/graphdit/`。

## 目录说明

- `core/`：完整模型训练、奖励、生成与分析代码；正式提交入口统一放在 `submit_scripts/`。
- `ablations/`：三个消融模型各自的代码、说明和提交脚本。
- `baselines/`：REINVENT4 与 GraphDiT 的适配配置、数据准备和分析代码。
- `external/`：REINVENT4 与 Graph-DiT 的默认本地下载位置；由 `.gitignore` 排除。
- `submit_scripts/`：按完整模型、消融、外部基线和 DFT 分组的提交脚本副本，便于直接查找。
- `assets/`：本地资产布局；大型权重由 `.gitignore` 排除，需另行下载或重新训练。
- `results/`：论文所用最终结果。
- `SOURCE_MAP.tsv`、`MANIFEST.txt`：仅供本地归档核对，因包含服务器来源信息而不上传。

## 结果筛选规则

每个 RL 结果目录保留：

- `final_rl_step_*.pt`；
- `run_config.json`、`gate_stats.npz`、`rl_log.csv`；
- 最终 `samples.selfies` 和 `offline_pulses.selfies`；
- `outputs/` 下的最终 CSV、统计表和图片。

本地归档仅保留最终权重，训练过程中的 `rl_step_*.pt` 已排除；GitHub 版本进一步排除所有大型权重。GraphDiT 保留 Hydra 配置、最终 SMILES 和最终分析输出，`data/processed/` 可由数据准备脚本重新生成。

## 可移植路径与提交方式

GitHub版本不依赖原服务器的绝对路径。所有Slurm脚本从仓库根目录读取
`REPO_ROOT`，共享路径定义位于 `scripts/common_env.sh`。推荐提交方式：

```bash
cd /path/to/TR-Molgen
export REPO_ROOT="$PWD"
# 仅当 conda 不在 PATH 中时设置：
export CONDA_ROOT=/path/to/miniconda3
sbatch submit_scripts/full_model/gpu_rl_25_maha_property_quantity.sh
```

默认目录映射如下，可通过同名环境变量覆盖：

- `CORE_ROOT=$REPO_ROOT/core`
- `DATA_ROOT=$CORE_ROOT/data`
- `FULL_ASSET_ROOT=$REPO_ROOT/assets/full_model`
- `SHARED_PREDICTOR_ROOT=$REPO_ROOT/assets/shared_predictor`
- `DFT_ROOT=$REPO_ROOT/work/dft_validation`
- `REINVENT4_SRC=$REPO_ROOT/external/REINVENT4`
- `GRAPHDIT_SRC=$REPO_ROOT/external/Graph-DiT`

若第三方源码、数据、权重或Gaussian工作目录位于其他位置，请在提交前
导出相应变量。REINVENT4与GraphDiT上游源码不需要复制进Git仓库，只需
分别设置 `REINVENT4_SRC` 和 `GRAPHDIT_SRC` 指向下载后的源码目录。

正式支持的Slurm入口统一位于 `submit_scripts/`；`core/` 中原服务器留下的
历史提交脚本副本已由 `.gitignore` 排除，避免误用。DFT任务还需设置
`GAUSSIAN_ROOT`，例如 `export GAUSSIAN_ROOT=/path/to/gaussian/root`。

核心模型环境可通过 `conda env create -f environment.yml` 创建。该文件记录
本研究实际核心依赖的版本；REINVENT4 与 GraphDiT 请分别按照其上游项目的
环境说明安装，并通过上述环境变量指定源码位置。

## 许可证

本仓库中由项目作者原创且有权许可的代码采用 [MIT License](LICENSE)。

REINVENT4、GraphDiT、Chemprop 及其他第三方项目、软件包、数据和模型仍分别
遵循其上游许可证及使用条款。本仓库的 MIT License 不改变这些第三方内容的
版权归属或许可条件；使用前请查阅相应上游项目的许可证。
