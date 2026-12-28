# Mind the Gap

**论文复现实验包** · [方法与结果](#方法与结果) · [原始数据集](#原始数据集) · [复现实验](#复现实验) · [English](README.md)

> **Mind the Gap: An Empirical Study on the Practicality of Multimodal Failure Diagnosis and Root-Cause Localization**<br>
> Lu Wang, Xuyang Li, Baiyang Wen, Siming Rong, Yufei Zou, Lingfeng Pan, Keyang Li<br>
> 西安电子科技大学 · 已投稿至 *ACM Transactions on Software Engineering and Methodology*（TOSEM）

**定位微服务故障时，运维人员应该采集哪些数据？** 我们在四个公开数据集上比较了九种根因定位方法。综合使用调用链、指标和日志时，平均定位准确率最高。但按方法、数据集和故障类型细分后，在 182 个可评估的组合中，有 **89 个（48.9%）** 使用更少种类的遥测数据就能获得更高的首位命中率。

## 研究问题

| 研究问题 | 评估内容 |
| --- | --- |
| **RQ1 · 定位准确性** | 调用链（`T`）、指标（`M`）与日志（`L`）如何组合，才能更准确地定位根因？不同故障类型的最佳组合有何差异？ |
| **RQ2 · 成本与效率** | 在前五名命中率至少为 50% 的配置中，综合考虑数据采集和计算开销，哪种配置的单位成本平均倒数排名（MRR）最高？ |
| **RQ3 · 鲁棒性** | 在网络不稳定、系统高负载和存储受限三种场景中，遥测数据质量下降会如何影响前五名命中率？ |
| **RQ4 · 可解释性** | 每种方法提供了哪些证据来解释候选根因的排序？这些证据能否追溯到具体的观测记录？ |

## 方法与结果

七种方法基于官方实现适配，**MRCA** 和 **TrinityRCL** 由研究团队依据原论文重新实现。点击方法名可查看环境配置、数据处理和运行说明。其中五种方法提供了可直接查阅的准确率和开销表。

| 方法 | 实验入口 | 归档结果或分析工具 |
| --- | --- | --- |
| [DiagFusion](DiagFusion/) | [还原源码](DiagFusion/scripts/prepare_source.py) · [运行实验](DiagFusion/scripts/run.py) | [总体结果](DiagFusion/results/rq1/overall.csv) · [分故障类型](DiagFusion/results/rq1/by_fault_type.csv) · [开销](DiagFusion/results/rq2/costs.csv) |
| [Eadro](Eadro/) | [还原源码](Eadro/scripts/prepare_source.py) · [运行实验](Eadro/scripts/run.py) | [总体结果](Eadro/results/rq1/overall.csv) · [分故障类型](Eadro/results/rq1/by_fault_type.csv) · [开销](Eadro/results/rq2/costs.csv) |
| [Nezha](Nezha/) | [TT 和 OB 原脚本](Nezha/RQ2/) · [四数据集回放](Nezha/run_study.py) | [排名与开销汇总脚本](Nezha/summarize.py) |
| [ART](ART/) | [训练与评估](ART/src/main.py) | [准确率汇总脚本](ART/scripts/run_rq1_modality_fault_summary.py) · [开销汇总脚本](ART/scripts/run_rq2_modality_cost_summary.py) |
| [DeepHunt](DeepHunt/) | [训练与评估](DeepHunt/src/main.py) | [分故障类型实验](DeepHunt/src/run_experiment_integrated.py) · [开销测量脚本](DeepHunt/src/run_rq2_full_dataset.py) |
| [MicroCBR](MicroCBR/) | [多模态实验](MicroCBR/src/run_rq2_multimodal_repro.py) | [退化场景指纹生成](MicroCBR/preprocessing/new_gaia_data_change/data_converter.py) |
| [TVDiag](TVDiag/) | [分数据集运行](TVDiag/scripts/) | [总体结果](TVDiag/results/rq1/overall.csv) · [分故障类型](TVDiag/results/rq1/by_fault_type.csv) · [开销](TVDiag/results/rq2/costs.csv) |
| [MRCA](MRCA/) | [两阶段评估](MRCA/scripts/reproduce_rq1.py) | [总体结果](MRCA/result/final_submission/final_overall_results.csv) · [分故障类型](MRCA/result/final_submission/final_fault_type_results_long.csv) · [开销](MRCA/result/rq2/rq2_results_by_dataset.md) |
| [TrinityRCL](TrinityRCL/) | [单案例运行](TrinityRCL/scripts/run_case.py) · [分数据集运行](TrinityRCL/scripts/) | [总体结果](TrinityRCL/results/rq1/overall.csv) · [分故障类型](TrinityRCL/results/rq1/by_fault_type.csv) · [开销](TrinityRCL/results/rq2/costs.csv) |

### 无需训练即可核对结果

在仓库根目录执行以下两条命令，只需 Python 3.8 或更新版本的标准库，无需下载原始数据。

```bash
python Eadro/scripts/report.py
python Eadro/scripts/run.py OB --modalities TML --dry-run
```

第一条命令检查 Eadro 的 28 组配置，并核对 161 条分故障类型记录与汇总结果是否一致。第二条命令预览在 OnlineBoutique 上使用三种遥测数据（`TML`）的训练命令，不会启动训练。

## 原始数据集

下表统计研究保留的故障标签数。TrainTicket 和 OnlineBoutique 采用 [Nezha 采集的数据](https://github.com/IntelligentDDS/Nezha#dataset)，点击日期可进入相应目录。部分方法会把一次故障拆分为多个评估窗口，因此结果表中的样本数可能与标签数不同。

| 数据集 | 故障标签数 | 数据来源与研究范围 |
| --- | ---: | --- |
| GAIA | 1,099 | [CloudWise MicroSS](https://github.com/CloudWise-OpenSource/GAIA-DataSet/tree/release-v1.0/MicroSS) · 2021 年 7 月 · [历史版本](https://github.com/CloudWise-OpenSource/GAIA-DataSet/releases) |
| AIOps22 | 174 | [CCF 国际 AIOps 挑战赛](https://challenge.aiops.cn/home/) · 2022 年赛题，含 86 个 Pod 级和 88 个服务级故障 |
| TrainTicket (`TT`) | 45 | Nezha · [2023-01-29](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2023-01-29) · [2023-01-30](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2023-01-30) |
| OnlineBoutique (`OB`) | 56 | Nezha · [2022-08-22](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2022-08-22) · [2022-08-23](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2022-08-23) |

如使用 [AIOps22 第三方镜像](https://zenodo.org/records/19176851)，请先与赛事发布的原始文件核对。该镜像与实验所用数据的版本一致性尚未确认。

## 复现实验

1. **选择方法和数据集。** 阅读对应方法的 README，确认软件依赖、数据路径和需要获取的上游代码。建议为各方法分别建立运行环境。
2. **准备输入数据。** [公共预处理说明](dataset_preprocessing/)涵盖 AIOps22 清洗、格式重组与标签核对。再按方法目录中的 `preprocessing/` 说明构造模型输入。
3. **比较支持的配置。** 复现 RQ1 和 RQ2 时，固定数据集及其评估划分。复现 RQ3 时，使用[退化数据构造脚本](dataset_preprocessing/rq3_degradation/)，将每种场景与对应的干净数据基线进行比较。

RQ4 采用人工评估。每位评估者负责一种方法，结合原论文、实现代码和代表性输出，分别评估语义保真度、因果纯度、算法透明度、推理直观性以及证据的原子性与可追溯性。论文分别报告这五个维度的结果。

### 如何解读结果

HR@*k* 表示真实根因出现在前 *k* 位候选中的案例占比。MRR 表示真实根因排名倒数的平均值，真实根因未进入候选列表时，该案例贡献为零。

- 只比较方法实际支持的配置。例如 Nezha 依赖调用链构建事件图，因此仅支持 `T`、`TM`、`TL` 和 `TML`。
- 对照论文表格时，请留意历史记录与新运行结果的来源。[Nezha 说明](Nezha/)列出了原始脚本和补写的四数据集回放入口，并解释了 RQ1 与 RQ2 历史记录之间的差异。

如遇复现问题，请在 [Issues](https://github.com/Apex-ISET/MindTheGap/issues) 中注明方法、数据集、模态配置和提交版本。组内维护流程见[贡献说明](CONTRIBUTING.md)。
