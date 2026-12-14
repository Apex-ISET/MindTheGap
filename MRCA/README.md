# MRCA

本目录存放实证论文《Mind the Gap》中 **MRCA**（*MRCA: Metric-level Root Cause Analysis for Microservices via Multi-Modal Data*, ASE 2024）的复现实现、预处理脚本、复现配置、评估脚本以及 RQ1/RQ2 实测结果。由于原论文未提供完整可直接执行的官方实现，本实现依据论文的两阶段流程自研复现：

- **Stage 1（异常检测）**：基于日志模板频次与调用链特征，使用变分自编码器（VAE）识别异常服务；
- **Stage 2（根因定位）**：基于指标时序进行 Granger 因果分析与融合排序，输出细粒度根因候选列表。

## 目录结构

| 目录 / 文件 | 说明 |
| --- | --- |
| [src/](src/) | 核心源码：配置（`config.py`）、Stage 1 异常检测（`anomaly_detection.py`）、Stage 2 因果定位（`rcl_unified.py`）、RQ2 耗时/资源采集（`rq2_profiling.py`）与统一评估入口（`evaluation_unified.py`） |
| [preprocessing/](preprocessing/) | MRCA 专用数据预处理脚本：Trace 特征提取（`trace_processing.py`）、Drain3 日志模板提取（`log_processing.py`）、多模态聚合（`data_aggregation.py`）与格式转换（`data_conversion.py`） |
| [configs/](configs/) | 规范化 RQ1 复现配置（`final_rq1_mrca.json`），记录四个数据集对应的执行配置 |
| [scripts/](scripts/) | 一键复现驱动（`reproduce_rq1.py`）与最终结果汇总构建脚本（`build_artifact_outputs.py`） |
| [reports/](reports/) | 保留的 Stage 1 / Stage 2 故障类型汇总表与 MRR 汇总表（用于复现生成最终交付表） |
| [rq2_profiles/](rq2_profiles/) | 四个数据集各阶段原始运行时与内存 profiling JSON（用于生成 RQ2 成本字段） |
| [result/](result/) | 最终实验结果：`result/final_submission/`（RQ1 总表及按故障类型细分表）与 `result/rq2/`（RQ2 分模态与按数据集合并表） |
| `drain3.ini` | `preprocessing/log_processing.py` 使用的 Drain3 日志模板解析配置 |

## 环境依赖

已验证运行环境（Linux CPU / CUDA 均可，论文 RQ2 成本测量在统一 CPU 环境下完成）：

- Python `3.8`（实测 `3.8.20`）
- `torch==2.4.1`
- `numpy==1.24.4`
- `pandas==2.0.3`
- `scipy==1.10.1`
- `scikit-learn==1.3.2`
- `statsmodels==0.14.1`
- `drain3`
- `pytz==2024.2`

建议先创建独立环境并安装上述依赖，再进入 `MRCA/` 目录执行后续命令：

```bash
cd MRCA
```

## 数据准备与路径配置

原始数据集来源见[仓库首页原始数据集表](../README.md#原始数据集)。四个数据集（`gaia`、`aiops`、`ob`、`tt`）的输入路径可在 [src/config.py](src/config.py) 中配置，也可通过环境变量覆盖（无需改动代码）：

- `MRCA_DATA_ROOT`：数据集根目录（默认 `datasets`）
- `MRCA_GAIA_RAW_PATH` / `MRCA_GAIA_ABNORMAL_PATH` / `MRCA_GAIA_GT_PATTERN`
- `MRCA_AIOPS_RAW_PATH` / `MRCA_AIOPS_ABNORMAL_PATH` / `MRCA_AIOPS_GT_2022_05_01` ~ `09`
- RQ3 退化实验覆盖变量：`MRCA_OB_RQ3_ABNORMAL_PATH`、`MRCA_TT_RQ3_ABNORMAL_PATH` 及对应 `MRCA_*_RQ3_GT_*`

## 预处理与运行命令

以下命令均在 `MRCA/` 目录下运行。

### 1. MRCA 专用预处理

```bash
python -m preprocessing.trace_processing --dataset tt --experiment rq1
python -m preprocessing.log_processing --dataset tt --experiment rq1
python -m preprocessing.data_aggregation --dataset tt --experiment rq1
python -m preprocessing.data_conversion --dataset tt --experiment rq1
```

`--dataset` 支持 `ob`、`tt`、`gaia`、`aiops`；`--experiment` 支持 `rq1`、`rq3`。

### 2. 规范化一键复现（推荐）

按 [configs/final_rq1_mrca.json](configs/final_rq1_mrca.json) 预览或执行四个数据集的规范 RQ1 复现计划：

```bash
python scripts/reproduce_rq1.py --dry-run
python scripts/reproduce_rq1.py --stage stage2 --skip-existing
```

### 3. 单阶段调试运行

Stage 1 异常检测（`--modality` 支持 `log`、`trace`、`all`）：

```bash
python -m src.anomaly_detection --dataset tt --modality all --experiment rq1
```

Stage 2 根因定位（`--modality-combo` 支持 `log+metric`、`trace+metric`、`all+metric`）：

```bash
python -m src.rcl_unified --dataset tt --modality-combo all+metric --experiment rq1
```

### 4. 统一评估与结果表生成

```bash
python -m src.evaluation_unified --datasets tt,ob,gaia,aiops --experiment rq1 --mode both --output-dir reports/evaluation_all
python scripts/build_artifact_outputs.py
```

## 结果文件说明

- `result/final_submission/final_overall_results.csv`：四个数据集各模态组合的总体 HR@1 / HR@3 / HR@5（对应论文 RQ1 总体与 RQ2 准确率输入）
- `result/final_submission/final_submission.csv`、`final_fault_type_results_long.csv`、`final_fault_type_results_pivot.csv`：按数据集与故障类型细分的 RQ1 实测结果
- `result/rq2/MRCA/`：各数据集×各模态的 24 份单表及全量汇总 `mrca_all_modalities_rq2_results.csv`
- `result/rq2/{aiops22,gaia,ob,tt}_rq2_merged.csv` 与 `result/rq2/rq2_results_by_dataset.md`：按数据集合并后的 RQ2 成本与准确率结果表

[原始数据集](../README.md#原始数据集) · [上传步骤](../CONTRIBUTING.md)
