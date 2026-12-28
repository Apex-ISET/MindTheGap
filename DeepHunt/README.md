# DeepHunt

本目录整理自 [XDUApex/DeepHunt](https://github.com/XDUApex/DeepHunt) 的实验实现和后续改动，用于四个数据集上的多模态根因定位实验（模态消融、分故障类型评估及 RQ2/RQ3 相关实验）。T、M、L 分别表示调用链（trace）、指标（metric）和日志（log）。

上游仓库根目录未见覆盖整个项目的许可证。本目录只提供上游获取步骤、实验改动和配套脚本，不包含原始数据、训练模型和结果文件。

## 目录与来源

| 路径 | 内容 |
| --- | --- |
| [src/main.py](src/main.py) | 单次训练与评估入口，按 `MODALITY_COMBINATION` 动态裁剪特征并校准维度 |
| [src/run_experiment_integrated.py](src/run_experiment_integrated.py) | new_GAIA 分故障类型 × 7 种模态组合（35 组）实验入口 |
| [src/run_experiment_integrated_4.py](src/run_experiment_integrated_4.py) | 支持 new_GAIA / aiops / ob / tt 四个数据集的集成实验入口 |
| [src/run_rq2_full_dataset.py](src/run_rq2_full_dataset.py) | 合并各故障类型、按案例时间戳划分训练/测试集的 RQ2 实验入口 |
| [src/regenerate_data_with_cleaning.py](src/regenerate_data_with_cleaning.py) | NaN 清理（填 0 或丢弃）并重新生成分故障类型/模态数据集 |
| [src/models/](src/models/) | DeepHunt 模型、训练、评估、噪声注入和反馈打分模块 |
| [src/utils/public_functions.py](src/utils/public_functions.py) | 样本加载、清洗与图工具函数 |
| [src/dataprocess/](src/dataprocess/) | 原始的 metric / log / trace 预处理模块（路径通过环境变量或 `dataprocess/config.py` 配置） |
| [config/](config/) | 每个数据集一份运行配置 YAML |
| [preprocessing/](preprocessing/) | 原始 CSV 转图样本 `csv_2_pkl.py`、分故障/模态预处理、Drain3 配置和说明 |
| [scripts/](scripts/) | drop-NaN 数据生成与 35 组命令生成脚本 |

## 环境依赖

Linux 环境，原实验使用 Python 3.9（conda 环境 `DeepHunt`）。在 `DeepHunt/` 目录下执行：

```bash
cd DeepHunt
python -m pip install -r requirements.txt
```

`preprocessing/csv_2_pkl.py` 在提取日志嵌入时会用到 `sentence-transformers`，仅在运行该步骤时需要安装。

## 数据与预处理

原始数据集来源见[仓库首页](../README.md#原始数据集)，公共清洗与时区对齐脚本见 [dataset_preprocessing/](../dataset_preprocessing/)。原始数据、`samples.pkl`、`*.pkl` 模型和结果均留在仓库外。

本方法期望的数据目录结构如下（以 new_GAIA 为例，放在 `DeepHunt/data/` 下）：

```text
data/new_GAIA/
├── cases.csv                 # timestamp, cmdb_id, failure_type, level
├── edges.json                # [src_nodes, dst_nodes]
├── feature_dimensions.json   # metric_dim / log_dim / trace_dim / total_dim
├── graphs_info/node_hash.pkl
└── samples/samples.pkl
```

**1. 原始 CSV 转图样本**（以 TrainTicket 为例）：修改 `preprocessing/csv_2_pkl.py` 文件末尾 `dataset_config` 的输入输出路径后运行：

```bash
python preprocessing/csv_2_pkl.py
```

**2. 按故障类型和模态组合切分**（new_GAIA）：

```bash
python preprocessing/preprocess_by_fault_and_modality.py
```

**3. 清理 NaN 并生成 drop 版本**（供集成实验脚本使用）：

```bash
python scripts/preprocess_all_drop.py --output-root data/new_GAIA_by_fault_drop
```

该脚本调用 `src/regenerate_data_with_cleaning.py --nan-policy drop`，输入数据集目录在 `regenerate_data_with_cleaning.py` 顶部配置（默认 `data/ob`，可改为 `new_GAIA` / `aiops` / `tt_dataset`）。生成结果位于 `data/<dataset>_by_fault_drop/<fault>/<modality>/`，每个目录包含 `cases.csv`、`samples/samples.pkl`、`feature_dimensions.json`、`edges.json` 和 `graphs_info/`。

## 运行

以下命令均在 `DeepHunt/` 目录下执行，数据需先按上一节准备好。

**单次训练与评估**（适合新数据集或单个模态组合）：在 `src/main.py` 顶部修改 `DATASET_NAME` 和 `MODALITY_COMBINATION`，然后运行：

```bash
python src/main.py
```

输出保存在 `results/<DATASET_NAME>/<modality组合>/`，包括 `naive_model.pkl`、`test_df.csv` 和 `res.json`。

**分故障类型 × 模态组合集成实验**：

```bash
# 默认数据集 new_GAIA，读取 data/new_GAIA_by_fault_drop/
python src/run_experiment_integrated.py --output-dir results/new_GAIA_by_fault

# 只跑指定故障类型 / 模态组合
python src/run_experiment_integrated.py \
    --fault-type "login failure" --modality TML_all_modalities

# 四个数据集通用入口（数据集名通过 --dataset 指定）
python src/run_experiment_integrated_4.py --dataset new_GAIA
```

输出目录包含 `all_results.csv`、`summary_hr_metrics.csv` 和 `mrr_matrix.csv` 等汇总文件（脚本会在运行时创建）。

**RQ2 全集实验**（合并故障类型并按时间划分）：

```bash
python src/run_rq2_full_dataset.py --dataset new_GAIA
```

结果写入 `results/rq2_full/<dataset>/results.csv`。

`scripts/run_all_35_experiments.py` 可生成 35 组实验命令的 shell 脚本：

```bash
python scripts/run_all_35_experiments.py --data-root data --out run_35_experiments.sh
```

## 相对上游的主要改动

1. **模态选择与维度自动校准**（`src/main.py`）：根据 `feature_dimensions.json` 计算所选模态的 `in_dim` 和 `feat_span`，在样本特征中按 metric→log→trace 顺序切片，支持 7 种模态组合。
2. **评估修复与模糊匹配**（`src/models/evaluation.py`、`src/models/evaluation_fuzzy_matching.py`）：当根因标注为通用服务名（如 `mobservice`）而图中节点为实例名（如 `mobservice1`）时，将服务名展开到同类型实例进行匹配；`evaluation()` 和 `calculate_mrr()` 默认启用 `use_fuzzy_matching=True`。
3. **NaN 数据清洗**（`src/utils/public_functions.py`、`src/regenerate_data_with_cleaning.py`、`preprocessing/`）：支持零填充和丢弃含 NaN 样本两种策略，并按故障类型和模态组合重新生成数据集。
4. **训练稳定性与设备适配**（`src/models/train.py`）：自动选择 GPU/CPU、为 0 入度节点补充自环、梯度裁剪、早停机制及训练耗时统计。
5. **分故障/模态实验编排与指标汇总**（`src/run_experiment_integrated*.py`、`src/run_rq2_full_dataset.py`）：逐案例评估 HR@k、MRR，记录训练/推理耗时与内存，并按故障类型和模态汇总。

## 结果文件位置

本次整理**未上传实验结果**。运行后结果位于 `DeepHunt/results/`（单次实验）、`DeepHunt/results/<dataset>_by_fault/`（集成实验）和 `DeepHunt/results/rq2_full/<dataset>/`（RQ2），这些目录已在 `.gitignore` 中忽略。

## 核验范围

整理后的路径改写仅做了静态检查：`src/`、`preprocessing/`、`scripts/` 下所有 Python 文件通过 `py_compile`，`src/models`、`src/utils` 的模块在本地 Python 环境中可正常导入。尚未在本目录重新准备完整数据并端到端复跑全部实验；复跑前需先按[数据与预处理](#数据与预处理)生成对应数据集，并核对 `config/*.yaml` 中的特征维度。
