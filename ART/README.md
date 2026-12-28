# ART

本目录整理 ART 的源代码、面向多个数据集的适配改动、预处理脚本以及 RQ1/RQ2 汇总脚本，用于在 AIOps22、OnlineBoutique、TrainTicket、GAIA 等数据集上复现根因定位（RCL）及模态消融实验。T、M、L 分别表示调用链（trace）、指标（metric）和日志（log）。

本目录**不包含原始数据、训练模型和实验结果**。原始数据来源见[仓库首页](../README.md#原始数据集)，公共清洗脚本见 [dataset_preprocessing/](../dataset_preprocessing/)。

## 目录

| 路径 | 内容 |
| --- | --- |
| [src/main.py](src/main.py) | 训练与诊断入口，支持 `--dataset`、`--workflow`、`--t-values`、`--epochs`、`--output-dir` |
| [src/models/unified_representation/](src/models/unified_representation/) | Transformer + GraphSAGE + GRU 自编码器与 ILD/SLD 表示 |
| [src/models/diagnosis_tasks/](src/models/diagnosis_tasks/) | 异常检测（AD）、故障分类（FT）、根因定位（RCL）及评估 |
| [src/utils/](src/utils/) | 数据加载、hash 读取、SPOT 等工具 |
| [src/config/](src/config/) | 每个数据集一份运行配置 YAML（D1/D2/aiops/gaia/tt/ob） |
| [preprocessing/](preprocessing/) | 新版数据集的清洗、样本构造与 hash 信息生成脚本（按数据集组织，GAIA 脚本在 `preprocessing/gaia/`） |
| [scripts/](scripts/) | RQ1（分故障类型 × 模态 HR@k）和 RQ2（模态消融 + 开销统计）汇总脚本 |
| [requirements.txt](requirements.txt) | 依赖列表（原实验环境版本见文件注释） |

## 环境依赖

原实验环境为 Python 3.9.13、PyTorch 1.12.1、scikit-learn 1.1.2、DGL 0.9.0。在 `ART/` 目录下执行：

```bash
python -m pip install -r requirements.txt
```

`scripts/run_rq2_modality_cost_summary.py` 额外使用 `psutil` 统计内存与耗时，已写入 `requirements.txt`。

## 数据与预处理

### 数据目录约定

运行 `src/main.py` 时，默认工作目录为 `src/`，配置中的路径均相对于该目录：

```text
ART/src/data/<dataset>/
├── cases/
│   ├── cases.csv          # timestamp, failure_type, cmdb_id, level
│   └── ad_cases.pkl
├── hash_info/
│   ├── node_hash.pkl
│   ├── type_hash.pkl
│   ├── type_dict.pkl
│   └── channel_dict.pkl
└── samples/
    ├── samples.pkl
    ├── train_samples.pkl
    └── test_samples.pkl
```

原始数据、中间分类数据和生成的数据集均留在仓库外，已被 `ART/.gitignore` 忽略。预处理脚本默认使用如下目录（可通过环境变量覆盖）：

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `ART_RAW_DIR` | `ART/raw_data` | 原始数据集根目录 |
| `ART_CLASSIFIED_DIR` | `ART/classified_data` | 按服务/日期切分后的中间数据目录 |
| `ART_RAW_OB_DIR` | `<ART_RAW_DIR>/NewDataset/ob` | OnlineBoutique 原始数据目录（仅 `build_ob_art_data.py` 使用） |

脚本根据自身位置解析 `ART/` 根目录，因此可在任意目录运行；建议直接运行脚本文件。脚本中保留了各数据集特有的服务列表、日期、实例数等常量，用于其他数据集时需要相应修改。

### OnlineBoutique（一键生成）

```bash
ART_RAW_OB_DIR=/path/to/ob python preprocessing/build_ob_art_data.py
```

会生成 `src/data/ob/` 下全部文件，并写回 `src/config/ob.yaml`（相对路径）。

### GAIA

按以下顺序执行 `preprocessing/gaia/` 下的脚本（部分脚本为一次性分析脚本，按需使用 `get_services_list.py` / `get_kpi_list.py` 检查服务名与 KPI）：

```bash
python preprocessing/gaia/DEAL.py                 # 按服务/日期切分原始数据到 classified_data/gaia
python preprocessing/gaia/extend-groudtruth.py    # 补齐/扩展每 60 秒 groundtruth
python preprocessing/gaia/extrace_deployment.py   # 从 trace 提取服务调用关系 calls.csv
python preprocessing/gaia/hash_info_build.py      # 生成 hash_info
python preprocessing/gaia/samples_build.py        # 构造 samples.pkl
python preprocessing/gaia/cases_build.py          # 生成 cases.csv / ad_cases.pkl
python preprocessing/gaia/samples_split.py        # 划分 train/test samples
```

### TrainTicket / 其他批次数据

顶层 `preprocessing/` 脚本为同类流程的通用版本（默认针对 `RQ3/tt_scene*`）：

```bash
python -c "from preprocessing.DEAL import classify; classify('/path/raw', '/path/classified')"
python preprocessing/batch_solve.py               # 批量切分 RQ3 下的批次数据
python preprocessing/extrace_deployment.py        # 提取 calls.csv
python preprocessing/hash_info_build.py           # 生成 hash_info
python preprocessing/samples_build.py             # 构造 samples.pkl
python preprocessing/cases_build.py               # 生成 cases.csv / ad_cases.pkl
python preprocessing/samples_split.py             # 划分 train/test samples
```

`service_addmean.py` 用于把 AIOps22 的服务级指标补充到实例级指标，`extend_groundtruth.py` 与 `DEAL.py` 中的 `classify()` 为共用工具函数。

## 运行

以下命令均在 `ART/src/` 目录下执行。先把对应数据集放到 `src/data/<dataset>/`。

**单数据集根因定位（默认 workflow=RCL）**：

```bash
cd ART/src
python main.py --dataset tt --workflow RCL \
    --t-values 1,2,3,4,5,6,7,8,9,10 \
    --output-dir res/tt
```

`--workflow` 可取 `RCL` 或逗号分隔的 `AD,FT,RCL`；`--epochs` 可覆盖配置中的训练轮数。输出写入 `res/<dataset>/`（`model.pkl`、`res.json`、`tmp/rank_df.csv` 等，均不提交）。

**RQ1：分故障类型 × 模态 HR@1/3/5 汇总**（7 种模态组合 TML/TL/ML/TM/T/M/L）：

```bash
cd ART/src
python ../scripts/run_rq1_modality_fault_summary.py --base-dir . \
    --datasets aiops,ob,tt,gaia --retrain --epochs 50 \
    --output res/NewDataset_RQ1_style_summary.csv
```

**RQ2：模态消融与训练/推理开销统计**：

```bash
cd ART/src
ART_RAW_DIR=/path/to/raw_data python ../scripts/run_rq2_modality_cost_summary.py \
    --base-dir . --datasets aiops,ob,tt,gaia --retrain --epochs 1 \
    --output res/NewDataset_RQ2_style_summary.csv
```

RQ2 脚本通过 `ART_RAW_DIR` 下的 `AIOpsData22/`、`NewDataset/ob/`、`NewDataset/tt/`、`new_GAIA/` 统计原始数据大小；脚本中所有路径均为相对路径，模型与结果同样写入 `res/`。

## 相对上游的主要改动

1. **多数据集配置与入口参数**（`src/config/*.yaml`、`src/main.py`）：新增 AIOps22 / GAIA / TrainTicket / OnlineBoutique 配置与相对路径，入口支持 `--dataset`、`--workflow`、`--t-values`、`--epochs`、`--output-dir`，可只跑 RCL 或按 t_value 网格批量评估。
2. **特征维度统一处理**（`src/main.py`）：加载样本后截取每个节点特征的前 25 维（metric 19 + trace 6）并把 `channel_dim` 置为 25。
3. **诊断流程与评估适配**（`src/models/diagnosis_tasks/`）：`diag_workflow` 支持按需组合 AD/FT/RCL；`evaluation.py` 与训练过程做了兼容性/稳定性调整；`layers.py` 兼容新版 `collections.abc`；RCL 的 rank 明细输出改为可选参数 `rank_csv_path`，移除个人绝对路径。
4. **新数据集预处理**（`preprocessing/`、`preprocessing/gaia/`）：从原始日志/指标/调用链构造按服务切分的中间数据、groundtruth、调用关系、hash 信息、图样本与 train/test 划分；`build_ob_art_data.py` 可一键生成 OnlineBoutique 的完整数据与配置；所有脚本已去除个人绝对路径，改用环境变量与相对路径。
5. **RQ1/RQ2 汇总脚本**（`scripts/`）：支持 7 种模态组合的特征掩码、按故障类型统计 HR@k，以及训练/推理耗时、内存等开销统计。

## 结果文件位置

本次整理**未上传实验结果**。运行后结果位于 `ART/src/res/`（单次实验与 RQ1/RQ2 汇总 CSV），`ART/src/data/`、`ART/classified_data/`、`ART/raw_data/` 以及 `*.pkl` 模型文件均已在 `ART/.gitignore` 中忽略。

## 核验范围

整理后的代码通过了 `py_compile` 静态语法检查，所有个人绝对路径已替换为相对路径或环境变量。未在本目录重新准备完整数据并端到端复跑实验；复跑前需按[数据与预处理](#数据与预处理)生成对应数据集，并核对 `src/config/*.yaml` 中的特征维度与实例数。
