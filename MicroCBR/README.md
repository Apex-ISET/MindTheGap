# MicroCBR

MicroCBR: Case-based Reasoning on Spatio-temporal Fault Knowledge Graph for Microservices Troubleshooting. 本目录上传方法源代码、数据预处理脚本及 RQ1/RQ2/RQ3 实验的适配脚本，**不包含原始数据集、指纹中间文件和实验结果**。

目录说明：

| 目录 | 内容 |
| --- | --- |
| [src/](src/) | MicroCBR 核心代码、适配后的训练/评估与多模态复现脚本、故障注入/采集脚本 |
| [preprocessing/](preprocessing/) | 四个数据集（OB、TT、AIOps22、GAIA，含 RQ3 新 GAIA）的格式转换与异常特征提取脚本 |
| [requirements.txt](requirements.txt) | 原始 MicroCBR 依赖；RQ1/RQ2 脚本另需 numpy、pandas、PyYAML、tqdm（建议 Python 3.9+） |

## 数据版本与目录约定

原始数据集见仓库根目录 [README](../README.md#原始数据集)（GAIA 2021、AIOps22 2022、TrainTicket 2023-01-29/30、OnlineBoutique 2022-08-22/23，均为 Nezha 整理版本）。原始数据不随本目录上传。

`src/run_rq2_multimodal_repro.py` 默认从 `MicroCBR/data/` 读取数据，布局如下（也可用环境变量 `MICROCBR_DATA_ROOT` 覆盖根目录）：

```text
MicroCBR/data/
├── new_GAIA/   # GAIA，按日期目录组织，含 groundtruth.csv、metric/、log/、trace/
├── aiops/      # AIOps22
├── ob/         # OnlineBoutique
└── tt/         # TrainTicket
```

RQ3 的退化数据放在 `MicroCBR/data/new_GAIA_scene3_storage/`（或通过 `--input` 指定）。

## 一、数据预处理（可选）

`src/run_rq2_multimodal_repro.py` 可以直接从原始数据重建三模态指纹与 7 种模态组合，通常无需单独运行转换脚本。若需要分别生成指纹：

```bash
# 在 MicroCBR 目录下执行；--input 换成实际数据路径
python3 preprocessing/ob/data_converter.py   --input ./data/ob   --output ./ob_fingerprints   --modes metric,log,trace
python3 preprocessing/tt/data_converter.py   --input ./data/tt   --output ./tt_fingerprints   --modes metric,log,trace
python3 preprocessing/aiops/data_converter.py --input ./data/aiops --output ./rq3_fingerprints --modes metric,log,trace
python3 preprocessing/new_gaia_data_change/data_converter.py --input ./data/new_GAIA_scene3_storage/ --output ./rq3_gaia_fingerprints
```

- `anomaly_explorer.py` / `data_inspector.py` 用于查看原始数据结构或辅助生成故障类型映射；`kb_builder.py` 可从指纹目录汇总新的知识库；`split_data.sh` 按 80/20 划分指纹（`bash split_data.sh <fingerprint_dir>`）。
- `preprocessing/new_gaia_data_change/config.yaml` 中的 `dataset_root` 默认为相对路径 `./data/new_GAIA/`，可按需修改。
- `src/chaos-simulator/` 为原始 MicroCBR 的故障注入与数据采集脚本/配置（Chaos Mesh 模板、Prometheus/Jaeger 客户端、日志/指标/链路查询配置），部署方式见其 [README](src/chaos-simulator/README.md)。

## 二、RQ1 / RQ2 主实验（多模态准确率与离线成本）

核心脚本：[src/run_rq2_multimodal_repro.py](src/run_rq2_multimodal_repro.py)。

```bash
# 在 MicroCBR 目录下执行
python3 src/run_rq2_multimodal_repro.py \
  --datasets GAIA,AIOps22,OB,TT \
  --seed 42 \
  --work_dir ./rq2_repro_run \
  --train_ratio 0.8 \
  --force_rebuild
```

可选环境变量：
- `MICROCBR_DATA_ROOT`：数据根目录（默认 `MicroCBR/data`）
- `MICROCBR_PATH`：`microCBR` 包目录（默认 `MicroCBR/src/microCBR`）

多随机种子脚本（42/123/777/2024/99）：

```bash
bash src/run_all_seeds.sh            # 每个 seed 一起跑四个数据集
bash src/run_all_seeds_complete.sh   # 每个 seed 按数据集逐个跑
```

汇总多 seed 均值的脚本 `src/huafen.py` 需在 `src/` 下运行（它会读取同目录下的 `rq1_final_results_seed*`）：

```bash
cd src && python3 huafen.py
```

预期输出（位于 `--work_dir` 下）：
- `rq2_summary.csv`：各数据集 × 7 种模态组合的 Top-1/MRR、预处理/训练/推理耗时、峰值内存等离线成本指标
- `rq2_costs.csv`：按数据集汇总的离线成本
- `<dataset>/rq1_per_fault.csv`、`<dataset>/rq1_per_fault_long.csv`：按故障类型的 HR@1/HR@3/HR@5
- `<dataset>/detailed/<modality>.csv`、`<dataset>/manifests/{train,test}.txt`、`<dataset>/dataset_stats.yaml`
- 单跑 `src/huafen.py` 会额外生成 `Final_Report_Average_{OB,TT}.csv`

## 三、其他评估脚本

- `src/main.py`：MicroCBR 批量训练 + 评估适配器（按目录加载指纹和知识库，支持 `--split_by_modality` 输出分模态细粒度 HR@k 报告）：

  ```bash
  python3 src/main.py --train_dir <train_dir> --test_dir <test_dir> --microcbr_path src/microCBR --out_dir ./diagnosis_results
  ```

## 四、RQ3 退化指纹构造

`preprocessing/new_gaia_data_change/data_converter.py` 支持 `--dropout` 控制指纹特征丢失率，用于构造 RQ3 退化指纹；相关参数见脚本内 argparse 定义。

## 已验证范围

- 已在本仓库内完成全部 Python 文件的语法检查（`py_compile`）和敏感路径清理（个人目录/内网地址已改为相对路径或占位地址）。
- 原始数据集与生成结果未上传，因此完整实验流程尚未在新目录结构中重新跑通；本地运行时如遇路径问题，请优先检查 `MICROCBR_DATA_ROOT`、`--work_dir` 与各预处理脚本的 `--input/--output` 参数。
- 核心代码基于原始 MicroCBR 实现（上游仓库：https://github.com/XDUApex/MicroCBR）；`chaos-simulator` 为其配套的故障注入与数据采集组件。
