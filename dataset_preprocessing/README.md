# 公共数据集预处理与 RQ3 退化数据构造

本目录存放实证论文《Mind the Gap》在四个公开数据集（GAIA、AIOps22、TrainTicket、OnlineBoutique）上共用的前置数据集清洗、格式统一、统计校验以及 **RQ3 数据质量退化场景**（Network / Load / Storage）构造脚本。原始数据集下载来源见[仓库首页原始数据集表](../README.md#原始数据集)。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| [aiops22/](aiops22/) | AIOps22 原始日志、指标、调用链与 Ground Truth 清洗脚本、UTC+8 时区校正及时间戳/状态码核查工具 |
| [common/](common/) | 跨数据集公共脚本：按服务重组（`cutService.py`）、补齐故障持续时间与结束时间（`addGroundTruth.py`）、数据集规模与实体统计（`datasummary.py`）、故障类型样本统计（`count_fault_cases.py`） |
| [rq3_degradation/](rq3_degradation/) | 对应论文 Section 4.3 / Table 11 的受控数据质量退化构造脚本，为四个数据集分别生成 `scene1_network`、`scene2_load`、`scene3_storage` 三个退化版本 |

## 常用运行方式

### 1. AIOps22 原始数据清洗

将 `aiops22/process_*.py` 置于解压后的 AIOps22 原始目录（或按脚本中的相对目录结构放置 `AIOpsData22/{date}/cloudbed/...` 与 `AIOpsData22/groundtruth/`），依次运行：

```bash
python process_log.py
python process_metric.py
python process_trace.py
python process_groundtruth.py
```

清洗完成后可用 `check_timestamps.py` 和 `status_code.py` 核查时区对齐与字段完整性。

### 2. 通用重组与统计校验

```bash
python dataset_preprocessing/common/datasummary.py <aiops_dir> <ob_dir> <tt_dir> <gaia_dir>
python dataset_preprocessing/common/count_fault_cases.py <aiops_dir> <ob_dir> <tt_dir> <gaia_dir>
```

- `common/cutService.py`：将统一目录结构的日志、指标、调用链按服务名切分重组，便于需要按服务读取的方法使用。
- `common/addGroundTruth.py`：为缺少 `duration` / `ed_time` 列的 `groundtruth.csv` 补全对应字段。

### 3. 构造 RQ3 退化数据集

四个脚本分别对应 GAIA、AIOps22、OnlineBoutique 和 TrainTicket：

- `rq3_degradation/generate_gaia_rq3.py`
- `rq3_degradation/generate_aiops_rq3.py`
- `rq3_degradation/generate_ob_rq3.py`
- `rq3_degradation/generate_tt_rq3.py`

通过环境变量指定输入（清洗后的单数据集目录，含日期子目录）与输出根目录：

```bash
DEGRADATION_SOURCE_DIR=datasets/NewDataset/aiops \
DEGRADATION_TARGET_DIR=datasets/RQ3 \
python dataset_preprocessing/rq3_degradation/generate_aiops_rq3.py
```

每个脚本都会生成三类受控退化数据：
- `*_scene1_network`：网络抖动（日志/指标/调用链丢包、时间戳偏移、指标噪声、延迟抖动）
- `*_scene2_load`：系统高负载（日志降采样、指标降频与截断、调用链慢调用优先采样）
- `*_scene3_storage`：存储与传输受限（日志截断与时间窗裁剪、指标采样/量化裁剪、调用链字段精简）

[返回仓库首页](../README.md) · [查看上传步骤](../CONTRIBUTING.md)
