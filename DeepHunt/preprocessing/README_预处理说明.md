# 按故障类型和模态组合的数据预处理说明

## 预处理脚本

位置: `preprocessing/preprocess_by_fault_and_modality.py`

## 数据结构

```
DeepHunt/data/new_GAIA_by_fault/
├── access_permission_denied_exception/
│   ├── cases.csv                           # 该故障类型的所有案例
│   ├── TML_all_modalities/                 # 7 种模态组合之一
│   │   ├── cases.csv
│   │   ├── feature_dimensions.json
│   │   ├── samples/
│   │   │   └── samples.pkl
│   │   ├── edges.json
│   │   └── graphs_info/
│   │       └── node_hash.pkl
│   ├── TL_trace_log/
│   ├── ML_metric_log/
│   ├── TM_trace_metric/
│   ├── T_trace_only/
│   ├── M_metric_only/
│   └── L_log_only/
├── file_moving_program/
│   ├── ... (相同结构)
├── login_failure/
│   ├── ... (相同结构)
├── memory_anomalies/
│   ├── ... (相同结构)
└── normal_memory_freed_label/
    ├── ... (相同结构)
```

## 7 种模态组合

| 模态名称 | 包含模态 | Metric | Log | Trace | 总维度 |
|---------|---------|--------|-----|-------|--------|
| TML_all_modalities | 全部三模态 | 183 | 768 | 10 | 961 |
| TL_trace_log | Trace + Log | 0 | 768 | 10 | 778 |
| ML_metric_log | Metric + Log | 183 | 768 | 0 | 951 |
| TM_trace_metric | Trace + Metric | 183 | 0 | 10 | 193 |
| T_trace_only | Trace 仅 | 0 | 0 | 10 | 10 |
| M_metric_only | Metric 仅 | 183 | 0 | 0 | 183 |
| L_log_only | Log 仅 | 0 | 768 | 0 | 768 |

## 数据统计

| 故障类型 | 案例数 | 样本数 |
|---------|--------|--------|
| access permission denied exception | 15 | 14 |
| file moving program | 36 | 36 |
| login failure | 527 | 8 |
| memory_anomalies | 505 | 8 |
| normal memory freed label | 16 | 0 |

**总计**: 5 种故障类型 × 7 种模态组合 = **35 个数据集**

## 如何使用

### 1. 修改主训练脚本

在 `main.py` 中修改以下内容:

```python
# 选择要训练的故障类型
FAULT_TYPE = 'login_failure'

# 选择要使用的模态组合
MODALITY_COMBINATION = ['metric', 'log', 'trace']  # 或其他组合

# 选择数据集
DATASET_NAME = f'new_GAIA_by_fault/{FAULT_TYPE}/TML_all_modalities'

# 或者使用其他模态版本的路径
# DATASET_NAME = f'new_GAIA_by_fault/{FAULT_TYPE}/TL_trace_log'
# DATASET_NAME = f'new_GAIA_by_fault/{FAULT_TYPE}/M_metric_only'
```

### 2. 配置修改

相应的 `config` 文件需要指向新的数据集目录:

```python
config_file = os.path.join(CONFIG_DIR, f"{FAULT_TYPE}.yaml")
dims_path = os.path.join(BASE_DATA_DIR, DATASET_NAME, 'feature_dimensions.json')
```

### 3. 运行训练

```bash
cd DeepHunt
python src/main.py
```

## 模态选择指南

### 示例 1: 仅使用 Trace 模态

```python
# 在 main.py 中
FAULT_TYPE = 'login_failure'
DATASET_NAME = 'new_GAIA_by_fault/login_failure/T_trace_only'
MODALITY_COMBINATION = ['trace']
```

### 示例 2: 使用 Metric 和 Log，不使用 Trace

```python
FAULT_TYPE = 'memory_anomalies'
DATASET_NAME = 'new_GAIA_by_fault/memory_anomalies/ML_metric_log'
MODALITY_COMBINATION = ['metric', 'log']
```

### 示例 3: 使用所有模态进行全面训练

```python
FAULT_TYPE = 'file_moving_program'
DATASET_NAME = 'new_GAIA_by_fault/file_moving_program/TML_all_modalities'
MODALITY_COMBINATION = ['metric', 'log', 'trace']
```

## 设计特点

1. **独立的故障类型数据集**: 每个故障类型有独立的数据，包含该故障类型对应的所有时间戳的样本
2. **模态灵活组合**: 同一个故障类型的数据在 7 个不同的模态版本中可用，满足不同的研究需求
3. **一致的维度信息**: 每个模态版本的 `feature_dimensions.json` 自动调整维度信息，模型可以直接读取使用
4. **完整的图结构**: `edges.json` 和 `graphs_info/` 在所有版本中保持一致

## 重要说明

- `normal_memory_freed_label` 故障类型的样本数为 0，可能是因为原始数据中没有对应的时间戳
- 不同故障类型的样本数差异较大（8-36 之间），这反映了原始数据的真实分布
- 特征维度的调整在 `feature_dimensions.json` 中反映，模型需要从该文件读取实际的维度信息

