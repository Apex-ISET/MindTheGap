# AIOps22 清洗与校验说明

本目录包含将 CCF 2022 国际 AIOps 挑战赛原始数据转换为实验统一格式的清洗脚本与核查工具。

## 脚本说明

| 脚本 | 作用 |
| --- | --- |
| `process_log.py` | 抽取原始容器日志并输出至 `NewDataset/aiops/{date}/log/log.csv` |
| `process_metric.py` | 整理容器级与服务级指标并输出至 `NewDataset/aiops/{date}/metric/` |
| `process_trace.py` | 修复 `cmdb_id` 服务名与 `parent_span` 列名，统一时间戳格式后输出 `trace/trace.csv` |
| `process_groundtruth.py` | 解析 `groundtruth-*.json` 并执行 UTC+8 时区对齐，输出各日期 `groundtruth.csv` |
| `check_timestamps.py` | 检查 `groundtruth.csv`、日志、指标与调用链时间戳范围及 UTC+8 对齐情况 |
| `status_code.py` | 统计 `trace.csv` 中 `status_code` 分布（支持传入目录参数或设置 `AIOPS_DATA_DIR`） |
| `data_type.py` | 合并多日 `groundtruth.csv` 并按时间划分 `train` / `test`（支持传入目录参数或设置 `AIOPS_GT_DIR`） |

## 数据注意事项

- **故障个数说明**：原始 `groundtruth` 记录的是全部实际注入的故障，部分故障注入间隔小于 10 分钟；赛事评测说明中剔除了间隔过短的样本。
- **时区对齐说明**：`log`、`metric`、`trace` 中的时间戳转为日期时间时，需按 **UTC+8** 与 `groundtruth.csv` 对齐。
