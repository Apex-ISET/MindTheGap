# Eadro 数据预处理

[返回 Eadro](../README.md) · [公共数据清洗](../../dataset_preprocessing/README.md) · [数据集配置](../configs/)

## 从每日数据到测试窗口

| 步骤 | 实现 | 输入与输出 |
| --- | --- | --- |
| 1. 选择日期和节点 | [prepare.py](prepare.py) | 读取数据集配置，保持实验时的节点编号、指标顺序和有向边顺序 |
| 2. 整理标签和遥测 | [telemetry.py](telemetry.py) | 按天生成故障记录、服务指标、调用耗时和 Drain3 日志模板 |
| 3. 生成窗口特征 | [single_process.patch](single_process.patch) | 还原为 `single_process.py`，计算逐节点的指标、调用延迟和日志事件强度 |
| 4. 组装并划分窗口 | [prepare.py](prepare.py) | 将三种特征与根因节点、故障类型和时间区间绑定，按历史顺序写入训练集和测试集 |

所有命令均从 `Eadro/` 执行。运行特征提取前请按[环境说明](../README.md#还原实验代码)还原模块。以下示例指定输入根目录与独立的输出根目录。

```bash
python preprocessing/prepare.py TT --input-root ../datasets/processed --check
python preprocessing/prepare.py TT --input-root ../datasets/processed --data-root data
python scripts/run.py TT --data-root data --modalities TML TM
```

`--check` 只核对输入文件是否存在且非空、标签摘要、划分索引和各故障的测试窗口数。它不会生成特征或启动训练。完整预处理需要较多内存和磁盘，AIOps22 的历史训练、测试窗口文件合计约 18 GiB。

## 输入约定

输入路径为 `<input-root>/<dataset_dir>/<YYYY-MM-DD>/`。日期和 `dataset_dir` 见 [GAIA](../configs/GAIA.json)、[AIOps22](../configs/AIOps22.json)、[OB](../configs/OB.json)、[TT](../configs/TT.json)。

| 每日文件 | 需要的字段 | 用途 |
| --- | --- | --- |
| `groundtruth.csv` | `st_time`、`ed_time`、`anomaly_type` 以及 `instance` 或 `service` | 解析根因和起止时间，得到当日首个故障开始至最后一个故障结束的范围 |
| `metric/*.csv` | `timestamp`、`cmdb_id`、`value` | 按节点和指标重排，同一秒同一指标取最后一条读数 |
| `log/log.csv` | `timestamp`、`service`、`message` | 清理控制字符，按[Drain3 配置](drain3.ini)学习模板并匹配事件 |
| `trace/trace.csv` | `timestamp`、`service_name`、`st_time`、`ed_time` | 按时间戳和节点汇总调用耗时，保留原实现先分别取整再相减的处理 |

- 遥测时间戳以秒为单位。GAIA、AIOps22 以实例定位，无时区的标签时间按 UTC+8 解释。OB、TT 以服务定位，无时区的标签时间按 UTC 解释。带时区的时间直接使用其偏移量。
- GAIA 从指标文件名去掉首段前缀，从 `cmdb_id` 取最后一段。OB、TT 从 Pod 名去掉末尾两个由连字符分隔的字段。AIOps22 保留完整实例名。
- AIOps22 的每日标签中有 30 条记录，历史窗口所用的标签文件含 29 条。为还原原实验，配置的 `exclude_faults` 只匹配缺少的那条 `checkoutservice2-0` 进程中止记录。原实验排除它的原因尚未确认。
- 原始脚本以目录下标选日，不同处理阶段也曾保留不同数量的日期。这里用实际生成窗口的日期重建各模态输入，只保留配置图中的节点。重建后的模板、特征和目录大小可能与历史缓存有差异。

## 窗口和历史划分

窗口长 10 秒，步长 1 秒。沿用实验代码的终点边界和重叠规则，窗口起点或终点落在故障区间内时，按标签顺序取首个匹配的根因。没有匹配时根因为 `-1`。训练和测试都保留正常窗口，定位命中率只统计故障窗口。

原始切分发生在设置训练随机种子之前。为保留历史顺序，[划分文件](../configs/splits/)从实验机的训练和测试窗口恢复，每行只含 `partition` 和 `window_index`。索引从零开始，按配置中的日期顺序拼接，各日内部按起始秒排序。训练、测试数分别取窗口总数的 70% 和 30% 后向下取整，每个数据集各有一个窗口未分配。

标签摘要、窗口总数或分故障支持数不一致时，程序停止使用这份历史划分。若研究新的日期或切分策略，需要重新定义划分并另存结果。

## 缓存和输出

默认根目录为 `Eadro/data/`，内部名称依次为 `new_gaia`、`aiops`、`ob` 和 `tt`。

```text
data/
├── parsed_data/<内部名称>/
│   ├── groundtruth/records0.json
│   ├── log/templates.json, logs0.csv
│   ├── metric/0/<节点名>.csv
│   └── trace/traces0.json
└── chunks/<内部名称>/
    ├── metadata.json
    ├── chunk_train.pkl
    └── chunk_test.pkl
```

多日数据按配置日期从 0 递增编号。已有与历史版本一致的 `parsed_data/` 时可跳过每日转换。

```bash
python preprocessing/prepare.py OB --from-parsed --data-root data --check
python preprocessing/prepare.py OB --from-parsed --data-root data
```

上述构建命令拒绝覆盖已有窗口目录。已有完整的 `parsed_data/` 和 `chunks/` 时直接调用 [run.py](../scripts/run.py) 或 [replay.py](../scripts/replay.py)。复跑的预处理计时包括窗口特征处理和切分写盘，不包含前面的每日文件转换。
