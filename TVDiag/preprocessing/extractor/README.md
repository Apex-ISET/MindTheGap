# TVDiag 事件提取与核验

从 `TVDiag/` 目录执行以下命令。先按[环境说明](../../README.md)安装依赖。只核验和归档事件包时，Python 标准库即可。

## 选择输入

| 手头的数据 | 命令 | 输出或用途 |
| --- | --- | --- |
| 含 `label.csv` 和 `raw/` 的历史事件包 | `verify` | 只读核对案例、图和文件指纹 |
| 对应的标签和散放的事件文件 | `pack` | 规范文件名，逐字节复制六个文件 |
| [公共清洗](../../../dataset_preprocessing/README.md)后的按日遥测 | `extract` | 重新拟合检测器并生成新事件包 |

`extract` 是对实验机留存的 TVDiag 提取代码的整理和适配。原脚本使用特定场景的绝对路径，部分步骤还需要已存在的中间文件。**新生成的事件不能直接用于声称复现历史成绩。** 如果要核对论文数据，优先核验原始归档，保留其版本信息和嵌入来源。

### 核验或整理归档

```bash
python preprocessing/extractor/prepare.py verify data/gaia

# 已有标签与独立的事件目录，目标目录须尚不存在
python preprocessing/extractor/prepare.py pack \
  --labels ../archive/tt/label.csv --events ../archive/tt/events --output data/tt
```

`--events` 指向直接存有 JSON 的目录。支持 `metric/metrics`、`trace/traces`、`log/logs` 两种命名以及 `nodes.json`、`edges.json`。同类文件同时出现时会报错。`pack` 不读取、不复制序列化嵌入。

### 从按日遥测提取

每个日期目录需要 `groundtruth.csv`、`metric/*.csv`、`trace/trace.csv` 和 `log/log.csv`。输入目录指向这些日期目录的上一级。四行命令可按数据集分别执行，目标目录已存在时会停止。

```bash
P=../datasets/processed
python preprocessing/extractor/prepare.py extract --dataset tt --input "$P/NewDataset/tt" --output data/tt
python preprocessing/extractor/prepare.py extract --dataset ob --input "$P/NewDataset/ob" --output data/ob
python preprocessing/extractor/prepare.py extract --dataset aiops22 --input "$P/NewDataset/aiops" --output data/aiops22
python preprocessing/extractor/prepare.py extract --dataset gaia --input "$P/new_GAIA" --output data/gaia
```

| 数据集 | 标签时间的默认时区 | 训练 / 测试标签数 |
| --- | --- | ---: |
| GAIA | UTC+8 | 160 / 939 |
| AIOps22 | UTC+8 | 134 / 40 |
| TT | UTC | 7 / 38 |
| OB | UTC | 8 / 48 |

[prepare.py](prepare.py) 按日期和文件内行序串联标签，GAIA 从 2021-07-04 开始。按表中数量取前段训练、后段测试。四份历史标签的 `index`、`service`、`instance`、`anomaly_type`、`st_time`、`data_type` 和归档日期 `datetime` 已逐行核对。若输入顺序或划分不同，使用 `--labels path/to/label.csv` 明确提供前六个字段，包含训练集和测试集，整数索引不得重复。生成预测编号时优先使用 `datetime`，缺失时用 `date` 或开始日期。可用 `--utc-offset-hours` 覆盖无时区时间的默认偏移。

## 提取流程

1. [windows.py](windows.py) 把秒或毫秒时间戳统一为秒。按故障开始时刻取前 60 分钟和后 20 分钟的开区间。遇到跨日窗口时读取已有的相邻日期，数据集边界之外的部分不补值。CSV 分块读取，调用链按案例暂存在系统临时目录，以便关联分属不同块的父子跨度。
2. [detectors.py](detectors.py) 用训练案例的故障前窗口拟合指标与调用链基线。指标按实体和 KPI 计算均值与样本标准差，记录首次超出三倍标准差的方向。调用链按 `trace_id` 和父跨度号联合关联，按调用方、被调方及可用 URL 分组。训练、检测窗口分别为 300 和 30 秒，对平均耗时及各状态码计数使用 5 棵树的隔离森林。GAIA 统计 HTTP 400、500，其他数据集统计 1、2、4、9、13、14。无基线的分组不产生异常事件。
3. 用训练案例的故障后日志拟合 Drain3，使用原[掩码与聚类配置](drain3.ini)。保留按出现次数排序靠前的低频一半模板，以及含 `error`、`fail` 或 `exception` 的模板。按服务与模板编号去重。
4. [pipeline.py](pipeline.py) 从观测到的实体建图，边从被调方指向调用方。TT、OB 以指标中实际出现的 Pod 匹配服务，多个候选时展开为多条边和事件。不会根据真实根因补节点。这个映射会改变候选范围，尤其是 TT。

## 输出与首次建图

`pack` 和 `extract` 都会生成 `label.csv`、`raw/{metrics,traces,logs,nodes,edges}.json` 和 `manifest.json`。清单记录输出文件的 SHA-256、事件数量、标签划分、局部图缺失根因的案例编号。检查包括事件字段数、案例键、节点唯一性和边下标。根因在全部图中均不存在时会报错。有清单时，`verify` 还会比对六个文件的指纹。文件指纹相同只能证明文件内容一致，无法追溯其生成时的原始遥测。

[EventProcess.py](../process/EventProcess.py) 读取 `data/<数据集小写>/`。对新事件包，首次运行时将对应 `configs/<数据集>/TML/config.yaml` 的 `reconstruct` 设为 `true`，执行相应的实验入口，例如 `python scripts/run_tt_ablation.py --modalities TML`。训练入口会先生成 `tmp/{metric,trace,log}.pkl` 再训练模型。开始计时实验前恢复原配置，记录是否重建了嵌入。不同事件包之间不要共用旧嵌入。

## 与归档的差异

- GAIA 历史事件与上游提交一致，详见[获取步骤](../../README.md)。重新提取使用上述适配规则。
- AIOps22 的历史五份 JSON 与一份标为 `aiops_scene2_load` 的事件归档完全一致，尚无完整输入清单可判定其使用的遥测版本。历史图缺失 3 个训练根因和 1 个测试根因。
- TT、OB 归档存在八位十六进制日志标识、包含操作名的 `SLOW` 调用链事件及固定图。留存的提取脚本使用 Drain 模板编号及 `PD` 等事件。两种表示和候选节点范围有差异，应分别记录实验结果。

运行 `python preprocessing/extractor/test_extractor.py` 可检查跨日时间窗口、训练测试划分、同名跨度、Pod 映射、事件归档和无效图。
