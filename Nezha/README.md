# Nezha

本目录依照 [IntelligentDDS/Nezha](https://github.com/IntelligentDDS/Nezha/tree/d8140101fdb4e7dfb60d3ef9f64706f382b68470) 的事件图、模式比较和候选排序实现整理，保留上游 [MIT 许可证](LICENSE)。

| 目的 | 入口 | 覆盖范围 |
| --- | --- | --- |
| 核对已有实验记录 | [RQ2/](RQ2/) | 保留的 TrainTicket（TT）和 OnlineBoutique（OB）实验脚本 |
| 准备输入 | [preprocessing/](preprocessing/) | 原始数据转换、标签筛选、正常和故障窗口提取、三种降质场景 |
| 重新运行四个数据集 | [run_study.py](run_study.py)、[src/common_replay.py](src/common_replay.py) | TT、OB、GAIA、AIOps22 的消融、耗时和资源记录、逐案例证据 |
| 汇总 RQ1 至 RQ3 | [summarize.py](summarize.py) | 按故障类型统计命中率，计算成本和效率，配对比较降质前后的结果 |
| 复查 RQ4 | [src/](src/)、[preprocessing/data_integrate.py](preprocessing/data_integrate.py) | 结合事件图和候选证据进行人工评估 |

**来源与范围**　服务器保留了 TT 和 OB 的 RQ2 入口。四数据集统一入口、GAIA 和 AIOps22 适配、降质回放和汇总程序按现有算法补写。它们生成新的运行记录。论文中的历史测量和条件重构值应与这些输出分别引用。

## 安装

在 Linux 上使用 Python 3.11，从 MindTheGap 根目录执行。后续命令均在 `Nezha/` 下运行。

```bash
cd Nezha
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

TT 和 OB 还需要上游的正常窗口、完整故障清单和模板。已有对应版本时，可直接把上游目录传给准备脚本。

```bash
git clone https://github.com/IntelligentDDS/Nezha.git ../../Nezha-upstream
git -C ../../Nezha-upstream checkout --detach d8140101fdb4e7dfb60d3ef9f64706f382b68470
python preprocessing/prepare.py ../../Nezha-upstream
```

准备脚本检查故障数、输入目录和两份 Drain3 模板的校验值，链接 `construct_data/`、`rca_data/`、`metric_threshold/`，复制模板状态。请保留上游目录。TT 在 2023-01-29 和 01-30 分别有 28、17 例。若第一天只有 5 例，请换用完整清单。OB 在 2022-08-22 和 08-23 分别有 24、32 例。

## 一、复跑保留下来的两个 RQ2 脚本

T 表示调用链，M 表示指标，L 表示日志。Nezha 用调用链构图，支持 `TML`、`TM`、`TL`、`T`。不支持的 `ML`、`M`、`L` 不计入比较。

```bash
python RQ2/run_trainticket_rq2.py --all
python RQ2/run_onlineboutique_rq2.py --all
python summarize.py --archived RQ2/outputs --out reports/original
```

只看一种配置时，把 `--all` 换成 `--modality TL` 等。加 `--max-cases 1` 可快速试跑，文件写入 `RQ2/outputs_smoke/`。完整输出位于 `RQ2/outputs/{TT,OB}/`。每个配置都保留逐案例排名和资源记录。原脚本的 `PRIMITIVE_STATS` 是整套数据的预统计值。历史入口 `python -m src.main --ns ts --level service` 只选 TT 第一天，可能改写本地模板状态。

复跑时核对了 101 个案例的四种配置，404 条记录的根因排名、候选数量和命中字段均与存档一致。耗时和内存随环境变化。原 RQ2 脚本只用 T 时，TT 和 OB 的 HR@5 分别是 7/45 和 10/56，与论文 RQ1 的零值有差异。论文另对 OB 的 TM 和 TL 进行了条件重构。汇总程序始终按输入的逐案例排名计算，不替换或校准数值。

## 二、四数据集统一回放

### 准备公共 CSV

已有按日期整理的公共 CSV 时，跳过转换，直接用该目录作为 `--clean` 参数。原始数据来源见[仓库首页](../README.md#原始数据集)。

```bash
python preprocessing/convert_raw.py --dataset TT --raw rca_data --out common/TT
python preprocessing/convert_raw.py --dataset OB --raw rca_data --out common/OB
python preprocessing/convert_raw.py --dataset GAIA --raw /path/to/MicroSS --out common/GAIA
```

- **TT、OB**　解析注入时间、嵌套 JSON 日志、调用链及 CPU 和内存使用率。移除部署后缀，按服务评估。使用指标行的 UTC 时间文本，以免受 OB 部分错误的纪元时间戳影响。
- **GAIA**　采用 [MicroSS release-v1.0](https://github.com/CloudWise-OpenSource/GAIA-DataSet/tree/release-v1.0/MicroSS) 的 2021 年 7 月数据。解压分卷后，输入目录下应有 `business/`、`trace/`、`metric/` 和 `run/run_table_2021-07.csv`。脚本核对原 CSV 的 SHA-256，按 [gaia_july_rows.txt](preprocessing/gaia_july_rows.txt) 选取与服务器标签匹配的 1,099 条记录。行号从 0 开始，跳过表头，按 CSV 记录计数。跨日故障保留记录日期，窗口按实际故障开始时间计算。
- **AIOps22**　使用仓库的[公共清洗脚本](../dataset_preprocessing/README.md)。将 `../dataset_preprocessing/aiops22/process_*.py` 放入已解压的 `AIOpsData22/`，依次运行 `process_log.py`、`process_metric.py`、`process_trace.py` 和 `process_groundtruth.py`。将同级 `NewDataset/aiops` 链接到 `common/AIOps22`，或直接使用其实际路径。排除节点标签，保留 86 个 Pod 级和 88 个服务级故障。按这五天的原始命名恢复清洗时缩短的 `*2-0` 实例标识。

每天的输入目录结构如下。转换程序只提取 Nezha 需要的指标。支持的文件名见 [prepare_common.py](preprocessing/prepare_common.py) 中的 `KPIS`，兼容 GAIA 的双 `.csv.csv` 后缀。

```text
YYYY-MM-DD/
├── groundtruth.csv        # st_time, instance, service, level, anomaly_type
├── trace/trace.csv        # timestamp, service_name, trace_id, span_id, parent_id, st_time, ed_time, message
├── log/log.csv            # timestamp, service, message
└── metric/<kpi>.csv       # timestamp, cmdb_id, value
```

### 提取窗口、运行及汇总

以下命令假定四个输入目录已按 `common/<数据集名>` 准备好。可以把循环中的数据集列表缩减为其中任意一个。只做 RQ1 和 RQ2 时，省略降质生成命令、`--rq3-root degraded` 以及内层场景循环。

```bash
set -e
for ds in TT OB GAIA AIOps22; do
  python preprocessing/degrade.py --dataset "$ds" --clean "common/$ds" --out degraded --seed 2
  python preprocessing/prepare_common.py --dataset "$ds" --clean "common/$ds" \
    --out windows --rq3-root degraded
  python run_study.py --dataset "$ds" --windows windows --out results --modality all
  for scene in network load storage; do
    python run_study.py --dataset "$ds" --scenario "$scene" --windows windows \
      --out results --modality TML
  done
done
python summarize.py --results results --out reports/replay
```

- 已有退化数据时，跳过 `degrade.py`，将 `--rq3-root` 指向场景目录的父目录。目录名由 `tt`、`ob`、`new_GAIA`、`aiops` 与 `_scene1_network`、`_scene2_load`、`_scene3_storage` 拼接。生成器复用[公共退化函数](../dataset_preprocessing/rq3_degradation/)，按日期和文件处理。种子 2 用于新回放，历史随机状态未知。
- 加 `--limit 1` 到 `prepare_common.py` 可只抽第一个故障。重复运行请指定新输出路径，防止混入旧数据。按日期提取步骤仍会读取当天的输入文件。
- `run_study.py` 给每种配置启动独立进程。逐案例结果和资源统计保存在 `results/<数据集>/<场景>/<配置>/cases.csv` 和 `profile.json`。可运行 `python -m unittest discover -s tests` 检查小型合成样例，无需下载实验数据。

### 补写部分的假设

1. 故障窗口取注入后两分钟所在的整分钟。TT、OB 标签按 UTC 解释，GAIA、AIOps22 按 UTC+8 解释。遥测时间戳使用秒。
2. TT、OB 使用原入口指定的 `construct_data` 正常窗口。GAIA 默认取 2021-07-02 12:00，AIOps22 默认用故障当日 00:10。这两项是新选定的参考时刻，可向准备脚本传入 `--references` 和日期映射 JSON，如 `{"2021-07-04":"2021-07-02 12:00"}`。三个退化场景均沿用干净参考窗口和同一批标签。
3. 优先按 trace ID、span ID 和实体关联日志。GAIA 在同一调用链、同一实例内选择结束时间最近的 span。AIOps22 缺少关联 ID 时，允许在同一实例内按结束时间相差不超过 1 秒匹配。时序匹配可能引入误差。
4. 使用可用的 CPU、内存序列和跨服务延迟生成告警。GAIA 的资源占比乘 100，AIOps22 的 CPU 秒数按一分钟换算，内存按使用量与上限之比计算。每种配置单独建立 Drain3 日志词表，复用事件图、支持度和候选排序逻辑。数据格式、日志关联和参考窗口均会影响排名。

### 输出解读

| 输出 | 计算方式 |
| --- | --- |
| `coverage.csv` | TML 的标签数、可评估数、缺失调用链数，以及可评估案例中缺少日志、未关联日志或缺少指标的数量 |
| `rq1.csv` | 各故障类型及全体案例的 HR@1、HR@3、HR@5 和 MRR。排名 0 表示已运行但未列出正确根因，空排名表示缺少必要输入 |
| `rq2.csv` | 在同一数据集的四种配置内做最小最大归一化，常量项记 0。总成本为 0.4 倍数据成本加 0.6 倍计算成本。HR@5 至少为 0.5 才进入效率比较。四种配置不齐时跳过该组 |
| `rq3.csv` | 仅比较两侧均有排名记录的相同案例，单列排除数。相对下降百分比为 100 ×（干净 HR@5 − 退化 HR@5）/ 干净 HR@5，分母为 0 时留空 |
| `rq3_macro.csv` | 四个数据集的 TML 相对下降值都有效时，计算等权平均，保留负值 |

统一入口的 `size_gb` 统计所选模态实际用到的去重故障窗口 CSV 字节数，`n_records` 为输入标签数。预处理时间包含窗口读取和事件建模，离线 CSV 转换与场景生成时间另计。没有独立训练阶段。只读原 RQ2 脚本输出时，汇总目录只生成 `rq1.csv` 和 `rq2.csv`。

**历史数据差异**　服务器公共 CSV 的 OB 有 23 个干净故障窗口没有日志。用上游数据重新转换后，这些窗口都有日志，TML 的 56 个排名中有 17 个发生变化。GAIA 有 93 个干净窗口缺少所选指标，AIOps22 有 1 个窗口缺日志。服务器存档的 Load 场景中，TT 有 21 例、GAIA 有 11 例缺调用链。更换数据版本或重新抽样时，应先查看 `coverage.csv`。

## 三、RQ4 人工复查

```bash
python run_study.py --dataset TT --windows windows --out evidence-run --modality TML --evidence
```

在对应配置目录的 `evidence.jsonl` 中查看每个案例的候选排名、得分、事件对、正常与故障支持度、深度和告警。该选项增加额外处理，资源测量请另行运行。五个维度由评估者结合实现与证据人工判断。

| 维度 | 复查要点 |
| --- | --- |
| 语义保真度 | 检查 [common_windows.py](preprocessing/common_windows.py) 中的服务归一化和日志关联是否符合实际部署 |
| 因果纯度 | 检查 [data_integrate.py](preprocessing/data_integrate.py) 的父子关系和时序边，区分观测关联与因果证据 |
| 算法透明度 | 在 [rank_candidates](RQ2/run_onlineboutique_rq2.py) 中核对阈值、候选筛选与排序规则 |
| 推理直观性 | 对照正常和故障窗口的事件对支持度，解释候选为何被选中 |
| 原子性与可追溯性 | 按时间和实体回查窗口中的 span、日志与指标，留意时间近似匹配和仅由告警产生的候选 |
