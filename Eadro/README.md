# Eadro

本目录整理自实证研究使用的 `Eadro_plf`。实验在已知故障是否发生的条件下，对图中的根因节点排序。每个数据集分别训练七种模态组合，一次运行同时输出 RQ1 定位结果和 RQ2 成本记录。

[总体命中率与 MRR](results/rq1/overall.csv) · [按故障类型查看 Top-1、Top-3、Top-5](results/rq1/by_fault_type.csv) · [成本记录](results/rq2/costs.csv)

## 目录与入口

| 路径 | 内容 |
| --- | --- |
| [preprocessing/](preprocessing/README.md) | 从按日标签、日志、指标和调用链生成图节点特征，构造并切分 10 秒窗口 |
| [src/](src/) | 实验补丁。还原后，`main.py` 加载窗口并构图，`model.py` 编码和融合模态，`base.py` 训练与评估，`utils.py` 输出成绩和成本 |
| [configs/experiment.json](configs/experiment.json) | 28 组实验共用的训练参数和七种模态的名称映射 |
| [configs/](configs/) | 四份数据集配置，包含日期、节点顺序、调用边、指标列表及[历史划分索引](configs/splits/) |
| [scripts/run.py](scripts/run.py) | 按数据集运行单个或多个模态组合，自动汇总结果 |
| [scripts/replay.py](scripts/replay.py) | 使用已有权重与测试窗口重新推理，对照历史结果 |
| [scripts/report.py](scripts/report.py) | 校验归档，或把单次实验生成的 CSV 转为仓库统一格式 |
| [results/](results/) | 2026 年 6 月 22–23 日的实验归档。新运行写入 `runs/`，与归档隔离 |

## 先核对归档

以下命令从仓库根目录开始。检查归档和预览命令只需要 Python 标准库，无需下载数据、安装深度学习环境或启动训练。

```bash
cd Eadro
python scripts/report.py
python scripts/run.py OB --modalities TML --dry-run
```

预期核对 28 组总体结果、161 行分故障结果、483 个分故障命中率和 84 个按窗口数加权的总体命中率。表中 `cases` 为有故障的测试窗口数，同一次注入可对应多个窗口。T、M、L 分别表示调用链、指标和日志。对外统一使用 TML、TM、TL、ML、T、M、L，前三项传给原模型时对应 MLT、MT、LT。

## 还原实验代码

实验基于 [BEbillionaireUSD/Eadro 的固定版本](https://github.com/BEbillionaireUSD/Eadro/tree/82ff9c9a7a58a9cd2b713aa78754a73c543a15db)。该版本未见明确的再分发许可，仓库提供实验改动和还原脚本。以下命令在 `Eadro/` 下执行，将上游副本放在 MindTheGap 仓库外。

```bash
git clone https://github.com/BEbillionaireUSD/Eadro.git ../../Eadro-upstream
git -C ../../Eadro-upstream checkout --detach 82ff9c9a7a58a9cd2b713aa78754a73c543a15db
python scripts/prepare_source.py ../../Eadro-upstream
```

[还原脚本](scripts/prepare_source.py)按[校验清单](scripts/source.json)核对输入和输出，再写入四个模型模块和 `preprocessing/single_process.py`。成功时显示 `Verified 5 Eadro modules.`。这些生成文件由 Git 忽略。脚本不会覆盖内容不同的本地文件。

实验环境为 Linux、Python 3.9.23、PyTorch 1.13.1、DGL 0.9.1，历史训练使用 CPU。请使用独立环境并准备好 C/C++ 编译工具。日志事件强度使用 hawkeslib。最后一条命令在临时目录中用小型合成数据完成一次预处理、训练、评测和导出。

```bash
python -m pip install numpy==1.26.4 Cython==3.1.2 wheel
python -m pip install --no-build-isolation -r requirements.txt
python preprocessing/test_pipeline.py
```

## 准备数据和运行

按[公共预处理说明](../dataset_preprocessing/README.md)准备每日数据，默认放在仓库根目录的 `datasets/processed/`。下表是本次实验实际进入窗口切分的日期。输入格式、时区和历史标签差异见[预处理说明](preprocessing/README.md)。

| 配置 | 数据子目录 | 日期 | 训练窗口 | 测试窗口 | 其中有故障 |
| --- | --- | --- | ---: | ---: | ---: |
| [GAIA](configs/GAIA.json) | `new_GAIA/` | 2021-07-20 | 57,626 | 24,697 | 4,805 |
| [AIOps22](configs/AIOps22.json) | `NewDataset/aiops/` | 2022-05-01 | 55,481 | 23,777 | 5,219 |
| [OB](configs/OB.json) | `NewDataset/ob/` | 2022-08-22、23 | 22,633 | 9,699 | 8,850 |
| [TT](configs/TT.json) | `NewDataset/tt/` | 2023-01-29、30 | 24,157 | 10,353 | 6,368 |

以 OnlineBoutique 为例，先检查数据和划分，再构造窗口，最后训练三模态模型。

```bash
python preprocessing/prepare.py OB --check
python preprocessing/prepare.py OB
python scripts/run.py OB --modalities TML
```

完整实验可在首次准备数据时执行以下循环。已有窗口时跳过预处理那一行。同一数据集的七组实验共用窗口，分别从头训练。默认随机种子为 42，批大小为 256，最多 50 轮。

```bash
for d in GAIA AIOps22 OB TT; do
    python preprocessing/prepare.py "$d"
    python scripts/run.py "$d"
done
```

新结果写入 `runs/<数据集>/<时间戳>/`。每种模态目录包含 `rq1.csv`、`rq2.csv` 和按参数摘要命名的模型子目录。汇总表位于同次运行的 `tables/rq1/` 与 `tables/rq2/`，字段与归档一致。

已有历史文件时，可以只重新评估。例如，下方命令从 `data/chunks/ob/` 读取测试窗口，在指定目录下查找配对的 `params.json` 和 `model.ckpt`。省略 `--modalities` 可核对该数据集全部七种组合。只加载可信来源的权重和序列化数据。

```bash
python scripts/replay.py OB --modalities TML --model-root /path/to/checkpoints --data-root data
```

## 结果适用范围

- **定位条件**　[模型改动](src/model.patch)使用真实故障状态替代检测器输出。Top-k 衡量已知故障窗口内的根因定位能力，不能用于判断端到端故障检测效果。
- **切分与选模**　10 秒滑动窗口按 1 秒步长生成，再按窗口随机切分。按日期核对，四个数据集的每个测试窗口都与至少一个训练窗口有时间重叠。[训练逻辑](src/base.patch)按测试集 HR@1 选择最佳轮次。两项都会影响对独立泛化能力的判断。
- **成本口径**　`n_records` 为训练和测试窗口总数。历史预处理耗时由同一数据集的七组实验共用，推理延迟按每批耗时除以批大小后取分位数。原实现的 `traces_avg_spans_per_trace` 按时间戳分组。与其他方法横向比较时需核对统计单位。
- **归档来源**　按实验机原始 CSV 汇总。AIOps22 的读、写 I/O 分别有 896 和 386 个故障测试窗口。写 I/O 在 TML 下的 Top-1、Top-3、Top-5 为 0.248705、0.487047、0.764249。曾有汇总表重复填入读 I/O 的数值，本目录保留经权重复核的实验机结果。

## 核验范围

已核对四个数据集的每日标签、历史窗口划分和节点边顺序。使用保存的测试窗口与权重重新推理，28 组的 483 个分故障命中率、84 个总体命中率和 28 个 MRR 均与原始记录在六位小数精度下一致。已跑通小型合成数据的完整流程。尚未从全部每日遥测重新提取特征、重训全部模型或重新测量历史成本。原始数据、窗口特征和模型权重未随仓库分发。
