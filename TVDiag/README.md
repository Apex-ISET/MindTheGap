# TVDiag

本目录整合了论文实验用的两个工程，覆盖 RQ1 和 RQ2。

- **实验入口来自 `TVDiag-new`**。[运行脚本](scripts/)读取 [28 份配置](configs/)，由 [runner.py](src/common/runner.py) 控制模态组合、启动训练、评估并统计耗时。
- **事件提取、事件处理和模型来自 `TVDiag`**。[extractor](preprocessing/extractor/README.md) 将按日遥测转换为事件包，也可核验和整理历史事件包。[EventProcess.py](preprocessing/process/EventProcess.py) 从事件包构建案例图，[TVDiag.py](src/core/TVDiag.py) 负责训练，[MainModel.py](src/core/model/MainModel.py) 输出根因节点与故障类型的预测分数。

整理后，这两个工程的代码都从当前方法目录加载。上游为 [WHU-AISE/TVDiag，cf6f334](https://github.com/WHU-AISE/TVDiag/tree/cf6f334887036f363807bac1b8995c3b6f47c5db)，保留其 [MIT 许可证](LICENSE)。实验版本保留了对数据集配置、图编码器、数据集处理、事件处理与评估的修改。

[总体结果及故障分类](results/rq1/overall.csv) · [按故障类型统计](results/rq1/by_fault_type.csv) · [成本记录](results/rq2/costs.csv)

## 目录

| 路径 | 作用 |
| --- | --- |
| [src/core/](src/core/) | 图编码、损失函数、训练和模型实现 |
| [src/config/](src/config/) 和 [src/helper/](src/helper/) | 数据集超参数、评估和读写工具 |
| [src/common/runner.py](src/common/runner.py) | 一次运行完成 RQ1 评估和 RQ2 计时 |
| [preprocessing/extractor/](preprocessing/extractor/README.md) | 对齐标签和时间窗口，提取指标、调用链、日志事件，生成部署图和核验清单 |
| [preprocessing/process/](preprocessing/process/) | 读取事件包、生成或复用 FastText 嵌入、构建案例图和屏蔽模态 |
| [configs/](configs/) | 四个数据集各七种模态组合。T、M、L 分别表示调用链、指标、日志 |
| [scripts/](scripts/) | 按数据集执行，`--modalities` 可指定一个或多个组合 |

## 环境和数据

使用 Linux 独立环境。服务器环境记录为 Python 3.8.12、PyTorch 2.1.1、CUDA 12.1、torchdata 0.7.1、DGL 2.4.0（th21.cu121）。先配置匹配的 PyTorch、torchdata 和 DGL，再安装其余依赖。从仓库根目录开始。

```bash
cd TVDiag
python -m pip install -r requirements.txt
```

训练和成本评估需要两类输入。

1. **事件包** 放在本方法 `data/<数据集小写>/` 下，含 `label.csv` 及 `raw/{metrics,traces,logs,nodes,edges}.json`。`reconstruct: false` 时还要有 `tmp/{metric,trace,log}.pkl`。首次生成嵌入可将相应 TML 配置改为 `reconstruct: true`，运行后恢复原值，并注明重建对计时的影响。仅加载可信来源的序列化文件。
2. **按日遥测** 用于重新提取事件和统计 RQ2 输入规模，按[公共数据预处理](../dataset_preprocessing/README.md)放到仓库根目录 `datasets/processed/`。原实验部分配置依赖另一方法的缓存，整理版默认从对应的遥测目录计算。复跑的缓存和耗时可能有差别。

| 参数 | 事件包 | 遥测子目录 | 测试案例 |
| --- | --- | --- | ---: |
| GAIA | `data/gaia` | `new_GAIA`，从 2021-07-04 起 | 939 |
| AIOps22 | `data/aiops22` | `NewDataset/aiops`，2022 年 5 月 1、3、5、7、9 日 | 39 |
| OB | `data/ob` | `NewDataset/ob`，2022 年 8 月 22、23 日 | 48 |
| TT | `data/tt` | `NewDataset/tt`，2023 年 1 月 29、30 日 | 38 |

GAIA 事件包的标签、五份事件 JSON、三份嵌入文件与上游指定提交逐文件一致。可在本目录执行以下命令准备尚不存在的 GAIA 输入目录。

```bash
git clone https://github.com/WHU-AISE/TVDiag.git ../../TVDiag-upstream
git -C ../../TVDiag-upstream checkout --detach cf6f334887036f363807bac1b8995c3b6f47c5db
mkdir -p data
test -e data/gaia || cp -R ../../TVDiag-upstream/data/gaia data/gaia
```

在本方法目录下，可以核验已有归档，或使用[整理后的提取代码](preprocessing/extractor/README.md)从按日遥测生成新的事件包。下面两条命令分别核验 GAIA 和提取 TT。提取的目标目录需要尚不存在。

```bash
python preprocessing/extractor/prepare.py verify data/gaia
python preprocessing/extractor/prepare.py extract --dataset tt --input ../datasets/processed/NewDataset/tt --output data/tt
```

**历史结果使用原事件包。** TT、OB 归档的日志标识、调用链事件和图与当前提取规则有差异。AIOps22 的五份事件与图文件和标记为 `aiops_scene2_load` 的归档内容一致，原始遥测版本仍需核实。新提取结果需单独评测，不能直接替代归档成绩。修改实验配置中的 `raw_dataset_dir` 只影响 RQ2 输入规模统计，模型输入取决于 `data/` 下的事件和嵌入。

## 运行与输出

```bash
python scripts/run_gaia_ablation.py --modalities TML
```

省略 `--modalities` 可依次执行七种组合。完整运行需先备齐四个数据集的两类输入。

```bash
for d in gaia aiops22 ob tt; do
    python "scripts/run_${d}_ablation.py"
done
```

各组合输出位于 `configs/<数据集>/<模态>/outputs/`。其中 `<数据集小写>_<模态小写>/` 含预测、汇总和配置，`rq2/` 含推理耗时和资源记录。数据集汇总表写入 `configs/<数据集>/outputs/`。历史 `results/` 独立保留。

**RQ2 计时边界**　[runner.py](src/common/runner.py) 在调用 `EventProcess.process()` 前开始计算预处理耗时。单独运行 `extractor` 的耗时不在该字段内。若要报告从按日遥测开始的总耗时，需另记事件提取时间和嵌入重建设置。

## 核验范围

已加载 28 份配置和四个入口，确认实验、模型及事件处理模块都来自本目录。使用四个数据集已有的事件包和嵌入，在 CPU 上构建训练图与测试图，并对每个数据集的首个 TML 测试样本执行了前向计算。根因及故障类型输出的维度正确，数值均为有限值。此检查采用初始化的模型，未重训模型或复测精度。

四份历史事件包已核验，自动整理的标签与归档的七个关键字段逐行一致。AIOps22 有 134 个训练标签和 40 个测试标签，其中 3 个训练案例和 1 个测试案例缺少局部根因节点，按 [EventProcess.py](preprocessing/process/EventProcess.py) 的过滤逻辑保留 131 个训练案例和 39 个测试案例。历史预测和计时文件已核对，尚未逐项对照论文定稿。

另从按日遥测运行了[新提取流程](preprocessing/extractor/README.md)。TT 全部 45 例、OB 全部 56 例、GAIA 和 AIOps22 各 4 例均完成事件生成、FastText 嵌入重建和构图。GAIA 和 AIOps22 的抽样取自训练、测试分界前后各两例。这项检查未重训 TVDiag 主模型。
