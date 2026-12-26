# Nezha

这里提供实验使用的 Nezha 代码和两套 RQ2 运行脚本。代码基于 [IntelligentDDS/Nezha](https://github.com/IntelligentDDS/Nezha/tree/d8140101fdb4e7dfb60d3ef9f64706f382b68470)（ESEC/FSE 2023），保留上游 [MIT 许可证](LICENSE)。本目录调整了模块导入和数据路径，移除了本机账号信息。

| 位置 | 内容 |
| --- | --- |
| [src/](src/) | 模式挖掘、候选根因排序、日志工具和原始实验入口 |
| [preprocessing/](preprocessing/) | 数据准备、指标告警、日志解析、事件图构建 |
| [log_template/](log_template/) | OnlineBoutique 和 TrainTicket 的 Drain3 配置 |
| [RQ2/](RQ2/) | 遥测组合消融、资源开销测量、逐案例排名和汇总 |

## 准备环境和数据

在 Linux 上使用 Python 3.11。以下命令从 MindTheGap 仓库根目录开始执行。上游数据单独下载，保留在仓库外。

```bash
cd Nezha
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

git clone https://github.com/IntelligentDDS/Nezha.git ../../Nezha-upstream
git -C ../../Nezha-upstream checkout --detach d8140101fdb4e7dfb60d3ef9f64706f382b68470
python preprocessing/prepare.py ../../Nezha-upstream
```

已有对应版本的上游仓库时，直接将最后一行的路径换成该目录即可。准备脚本检查故障数、输入目录和 Drain3 模板校验值，链接 `construct_data/`、`rca_data/`、`metric_threshold/`，并将两份模板状态复制到本地。运行期间请保留上游目录。

| 数据集 | 正常窗口起点 | 故障案例 |
| --- | --- | --- |
| OnlineBoutique（OB） | 2022-08-22 03:51、2022-08-23 17:00 | 24 + 32 = 56 |
| TrainTicket（TT） | 2023-01-29 08:50、2023-01-30 11:39 | 28 + 17 = 45 |

TrainTicket 使用上游完整的故障清单。若 1 月 29 日只有 5 条记录，请换用上面指定版本的原始数据。脚本从故障注入时间后两分钟的窗口提取遥测数据。

## 运行实验

以下命令均在 `Nezha/` 下执行。T 表示调用链，M 表示指标，L 表示日志。Nezha 依赖调用链构建事件图，支持 `TML`、`TM`、`TL`、`T` 四种组合。

先对每种组合运行第一个故障案例：

```bash
python RQ2/run_trainticket_rq2.py --all --max-cases 1
python RQ2/run_onlineboutique_rq2.py --all --max-cases 1
```

已在 Linux、Python 3.11.2 环境中执行上述两条命令。两个数据集各四种组合的首个案例均与原实验记录的根因排名、候选数量和命中结果一致。本次验证未重新运行全部案例。

运行全部案例：

```bash
python RQ2/run_trainticket_rq2.py --all
python RQ2/run_onlineboutique_rq2.py --all
```

单独运行某种组合时，将 `--all` 替换为相应选项，例如 `--modality TL`。旧入口 `python -m src.main --ns ts --level service` 只选择了 TrainTicket 的第一个日期，会写入 `output.csv` 并可能更新本地模板状态。复现上述两天的 RQ2 实验请使用 `RQ2/` 下的脚本。

## 查看结果

单案例测试写入 `RQ2/outputs_smoke/`，完整实验写入 `RQ2/outputs/`。使用 `--all` 时，两个数据集的汇总表分别为 `TT/TT_Nezha_rq2_results.csv` 和 `OB/OB_Nezha_rq2_results.csv`。各组合子目录中另有逐案例排名、耗时和运行元数据。

- `n_records` 是实际评估的故障案例数。数据量、活跃指标序列数、日志模板数和平均跨度数使用脚本内的 `PRIMITIVE_STATS`，它们是整套数据的预先统计值，单案例测试也沿用这些值。
- 脚本输出本次运行的直接测量值。论文在 OnlineBoutique 上结合 RQ1 重构了合并命中率，不能直接用运行输出的 `top5` 替代该项。耗时与内存受运行环境影响。
