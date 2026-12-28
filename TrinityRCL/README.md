# TrinityRCL

本目录整理自实证研究使用的 `TrinityRCL-new`，覆盖 RQ1 和 RQ2。该版本是 [TrinityRCL 论文](https://ieeexplore.ieee.org/document/10034937)的非官方复现。这里的评测目标是服务级根因定位。实现从日志、指标和调用链构图，用带重启的随机游走排序。没有模型训练阶段。

[总体结果](results/rq1/overall.csv) · [按故障类型统计](results/rq1/by_fault_type.csv) · [成本记录](results/rq2/costs.csv)

## 代码与配置

| 路径 | 作用 |
| --- | --- |
| [preprocessing/telemetry.py](preprocessing/telemetry.py) | 读取每日遥测和故障标签，提取时间窗口、部署关系、调用边与异常特征 |
| [src/trinityrcl/rcl.py](src/trinityrcl/rcl.py) | 构图、计算转移矩阵、对服务排序 |
| [src/trinityrcl/runner.py](src/trinityrcl/runner.py) | 生成 RQ1 逐例预测和分故障类型报告 |
| [src/trinityrcl/rq2.py](src/trinityrcl/rq2.py) | 统计输入规模、预处理耗时、逐例延迟和峰值内存 |
| [configs/](configs/) | 每个数据集的 TML、TM、TL、ML、T、M、L 七份配置。T、M、L 分别表示调用链、指标、日志 |
| [scripts/](scripts/) | 单个配置的入口和按数据集批量运行的脚本 |

## 准备数据

使用[公共预处理](../dataset_preprocessing/README.md)产生的按天目录。默认输入位于仓库根目录的 `datasets/processed/`。每个日期子目录需要 `groundtruth.csv` 以及对应模态的 `log/log.csv`、`trace/trace.csv`、`metric/*.csv`。配置中的 `dataset_dir` 和 `output_dir` 相对于所在 YAML 解析。

| 配置目录 | 数据子目录 | 历史评测案例数 |
| --- | --- | ---: |
| GAIA | `new_GAIA/`，从 2021-07-04 开始，跳过缺少标签的日期 | 1099 |
| AIOps22 | `NewDataset/aiops/`，2022 年 5 月 1、3、5、7、9 日 | 174 |
| OB | `NewDataset/ob/`，2022 年 8 月 22、23 日 | 56 |
| TT | `NewDataset/tt/`，2023 年 1 月 29、30 日 | 45 |

以上为可用案例全集。与仅使用测试集、按实例排名的方法对照时，需要说明样本范围和定位粒度。

## 运行

在 Linux 和独立的 Python 3.12 环境下，从仓库根目录执行以下命令。最后一行只运行一个 TrainTicket 三模态案例，输出写入 `configs/TT/TML/outputs_smoke/tt_tml/`。

```bash
cd TrinityRCL
export TZ=Asia/Shanghai
python -m pip install -r requirements.txt
python scripts/run_case.py --config configs/TT/TML/config.yaml --max-cases 1 --force
```

运行单个配置时，去掉 `--max-cases 1` 可处理该配置的全部案例。完整的 RQ1、RQ2 批处理分别使用以下脚本。

```bash
for d in gaia aiops22 ob tt; do
    python "scripts/run_${d}_ablation.py" --force
    python "scripts/run_${d}_rq2.py" --force
done
```

`--force` 重新构建案例缓存。更换数据版本时，还应隔离旧的 `rq2_input_stats_cache.json`。各模态的完整运行会在 `configs/<数据集>/<模态>/outputs/` 下写入预测、配置、汇总和计时结果。批处理表位于 `configs/<数据集>/outputs/`。历史 `results/` 不随复跑变化。

## 使用历史结果时的限制

- [构图逻辑](src/trinityrcl/rcl.py)在第一个点号处拆分主机与特征名。GAIA 的主机名含点号，导致部分指标和日志边查不到分数。用 GAIA/TML 原始缓存复算，原实现匹配 1,099 例历史排名。仅在验证副本中按完整主机前缀取特征名后，468 例的前五名列表发生变化。原始代码和归档成绩均保留。
- [时间转换](src/trinityrcl/utils.py)依赖机器时区，以上环境设置用于重现原实验。AIOps22 标签为 UTC+8，[原配置](configs/AIOps22/TML/config.yaml)又增加 8 小时。TML 缓存的 174 个结束时间均偏晚 8 小时，57 例入口服务为空。重新评估时需先校准时间，隔离旧缓存并重测。
- [调用链处理](preprocessing/telemetry.py)只按跨度编号匹配父跨度。不同调用链若复用编号，可能产生跨链边。尚未量化对归档成绩的影响。

## 核验范围

已检查 28 份配置，加载批处理入口，跑通 TT/TML 单案例。28 组归档命中率与逐例预测一致，RQ2 的命中率、MRR 和推理延迟分位数已对照逐例计时文件。未复跑全部数据，也未逐项核对论文定稿。
