# DiagFusion

本目录整理自论文实验使用的 `Diagfusion-new`，覆盖四个数据集的模态消融（RQ1）和成本记录（RQ2）。保留了各数据集的模型、标签映射和报告逻辑。同一数据集的七个模态目录共用一份源码。T、M、L 分别表示调用链、指标和日志。

[总体结果](results/rq1/overall.csv) · [按故障类型统计](results/rq1/by_fault_type.csv) · [成本记录](results/rq2/costs.csv) · [成本口径与例外](results/rq2/README.md)

## 目录与来源

| 路径 | 内容 |
| --- | --- |
| [src/](src/) | 四套数据集适配代码、报告模块、[共享补丁](src/common.patch)和各自的 `models/He_DGL.patch` |
| [preprocessing/](preprocessing/) | GAIA 输入核对、AIOps22 事件提取与融合、OB 和 TT 的窗口处理 |
| [configs/](configs/) | 每个数据集一份 YAML，包含节点、标签、训练参数及种子 |
| [scripts/prepare_source.py](scripts/prepare_source.py) | 从指定的上游版本生成四个模型及五个公共模块，校验输入和输出 |
| [scripts/run.py](scripts/run.py) | 选择数据集与阶段，向原实验入口传递参数 |
| `runs/<数据集>/TML/` | 本地工作目录，存放自动生成的特征、模型和报告，已忽略 |

上游参考 [AIOps-Lab-NKU/DiagFusion](https://github.com/AIOps-Lab-NKU/DiagFusion/tree/9ec3f73ad3de15cb7bbd51d02fde90af0af26514)。实验版本加入了数据集适配、测试时模态遮蔽、分故障报告和耗时统计。上游根目录未见覆盖整个项目的许可证，仓库只提供上游获取步骤、实验改动和配套脚本。

## 环境与输入

在 Linux 下为此方法单独准备 Git 和 Python 3.8 环境。服务器使用 Python 3.8.20、PyTorch 2.0.1 和 DGL 1.1.2。先从仓库根目录进入本目录，后续命令在这里执行。**所有数据集首次运行前**都需准备上游源码。已有指定版本的本地副本时，可跳过克隆并将命令中的路径换成该副本。

```bash
cd DiagFusion
export TZ=Asia/Shanghai
python -m pip install -r requirements.txt
git clone https://github.com/AIOps-Lab-NKU/DiagFusion.git ../../DiagFusion-upstream
git -C ../../DiagFusion-upstream checkout --detach 9ec3f73ad3de15cb7bbd51d02fde90af0af26514
python scripts/prepare_source.py ../../DiagFusion-upstream
```

脚本校验上游六个源码文件，在临时目录中应用补丁，再核对九个实验模块的 SHA-256。成功时打印 `Verified 9 study modules.`。生成文件位于 `src/` 和 `preprocessing/`，已由 Git 忽略。脚本不会改动上游副本，也不会覆盖内容不同的已有文件。

**GAIA** 使用上游已切分的 1,099 个样本。以下命令检查并复制标签、三份异常事件文件和已融合的事件文本。五个文件的 Git 对象 ID 已与实验机核对。仅从可信来源加载序列化文件。

```bash
python preprocessing/prepare_gaia.py ../../DiagFusion-upstream
```

**其他数据集** 按[公共预处理说明](../dataset_preprocessing/README.md)准备按日期组织的目录，包含 `groundtruth.csv`、`metric/*.csv`、`log/log.csv` 和 `trace/trace.csv`。以下路径相对于仓库根目录。运行对应的 `tml` 阶段时，脚本会执行方法专用预处理。

| 参数 | 预处理后的输入 | 训练 / 测试 |
| --- | --- | --- |
| `GAIA` | 上述命令写入 `runs/GAIA/TML/data/gaia/demo/demo_1100/` | 160 / 939 |
| `AIOps22` | `datasets/processed/NewDataset/aiops/`，2022 年 5 月 1、3、5、7、9 日 | 134 / 40 |
| `OB` | `datasets/processed/NewDataset/ob/`，2022 年 8 月 22、23 日 | 8 / 48 |
| `TT` | `datasets/processed/NewDataset/tt/`，2023 年 1 月 29、30 日 | 7 / 38 |

## 运行

先跑三模态基线（TML），再用已训练的模型分别屏蔽测试集中的模态。消融入口同时输出准确率和成本。以下示例跑 GAIA，完整复跑会训练模型。

```bash
python scripts/run.py GAIA tml
python scripts/run.py GAIA tml-rq2
for m in TM TL ML T M L; do
    python scripts/run.py GAIA ablation --modality "$m"
done
```

AIOps22 使用同样的顺序，参数改为 `AIOps22`。OB、TT 的历史 TML 成本记录中训练和预处理计时为零，按下列方式复用模型。需要从头计时时，请另存测量结果并注明条件。

```bash
python scripts/run.py TT tml
python scripts/run.py TT tml-rq2 --reuse-models
python scripts/run.py TT ablation --modality TM
```

输出位于 `runs/<数据集>/TML/outputs/<数据集小写>_<模态小写>/` 和同级 `rq2/`。按组合查找 `overall_hrk_summary.csv`、`fault_type_hrk_summary.csv` 和 `*_rq2_results.csv`。每个组合的单行模板可能被后续运行覆盖。归档表保存在 `results/`，不会随复跑变化。

## 使用历史结果时的限制

- [AIOps22 预处理](preprocessing/prepare_aiops22_dataset.py)按每例真实故障的服务、实例和级别筛选指标及日志，训练、测试共用此逻辑。40 个测试案例的 1,060 条已保存指标事件全部位于此候选范围。测试特征使用了真实标签信息，涉及这些模态的成绩存在标签泄漏风险。复现历史时间窗口时请使用上面的时区设置。
- [TT](preprocessing/tt_data_prep.py) 只保留当日故障标签中出现的服务，再用这一范围过滤三种遥测。两日分别纳入 9 和 8 个服务，同期的 Pod 指标每天可见 46 个服务。评估全系统定位能力时需另用独立部署清单重新预处理和训练。[OB](preprocessing/ob_data_prep.py) 也用标签初始化映射，但会从指标补充服务，两天各有 10 个服务，未发现同样的候选缩减。
- 以上为原实验实现的行为。历史结果保留原值。[四组成本记录的差异](results/rq2/README.md)需在引用时单独说明。

## 核验范围

四个数据集的入口已在 Linux 加载。使用原有 GAIA/TML 预测和 `python scripts/run.py GAIA tml --skip-pipeline` 重建的总体及分故障报告与原表一致。该命令需要历史预测文件。未重新训练全部模型，也未将这些记录与论文定稿逐项对照。RQ3 未包含在本次整理中。
