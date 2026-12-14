# Mind the Gap｜实验材料

请进入自己负责的方法目录，上传该方法的代码、数据预处理脚本、运行配置和对应的实验结果。源代码放在 `src/`，数据预处理脚本放在 `preprocessing/`。**其余文件和目录由各负责人自行组织**，请在方法的 README 中说明如何运行和复现实验。

[DiagFusion](DiagFusion/) · [Eadro](Eadro/) · [Nezha](Nezha/) · [ART](ART/) · [DeepHunt](DeepHunt/) · [MicroCBR](MicroCBR/) · [TVDiag](TVDiag/) · [MRCA](MRCA/) · [TrinityRCL](TrinityRCL/)

[查看上传步骤](CONTRIBUTING.md)

## 原始数据集

| 数据集 | 数据来源 |
| --- | --- |
| GAIA | [CloudWise 数据集](https://github.com/CloudWise-OpenSource/GAIA-DataSet) · [历史版本](https://github.com/CloudWise-OpenSource/GAIA-DataSet/releases) |
| AIOps22 | [CCF 国际 AIOps 挑战赛（选择 2022 年）](https://challenge.aiops.cn/home/) · [第三方镜像，版本待核对](https://zenodo.org/records/19176851) |
| TrainTicket | [2023-01-29](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2023-01-29) · [2023-01-30](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2023-01-30) |
| OnlineBoutique | [2022-08-22](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2022-08-22) · [2022-08-23](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2022-08-23) |

- TrainTicket 和 OnlineBoutique 采用 [Nezha 采集的数据](https://github.com/IntelligentDDS/Nezha#dataset)，点击日期即可进入对应目录。
- AIOps22 的赛事链接指向官网。第三方镜像需要与实际实验使用的原始文件核对后再采用。
- 四个数据集的公共清洗、时区对齐、格式重组、故障统计以及 RQ3 数据质量退化构造脚本见 [dataset_preprocessing/](dataset_preprocessing/)。
