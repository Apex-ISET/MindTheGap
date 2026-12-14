# Mind the Gap｜实验材料上传说明

请按下表进入自己负责的目录，将论文实际使用的文件放进去，并在对应的 README 中补充运行方法。首次上传可参考[网页和 Git 上传步骤](CONTRIBUTING.md)。

## 1. 方法代码

在 [methods](methods/) 下找到对应方法，上传**源码、依赖文件、配置文件和运行脚本**。使用官方实现的请注明原仓库、版本和修改内容，自行复现的请说明实现依据。

[DiagFusion](methods/DiagFusion/) · [Eadro](methods/Eadro/) · [Nezha](methods/Nezha/) · [ART](methods/ART/) · [DeepHunt](methods/DeepHunt/) · [MicroCBR](methods/MicroCBR/) · [TVDiag](methods/TVDiag/) · [MRCA](methods/MRCA/) · [TrinityRCL](methods/TrinityRCL/)

## 2. 数据来源与预处理

在 [datasets/README.md](datasets/README.md) 补充原始数据下载地址、版本和文件名。原始数据包留在本地，处理脚本按下表上传。

| 数据集 | 上传到对应目录的文件 |
| --- | --- |
| [GAIA](preprocessing/GAIA/) | 指标、日志、调用链和故障标签的格式转换、时间对齐及关联脚本，附实际使用的 31 天日期清单。 |
| [AIOps22](preprocessing/AIOps22/) | 故障标注筛选脚本及保留、排除清单。 |
| [TrainTicket](preprocessing/TrainTicket/) | 根据 `inject_time` 对齐故障时间的脚本、Pod 到服务的映射及时间窗口校验脚本。 |
| [OnlineBoutique](preprocessing/OnlineBoutique/) | 时间戳异常检测与修正脚本、修正前后对照表及 Pod 到服务的映射。 |

## 3. 实验结果与图表

| 目录 | 上传内容 |
| --- | --- |
| [RQ1 · 模态组合与定位准确率](experiments/RQ1/) | 各方法在不同数据集、故障类型和模态组合下的定位结果，HR@K 统计脚本及对比图表。 |
| [RQ2 · 数据与计算成本](experiments/RQ2/) | 各模态的数据量、耗时和资源占用记录，成本计算、可部署性筛选及配置推荐脚本和结果表。 |
| [RQ3 · 数据退化与鲁棒性](experiments/RQ3/) | 三种退化场景的生成脚本、参数和随机种子，退化前后的配对结果、相对下降率计算脚本及热力图代码。 |
| [RQ4 · 可解释性评估](experiments/RQ4/) | 五个维度的评分标准、各方法的证据出处、去除个人信息的评分表、共识评分及汇总代码。 |

请保留代码内部的目录结构，注明结果对应的论文图表编号。不要上传密码、令牌、个人信息或未经授权的第三方材料。
