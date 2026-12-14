# Dataset sources

| Dataset | Source | Target fault labels | Processing scripts |
| --- | --- | ---: | --- |
| GAIA | [CloudWise GAIA DataSet](https://github.com/CloudWise-OpenSource/GAIA-DataSet) · [Releases](https://github.com/CloudWise-OpenSource/GAIA-DataSet/releases) | 1,099 | [GAIA](../preprocessing/GAIA/) |
| AIOps22 | [CCF AIOps Challenge, 2022 edition](https://challenge.aiops.cn/home/) · [Community mirror, unverified](https://zenodo.org/records/19176851) | 174 | [AIOps22](../preprocessing/AIOps22/) |
| TrainTicket | [2023-01-29](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2023-01-29) · [2023-01-30](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2023-01-30) | 45 | [TrainTicket](../preprocessing/TrainTicket/) |
| OnlineBoutique | [2022-08-22](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2022-08-22) · [2022-08-23](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2022-08-23) | 56 | [OnlineBoutique](../preprocessing/OnlineBoutique/) |

TrainTicket and OnlineBoutique use the collected telemetry from [Nezha](https://github.com/IntelligentDDS/Nezha#dataset). The dates link to the individual data directories.

The AIOps22 challenge link points to the event portal. The Zenodo copy is a third-party reupload. Check it against the actual input archives before citing it as equivalent.

Record exact archive versions and checksums in the corresponding preprocessing README. Keep raw data outside Git and follow the original distribution terms.
