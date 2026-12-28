# Mind the Gap

**Replication package** · [Methods and results](#methods-and-results) · [Datasets](#datasets) · [Running experiments](#running-experiments) · [中文版](README.zh-CN.md)

> **Mind the Gap: An Empirical Study on the Practicality of Multimodal Failure Diagnosis and Root-Cause Localization**<br>
> Lu Wang, Xuyang Li, Baiyang Wen, Siming Rong, Yufei Zou, Lingfeng Pan, and Keyang Li<br>
> Xidian University · Submitted to *ACM Transactions on Software Engineering and Methodology* (TOSEM)

**Which telemetry should operators collect to locate the root cause of a microservice failure?** We evaluated nine methods on four public datasets. Combining traces, metrics, and logs yielded the highest average localization accuracy. When we broke the results down by method, dataset, and failure type, a smaller set of signals achieved a higher top-1 hit ratio than all three combined in **89 of 182** scorable combinations (**48.9%**).

## Research questions

| Question | What we examine |
| --- | --- |
| **RQ1 · Accuracy** | Which combinations of traces (`T`), metrics (`M`), and logs (`L`) locate failures most accurately, and how does this vary by failure type? |
| **RQ2 · Cost** | Among configurations that place the root cause in the top five at least half the time, which offers the highest mean reciprocal rank per unit of combined data and computation cost? |
| **RQ3 · Robustness** | How does top-5 accuracy change when telemetry degrades under network instability, high load, or storage constraints? |
| **RQ4 · Explainability** | What evidence does each method expose to explain a ranking and trace it back to the underlying observations? |

## Methods and results

We adapted seven official implementations and reimplemented **MRCA** and **TrinityRCL** from their papers. Select a method name for setup instructions in Chinese. For five methods, you can inspect archived accuracy and cost tables directly.

| Method | Experiment entry point | Archived results or analysis tools |
| --- | --- | --- |
| [DiagFusion](DiagFusion/) | [Source preparation](DiagFusion/scripts/prepare_source.py) · [Run](DiagFusion/scripts/run.py) | [Accuracy](DiagFusion/results/rq1/overall.csv) · [By failure type](DiagFusion/results/rq1/by_fault_type.csv) · [Costs](DiagFusion/results/rq2/costs.csv) |
| [Eadro](Eadro/) | [Source preparation](Eadro/scripts/prepare_source.py) · [Run](Eadro/scripts/run.py) | [Accuracy](Eadro/results/rq1/overall.csv) · [By failure type](Eadro/results/rq1/by_fault_type.csv) · [Costs](Eadro/results/rq2/costs.csv) |
| [Nezha](Nezha/) | [TT and OB scripts](Nezha/RQ2/) · [Four-dataset replay](Nezha/run_study.py) | [Summarize rankings and costs](Nezha/summarize.py) |
| [ART](ART/) | [Training and evaluation](ART/src/main.py) | [Accuracy script](ART/scripts/run_rq1_modality_fault_summary.py) · [Cost script](ART/scripts/run_rq2_modality_cost_summary.py) |
| [DeepHunt](DeepHunt/) | [Training and evaluation](DeepHunt/src/main.py) | [Failure-type experiments](DeepHunt/src/run_experiment_integrated.py) · [Cost profiling](DeepHunt/src/run_rq2_full_dataset.py) |
| [MicroCBR](MicroCBR/) | [Multimodal experiments](MicroCBR/src/run_rq2_multimodal_repro.py) | [Fingerprint generation under degradation](MicroCBR/preprocessing/new_gaia_data_change/data_converter.py) |
| [TVDiag](TVDiag/) | [Dataset runners](TVDiag/scripts/) | [Accuracy](TVDiag/results/rq1/overall.csv) · [By failure type](TVDiag/results/rq1/by_fault_type.csv) · [Costs](TVDiag/results/rq2/costs.csv) |
| [MRCA](MRCA/) | [Two-stage evaluation](MRCA/scripts/reproduce_rq1.py) | [Accuracy](MRCA/result/final_submission/final_overall_results.csv) · [By failure type](MRCA/result/final_submission/final_fault_type_results_long.csv) · [Costs](MRCA/result/rq2/rq2_results_by_dataset.md) |
| [TrinityRCL](TrinityRCL/) | [Single case](TrinityRCL/scripts/run_case.py) · [Dataset runners](TrinityRCL/scripts/) | [Accuracy](TrinityRCL/results/rq1/overall.csv) · [By failure type](TrinityRCL/results/rq1/by_fault_type.csv) · [Costs](TrinityRCL/results/rq2/costs.csv) |

### Inspect an example without training

From the repository root, use Python 3.8 or later to verify the archived Eadro tables and preview a run using all three signals (`TML`) on OnlineBoutique. Both commands use only the Python standard library and require no dataset download.

```bash
python Eadro/scripts/report.py
python Eadro/scripts/run.py OB --modalities TML --dry-run
```

The first command verifies 28 configurations and checks that 161 failure-type rows agree with the aggregate results. The second prints the training command without launching it.

<a name="原始数据集"></a>

## Datasets

Download the raw data from the sources below. The dates link to the [Nezha datasets](https://github.com/IntelligentDDS/Nezha#dataset) for TrainTicket and OnlineBoutique. Counts refer to the fault annotations retained for this study. Individual methods may split a single fault into multiple evaluation windows.

| Dataset | Fault labels | Source and study subset |
| --- | ---: | --- |
| GAIA | 1,099 | [CloudWise MicroSS](https://github.com/CloudWise-OpenSource/GAIA-DataSet/tree/release-v1.0/MicroSS) · July 2021 · [Releases](https://github.com/CloudWise-OpenSource/GAIA-DataSet/releases) |
| AIOps22 | 174 | [CCF AIOps Challenge](https://challenge.aiops.cn/home/) · 2022 edition · 86 pod-level and 88 service-level faults |
| TrainTicket (`TT`) | 45 | Nezha · [2023-01-29](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2023-01-29) · [2023-01-30](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2023-01-30) |
| OnlineBoutique (`OB`) | 56 | Nezha · [2022-08-22](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2022-08-22) · [2022-08-23](https://github.com/IntelligentDDS/Nezha/tree/main/rca_data/2022-08-23) |

If you use the [third-party AIOps22 mirror](https://zenodo.org/records/19176851), verify the files against the challenge release. We have not established that the two copies are identical.

## Running experiments

1. **Choose a method and dataset.** Follow the method's README for dependencies, input paths, and any required upstream checkout. Use a separate environment for each method.
2. **Prepare the inputs.** The [shared preprocessing guide](dataset_preprocessing/) covers AIOps22 cleaning, format conversion, and label checks. Follow the chosen method's `preprocessing/` instructions for its specific input representation.
3. **Compare supported configurations.** For RQ1 and RQ2, keep the dataset and evaluation split fixed. For RQ3, use the [degradation scripts](dataset_preprocessing/rq3_degradation/) and compare each scenario with its clean baseline.

RQ4 is a manual assessment. One assessor per method reviewed the original paper, implementation, and representative outputs. The study reports five dimensions separately (semantic fidelity, causal purity, algorithmic transparency, reasoning intuitiveness, and atomicity and traceability).

### Interpreting results

The hit ratio at *k* (HR@*k*) is the fraction of evaluated cases in which the true root cause appears among the first *k* candidates. MRR is the mean reciprocal rank, with zero contribution when the root cause is absent.

- Compare only configurations a method supports. For example, Nezha needs traces to construct its event graph, so only `T`, `TM`, `TL`, and `TML` apply.
- The [Nezha guide](Nezha/) distinguishes the original scripts from the reconstructed four-dataset replay and explains discrepancies between the historical RQ1 and RQ2 measurements.

For questions about an experiment, [open an issue](https://github.com/Apex-ISET/MindTheGap/issues) with the method, dataset, configuration, and commit you used.
