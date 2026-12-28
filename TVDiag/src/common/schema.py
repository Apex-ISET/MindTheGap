"""Output schemas aligned with TrinityRCL-new for cross-method comparison."""

from __future__ import annotations

RQ2_COLUMNS = [
    "owner",
    "method_id",
    "dataset_id",
    "modality",
    "seed",
    "size_gb",
    "n_records",
    "t_preprocess_sec",
    "t_train_sec",
    "t_infer_p50_ms",
    "t_infer_p95_ms",
    "peak_rss_gb",
    "cpu_time_sec",
    "mrr",
    "top1",
    "top3",
    "top5",
    "metrics_active_series",
    "logs_template_count",
    "traces_avg_spans_per_trace",
]

CASE_PRED_COLUMNS = [
    "case_id",
    "date",
    "day",
    "row",
    "anomaly_type",
    "instance",
    "ytrue",
    "yentry",
    "top1",
    "top2",
    "top3",
    "top4",
    "top5",
    "hit1",
    "hit3",
    "hit5",
]

FAULT_TYPE_COLUMNS = ["anomaly_type", "cases", "top1", "top3", "top5"]

# Canonical fault-type display order (without brackets).
FAULT_TYPE_ORDERS = {
    "GAIA": [
        "login failure",
        "memory_anomalies",
        "file moving program",
        "normal memory freed label",
        "access permission denied exception",
    ],
    "AIOps22": [
        "k8s容器网络丢包",
        "k8s容器网络资源包重复发送",
        "k8s容器读io负载",
        "k8s容器cpu负载",
        "k8s容器网络资源包损坏",
        "k8s容器内存负载",
        "k8s容器网络延迟",
        "k8s容器写io负载",
        "k8s容器进程中止",
    ],
    "OB": [
        "cpu_contention",
        "network_delay",
        "cpu_consumed",
        "exception",
        "return",
    ],
    "TT": [
        "network_delay",
        "exception",
        "return",
        "cpu_contention",
    ],
}

MODALITY_FLAGS = {
    "TML": (True, True, True),   # use_trace, use_metric, use_log
    "TM": (True, True, False),
    "TL": (True, False, True),
    "ML": (False, True, True),
    "T": (True, False, False),
    "M": (False, True, False),
    "L": (False, False, True),
}


def normalize_fault_type(name: str) -> str:
    s = str(name).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    return s


def dataset_slug(dataset_id: str) -> str:
    return str(dataset_id).lower().replace("-", "")


def run_stem(dataset_id: str, modality: str) -> str:
    return f"{dataset_slug(dataset_id)}_{str(modality).lower()}"
