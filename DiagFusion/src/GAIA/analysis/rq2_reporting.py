from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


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


def _format_float(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def compute_input_stats(project_root: Path, config: dict) -> Dict[str, float]:
    base_dir = project_root / config["base_path"] / config["demo_path"] / config["label"]
    run_table_path = base_dir / config["he_dgl"]["run_table"]
    metric_path = base_dir / config["parse"]["metric_path"]
    trace_path = base_dir / config["parse"]["trace_path"]
    log_path = base_dir / config["parse"]["log_path"]

    total_bytes = sum(path.stat().st_size for path in [run_table_path, metric_path, trace_path, log_path])
    size_gb = total_bytes / (1024 ** 3)

    run_table = pd.read_csv(run_table_path, index_col=0)

    with metric_path.open("r", encoding="utf-8") as handle:
        metric_data = json.load(handle)
    metric_pairs = {
        (event[1], event[2])
        for events in metric_data.values()
        for event in events
    }

    trace_counts = []
    with trace_path.open("r", encoding="utf-8") as handle:
        trace_data = json.load(handle)
    for events in trace_data.values():
        trace_counts.append(len(events))

    log_data = np.load(log_path, allow_pickle=True)
    log_templates = {
        entry[2]
        for case_events in log_data.tolist()
        for entry in case_events
    }

    return {
        "size_gb": _format_float(size_gb),
        "n_records": int(len(run_table)),
        "metrics_active_series": int(len(metric_pairs)),
        "logs_template_count": int(len(log_templates)),
        "traces_avg_spans_per_trace": _format_float(float(np.mean(trace_counts)) if trace_counts else 0.0),
    }


def write_inference_profile(profile_df: pd.DataFrame, output_path: Path, instance_names: list[str]) -> Path:
    df = profile_df.copy()
    for column in ["Top1", "Top2", "Top3", "Top4", "Top5", "GroundTruth"]:
        df[f"{column}_name"] = df[column].map(lambda idx: instance_names[int(idx)])
    df.to_csv(output_path, index=False)
    return output_path


def load_fixed_hrk(overall_summary_path: Path) -> Dict[str, float]:
    summary = pd.read_csv(overall_summary_path)
    if len(summary) != 1:
        raise ValueError(f"Expected exactly one row in {overall_summary_path}, found {len(summary)}")
    row = summary.iloc[0]
    return {
        "top1": _format_float(row["HR@1"]),
        "top3": _format_float(row["HR@3"]),
        "top5": _format_float(row["HR@5"]),
    }


def build_rq2_row(
    seed: int,
    timings: Dict[str, float],
    input_stats: Dict[str, float],
    profile_df: pd.DataFrame,
    fixed_hrk: Dict[str, float],
    modality: str = "TML",
    owner: str = "study",
    method_id: str = "DiagFusion",
    dataset_id: str = "GAIA",
) -> Dict[str, object]:
    return {
        "owner": owner,
        "method_id": method_id,
        "dataset_id": dataset_id,
        "modality": modality,
        "seed": int(seed),
        "size_gb": input_stats["size_gb"],
        "n_records": input_stats["n_records"],
        "t_preprocess_sec": _format_float(timings["t_preprocess_sec"]),
        "t_train_sec": _format_float(timings["t_train_sec"]),
        "t_infer_p50_ms": _format_float(np.percentile(profile_df["latency_ms"], 50)),
        "t_infer_p95_ms": _format_float(np.percentile(profile_df["latency_ms"], 95)),
        "peak_rss_gb": _format_float(timings["peak_rss_gb"]),
        "cpu_time_sec": _format_float(timings["cpu_time_sec"]),
        "mrr": _format_float(profile_df["reciprocal_rank"].mean()),
        "top1": fixed_hrk["top1"],
        "top3": fixed_hrk["top3"],
        "top5": fixed_hrk["top5"],
        "metrics_active_series": input_stats["metrics_active_series"],
        "logs_template_count": input_stats["logs_template_count"],
        "traces_avg_spans_per_trace": input_stats["traces_avg_spans_per_trace"],
    }


def write_rq2_csv(row: Dict[str, object], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RQ2_COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    return output_path


def write_metadata(
    output_path: Path,
    lab_id: str,
    timings: Dict[str, float],
    input_stats: Dict[str, float],
    profile_path: Path,
    result_csv_path: Path,
    template_csv_path: Path,
    performance_source_path: Path,
    modality: str = "TML",
    dataset_id: str = "GAIA",
) -> Path:
    metadata = {
        "dataset": dataset_id,
        "modality": modality,
        "lab_id": lab_id,
        "timings": timings,
        "input_stats": input_stats,
        "profile_path": str(profile_path),
        "result_csv_path": str(result_csv_path),
        "template_csv_path": str(template_csv_path),
        "performance_source_path": str(performance_source_path),
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    output_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
