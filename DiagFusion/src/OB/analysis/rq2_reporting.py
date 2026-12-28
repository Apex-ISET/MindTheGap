from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from ob_data_prep import normalize_log_template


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


def _cache_path(project_root: Path, config: dict) -> Path:
    return project_root / config["base_path"] / config["demo_path"] / config["label"] / "input_stats_cache.json"


def compute_input_stats(project_root: Path, config: dict) -> Dict[str, float]:
    cache_path = _cache_path(project_root, config)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    raw_root = (project_root / config["raw_dataset_root"]).resolve()
    official_days = config["official_days"]
    total_bytes = 0
    metric_pairs = set()
    log_templates = set()
    trace_counter = Counter()
    run_table_path = project_root / config["base_path"] / config["demo_path"] / config["label"] / config["he_dgl"]["run_table"]
    run_table = pd.read_csv(run_table_path, index_col=0)

    for day in official_days:
        day_dir = raw_root / day
        total_bytes += (day_dir / "groundtruth.csv").stat().st_size
        total_bytes += (day_dir / "log" / "log.csv").stat().st_size
        total_bytes += (day_dir / "trace" / "trace.csv").stat().st_size

        for metric_path in sorted((day_dir / "metric").glob("*.csv")):
            total_bytes += metric_path.stat().st_size
            metric_df = pd.read_csv(metric_path, usecols=["cmdb_id", "kpi_name"])
            metric_pairs.update((str(row.cmdb_id), str(row.kpi_name)) for row in metric_df.itertuples(index=False))

        for chunk in pd.read_csv(day_dir / "log" / "log.csv", usecols=["message"], chunksize=200000):
            for message in chunk["message"].dropna().astype(str).tolist():
                normalized = normalize_log_template(message)
                if normalized:
                    log_templates.add(normalized)

        for chunk in pd.read_csv(day_dir / "trace" / "trace.csv", usecols=["trace_id"], chunksize=200000):
            trace_counter.update(chunk["trace_id"].dropna().astype(str).tolist())

    stats = {
        "size_gb": _format_float(total_bytes / (1024 ** 3)),
        "n_records": int(len(run_table)),
        "metrics_active_series": int(len(metric_pairs)),
        "logs_template_count": int(len(log_templates)),
        "traces_avg_spans_per_trace": _format_float(float(np.mean(list(trace_counter.values()))) if trace_counter else 0.0),
    }
    cache_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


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
    dataset_id: str = "OB",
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
    global_template_csv_path: Path,
    performance_source_path: Path,
    modality: str = "TML",
    dataset_id: str = "OB",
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
        "global_template_csv_path": str(global_template_csv_path),
        "performance_source_path": str(performance_source_path),
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    output_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
