from __future__ import annotations

import csv
import json
import os
import platform
import resource
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from telemetry import NewDatasetAdapter
from trinityrcl.rcl import TrinityRCL, get_topk
from trinityrcl.runner import load_config
from trinityrcl.utils import ensure_parent, normalize_log_template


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


def run_rq2_experiment(config_path: str | Path, max_cases: int | None = None, force: bool = True) -> dict[str, Any]:
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    config_path = Path(config_path).resolve()
    config = _resolve_config(config_path, max_cases)
    output_dir = _resolve_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    rq2_dir = output_dir.parent / "rq2"
    rq2_dir.mkdir(parents=True, exist_ok=True)

    cache_tag = "full" if config.get("max_cases") is None else f"max{config['max_cases']}"
    cache_path = output_dir / f"dataset_cache_{cache_tag}.json"

    preprocess_start = time.perf_counter()
    if cache_path.exists() and not force:
        from telemetry import TelemetryDataset

        dataset = TelemetryDataset.load(cache_path)
    else:
        dataset = NewDatasetAdapter(config).load()
        dataset.save(cache_path)
    rcl = TrinityRCL(dataset, config)
    t_preprocess_sec = time.perf_counter() - preprocess_start

    restart_p = float(config.get("restart_p", 0.5))
    rankings: list[list[str]] = []
    profile_rows: list[dict[str, Any]] = []
    for idx, (matrix, nodes, node_keys, entry) in enumerate(
        zip(rcl.transition_matrices, rcl.case_nodes, rcl.nodes_list, dataset.yentrys)
    ):
        infer_start = time.perf_counter()
        ranked = rcl._rank_services(matrix, nodes, node_keys, entry, restart_p)
        latency_ms = (time.perf_counter() - infer_start) * 1000.0
        rankings.append(ranked)
        profile_rows.append(_profile_row(dataset, idx, ranked, latency_ms))

    ypreds = [_top5(ranked) for ranked in rankings]
    topk = get_topk(dataset.ytrues, ypreds)
    reciprocal_ranks = [float(row["reciprocal_rank"]) for row in profile_rows]
    latencies = [float(row["latency_ms"]) for row in profile_rows]
    input_stats = compute_input_stats(config)
    timings = {
        "t_preprocess_sec": t_preprocess_sec,
        "t_train_sec": 0.0,
        "t_infer_p50_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "t_infer_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "peak_rss_gb": peak_rss_gb(),
        "cpu_time_sec": time.process_time() - cpu_start,
        "total_wall_time_sec": time.perf_counter() - wall_start,
    }
    result_row = build_rq2_row(config, input_stats, timings, reciprocal_ranks, topk)

    stem = f"{_dataset_slug(str(config['dataset']))}_{str(config['modality']).lower()}"
    profile_path = rq2_dir / f"{stem}_inference_profile.csv"
    generic_profile_path = rq2_dir / "inference_profile.csv"
    result_path = rq2_dir / f"{stem}_rq2_results.csv"
    metadata_path = rq2_dir / "run_metadata.json"
    combined_template_path = config_path.parents[1] / "rq2_experiment_results_template.csv"

    write_csv(profile_path, profile_rows)
    write_csv(generic_profile_path, profile_rows)
    write_csv(result_path, [result_row], RQ2_COLUMNS)
    write_csv(combined_template_path, [result_row], RQ2_COLUMNS)
    metadata = {
        "dataset": config["dataset"],
        "modality": config["modality"],
        "method_id": "TrinityRCL",
        "config_path": str(config_path),
        "output_dir": str(output_dir),
        "rq2_dir": str(rq2_dir),
        "cache_path": str(cache_path),
        "force_rebuild": bool(force),
        "cases": len(dataset),
        "timings": _round_mapping(timings),
        "input_stats": input_stats,
        "result_csv_path": str(result_path),
        "profile_path": str(profile_path),
        "template_csv_path": str(combined_template_path),
        "hardware": hardware_snapshot(),
        "command": sys.argv,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "summary": result_row,
        "profile_path": str(profile_path),
        "result_path": str(result_path),
        "metadata_path": str(metadata_path),
        "rq2_dir": str(rq2_dir),
    }


def _resolve_config(config_path: Path, max_cases: int | None) -> dict[str, Any]:
    config = load_config(config_path)
    for key in ("dataset_dir", "output_dir"):
        if key in config:
            path = Path(config[key]).expanduser()
            if not path.is_absolute():
                path = (config_path.parent / path).resolve()
            config[key] = str(path)
    if max_cases is not None:
        config["max_cases"] = max_cases
    return config


def _resolve_output_dir(config: dict[str, Any]) -> Path:
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    if config.get("max_cases") is not None:
        parts = list(output_dir.parts)
        if "outputs" in parts:
            idx = len(parts) - 1 - parts[::-1].index("outputs")
            parts[idx] = "outputs_smoke"
            output_dir = Path(*parts)
    return output_dir


def _dataset_slug(dataset: str) -> str:
    return dataset.strip().lower().replace("-", "_")


def _profile_row(dataset: Any, idx: int, ranked: list[str], latency_ms: float) -> dict[str, Any]:
    ytrue = dataset.ytrues[idx]
    top5 = _top5(ranked)
    rank = ranked.index(ytrue) + 1 if ytrue in ranked else 0
    meta = dataset.case_metas[idx] if idx < len(dataset.case_metas) else {}
    return {
        "case_index": idx,
        "case_id": dataset.case_ids[idx],
        "latency_ms": round(float(latency_ms), 6),
        "groundtruth_rank": rank,
        "reciprocal_rank": round(1.0 / rank, 6) if rank else 0.0,
        "ytrue": ytrue,
        "yentry": dataset.yentrys[idx],
        "top1": top5[0],
        "top2": top5[1],
        "top3": top5[2],
        "top4": top5[3],
        "top5": top5[4],
        "hit@1": int(top5[0] == ytrue),
        "hit@3": int(ytrue in top5[:3]),
        "hit@5": int(ytrue in top5[:5]),
        "anomaly_type": meta.get("anomaly_type", "unknown"),
        "date": meta.get("date", ""),
        "row": meta.get("row", ""),
    }


def _top5(ranked: list[str]) -> list[str]:
    top = ranked[:5]
    while len(top) < 5:
        top.append(top[-1] if top else "")
    return top


def build_rq2_row(
    config: dict[str, Any],
    input_stats: dict[str, Any],
    timings: dict[str, float],
    reciprocal_ranks: list[float],
    topk: list[float],
) -> dict[str, Any]:
    return {
        "owner": "study",
        "method_id": "TrinityRCL",
        "dataset_id": config["dataset"],
        "modality": config["modality"],
        "seed": int(config.get("seed", 2024)),
        "size_gb": _format_float(input_stats["size_gb"]),
        "n_records": int(input_stats["n_records"]),
        "t_preprocess_sec": _format_float(timings["t_preprocess_sec"]),
        "t_train_sec": _format_float(timings["t_train_sec"]),
        "t_infer_p50_ms": _format_float(timings["t_infer_p50_ms"]),
        "t_infer_p95_ms": _format_float(timings["t_infer_p95_ms"]),
        "peak_rss_gb": _format_float(timings["peak_rss_gb"]),
        "cpu_time_sec": _format_float(timings["cpu_time_sec"]),
        "mrr": _format_float(float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0),
        "top1": _format_float(topk[0]),
        "top3": _format_float(topk[2]),
        "top5": _format_float(topk[4]),
        "metrics_active_series": int(input_stats["metrics_active_series"]),
        "logs_template_count": int(input_stats["logs_template_count"]),
        "traces_avg_spans_per_trace": _format_float(input_stats["traces_avg_spans_per_trace"]),
    }


def compute_input_stats(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("max_cases") is None:
        cached = _compute_input_stats_from_primitive_cache(config)
        if cached is not None:
            return cached
    return _compute_input_stats_direct(config)


def _compute_input_stats_from_primitive_cache(config: dict[str, Any]) -> dict[str, Any] | None:
    modality = str(config.get("modality", "TML")).upper()
    if not set(modality).issubset({"T", "M", "L"}):
        return None
    cache_path = _input_stats_cache_path(config)
    cache: dict[str, Any] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    cache_key = _input_stats_cache_key(config)
    dataset_cache = cache.setdefault(cache_key, {})
    changed = False
    ensure_parent(cache_path)
    for primitive in ("T", "M", "L"):
        if primitive in modality and primitive not in dataset_cache:
            primitive_config = dict(config)
            primitive_config["modality"] = primitive
            dataset_cache[primitive] = _compute_input_stats_direct(primitive_config)
            changed = True
            cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    if changed:
        cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")

    parts = [dataset_cache[primitive] for primitive in ("T", "M", "L") if primitive in modality]
    return {
        "size_gb": sum(float(part["size_gb"]) for part in parts),
        "n_records": sum(int(part["n_records"]) for part in parts),
        "metrics_active_series": int(dataset_cache.get("M", {}).get("metrics_active_series", 0)) if "M" in modality else 0,
        "logs_template_count": int(dataset_cache.get("L", {}).get("logs_template_count", 0)) if "L" in modality else 0,
        "traces_avg_spans_per_trace": float(dataset_cache.get("T", {}).get("traces_avg_spans_per_trace", 0.0)) if "T" in modality else 0.0,
    }


def _input_stats_cache_path(config: dict[str, Any]) -> Path:
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    dataset_root = output_dir.parents[2]
    return dataset_root / "outputs" / "rq2_input_stats_cache.json"


def _input_stats_cache_key(config: dict[str, Any]) -> str:
    return json.dumps(
        {
            "dataset": config["dataset"],
            "dataset_dir": str(Path(config["dataset_dir"]).expanduser().resolve()),
            "start_date": str(config.get("start_date", "")),
            "metric_files": list(config.get("metric_files", [])),
            "stats_chunksize": int(config.get("stats_chunksize", 200_000)),
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def _compute_input_stats_direct(config: dict[str, Any]) -> dict[str, Any]:
    dataset_dir = Path(config["dataset_dir"]).expanduser().resolve()
    modality = str(config.get("modality", "TML")).upper()
    metric_files = list(config.get("metric_files", []))
    start_date = config.get("start_date")
    max_cases = config.get("max_cases")
    chunksize = int(config.get("stats_chunksize", 200_000))
    size_bytes = 0
    n_records = 0
    metric_pairs: set[tuple[str, str]] = set()
    log_templates: set[str] = set()
    trace_ids: set[str] = set()
    trace_span_total = 0
    cases_seen = 0

    for day_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        if start_date and day_dir.name < str(start_date):
            continue
        gt_path = day_dir / "groundtruth.csv"
        if not gt_path.exists():
            continue
        if max_cases is not None and cases_seen >= int(max_cases):
            break
        if "L" in modality:
            path = day_dir / "log" / "log.csv"
            if path.exists():
                size_bytes += path.stat().st_size
                for frame in pd.read_csv(path, usecols=["message"], chunksize=chunksize):
                    n_records += len(frame)
                    messages = frame["message"].dropna().astype(str).unique()
                    log_templates.update(normalize_log_template(message) for message in messages)
        if "T" in modality:
            path = day_dir / "trace" / "trace.csv"
            if path.exists():
                size_bytes += path.stat().st_size
                for frame in pd.read_csv(path, usecols=["trace_id", "span_id"], chunksize=chunksize):
                    n_records += len(frame)
                    trace_span_total += len(frame)
                    trace_ids.update(f"{day_dir.name}:{trace_id}" for trace_id in frame["trace_id"].dropna().astype(str).unique())
        if "M" in modality:
            metric_dir = day_dir / "metric"
            paths = [metric_dir / name for name in metric_files] if metric_files else sorted(metric_dir.glob("*.csv*"))
            for path in paths:
                if not path.exists():
                    continue
                size_bytes += path.stat().st_size
                for frame in pd.read_csv(path, usecols=["cmdb_id", "kpi_name"], chunksize=chunksize):
                    n_records += len(frame)
                    metric_pairs.update(
                        (str(row.cmdb_id), str(row.kpi_name))
                        for row in frame.drop_duplicates().itertuples(index=False)
                    )
        if max_cases is not None:
            cases_seen += len(pd.read_csv(gt_path, usecols=["ed_time"]))

    traces_avg = float(trace_span_total / len(trace_ids)) if trace_ids else 0.0
    return {
        "size_gb": size_bytes / (1024 ** 3),
        "n_records": n_records,
        "metrics_active_series": len(metric_pairs) if "M" in modality else 0,
        "logs_template_count": len(log_templates) if "L" in modality else 0,
        "traces_avg_spans_per_trace": traces_avg if "T" in modality else 0.0,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> Path:
    ensure_parent(path)
    fieldnames = fieldnames or (list(rows[0].keys()) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def hardware_snapshot() -> dict[str, Any]:
    memory_bytes = None
    if hasattr(os, "sysconf"):
        try:
            memory_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (OSError, ValueError):
            memory_bytes = None
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "memory_gb": _format_float(memory_bytes / (1024 ** 3)) if memory_bytes else None,
    }


def _format_float(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _round_mapping(payload: dict[str, float]) -> dict[str, float]:
    return {key: _format_float(value) for key, value in payload.items()}
