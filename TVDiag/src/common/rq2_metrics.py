from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import resource
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import RQ2_COLUMNS

HEX_TOKEN = re.compile(r"\b[0-9a-fA-F]{8,}\b")
NUMBER_TOKEN = re.compile(r"\b\d+(?:\.\d+)?\b")


def peak_rss_gb() -> float:
    # Linux ru_maxrss is kilobytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def hardware_info() -> dict[str, Any]:
    mem_gb = None
    try:
        pages = os.sysconf("SC_PAGE_SIZE")
        phys = os.sysconf("SC_PHYS_PAGES")
        mem_gb = pages * phys / (1024 ** 3)
    except Exception:
        mem_gb = None
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "memory_gb": mem_gb,
    }


def normalize_log_template(message: object) -> str:
    """Match TrinityRCL template normalization for comparable logs_template_count."""
    text = str(message)
    text = HEX_TOKEN.sub("<HEX>", text)
    text = NUMBER_TOKEN.sub("<NUM>", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:8]


def compute_input_stats(
    *,
    raw_dataset_dir: str | Path | None,
    modality: str,
    start_date: str | None = None,
    metric_files: list[str] | None = None,
    stats_chunksize: int = 200_000,
    cache_path: str | Path | None = None,
    external_cache_paths: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Trinity-style RQ2 input stats over raw day directories (log/trace/metric CSVs).

    size_gb / n_records are computed from raw telemetry files under raw_dataset_dir,
    filtered by modality (T/M/L). Results are cached for reuse across modalities.
    """
    if raw_dataset_dir is None:
        raise ValueError("raw_dataset_dir is required for Trinity-aligned RQ2 size stats")

    dataset_dir = Path(raw_dataset_dir).expanduser().resolve()
    modality = str(modality).upper()
    metric_files = list(metric_files or [])
    chunksize = int(stats_chunksize)

    cache_key = json.dumps(
        {
            "dataset_dir": str(dataset_dir),
            "metric_files": metric_files,
            "start_date": start_date,
            "stats_chunksize": chunksize,
        },
        sort_keys=True,
    )

    # 1) Local cache
    local_cache = Path(cache_path) if cache_path else None
    if local_cache and local_cache.exists():
        try:
            payload = json.loads(local_cache.read_text(encoding="utf-8"))
            if cache_key in payload:
                combined = _combine_primitive_stats(payload[cache_key], modality)
                if combined is not None:
                    return combined
        except Exception:
            pass

    # 2) External caches (e.g. TrinityRCL cache with same raw root)
    for ext in external_cache_paths or []:
        ext_path = Path(ext)
        if not ext_path.exists():
            continue
        try:
            payload = json.loads(ext_path.read_text(encoding="utf-8"))
            if cache_key in payload:
                combined = _combine_primitive_stats(payload[cache_key], modality)
                if combined is not None:
                    if local_cache is not None:
                        _write_cache(local_cache, cache_key, payload[cache_key])
                    return combined
            # Trinity may store with slightly different key formatting; try fuzzy match on dataset_dir
            for key, prim_map in payload.items():
                if str(dataset_dir) in key and isinstance(prim_map, dict) and "T" in prim_map:
                    combined = _combine_primitive_stats(prim_map, modality)
                    if combined is not None:
                        if local_cache is not None:
                            _write_cache(local_cache, cache_key, prim_map)
                        return combined
        except Exception:
            continue

    # 3) Compute primitive T/M/L stats once, then combine
    primitive_map: dict[str, dict[str, Any]] = {}
    for prim in ("T", "M", "L"):
        primitive_map[prim] = _compute_raw_stats_for_modality(
            dataset_dir=dataset_dir,
            modality=prim,
            start_date=start_date,
            metric_files=metric_files,
            chunksize=chunksize,
        )
    if local_cache is not None:
        _write_cache(local_cache, cache_key, primitive_map)

    combined = _combine_primitive_stats(primitive_map, modality)
    assert combined is not None
    return combined


def _write_cache(cache_path: Path, cache_key: str, primitive_map: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
    payload[cache_key] = primitive_map
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _combine_primitive_stats(primitive_map: dict[str, Any], modality: str) -> dict[str, Any] | None:
    parts = []
    for ch in modality:
        if ch not in {"T", "M", "L"}:
            continue
        if ch not in primitive_map:
            return None
        parts.append(primitive_map[ch])
    if not parts:
        return {
            "size_gb": 0.0,
            "n_records": 0,
            "metrics_active_series": 0,
            "logs_template_count": 0,
            "traces_avg_spans_per_trace": 0.0,
            "source": "raw_empty",
        }
    return {
        "size_gb": sum(float(p["size_gb"]) for p in parts),
        "n_records": sum(int(p["n_records"]) for p in parts),
        "metrics_active_series": int(primitive_map.get("M", {}).get("metrics_active_series", 0))
        if "M" in modality
        else 0,
        "logs_template_count": int(primitive_map.get("L", {}).get("logs_template_count", 0))
        if "L" in modality
        else 0,
        "traces_avg_spans_per_trace": float(
            primitive_map.get("T", {}).get("traces_avg_spans_per_trace", 0.0)
        )
        if "T" in modality
        else 0.0,
        "source": "raw_primitive_cache",
    }


def _compute_raw_stats_for_modality(
    *,
    dataset_dir: Path,
    modality: str,
    start_date: str | None,
    metric_files: list[str],
    chunksize: int,
) -> dict[str, Any]:
    """Scan raw day folders for a single modality character T/M/L."""
    size_bytes = 0
    n_records = 0
    metric_pairs: set[tuple[str, str]] = set()
    log_templates: set[str] = set()
    trace_ids: set[str] = set()
    trace_span_total = 0

    day_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    for day_dir in day_dirs:
        if start_date and day_dir.name < str(start_date):
            continue
        gt_path = day_dir / "groundtruth.csv"
        if not gt_path.exists():
            continue

        if modality == "L":
            path = day_dir / "log" / "log.csv"
            if path.exists():
                size_bytes += path.stat().st_size
                for frame in pd.read_csv(path, usecols=["message"], chunksize=chunksize):
                    n_records += len(frame)
                    messages = frame["message"].dropna().astype(str).unique()
                    log_templates.update(normalize_log_template(m) for m in messages)

        if modality == "T":
            path = day_dir / "trace" / "trace.csv"
            if path.exists():
                size_bytes += path.stat().st_size
                usecols = None
                # Some datasets may miss columns; fall back gracefully.
                try:
                    for frame in pd.read_csv(path, usecols=["trace_id", "span_id"], chunksize=chunksize):
                        n_records += len(frame)
                        trace_span_total += len(frame)
                        trace_ids.update(
                            f"{day_dir.name}:{tid}"
                            for tid in frame["trace_id"].dropna().astype(str).unique()
                        )
                except ValueError:
                    for frame in pd.read_csv(path, chunksize=chunksize):
                        n_records += len(frame)
                        trace_span_total += len(frame)

        if modality == "M":
            metric_dir = day_dir / "metric"
            if metric_dir.is_dir():
                paths = (
                    [metric_dir / name for name in metric_files]
                    if metric_files
                    else sorted(metric_dir.glob("*.csv*"))
                )
                for path in paths:
                    if not path.exists() or not path.is_file():
                        continue
                    size_bytes += path.stat().st_size
                    try:
                        for frame in pd.read_csv(
                            path, usecols=["cmdb_id", "kpi_name"], chunksize=chunksize
                        ):
                            n_records += len(frame)
                            metric_pairs.update(
                                (str(row.cmdb_id), str(row.kpi_name))
                                for row in frame.drop_duplicates().itertuples(index=False)
                            )
                    except ValueError:
                        # Column names may differ; still count rows/size.
                        for frame in pd.read_csv(path, chunksize=chunksize):
                            n_records += len(frame)

    traces_avg = float(trace_span_total / len(trace_ids)) if trace_ids else 0.0
    return {
        "size_gb": size_bytes / (1024 ** 3),
        "n_records": int(n_records),
        "metrics_active_series": len(metric_pairs) if modality == "M" else 0,
        "logs_template_count": len(log_templates) if modality == "L" else 0,
        "traces_avg_spans_per_trace": traces_avg if modality == "T" else 0.0,
    }


def build_rq2_row(
    *,
    owner: str,
    method_id: str,
    dataset_id: str,
    modality: str,
    seed: int,
    input_stats: dict[str, Any],
    timings: dict[str, Any],
    mrr: float,
    top1: float,
    top3: float,
    top5: float,
) -> dict[str, Any]:
    row = {
        "owner": owner,
        "method_id": method_id,
        "dataset_id": dataset_id,
        "modality": modality,
        "seed": seed,
        "size_gb": round(float(input_stats.get("size_gb", 0.0)), 6),
        "n_records": int(input_stats.get("n_records", 0)),
        "t_preprocess_sec": round(float(timings.get("t_preprocess_sec", 0.0)), 6),
        "t_train_sec": round(float(timings.get("t_train_sec", 0.0)), 6),
        "t_infer_p50_ms": round(float(timings.get("t_infer_p50_ms", 0.0)), 6),
        "t_infer_p95_ms": round(float(timings.get("t_infer_p95_ms", 0.0)), 6),
        "peak_rss_gb": round(float(timings.get("peak_rss_gb", 0.0)), 6),
        "cpu_time_sec": round(float(timings.get("cpu_time_sec", 0.0)), 6),
        "mrr": round(float(mrr), 6),
        "top1": round(float(top1), 6),
        "top3": round(float(top3), 6),
        "top5": round(float(top5), 6),
        "metrics_active_series": int(input_stats.get("metrics_active_series", 0)),
        "logs_template_count": int(input_stats.get("logs_template_count", 0)),
        "traces_avg_spans_per_trace": round(float(input_stats.get("traces_avg_spans_per_trace", 0.0)), 6),
    }
    return {k: row[k] for k in RQ2_COLUMNS}
