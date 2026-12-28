from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SERVICE_POD_SUFFIX = re.compile(r"(-[a-f0-9]{6,10})?-[a-z0-9]{4,6}$")
AI_OPS_SUFFIX = re.compile(r"-\d+$")
NUMBER_TOKEN = re.compile(r"\b\d+(?:\.\d+)?\b")
HEX_TOKEN = re.compile(r"\b[0-9a-fA-F]{8,}\b")


def parse_time(value: object) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return 0.0
    try:
        return float(text)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return pd.to_datetime(text).timestamp()


def normalize_service(dataset: str, value: object) -> str:
    text = str(value).strip()
    if not text or text == "nan":
        return ""
    if dataset == "GAIA":
        if "." in text:
            text = text.split(".")[-1]
        return re.sub(r"\d+$", "", text)
    if dataset == "AIOps22":
        return AI_OPS_SUFFIX.sub("", text)
    return SERVICE_POD_SUFFIX.sub("", text)


def split_host_service(dataset: str, cmdb_id: object) -> tuple[str, str]:
    text = str(cmdb_id).strip()
    if dataset == "GAIA" and "." in text:
        host, service = text.rsplit(".", 1)
        return host, normalize_service(dataset, service)
    service = normalize_service(dataset, text)
    return text, service


def normalize_log_template(message: object) -> str:
    text = str(message)
    text = HEX_TOKEN.sub("<HEX>", text)
    text = NUMBER_TOKEN.sub("<NUM>", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:8]


def log_level(message: object) -> str:
    text = str(message).lower()
    if "error" in text or "exception" in text or "fail" in text or "warning" in text:
        return "error" if "error" in text or "exception" in text or "fail" in text else "warning"
    return "info"


def status_is_failure(value: object) -> bool:
    text = str(value).strip().lower()
    if text in {"", "nan", "0", "ok", "200"}:
        return False
    try:
        return int(float(text)) >= 400
    except ValueError:
        return True


def standardize(values: Iterable[float]) -> np.ndarray:
    arr = np.array(list(values), dtype=float)
    if arr.size == 0:
        return arr
    mean = arr.mean()
    std = arr.std()
    if std == 0:
        std = 1e-5
    return (arr - mean) / std


def dwt(ts1: Iterable[float], ts2: Iterable[float]) -> float:
    a = standardize(ts1)
    b = standardize(ts2)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    n, m = len(a), len(b)
    matrix = np.full((n + 1, m + 1), np.inf)
    matrix[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(a[i - 1] - b[j - 1])
            matrix[i, j] = cost + min(matrix[i - 1, j], matrix[i, j - 1], matrix[i - 1, j - 1])
    dist = matrix[n, m]
    return 1.0 if dist == 0 else float(1.0 / dist)


def cort(ts1: Iterable[float], ts2: Iterable[float]) -> float:
    a = standardize(ts1)
    b = standardize(ts2)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    da = a[1:] - a[:-1]
    db = b[1:] - b[:-1]
    denom = np.sqrt(np.power(da, 2).sum()) * np.sqrt(np.power(db, 2).sum())
    if denom == 0:
        denom = 1e-5
    score = (float(np.dot(da, db)) / denom + 1.0) / 2.0
    return max(0.0, min(1.0, score))


def detect_score(series: Iterable[float], reference_size: int = 30) -> float:
    values = np.array(list(series), dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return 0.0
    cnt = min(reference_size, len(values) - 1)
    ref = values[:cnt]
    det = values[cnt:]
    std = ref.std()
    if std == 0:
        std = 1e-5
    scores = np.abs(det - ref.mean()) / (3.0 * std)
    if len(scores) == 0:
        return 0.0
    return float(max(0.0, scores.max() - 1.0))


def bucket_values(
    df: pd.DataFrame,
    st_time: float,
    ed_time: float,
    itv: int,
    value_column: str = "value",
    agg: str = "mean",
) -> list[float]:
    slots = max(1, int((ed_time - st_time) / itv))
    if df.empty:
        return [0.0] * slots
    timestamps = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(dtype=float)
    values = pd.to_numeric(df[value_column], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(timestamps) & np.isfinite(values)
    if not valid.any():
        return [0.0] * slots
    bins = ((timestamps[valid] - st_time) // itv).astype(int)
    values = values[valid]
    in_window = (bins >= 0) & (bins < slots)
    if not in_window.any():
        return [0.0] * slots
    bins = bins[in_window]
    values = values[in_window]
    sums = np.bincount(bins, weights=values, minlength=slots).astype(float)
    if agg == "sum":
        out = sums
    else:
        counts = np.bincount(bins, minlength=slots).astype(float)
        out = np.full(slots, np.nan, dtype=float)
        np.divide(sums, counts, out=out, where=counts > 0)
    return interpolate(out.tolist())


def bucket_count(df: pd.DataFrame, st_time: float, ed_time: float, itv: int) -> list[float]:
    slots = max(1, int((ed_time - st_time) / itv))
    if df.empty:
        return [0.0] * slots
    timestamps = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(timestamps)
    if not valid.any():
        return [0.0] * slots
    bins = ((timestamps[valid] - st_time) // itv).astype(int)
    in_window = (bins >= 0) & (bins < slots)
    if not in_window.any():
        return [0.0] * slots
    counts = np.bincount(bins[in_window], minlength=slots).astype(float)
    return [float(v) for v in counts.tolist()]


def interpolate(values: Iterable[float]) -> list[float]:
    arr = pd.Series(list(values), dtype="float64")
    if arr.empty:
        return []
    arr = arr.interpolate(limit_direction="both").fillna(0.0)
    return [float(v) for v in arr.tolist()]


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
