"""Read cleaned daily CSVs in chunks, keeping only the relevant case windows."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

COLUMNS = {
    "log": ["timestamp", "service", "message"],
    "metric": ["timestamp", "cmdb_id", "kpi_name", "value"],
    "trace": ["st_time", "ed_time", "trace_id", "span_id", "parent_id", "service_name", "status_code"],
}


def seconds(values):
    numbers = pd.to_numeric(values, errors="coerce")
    return numbers.where(numbers.abs() < 1e11, numbers / 1000.0)


def by_day(root, labels, offset, before):
    days = defaultdict(list)
    zone = timezone(timedelta(hours=offset))
    for row in labels:
        dt = datetime.fromisoformat(row["st_time"])
        dt = dt.replace(tzinfo=zone) if dt.tzinfo is None else dt.astimezone(zone)
        if not (root / dt.date().isoformat()).is_dir():
            raise FileNotFoundError(f"No telemetry day for case {row['index']}: {dt.date()}")
        start = dt.timestamp()
        lo, hi = (start - 3600, start) if before else (start, start + 1200)
        for day in sorted({datetime.fromtimestamp(t, zone).date() for t in (lo, hi)}):
            path = root / day.isoformat()
            if path.is_dir():
                days[path].append((row["index"], lo, hi))
    return days


def windows(root, labels, offset, kind, before=False):
    """The same sample may belong to several overlapping fault windows."""
    for day, cases in sorted(by_day(root, labels, offset, before).items()):
        files = (sorted((day / kind).glob("*.csv")) if kind == "metric"
                 else [day / kind / (kind + ".csv")])
        if not files:
            raise FileNotFoundError(f"No {kind} files in {day}")
        for path in files:
            columns = list(COLUMNS[kind])
            if kind == "trace" and "url" in pd.read_csv(path, nrows=0).columns:
                columns.append("url")
            time = "st_time" if kind == "trace" else "timestamp"
            with pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False,
                             chunksize=100000) as reader:
                for chunk in reader:
                    chunk[time] = seconds(chunk[time])
                    chunk = chunk.dropna(subset=[time]).sort_values(time, kind="stable")
                    ticks = chunk[time].to_numpy()
                    for key, lo, hi in cases:
                        left = np.searchsorted(ticks, lo, side="right")
                        right = np.searchsorted(ticks, hi, side="left")
                        if left < right:
                            yield key, chunk.iloc[left:right].copy()


def trace_windows(root, labels, offset, before):
    # Parents can occur in a different chunk. Spool per case to bound peak memory.
    with tempfile.TemporaryDirectory(prefix="tvdiag-spans-") as tmp:
        paths = {}
        for key, frame in windows(root, labels, offset, "trace", before):
            path = paths.setdefault(key, Path(tmp) / (key + ".csv"))
            if "url" not in frame:
                frame["url"] = ""
            frame[COLUMNS["trace"] + ["url"]].to_csv(
                path, index=False, mode="a", header=not path.exists())
        for key, path in paths.items():
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
            frame["st_time"] = pd.to_numeric(frame["st_time"])
            frame["ed_time"] = seconds(frame["ed_time"])
            frame = frame[frame["ed_time"] >= frame["st_time"]].copy()
            yield key, frame
            path.unlink()
