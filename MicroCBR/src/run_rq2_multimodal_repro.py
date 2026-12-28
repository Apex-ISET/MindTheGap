#!/usr/bin/env python3
"""
Unified RQ2 multimodal reproduction for MicroCBR.

Pipeline:
1. Rebuild tri-modal fingerprints from raw datasets.
2. Derive 7 modality combinations from the shared tri-modal universe.
3. Stratify train/test on the shared raw event list.
4. Evaluate MicroCBR on each modality combination.
5. Collect RQ2 accuracy and offline cost metrics.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import logging
import os
import resource
import sys
import time
from collections import OrderedDict, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import yaml


LOGGER = logging.getLogger("rq2_multimodal_repro")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


MODALITY_SPECS = OrderedDict(
    [
        ("TML", ("trace", "metric", "log")),
        ("TM", ("trace", "metric")),
        ("TL", ("trace", "log")),
        ("ML", ("metric", "log")),
        ("T", ("trace",)),
        ("M", ("metric",)),
        ("L", ("log",)),
    ]
)

MODE_TO_SECTION = {
    "metric": "metrics",
    "trace": "traces",
    "log": "logs",
}

METRIC_INDEX_POOLS = {
    "network": [0, 1, 2, 3, 7, 11],
    "cpu": [0, 1, 2, 3, 4],
    "memory": [0, 1, 2, 3, 5, 6, 7, 8],
    "io": [0, 1, 2, 5, 6],
    "container": [0, 1, 2],
    "icmp": [0, 1, 2, 3, 4],
}

METRIC_RULES = OrderedDict(
    [
        ("icmp", ("icmp", "ping")),
        ("network", ("latency", "network", "net", "rx", "tx", "bandwidth", "tcp", "udp", "socket")),
        ("cpu", ("cpu", "core", "load")),
        ("memory", ("memory", "mem", "ram", "heap", "gc")),
        ("io", ("disk", "filesystem", "read", "write", "io")),
        ("container", ("container", "docker", "pod", "kube")),
    ]
)

LOG_PATTERN_INDEX = OrderedDict(
    [
        ("timeout", 0),
        ("error", 1),
        ("exception", 2),
        ("failed", 3),
        ("connection refused", 4),
        ("ioexception", 5),
        ("gettickets", 6),
        ("getrestticketnumber", 7),
        ("permission", 8),
        ("denied", 9),
        ("login", 10),
        ("auth", 11),
        ("token", 12),
        ("unauthorized", 13),
        ("oom", 14),
        ("out of memory", 15),
        ("disk", 16),
        ("file", 17),
        ("space", 18),
    ]
)

# Keep the PDF-aligned RQ2 main-result schema stable across future changes.
RQ2_SUMMARY_COLUMNS = [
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


@dataclass(frozen=True)
class DatasetConfig:
    dataset_id: str
    dataset_root: Path
    date_prefix: str
    microcbr_path: Path


@dataclass(frozen=True)
class EventRecord:
    name: str
    label: str
    date_dir: Path
    service: str
    instance: str
    st_time: pd.Timestamp
    ed_time: pd.Timestamp


def normalize_gaia_label(raw: str) -> str:
    return str(raw).strip().strip("[]").strip()


# Dataset locations can be overridden with environment variables:
#   MICROCBR_DATA_ROOT  root directory containing new_GAIA/, aiops/, ob/, tt/
#   MICROCBR_PATH       path to the microCBR package directory
DATA_ROOT = Path(os.environ.get("MICROCBR_DATA_ROOT", Path(__file__).resolve().parent.parent / "data"))
MICROCBR_PATH = Path(os.environ.get("MICROCBR_PATH", Path(__file__).resolve().parent / "microCBR"))

DATASET_CONFIGS = {
    "GAIA": DatasetConfig(
        dataset_id="GAIA",
        dataset_root=DATA_ROOT / "new_GAIA",
        date_prefix="2021-",
        microcbr_path=MICROCBR_PATH,
    ),
    "AIOps22": DatasetConfig(
        dataset_id="AIOps22",
        dataset_root=DATA_ROOT / "aiops",
        date_prefix="2022-",
        microcbr_path=MICROCBR_PATH,
    ),
    "OB": DatasetConfig(
        dataset_id="OB",
        dataset_root=DATA_ROOT / "ob",
        date_prefix="2022-",
        microcbr_path=MICROCBR_PATH,
    ),
    "TT": DatasetConfig(
        dataset_id="TT",
        dataset_root=DATA_ROOT / "tt",
        date_prefix="2023-",
        microcbr_path=MICROCBR_PATH,
    ),
}

DATASET_LABEL_ORDER = {
    "GAIA": [
        "login failure",
        "memory_anomalies",
        "file moving problem",
        "normal memory freed label",
        "access permission denied exception",
    ],
    "AIOps22": [
        "K8S容器网络丢包",
        "K8S容器网络资源包重新发送",
        "K8S容器读io负载",
        "K8S容器cpu负载",
        "K8S容器网络资源包损坏",
        "K8S容器内存负载",
        "K8S容器网络延迟",
        "K8S容器写io负载",
        "K8S容器进程中止",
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

DATASET_LABEL_ALIASES = {
    "GAIA": {
        "login failure": "login failure",
        "memory_anomalies": "memory_anomalies",
        "file moving program": "file moving problem",
        "file moving problem": "file moving problem",
        "normal memory freed label": "normal memory freed label",
        "access permission denied exception": "access permission denied exception",
    },
    "AIOps22": {
        "k8s容器网络丢包": "K8S容器网络丢包",
        "k8s容器网络资源包重新发送": "K8S容器网络资源包重新发送",
        "k8s容器读io负载": "K8S容器读io负载",
        "k8s容器cpu负载": "K8S容器cpu负载",
        "k8s容器网络资源包损坏": "K8S容器网络资源包损坏",
        "k8s容器内存负载": "K8S容器内存负载",
        "k8s容器网络延迟": "K8S容器网络延迟",
        "k8s容器写io负载": "K8S容器写io负载",
        "k8s容器进程中止": "K8S容器进程中止",
    },
    "OB": {
        "cpu_contention": "cpu_contention",
        "network_delay": "network_delay",
        "cpu_consumed": "cpu_consumed",
        "exception": "exception",
        "return": "return",
    },
    "TT": {
        "cpu_contention": "cpu_contention",
        "network_delay": "network_delay",
        "exception": "exception",
        "return": "return",
    },
}


@contextlib.contextmanager
def temp_cwd(path: Path):
    old = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old)


def current_rss_gb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return kb / (1024 * 1024)
    except OSError:
        pass
    return 0.0


def stable_bucket(name: str, buckets: Sequence[int]) -> int:
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()
    return buckets[int(digest, 16) % len(buckets)]


def map_metric_category(metric_name: str) -> Tuple[str, int]:
    lowered = metric_name.lower()
    for category, keywords in METRIC_RULES.items():
        if any(keyword in lowered for keyword in keywords):
            return category, stable_bucket(metric_name, METRIC_INDEX_POOLS[category])
    return "container", stable_bucket(metric_name, METRIC_INDEX_POOLS["container"])


def normalize_text_template(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.lower()
        .str.replace(r"\d+", "<n>", regex=True)
        .str.replace(r"[0-9a-f]{8,}", "<hex>", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def safe_name(value: str) -> str:
    return (
        str(value)
        .strip()
        .replace("[", "")
        .replace("]", "")
        .replace("/", "_")
        .replace(" ", "_")
    )


def build_event_name(date_dir: Path, label: str, instance: str, row_idx: int) -> str:
    return f"{date_dir.name}_{safe_name(label)}_{safe_name(instance or 'unknown')}_{row_idx}_fingerprint.yaml"


def normalize_label(dataset_id: str, raw_label: str) -> str:
    cleaned = normalize_gaia_label(raw_label) if dataset_id == "GAIA" else str(raw_label).strip()
    alias_map = DATASET_LABEL_ALIASES.get(dataset_id, {})
    return alias_map.get(cleaned.lower(), cleaned)


def load_events(config: DatasetConfig) -> List[EventRecord]:
    events: List[EventRecord] = []
    for date_dir in sorted(
        p for p in config.dataset_root.iterdir()
        if p.is_dir() and p.name.startswith(config.date_prefix)
    ):
        gt_file = date_dir / "groundtruth.csv"
        if not gt_file.exists():
            continue
        gt_df = pd.read_csv(gt_file)
        gt_df["st_time"] = pd.to_datetime(gt_df["st_time"])
        gt_df["ed_time"] = pd.to_datetime(gt_df["ed_time"])
        for row_idx, row in gt_df.iterrows():
            label = normalize_label(config.dataset_id, row["anomaly_type"])
            service = str(row.get("service", "") or "")
            instance = str(row.get("instance", "") or "")
            events.append(
                EventRecord(
                    name=build_event_name(date_dir, label, instance or service, row_idx),
                    label=label,
                    date_dir=date_dir,
                    service=service,
                    instance=instance,
                    st_time=row["st_time"],
                    ed_time=row["ed_time"],
                )
            )
    return events


def read_csv_light(path: Path, usecols=None) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path, usecols=usecols, on_bad_lines="skip", low_memory=False)
    except Exception:
        LOGGER.warning("failed to read CSV %s", path)
        return None


def robust_shift(window_values: pd.Series, baseline_values: pd.Series) -> Optional[str]:
    window_values = pd.to_numeric(window_values, errors="coerce").dropna()
    baseline_values = pd.to_numeric(baseline_values, errors="coerce").dropna()
    if len(window_values) < 3 or len(baseline_values) < 10:
        return None

    base_median = baseline_values.median()
    base_mad = (baseline_values - base_median).abs().median()
    window_median = window_values.median()

    if base_mad > 1e-9:
        robust_z = 0.6745 * (window_median - base_median) / base_mad
        if abs(robust_z) >= 3.5:
            return "spikes" if robust_z > 0 else "dips"

    base_mean = baseline_values.mean()
    base_std = baseline_values.std()
    if base_std > 1e-9:
        z_score = (window_values.mean() - base_mean) / base_std
        if abs(z_score) >= 2.5:
            return "spikes" if z_score > 0 else "dips"

    return None


def match_target(series: pd.Series, service: str, instance: str) -> pd.Series:
    values = series.fillna("").astype(str).str.lower()
    service_key = service.lower()
    instance_key = instance.lower()
    mask = pd.Series(False, index=series.index)
    if instance_key:
        mask = mask | values.str.contains(instance_key, regex=False)
    if service_key:
        mask = mask | values.str.contains(service_key, regex=False)
    if not instance_key and not service_key:
        mask = pd.Series(True, index=series.index)
    return mask


def dedupe_clues(clues: Iterable[Tuple[str, str, int, str]]) -> Dict[str, Dict[str, List[dict]]]:
    seen = set()
    organized: Dict[str, Dict[str, List[dict]]] = {}
    for modality, category, index, action in clues:
        key = (modality, category, index, action)
        if key in seen:
            continue
        seen.add(key)
        modality_map = organized.setdefault(modality, {})
        modality_map.setdefault(category, []).append({"index": index, "action": action})
    return organized


def collect_metric_clues(events: Sequence[EventRecord], metric_dir: Path) -> Dict[str, List[Tuple[str, str, int, str]]]:
    results: Dict[str, List[Tuple[str, str, int, str]]] = defaultdict(list)
    if not metric_dir.is_dir():
        return results

    for metric_file in sorted(metric_dir.glob("*.csv")):
        df = read_csv_light(metric_file)
        if df is None or "timestamp" not in df.columns or "value" not in df.columns:
            continue
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
        df = df.dropna(subset=["timestamp"])
        if df.empty:
            continue

        target_col = "cmdb_id" if "cmdb_id" in df.columns else None
        category, index = map_metric_category(metric_file.stem)

        for event in events:
            scoped = df
            if target_col:
                scoped = df[match_target(df[target_col], event.service, event.instance)]
            if scoped.empty:
                continue

            in_window = (scoped["timestamp"] >= event.st_time) & (scoped["timestamp"] <= event.ed_time)
            window_df = scoped[in_window]
            if window_df.empty:
                continue

            baseline_df = scoped[~in_window]
            if baseline_df.empty:
                baseline_df = scoped

            action = robust_shift(window_df["value"], baseline_df["value"])
            if action:
                results[event.name].append(("metrics", category, index, action))
            else:
                # Fallback: window has metric samples but no robust shift detected.
                # Mark as present so metric-only modality can still generate fingerprints.
                if not window_df.empty:
                    results[event.name].append(("metrics", category, index, "present"))

    return results


def collect_log_clues(events: Sequence[EventRecord], log_file: Path) -> Dict[str, List[Tuple[str, str, int, str]]]:
    results: Dict[str, List[Tuple[str, str, int, str]]] = defaultdict(list)
    df = read_csv_light(log_file)
    if df is None or "timestamp" not in df.columns or "message" not in df.columns:
        return results
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
    df = df.dropna(subset=["timestamp"])
    if df.empty:
        return results

    target_col = "service" if "service" in df.columns else None

    for event in events:
        scoped = df
        if target_col:
            scoped = df[match_target(df[target_col], event.service, event.instance)]
        if scoped.empty:
            continue
        in_window = (scoped["timestamp"] >= event.st_time) & (scoped["timestamp"] <= event.ed_time)
        window_df = scoped[in_window]
        if window_df.empty:
            continue
        messages = normalize_text_template(window_df["message"].fillna(""))
        merged = " ".join(messages.tolist())
        if not merged:
            continue
        for pattern, index in LOG_PATTERN_INDEX.items():
            if pattern in merged:
                results[event.name].append(("logs", "pod", index, "match"))
        # Fallback: if there are messages but no pattern matched, add a present clue
        # so that log-only modality can produce fingerprints.
        for event in events:
            scoped = df
            if target_col:
                scoped = df[match_target(df[target_col], event.service, event.instance)]
            if scoped.empty:
                continue
            in_window = (scoped["timestamp"] >= event.st_time) & (scoped["timestamp"] <= event.ed_time)
            window_df = scoped[in_window]
            if window_df.empty:
                continue
            messages = normalize_text_template(window_df["message"].fillna(""))
            merged = " ".join(messages.tolist())
            if merged and not any(r[0] == 'logs' for r in results.get(event.name, [])):
                results[event.name].append(("logs", "pod", 0, "present"))
    return results


def collect_trace_clues(events: Sequence[EventRecord], trace_file: Path) -> Dict[str, List[Tuple[str, str, int, str]]]:
    results: Dict[str, List[Tuple[str, str, int, str]]] = defaultdict(list)
    df = read_csv_light(trace_file)
    if df is None or "timestamp" not in df.columns:
        return results
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
    df = df.dropna(subset=["timestamp"])
    if df.empty:
        return results

    target_col = "service_name" if "service_name" in df.columns else None
    if "st_time" in df.columns and "ed_time" in df.columns:
        st_series = pd.to_numeric(df["st_time"], errors="coerce")
        ed_series = pd.to_numeric(df["ed_time"], errors="coerce")
        df["duration_ms"] = (ed_series - st_series) * 1000
    elif "duration" in df.columns:
        df["duration_ms"] = pd.to_numeric(df["duration"], errors="coerce") / 1000
    else:
        df["duration_ms"] = pd.NA

    for event in events:
        scoped = df
        if target_col:
            scoped = df[match_target(df[target_col], event.service, event.instance)]
        if scoped.empty:
            continue
        in_window = (scoped["timestamp"] >= event.st_time) & (scoped["timestamp"] <= event.ed_time)
        window_df = scoped[in_window]
        if window_df.empty:
            continue

        codes = pd.to_numeric(window_df.get("status_code"), errors="coerce").dropna()
        if not codes.empty:
            if (codes >= 500).any():
                results[event.name].append(("traces", "onehop", 1, "server_error"))
            elif ((codes >= 400) & (codes < 500)).any():
                results[event.name].append(("traces", "onehop", 1, "client_error"))
            elif (codes != 0).any():
                results[event.name].append(("traces", "onehop", 1, "error"))

        window_durations = pd.to_numeric(window_df["duration_ms"], errors="coerce").dropna()
        baseline_df = scoped[~in_window]
        if baseline_df.empty:
            baseline_df = scoped
        baseline_durations = pd.to_numeric(baseline_df["duration_ms"], errors="coerce").dropna()
        if len(window_durations) >= 3 and len(baseline_durations) >= 10:
            base_p95 = baseline_durations.quantile(0.95)
            win_p95 = window_durations.quantile(0.95)
            if base_p95 > 0 and win_p95 > max(1000.0, base_p95 * 1.5):
                results[event.name].append(("traces", "onehop", 0, "latency"))

        # Fallback: if there are trace rows in the event window but no specific
        # anomaly (status codes or latency) was detected, add a generic
        # "present" clue so that trace-only modality can still produce
        # fingerprints and be included in modality-specific evaluations.
        if window_df is not None and not window_df.empty and not any(r[0] == 'traces' for r in results.get(event.name, [])):
            results[event.name].append(("traces", "onehop", 0, "present"))

    return results


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def generate_reference_fingerprints(
    config: DatasetConfig,
    events: Sequence[EventRecord],
    reference_dir: Path,
    force: bool,
) -> Tuple[List[Path], float]:
    reference_dir.mkdir(parents=True, exist_ok=True)
    if not force:
        existing = sorted(reference_dir.glob("*.yaml"))
        if existing:
            LOGGER.info("[%s] reusing %s reference fingerprints from %s", config.dataset_id, len(existing), reference_dir)
            return existing, 0.0

    for old_file in reference_dir.glob("*.yaml"):
        old_file.unlink()

    start = time.perf_counter()
    events_by_date: Dict[Path, List[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_date[event.date_dir].append(event)

    written = 0
    for date_dir, date_events in sorted(events_by_date.items()):
        LOGGER.info(
            "[%s] scanning %s with %s events",
            config.dataset_id,
            date_dir.name,
            len(date_events),
        )
        metric_clues = collect_metric_clues(date_events, date_dir / "metric")
        log_clues = collect_log_clues(date_events, date_dir / "log" / "log.csv")
        trace_clues = collect_trace_clues(date_events, date_dir / "trace" / "trace.csv")

        date_written = 0
        for event in date_events:
            clues = []
            clues.extend(metric_clues.get(event.name, []))
            clues.extend(log_clues.get(event.name, []))
            clues.extend(trace_clues.get(event.name, []))
            anomalies = dedupe_clues(clues)
            if not anomalies:
                continue
            write_yaml(
                reference_dir / event.name,
                {"groundtruth": event.label, "anomalies": anomalies},
            )
            written += 1
            date_written += 1

        LOGGER.info(
            "[%s] finished %s: wrote %s/%s fingerprints (cumulative=%s)",
            config.dataset_id,
            date_dir.name,
            date_written,
            len(date_events),
            written,
        )

    elapsed = time.perf_counter() - start
    LOGGER.info("[%s] generated %s tri-modal fingerprints in %.3fs", config.dataset_id, written, elapsed)
    return sorted(reference_dir.glob("*.yaml")), elapsed


def derive_modality_fingerprints(
    reference_files: Iterable[Path],
    modality_root: Path,
    force: bool,
) -> Dict[str, float]:
    times: Dict[str, float] = {}
    for modality_name, modes in MODALITY_SPECS.items():
        out_dir = modality_root / modality_name / "all"
        if force and out_dir.exists():
            for old_file in out_dir.glob("*.yaml"):
                old_file.unlink()
        out_dir.mkdir(parents=True, exist_ok=True)

        start = time.perf_counter()
        if force or not any(out_dir.glob("*.yaml")):
            for ref_path in reference_files:
                ref_data = load_yaml(ref_path)
                filtered = {}
                for mode in modes:
                    section = MODE_TO_SECTION[mode]
                    if section in ref_data.get("anomalies", {}):
                        filtered[section] = deepcopy(ref_data["anomalies"][section])
                if not filtered:
                    continue
                write_yaml(
                    out_dir / ref_path.name,
                    {"groundtruth": ref_data["groundtruth"], "anomalies": filtered},
                )
        times[modality_name] = time.perf_counter() - start
    return times


def stratified_split(events: Sequence[EventRecord], train_ratio: float, seed: int) -> Tuple[List[str], List[str]]:
    grouped: Dict[str, List[str]] = defaultdict(list)
    for event in events:
        grouped[event.label].append(event.name)

    rng = Random(seed)
    train_names: List[str] = []
    test_names: List[str] = []
    for names in grouped.values():
        local = list(names)
        rng.shuffle(local)
        if len(local) == 1:
            train_cut = 1
        else:
            train_cut = round(len(local) * train_ratio)
            train_cut = max(1, min(len(local) - 1, train_cut))
        train_names.extend(local[:train_cut])
        test_names.extend(local[train_cut:])

    train_names.sort()
    test_names.sort()
    return train_names, test_names


def write_manifest(path: Path, names: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for name in names:
            handle.write(f"{name}\n")


def safe_load_fingerprint(reasoner, fingerprint_path: Path, cmd_dir: Path) -> bool:
    with temp_cwd(cmd_dir):
        try:
            reasoner.load_fingerprint(str(fingerprint_path.resolve()))
            return True
        except Exception:
            parsed = load_yaml(fingerprint_path)
            try:
                reasoner.load_fingerprint(parsed)
                return True
            except Exception:
                return False


def train_kb_from_manifest(train_names: Sequence[str], modality_dir: Path, kb_module):
    kb_data: Dict[str, List[dict]] = {}
    available = 0
    missing = 0
    for name in train_names:
        path = modality_dir / name
        if not path.exists():
            missing += 1
            continue
        parsed = load_yaml(path)
        label = str(parsed.get("groundtruth", "")).strip()
        anomalies = parsed.get("anomalies")
        if not label or not anomalies:
            missing += 1
            continue
        kb_data.setdefault(label, []).append(
            {
                "index": len(kb_data[label]),
                "experiment": f"train_{path.stem}",
                "instance_related": False,
                "anomalies": anomalies,
            }
        )
        available += 1
    if not kb_data:
        return None, available, missing
    kb_instance = kb_module.KB()
    kb_instance.kb = kb_data
    kb_instance._score_fingerprint()
    return kb_instance, available, missing


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def evaluate_modality(
    config: DatasetConfig,
    modality_name: str,
    modality_dir: Path,
    train_names: Sequence[str],
    test_names: Sequence[str],
    label_map: Dict[str, str],
) -> Tuple[dict, List[dict], dict, List[dict]]:
    sys.path.insert(0, str(config.microcbr_path))
    import kb as kb_module
    import reasoning as reasoning_module

    peak_rss = current_rss_gb()
    cpu_start = time.process_time()

    train_start = time.perf_counter()
    kb_instance, train_available, train_missing = train_kb_from_manifest(train_names, modality_dir, kb_module)
    if kb_instance is None:
        empty_per_fault = [
            {
                "dataset_id": config.dataset_id,
                "modality": modality_name,
                "fault_type": fault_type,
                "sample_count": 0,
                "HR@1": 0.0,
                "HR@3": 0.0,
                "HR@5": 0.0,
            }
            for fault_type in DATASET_LABEL_ORDER.get(config.dataset_id, [])
        ]
        return (
            {
                "dataset_id": config.dataset_id,
                "modality": modality_name,
                "t_train_sec": 0.0,
                "t_infer_p50_ms": 0.0,
                "t_infer_p95_ms": 0.0,
                "peak_rss_gb": current_rss_gb(),
                "cpu_time_sec": 0.0,
                "mrr": 0.0,
                "top1": 0.0,
                "top3": 0.0,
                "top5": 0.0,
            },
            [
                {
                    "file": name,
                    "true_label": label_map[name],
                    "status": "empty_train_kb",
                    "ranked_types": [],
                }
                for name in test_names
            ],
            {
                "train_available": 0,
                "train_missing": len(train_names),
                "test_total": len(test_names),
                "test_missing": len(test_names),
            },
            empty_per_fault,
        )
    train_elapsed = time.perf_counter() - train_start
    peak_rss = max(peak_rss, current_rss_gb())

    reasoner_cls = reasoning_module.Reasoner
    detailed_rows = []
    infer_times_ms: List[float] = []
    reciprocal_ranks: List[float] = []
    top_hits = {1: 0, 3: 0, 5: 0}
    missing = 0

    for name in test_names:
        truth = label_map[name]
        path = modality_dir / name
        if not path.exists():
            missing += 1
            detailed_rows.append(
                {
                    "file": name,
                    "true_label": truth,
                    "status": "missing_fingerprint",
                    "ranked_types": [],
                }
            )
            continue

        reasoner = reasoner_cls(kb_instance, use_cmds=False, use_logs=True, use_metrics=True, use_traces=True)
        infer_start = time.perf_counter()
        loaded = safe_load_fingerprint(reasoner, path.resolve(), config.microcbr_path)
        if not loaded:
            missing += 1
            detailed_rows.append(
                {
                    "file": name,
                    "true_label": truth,
                    "status": "load_failed",
                    "ranked_types": [],
                }
            )
            continue
        reasoner.reasoning()
        infer_elapsed = (time.perf_counter() - infer_start) * 1000
        infer_times_ms.append(infer_elapsed)
        peak_rss = max(peak_rss, current_rss_gb())

        ranked_types = [
            fault_type
            for fault_type, _ in sorted(
                dict(getattr(reasoner, "type_scores", {}) or {}).items(),
                key=lambda item: item[1],
                reverse=True,
            )
        ]
        reciprocal_rank = 0.0
        if truth in ranked_types:
            rank = ranked_types.index(truth) + 1
            reciprocal_rank = 1.0 / rank
            for k in (1, 3, 5):
                if rank <= k:
                    top_hits[k] += 1
        reciprocal_ranks.append(reciprocal_rank)
        detailed_rows.append(
            {
                "file": name,
                "true_label": truth,
                "status": "ok",
                "ranked_types": ranked_types,
                "reciprocal_rank": reciprocal_rank,
            }
        )

    cpu_elapsed = time.process_time() - cpu_start
    total_tests = len(test_names)
    metrics = {
        "dataset_id": config.dataset_id,
        "modality": modality_name,
        "t_train_sec": train_elapsed,
        "t_infer_p50_ms": percentile(infer_times_ms, 0.50),
        "t_infer_p95_ms": percentile(infer_times_ms, 0.95),
        "peak_rss_gb": peak_rss,
        "cpu_time_sec": cpu_elapsed,
        "mrr": sum(reciprocal_ranks) / total_tests if total_tests else 0.0,
        "top1": top_hits[1] / total_tests if total_tests else 0.0,
        "top3": top_hits[3] / total_tests if total_tests else 0.0,
        "top5": top_hits[5] / total_tests if total_tests else 0.0,
    }
    meta = {
        "train_available": train_available,
        "train_missing": train_missing,
        "test_total": total_tests,
        "test_missing": missing,
    }

    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in detailed_rows:
        grouped[row["true_label"]].append(row)

    per_fault_rows: List[dict] = []
    ordered_faults = DATASET_LABEL_ORDER.get(config.dataset_id, sorted(grouped.keys()))
    for fault_type in ordered_faults:
        items = grouped.get(fault_type, [])
        total = len(items)
        hr_at = {}
        for k in (1, 3, 5):
            hits = 0
            for item in items:
                ranked = item.get("ranked_types", [])
                if fault_type in ranked[:k]:
                    hits += 1
            hr_at[k] = hits / total if total else 0.0
        per_fault_rows.append(
            {
                "dataset_id": config.dataset_id,
                "modality": modality_name,
                "fault_type": fault_type,
                "sample_count": total,
                "HR@1": hr_at[1],
                "HR@3": hr_at[3],
                "HR@5": hr_at[5],
            }
        )

    return metrics, detailed_rows, meta, per_fault_rows


def count_metric_series(dataset_root: Path) -> int:
    active = set()
    for metric_file in dataset_root.rglob("metric/*.csv"):
        try:
            for chunk in pd.read_csv(
                metric_file,
                usecols=lambda col: col in {"cmdb_id", "kpi_name"},
                chunksize=200_000,
                on_bad_lines="skip",
                low_memory=False,
            ):
                if "cmdb_id" not in chunk.columns or "kpi_name" not in chunk.columns:
                    continue
                active.update(zip(chunk["cmdb_id"].astype(str), chunk["kpi_name"].astype(str)))
        except Exception:
            continue
    return len(active)


def count_log_templates(dataset_root: Path) -> int:
    templates = set()
    for log_file in dataset_root.rglob("log/log.csv"):
        try:
            for chunk in pd.read_csv(
                log_file,
                usecols=lambda col: col == "message",
                chunksize=200_000,
                on_bad_lines="skip",
                low_memory=False,
            ):
                if "message" not in chunk.columns:
                    continue
                templates.update(normalize_text_template(chunk["message"].dropna()).tolist())
        except Exception:
            continue
    return len(templates)


def average_trace_spans(dataset_root: Path) -> float:
    trace_counts: List[int] = []
    for trace_file in dataset_root.rglob("trace/trace.csv"):
        counter: Dict[str, int] = defaultdict(int)
        try:
            for chunk in pd.read_csv(
                trace_file,
                usecols=lambda col: col == "trace_id",
                chunksize=200_000,
                on_bad_lines="skip",
                low_memory=False,
            ):
                if "trace_id" not in chunk.columns:
                    continue
                for trace_id, count in chunk["trace_id"].value_counts(dropna=True).items():
                    counter[str(trace_id)] += int(count)
        except Exception:
            continue
        trace_counts.extend(counter.values())
    if not trace_counts:
        return 0.0
    return sum(trace_counts) / len(trace_counts)


def compute_dataset_size_gb(dataset_root: Path) -> float:
    total_bytes = 0
    for dirpath, _, filenames in os.walk(dataset_root):
        for filename in filenames:
            path = Path(dirpath) / filename
            try:
                total_bytes += path.stat().st_size
            except FileNotFoundError:
                continue
    return total_bytes / (1024 ** 3)


def collect_dataset_stats(config: DatasetConfig, events: Sequence[EventRecord], cache_file: Path, force: bool) -> dict:
    if cache_file.exists() and not force:
        return load_yaml(cache_file)

    LOGGER.info("[%s] collecting dataset-level cost stats", config.dataset_id)
    stats = {
        "size_gb": compute_dataset_size_gb(config.dataset_root),
        "n_records": len(events),
        "metrics_active_series": count_metric_series(config.dataset_root),
        "logs_template_count": count_log_templates(config.dataset_root),
        "traces_avg_spans_per_trace": average_trace_spans(config.dataset_root),
    }
    write_yaml(cache_file, stats)
    return stats


def minmax_norm(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if abs(high - low) < 1e-12:
        return [0.0 for _ in values]
    return [(value - low) / (high - low + 1e-12) for value in values]


def compute_cost_report(rows: List[dict]) -> List[dict]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["dataset_id"]].append(row)

    for dataset_rows in grouped.values():
        modality_masks = {
            "M": (1, 0, 0),
            "L": (0, 1, 0),
            "T": (0, 0, 1),
            "ML": (1, 1, 0),
            "TL": (0, 1, 1),
            "TM": (1, 0, 1),
            "TML": (1, 1, 1),
        }

        masked_metrics = []
        masked_logs = []
        masked_traces = []
        size_values = []
        record_values = []
        preprocess_values = []
        train_values = []
        infer_values = []
        rss_values = []
        cpu_values = []

        for row in dataset_rows:
            metric_mask, log_mask, trace_mask = modality_masks[row["modality"]]
            masked_metrics.append(row["metrics_active_series"] * metric_mask)
            masked_logs.append(row["logs_template_count"] * log_mask)
            masked_traces.append(row["traces_avg_spans_per_trace"] * trace_mask)
            size_values.append(row["size_gb"])
            record_values.append(row["n_records"])
            preprocess_values.append(row["t_preprocess_sec"])
            train_values.append(row["t_train_sec"])
            infer_values.append(row["t_infer_p95_ms"])
            rss_values.append(row["peak_rss_gb"])
            cpu_values.append(row["cpu_time_sec"])

        metric_norm = minmax_norm(masked_metrics)
        log_norm = minmax_norm(masked_logs)
        trace_norm = minmax_norm(masked_traces)
        size_norm = minmax_norm(size_values)
        record_norm = minmax_norm(record_values)
        preprocess_norm = minmax_norm(preprocess_values)
        train_norm = minmax_norm(train_values)
        infer_norm = minmax_norm(infer_values)
        rss_norm = minmax_norm(rss_values)
        cpu_norm = minmax_norm(cpu_values)

        for idx, row in enumerate(dataset_rows):
            complexity_norm = (metric_norm[idx] + log_norm[idx] + trace_norm[idx]) / 3.0
            c_data = 0.5 * size_norm[idx] + 0.3 * record_norm[idx] + 0.2 * complexity_norm
            c_compute = (
                0.20 * preprocess_norm[idx]
                + 0.20 * train_norm[idx]
                + 0.25 * infer_norm[idx]
                + 0.20 * rss_norm[idx]
                + 0.15 * cpu_norm[idx]
            )
            c_total = 0.4 * c_data + 0.6 * c_compute
            row["C_data"] = c_data
            row["C_compute"] = c_compute
            row["C_total"] = c_total
            row["Efficiency"] = row["mrr"] / (c_total + 1e-12)

    result = []
    for dataset_rows in grouped.values():
        result.extend(dataset_rows)
    return result


def apply_modality_mask(row: dict) -> dict:
    metric_mask = 1 if "M" in row["modality"] else 0
    log_mask = 1 if "L" in row["modality"] else 0
    trace_mask = 1 if "T" in row["modality"] else 0
    masked = dict(row)
    masked["metrics_active_series"] = row["metrics_active_series"] * metric_mask
    masked["logs_template_count"] = row["logs_template_count"] * log_mask
    masked["traces_avg_spans_per_trace"] = row["traces_avg_spans_per_trace"] * trace_mask
    return masked


def write_detailed_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "true_label", "status", "ranked_types"])
        for row in rows:
            writer.writerow(
                [
                    row["file"],
                    row["true_label"],
                    row["status"],
                    "|".join(row.get("ranked_types", [])),
                ]
            )


def validate_required_columns(rows: Sequence[dict], columns: Sequence[str], report_name: str) -> None:
    missing_by_row = []
    for idx, row in enumerate(rows):
        missing = [column for column in columns if column not in row]
        if missing:
            missing_by_row.append((idx, missing))
    if missing_by_row:
        details = "; ".join(
            f"row {idx} missing {','.join(missing)}"
            for idx, missing in missing_by_row[:5]
        )
        raise ValueError(f"{report_name} is missing required columns: {details}")


def write_summary_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_required_columns(rows, RQ2_SUMMARY_COLUMNS, "rq2_summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RQ2_SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in RQ2_SUMMARY_COLUMNS})


def write_cost_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "dataset_id",
        "modality",
        "mrr",
        "top1",
        "top3",
        "top5",
        "C_data",
        "C_compute",
        "C_total",
        "Efficiency",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})


def write_per_fault_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "dataset_id",
        "modality",
        "fault_type",
        "sample_count",
        "HR@1",
        "HR@3",
        "HR@5",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})


def write_per_fault_wide_csv(path: Path, rows: Sequence[dict], dataset_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    modalities = list(MODALITY_SPECS.keys())
    fault_order = DATASET_LABEL_ORDER.get(dataset_id, [])
    grouped: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for row in rows:
        grouped[row["fault_type"]][row["modality"]] = row

    if not fault_order:
        fault_order = sorted(grouped.keys())

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fault_type", "sample_count", "metric", *modalities])
        for fault_type in fault_order:
            modality_rows = grouped.get(fault_type, {})
            sample_count = 0
            for modality in modalities:
                if modality in modality_rows:
                    sample_count = modality_rows[modality]["sample_count"]
                    break
            for metric_name in ("HR@1", "HR@3", "HR@5"):
                row = [fault_type, sample_count, metric_name]
                for modality in modalities:
                    metric_row = modality_rows.get(modality)
                    value = metric_row[metric_name] if metric_row else 0.0
                    row.append(value)
                writer.writerow(row)


def run_dataset(
    config: DatasetConfig,
    work_root: Path,
    train_ratio: float,
    seed: int,
    force_rebuild: bool,
    force_stats: bool,
) -> Tuple[List[dict], Dict[str, dict]]:
    dataset_dir = work_root / config.dataset_id
    reference_dir = dataset_dir / "reference_tri_modal"
    modality_root = dataset_dir / "modalities"
    manifests_dir = dataset_dir / "manifests"
    detailed_dir = dataset_dir / "detailed"
    stats_cache = dataset_dir / "dataset_stats.yaml"

    events = load_events(config)
    LOGGER.info("[%s] loaded %s raw events", config.dataset_id, len(events))
    label_map = {event.name: event.label for event in events}

    reference_files, reference_elapsed = generate_reference_fingerprints(
        config=config,
        events=events,
        reference_dir=reference_dir,
        force=force_rebuild,
    )
    derive_times = derive_modality_fingerprints(reference_files, modality_root, force_rebuild)

    train_names, test_names = stratified_split(events, train_ratio, seed)
    write_manifest(manifests_dir / "train.txt", train_names)
    write_manifest(manifests_dir / "test.txt", test_names)

    dataset_stats = collect_dataset_stats(config, events, stats_cache, force_stats)

    rows: List[dict] = []
    per_fault_rows: List[dict] = []
    meta: Dict[str, dict] = {
        "reference_generated": len(reference_files),
        "reference_elapsed_sec": reference_elapsed,
        "train_total": len(train_names),
        "test_total": len(test_names),
    }
    for modality_name in MODALITY_SPECS:
        modality_dir = modality_root / modality_name / "all"
        metrics, detailed_rows, modality_meta, modality_per_fault = evaluate_modality(
            config=config,
            modality_name=modality_name,
            modality_dir=modality_dir,
            train_names=train_names,
            test_names=test_names,
            label_map=label_map,
        )
        write_detailed_csv(detailed_dir / f"{modality_name}.csv", detailed_rows)
        per_fault_rows.extend(modality_per_fault)
        row = {
            "owner": "MicroCBR",
            "method_id": "MicroCBR",
            "dataset_id": config.dataset_id,
            "modality": modality_name,
            "seed": seed,
            "size_gb": dataset_stats["size_gb"],
            "n_records": len(reference_files),
            "t_preprocess_sec": reference_elapsed if modality_name == "TML" else derive_times.get(modality_name, 0.0),
            "metrics_active_series": dataset_stats["metrics_active_series"],
            "logs_template_count": dataset_stats["logs_template_count"],
            "traces_avg_spans_per_trace": dataset_stats["traces_avg_spans_per_trace"],
        }
        row.update(metrics)
        rows.append(apply_modality_mask(row))
        meta[modality_name] = modality_meta

    write_per_fault_wide_csv(dataset_dir / "rq1_per_fault.csv", per_fault_rows, config.dataset_id)
    write_per_fault_csv(dataset_dir / "rq1_per_fault_long.csv", per_fault_rows)
    return rows, meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        type=str,
        default="GAIA,AIOps22,OB,TT",
        help="Comma-separated dataset ids: GAIA,AIOps22,OB,TT",
    )
    parser.add_argument(
        "--work_dir",
        type=Path,
        default=Path("./rq2_repro_run"),
    )
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force_rebuild", action="store_true")
    parser.add_argument("--force_stats", action="store_true")
    args = parser.parse_args(argv)

    selected = [item.strip() for item in args.datasets.split(",") if item.strip()]
    unknown = [item for item in selected if item not in DATASET_CONFIGS]
    if unknown:
        raise SystemExit(f"unknown datasets: {unknown}")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[dict] = []
    metadata: Dict[str, dict] = {}
    for dataset_id in selected:
        rows, meta = run_dataset(
            config=DATASET_CONFIGS[dataset_id],
            work_root=args.work_dir,
            train_ratio=args.train_ratio,
            seed=args.seed,
            force_rebuild=args.force_rebuild,
            force_stats=args.force_stats,
        )
        summary_rows.extend(rows)
        metadata[dataset_id] = meta

    cost_rows = compute_cost_report(summary_rows)
    write_summary_csv(args.work_dir / "rq2_summary.csv", summary_rows)
    write_cost_csv(args.work_dir / "rq2_costs.csv", cost_rows)
    write_yaml(args.work_dir / "run_metadata.yaml", metadata)
    LOGGER.info("wrote summary to %s", args.work_dir / "rq2_summary.csv")
    LOGGER.info("wrote cost report to %s", args.work_dir / "rq2_costs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
