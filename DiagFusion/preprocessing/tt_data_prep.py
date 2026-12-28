from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from public_function import save as save_pkl


NORMAL_LABEL = "[normal]"
TRAIN_PREFIX_COUNT = 7


def normalize_instance_to_service(instance_name: str) -> str:
    text = str(instance_name)
    match = re.match(r"^(.*?)-[0-9a-f]+-[0-9a-z]+$", text)
    if match:
        return match.group(1)
    match = re.match(r"^(.*?)-\d+$", text)
    if match:
        return match.group(1)
    return text


def sanitize_token(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(text).lower())
    return text.strip("_")


def hash_token(prefix: str, raw_text: str, size: int = 12) -> str:
    digest = hashlib.sha1(raw_text.encode("utf-8")).hexdigest()[:size]
    return f"{prefix}_{digest}"


def normalize_log_template(message: str) -> str:
    text = str(message).lower()
    text = re.sub(r"traceid:\s*[0-9a-f]+", "traceid:<id>", text)
    text = re.sub(r"spanid:\s*[0-9a-f]+", "spanid:<id>", text)
    text = re.sub(r"\b[0-9a-f]{8,}\b", "<hex>", text)
    text = re.sub(r"\b[a-z0-9]{16,}\b", "<id>", text)
    text = re.sub(r"\b[A-Z0-9]{8,}\b", "<code>", text)
    text = re.sub(r"\b\d+\.\d+\b", "<num>", text)
    text = re.sub(r"\b\d+\b", "<num>", text)
    text = re.sub(r"[^a-z0-9<>]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def log_token(message: str) -> str | None:
    template = normalize_log_template(message)
    if not template:
        return None
    return hash_token("logtmpl", template)


def normalize_trace_message(message: str) -> str:
    text = str(message).lower()
    text = re.sub(r"traceid:\s*[0-9a-f]+", "traceid:<id>", text)
    text = re.sub(r"spanid:\s*[0-9a-f]+", "spanid:<id>", text)
    text = re.sub(r"\b[0-9a-f]{8,}\b", "<hex>", text)
    text = re.sub(r"\b\d+\.\d+\b", "<num>", text)
    text = re.sub(r"\b\d+\b", "<num>", text)
    text = re.sub(r"[^a-z0-9<>]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def trace_op_token(message: str) -> str | None:
    normalized = normalize_trace_message(message)
    if not normalized:
        return None
    return hash_token("traceop", normalized)


def metric_direction(values: Iterable[float]) -> str:
    series = [float(value) for value in values if pd.notna(value)]
    if not series:
        return "0"
    delta = series[-1] - series[0]
    if math.isclose(delta, 0.0, abs_tol=1e-12):
        return "0"
    return "+" if delta > 0 else "-"


def metric_token(kpi_name: str, values: Iterable[float]) -> str:
    return f"metric_{sanitize_token(kpi_name)}_{metric_direction(values)}"


def load_run_table(project_root: Path, config: dict) -> pd.DataFrame:
    label_dir = project_root / config["base_path"] / config["demo_path"] / config["label"]
    return pd.read_csv(label_dir / config["he_dgl"]["run_table"], index_col=0)


def _collect_day_service_instances(day_dir: Path, groundtruth_df: pd.DataFrame) -> Dict[str, str]:
    service_instances: Dict[str, str] = {}

    for _, row in groundtruth_df.iterrows():
        service_instances[str(row["service"])] = str(row["instance"])

    for metric_path in sorted((day_dir / "metric").glob("*.csv")):
        metric_df = pd.read_csv(metric_path, usecols=["cmdb_id"])
        for cmdb_id in metric_df["cmdb_id"].dropna().astype(str).unique().tolist():
            service_name = normalize_instance_to_service(cmdb_id)
            if service_name in service_instances and service_instances[service_name] != cmdb_id:
                continue
            if service_name in set(groundtruth_df["service"].astype(str)):
                service_instances[service_name] = cmdb_id
    return service_instances


def _prepare_run_table(raw_root: Path, config: dict, label_dir: Path) -> tuple[pd.DataFrame, Dict[str, Dict[str, str]]]:
    official_days = config["official_days"]
    frames: List[pd.DataFrame] = []
    day_service_instances: Dict[str, Dict[str, str]] = {}

    for day in official_days:
        day_dir = raw_root / day
        groundtruth_path = day_dir / "groundtruth.csv"
        frame = pd.read_csv(groundtruth_path)
        frame["st_time"] = pd.to_datetime(frame["st_time"])
        frame["ed_time"] = pd.to_datetime(frame["ed_time"])
        frame["message"] = ""
        frame["datetime"] = frame["date"]
        frames.append(frame)
        day_service_instances[day] = _collect_day_service_instances(day_dir, frame)

    run_table = pd.concat(frames, ignore_index=True)
    run_table = run_table.sort_values(["st_time", "service", "instance"], kind="mergesort").reset_index(drop=True)
    run_table["data_type"] = ["train" if idx < TRAIN_PREFIX_COUNT else "test" for idx in range(len(run_table))]
    run_table["st_time"] = run_table["st_time"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    run_table["ed_time"] = run_table["ed_time"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    run_table = run_table[
        ["datetime", "service", "instance", "message", "level", "anomaly_type", "st_time", "ed_time", "duration", "data_type"]
    ]
    run_table.index.name = "index"

    label_dir.mkdir(parents=True, exist_ok=True)
    run_table.to_csv(label_dir / "tt_resplit.csv")
    run_table.to_csv(label_dir / "demo.csv")

    train_fault_types = run_table[run_table["data_type"] == "train"]["anomaly_type"].astype(str).tolist()
    manifest = {
        "official_days": official_days,
        "train_prefix_count": TRAIN_PREFIX_COUNT,
        "test_case_count": int((run_table["data_type"] == "test").sum()),
        "day_service_instances": day_service_instances,
        "train_fault_types_seen": sorted(set(train_fault_types)),
        "train_fault_types_unseen": sorted(set(config["fault_type_order"]) - set(train_fault_types)),
    }
    (label_dir / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_table, day_service_instances


def _initialize_token_store(case_ids: Iterable[int], nodes: List[str]) -> tuple[dict, dict]:
    token_store = {str(case_id): {node: [] for node in nodes} for case_id in case_ids}
    seen_tokens = {str(case_id): {node: set() for node in nodes} for case_id in case_ids}
    return token_store, seen_tokens


def _append_token(token_store: dict, seen_tokens: dict, case_id: str, node: str, token: str | None) -> None:
    if not token:
        return
    if token in seen_tokens[case_id][node]:
        return
    seen_tokens[case_id][node].add(token)
    token_store[case_id][node].append(token)


def _collect_case_windows(run_table: pd.DataFrame) -> Dict[str, List[dict]]:
    by_day: Dict[str, List[dict]] = {}
    for case_id, row in run_table.iterrows():
        by_day.setdefault(str(row["datetime"]), []).append(
            {
                "case_id": str(case_id),
                "st_ts": pd.Timestamp(row["st_time"]).timestamp(),
                "ed_ts": pd.Timestamp(row["ed_time"]).timestamp(),
                "instance": str(row["instance"]),
                "anomaly_type": str(row["anomaly_type"]),
            }
        )
    return by_day


def _load_filtered_frame(csv_path: Path, usecols: List[str], min_ts: float, max_ts: float, time_col: str) -> pd.DataFrame:
    frames = []
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=200000):
        chunk[time_col] = chunk[time_col].astype(float)
        chunk = chunk[(chunk[time_col] >= min_ts) & (chunk[time_col] <= max_ts)]
        if not chunk.empty:
            frames.append(chunk)
    if not frames:
        return pd.DataFrame(columns=usecols)
    return pd.concat(frames, ignore_index=True)


def _process_logs_for_day(
    day_dir: Path,
    cases: List[dict],
    day_service_instances: Dict[str, str],
    token_store: dict,
    seen_tokens: dict,
) -> None:
    min_ts = min(case["st_ts"] for case in cases)
    max_ts = max(case["ed_ts"] for case in cases)
    log_df = _load_filtered_frame(day_dir / "log" / "log.csv", ["timestamp", "service", "message"], min_ts, max_ts, "timestamp")
    if log_df.empty:
        return
    log_df = log_df[log_df["service"].isin(day_service_instances.keys())]
    for case in cases:
        case_df = log_df[(log_df["timestamp"] >= case["st_ts"]) & (log_df["timestamp"] <= case["ed_ts"])]
        for _, row in case_df.iterrows():
            node = day_service_instances.get(str(row["service"]))
            if node:
                _append_token(token_store, seen_tokens, case["case_id"], node, log_token(str(row["message"])))


def _process_traces_for_day(
    day_dir: Path,
    cases: List[dict],
    day_service_instances: Dict[str, str],
    token_store: dict,
    seen_tokens: dict,
) -> None:
    min_ts = min(case["st_ts"] for case in cases)
    max_ts = max(case["ed_ts"] for case in cases)
    trace_df = _load_filtered_frame(
        day_dir / "trace" / "trace.csv",
        ["timestamp", "service_name", "trace_id", "span_id", "parent_id", "message"],
        min_ts,
        max_ts,
        "timestamp",
    )
    if trace_df.empty:
        return
    focus_services = set(day_service_instances.keys())
    trace_df = trace_df[trace_df["service_name"].isin(focus_services)]
    span_lookup = {(str(row.trace_id), str(row.span_id)): str(row.service_name) for row in trace_df.itertuples(index=False)}

    for case in cases:
        case_df = trace_df[(trace_df["timestamp"] >= case["st_ts"]) & (trace_df["timestamp"] <= case["ed_ts"])]
        for row in case_df.itertuples(index=False):
            service_name = str(row.service_name)
            node = day_service_instances.get(service_name)
            if not node:
                continue
            _append_token(token_store, seen_tokens, case["case_id"], node, trace_op_token(str(row.message)))
            parent_service = span_lookup.get((str(row.trace_id), str(row.parent_id)))
            if parent_service and parent_service in focus_services and parent_service != service_name:
                edge_token = f"traceedge_{sanitize_token(parent_service)}_to_{sanitize_token(service_name)}"
                _append_token(token_store, seen_tokens, case["case_id"], node, edge_token)


def _process_metrics_for_day(
    day_dir: Path,
    cases: List[dict],
    day_service_instances: Dict[str, str],
    token_store: dict,
    seen_tokens: dict,
) -> None:
    metric_frames = []
    min_ts = min(case["st_ts"] for case in cases)
    max_ts = max(case["ed_ts"] for case in cases)
    valid_instances = set(day_service_instances.values())

    for metric_path in sorted((day_dir / "metric").glob("*.csv")):
        metric_df = pd.read_csv(metric_path, usecols=["timestamp", "cmdb_id", "kpi_name", "value"])
        metric_df["timestamp"] = metric_df["timestamp"].astype(float)
        metric_df = metric_df[(metric_df["timestamp"] >= min_ts) & (metric_df["timestamp"] <= max_ts)]
        metric_df = metric_df[metric_df["cmdb_id"].isin(valid_instances)]
        if not metric_df.empty:
            metric_frames.append(metric_df)

    if not metric_frames:
        return
    metric_df = pd.concat(metric_frames, ignore_index=True)

    for case in cases:
        case_df = metric_df[(metric_df["timestamp"] >= case["st_ts"]) & (metric_df["timestamp"] <= case["ed_ts"])]
        if case_df.empty:
            continue
        grouped = case_df.sort_values("timestamp").groupby(["cmdb_id", "kpi_name"], sort=False)["value"]
        for (cmdb_id, kpi_name), values in grouped:
            _append_token(token_store, seen_tokens, case["case_id"], str(cmdb_id), metric_token(str(kpi_name), values.tolist()))


def _build_parse_payload(
    run_table: pd.DataFrame,
    nodes: List[str],
    raw_root: Path,
    day_service_instances: Dict[str, Dict[str, str]],
) -> dict:
    token_store, seen_tokens = _initialize_token_store(run_table.index.tolist(), nodes)
    case_windows = _collect_case_windows(run_table)

    for day, cases in case_windows.items():
        day_dir = raw_root / day
        instances = day_service_instances[day]
        _process_traces_for_day(day_dir, cases, instances, token_store, seen_tokens)
        _process_logs_for_day(day_dir, cases, instances, token_store, seen_tokens)
        _process_metrics_for_day(day_dir, cases, instances, token_store, seen_tokens)

    payload = {}
    for case_id, row in run_table.iterrows():
        key = str(case_id)
        payload[key] = {}
        for node in nodes:
            label = str(row["anomaly_type"]) if node == str(row["instance"]) else NORMAL_LABEL
            payload[key][(node, label)] = " ".join(token_store[key][node]).strip()
    return payload


def prepare_tt_dataset(project_root: Path, config: dict, force: bool = False) -> Path:
    raw_root = (project_root / config["raw_dataset_root"]).resolve()
    label_dir = project_root / config["base_path"] / config["demo_path"] / config["label"]
    parse_path = label_dir / config["parse"]["save_path"]
    run_table_path = label_dir / config["he_dgl"]["run_table"]
    nodes = config["he_dgl"]["nodes"].split()

    if not force and run_table_path.exists() and parse_path.exists():
        return run_table_path

    run_table, day_service_instances = _prepare_run_table(raw_root, config, label_dir)
    parse_payload = _build_parse_payload(run_table, nodes, raw_root, day_service_instances)

    parse_path.parent.mkdir(parents=True, exist_ok=True)
    save_pkl(str(parse_path), parse_payload)
    return run_table_path
