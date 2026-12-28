import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import os
import pickle
import re
from collections import defaultdict
from datetime import datetime, timezone

import dgl
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


SOURCE_ROOT = os.environ.get("ART_RAW_OB_DIR", os.path.join(RAW_DIR, "NewDataset", "ob"))
ART_DATA_DIR = os.path.join(DATA_DIR, "ob")
ART_CONFIG_PATH = os.path.join(ART_ROOT, "src", "config", "ob.yaml")

KPI_LIST = [
    "pod_network_receive_bytes",
    "pod_cpu_usage_rate_percent",
    "node_memory_usage_rate_percent",
    "pod_server_latency_p99_s",
    "pod_workload_ops",
    "pod_client_latency_p90_s",
    "pod_success_rate_percent",
    "pod_network_transmit_bytes",
    "pod_memory_usage_mi",
    "pod_client_latency_p95_s",
    "node_cpu_usage_rate_percent",
    "pod_client_latency_p99_s",
    "node_network_receive_bytes",
    "pod_syscall_write",
    "pod_syscall_read",
    "pod_server_latency_p90_s",
    "pod_cpu_usage_m",
    "pod_memory_usage_rate_percent",
    "pod_server_latency_p95_s",
]

ANOMALY_DICT = {
    "network_delay": "network",
    "return": "return",
    "exception": "exception",
    "cpu_contention": "cpu",
    "cpu_consumed": "cpu",
}

POD_SUFFIX_RE = re.compile(r"-[a-z0-9]{5,10}-[a-z0-9]{4,6}$")


def normalize_service(name):
    name = str(name)
    if name == "nan" or name == "":
        return name
    if name == "redis-cart" or name.startswith("redis-cart-"):
        return "redis-cart"
    return POD_SUFFIX_RE.sub("", name)


def parse_utc_timestamp(value):
    value = str(value).split(".")[0]
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def dump_pkl(path, data):
    with open(path, "wb") as f:
        pickle.dump(data, f)


def build_cases(date_dirs):
    frames = []
    for date_dir in date_dirs:
        path = os.path.join(SOURCE_ROOT, date_dir, "groundtruth.csv")
        if os.path.exists(path):
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"No groundtruth.csv files under {SOURCE_ROOT}")

    cases = pd.concat(frames, ignore_index=True)
    cases["timestamp"] = cases["st_time"].apply(parse_utc_timestamp)
    cases["failure_type"] = cases["anomaly_type"]
    cases["cmdb_id"] = cases["service"].apply(normalize_service)
    cases["level"] = cases["failure_type"].map(ANOMALY_DICT).fillna(cases["failure_type"])
    cases = cases.loc[:, ["timestamp", "failure_type", "cmdb_id", "level"]]
    cases = cases.sort_values("timestamp").reset_index(drop=True)
    return cases


def discover_services(date_dirs, cases):
    services = set(cases["cmdb_id"].dropna().map(normalize_service))
    for date_dir in date_dirs:
        metric_dir = os.path.join(SOURCE_ROOT, date_dir, "metric")
        for kpi in KPI_LIST:
            path = os.path.join(metric_dir, f"{kpi}.csv")
            if not os.path.exists(path):
                continue
            metric_df = pd.read_csv(path, usecols=["cmdb_id"])
            services.update(metric_df["cmdb_id"].map(normalize_service).dropna())

        trace_path = os.path.join(SOURCE_ROOT, date_dir, "trace", "trace.csv")
        if os.path.exists(trace_path):
            trace_services = pd.read_csv(trace_path, usecols=["service_name"])
            services.update(trace_services["service_name"].map(normalize_service).dropna())

    return sorted(service for service in services if service and service != "cmdb_id")


def build_metric_features(date_dirs, services):
    service_hash = {service: index for index, service in enumerate(services)}
    timestamps_by_date = defaultdict(set)
    metric_features = defaultdict(lambda: np.zeros((len(services), len(KPI_LIST)), dtype=np.float32))

    for kpi_index, kpi in enumerate(KPI_LIST):
        frames = []
        for date_dir in date_dirs:
            path = os.path.join(SOURCE_ROOT, date_dir, "metric", f"{kpi}.csv")
            if not os.path.exists(path):
                continue
            metric_df = pd.read_csv(path, usecols=["timestamp", "cmdb_id", "value", "date"])
            metric_df["service"] = metric_df["cmdb_id"].map(normalize_service)
            metric_df = metric_df[metric_df["service"].isin(service_hash)]
            frames.append(metric_df.loc[:, ["timestamp", "service", "value", "date"]])
        if not frames:
            continue

        kpi_df = pd.concat(frames, ignore_index=True)
        kpi_df["value"] = pd.to_numeric(kpi_df["value"], errors="coerce").fillna(0.0)
        grouped = kpi_df.groupby(["date", "timestamp", "service"], as_index=False)["value"].mean()
        std = grouped["value"].std()
        if not np.isfinite(std) or std == 0:
            std = 1.0
        mean = grouped["value"].mean()
        grouped["value"] = (grouped["value"] - mean) / std

        for row in grouped.itertuples(index=False):
            timestamp = float(row.timestamp)
            service_id = service_hash[row.service]
            metric_features[timestamp][service_id, kpi_index] = float(row.value)
            timestamps_by_date[str(row.date)].add(timestamp)

    return metric_features, {date: sorted(values) for date, values in timestamps_by_date.items()}


def assign_bucket(timestamps, values):
    if len(timestamps) == 0:
        return np.full(len(values), np.nan), np.full(len(values), -1)
    ts_array = np.asarray(timestamps, dtype=np.float64)
    positions = np.searchsorted(ts_array, values, side="right") - 1
    valid = (positions >= 0) & (positions < len(ts_array))
    buckets = np.full(len(values), np.nan)
    bins = np.full(len(values), -1)
    if valid.any():
        selected = ts_array[positions[valid]]
        deltas = values[valid] - selected
        valid_delta = (deltas >= 0) & (deltas < 60)
        valid_indices = np.where(valid)[0][valid_delta]
        buckets[valid_indices] = selected[valid_delta]
        bins[valid_indices] = (deltas[valid_delta] // 10).astype(int)
    return buckets, bins


def build_trace_features_and_edges(date_dirs, services, timestamps_by_date):
    service_hash = {service: index for index, service in enumerate(services)}
    trace_features = defaultdict(lambda: np.zeros((len(services), 6), dtype=np.float32))
    edge_sets = defaultdict(set)

    for date_dir in date_dirs:
        trace_path = os.path.join(SOURCE_ROOT, date_dir, "trace", "trace.csv")
        if not os.path.exists(trace_path):
            continue

        sample_ts = timestamps_by_date.get(date_dir, [])
        if not sample_ts:
            continue

        trace_df = pd.read_csv(
            trace_path,
            usecols=["timestamp", "service_name", "trace_id", "span_id", "parent_id", "st_time", "ed_time"],
        )
        trace_df["service"] = trace_df["service_name"].map(normalize_service)
        trace_df = trace_df[trace_df["service"].isin(service_hash)]
        trace_df["service_id"] = trace_df["service"].map(service_hash)
        trace_df["duration"] = pd.to_numeric(trace_df["ed_time"], errors="coerce") - pd.to_numeric(trace_df["st_time"], errors="coerce")
        trace_df["duration"] = trace_df["duration"].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)

        buckets, bins = assign_bucket(sample_ts, trace_df["timestamp"].to_numpy(dtype=np.float64))
        trace_df["bucket_ts"] = buckets
        trace_df["bin"] = bins
        trace_df = trace_df.dropna(subset=["bucket_ts"])
        trace_df = trace_df[(trace_df["bin"] >= 0) & (trace_df["bin"] < 6)]

        grouped = trace_df.groupby(["bucket_ts", "service_id", "bin"], as_index=False)["duration"].mean()
        std = grouped["duration"].std()
        if not np.isfinite(std) or std == 0:
            std = 1.0
        mean = grouped["duration"].mean()
        grouped["duration"] = (grouped["duration"] - mean) / std
        for row in grouped.itertuples(index=False):
            trace_features[float(row.bucket_ts)][int(row.service_id), int(row.bin)] = float(row.duration)

        trace_df = trace_df.sort_values("trace_id")
        for _, group in tqdm(trace_df.groupby("trace_id", sort=False), desc=f"edges {date_dir}"):
            span_to_service = dict(zip(group["span_id"], group["service_id"]))
            for row in group.itertuples(index=False):
                parent_service = span_to_service.get(row.parent_id)
                if parent_service is None or parent_service == row.service_id:
                    continue
                edge_sets[float(row.bucket_ts)].add((int(parent_service), int(row.service_id)))

    return trace_features, edge_sets


def build_sample(timestamp, node_count, features, edge_set):
    if edge_set:
        src, dst = zip(*sorted(edge_set))
    else:
        src, dst = [], []
    graph = dgl.graph((list(src), list(dst)), num_nodes=node_count)
    graph = dgl.add_self_loop(graph)
    return (float(timestamp), graph, torch.tensor(features, dtype=torch.float32))


def write_config(service_count):
    config_text = f"""dataset: ob
path:
    case_path: data/ob/cases/cases.csv
    ad_case_path: data/ob/cases/ad_cases.pkl
    hash_dir: data/ob/hash_info/
    sample_dir: data/ob/samples/

feat_dim:
    metric: 19
    trace: 6
    log: 768

train_samples_num: whole

model_param:
    instance_dim: {service_count}
    num_heads: 1
    tf_layers: 1

    channel_dim: 793
    gnn_hidden_dim: 64
    gnn_out_dim: 32
    noise_rate: 0.3
    gnn_layers: 2

    gru_hidden_dim: 32
    gru_layers: 1

    epochs: 1000
    batch_size: 4
    learning_rate: 0.01

downstream_param:
    AD:
        split_ratio: 0.6
        method: 'num'
        t_value: 3
        q: 0.1
        level: 0.95
        delay: 600
        impact_window: 300
        verbose: True
    FT:
        split_ratio: 0.6
        method: 'num'
        t_value: 3
        before: 59
        after: 300
        max_clusters: 25
        verbose: True
    RCL:
        split_ratio: 0.6
        method: 'num'
        t_value: 3
        before: 59
        after: 300
        verbose: True
"""
    with open(ART_CONFIG_PATH, "w") as f:
        f.write(config_text)


def main():
    date_dirs = sorted(
        name for name in os.listdir(SOURCE_ROOT)
        if os.path.isdir(os.path.join(SOURCE_ROOT, name))
    )
    cases = build_cases(date_dirs)
    services = discover_services(date_dirs, cases)
    node_hash = {service: index for index, service in enumerate(services)}

    case_dir = os.path.join(ART_DATA_DIR, "cases")
    hash_dir = os.path.join(ART_DATA_DIR, "hash_info")
    sample_dir = os.path.join(ART_DATA_DIR, "samples")
    os.makedirs(case_dir, exist_ok=True)
    os.makedirs(hash_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    cases.to_csv(os.path.join(case_dir, "cases.csv"), index=False)
    dump_pkl(os.path.join(case_dir, "ad_cases.pkl"), sorted(cases["timestamp"].tolist()))

    type_names = sorted(set(ANOMALY_DICT.values()))
    type_dict = {index: name for index, name in enumerate(type_names)}
    type_reverse = {name: index for index, name in type_dict.items()}
    type_hash = {anomaly: type_reverse[level] for anomaly, level in ANOMALY_DICT.items()}
    dump_pkl(os.path.join(hash_dir, "channel_dict.pkl"), KPI_LIST)
    dump_pkl(os.path.join(hash_dir, "node_hash.pkl"), node_hash)
    dump_pkl(os.path.join(hash_dir, "type_dict.pkl"), type_dict)
    dump_pkl(os.path.join(hash_dir, "type_hash.pkl"), type_hash)

    metric_features, timestamps_by_date = build_metric_features(date_dirs, services)
    trace_features, edge_sets = build_trace_features_and_edges(date_dirs, services, timestamps_by_date)
    all_timestamps = sorted({timestamp for values in timestamps_by_date.values() for timestamp in values})

    node_count = len(services)
    log_zeros = np.zeros((node_count, 768), dtype=np.float32)
    samples = []
    for timestamp in tqdm(all_timestamps, desc="samples"):
        features = np.concatenate(
            [
                metric_features[timestamp],
                trace_features[timestamp],
                log_zeros,
            ],
            axis=1,
        )
        samples.append(build_sample(timestamp, node_count, features, edge_sets[timestamp]))

    split_index = int(len(cases) * 0.6)
    split_timestamp = cases.iloc[split_index]["timestamp"] if split_index < len(cases) else cases.iloc[-1]["timestamp"]
    train_samples = [sample for sample in samples if sample[0] < split_timestamp]
    test_samples = [sample for sample in samples if sample[0] >= split_timestamp]
    if len(train_samples) < 6 or len(test_samples) < 6:
        raise RuntimeError("Not enough consecutive train/test samples for ART windows")

    dump_pkl(os.path.join(sample_dir, "samples.pkl"), samples)
    dump_pkl(os.path.join(sample_dir, "train_samples.pkl"), train_samples)
    dump_pkl(os.path.join(sample_dir, "test_samples.pkl"), test_samples)
    write_config(node_count)

    print(f"services: {len(services)}")
    print(f"cases: {len(cases)}")
    print(f"samples: {len(samples)} train={len(train_samples)} test={len(test_samples)}")
    print(f"config: {ART_CONFIG_PATH}")


if __name__ == "__main__":
    main()
