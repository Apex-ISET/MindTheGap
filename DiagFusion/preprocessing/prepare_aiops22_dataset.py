from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import metric_trace_log_parse


DATASET_ROOT = Path(__file__).resolve().parents[2] / "datasets/processed/NewDataset/aiops"
TRAIN_DAYS = {"2022-05-01", "2022-05-03", "2022-05-05", "2022-05-07"}
TEST_DAYS = {"2022-05-09"}
SERVICES = [
    "adservice",
    "adservice2",
    "cartservice",
    "cartservice2",
    "checkoutservice",
    "checkoutservice2",
    "currencyservice",
    "emailservice",
    "frontend",
    "paymentservice",
    "productcatalogservice",
    "productcatalogservice2",
    "recommendationservice",
    "recommendationservice2",
    "shippingservice",
    "shippingservice2",
]
NODE_ORDER = [
    "adservice", "adservice-0", "adservice-1", "adservice-2", "adservice2", "adservice2-0",
    "cartservice", "cartservice-0", "cartservice-1", "cartservice-2", "cartservice2", "cartservice2-0",
    "checkoutservice", "checkoutservice-0", "checkoutservice-1", "checkoutservice-2", "checkoutservice2", "checkoutservice2-0",
    "currencyservice", "currencyservice-0", "currencyservice-1", "currencyservice-2", "currencyservice2-0",
    "emailservice", "emailservice-0", "emailservice-1", "emailservice-2", "emailservice2-0",
    "frontend", "frontend-0", "frontend-1", "frontend-2", "frontend2-0",
    "paymentservice", "paymentservice-0", "paymentservice-1", "paymentservice-2", "paymentservice2-0",
    "productcatalogservice", "productcatalogservice-0", "productcatalogservice-1", "productcatalogservice-2",
    "productcatalogservice2", "productcatalogservice2-0",
    "recommendationservice", "recommendationservice-0", "recommendationservice-1", "recommendationservice-2",
    "recommendationservice2", "recommendationservice2-0",
    "redis-cart-0", "redis-cart2-0",
    "shippingservice", "shippingservice-0", "shippingservice-1", "shippingservice-2", "shippingservice2", "shippingservice2-0",
]
BASE_SERVICE_GRAPH = {
    "frontend": [
        "adservice",
        "cartservice",
        "checkoutservice",
        "currencyservice",
        "productcatalogservice",
        "recommendationservice",
        "shippingservice",
    ],
    "checkoutservice": [
        "cartservice",
        "currencyservice",
        "emailservice",
        "paymentservice",
        "productcatalogservice",
        "shippingservice",
    ],
    "recommendationservice": ["productcatalogservice"],
}
LOG_MESSAGE_PATTERNS = [
    (re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE), "<HEX>"),
    (re.compile(r"\b\d+\.\d+\.\d+\.\d+\b"), "<IP>"),
    (re.compile(r"\b\d+\b"), "<NUM>"),
]


def parse_datetime_to_ms(value: str) -> int:
    dt = datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S.%f")
    return int(dt.timestamp() * 1000)


def numeric_ts_to_ms(value: float) -> int:
    ts = float(value)
    if math.isnan(ts):
        return 0
    if ts < 1e12:
        return int(round(ts * 1000))
    return int(round(ts))


def normalize_log_message(message: str) -> str:
    normalized = str(message)
    for pattern, token in LOG_MESSAGE_PATTERNS:
        normalized = pattern.sub(token, normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def build_event_id(log_name: str, message: str) -> str:
    payload = f"{log_name}|{normalize_log_message(message)}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:8]


def infer_service_from_node(node: str) -> str | None:
    if node in SERVICES:
        return node
    if node.startswith("redis-cart2"):
        return "cartservice2"
    if node.startswith("redis-cart"):
        return "cartservice"
    if "-" in node:
        prefix = node.rsplit("-", 1)[0]
        if prefix in SERVICES:
            return prefix
        if prefix.endswith("2") and prefix[:-1] in SERVICES and prefix not in SERVICES:
            return prefix[:-1]
    return None


def candidate_log_nodes(service_to_instances: dict[str, list[str]], service: str, instance: str, level: str) -> set[str]:
    if level == "service":
        return {name for name in service_to_instances.get(service, []) if name != service}
    return {instance}


def candidate_metric_nodes(service_to_instances: dict[str, list[str]], service: str, instance: str, level: str) -> set[str]:
    if level == "service":
        return set(service_to_instances.get(service, []))
    return {service, instance}


def build_run_table() -> pd.DataFrame:
    frames = []
    for day in sorted(TRAIN_DAYS | TEST_DAYS):
        groundtruth_path = DATASET_ROOT / day / "groundtruth.csv"
        frame = pd.read_csv(groundtruth_path)
        frame["datetime"] = frame["date"]
        frame["message"] = ""
        frame["data_type"] = "test" if day in TEST_DAYS else "train"
        frames.append(frame[["datetime", "service", "instance", "message", "level", "anomaly_type", "st_time", "ed_time", "duration", "data_type"]])
    run_table = pd.concat(frames, ignore_index=True)
    run_table.index = np.arange(len(run_table))
    return run_table


def build_service_to_instances(run_table: pd.DataFrame) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for service, group in run_table.groupby("service"):
        values = sorted(set(group["instance"].astype(str)))
        ordered = [service] if service in values else []
        ordered.extend([value for value in values if value != service])
        mapping[str(service)] = ordered
    return mapping


def build_topology() -> tuple[list[int], list[int]]:
    node_to_idx = {node: idx for idx, node in enumerate(NODE_ORDER)}
    service_variants: dict[str, list[str]] = defaultdict(list)
    for service in SERVICES:
        base = service[:-1] if service.endswith("2") and service[:-1] in SERVICES and service[:-1] not in {"adservice", "cartservice", "checkoutservice", "productcatalogservice", "recommendationservice", "shippingservice"} else service
        if service.endswith("2") and service[:-1] in {"adservice", "cartservice", "checkoutservice", "productcatalogservice", "recommendationservice", "shippingservice"}:
            base = service[:-1]
        service_variants[base].append(service)

    edges: set[tuple[int, int]] = set()
    for node in NODE_ORDER:
        service = infer_service_from_node(node)
        if service and service in node_to_idx and node != service:
            source = node_to_idx[service]
            target = node_to_idx[node]
            edges.add((source, target))
            edges.add((target, source))

    for source_base, target_bases in BASE_SERVICE_GRAPH.items():
        source_services = service_variants.get(source_base, [source_base])
        for source_service in source_services:
            if source_service not in node_to_idx:
                continue
            for target_base in target_bases:
                target_services = service_variants.get(target_base, [target_base])
                for target_service in target_services:
                    if target_service not in node_to_idx:
                        continue
                    s_idx = node_to_idx[source_service]
                    t_idx = node_to_idx[target_service]
                    edges.add((s_idx, t_idx))
                    edges.add((t_idx, s_idx))

    ordered_edges = sorted(edges)
    return [edge[0] for edge in ordered_edges], [edge[1] for edge in ordered_edges]


def sample_case_logs(events: list[list[object]], max_events: int = 20) -> list[list[object]]:
    if len(events) <= max_events:
        return sorted(events, key=lambda item: item[0])
    frame = pd.DataFrame(events, columns=["timestamp", "service", "event_id"])
    selected = []
    for _, group in frame.groupby("event_id", sort=False):
        selected.append(group.sort_values("timestamp").iloc[0])
    selected_frame = pd.DataFrame(selected).drop_duplicates()
    if len(selected_frame) >= max_events:
        return selected_frame.sort_values("timestamp").head(max_events).values.tolist()
    remaining = frame.drop(index=selected_frame.index, errors="ignore")
    needed = max_events - len(selected_frame)
    if needed > 0 and not remaining.empty:
        extra = remaining.sort_values("timestamp").head(needed)
        selected_frame = pd.concat([selected_frame, extra], ignore_index=True)
    return selected_frame.sort_values("timestamp").head(max_events).values.tolist()


def prepare_aiops22_dataset(project_root: Path, config: dict, dataset_root: Path = DATASET_ROOT) -> dict[str, Path]:
    label_dir = project_root / config["base_path"] / config["demo_path"] / config["label"]
    anomalies_dir = label_dir / "anomalies"
    parse_dir = label_dir / "parse"
    graph_dir = label_dir / "graph"
    for directory in [label_dir, anomalies_dir, parse_dir, graph_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    run_table = build_run_table()
    run_table_path = label_dir / config["he_dgl"]["run_table"]
    run_table.to_csv(run_table_path)

    service_to_instances = build_service_to_instances(run_table)
    service_to_instances_path = graph_dir / "service_to_instances.json"
    service_to_instances_path.write_text(json.dumps(service_to_instances, ensure_ascii=False, indent=2), encoding="utf-8")

    topology_path = graph_dir / "topology_source.pkl"
    with topology_path.open("wb") as handle:
        pickle.dump(build_topology(), handle)

    cases_by_day: dict[str, list[dict[str, object]]] = defaultdict(list)
    for case_index, row in run_table.iterrows():
        cases_by_day[row["datetime"]].append(
            {
                "case_index": str(case_index),
                "service": str(row["service"]),
                "instance": str(row["instance"]),
                "level": str(row["level"]),
                "start_ms": parse_datetime_to_ms(row["st_time"]),
                "end_ms": parse_datetime_to_ms(row["ed_time"]),
                "metric_nodes": candidate_metric_nodes(service_to_instances, str(row["service"]), str(row["instance"]), str(row["level"])),
                "log_nodes": candidate_log_nodes(service_to_instances, str(row["service"]), str(row["instance"]), str(row["level"])),
            }
        )

    metric_results: dict[str, list[list[object]]] = {str(case_index): [] for case_index in run_table.index}
    trace_results: dict[str, list[list[object]]] = {str(case_index): [] for case_index in run_table.index}
    log_results: dict[str, list[list[object]]] = {str(case_index): [] for case_index in run_table.index}

    for day, cases in cases_by_day.items():
        day_root = dataset_root / day

        union_metric_nodes = set().union(*(case["metric_nodes"] for case in cases))
        for metric_file in sorted((day_root / "metric").glob("*.csv")):
            metric_df = pd.read_csv(metric_file, usecols=["timestamp", "cmdb_id", "kpi_name", "value"])
            metric_df = metric_df[metric_df["cmdb_id"].astype(str).isin(union_metric_nodes)].copy()
            if metric_df.empty:
                continue
            metric_df["cmdb_id"] = metric_df["cmdb_id"].astype(str)
            metric_df["kpi_name"] = metric_df["kpi_name"].astype(str)
            metric_df["ts_ms"] = metric_df["timestamp"].map(numeric_ts_to_ms)
            metric_df["value"] = pd.to_numeric(metric_df["value"], errors="coerce")
            metric_df = metric_df.dropna(subset=["value"])
            for case in cases:
                case_df = metric_df[metric_df["cmdb_id"].isin(case["metric_nodes"])]
                if case_df.empty:
                    continue
                for (cmdb_id, kpi_name), group in case_df.groupby(["cmdb_id", "kpi_name"], sort=False):
                    baseline = group[(group["ts_ms"] >= case["start_ms"] - 30 * 60 * 1000) & (group["ts_ms"] < case["start_ms"])]
                    fault = group[(group["ts_ms"] >= case["start_ms"]) & (group["ts_ms"] <= case["end_ms"])]
                    if fault.empty:
                        continue
                    baseline_mean = float(baseline["value"].mean()) if not baseline.empty else 0.0
                    fault_mean = float(fault["value"].mean())
                    baseline_std = float(baseline["value"].std()) if len(baseline) > 1 else 0.0
                    delta = fault_mean - baseline_mean
                    threshold = max(abs(baseline_mean) * 0.05, baseline_std, 1e-9)
                    if baseline.empty or abs(delta) >= threshold:
                        metric_results[case["case_index"]].append(
                            [int(fault["ts_ms"].iloc[0]), cmdb_id, kpi_name, float(delta)]
                        )

        log_chunks = []
        log_union_nodes = set().union(*(case["log_nodes"] for case in cases))
        if log_union_nodes:
            for chunk in pd.read_csv(day_root / "log" / "log.csv", usecols=["timestamp", "service", "log_name", "message"], chunksize=200000):
                chunk["service"] = chunk["service"].astype(str)
                chunk = chunk[chunk["service"].isin(log_union_nodes)].copy()
                if chunk.empty:
                    continue
                chunk["ts_ms"] = chunk["timestamp"].map(numeric_ts_to_ms)
                if not chunk.empty:
                    log_chunks.append(chunk)
            if log_chunks:
                day_logs = pd.concat(log_chunks, ignore_index=True)
                for case in cases:
                    case_logs = day_logs[
                        day_logs["service"].isin(case["log_nodes"])
                        & (day_logs["ts_ms"] >= case["start_ms"])
                        & (day_logs["ts_ms"] <= case["end_ms"])
                    ]
                    if case_logs.empty:
                        continue
                    events = [
                        [int(row.ts_ms), str(row.service), build_event_id(str(row.log_name), str(row.message))]
                        for row in case_logs.itertuples(index=False)
                    ]
                    log_results[case["case_index"]] = sample_case_logs(events)

        filtered_trace_chunks = []
        for chunk in pd.read_csv(
            day_root / "trace" / "trace.csv",
            usecols=["timestamp", "service_name", "trace_id", "span_id", "parent_id", "st_time", "ed_time", "status_code"],
            chunksize=250000,
        ):
            chunk["service_name"] = chunk["service_name"].astype(str)
            chunk["ts_ms"] = chunk["timestamp"].map(numeric_ts_to_ms)
            mask = pd.Series(False, index=chunk.index)
            for case in cases:
                mask = mask | ((chunk["ts_ms"] >= case["start_ms"]) & (chunk["ts_ms"] <= case["end_ms"]))
            filtered = chunk[mask].copy()
            if not filtered.empty:
                filtered_trace_chunks.append(filtered)
        if filtered_trace_chunks:
            day_trace = pd.concat(filtered_trace_chunks, ignore_index=True)
            parents = day_trace[["trace_id", "span_id", "service_name"]].rename(
                columns={"span_id": "parent_id", "service_name": "parent_service_name"}
            )
            merged = day_trace.merge(parents, on=["trace_id", "parent_id"], how="inner")
            merged["duration_ms"] = merged["ed_time"].map(numeric_ts_to_ms) - merged["st_time"].map(numeric_ts_to_ms)
            merged = merged[merged["parent_service_name"] != merged["service_name"]]
            for case in cases:
                case_trace = merged[
                    (merged["ts_ms"] >= case["start_ms"])
                    & (merged["ts_ms"] <= case["end_ms"])
                ]
                if case_trace.empty:
                    continue
                grouped = (
                    case_trace.groupby(["parent_service_name", "service_name"], as_index=False)
                    .agg(ts_ms=("ts_ms", "min"), duration_ms=("duration_ms", "mean"))
                )
                trace_results[case["case_index"]] = [
                    [int(row.ts_ms), str(row.parent_service_name), str(row.service_name), float(row.duration_ms)]
                    for row in grouped.itertuples(index=False)
                    if str(row.parent_service_name) in NODE_ORDER and str(row.service_name) in NODE_ORDER
                ]

    metric_path = label_dir / config["parse"]["metric_path"]
    metric_path.write_text(json.dumps(metric_results, ensure_ascii=False), encoding="utf-8")
    trace_path = label_dir / config["parse"]["trace_path"]
    trace_path.write_text(json.dumps(trace_results, ensure_ascii=False), encoding="utf-8")
    log_path = label_dir / config["parse"]["log_path"]
    np.save(log_path, np.array([log_results[str(index)] for index in run_table.index], dtype=object))

    metric_trace_log_parse.run_parse(
        {
            "metric_path": str(metric_path),
            "trace_path": str(trace_path),
            "log_path": str(log_path),
            "save_path": str(label_dir / config["parse"]["save_path"]),
            "nodes": config["parse"]["nodes"],
        },
        run_table,
    )

    return {
        "run_table": run_table_path,
        "metric_path": metric_path,
        "trace_path": trace_path,
        "log_path": log_path,
        "parse_path": label_dir / config["parse"]["save_path"],
        "service_to_instances_path": service_to_instances_path,
        "topology_source_path": topology_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AIOps22 intermediate files for DiagFusion.")
    parser.add_argument("--config", default="aiops22_config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1] / "runs/AIOps22/TML"
    config_path = Path(__file__).resolve().parents[1] / "configs" / args.config
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    outputs = prepare_aiops22_dataset(project_root, config)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
