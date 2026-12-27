"""Read prepared common CSV windows and the original TT/OB normal windows."""
import csv
import json
import math
import re
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np

from preprocessing.alarm import generate_alarm

ROOT = Path(__file__).resolve().parents[1]
TRACE = re.compile(r"\bTraceID\s*[:=]\s*([a-zA-Z0-9_-]+)", re.I)
SPAN = re.compile(r"\bSpanID\s*[:=]\s*([a-zA-Z0-9_-]+)", re.I)
# process_trace.py in dataset_preprocessing/aiops22 shortened these ten IDs.
# All five raw days use exactly the suffixes -0/-1/-2/2-0 for these services.
AIOPS22_SHORTENED = {
    "adservice", "cartservice", "checkoutservice", "currencyservice", "emailservice",
    "frontend", "paymentservice", "productcatalogservice", "recommendationservice",
    "shippingservice",
}


def entity(name, dataset):
    """Retain instance IDs for matching GAIA logs and AIOps22 pod annotations."""
    if dataset in ("TT", "OB"):
        return re.sub(r"-[a-z0-9]{8,10}-[a-z0-9]{5}$", "", name)
    if dataset == "GAIA":
        return name.rsplit(".", 1)[-1]
    return name


def service(name, dataset):
    if dataset == "GAIA":
        return re.sub(r"\d+$", "", name)
    if dataset == "AIOps22":
        if name.endswith("2-0") and name[:-3] in AIOPS22_SHORTENED:
            return name[:-3]
        return re.sub(r"-\d+$", "", name)
    return entity(name, dataset)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def reference_rows(day, key, kind):
    """The common TT/OB export omits some original fault-free windows."""
    minute = key[11:].replace(":", "_")
    if kind == "metric":
        for path in sorted((day / kind).glob("*_metric.csv")):
            for row in records(path):
                if row["Time"].startswith(key.replace("T", " ")):
                    for field, kpi in (("CpuUsageRate(%)", "pod_cpu_usage_rate_percent"),
                                       ("MemoryUsageRate(%)", "pod_memory_usage_rate_percent")):
                        yield {"cmdb_id": row["PodName"], "value": row[field], "kpi": kpi}
        return
    for row in records(day / kind / f"{minute}_{kind}.csv"):
        if kind == "trace":
            yield {"service_name": row["PodName"], "trace_id": row["TraceID"],
                   "span_id": row["SpanID"], "parent_id": row["ParentID"],
                   "st_time": int(row["StartTimeUnixNano"]) / 1e9,
                   "ed_time": int(row["EndTimeUnixNano"]) / 1e9,
                   "message": row["OperationName"]}
        else:
            text = row["Log"]
            for field in ("log", "message"):
                try:
                    text = json.loads(text)[field]
                except (ValueError, KeyError, TypeError):
                    break
            yield {"timestamp": int(row["TimeUnixNano"]) / 1e9, "service": row["PodName"],
                   "message": str(text), "trace_id": row["TraceID"], "span_id": row["SpanID"]}


def window(folder, key, dataset, modality, counts, original=False):
    def read(kind):
        if original:
            return list(reference_rows(ROOT / "construct_data" / key[:10], key, kind))
        path = folder / key.replace(":", "-") / f"{kind}.csv"
        rows = list(records(path)) if counts[kind] else []
        if len(rows) != counts[kind]:
            raise ValueError(f"Row count mismatch in {path}")
        return rows

    traces = read("trace")
    logs = read("log") if "L" in modality else []
    metrics = read("metric") if "M" in modality else []
    for row in traces:
        row["pod"] = entity(row["service_name"], dataset)
        if dataset == "AIOps22" and row["pod"] in AIOPS22_SHORTENED:
            row["pod"] += "2-0"
        row["start"] = float(row["st_time"])
        row["end"] = float(row["ed_time"])
    return traces, logs, metrics


def align_logs(traces, logs, dataset):
    """Prefer span ID, then trace and entity. Only AIOps22 permits time-only matching."""
    matched = defaultdict(list)
    if not logs:
        return matched
    lookup = {(r["trace_id"], r["span_id"]): r["pod"] for r in traces}
    by_key = defaultdict(list)
    if dataset in ("GAIA", "AIOps22"):
        for r in traces:
            key = r["trace_id"] if dataset == "GAIA" else ""
            by_key[key, r["pod"]].append((r["end"], r["trace_id"], r["span_id"]))
        for values in by_key.values():
            values.sort()
    for row in logs:
        text = row["message"].strip()
        if not text:
            continue
        pod = entity(row["service"], dataset)
        ts = float(row["timestamp"])
        trace_id, span_id = row.get("trace_id"), row.get("span_id")
        if dataset == "GAIA":
            parts = text.split("|", 6)
            if len(parts) < 7:
                continue
            trace_id, text = parts[5].strip(), parts[6].strip()
        else:
            tid, sid = TRACE.search(text), SPAN.search(text)
            trace_id = trace_id or (tid[1] if tid else "")
            span_id = span_id or (sid[1] if sid else "")
        if trace_id and span_id:
            if lookup.get((trace_id, span_id)) != pod:
                continue
        else:
            options = by_key.get((trace_id if dataset == "GAIA" else "", pod))
            if not options:
                continue
            i = bisect_left(options, (ts,))
            nearest = min(options[max(i - 1, 0):i + 1], key=lambda item: abs(item[0] - ts))
            if dataset == "AIOps22" and (abs(nearest[0] - ts) > 1 or
                                         (trace_id and nearest[1] != trace_id)):
                continue
            trace_id, span_id = nearest[1:]
        if dataset == "TT":
            # Apply the two location patterns in log_parsing.pod_to_service after
            # extracting identifiers from the unwrapped log message.
            location = re.search(r"  (.+?#.+?) ", text) or re.search(r" (.+?#.+?) ", text)
            if location:
                text = location[1]
        matched[trace_id, span_id].append((ts, text))
    return matched


def metric_alarms(metrics, traces, dataset):
    """Convert available series to Nezha percentages and inter-service latency."""
    values = defaultdict(dict)
    for row in metrics:
        if not row["value"]:
            continue
        val = float(row["value"])
        if math.isfinite(val):
            group = values[entity(row["cmdb_id"], dataset)]
            group[row["kpi"]] = max(group.get(row["kpi"], val), val)
    spans = {(r["trace_id"], r["span_id"]): r for r in traces}
    delays = defaultdict(list)
    for row in traces:
        parent = spans.get((row["trace_id"], row["parent_id"]))
        if parent and parent["pod"] != row["pod"] and "front" not in row["pod"]:
            delays[row["pod"]].append((parent["end"] - row["end"]) * 1000)
    data = []
    for pod, v in values.items():
        if dataset == "GAIA":
            cpu = 100 * v.get("docker_cpu_total_norm_pct", 0)
            memory = 100 * v.get("docker_memory_usage_pct", 0)
        elif dataset == "AIOps22":
            # The common AIOps22 data records CPU seconds per one-minute interval.
            cpu = 100 * v.get("container_cpu_usage_seconds", 0) / 60
            limit = v.get("container_spec_memory_limit_MB", 0)
            memory = 100 * v.get("container_memory_usage_MB", 0) / limit if limit > 0 else 0
        else:
            cpu = v.get("pod_cpu_usage_rate_percent", 0)
            memory = v.get("pod_memory_usage_rate_percent", 0)
        series = [("CpuUsageRate(%)", cpu), ("MemoryUsageRate(%)", memory)]
        if len(delays[pod]) > 2:
            series.append(("NetworkP90(ms)", np.percentile(delays[pod], 90)))
        data.append({"pod": pod, "metrics": [{"metric_type": k, "metric_value": x}
                                              for k, x in series]})
    return generate_alarm(data, "hipster" if dataset in ("OB", "AIOps22") else "ts")
