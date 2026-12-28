"""Coordinate metric, log, trace and deployment extraction from daily telemetry."""
import json
import re
import sys
from collections import defaultdict
from itertools import product

from detectors import log_events, metric_events, trace_events

POD = re.compile(r"^(.+)-[a-z0-9]{8,10}-[a-z0-9]{5}$")


def deployment(dataset, observed, calls, logs, traces):
    # Only telemetry can introduce nodes. Labels are reserved for validation.
    pods = defaultdict(list)
    if dataset in ("tt", "ob"):
        for node in sorted(observed):
            match = POD.fullmatch(node)
            if match:
                pods[match.group(1)].append(node)

    def expand(name):
        return pods.get(name, [name])

    nodes = sorted({node for name in observed for node in expand(name)})
    idx = {n: i for i, n in enumerate(nodes)}
    edges = sorted({(idx[c], idx[p]) for child, parent in calls
                    for c, p in product(expand(child), expand(parent))})
    log_events = [[node, event] for service, event in logs for node in expand(service)]
    trace_events = [[a, b, *event] for src, dst, *event in traces
                    for a, b in product(expand(src), expand(dst))]
    return nodes, edges, log_events, trace_events


def extract(root, dataset, labels, offset, out):
    observed, calls = defaultdict(set), defaultdict(set)
    print(f"{dataset}: extracting metrics for {len(labels)} cases", file=sys.stderr)
    metrics = metric_events(root, labels, offset, dataset, observed)
    print(f"{dataset}: fitting Drain3 and matching logs", file=sys.stderr)
    logs = log_events(root, labels, offset, observed)
    print(f"{dataset}: extracting calls and building graphs", file=sys.stderr)
    traces = trace_events(root, labels, offset, dataset, observed, calls)
    result = {name: {} for name in ("metrics", "logs", "traces", "nodes", "edges")}
    for row in labels:
        k = row["index"]
        nodes, edges, le, te = deployment(dataset, observed[k], calls[k],
                                           logs.get(k, []), traces.get(k, []))
        if not nodes:
            raise ValueError(f"No telemetry for case {k}. Check timestamps and UTC offset.")
        result["nodes"][k], result["edges"][k] = nodes, edges
        result["metrics"][k], result["logs"][k], result["traces"][k] = metrics.get(k, []), le, te
    for name, cases in result.items():
        with (out / (name + ".json")).open("w", encoding="utf8") as f:
            json.dump(cases, f, ensure_ascii=False, allow_nan=False)
