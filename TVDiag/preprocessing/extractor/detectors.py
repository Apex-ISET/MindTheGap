"""Adapted from TVDiag extractor/{preprocess,extractor/*_event_extractor}.py."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.ensemble import IsolationForest

from windows import trace_windows, windows


def metric_groups(root, labels, offset, before, dataset):
    for key, frame in windows(root, labels, offset, "metric", before):
        if dataset in ("tt", "ob"):
            frame = frame[frame["kpi_name"].str.startswith("pod_")].copy()
        frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
        for pair, group in frame.dropna(subset=["value"]).groupby(["cmdb_id", "kpi_name"]):
            yield key, pair, group


def metric_events(root, labels, offset, dataset, observed):
    train = [r for r in labels if r["data_type"] == "train"]
    stats = {}
    # Merge sample variance across chunks without retaining every normal sample.
    for _, pair, group in metric_groups(root, train, offset, True, dataset):
        x = group["value"].to_numpy(dtype=float)
        n, mean, ss = stats.get(pair, (0, 0., 0.))
        total = n + x.size
        delta = x.mean() - mean
        stats[pair] = (total, mean + delta * x.size / total,
                       ss + x.var() * x.size + delta ** 2 * n * x.size / total)
    first = defaultdict(dict)
    for key, pair, group in metric_groups(root, labels, offset, False, dataset):
        node, kpi = pair
        host = "pod" if dataset in ("ob", "tt") else "unknown"
        if dataset == "gaia" and "." in node:
            host, node = node.rsplit(".", 1)
        observed[key].add(node)
        n, mean, ss = stats.get(pair, (0, 0., 0.))
        if n < 2:
            continue
        values = group["value"].to_numpy(dtype=float)
        hits = np.flatnonzero(np.abs(values - mean) > 3 * np.sqrt(ss / (n - 1)))
        if hits.size:
            i = hits[0]
            event = [node, host, kpi, "up" if values[i] > mean else "down"]
            t = group["timestamp"].iloc[i]
            if pair not in first[key] or t < first[key][pair][0]:
                first[key][pair] = (t, event)
    return {k: [e for _, e in sorted(v.values())] for k, v in first.items()}


def log_events(root, labels, offset, observed):
    config = TemplateMinerConfig()
    config.load(str(Path(__file__).with_name("drain3.ini")))
    miner = TemplateMiner(config=config)
    train = [r for r in labels if r["data_type"] == "train"]
    for _, frame in windows(root, train, offset, "log"):
        for text in frame["message"]:
            if text.strip():
                miner.add_log_message(text.rstrip())
    clusters = sorted(miner.drain.clusters, key=lambda c: c.size)
    selected = {c.cluster_id for i, c in enumerate(clusters) if i < len(clusters) // 2
                or any(w in c.get_template().lower() for w in ("error", "fail", "exception"))}

    # The trained miner is fixed. Reuse matches across overlapping case windows.
    @lru_cache(maxsize=100000)
    def match_id(message):
        match = miner.match(message)
        return match.cluster_id if match is not None else None

    found = defaultdict(set)
    for key, frame in windows(root, labels, offset, "log"):
        for service, text in frame[["service", "message"]].drop_duplicates().itertuples(index=False, name=None):
            if not service or not text.strip():
                continue
            observed[key].add(service)
            event_id = match_id(text.rstrip())
            if event_id in selected:
                found[key].add((event_id, service))
    return {k: [[svc, str(i)] for i, svc in sorted(v)] for k, v in found.items()}


def calls(frame):
    """Join spans within a trace only. Ambiguous parents cannot define a unique edge."""
    valid = frame[(frame.trace_id != "") & (frame.service_name != "")]
    parents = valid.loc[valid.span_id != "", ["trace_id", "span_id", "service_name"]]
    parents = parents.drop_duplicates().drop_duplicates(["trace_id", "span_id"], keep=False)
    parents = parents.rename(columns={"span_id": "parent_id", "service_name": "parent_name"})
    joined = valid.merge(parents, on=["trace_id", "parent_id"], how="inner", validate="many_to_one")
    joined["operation"] = joined.url.str.split("?").str[0]
    joined["duration"] = joined.ed_time - joined.st_time
    joined["code"] = pd.to_numeric(joined.status_code, errors="coerce")
    return joined.groupby(["parent_name", "service_name", "operation"])


def features(frame, seconds, codes):
    # The extractor uses inclusive window ends and stops before the last start.
    time = frame.st_time.to_numpy()
    duration = frame.duration.to_numpy()
    status = frame.code.to_numpy()
    for begin in np.arange(time.min(), time.max(), seconds):
        selected = (time >= begin) & (time <= begin + seconds)
        if selected.any():
            yield begin, [duration[selected].mean()] + [int((status[selected] == c).sum()) for c in codes]


def trace_events(root, labels, offset, dataset, observed, edges):
    codes = (400, 500) if dataset == "gaia" else (1, 2, 4, 9, 13, 14)
    names = ["PD"] + [str(c) for c in codes]
    normal = defaultdict(list)
    train = [r for r in labels if r["data_type"] == "train"]
    for _, frame in trace_windows(root, train, offset, True):
        for pair, group in calls(frame):
            normal[pair].extend(row for _, row in features(group, 300, codes))
    models = {}
    for pair, rows in normal.items():
        # No split is possible in an isolation tree on a constant feature.
        models[pair] = {i: IsolationForest(random_state=0, n_estimators=5).fit(col[:, None])
                        for i, col in enumerate(np.asarray(rows).T) if np.ptp(col) > 0}
    result = {}
    for key, frame in trace_windows(root, labels, offset, False):
        observed[key].update(set(frame.service_name) - {""})
        events = []
        for pair, group in calls(frame):
            parent, child, op = pair
            edges[key].add((child, parent))
            if not models.get(pair):
                continue
            samples = list(features(group, 30, codes))
            if not samples:
                continue
            times, rows = zip(*samples)
            x = np.asarray(rows)
            for i, clf in models[pair].items():
                hits = np.flatnonzero(clf.predict(x[:, i:i+1]) == -1)
                if hits.size:
                    event = [parent, child] + ([op] if op else []) + [names[i]]
                    events.append((times[hits[0]], event))
        result[key] = [e for _, e in sorted(events)]
    return result
