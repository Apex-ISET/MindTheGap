"""Reconstructed adapter for the common-format study data, not the archived runners."""
import re
from collections import Counter, defaultdict
from pathlib import Path

from drain3.template_miner import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

from preprocessing.common_windows import align_logs, metric_alarms, service, window
from preprocessing.data_integrate import Event, Span, Trace, generate_event_graph
from RQ2.run_onlineboutique_rq2 import rank_candidates, service_rank


class Replay:
    """One template vocabulary per dataset, scenario and modality configuration."""

    def __init__(self, dataset, modality):
        self.dataset = dataset
        self.modality = modality
        cfg = TemplateMinerConfig()
        namespace = "hipster" if dataset in ("OB", "AIOps22") else "ts"
        cfg.load(str(Path(__file__).resolve().parents[1] / "log_template" / f"drain3_{namespace}.ini"))
        cfg.profiling_enabled = False
        self.miner = TemplateMiner(config=cfg)
        self.ids = {}
        self.templates = {}
        self.series = set()
        self.spans = self.traces = 0
        self.log_clusters = set()

    def event(self, kind, text, pod, timestamp):
        if kind == "L":
            # Do not fragment log templates by request identifiers.
            text = re.sub(r"\b[0-9a-fA-F]{15,32}\b", "<ID>", text)
            cluster = self.miner.add_log_message(text)["cluster_id"]
            self.log_clusters.add(cluster)
            key = (kind, cluster)
        else:
            key = (kind, text)
        if key not in self.ids:
            number = len(self.ids) + 1
            self.ids[key] = number
            self.templates[number] = text if kind != "L" else f"log-{cluster}"
        return Event(self.ids[key], pod, self.dataset, int(timestamp * 1e9))

    def build(self, folder, stamp, counts, normal=False):
        original = normal and self.dataset in ("OB", "TT")
        rows, logs, metrics = window(folder, stamp, self.dataset, self.modality, counts, original)
        if not rows:
            raise ValueError(f"No trace input for {self.dataset} {stamp}")
        matched = align_logs(rows, logs, self.dataset)
        alarms = metric_alarms(metrics, rows, self.dataset) if metrics else []
        by_pod = {a["pod"]: a["alarm"][0]["metric_type"] for a in alarms}
        self.series.update((m["cmdb_id"], m["kpi"]) for m in metrics)
        traces = defaultdict(list)
        for row in rows:
            if not row["trace_id"] or not row["span_id"]:
                raise ValueError(f"Missing trace or span ID at {stamp}")
            traces[row["trace_id"]].append(row)
        self.traces += len(traces)
        self.spans += len(rows)
        support = Counter()
        depths = {}
        for tid, group in traces.items():
            trace = Trace(tid)
            for row in group:
                pod = row["pod"]
                span = Span(row["span_id"], row["parent_id"], pod)
                operation = row["message"]
                if self.dataset == "GAIA":
                    operation = operation.rsplit(".", 1)[-1]
                # Keep pods distinct until ranking when the dataset has pod-level labels.
                name = f"{pod if self.dataset == 'AIOps22' else service(pod, self.dataset)} {operation}"
                start, end = row["start"], row["end"]
                span.append_event(self.event("T", name + " start", pod, start))
                for ts, text in matched.get((tid, span.spanid), []):
                    span.append_event(self.event("L", text, pod, ts))
                    end = max(end, ts)
                if pod in by_pod:
                    alarm = self.event("M", by_pod[pod], pod, start)
                    alarm.timestamp += 1
                    span.append_event(alarm)
                span.append_event(self.event("T", name + " end", pod, end))
                span.sort_events()
                trace.append_spans(span)
            trace.sort_spans()
            graph = generate_event_graph(trace, self.miner)
            graph.get_support()
            support.update(graph.support_dict)
            if normal:
                self.index_depths(graph, depths)
        patterns = dict(support.most_common())
        evidence = {"n_spans": len(rows), "n_logs": len(logs), "n_metrics": len(metrics),
                    "n_linked_logs": sum(map(len, matched.values())), "n_alarms": len(alarms)}
        return patterns, depths, alarms, evidence

    def index_depths(self, graph, depths):
        """Index the first predecessor per template, guarding repeated-template cycles."""
        parents = {}
        for source, targets in graph.adjacency_list.items():
            depths.setdefault(source.event, (0, source.pod))
            for target in targets:
                parents.setdefault(target.event, (source.event, target.pod))
        for event in parents:
            seen = set()
            node, depth = event, 0
            pod = parents[event][1]
            while node in parents and node not in seen:
                seen.add(node)
                node, child_pod = parents[node]
                if depth == 0:
                    pod = child_pod
                if self.templates[node].endswith(" start"):
                    depth += 1
            if event not in depths or depth > depths[event][0]:
                depths[event] = (depth, pod)

    def rank(self, reference, observed, target, target_level):
        patterns, depths, _, _ = reference
        fault_patterns, _, alarms, _ = observed
        results = rank_candidates(patterns, fault_patterns, [], alarms, self.modality,
                                  self.templates, depths)
        if target_level == "service":
            results = [dict(r, pod=service(r["pod"], self.dataset)) for r in results]
        elif target_level != "pod":
            raise ValueError(f"Unknown localization level {target_level}")
        return service_rank(results, target), results

    def evidence(self, candidates, reference, observed):
        """Export ranked evidence, including ties and metric-only fallback rows."""
        rows = []
        rank, previous = 0, None
        for candidate in candidates:
            group = (candidate["score"], candidate["deepth"])
            if group != previous:
                rank += 1
                previous = group
            pair = candidate["events"]
            row = {"rank": rank, "candidate": candidate["pod"], "score": candidate["score"],
                   "depth": candidate["deepth"], "alarm": candidate.get("resource")}
            if pair:
                source, target = map(int, pair.split("_"))
                row.update(pair=pair, source=self.templates[source], target=self.templates[target],
                           normal_support=reference[0][pair], fault_support=observed[0].get(pair, 0))
            rows.append(row)
        return rows
