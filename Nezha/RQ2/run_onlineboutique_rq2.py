#!/usr/bin/env python3
"""Run Nezha RQ2 modality experiments on OnlineBoutique.

The original Nezha implementation always constructs a trace-backed event graph.
For modality ablation, traces remain available only as the alignment backbone;
events belonging to disabled modalities are removed before pattern ranking.
This preserves Nezha's graph construction while preventing disabled telemetry
events from contributing diagnostic evidence.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import os
import random
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from drain3.memory_buffer_persistence import MemoryBufferPersistence
from drain3.template_miner import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.alarm import generate_alarm, get_metric_with_time  # noqa: E402
from preprocessing.data_integrate import (  # noqa: E402
    from_id_to_template,
    generate_event_graph,
    get_events_within_trace,
)


RQ2_COLUMNS = [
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

# Nezha requires Trace spans to construct its event graph. Consequently only
# modality combinations containing T are methodologically valid.
MODALITIES = ["TML", "TM", "TL", "T"]
SEED = 2

# Canonical OB data-cost statistics computed from
# NewDataset/ob. These are dataset-level quantities and
# therefore intentionally shared with the other RQ2 methods.
PRIMITIVE_STATS = {
    "M": {
        "size_bytes": 34_359_999,
        "n_records": 366_700,
        "metrics_active_series": 209,
    },
    "L": {
        "size_bytes": 377_658_717,
        "n_records": 2_133_180,
        "logs_template_count": 20_808,
    },
    "T": {
        "size_bytes": 674_886_006,
        "n_records": 3_615_930,
        "traces_avg_spans_per_trace": 44.677515,
    },
}

DATASET_SPECS = [
    {
        "normal_time": "2022-08-22 03:51",
        "fault_list": ROOT / "rca_data/2022-08-22/2022-08-22-fault_list.json",
    },
    {
        "normal_time": "2022-08-23 17:00",
        "fault_list": ROOT / "rca_data/2022-08-23/2022-08-23-fault_list.json",
    },
]

METRIC_TEMPLATES = {
    "CpuUsageRate(%)",
    "MemoryUsageRate(%)",
    "NetworkP90(ms)",
}


def quiet_project_loggers() -> None:
    """Keep the profiling output readable without changing Nezha logic."""
    for name in (
        "preprocessing.alarm",
        "preprocessing.data_integrate",
        "preprocessing.log_parsing",
        "src.pattern_miner",
        "src.pattern_ranker",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)


def make_template_miner(namespace: str = "hipster") -> TemplateMiner:
    config = TemplateMinerConfig()
    config.load(str(ROOT / f"log_template/drain3_{namespace}.ini"))
    config.profiling_enabled = False
    persistence = MemoryBufferPersistence()
    persistence.save_state((ROOT / f"log_template/{namespace}.bin").read_bytes())
    return TemplateMiner(persistence, config=config)


def read_faults(path: Path, max_cases: int | None = None) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [fault for hour in payload.values() for fault in hour]
    return rows if max_cases is None else rows[:max_cases]


def detection_time(inject_time: str) -> str:
    timestamp = dt.datetime.strptime(inject_time, "%Y-%m-%d %H:%M:%S")
    return (timestamp + dt.timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M")


def window_paths(timestamp: str, base_dir: Path) -> tuple[Path, Path, Path]:
    date, hour_minute = timestamp.split()
    hour, minute = hour_minute.split(":")
    root = base_dir / date
    return (
        root / "trace" / f"{hour}_{minute}_trace.csv",
        root / "traceid" / f"{hour}_{minute}_traceid.csv",
        root / "log" / f"{hour}_{minute}_log.csv",
    )


def empty_log_reader() -> pd.DataFrame:
    frame = pd.DataFrame(columns=["SpanID", "TimeUnixNano", "Log"])
    return frame.set_index("SpanID")


def template_modality(template: str) -> str:
    if template in METRIC_TEMPLATES:
        return "M"
    # Trace events are synthesized by Nezha as:
    #   "<service> <operation> start|end"
    if template.endswith(" start") or template.endswith(" end"):
        first_token = template.split(" ", 1)[0]
        if first_token in {
            "adservice",
            "cartservice",
            "checkoutservice",
            "currencyservice",
            "emailservice",
            "frontend",
            "paymentservice",
            "productcatalogservice",
            "recommendationservice",
            "shippingservice",
        }:
            return "T"
    return "L"


def filter_pattern_support(
    graphs: list[Any],
    modality: str,
    template_cache: dict[int, str],
    classifier: Any = template_modality,
) -> dict[str, int]:
    enabled = set(modality)
    result: dict[str, int] = defaultdict(int)
    modality_cache: dict[int, str] = {}

    def event_modality(event_id: int) -> str:
        if event_id not in modality_cache:
            modality_cache[event_id] = classifier(template_cache[event_id])
        return modality_cache[event_id]

    for graph in graphs:
        for pair, support in graph.support_dict.items():
            source, target = (int(value) for value in pair.split("_", 1))
            if event_modality(source) in enabled and event_modality(target) in enabled:
                result[pair] += int(support)
    return dict(sorted(result.items(), key=lambda item: item[1], reverse=True))


def load_window(
    timestamp: str,
    base_dir: Path,
    modality: str,
    miner: TemplateMiner,
    template_cache: dict[int, str],
    namespace: str = "hipster",
    classifier: Any = template_modality,
) -> tuple[dict[str, int], list[Any], list[dict[str, Any]], dict[str, float]]:
    started = time.perf_counter()
    component = {"metric_sec": 0.0, "graph_sec": 0.0, "mask_sec": 0.0}
    trace_file, trace_id_file, log_file = window_paths(timestamp, base_dir)

    metric_started = time.perf_counter()
    if "M" in modality:
        metric_list = get_metric_with_time(timestamp, str(base_dir))
        alarms = generate_alarm(metric_list, namespace)
    else:
        alarms = []
    component["metric_sec"] = time.perf_counter() - metric_started

    graph_started = time.perf_counter()
    trace_ids = pd.read_csv(trace_id_file, header=None, engine="c")[0]
    trace_reader = pd.read_csv(
        trace_file,
        index_col="TraceID",
        usecols=[
            "TraceID",
            "SpanID",
            "ParentID",
            "PodName",
            "StartTimeUnixNano",
            "EndTimeUnixNano",
            "OperationName",
        ],
        engine="c",
    )
    if "L" in modality:
        log_reader = pd.read_csv(
            log_file,
            index_col="SpanID",
            usecols=["TimeUnixNano", "SpanID", "Log"],
            engine="c",
        )
    else:
        log_reader = empty_log_reader()

    graphs: list[Any] = []
    for trace_id in trace_ids:
        trace = get_events_within_trace(
            trace_reader,
            log_reader,
            trace_id,
            alarms,
            namespace,
            miner,
        )
        graph = generate_event_graph(trace, miner)
        graph.get_support()
        graphs.append(graph)
    component["graph_sec"] = time.perf_counter() - graph_started

    for cluster in miner.drain.clusters:
        template_cache[cluster.cluster_id] = cluster.get_template()

    mask_started = time.perf_counter()
    patterns = filter_pattern_support(graphs, modality, template_cache, classifier)
    component["mask_sec"] = time.perf_counter() - mask_started
    component["total_sec"] = time.perf_counter() - started
    return patterns, graphs, alarms, component


def event_depth_pod(
    normal_graphs: list[Any], source_event: int, cache: dict[int, tuple[int, str]]
) -> tuple[int, str]:
    if source_event in cache:
        return cache[source_event]
    max_depth = 0
    event_pod = ""
    for graph in normal_graphs:
        depth, pod = graph.get_deepth_pod(source_event)
        if depth > max_depth:
            max_depth = depth
            event_pod = pod
    cache[source_event] = (max_depth, event_pod)
    return cache[source_event]


def rank_candidates(
    normal_patterns: dict[str, int],
    abnormal_patterns: dict[str, int],
    normal_graphs: list[Any],
    alarms: list[dict[str, Any]],
    modality: str,
    template_cache: dict[int, str],
    depth_cache: dict[int, tuple[int, str]],
    min_score: float = 0.67,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    for pair, normal_support in normal_patterns.items():
        if normal_support <= 5:
            continue
        abnormal_support = abnormal_patterns.get(pair)
        score = (
            normal_support / (normal_support + abnormal_support)
            if abnormal_support is not None
            else 1.0
        )
        if score >= min_score:
            scores[pair] = float(score)

    removable: set[str] = set()
    for pair, score in scores.items():
        source, target = (int(value) for value in pair.split("_", 1))
        target_template = template_cache[target]
        if not any(word in target_template for word in ("Cpu", "Network", "Memory")):
            for parent_pair, parent_score in scores.items():
                parent_source, parent_target = (
                    int(value) for value in parent_pair.split("_", 1)
                )
                if source == parent_target and score <= parent_score:
                    removable.add(pair)
                    break
    for pair in removable:
        scores.pop(pair, None)

    alarm_by_pod = {item["pod"]: item["alarm"][0]["metric_type"] for item in alarms}
    results: list[dict[str, Any]] = []
    deepest_by_pod: dict[str, int] = {}
    for pair, score in scores.items():
        source = int(pair.split("_", 1)[0])
        depth, pod = event_depth_pod(normal_graphs, source, depth_cache)
        if not pod:
            pod = "frontend-579b9bff58-t2dbm"
            depth = 1
        deepest_by_pod[pod] = max(deepest_by_pod.get(pod, 0), depth)
        row: dict[str, Any] = {
            "events": pair,
            "score": score,
            "deepth": depth,
            "pod": pod,
        }
        if "M" in modality and pod in alarm_by_pod:
            row["resource"] = alarm_by_pod[pod]
        results.append(row)

    # Match the original de-duplication intent: retain one deepest resource
    # candidate per (pod, resource) pair.
    retained: list[dict[str, Any]] = []
    seen_resource: set[tuple[str, str]] = set()
    for row in sorted(results, key=lambda item: item["deepth"], reverse=True):
        if "resource" not in row:
            retained.append(row)
            continue
        key = (row["pod"], row["resource"])
        if key not in seen_resource:
            seen_resource.add(key)
            retained.append(row)
    results = retained

    # A metrics-only window (or a fused window whose retained modalities yield
    # no discriminative event pair) still has Nezha's metric alarms. Preserve
    # the original tie semantics by emitting alarmed services as equally
    # ranked roots only for this empty-pattern fallback. TML is unaffected.
    if "M" in modality and not results:
        results = [
            {
                "events": "",
                "score": 1.0,
                "deepth": 0,
                "pod": item["pod"],
                "resource": item["alarm"][0]["metric_type"],
            }
            for item in alarms
        ]

    return sorted(
        results,
        key=lambda item: (item["score"], item["deepth"]),
        reverse=True,
    )


def service_rank(results: list[dict[str, Any]], injected_pod: str) -> int:
    rank = 0
    previous_group: tuple[float, int] | None = None
    for row in results:
        group = (float(row["score"]), int(row["deepth"]))
        if group != previous_group:
            rank += 1
            previous_group = group
        if row["pod"] == injected_pod:
            return rank
    return 0


def input_stats(modality: str) -> dict[str, Any]:
    selected = [PRIMITIVE_STATS[key] for key in "TML" if key in modality]
    return {
        "size_gb": sum(item["size_bytes"] for item in selected) / (1024**3),
        "metrics_active_series": (
            PRIMITIVE_STATS["M"]["metrics_active_series"] if "M" in modality else 0
        ),
        "logs_template_count": (
            PRIMITIVE_STATS["L"]["logs_template_count"] if "L" in modality else 0
        ),
        "traces_avg_spans_per_trace": (
            PRIMITIVE_STATS["T"]["traces_avg_spans_per_trace"]
            if "T" in modality
            else 0.0
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def rounded(value: float) -> float:
    return round(float(value), 6)


def run_experiment(modality: str, max_cases: int | None = None) -> dict[str, Any]:
    quiet_project_loggers()
    random.seed(SEED)
    np.random.seed(SEED)
    cpu_started = time.process_time()
    wall_started = time.perf_counter()
    miner = make_template_miner()
    template_cache = {
        cluster.cluster_id: cluster.get_template() for cluster in miner.drain.clusters
    }

    preprocess_total = 0.0
    component_totals = defaultdict(float)
    latencies_ms: list[float] = []
    profile_rows: list[dict[str, Any]] = []
    case_index = 0

    for spec in DATASET_SPECS:
        faults = read_faults(spec["fault_list"], max_cases=max_cases)
        if not faults:
            continue
        normal_patterns, normal_graphs, _, components = load_window(
            spec["normal_time"],
            ROOT / "construct_data",
            modality,
            miner,
            template_cache,
        )
        preprocess_total += components["total_sec"]
        for key, value in components.items():
            component_totals[key] += value
        depth_cache: dict[int, tuple[int, str]] = {}

        for fault in faults:
            abnormal_time = detection_time(fault["inject_time"])
            abnormal_patterns, _, alarms, components = load_window(
                abnormal_time,
                ROOT / "rca_data",
                modality,
                miner,
                template_cache,
            )
            preprocess_total += components["total_sec"]
            for key, value in components.items():
                component_totals[key] += value

            infer_started = time.perf_counter()
            results = rank_candidates(
                normal_patterns,
                abnormal_patterns,
                normal_graphs,
                alarms,
                modality,
                template_cache,
                depth_cache,
            )
            rank = service_rank(results, fault["inject_pod"])
            latency_ms = (time.perf_counter() - infer_started) * 1000.0
            latencies_ms.append(latency_ms)
            profile_rows.append(
                {
                    "case_index": case_index,
                    "inject_time": fault["inject_time"],
                    "detection_time": abnormal_time,
                    "inject_pod": fault["inject_pod"],
                    "inject_type": fault["inject_type"],
                    "latency_ms": rounded(latency_ms),
                    "groundtruth_rank": rank,
                    "reciprocal_rank": rounded(1.0 / rank) if rank else 0.0,
                    "hit@1": int(rank == 1),
                    "hit@3": int(0 < rank <= 3),
                    "hit@5": int(0 < rank <= 5),
                    "candidate_count": len(results),
                    "top_candidate_pod": results[0]["pod"] if results else "",
                }
            )
            case_index += 1
            print(
                f"[rq2:{modality}] {case_index:02d} {abnormal_time} "
                f"rank={rank} candidates={len(results)} latency={latency_ms:.3f}ms",
                flush=True,
            )

        if max_cases is not None:
            break

    ranks = [int(row["groundtruth_rank"]) for row in profile_rows]
    reciprocal_ranks = [1.0 / rank if rank else 0.0 for rank in ranks]
    stats = input_stats(modality)
    row = {
        "owner": "MindTheGap",
        "method_id": "Nezha",
        "dataset_id": "OB",
        "modality": modality,
        "seed": SEED,
        "size_gb": rounded(stats["size_gb"]),
        # RQ2 reporting uses one record per diagnosed fault case. Raw telemetry
        # point/line/span counts are data-profile details, not experiment rows.
        "n_records": len(profile_rows),
        "t_preprocess_sec": rounded(preprocess_total),
        "t_train_sec": 0.0,
        "t_infer_p50_ms": rounded(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0,
        "t_infer_p95_ms": rounded(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "peak_rss_gb": rounded(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)),
        "cpu_time_sec": rounded(time.process_time() - cpu_started),
        "mrr": rounded(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
        "top1": rounded(np.mean([rank == 1 for rank in ranks])) if ranks else 0.0,
        "top3": rounded(np.mean([0 < rank <= 3 for rank in ranks])) if ranks else 0.0,
        "top5": rounded(np.mean([0 < rank <= 5 for rank in ranks])) if ranks else 0.0,
        "metrics_active_series": stats["metrics_active_series"],
        "logs_template_count": stats["logs_template_count"],
        "traces_avg_spans_per_trace": stats["traces_avg_spans_per_trace"],
    }

    output_root = ROOT / "RQ2" / ("outputs_smoke" if max_cases else "outputs") / "OB" / modality
    result_path = output_root / f"OB_{modality}_rq2_results.csv"
    profile_path = output_root / f"OB_{modality}_inference_profile.csv"
    metadata_path = output_root / "run_metadata.json"
    write_csv(result_path, [row], RQ2_COLUMNS)
    write_csv(profile_path, profile_rows, list(profile_rows[0]) if profile_rows else [])
    metadata_path.write_text(
        json.dumps(
            {
                "method_id": "Nezha",
                "dataset_id": "OB",
                "modality": modality,
                "seed": SEED,
                "max_cases": max_cases,
                "cases": len(profile_rows),
                "component_timings": {key: rounded(value) for key, value in component_totals.items()},
                "total_wall_time_sec": rounded(time.perf_counter() - wall_started),
                "python": sys.version,
                "command": sys.argv,
                "result_path": str(result_path),
                "profile_path": str(profile_path),
                "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "ablation_note": (
                    "All supported configurations require trace spans for alignment; "
                    "events from disabled modalities are masked before pattern ranking."
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[rq2-summary] {json.dumps(row, ensure_ascii=False)}", flush=True)
    print(f"[rq2-output] {result_path}", flush=True)
    return row


def run_all(max_cases: int | None = None, resume: bool = False) -> None:
    output_base = ROOT / "RQ2" / ("outputs_smoke" if max_cases else "outputs") / "OB"
    for modality in MODALITIES:
        result_path = output_base / modality / f"OB_{modality}_rq2_results.csv"
        if resume and result_path.exists():
            print(f"[rq2-resume] keeping {result_path}")
            continue
        command = [sys.executable, str(Path(__file__).resolve()), "--modality", modality]
        if max_cases is not None:
            command.extend(["--max-cases", str(max_cases)])
        subprocess.run(command, cwd=ROOT, check=True)

    rows = []
    for modality in MODALITIES:
        result_path = output_base / modality / f"OB_{modality}_rq2_results.csv"
        with result_path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    combined_path = output_base / "OB_Nezha_rq2_results.csv"
    write_csv(combined_path, rows, RQ2_COLUMNS)
    if max_cases is None:
        write_csv(ROOT / "RQ2/rq2_experiment_results_template.csv", rows, RQ2_COLUMNS)
    print(f"[rq2-combined] {combined_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--modality", choices=MODALITIES)
    group.add_argument("--all", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="With --all, keep modality result files that already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.all:
        run_all(args.max_cases, resume=args.resume)
    else:
        run_experiment(args.modality, args.max_cases)


if __name__ == "__main__":
    main()
