#!/usr/bin/env python3
"""Run the Trace-supported Nezha RQ2 experiments on TrainTicket."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "RQ2"))

import run_onlineboutique_rq2 as common  # noqa: E402


MODALITIES = ["TML", "TM", "TL", "T"]
SEED = 2
NAMESPACE = "ts"

# Canonical TrainTicket data-cost statistics from
# NewDataset/tt.
PRIMITIVE_STATS = {
    "M": {
        "size_bytes": 140_206_645,
        "metrics_active_series": 1_748,
    },
    "L": {
        "size_bytes": 165_823_459,
        "logs_template_count": 9_276,
    },
    "T": {
        "size_bytes": 90_904_425,
        "traces_avg_spans_per_trace": 73.012072,
    },
}

# Use both full upstream fault lists (28 + 17 cases).
DATASET_SPECS = [
    {
        "normal_time": "2023-01-29 08:50",
        "fault_list": ROOT / "rca_data/2023-01-29/2023-01-29-fault_list.json",
    },
    {
        "normal_time": "2023-01-30 11:39",
        "fault_list": ROOT / "rca_data/2023-01-30/2023-01-30-fault_list.json",
    },
]


def template_modality(template: str) -> str:
    if template in common.METRIC_TEMPLATES:
        return "M"
    if template.endswith(" start") or template.endswith(" end"):
        if template.split(" ", 1)[0].startswith("ts-"):
            return "T"
    return "L"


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


def run_experiment(modality: str, max_cases: int | None = None) -> dict[str, Any]:
    common.quiet_project_loggers()
    random.seed(SEED)
    np.random.seed(SEED)
    cpu_started = time.process_time()
    wall_started = time.perf_counter()
    miner = common.make_template_miner(NAMESPACE)
    template_cache = {
        cluster.cluster_id: cluster.get_template() for cluster in miner.drain.clusters
    }

    preprocess_total = 0.0
    component_totals: dict[str, float] = defaultdict(float)
    latencies_ms: list[float] = []
    profile_rows: list[dict[str, Any]] = []
    case_index = 0

    for spec in DATASET_SPECS:
        faults = common.read_faults(spec["fault_list"], max_cases=max_cases)
        if not faults:
            continue
        normal_patterns, normal_graphs, _, components = common.load_window(
            spec["normal_time"],
            ROOT / "construct_data",
            modality,
            miner,
            template_cache,
            namespace=NAMESPACE,
            classifier=template_modality,
        )
        preprocess_total += components["total_sec"]
        for key, value in components.items():
            component_totals[key] += value
        depth_cache: dict[int, tuple[int, str]] = {}

        for fault in faults:
            abnormal_time = common.detection_time(fault["inject_time"])
            abnormal_patterns, _, alarms, components = common.load_window(
                abnormal_time,
                ROOT / "rca_data",
                modality,
                miner,
                template_cache,
                namespace=NAMESPACE,
                classifier=template_modality,
            )
            preprocess_total += components["total_sec"]
            for key, value in components.items():
                component_totals[key] += value

            infer_started = time.perf_counter()
            results = common.rank_candidates(
                normal_patterns,
                abnormal_patterns,
                normal_graphs,
                alarms,
                modality,
                template_cache,
                depth_cache,
            )
            rank = common.service_rank(results, fault["inject_pod"])
            latency_ms = (time.perf_counter() - infer_started) * 1000.0
            latencies_ms.append(latency_ms)
            profile_rows.append(
                {
                    "case_index": case_index,
                    "inject_time": fault["inject_time"],
                    "detection_time": abnormal_time,
                    "inject_pod": fault["inject_pod"],
                    "inject_type": fault["inject_type"],
                    "latency_ms": common.rounded(latency_ms),
                    "groundtruth_rank": rank,
                    "reciprocal_rank": common.rounded(1.0 / rank) if rank else 0.0,
                    "hit@1": int(rank == 1),
                    "hit@3": int(0 < rank <= 3),
                    "hit@5": int(0 < rank <= 5),
                    "candidate_count": len(results),
                    "top_candidate_pod": results[0]["pod"] if results else "",
                }
            )
            case_index += 1
            print(
                f"[rq2:TT:{modality}] {case_index:02d} {abnormal_time} "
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
        "dataset_id": "TT",
        "modality": modality,
        "seed": SEED,
        "size_gb": common.rounded(stats["size_gb"]),
        "n_records": len(profile_rows),
        "t_preprocess_sec": common.rounded(preprocess_total),
        "t_train_sec": 0.0,
        "t_infer_p50_ms": common.rounded(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0,
        "t_infer_p95_ms": common.rounded(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "peak_rss_gb": common.rounded(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)),
        "cpu_time_sec": common.rounded(time.process_time() - cpu_started),
        "mrr": common.rounded(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
        "top1": common.rounded(np.mean([rank == 1 for rank in ranks])) if ranks else 0.0,
        "top3": common.rounded(np.mean([0 < rank <= 3 for rank in ranks])) if ranks else 0.0,
        "top5": common.rounded(np.mean([0 < rank <= 5 for rank in ranks])) if ranks else 0.0,
        "metrics_active_series": stats["metrics_active_series"],
        "logs_template_count": stats["logs_template_count"],
        "traces_avg_spans_per_trace": stats["traces_avg_spans_per_trace"],
    }

    output_root = ROOT / "RQ2" / ("outputs_smoke" if max_cases else "outputs") / "TT" / modality
    result_path = output_root / f"TT_{modality}_rq2_results.csv"
    profile_path = output_root / f"TT_{modality}_inference_profile.csv"
    metadata_path = output_root / "run_metadata.json"
    common.write_csv(result_path, [row], common.RQ2_COLUMNS)
    common.write_csv(profile_path, profile_rows, list(profile_rows[0]) if profile_rows else [])
    metadata_path.write_text(
        json.dumps(
            {
                "method_id": "Nezha",
                "dataset_id": "TT",
                "modality": modality,
                "seed": SEED,
                "max_cases": max_cases,
                "cases": len(profile_rows),
                "fault_label_sources": [str(spec["fault_list"]) for spec in DATASET_SPECS],
                "component_timings": {
                    key: common.rounded(value) for key, value in component_totals.items()
                },
                "total_wall_time_sec": common.rounded(time.perf_counter() - wall_started),
                "python": sys.version,
                "command": sys.argv,
                "result_path": str(result_path),
                "profile_path": str(profile_path),
                "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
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
    output_base = ROOT / "RQ2" / ("outputs_smoke" if max_cases else "outputs") / "TT"
    for modality in MODALITIES:
        result_path = output_base / modality / f"TT_{modality}_rq2_results.csv"
        if resume and result_path.exists():
            print(f"[rq2-resume] keeping {result_path}")
            continue
        command = [sys.executable, str(Path(__file__).resolve()), "--modality", modality]
        if max_cases is not None:
            command.extend(["--max-cases", str(max_cases)])
        subprocess.run(command, cwd=ROOT, check=True)

    rows = []
    for modality in MODALITIES:
        result_path = output_base / modality / f"TT_{modality}_rq2_results.csv"
        with result_path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    combined_path = output_base / "TT_Nezha_rq2_results.csv"
    common.write_csv(combined_path, rows, common.RQ2_COLUMNS)
    if max_cases is None:
        common.write_csv(ROOT / "RQ2/rq2_trainticket_experiment_results.csv", rows, common.RQ2_COLUMNS)
    print(f"[rq2-combined] {combined_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--modality", choices=MODALITIES)
    group.add_argument("--all", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.all:
        run_all(args.max_cases, resume=args.resume)
    else:
        run_experiment(args.modality, args.max_cases)


if __name__ == "__main__":
    main()
