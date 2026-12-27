"""Run a new Nezha evaluation on prepared common-format windows."""
import argparse
import json
import resource
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from preprocessing.prepare_common import DATASETS, SCENARIOS
from RQ2.run_onlineboutique_rq2 import MODALITIES, write_csv
from src.common_replay import Replay


def run(folder, output, modality, evidence=False):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    dataset, scenario = manifest["dataset"], manifest["scenario"]
    if (folder.parent.name, folder.name) != (dataset, scenario):
        raise ValueError(f"Unexpected dataset/scenario in {folder}")
    cases, windows = manifest["cases"], manifest["windows"]
    if not cases:
        raise ValueError("No labels")
    clean = folder.parent / "clean"
    reference = json.loads((clean / "manifest.json").read_text(encoding="utf-8"))
    if (reference["dataset"], reference["scenario"], reference["cases"]) != (dataset, "clean", cases):
        raise ValueError("Clean and degraded runs must use the same labels and references")
    normal_windows = reference["windows"]
    output.mkdir(exist_ok=False, parents=True)
    started = time.process_time()
    start = time.perf_counter()
    replay = Replay(dataset, modality)
    profiles = []
    evidence_rows = []
    processed = set()
    size = 0
    elapsed = []

    @lru_cache(maxsize=2)
    def build(stamp, is_normal):
        nonlocal size
        if is_normal:
            return replay.build(clean, stamp, normal_windows.get(stamp, {}), True)
        if stamp not in processed:
            processed.add(stamp)
            for letter, kind in zip("TML", ["trace", "metric", "log"]):
                path = folder / stamp.replace(":", "-") / f"{kind}.csv"
                if letter in modality and path.is_file():
                    size += path.stat().st_size
        return replay.build(folder, stamp, windows[stamp], is_normal)

    for index, case in enumerate(cases):
        normal, fault = case["normal"], case["fault"]
        info = dict(case, rank="", candidate_count="", top_candidate="", latency_ms="",
                    n_spans="", n_logs="", n_linked_logs="", n_metrics="", n_alarms="")
        if dataset not in ("TT", "OB") and not normal_windows[normal]["trace"]:
            info["status"] = "no_reference_trace"
        elif not windows[fault]["trace"]:
            info["status"] = "no_fault_trace"
        else:
            baseline = build(normal, True)
            observed = build(fault, False)
            infer_start = time.perf_counter()
            rank, candidates = replay.rank(baseline, observed, case["target"], case["target_level"])
            elapsed.append((time.perf_counter() - infer_start) * 1000)
            info.update(observed[3], rank=rank, candidate_count=len(candidates),
                        top_candidate=candidates[0]["pod"] if candidates else "",
                        latency_ms=round(elapsed[-1], 6), status="ok")
        if evidence:
            detail = replay.evidence(candidates, baseline, observed) if info["status"] == "ok" else []
            evidence_rows.append(dict(case, status=info["status"], candidates=detail))
        profiles.append(info)
        if (index + 1) % 100 == 0:
            print(dataset, scenario, modality, index + 1, "/", len(cases), flush=True)

    stats = {
        "dataset": dataset, "scenario": scenario, "modality": modality,
        "size_gb": size / 1024**3, "n_records": len(cases), "evaluated": len(elapsed),
        "t_preprocess_sec": time.perf_counter() - start - sum(elapsed) / 1000,
        "t_train_sec": 0, "t_infer_p50_ms": np.median(elapsed) if elapsed else None,
        "t_infer_p95_ms": np.percentile(elapsed, 95) if elapsed else None,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "cpu_time_sec": time.process_time() - started,
        "metrics_active_series": len(replay.series), "logs_template_count": len(replay.log_clusters),
        "traces_avg_spans_per_trace": replay.spans / replay.traces if replay.traces else 0,
        "missing_metrics": manifest["missing_metrics"],
        "source": "common-csv-replay",
        "evidence_enabled": evidence,
        "reference_source": manifest["reference_source"],
        "size_scope": "unique evaluated fault-window CSV files, selected modalities only",
    }
    write_csv(output / "cases.csv", profiles, list(profiles[0]))
    if evidence:
        with (output / "evidence.jsonl").open("w", encoding="utf-8") as handle:
            for row in evidence_rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (output / "profile.json").write_text(json.dumps(stats, indent=2, allow_nan=False),
                                         encoding="utf-8")
    print(dataset, scenario, modality, "evaluated", len(elapsed), "/", len(cases), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--scenario", choices=["clean", *SCENARIOS], default="clean")
    parser.add_argument("--modality", choices=MODALITIES + ["all"], default="all")
    parser.add_argument("--evidence", action="store_true", help="Also export ranked event-pair evidence")
    args = parser.parse_args()
    if args.modality == "all":
        # Use separate processes for comparable per-configuration RSS and CPU counters.
        for mode in MODALITIES:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--dataset", args.dataset,
                            "--scenario", args.scenario, "--windows", str(args.windows),
                            "--out", str(args.out), "--modality", mode,
                            *(["--evidence"] if args.evidence else [])], check=True)
    else:
        run(args.windows / args.dataset / args.scenario,
            args.out / args.dataset / args.scenario / args.modality, args.modality, args.evidence)


if __name__ == "__main__":
    main()
