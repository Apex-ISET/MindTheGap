#!/usr/bin/env python3
import argparse
import copy
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import psutil
import torch
import yaml

import sys

ART_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(ART_SRC))
sys.path.extend([
    str(ART_SRC / "models"),
    str(ART_SRC / "models" / "diagnosis_tasks"),
    str(ART_SRC / "models" / "unified_representation"),
])

from diagnosis_tasks.diag_workflow import diag_workflow
from train import train
from utils.public_functions import load_pkl, save_pkl, load_samples, hash_init

MODALITIES: Dict[str, Tuple[bool, bool, bool]] = {
    "TML": (True, True, True),
    "TL": (False, True, True),
    "ML": (True, False, True),
    "TM": (True, True, False),
    "T": (False, True, False),
    "M": (True, False, False),
    "L": (False, False, True),
}

ART_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = Path(os.environ.get("ART_RAW_DIR", ART_ROOT / "raw_data"))

DATASET_META = {
    "aiops": {"dataset_id": "AIOps22", "raw_subdir": "AIOpsData22"},
    "ob": {"dataset_id": "OB", "raw_subdir": "NewDataset/ob"},
    "tt": {"dataset_id": "TT", "raw_subdir": "NewDataset/tt"},
    "gaia": {"dataset_id": "GAIA", "raw_subdir": "new_GAIA"},
}

OUTPUT_COLUMNS = [
    "owner", "method_id", "dataset_id", "modality", "seed",
    "size_gb", "n_records", "t_preprocess_sec", "t_train_sec",
    "t_infer_p50_ms", "t_infer_p95_ms", "peak_rss_gb", "cpu_time_sec",
    "mrr", "top1", "top3", "top5", "precision", "recall", "f1",
    "metrics_active_series", "logs_template_count", "traces_avg_spans_per_trace",
    "model_params", "t_value",
]


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * p
    f = int(math.floor(k))
    c = int(math.ceil(k))
    if f == c:
        return float(s[f])
    return float(s[f] * (c - k) + s[c] * (k - f))


def folder_size_gb(path: str) -> float:
    total = 0
    root = Path(path)
    if not root.exists():
        return 0.0
    for f in root.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total / (1024 ** 3)


def build_feature_mask(total_dim: int, metric_dim: int, trace_dim: int, log_dim: int, use_m: bool, use_t: bool, use_l: bool) -> torch.Tensor:
    mask = torch.zeros(total_dim, dtype=torch.float32)
    m_end = metric_dim
    t_end = metric_dim + trace_dim
    l_end = metric_dim + trace_dim + log_dim
    if use_m:
        mask[:m_end] = 1.0
    if use_t:
        mask[m_end:t_end] = 1.0
    if use_l:
        mask[t_end:l_end] = 1.0
    return mask


def mask_samples(samples, mask: torch.Tensor):
    return [(ts, graph, feat * mask) for ts, graph, feat in samples]


def safe_topk(topk: List[float], k: int) -> float:
    idx = k - 1
    if topk is None or idx >= len(topk):
        return 0.0
    try:
        return float(topk[idx])
    except Exception:
        return 0.0


def run_one(base_dir: Path, dataset: str, modality: str, retrain: bool, epochs: int, infer_repeats: int, seed: int, raw_size_cache: Dict[str, float]) -> Dict[str, object]:
    process = psutil.Process(os.getpid())
    cpu_start = time.process_time()
    peak_rss = process.memory_info().rss

    t0 = time.perf_counter()
    config_path = base_dir / "config" / f"{dataset}.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    if retrain:
        config["model_param"]["epochs"] = epochs

    cases = pd.read_csv(config["path"]["case_path"])
    train_samples, test_samples = load_samples(config["path"]["sample_dir"])
    channel_dict = load_pkl(config["path"]["hash_dir"] + "/channel_dict.pkl")

    metric_dim = int(config["feat_dim"]["metric"])
    trace_dim = int(config["feat_dim"]["trace"])
    log_dim = int(config["feat_dim"]["log"])
    total_dim = int(config["model_param"]["channel_dim"])

    use_m, use_t, use_l = MODALITIES[modality]
    mask = build_feature_mask(total_dim, metric_dim, trace_dim, log_dim, use_m, use_t, use_l)
    train_masked = mask_samples(train_samples, mask)
    test_masked = mask_samples(test_samples, mask)

    _, node_dict, type_hash, type_dict, _ = hash_init(config["path"]["hash_dir"])
    t_preprocess = time.perf_counter() - t0
    peak_rss = max(peak_rss, process.memory_info().rss)

    model_path = base_dir / "res" / dataset / f"model_{modality}_rq2.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    if retrain:
        samples_for_train = train_masked if config["train_samples_num"] == "whole" else train_masked[: config["train_samples_num"]]
        model = train(samples_for_train, config["model_param"])
        save_pkl(model_path, model)
    else:
        if model_path.exists():
            model = load_pkl(model_path)
        else:
            samples_for_train = train_masked if config["train_samples_num"] == "whole" else train_masked[: config["train_samples_num"]]
            model = train(samples_for_train, config["model_param"])
            save_pkl(model_path, model)
    t_train = time.perf_counter() - t1
    peak_rss = max(peak_rss, process.memory_info().rss)

    downstream = copy.deepcopy(config["downstream_param"])
    downstream["RCL"]["verbose"] = False
    if dataset in ("gaia", "tt"):
        downstream["RCL"]["split_ratio"] = 0.0

    infer_times_ms: List[float] = []
    final_eval = None
    for _ in range(max(1, infer_repeats)):
        t2 = time.perf_counter()
        _, eval_res = diag_workflow(
            downstream,
            model,
            train_masked,
            test_masked,
            cases,
            ad_cases_label=[],
            node_dict=node_dict,
            type_hash=type_hash,
            type_dict=type_dict,
            channel_dict=None,
            workflow=["RCL"],
        )
        elapsed_ms = (time.perf_counter() - t2) * 1000.0
        infer_times_ms.append(elapsed_ms)
        final_eval = eval_res
        peak_rss = max(peak_rss, process.memory_info().rss)

    rcl = (final_eval or {}).get("RCL", {})
    topk = rcl.get("topK", [])
    avgk = rcl.get("avgK", 0.0)

    mrr = float(avgk) if isinstance(avgk, (int, float)) and not math.isnan(float(avgk)) else 0.0
    top1 = safe_topk(topk, 1)
    top3 = safe_topk(topk, 3)
    top5 = safe_topk(topk, 5)

    metrics_active_series = len(channel_dict) if use_m else 0
    logs_template_count = log_dim if use_l else 0
    traces_avg_spans = float(trace_dim) if use_t else 0.0

    cpu_time_sec = max(0.0, time.process_time() - cpu_start)

    return {
        "owner": "ART",
        "method_id": "ART",
        "dataset_id": DATASET_META[dataset]["dataset_id"],
        "modality": modality,
        "seed": seed,
        "size_gb": round(raw_size_cache.get(dataset, 0.0), 6),
        "n_records": int(len(cases)),
        "t_preprocess_sec": round(t_preprocess, 6),
        "t_train_sec": round(t_train, 6),
        "t_infer_p50_ms": round(percentile(infer_times_ms, 0.5), 6),
        "t_infer_p95_ms": round(percentile(infer_times_ms, 0.95), 6),
        "peak_rss_gb": round(peak_rss / (1024 ** 3), 6),
        "cpu_time_sec": round(cpu_time_sec, 6),
        "mrr": round(mrr, 6),
        "top1": round(top1, 6),
        "top3": round(top3, 6),
        "top5": round(top5, 6),
        "precision": "",
        "recall": "",
        "f1": "",
        "metrics_active_series": int(metrics_active_series),
        "logs_template_count": int(logs_template_count),
        "traces_avg_spans_per_trace": round(float(traces_avg_spans), 6),
        "model_params": f"epochs={epochs};retrain={retrain};infer_repeats={infer_repeats}",
        "t_value": "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(ART_SRC))
    parser.add_argument("--output", default="res/NewDataset_RQ2_style_summary.csv")
    parser.add_argument("--datasets", default=",".join(DATASET_META.keys()))
    parser.add_argument("--modalities", default=",".join(MODALITIES.keys()))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--infer-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=-1)
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    modalities = [x.strip() for x in args.modalities.split(",") if x.strip()]

    for d in datasets:
        if d not in DATASET_META:
            raise ValueError(f"Unknown dataset: {d}")
    for m in modalities:
        if m not in MODALITIES:
            raise ValueError(f"Unknown modality: {m}")

    raw_size_cache = {d: folder_size_gb(str(RAW_ROOT / DATASET_META[d]["raw_subdir"])) for d in datasets}

    rows: List[Dict[str, object]] = []
    for d in datasets:
        for m in modalities:
            print(f"[RUN] dataset={d}, modality={m}, retrain={args.retrain}, epochs={args.epochs}")
            rows.append(run_one(
                base_dir=base_dir,
                dataset=d,
                modality=m,
                retrain=args.retrain,
                epochs=args.epochs,
                infer_repeats=args.infer_repeats,
                seed=args.seed,
                raw_size_cache=raw_size_cache,
            ))

    out_df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    out_path = (base_dir / args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
