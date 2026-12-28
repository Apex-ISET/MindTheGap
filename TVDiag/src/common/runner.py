"""End-to-end TVDiag RQ1+RQ2 runner with Trinity-compatible outputs."""

from __future__ import annotations

import os
import random
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from .io_utils import ensure_dir, write_csv, write_json
from .rq2_metrics import build_rq2_row, compute_input_stats, hardware_info, peak_rss_gb
from .schema import (
    CASE_PRED_COLUMNS,
    FAULT_TYPE_COLUMNS,
    FAULT_TYPE_ORDERS,
    MODALITY_FLAGS,
    RQ2_COLUMNS,
    normalize_fault_type,
    run_stem,
)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


def _instance_to_service(name: str) -> str:
    """Map GAIA instance names like mobservice1 -> mobservice when possible."""
    s = str(name)
    # Trailing digits: webservice1 -> webservice
    i = len(s)
    while i > 0 and s[i - 1].isdigit():
        i -= 1
    if 0 < i < len(s):
        return s[:i]
    return s


def run_experiment(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    cfg = load_yaml(config_path)

    method_id = cfg.get("method_id", "TVDiag")
    owner = cfg.get("owner", "study")
    dataset_id = cfg["dataset"]  # GAIA / AIOps22 / OB / TT
    modality = cfg["modality"]
    seed = int(cfg.get("seed", 2))
    tvdiag_root = (config_path.parent / cfg["tvdiag_root"]).resolve()
    tvdiag_dataset = cfg.get("tvdiag_dataset", "gaia")  # internal Config dataset key
    reconstruct = bool(cfg.get("reconstruct", False))
    # Protocol: instance-level RCA (aligned with DiagFusion / native TVDiag).
    rank_level = cfg.get("rank_level", "instance")  # instance | service
    raw_dataset_dir = str((config_path.parent / cfg["raw_dataset_dir"]).resolve())
    start_date = cfg.get("start_date")  # e.g. 2021-07-04 for GAIA
    metric_files = list(cfg.get("metric_files") or [])
    stats_chunksize = int(cfg.get("stats_chunksize", 200_000))
    external_stats_caches = list(cfg.get("external_input_stats_caches") or [])

    # Resolve output dirs relative to modality folder (parent of config).
    modality_dir = config_path.parent
    dataset_dir = modality_dir.parent  # e.g. .../GAIA
    stem = run_stem(dataset_id, modality)
    output_dir = (modality_dir / cfg.get("output_dir", f"outputs/{stem}")).resolve()
    if not str(output_dir).endswith(stem):
        # Allow output_dir: outputs/gaia_tml
        pass
    rq1_dir = output_dir
    rq2_dir = output_dir.parent / "rq2"
    ensure_dir(rq1_dir)
    ensure_dir(rq2_dir)
    # Dataset-level cache for Trinity-style raw input stats (shared across modalities).
    input_stats_cache = dataset_dir / "outputs" / "rq2_input_stats_cache.json"
    ensure_dir(input_stats_cache.parent)

    # Modality flags
    if modality in MODALITY_FLAGS:
        use_trace, use_metric, use_log = MODALITY_FLAGS[modality]
    else:
        use_trace = bool(cfg.get("use_trace", True))
        use_metric = bool(cfg.get("use_metric", True))
        use_log = bool(cfg.get("use_log", True))

    # The event processor reads data/<dataset> from the method directory.
    os.chdir(tvdiag_root)


    from config.exp_config import Config
    from core.TVDiag import TVDiag
    from core.model.MainModel import MainModel
    from helper.logger import get_logger
    from process.EventProcess import EventProcess

    set_seed(seed)
    exp_config = Config(tvdiag_dataset)
    exp_config.reconstruct = reconstruct
    exp_config.use_metric = use_metric
    exp_config.use_trace = use_trace
    exp_config.use_log = use_log

    log_dir = str(rq1_dir / "tvdiag_logs")
    ensure_dir(Path(log_dir))
    logger = get_logger(log_dir, f"{stem}")
    logger.info(f"RQ1+RQ2 run dataset={dataset_id} modality={modality} tvdiag_dataset={tvdiag_dataset}")
    logger.info(f"use_trace={use_trace} use_metric={use_metric} use_log={use_log} reconstruct={reconstruct}")

    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    # --- preprocess / build dataset ---
    preprocess_start = time.perf_counter()
    processor = EventProcess(exp_config, logger)
    train_data, aug_data, test_data = processor.process(reconstruct=reconstruct)
    labels_df = processor.labels.copy()
    nodes_map = processor.nodes
    t_preprocess_sec = time.perf_counter() - preprocess_start
    logger.info(f"Dataset built: train={len(train_data)} aug={len(aug_data)} test={len(test_data)} preprocess={t_preprocess_sec:.2f}s")

    # --- train ---
    model_wrapper = TVDiag(exp_config, logger, log_dir)
    train_start = time.perf_counter()
    model_wrapper.train(train_data, aug_data)
    t_train_sec = time.perf_counter() - train_start

    # --- evaluate with case-level dump ---
    eval_out = evaluate_detailed(
        model_wrapper=model_wrapper,
        test_data=test_data,
        labels_df=labels_df,
        nodes_map=nodes_map,
        dataset_id=dataset_id,
        rank_level=rank_level,
        logger=logger,
    )

    latencies_ms = eval_out["latencies_ms"]
    case_rows = eval_out["case_rows"]
    fault_rows = eval_out["fault_rows"]
    top1 = eval_out["top1"]
    top3 = eval_out["top3"]
    top5 = eval_out["top5"]
    mrr = eval_out["mrr"]
    topk = eval_out["topk"]

    timings = {
        "t_preprocess_sec": t_preprocess_sec,
        "t_train_sec": t_train_sec,
        "t_infer_p50_ms": float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0,
        "t_infer_p95_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "peak_rss_gb": peak_rss_gb(),
        "cpu_time_sec": time.process_time() - cpu_start,
        "total_wall_time_sec": time.perf_counter() - wall_start,
    }

    # RQ2 size: Trinity-style raw telemetry under raw_dataset_dir (not event package).
    input_stats = compute_input_stats(
        raw_dataset_dir=raw_dataset_dir,
        modality=modality,
        start_date=start_date,
        metric_files=metric_files,
        stats_chunksize=stats_chunksize,
        cache_path=input_stats_cache,
        external_cache_paths=external_stats_caches,
    )
    logger.info(
        f"RQ2 input_stats source={input_stats.get('source')} "
        f"size_gb={input_stats.get('size_gb'):.4f} n_records={input_stats.get('n_records')}"
    )

    # --- RQ1 writes ---
    summary = {
        "dataset": dataset_id,
        "modality": modality,
        "cases": len(case_rows),
        "eval_split": "test",
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "topk": topk,
        "mrr": mrr,
        "elapsed_sec": timings["total_wall_time_sec"],
        "t_train_sec": t_train_sec,
        "t_preprocess_sec": t_preprocess_sec,
        "rank_level": rank_level,
        "fti": eval_out.get("fti", {}),
        "config_path": str(config_path),
        "output_dir": str(rq1_dir),
        "protocol": {
            "rca_granularity": rank_level,
            "eval_split": "test",
            "rq2_size": "raw_dataset_dir",
            "raw_dataset_dir": str(raw_dataset_dir) if raw_dataset_dir else None,
            "start_date": start_date,
        },
        "defects_notes": eval_out.get("notes", []),
    }
    config_snapshot = {
        **cfg,
        "use_trace": use_trace,
        "use_metric": use_metric,
        "use_log": use_log,
        "tvdiag_dataset": tvdiag_dataset,
        "tvdiag_root": str(tvdiag_root),
        "rank_level": rank_level,
        "seed": seed,
        "raw_dataset_dir": str(raw_dataset_dir) if raw_dataset_dir else None,
        "start_date": start_date,
        "eval_split": "test",
        "exp_config": {k: getattr(exp_config, k) for k in vars(exp_config)},
        "output_dir": str(rq1_dir),
    }
    write_json(rq1_dir / "summary.json", summary)
    write_json(rq1_dir / "config_snapshot.json", config_snapshot)
    write_csv(rq1_dir / "case_predictions.csv", case_rows, CASE_PRED_COLUMNS)
    write_csv(rq1_dir / "fault_type_summary.csv", fault_rows, FAULT_TYPE_COLUMNS)

    # --- RQ2 writes ---
    rq2_row = build_rq2_row(
        owner=owner,
        method_id=method_id,
        dataset_id=dataset_id,
        modality=modality,
        seed=seed,
        input_stats=input_stats,
        timings=timings,
        mrr=mrr,
        top1=top1,
        top3=top3,
        top5=top5,
    )
    profile_rows = eval_out["profile_rows"]
    write_csv(rq2_dir / f"{stem}_rq2_results.csv", [rq2_row], RQ2_COLUMNS)
    write_csv(rq2_dir / f"{stem}_inference_profile.csv", profile_rows)
    write_csv(rq2_dir / "inference_profile.csv", profile_rows)
    metadata = {
        "dataset": dataset_id,
        "modality": modality,
        "method_id": method_id,
        "config_path": str(config_path),
        "output_dir": str(rq1_dir),
        "rq2_dir": str(rq2_dir),
        "cases": len(case_rows),
        "timings": {k: round(float(v), 6) for k, v in timings.items()},
        "input_stats": input_stats,
        "result_csv_path": str(rq2_dir / f"{stem}_rq2_results.csv"),
        "profile_path": str(rq2_dir / f"{stem}_inference_profile.csv"),
        "hardware": hardware_info(),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rank_level": rank_level,
        "notes": eval_out.get("notes", []),
    }
    write_json(rq2_dir / "run_metadata.json", metadata)

    logger.info(
        f"[done] cases={len(case_rows)} top1={top1:.4f} top3={top3:.4f} top5={top5:.4f} "
        f"mrr={mrr:.4f} train={t_train_sec:.1f}s"
    )
    logger.info(f"RQ1 -> {rq1_dir}")
    logger.info(f"RQ2 -> {rq2_dir}")
    return {"summary": summary, "rq2": rq2_row, "rq1_dir": str(rq1_dir), "rq2_dir": str(rq2_dir)}


def evaluate_detailed(
    *,
    model_wrapper,
    test_data,
    labels_df: pd.DataFrame,
    nodes_map: dict,
    dataset_id: str,
    rank_level: str,
    logger,
) -> dict[str, Any]:
    import torch
    from core.model.MainModel import MainModel
    from helper.eval import FTI_eval

    notes: list[str] = []
    device = model_wrapper.device
    config = model_wrapper.config

    checkpoint = torch.load(os.path.join(model_wrapper.writer.log_dir, "TVDiag.pt"), map_location=device)
    model = MainModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # Align test rows with labels that are data_type==test and not skipped.
    # EventProcess skips cases where local_root not in nodes; rebuild the kept meta list.
    test_meta = []
    for _, row in labels_df.iterrows():
        if row["data_type"] != "test":
            continue
        index = str(row["index"])
        nodes = nodes_map.get(index, [])
        local_root = row["instance"]
        if local_root not in nodes:
            continue
        test_meta.append(row)

    if len(test_meta) != len(test_data):
        notes.append(
            f"test_meta({len(test_meta)}) != test_data({len(test_data)}); "
            "case_id alignment may be partial — using positional zip."
        )
        logger.warning(notes[-1])

    case_rows = []
    profile_rows = []
    type_logits_all = []
    type_labels_all = []
    latencies_ms = []
    hit1s, hit3s, hit5s = [], [], []
    rrs = []
    topk_hits = [[] for _ in range(5)]

    for i, data in enumerate(test_data):
        graph = data[0].to(device)
        failure_type_id = int(data[1][1])
        meta = test_meta[i] if i < len(test_meta) else None

        nodes = None
        # Recover node names from meta + nodes_map
        if meta is not None:
            index = str(meta["index"])
            nodes = list(nodes_map[index])
            instance = str(meta["instance"])
            anomaly_type = normalize_fault_type(meta["anomaly_type"])
            date = str(meta.get("datetime", meta.get("date", "")))
            case_id = f"{date}-{index}" if date else str(index)
            ytrue_instance = instance
            ytrue_service = str(meta["service"]) if "service" in meta and pd.notna(meta["service"]) else _instance_to_service(instance)
        else:
            index = str(i)
            nodes = [f"n{j}" for j in range(graph.num_nodes())]
            instance = ""
            anomaly_type = "unknown"
            date = ""
            case_id = str(i)
            ytrue_instance = ""
            ytrue_service = ""

        start = time.perf_counter()
        with torch.no_grad():
            _, _, root_logit, type_logit = model(graph)
        latency_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(latency_ms)

        root_logit = root_logit.detach().cpu().flatten()
        type_logit = type_logit.detach().cpu().flatten()
        type_logits_all.append(type_logit)
        type_labels_all.append(failure_type_id)

        # Rank nodes by root logit
        order = torch.argsort(root_logit, descending=True).tolist()
        ranked_instances = [nodes[j] for j in order if j < len(nodes)]
        # pad to 5
        while len(ranked_instances) < 5:
            ranked_instances.append("")

        if rank_level == "service":
            # Collapse instance ranking to service ranking (first occurrence).
            ranked_services = []
            seen = set()
            for inst in ranked_instances:
                svc = _instance_to_service(inst) if inst else ""
                if svc and svc not in seen:
                    seen.add(svc)
                    ranked_services.append(svc)
            while len(ranked_services) < 5:
                ranked_services.append("")
            ranked = ranked_services
            ytrue = ytrue_service
            yentry = ytrue_service  # TVDiag has no separate entry; use true service as placeholder
        else:
            ranked = ranked_instances
            ytrue = ytrue_instance
            yentry = ytrue_instance

        top5 = ranked[:5]
        hit1 = int(ytrue == top5[0]) if ytrue else 0
        hit3 = int(ytrue in top5[:3]) if ytrue else 0
        hit5 = int(ytrue in top5[:5]) if ytrue else 0
        if ytrue and ytrue in ranked:
            rank = ranked.index(ytrue) + 1
            rr = 1.0 / rank
        else:
            rank = -1
            rr = 0.0

        hit1s.append(hit1)
        hit3s.append(hit3)
        hit5s.append(hit5)
        rrs.append(rr)
        for k in range(5):
            topk_hits[k].append(int(ytrue in ranked[: k + 1]) if ytrue else 0)

        case_rows.append(
            {
                "case_id": case_id,
                "date": date,
                "day": date,
                "row": index,
                "anomaly_type": anomaly_type,
                "instance": instance,
                "ytrue": ytrue,
                "yentry": yentry,
                "top1": top5[0],
                "top2": top5[1],
                "top3": top5[2],
                "top4": top5[3],
                "top5": top5[4],
                "hit1": hit1,
                "hit3": hit3,
                "hit5": hit5,
            }
        )
        profile_rows.append(
            {
                "case_index": i,
                "case_id": case_id,
                "latency_ms": latency_ms,
                "groundtruth_rank": rank,
                "reciprocal_rank": rr,
                "ytrue": ytrue,
                "yentry": yentry,
                "top1": top5[0],
                "top2": top5[1],
                "top3": top5[2],
                "top4": top5[3],
                "top5": top5[4],
                "hit@1": hit1,
                "hit@3": hit3,
                "hit@5": hit5,
                "anomaly_type": anomaly_type,
                "date": date,
                "row": index,
            }
        )

    n = max(len(case_rows), 1)
    top1 = float(np.mean(hit1s)) if hit1s else 0.0
    top3 = float(np.mean(hit3s)) if hit3s else 0.0
    top5 = float(np.mean(hit5s)) if hit5s else 0.0
    mrr = float(np.mean(rrs)) if rrs else 0.0
    topk = [float(np.mean(topk_hits[k])) if topk_hits[k] else 0.0 for k in range(5)]

    # FTI overall (native TVDiag metric, extra field)
    fti = {}
    try:
        type_logits = torch.vstack(type_logits_all)
        types = torch.tensor(type_labels_all)
        fti = FTI_eval(type_logits, types)
        logger.info(
            f"[FTI] precision={fti['pre']:.4f} recall={fti['rec']:.4f} f1={fti['f1']:.4f}"
        )
    except Exception as e:
        notes.append(f"FTI_eval failed: {e}")
        logger.warning(notes[-1])

    fault_rows = build_fault_type_summary(case_rows, dataset_id)
    notes.append(
        f"RCA rank_level={rank_level} (protocol default: instance, aligned with DiagFusion)."
    )
    notes.append(
        "Evaluation is on the test split only (aligned with DiagFusion/TVDiag labels)."
    )
    if dataset_id == "GAIA":
        notes.append(
            "GAIA anomaly_type in packaged label.csv uses brackets e.g. [login failure]; "
            "exported fault types are normalized without brackets."
        )

    return {
        "case_rows": case_rows,
        "profile_rows": profile_rows,
        "fault_rows": fault_rows,
        "latencies_ms": latencies_ms,
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "mrr": mrr,
        "topk": topk,
        "fti": fti,
        "notes": notes,
    }


def build_fault_type_summary(case_rows: list[dict[str, Any]], dataset_id: str) -> list[dict[str, Any]]:
    order = FAULT_TYPE_ORDERS.get(dataset_id, [])
    grouped: OrderedDict[str, list[dict[str, Any]]] = OrderedDict((name, []) for name in order)
    for row in case_rows:
        fault_type = normalize_fault_type(row.get("anomaly_type", "unknown"))
        grouped.setdefault(fault_type, []).append(row)

    output = []
    for fault_type, rows in grouped.items():
        cases = len(rows)
        denom = cases or 1
        output.append(
            {
                "anomaly_type": fault_type,
                "cases": cases,
                "top1": sum(int(row["hit1"]) for row in rows) / denom if cases else 0.0,
                "top3": sum(int(row["hit3"]) for row in rows) / denom if cases else 0.0,
                "top5": sum(int(row["hit5"]) for row in rows) / denom if cases else 0.0,
            }
        )
    return output
