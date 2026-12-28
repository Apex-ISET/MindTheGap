from __future__ import annotations

import csv
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import yaml

from telemetry import NewDatasetAdapter, TelemetryDataset
from trinityrcl.rcl import TrinityRCL, get_topk
from trinityrcl.utils import ensure_parent


AIOPS22_FAULT_TYPES = [
    "k8s容器网络丢包",
    "k8s容器网络资源包重复发送",
    "k8s容器读io负载",
    "k8s容器cpu负载",
    "k8s容器网络资源包损坏",
    "k8s容器内存负载",
    "k8s容器网络延迟",
    "k8s容器写io负载",
    "k8s容器进程中止",
]

OB_FAULT_TYPES = [
    "cpu_contention",
    "network_delay",
    "cpu_consumed",
    "exception",
    "return",
]

TT_FAULT_TYPES = [
    "network_delay",
    "exception",
    "return",
    "cpu_contention",
]

GAIA_FAULT_TYPES = [
    "login failure",
    "memory_anomalies",
    "file moving program",
    "normal memory freed label",
    "access permission denied exception",
]

FAULT_TYPE_ORDERS = {
    "AIOps22": AIOPS22_FAULT_TYPES,
    "OB": OB_FAULT_TYPES,
    "TT": TT_FAULT_TYPES,
    "GAIA": GAIA_FAULT_TYPES,
}


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["config_path"] = str(path)
    return config


def run_experiment(config_path: str | Path, max_cases: int | None = None, force: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    for key in ("dataset_dir", "output_dir"):
        if key in config:
            path = Path(config[key]).expanduser()
            if not path.is_absolute():
                path = (config_path.parent / path).resolve()
            config[key] = str(path)
    if max_cases is not None:
        config["max_cases"] = max_cases
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    if config.get("max_cases") is not None:
        parts = list(output_dir.parts)
        if "outputs" in parts:
            idx = len(parts) - 1 - parts[::-1].index("outputs")
            parts[idx] = "outputs_smoke"
            output_dir = Path(*parts)
        elif "results" in parts:
            idx = len(parts) - 1 - parts[::-1].index("results")
            parts[idx] = "results_smoke"
            output_dir = Path(*parts)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_tag = "full" if config.get("max_cases") is None else f"max{config['max_cases']}"
    cache_path = output_dir / f"dataset_cache_{cache_tag}.json"

    if cache_path.exists() and not force:
        dataset = TelemetryDataset.load(cache_path)
    else:
        dataset = NewDatasetAdapter(config).load()
        dataset.save(cache_path)

    rcl = TrinityRCL(dataset, config)
    ypreds = rcl.rwr(float(config.get("restart_p", 0.5)))
    topk = get_topk(dataset.ytrues, ypreds)
    elapsed = time.perf_counter() - started

    case_rows = []
    for case_id, ytrue, yentry, ypred, meta in zip(
        dataset.case_ids, dataset.ytrues, dataset.yentrys, ypreds, dataset.case_metas
    ):
        case_rows.append(
            {
                "case_id": case_id,
                "date": meta.get("date", ""),
                "day": meta.get("day", ""),
                "row": meta.get("row", ""),
                "anomaly_type": meta.get("anomaly_type", "unknown"),
                "instance": meta.get("instance", ""),
                "ytrue": ytrue,
                "yentry": yentry,
                "top1": ypred[0],
                "top2": ypred[1],
                "top3": ypred[2],
                "top4": ypred[3],
                "top5": ypred[4],
                "hit1": int(ypred[0] == ytrue),
                "hit3": int(ytrue in ypred[:3]),
                "hit5": int(ytrue in ypred[:5]),
            }
        )

    summary = {
        "dataset": config["dataset"],
        "modality": config.get("modality", config.get("ablation", "TML")),
        "cases": len(dataset),
        "top1": topk[0],
        "top3": topk[2],
        "top5": topk[4],
        "topk": topk,
        "elapsed_sec": elapsed,
        "config_path": str(config_path),
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "config_snapshot.json", config)
    _write_cases(output_dir / "case_predictions.csv", case_rows)
    fault_rows = build_fault_type_summary(case_rows, config["dataset"])
    _write_cases(output_dir / "fault_type_summary.csv", fault_rows)
    return summary


def build_fault_type_summary(case_rows: list[dict[str, Any]], dataset: str) -> list[dict[str, Any]]:
    order = FAULT_TYPE_ORDERS.get(dataset, [])
    grouped: OrderedDict[str, list[dict[str, Any]]] = OrderedDict((name, []) for name in order)
    for row in case_rows:
        fault_type = str(row.get("anomaly_type", "unknown"))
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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _write_cases(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
