#!/usr/bin/env python3
import argparse
import copy
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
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

DATASETS = ["aiops", "ob", "tt", "gaia"]


def parse_label(cell: str) -> str:
    return cell.split(":", 1)[0].strip() if isinstance(cell, str) else ""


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
    masked = []
    for ts, graph, feat in samples:
        masked.append((ts, graph, feat * mask))
    return masked


def compute_hr_by_failure_type(rank_df: pd.DataFrame) -> pd.DataFrame:
    top_cols = [c for c in rank_df.columns if c.startswith("Top")]
    rows = []
    for _, row in rank_df.iterrows():
        true_label = str(row["cmdb_id"]).strip()
        rank = None
        for idx, col in enumerate(top_cols, start=1):
            if parse_label(row[col]) == true_label:
                rank = idx
                break
        if rank is None:
            rank = 10**9
        rows.append({
            "failure_type": str(row["failure_type"]),
            "hr1": 1.0 if rank <= 1 else 0.0,
            "hr3": 1.0 if rank <= 3 else 0.0,
            "hr5": 1.0 if rank <= 5 else 0.0,
        })
    if rows:
        out = pd.DataFrame(rows).groupby("failure_type", as_index=False)[["hr1", "hr3", "hr5"]].mean()
    else:
        out = pd.DataFrame(columns=["failure_type", "hr1", "hr3", "hr5"])
    if len(out) > 0:
        out[["hr1", "hr3", "hr5"]] = out[["hr1", "hr3", "hr5"]].round(3)
    return out


def run_one_dataset_modality(base_dir: Path, dataset: str, modality: str, retrain: bool = False, epochs: int = 50) -> pd.DataFrame:
    config_path = base_dir / "config" / f"{dataset}.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    if retrain:
        config["model_param"]["epochs"] = epochs

    cases = pd.read_csv(config["path"]["case_path"])
    train_samples, test_samples = load_samples(config["path"]["sample_dir"])

    metric_dim = int(config["feat_dim"]["metric"])
    trace_dim = int(config["feat_dim"]["trace"])
    log_dim = int(config["feat_dim"]["log"])
    total_dim = int(config["model_param"]["channel_dim"])

    use_m, use_t, use_l = MODALITIES[modality]
    mask = build_feature_mask(total_dim, metric_dim, trace_dim, log_dim, use_m, use_t, use_l)
    train_masked = mask_samples(train_samples, mask)
    test_masked = mask_samples(test_samples, mask)

    _, node_dict, type_hash, type_dict, channel_dict = hash_init(config["path"]["hash_dir"])

    model_path = base_dir / "res" / dataset / f"model_{modality}.pkl"
    default_model_path = base_dir / "res" / dataset / "model.pkl"

    if retrain:
        samples_for_train = train_masked if config["train_samples_num"] == "whole" else train_masked[: config["train_samples_num"]]
        model = train(samples_for_train, config["model_param"])
        save_pkl(model_path, model)
    else:
        if default_model_path.exists():
            model = load_pkl(default_model_path)
        elif model_path.exists():
            model = load_pkl(model_path)
        else:
            samples_for_train = train_masked if config["train_samples_num"] == "whole" else train_masked[: config["train_samples_num"]]
            model = train(samples_for_train, config["model_param"])
            save_pkl(model_path, model)

    downstream = copy.deepcopy(config["downstream_param"])
    if dataset == "gaia":
        downstream["RCL"]["split_ratio"] = 0.0
    if dataset == "tt":
        downstream["RCL"]["split_ratio"] = 0.0
    tmp_res, _ = diag_workflow(
        downstream,
        model,
        train_masked,
        test_masked,
        cases,
        ad_cases_label=[],
        node_dict=node_dict,
        type_hash=type_hash,
        type_dict=type_dict,
        channel_dict=channel_dict,
        workflow=["RCL"],
    )

    rank_df = tmp_res["RCL"]["rank_df"]
    hr_df = compute_hr_by_failure_type(rank_df)
    if dataset == "tt":
        all_types = sorted(cases["failure_type"].dropna().astype(str).unique().tolist())
        base = pd.DataFrame({"failure_type": all_types})
        hr_df = base.merge(hr_df, on="failure_type", how="left").fillna(0.0)
        hr_df[["hr1", "hr3", "hr5"]] = hr_df[["hr1", "hr3", "hr5"]].round(3)
    hr_df.insert(0, "dataset", dataset)
    hr_df.insert(1, "modality", modality)
    return hr_df


def build_summary(all_rows: pd.DataFrame) -> pd.DataFrame:
    pivot = all_rows.pivot_table(index=["dataset", "failure_type"], columns="modality", values=["hr1", "hr3", "hr5"], aggfunc="first")
    pivot = pivot.reset_index()

    rows: List[Dict[str, object]] = []
    for _, row in pivot.iterrows():
        dataset = row[("dataset", "")]
        failure_type = row[("failure_type", "")]
        for metric, tag in [("hr1", "HR@1"), ("hr3", "HR@3"), ("hr5", "HR@5")]:
            out = {"dataset": dataset, "failure_type": failure_type, "topk": tag}
            for m in MODALITIES.keys():
                val = row.get((metric, m), None)
                out[m] = "" if pd.isna(val) else f"{float(val):.3f}"
            rows.append(out)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(ART_SRC))
    parser.add_argument("--output", default="res/NewDataset_RQ1_style_summary.csv")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--modalities", default=",".join(MODALITIES.keys()))
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()
    ds = [x.strip() for x in args.datasets.split(",") if x.strip()]
    ms = [x.strip() for x in args.modalities.split(",") if x.strip()]
    frames = []
    for d in ds:
        for m in ms:
            print(f"[RUN] dataset={d} modality={m} retrain={args.retrain}")
            frames.append(run_one_dataset_modality(base_dir, d, m, retrain=args.retrain, epochs=args.epochs))

    all_rows = pd.concat(frames, ignore_index=True)
    summary = build_summary(all_rows)
    out_path = (base_dir / args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
