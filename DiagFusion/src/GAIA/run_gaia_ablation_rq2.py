from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from analysis.rq2_reporting import compute_input_stats, write_rq2_csv
from models import He_DGL
from public_function import deal_config
from run_gaia_ablation import (
    MODALITY_RULES,
    build_ablated_parse,
    build_ablated_test_txt,
)
from transforms.events import sententce_embedding


def compute_top5_truncated_mrr(instance_predictions_path: Path) -> float:
    with instance_predictions_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    reciprocal_ranks = []
    for row in rows:
        truth = row["GroundTruth"]
        rank = 0
        for idx, col in enumerate(["Top1", "Top2", "Top3", "Top4", "Top5"], start=1):
            if row[col] == truth:
                rank = idx
                break
        reciprocal_ranks.append(0.0 if rank == 0 else 1.0 / rank)
    return sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0


def measure_ablation_preprocess(
    project_root: Path,
    config: dict,
    combo: str,
) -> float:
    combo_lower = combo.lower()
    rule = MODALITY_RULES[combo]
    label_dir = project_root / config["base_path"] / config["demo_path"] / config["label"]
    label_path = label_dir / config["he_dgl"]["run_table"]
    run_table = pd.read_csv(label_path, index_col=0)
    test_indices = {str(idx) for idx in run_table[run_table["data_type"] == "test"].index.tolist()}

    source_parse_path = label_dir / config["parse"]["save_path"]
    source_train_txt = label_dir / config["fasttext"]["train_path"]
    source_test_txt = label_dir / config["fasttext"]["test_path"]
    source_event_embedding = label_dir / config["fasttext"]["save_path"]

    ablated_parse_path = label_dir / "parse" / f"stratification_texts_{combo_lower}.pkl"
    ablated_test_path = label_dir / "fasttext" / "temp" / f"test_{combo_lower}.txt"
    ablated_sentence_path = label_dir / f"sentence_embedding_{combo_lower}.pkl"

    start = time.perf_counter()
    build_ablated_parse(source_parse_path, ablated_parse_path, test_indices, rule)
    build_ablated_test_txt(source_test_txt, ablated_test_path, rule)

    sentence_config = deal_config(config, "sentence_embedding")
    sentence_config["train_path"] = str(source_train_txt)
    sentence_config["test_path"] = str(ablated_test_path)
    sentence_config["source_path"] = str(source_event_embedding)
    sentence_config["save_path"] = str(ablated_sentence_path)
    sententce_embedding.run_sentence_embedding(sentence_config)

    he_dgl_config = deal_config(config, "he_dgl")
    he_dgl_config["Xs"] = ablated_sentence_path.name
    he_dgl_config["text_path"] = str(ablated_parse_path)
    lab = He_DGL.UnircaLab(he_dgl_config)
    lab.prepare_lab(f"gaia_{combo_lower}_ablation")
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical GAIA TL/ML only. This reuses TML latency and resource values.")
    parser.add_argument("--config", default="gaia_config.yaml")
    parser.add_argument("--modality", required=True, choices=["TL", "ML"])
    args = parser.parse_args()

    method_dir = Path(__file__).resolve().parents[2]
    project_root = method_dir / "runs" / "GAIA" / "TML"
    project_root.mkdir(parents=True, exist_ok=True)
    os.chdir(project_root)
    combo = args.modality.upper()
    combo_lower = combo.lower()

    config_path = method_dir / "configs" / args.config
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    baseline_rq2_path = project_root / "outputs" / "rq2" / "gaia_tml_rq2_results.csv"
    overall_path = project_root / "outputs" / f"gaia_{combo_lower}" / "overall_hrk_summary.csv"
    instance_predictions_path = project_root / "outputs" / f"gaia_{combo_lower}" / f"gaia_{combo_lower}_instance_predictions.csv"
    if not overall_path.exists() or not instance_predictions_path.exists():
        raise FileNotFoundError("Expected ablation reports were not found; run run_gaia_ablation.py first.")

    baseline_row = pd.read_csv(baseline_rq2_path).iloc[0].to_dict()
    overall_row = pd.read_csv(overall_path).iloc[0].to_dict()
    preprocess_sec = measure_ablation_preprocess(project_root, config, combo)
    input_stats = compute_input_stats(project_root, config)

    baseline_row["modality"] = combo
    baseline_row["t_preprocess_sec"] = round(preprocess_sec, 6)
    baseline_row["t_train_sec"] = 0.0
    baseline_row["mrr"] = round(compute_top5_truncated_mrr(instance_predictions_path), 6)
    baseline_row["top1"] = round(float(overall_row["HR@1"]), 6)
    baseline_row["top3"] = round(float(overall_row["HR@3"]), 6)
    baseline_row["top5"] = round(float(overall_row["HR@5"]), 6)
    baseline_row["size_gb"] = input_stats["size_gb"]
    baseline_row["n_records"] = input_stats["n_records"]
    baseline_row["metrics_active_series"] = input_stats["metrics_active_series"]
    baseline_row["logs_template_count"] = input_stats["logs_template_count"]
    baseline_row["traces_avg_spans_per_trace"] = input_stats["traces_avg_spans_per_trace"]

    rq2_dir = project_root / "outputs" / "legacy_rq2"
    rq2_dir.mkdir(parents=True, exist_ok=True)
    result_csv_path = write_rq2_csv(baseline_row, rq2_dir / f"gaia_{combo_lower}_rq2_results.csv")
    template_csv_path = write_rq2_csv(baseline_row, rq2_dir / "rq2_experiment_results_template.csv")

    metadata = {
        "dataset": "GAIA",
        "modality": combo,
        "baseline_rq2_source": str(baseline_rq2_path),
        "performance_source_path": str(overall_path),
        "instance_prediction_source_path": str(instance_predictions_path),
        "notes": "Latency/resource fields are reused from the local copied TML RQ2 baseline. t_preprocess_sec is measured for the ablation preprocessing path. t_train_sec is fixed to 0 because the full-modal model is reused. mrr is computed as top5-truncated reciprocal rank from the ablation instance predictions.",
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "result_csv_path": str(result_csv_path),
        "template_csv_path": str(template_csv_path),
    }
    metadata_path = rq2_dir / f"gaia_{combo_lower}_rq2_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"result_csv: {result_csv_path}")
    print(f"template_csv: {template_csv_path}")
    print(f"metadata: {metadata_path}")


if __name__ == "__main__":
    main()
