from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd


def normalize_anomaly_type(value: str) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().strip("[]")


def get_fault_type_order(config: dict) -> List[str]:
    return [str(item) for item in config["fault_type_order"]]


def get_instance_names(config: dict) -> List[str]:
    return config["he_dgl"]["nodes"].split()


def get_anomaly_names(run_table: pd.DataFrame) -> List[str]:
    return sorted(run_table["anomaly_type"].astype(str).unique().tolist())


def add_hit_columns(df: pd.DataFrame) -> pd.DataFrame:
    top_columns = ["Top1", "Top2", "Top3", "Top4", "Top5"]
    df["hit@1"] = df["GroundTruth"].eq(df["Top1"]).astype(int)
    df["hit@3"] = df.apply(lambda row: int(row["GroundTruth"] in [row[col] for col in top_columns[:3]]), axis=1)
    df["hit@5"] = df.apply(lambda row: int(row["GroundTruth"] in [row[col] for col in top_columns]), axis=1)
    return df


def build_distribution(run_table: pd.DataFrame, fault_type_order: List[str]) -> pd.DataFrame:
    normalized = run_table["anomaly_type"].map(normalize_anomaly_type)
    counts = normalized.value_counts().to_dict()
    total = len(run_table)
    rows = []
    for fault_type in fault_type_order:
        count = counts.get(fault_type, 0)
        rows.append(
            {
                "fault_type": fault_type,
                "count": count,
                "ratio_in_all_cases": count / total if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_instance_predictions(
    run_table: pd.DataFrame,
    instance_predictions: pd.DataFrame,
    instance_names: List[str],
) -> pd.DataFrame:
    enriched = instance_predictions.copy()
    enriched.index = enriched.index.astype(int)
    meta = run_table.loc[enriched.index].copy()
    meta["anomaly_type_normalized"] = meta["anomaly_type"].map(normalize_anomaly_type)

    top_columns = ["Top1", "Top2", "Top3", "Top4", "Top5", "GroundTruth"]
    for column in top_columns:
        enriched[column] = enriched[column].astype(int)
        enriched[f"{column}_name"] = enriched[column].map(lambda idx: instance_names[idx])

    enriched = add_hit_columns(enriched)
    return pd.DataFrame(
        {
            "case_index": enriched.index,
            "service": meta["service"].values,
            "instance": meta["instance"].values,
            "anomaly_type": meta["anomaly_type"].values,
            "anomaly_type_normalized": meta["anomaly_type_normalized"].values,
            "Top1": enriched["Top1_name"].values,
            "Top2": enriched["Top2_name"].values,
            "Top3": enriched["Top3_name"].values,
            "Top4": enriched["Top4_name"].values,
            "Top5": enriched["Top5_name"].values,
            "GroundTruth": enriched["GroundTruth_name"].values,
            "hit@1": enriched["hit@1"].values,
            "hit@3": enriched["hit@3"].values,
            "hit@5": enriched["hit@5"].values,
        }
    )


def build_anomaly_predictions(
    run_table: pd.DataFrame,
    anomaly_predictions: pd.DataFrame,
    anomaly_names: List[str],
) -> pd.DataFrame:
    enriched = anomaly_predictions.copy()
    enriched.index = enriched.index.astype(int)
    meta = run_table.loc[enriched.index].copy()
    meta["anomaly_type_normalized"] = meta["anomaly_type"].map(normalize_anomaly_type)

    enriched["Pred"] = enriched["Pred"].astype(int)
    enriched["GroundTruth"] = enriched["GroundTruth"].astype(int)
    enriched["pred_anomaly_type"] = enriched["Pred"].map(lambda idx: anomaly_names[idx])
    enriched["groundtruth_anomaly_type"] = enriched["GroundTruth"].map(lambda idx: anomaly_names[idx])

    return pd.DataFrame(
        {
            "case_index": enriched.index,
            "service": meta["service"].values,
            "instance": meta["instance"].values,
            "anomaly_type": meta["anomaly_type"].values,
            "anomaly_type_normalized": meta["anomaly_type_normalized"].values,
            "pred_anomaly_type": enriched["pred_anomaly_type"].values,
            "groundtruth_anomaly_type": enriched["groundtruth_anomaly_type"].values,
            "correct": enriched["pred_anomaly_type"].eq(enriched["groundtruth_anomaly_type"]).astype(int).values,
        }
    )


def build_fault_type_summary(
    distribution_all: pd.DataFrame,
    instance_predictions: pd.DataFrame,
    test_case_count: int,
    fault_type_order: List[str],
) -> pd.DataFrame:
    distribution_map: Dict[str, Dict[str, float]] = {
        row["fault_type"]: {
            "count": row["count"],
            "ratio_in_all_cases": row["ratio_in_all_cases"],
        }
        for _, row in distribution_all.iterrows()
    }

    rows = []
    grouped = instance_predictions.groupby("anomaly_type_normalized", sort=False)
    for fault_type in fault_type_order:
        group = grouped.get_group(fault_type) if fault_type in grouped.groups else pd.DataFrame()
        support = len(group)
        rows.append(
            {
                "fault_type": fault_type,
                "count_in_all_cases": distribution_map.get(fault_type, {}).get("count", 0),
                "support": support,
                "ratio_in_all_cases": distribution_map.get(fault_type, {}).get("ratio_in_all_cases", 0.0),
                "ratio_in_test_cases": support / test_case_count if test_case_count else 0.0,
                "HR@1": group["hit@1"].mean() if support else 0.0,
                "HR@3": group["hit@3"].mean() if support else 0.0,
                "HR@5": group["hit@5"].mean() if support else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_overall_summary(instance_predictions: pd.DataFrame, dataset_id: str, modality: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": dataset_id,
                "modality": modality,
                "test_case_count": len(instance_predictions),
                "HR@1": instance_predictions["hit@1"].mean() if len(instance_predictions) else 0.0,
                "HR@3": instance_predictions["hit@3"].mean() if len(instance_predictions) else 0.0,
                "HR@5": instance_predictions["hit@5"].mean() if len(instance_predictions) else 0.0,
            }
        ]
    )


def write_metadata(
    output_path: Path,
    dataset_id: str,
    modality: str,
    config_name: str,
    lab_id: str,
    executed_pipeline: bool,
    project_root: Path,
    run_table_path: Path,
    instance_pred_path: Path,
    anomaly_pred_path: Path,
    reports: Dict[str, str],
    models: Dict[str, str],
    extra: Dict[str, str] | None = None,
) -> Path:
    metadata = {
        "dataset": dataset_id,
        "modality": modality,
        "config_name": config_name,
        "lab_id": str(lab_id),
        "executed_pipeline": executed_pipeline,
        "project_root": str(project_root),
        "run_table": str(run_table_path),
        "instance_prediction_source": str(instance_pred_path),
        "anomaly_prediction_source": str(anomaly_pred_path),
        "reports": reports,
        "models": models,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    if extra:
        metadata.update(extra)
    output_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
