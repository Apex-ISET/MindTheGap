from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd


FAULT_TYPE_ORDER = [
    "login failure",
    "memory_anomalies",
    "file moving program",
    "normal memory freed label",
    "access permission denied exception",
]


def normalize_anomaly_type(value: str) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().strip("[]")


def _get_instance_names(config: dict) -> List[str]:
    return config["he_dgl"]["nodes"].split()


def _get_anomaly_names(run_table: pd.DataFrame) -> List[str]:
    return sorted(run_table["anomaly_type"].astype(str).unique().tolist())


def _add_hit_columns(df: pd.DataFrame) -> pd.DataFrame:
    top_columns = ["Top1", "Top2", "Top3", "Top4", "Top5"]
    df["hit@1"] = df["GroundTruth"].eq(df["Top1"]).astype(int)
    df["hit@3"] = df.apply(lambda row: int(row["GroundTruth"] in [row[col] for col in top_columns[:3]]), axis=1)
    df["hit@5"] = df.apply(lambda row: int(row["GroundTruth"] in [row[col] for col in top_columns]), axis=1)
    return df


def _build_distribution(run_table: pd.DataFrame) -> pd.DataFrame:
    normalized = run_table["anomaly_type"].map(normalize_anomaly_type)
    counts = normalized.value_counts().to_dict()
    total = len(run_table)
    rows = []
    for fault_type in FAULT_TYPE_ORDER:
        count = counts.get(fault_type, 0)
        rows.append(
            {
                "fault_type": fault_type,
                "count": count,
                "ratio_in_all_cases": count / total if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _build_instance_predictions(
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

    enriched = _add_hit_columns(enriched)
    result = pd.DataFrame(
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
    return result


def _build_anomaly_predictions(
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


def _build_fault_type_summary(
    distribution_all: pd.DataFrame,
    instance_predictions: pd.DataFrame,
    test_case_count: int,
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
    for fault_type in FAULT_TYPE_ORDER:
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


def _build_overall_summary(instance_predictions: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": "GAIA",
                "modality": "TML",
                "test_case_count": len(instance_predictions),
                "HR@1": instance_predictions["hit@1"].mean() if len(instance_predictions) else 0.0,
                "HR@3": instance_predictions["hit@3"].mean() if len(instance_predictions) else 0.0,
                "HR@5": instance_predictions["hit@5"].mean() if len(instance_predictions) else 0.0,
            }
        ]
    )


def generate_gaia_tml_reports(
    project_root: Path,
    run_table_path: Path,
    instance_pred_path: Path,
    anomaly_pred_path: Path,
    output_dir: Path,
    config: dict,
    lab_id: str,
    executed_pipeline: bool,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)

    run_table = pd.read_csv(run_table_path, index_col=0)
    distribution_all = _build_distribution(run_table)
    distribution_path = output_dir / "fault_type_distribution_all.csv"
    distribution_all.to_csv(distribution_path, index=False)

    raw_instance_predictions = pd.read_csv(instance_pred_path, index_col=0)
    raw_anomaly_predictions = pd.read_csv(anomaly_pred_path, index_col=0)
    instance_names = _get_instance_names(config)
    anomaly_names = _get_anomaly_names(run_table)

    instance_predictions = _build_instance_predictions(run_table, raw_instance_predictions, instance_names)
    instance_predictions_path = output_dir / "gaia_tml_instance_predictions.csv"
    instance_predictions.to_csv(instance_predictions_path, index=False)

    anomaly_predictions = _build_anomaly_predictions(run_table, raw_anomaly_predictions, anomaly_names)
    anomaly_predictions_path = output_dir / "gaia_tml_anomaly_predictions.csv"
    anomaly_predictions.to_csv(anomaly_predictions_path, index=False)

    fault_type_summary = _build_fault_type_summary(distribution_all, instance_predictions, len(instance_predictions))
    fault_type_summary_path = output_dir / "fault_type_hrk_summary.csv"
    fault_type_summary.to_csv(fault_type_summary_path, index=False)

    overall_summary = _build_overall_summary(instance_predictions)
    overall_summary_path = output_dir / "overall_hrk_summary.csv"
    overall_summary.to_csv(overall_summary_path, index=False)

    metadata = {
        "dataset": "GAIA",
        "modality": "TML",
        "config_name": "gaia_config.yaml",
        "lab_id": str(lab_id),
        "executed_pipeline": executed_pipeline,
        "project_root": str(project_root),
        "run_table": str(run_table_path),
        "instance_prediction_source": str(instance_pred_path),
        "anomaly_prediction_source": str(anomaly_pred_path),
        "reports": {
            "fault_type_distribution_all": str(distribution_path),
            "gaia_tml_instance_predictions": str(instance_predictions_path),
            "gaia_tml_anomaly_predictions": str(anomaly_predictions_path),
            "fault_type_hrk_summary": str(fault_type_summary_path),
            "overall_hrk_summary": str(overall_summary_path),
        },
        "models": {
            "service_model": str(instance_pred_path.parent.parent / "service_model.pt"),
            "anomaly_type_model": str(anomaly_pred_path.parent.parent / "anomaly_type_model.pt"),
        },
        "rq2_feasibility": "可行，但需要后续增加计时、内存峰值、推理时延和模态规模统计埋点",
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "fault_type_distribution_all": str(distribution_path),
        "gaia_tml_instance_predictions": str(instance_predictions_path),
        "gaia_tml_anomaly_predictions": str(anomaly_predictions_path),
        "fault_type_hrk_summary": str(fault_type_summary_path),
        "overall_hrk_summary": str(overall_summary_path),
        "run_metadata": str(metadata_path),
    }
