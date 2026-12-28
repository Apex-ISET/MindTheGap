from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from analysis.ob_reporting_utils import (
    build_anomaly_predictions,
    build_distribution,
    build_fault_type_summary,
    build_instance_predictions,
    build_overall_summary,
    get_anomaly_names,
    get_fault_type_order,
    get_instance_names,
    write_metadata,
)


def _tt_metadata_extra(run_table: pd.DataFrame) -> dict:
    train = run_table[run_table["data_type"] == "train"]
    test = run_table[run_table["data_type"] == "test"]
    seen = sorted(train["anomaly_type"].astype(str).unique().tolist())
    all_types = sorted(run_table["anomaly_type"].astype(str).unique().tolist())
    unseen = sorted(set(all_types) - set(seen))
    return {
        "train_case_count": int(len(train)),
        "test_case_count": int(len(test)),
        "train_fault_types_seen": seen,
        "train_fault_types_unseen": unseen,
    }


def generate_tt_tml_reports(
    project_root: Path,
    run_table_path: Path,
    instance_pred_path: Path,
    anomaly_pred_path: Path,
    output_dir: Path,
    config: dict,
    lab_id: str,
    executed_pipeline: bool,
    config_name: str = "tt_config.yaml",
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)

    run_table = pd.read_csv(run_table_path, index_col=0)
    fault_type_order = get_fault_type_order(config)
    distribution_all = build_distribution(run_table, fault_type_order)
    distribution_path = output_dir / "fault_type_distribution_all.csv"
    distribution_all.to_csv(distribution_path, index=False)

    raw_instance_predictions = pd.read_csv(instance_pred_path, index_col=0)
    raw_anomaly_predictions = pd.read_csv(anomaly_pred_path, index_col=0)
    instance_names = get_instance_names(config)
    anomaly_names = get_anomaly_names(run_table)

    instance_predictions = build_instance_predictions(run_table, raw_instance_predictions, instance_names)
    instance_predictions_path = output_dir / "tt_tml_instance_predictions.csv"
    instance_predictions.to_csv(instance_predictions_path, index=False)

    anomaly_predictions = build_anomaly_predictions(run_table, raw_anomaly_predictions, anomaly_names)
    anomaly_predictions_path = output_dir / "tt_tml_anomaly_predictions.csv"
    anomaly_predictions.to_csv(anomaly_predictions_path, index=False)

    fault_type_summary = build_fault_type_summary(distribution_all, instance_predictions, len(instance_predictions), fault_type_order)
    fault_type_summary_path = output_dir / "fault_type_hrk_summary.csv"
    fault_type_summary.to_csv(fault_type_summary_path, index=False)

    overall_summary = build_overall_summary(instance_predictions, "TT", "TML")
    overall_summary_path = output_dir / "overall_hrk_summary.csv"
    overall_summary.to_csv(overall_summary_path, index=False)

    metadata_path = write_metadata(
        output_dir / "run_metadata.json",
        dataset_id="TT",
        modality="TML",
        config_name=config_name,
        lab_id=lab_id,
        executed_pipeline=executed_pipeline,
        project_root=project_root,
        run_table_path=run_table_path,
        instance_pred_path=instance_pred_path,
        anomaly_pred_path=anomaly_pred_path,
        reports={
            "fault_type_distribution_all": str(distribution_path),
            "instance_predictions": str(instance_predictions_path),
            "anomaly_predictions": str(anomaly_predictions_path),
            "fault_type_hrk_summary": str(fault_type_summary_path),
            "overall_hrk_summary": str(overall_summary_path),
        },
        models={
            "service_model": str(instance_pred_path.parent.parent / "service_model.pt"),
            "anomaly_type_model": str(anomaly_pred_path.parent.parent / "anomaly_type_model.pt"),
        },
        extra=_tt_metadata_extra(run_table),
    )

    return {
        "fault_type_distribution_all": str(distribution_path),
        "instance_predictions": str(instance_predictions_path),
        "anomaly_predictions": str(anomaly_predictions_path),
        "fault_type_hrk_summary": str(fault_type_summary_path),
        "overall_hrk_summary": str(overall_summary_path),
        "run_metadata": str(metadata_path),
    }
