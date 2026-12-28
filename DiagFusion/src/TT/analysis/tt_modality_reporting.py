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
from analysis.tt_tml_reporting import _tt_metadata_extra


def generate_tt_modality_reports(
    project_root: Path,
    run_table_path: Path,
    instance_pred_path: Path,
    anomaly_pred_path: Path,
    output_dir: Path,
    config: dict,
    lab_id: str,
    executed_pipeline: bool,
    modality: str,
    source_model_dir: Path,
    protocol: str,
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
    combo_lower = modality.lower()
    instance_predictions_path = output_dir / f"tt_{combo_lower}_instance_predictions.csv"
    instance_predictions.to_csv(instance_predictions_path, index=False)

    anomaly_predictions = build_anomaly_predictions(run_table, raw_anomaly_predictions, anomaly_names)
    anomaly_predictions_path = output_dir / f"tt_{combo_lower}_anomaly_predictions.csv"
    anomaly_predictions.to_csv(anomaly_predictions_path, index=False)

    fault_type_summary = build_fault_type_summary(distribution_all, instance_predictions, len(instance_predictions), fault_type_order)
    fault_type_summary_path = output_dir / "fault_type_hrk_summary.csv"
    fault_type_summary.to_csv(fault_type_summary_path, index=False)

    overall_summary = build_overall_summary(instance_predictions, "TT", modality)
    overall_summary_path = output_dir / "overall_hrk_summary.csv"
    overall_summary.to_csv(overall_summary_path, index=False)

    extra = _tt_metadata_extra(run_table)
    extra["protocol"] = protocol
    metadata_path = write_metadata(
        output_dir / "run_metadata.json",
        dataset_id="TT",
        modality=modality,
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
            "service_model_source": str(source_model_dir / "service_model.pt"),
            "anomaly_type_model_source": str(source_model_dir / "anomaly_type_model.pt"),
        },
        extra=extra,
    )

    return {
        "fault_type_distribution_all": str(distribution_path),
        "instance_predictions": str(instance_predictions_path),
        "anomaly_predictions": str(anomaly_predictions_path),
        "fault_type_hrk_summary": str(fault_type_summary_path),
        "overall_hrk_summary": str(overall_summary_path),
        "run_metadata": str(metadata_path),
    }
