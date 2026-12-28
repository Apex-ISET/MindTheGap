from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import yaml

from analysis.ob_tml_reporting import generate_ob_tml_reports
from models import He_DGL
from ob_data_prep import prepare_ob_dataset
from public_function import deal_config
from transforms.events import fasttext_with_DA, sententce_embedding


DEFAULT_LAB_ID = "ob_tml_fullmodal"


def run_pipeline(config: dict, labels: pd.DataFrame, lab_id: str) -> None:
    print("[prepare]")
    fasttext_with_DA.run_fasttext(deal_config(config, "fasttext"), labels)

    print("[sentence_embedding]")
    sententce_embedding.run_sentence_embedding(deal_config(config, "sentence_embedding"))

    print("[dgl]")
    He_DGL.UnircaLab(deal_config(config, "he_dgl")).do_lab(lab_id)


def locate_prediction_files(config: dict, lab_id: str) -> tuple[Path, Path]:
    save_root = Path(deal_config(config, "he_dgl")["save_dir"]) / str(lab_id)
    preds_dir = save_root / "preds"
    seed = config["he_dgl"]["seed"]
    instance_pred = preds_dir / f"multitask_seed{seed}_instance_pred_multi_v0.csv"
    anomaly_pred = preds_dir / f"multitask_seed{seed}_anomaly_pred_multi_v0.csv"
    return instance_pred, anomaly_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OB full-modal DiagFusion and generate reports.")
    parser.add_argument("--config", default="ob_config.yaml")
    parser.add_argument("--lab-id", default=DEFAULT_LAB_ID)
    parser.add_argument("--skip-pipeline", action="store_true", help="Reuse existing predictions and regenerate reports only.")
    parser.add_argument("--force-prepare", action="store_true", help="Rebuild OB run_table and parse payload.")
    args = parser.parse_args()

    method_dir = Path(__file__).resolve().parents[2]
    project_root = method_dir / "runs" / "OB" / "TML"
    project_root.mkdir(parents=True, exist_ok=True)
    os.chdir(project_root)

    config_path = method_dir / "configs" / args.config
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["dataset"] != "ob":
        raise ValueError("run_ob_tml.py expects an OB config.")

    run_table_path = prepare_ob_dataset(project_root, config, force=args.force_prepare)
    labels = pd.read_csv(run_table_path, index_col=0)

    if not args.skip_pipeline:
        run_pipeline(config, labels, args.lab_id)

    instance_pred_path, anomaly_pred_path = locate_prediction_files(config, args.lab_id)
    if not instance_pred_path.exists() or not anomaly_pred_path.exists():
        raise FileNotFoundError(
            "Prediction files were not found. "
            f"Expected {instance_pred_path} and {anomaly_pred_path}."
        )

    output_dir = project_root / "outputs" / "ob_tml"
    report_paths = generate_ob_tml_reports(
        project_root=project_root,
        run_table_path=run_table_path,
        instance_pred_path=instance_pred_path,
        anomaly_pred_path=anomaly_pred_path,
        output_dir=output_dir,
        config=config,
        lab_id=args.lab_id,
        executed_pipeline=not args.skip_pipeline,
        config_name=args.config,
    )

    print("[reports]")
    for name, path in report_paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
