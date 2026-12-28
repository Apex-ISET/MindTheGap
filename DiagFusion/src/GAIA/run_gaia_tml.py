from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import yaml

from analysis.gaia_tml_reporting import generate_gaia_tml_reports
from models import He_DGL
from public_function import deal_config
from transforms.events import fasttext_with_DA, sententce_embedding


DEFAULT_LAB_ID = "gaia_tml_fullmodal"


def run_pipeline(config: dict, labels: pd.DataFrame, lab_id: str) -> None:
    print("[fasttext]")
    fasttext_with_DA.run_fasttext(deal_config(config, "fasttext"), labels)

    print("[sentence_embedding]")
    sententce_embedding.run_sentence_embedding(deal_config(config, "sentence_embedding"))

    print("[dgl]")
    He_DGL.UnircaLab(deal_config(config, "he_dgl")).do_lab(lab_id)


def locate_prediction_files(project_root: Path, config: dict, lab_id: str) -> tuple[Path, Path]:
    save_root = Path(deal_config(config, "he_dgl")["save_dir"]) / str(lab_id)
    preds_dir = save_root / "preds"
    seed = config["he_dgl"]["seed"]
    instance_pred = preds_dir / f"multitask_seed{seed}_instance_pred_multi_v0.csv"
    anomaly_pred = preds_dir / f"multitask_seed{seed}_anomaly_pred_multi_v0.csv"
    return instance_pred, anomaly_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GAIA full-modal DiagFusion and produce fault-type reports.")
    parser.add_argument("--config", default="gaia_config.yaml")
    parser.add_argument("--lab-id", default=DEFAULT_LAB_ID)
    parser.add_argument("--skip-pipeline", action="store_true", help="Reuse existing prediction files and only regenerate reports.")
    args = parser.parse_args()

    method_dir = Path(__file__).resolve().parents[2]
    project_root = method_dir / "runs" / "GAIA" / "TML"
    project_root.mkdir(parents=True, exist_ok=True)
    os.chdir(project_root)
    config_path = method_dir / "configs" / args.config
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.config != "gaia_config.yaml":
        raise ValueError("This runner is fixed to GAIA and expects gaia_config.yaml.")

    label_path = project_root / config["base_path"] / config["demo_path"] / config["label"] / config["he_dgl"]["run_table"]
    labels = pd.read_csv(label_path, index_col=0)

    if not args.skip_pipeline:
        run_pipeline(config, labels, args.lab_id)

    instance_pred_path, anomaly_pred_path = locate_prediction_files(project_root, config, args.lab_id)
    if not instance_pred_path.exists() or not anomaly_pred_path.exists():
        raise FileNotFoundError(
            "Prediction files were not found. "
            f"Expected {instance_pred_path} and {anomaly_pred_path}."
        )

    output_dir = project_root / "outputs" / "gaia_tml"
    report_paths = generate_gaia_tml_reports(
        project_root=project_root,
        run_table_path=label_path,
        instance_pred_path=instance_pred_path,
        anomaly_pred_path=anomaly_pred_path,
        output_dir=output_dir,
        config=config,
        lab_id=args.lab_id,
        executed_pipeline=not args.skip_pipeline,
    )

    print("[reports]")
    for name, path in report_paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
