from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import resource
import yaml

from analysis.rq2_reporting import (
    build_rq2_row,
    compute_input_stats,
    load_fixed_hrk,
    write_inference_profile,
    write_metadata,
    write_rq2_csv,
)
from models import He_DGL
from public_function import deal_config
from transforms.events import fasttext_with_DA, sententce_embedding


DEFAULT_LAB_ID = "gaia_tml_rq2"


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GAIA/TML RQ2 cost profiling and fill the result CSV.")
    parser.add_argument("--config", default="gaia_config.yaml")
    parser.add_argument("--lab-id", default=DEFAULT_LAB_ID)
    parser.add_argument("--reuse-models", action="store_true", help="Reuse existing models and only rerun profiling/statistics.")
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

    fasttext_config = deal_config(config, "fasttext")
    sentence_config = deal_config(config, "sentence_embedding")
    he_dgl_config = deal_config(config, "he_dgl")
    label_path = project_root / config["base_path"] / config["demo_path"] / config["label"] / config["he_dgl"]["run_table"]

    timings = {
        "t_preprocess_sec": 0.0,
        "t_train_sec": 0.0,
        "peak_rss_gb": 0.0,
        "cpu_time_sec": 0.0,
    }
    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    labels = None
    if not args.reuse_models:
        import pandas as pd

        labels = pd.read_csv(label_path, index_col=0)

    lab = He_DGL.UnircaLab(he_dgl_config)
    lab_save_dir = Path(he_dgl_config["save_dir"]) / str(args.lab_id)

    if not args.reuse_models:
        preprocess_start = time.perf_counter()
        fasttext_with_DA.run_fasttext(fasttext_config, labels)
        sententce_embedding.run_sentence_embedding(sentence_config)
        lab.prepare_lab(args.lab_id)
        timings["t_preprocess_sec"] = time.perf_counter() - preprocess_start

        train_start = time.perf_counter()
        model_ts, model_ta = lab.train_multitask_models()
        timings["t_train_sec"] = time.perf_counter() - train_start
    else:
        if not lab_save_dir.exists():
            raise FileNotFoundError(f"Missing lab directory for reuse: {lab_save_dir}")
        lab.config["save_dir"] = str(lab_save_dir)
        model_ts, model_ta = lab.load_multitask_models()

    lab.evaluate_multitask(model_ts, model_ta)

    profile_df = lab.profile_multitask_inference(model_ts, model_ta)
    timings["peak_rss_gb"] = peak_rss_gb()
    timings["cpu_time_sec"] = time.process_time() - cpu_start
    total_wall_time = time.perf_counter() - wall_start

    outputs_dir = project_root / "outputs" / "rq2"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    instance_names = config["he_dgl"]["nodes"].split()
    profile_path = write_inference_profile(profile_df, outputs_dir / "inference_profile.csv", instance_names)

    input_stats = compute_input_stats(project_root, config)
    performance_source_path = project_root / "outputs" / "gaia_tml" / "overall_hrk_summary.csv"
    fixed_hrk = load_fixed_hrk(performance_source_path)
    rq2_row = build_rq2_row(config["he_dgl"]["seed"], timings, input_stats, profile_df, fixed_hrk)
    result_csv_path = write_rq2_csv(rq2_row, outputs_dir / "gaia_tml_rq2_results.csv")
    template_csv_path = write_rq2_csv(rq2_row, project_root / "rq2_experiment_results_template.csv")
    metadata_path = write_metadata(
        outputs_dir / "run_metadata.json",
        lab_id=str(args.lab_id),
        timings={**timings, "total_wall_time_sec": total_wall_time},
        input_stats=input_stats,
        profile_path=profile_path,
        result_csv_path=result_csv_path,
        template_csv_path=template_csv_path,
        performance_source_path=performance_source_path,
    )

    print("[rq2]")
    print(f"profile: {profile_path}")
    print(f"result_csv: {result_csv_path}")
    print(f"template_csv: {template_csv_path}")
    print(f"metadata: {metadata_path}")


if __name__ == "__main__":
    main()
