from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import os
import time
from pathlib import Path

import pandas as pd
import yaml

from analysis.tt_tml_reporting import generate_tt_tml_reports
from analysis.rq2_reporting import (
    build_rq2_row,
    compute_input_stats,
    load_fixed_hrk,
    write_inference_profile,
    write_metadata,
    write_rq2_csv,
)
from models import He_DGL
from tt_data_prep import prepare_tt_dataset
from public_function import deal_config
from transforms.events import fasttext_with_DA, sententce_embedding


DEFAULT_LAB_ID = "tt_tml_fullmodal"


def peak_rss_gb() -> float:
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        psapi = ctypes.WinDLL("Psapi.dll")
        kernel32 = ctypes.WinDLL("Kernel32.dll")
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        get_process_memory_info.restype = wintypes.BOOL
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ok = get_process_memory_info(
            get_current_process(),
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            return 0.0
        return counters.PeakWorkingSetSize / (1024 ** 3)

    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def locate_prediction_files(config: dict, lab_id: str) -> tuple[Path, Path]:
    save_root = Path(deal_config(config, "he_dgl")["save_dir"]) / str(lab_id)
    preds_dir = save_root / "preds"
    seed = config["he_dgl"]["seed"]
    instance_pred = preds_dir / f"multitask_seed{seed}_instance_pred_multi_v0.csv"
    anomaly_pred = preds_dir / f"multitask_seed{seed}_anomaly_pred_multi_v0.csv"
    return instance_pred, anomaly_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TT/TML RQ2 profiling and fill the result CSV.")
    parser.add_argument("--config", default="tt_config.yaml")
    parser.add_argument("--lab-id", default=DEFAULT_LAB_ID)
    parser.add_argument("--reuse-models", action="store_true", help="Reuse existing models and only rerun profiling/statistics.")
    parser.add_argument("--force-prepare", action="store_true")
    args = parser.parse_args()

    method_dir = Path(__file__).resolve().parents[2]
    project_root = method_dir / "runs" / "TT" / "TML"
    project_root.mkdir(parents=True, exist_ok=True)
    os.chdir(project_root)

    config_path = method_dir / "configs" / args.config
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["dataset"] != "tt":
        raise ValueError("run_tt_tml_rq2.py expects a TT config.")

    run_table_path = prepare_tt_dataset(project_root, config, force=args.force_prepare)
    labels = pd.read_csv(run_table_path, index_col=0)

    fasttext_config = deal_config(config, "fasttext")
    sentence_config = deal_config(config, "sentence_embedding")
    he_dgl_config = deal_config(config, "he_dgl")

    timings = {
        "t_preprocess_sec": 0.0,
        "t_train_sec": 0.0,
        "peak_rss_gb": 0.0,
        "cpu_time_sec": 0.0,
    }
    cpu_start = time.process_time()
    wall_start = time.perf_counter()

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

    instance_pred_path, anomaly_pred_path = locate_prediction_files(config, args.lab_id)
    reports_dir = project_root / "outputs" / "tt_tml"
    generate_tt_tml_reports(
        project_root=project_root,
        run_table_path=run_table_path,
        instance_pred_path=instance_pred_path,
        anomaly_pred_path=anomaly_pred_path,
        output_dir=reports_dir,
        config=config,
        lab_id=args.lab_id,
        executed_pipeline=not args.reuse_models,
        config_name=args.config,
    )

    rq2_dir = project_root / "outputs" / "rq2"
    rq2_dir.mkdir(parents=True, exist_ok=True)
    instance_names = config["he_dgl"]["nodes"].split()
    profile_path = write_inference_profile(profile_df, rq2_dir / "tt_tml_inference_profile.csv", instance_names)

    input_stats = compute_input_stats(project_root, config)
    performance_source_path = reports_dir / "overall_hrk_summary.csv"
    fixed_hrk = load_fixed_hrk(performance_source_path)
    rq2_row = build_rq2_row(config["he_dgl"]["seed"], timings, input_stats, profile_df, fixed_hrk, modality="TML", dataset_id="TT")
    result_csv_path = write_rq2_csv(rq2_row, rq2_dir / "tt_tml_rq2_results.csv")
    template_csv_path = write_rq2_csv(rq2_row, project_root / "rq2_experiment_results_template.csv")
    global_template_csv_path = write_rq2_csv(rq2_row, project_root.parent.parent / "RQ2" / "rq2_experiment_results_template.csv")
    metadata_path = write_metadata(
        rq2_dir / "tt_tml_rq2_metadata.json",
        lab_id=str(args.lab_id),
        timings={**timings, "total_wall_time_sec": total_wall_time},
        input_stats=input_stats,
        profile_path=profile_path,
        result_csv_path=result_csv_path,
        template_csv_path=template_csv_path,
        global_template_csv_path=global_template_csv_path,
        performance_source_path=performance_source_path,
        modality="TML",
        dataset_id="TT",
    )

    print("[rq2]")
    print(f"profile: {profile_path}")
    print(f"result_csv: {result_csv_path}")
    print(f"template_csv: {template_csv_path}")
    print(f"global_template_csv: {global_template_csv_path}")
    print(f"metadata: {metadata_path}")


if __name__ == "__main__":
    main()
