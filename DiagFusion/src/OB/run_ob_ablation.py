from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import yaml

from analysis.ob_modality_reporting import generate_ob_modality_reports
from analysis.rq2_reporting import (
    build_rq2_row,
    compute_input_stats,
    load_fixed_hrk,
    write_inference_profile,
    write_metadata,
    write_rq2_csv,
)
from models import He_DGL
from ob_data_prep import prepare_ob_dataset
from public_function import deal_config, load as load_pkl, save as save_pkl
from transforms.events import sententce_embedding


MODALITY_RULES = {
    "TM": {"remove_trace": False, "remove_log": True, "remove_metric": False},
    "TL": {"remove_trace": False, "remove_log": False, "remove_metric": True},
    "ML": {"remove_trace": True, "remove_log": False, "remove_metric": False},
    "T": {"remove_trace": False, "remove_log": True, "remove_metric": True},
    "M": {"remove_trace": True, "remove_log": True, "remove_metric": False},
    "L": {"remove_trace": True, "remove_log": False, "remove_metric": True},
}

ZERO_TOKENS = {
    "log": "log_zero",
    "metric": "metric_zero",
    "trace": "trace_zero",
}

FULLMODAL_LAB_ID = "ob_tml_fullmodal"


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


def identify_modality(token: str) -> str:
    if token.startswith("__label__"):
        return "label"
    if token.startswith("logtmpl_") or token == ZERO_TOKENS["log"]:
        return "log"
    if token.startswith("metric_") or token == ZERO_TOKENS["metric"]:
        return "metric"
    if token.startswith("traceop_") or token.startswith("traceedge_") or token == ZERO_TOKENS["trace"]:
        return "trace"
    return "unknown"


def ablate_text(text: str, rule: dict[str, bool]) -> str:
    processed = []
    for token in text.split():
        modality = identify_modality(token)
        if modality in ("log", "metric", "trace") and rule[f"remove_{modality}"]:
            processed.append(ZERO_TOKENS[modality])
        else:
            processed.append(token)
    return " ".join(processed)


def build_ablated_parse(source_path: Path, target_path: Path, test_indices: set[str], rule: dict[str, bool]) -> Path:
    source = load_pkl(str(source_path))
    processed = {}
    for case_id, case_data in source.items():
        case_key = str(case_id)
        processed[case_key] = {}
        for service_key, text in case_data.items():
            if case_key in test_indices:
                processed[case_key][service_key] = ablate_text(text, rule)
            else:
                processed[case_key][service_key] = text
    save_pkl(str(target_path), processed)
    return target_path


def build_ablated_test_txt(source_path: Path, target_path: Path, rule: dict[str, bool]) -> Path:
    output_lines = []
    with source_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            text, label = line.split("\t", 1)
            output_lines.append(f"{ablate_text(text, rule)}\t{label}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text("\n".join(output_lines), encoding="utf-8")
    return target_path


def copy_fullmodal_models(source_dir: Path, target_dir: Path) -> None:
    for name in ["service_model.pt", "anomaly_type_model.pt"]:
        shutil.copy2(source_dir / name, target_dir / name)


def resolve_fullmodal_root(project_root: Path) -> Path:
    return project_root if project_root.name.upper() == "TML" else project_root.parent / "TML"


def resolve_default_modality(project_root: Path) -> str | None:
    name = project_root.name.upper()
    return name if name in MODALITY_RULES else None


def run_ablation(project_root: Path, config: dict, config_name: str, combo: str, lab_id: str | None = None) -> dict:
    combo = combo.upper()
    combo_lower = combo.lower()
    lab_id = lab_id or f"ob_{combo_lower}_ablation"
    rule = MODALITY_RULES[combo]

    source_root = resolve_fullmodal_root(project_root)
    prepare_ob_dataset(source_root, config, force=False)
    run_table_path = prepare_ob_dataset(project_root, config, force=False)

    current_label_dir = project_root / config["base_path"] / config["demo_path"] / config["label"]
    source_label_dir = source_root / config["base_path"] / config["demo_path"] / config["label"]
    run_table = pd.read_csv(run_table_path, index_col=0)
    test_indices = {str(idx) for idx in run_table[run_table["data_type"] == "test"].index.tolist()}

    source_parse_path = source_label_dir / config["parse"]["save_path"]
    source_train_txt = source_label_dir / config["fasttext"]["train_path"]
    source_test_txt = source_label_dir / config["fasttext"]["test_path"]
    source_event_embedding = source_label_dir / config["fasttext"]["save_path"]
    source_model_dir = source_label_dir / config["he_dgl"]["save_dir"] / FULLMODAL_LAB_ID

    if not source_model_dir.exists():
        raise FileNotFoundError(
            "Missing OB/TML full-modal models. "
            f"Expected {source_model_dir}. Run run_ob_tml.py in OB/TML first."
        )

    ablated_parse_path = current_label_dir / "parse" / f"stratification_texts_{combo_lower}.pkl"
    ablated_test_path = current_label_dir / "fasttext" / "temp" / f"test_{combo_lower}.txt"
    ablated_sentence_path = current_label_dir / f"sentence_embedding_{combo_lower}.pkl"

    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    preprocess_start = time.perf_counter()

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
    lab.prepare_lab(lab_id)
    timings = {
        "t_preprocess_sec": time.perf_counter() - preprocess_start,
        "t_train_sec": 0.0,
        "peak_rss_gb": 0.0,
        "cpu_time_sec": 0.0,
    }

    copy_fullmodal_models(source_model_dir, Path(lab.config["save_dir"]))
    model_ts, model_ta = lab.load_multitask_models_from(source_model_dir)
    lab.evaluate_multitask(model_ts, model_ta)
    profile_df = lab.profile_multitask_inference(model_ts, model_ta)

    timings["peak_rss_gb"] = peak_rss_gb()
    timings["cpu_time_sec"] = time.process_time() - cpu_start
    total_wall_time = time.perf_counter() - wall_start

    preds_dir = Path(lab.config["save_dir"]) / "preds"
    seed = config["he_dgl"]["seed"]
    instance_pred_path = preds_dir / f"multitask_seed{seed}_instance_pred_multi_v0.csv"
    anomaly_pred_path = preds_dir / f"multitask_seed{seed}_anomaly_pred_multi_v0.csv"

    reports_dir = project_root / "outputs" / f"ob_{combo_lower}"
    report_paths = generate_ob_modality_reports(
        project_root=project_root,
        run_table_path=run_table_path,
        instance_pred_path=instance_pred_path,
        anomaly_pred_path=anomaly_pred_path,
        output_dir=reports_dir,
        config=config,
        lab_id=lab_id,
        executed_pipeline=True,
        modality=combo,
        source_model_dir=source_model_dir,
        protocol="test-only zero masking / no retrain",
        config_name=config_name,
    )

    rq2_dir = project_root / "outputs" / "rq2"
    rq2_dir.mkdir(parents=True, exist_ok=True)
    instance_names = config["he_dgl"]["nodes"].split()
    profile_path = write_inference_profile(profile_df, rq2_dir / f"ob_{combo_lower}_inference_profile.csv", instance_names)
    input_stats = compute_input_stats(project_root, config)
    performance_source_path = reports_dir / "overall_hrk_summary.csv"
    fixed_hrk = load_fixed_hrk(performance_source_path)
    rq2_row = build_rq2_row(
        seed=config["he_dgl"]["seed"],
        timings=timings,
        input_stats=input_stats,
        profile_df=profile_df,
        fixed_hrk=fixed_hrk,
        modality=combo,
        dataset_id="OB",
    )
    result_csv_path = write_rq2_csv(rq2_row, rq2_dir / f"ob_{combo_lower}_rq2_results.csv")
    template_csv_path = write_rq2_csv(rq2_row, project_root / "rq2_experiment_results_template.csv")
    global_template_csv_path = write_rq2_csv(rq2_row, project_root.parent.parent / "RQ2" / "rq2_experiment_results_template.csv")
    metadata_path = write_metadata(
        rq2_dir / f"ob_{combo_lower}_rq2_metadata.json",
        lab_id=lab_id,
        timings={**timings, "total_wall_time_sec": total_wall_time},
        input_stats=input_stats,
        profile_path=profile_path,
        result_csv_path=result_csv_path,
        template_csv_path=template_csv_path,
        global_template_csv_path=global_template_csv_path,
        performance_source_path=performance_source_path,
        modality=combo,
        dataset_id="OB",
    )

    return {
        "report_paths": report_paths,
        "profile_path": str(profile_path),
        "result_csv_path": str(result_csv_path),
        "template_csv_path": str(template_csv_path),
        "global_template_csv_path": str(global_template_csv_path),
        "metadata_path": str(metadata_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OB modality ablation with full-modal model reuse.")
    parser.add_argument("--config", default="ob_config.yaml")
    parser.add_argument("--modality", default=None, choices=sorted(MODALITY_RULES))
    parser.add_argument("--lab-id", default=None)
    args = parser.parse_args()

    method_dir = Path(__file__).resolve().parents[2]
    project_root = method_dir / "runs" / "OB" / "TML"
    project_root.mkdir(parents=True, exist_ok=True)
    os.chdir(project_root)

    combo = args.modality or resolve_default_modality(project_root)
    if not combo:
        raise ValueError("Please provide --modality when running outside a modality-specific folder.")

    config_path = method_dir / "configs" / args.config
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["dataset"] != "ob":
        raise ValueError("run_ob_ablation.py expects an OB config.")

    results = run_ablation(project_root, config, args.config, combo, lab_id=args.lab_id)
    print("[ob_ablation]")
    print(f"modality: {combo}")
    for name, path in results["report_paths"].items():
        print(f"{name}: {path}")
    print("[rq2]")
    print(f"profile: {results['profile_path']}")
    print(f"result_csv: {results['result_csv_path']}")
    print(f"template_csv: {results['template_csv_path']}")
    print(f"global_template_csv: {results['global_template_csv_path']}")
    print(f"metadata: {results['metadata_path']}")


if __name__ == "__main__":
    main()
