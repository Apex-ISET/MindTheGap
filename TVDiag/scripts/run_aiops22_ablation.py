#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
METHOD = Path(__file__).resolve().parents[1]
ROOT = METHOD / "configs"
sys.path[:0] = [str(METHOD / "src"), str(METHOD / "preprocessing")]
from common.runner import run_experiment
from common.io_utils import write_csv, write_json
from common.schema import RQ2_COLUMNS

MODALITIES = ["TML", "TM", "TL", "ML", "T", "M", "L"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modalities", nargs="+", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    modalities = args.modalities or MODALITIES
    summaries, fault_rows, rq2_rows = [], [], []
    for modality in modalities:
        config_path = ROOT / "AIOps22" / modality / "config.yaml"
        summary_path = ROOT / "AIOps22" / modality / "outputs" / f"aiops22_{modality.lower()}" / "summary.json"
        if args.skip_existing and summary_path.exists():
            print(f"[skip] AIOps22/{modality}")
            summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))
        else:
            print(f"[run] AIOps22/{modality}")
            result = run_experiment(config_path)
            summaries.append(result["summary"])
        fault_path = ROOT / "AIOps22" / modality / "outputs" / f"aiops22_{modality.lower()}" / "fault_type_summary.csv"
        if fault_path.exists():
            with fault_path.open(encoding="utf-8", newline="") as h:
                for row in csv.DictReader(h):
                    fault_rows.append({"modality": modality, **{k: row[k] for k in ("anomaly_type","cases","top1","top3","top5")}})
        rq2_path = ROOT / "AIOps22" / modality / "outputs" / "rq2" / f"aiops22_{modality.lower()}_rq2_results.csv"
        if rq2_path.exists():
            with rq2_path.open(encoding="utf-8", newline="") as h:
                rows = list(csv.DictReader(h))
            if rows:
                rq2_rows.append(rows[0])
    out = ROOT / "AIOps22" / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    if fault_rows:
        write_csv(out / "rq1_aiops22_ablation_by_fault_type.csv", fault_rows)
    write_json(out / "rq1_aiops22_ablation_summary.json", summaries)
    if rq2_rows:
        write_csv(out / "rq2_aiops22_tvdiag_results.csv", rq2_rows, RQ2_COLUMNS)
    print("\n[summary]")
    for s in summaries:
        print(f"{s['dataset']}/{s['modality']} cases={s['cases']} top1={s['top1']:.4f} top3={s['top3']:.4f} top5={s['top5']:.4f}")
    print(f"[combined] {out}")

if __name__ == "__main__":
    main()
