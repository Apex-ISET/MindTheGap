#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

METHOD = Path(__file__).resolve().parents[1]
ROOT = METHOD / "configs"
sys.path[:0] = [str(METHOD / "src"), str(METHOD / "preprocessing")]

from common.runner import run_experiment
from common.io_utils import write_csv, write_json
from common.schema import RQ2_COLUMNS

MODALITIES = ["TML", "TM", "TL", "ML", "T", "M", "L"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GAIA TVDiag modality ablation (RQ1+RQ2).")
    parser.add_argument("--modalities", nargs="+", default=None, help="Subset of modalities")
    parser.add_argument("--skip-existing", action="store_true", help="Skip if summary.json exists")
    args = parser.parse_args()

    modalities = args.modalities or MODALITIES
    summaries = []
    fault_rows = []
    rq2_rows = []

    for modality in modalities:
        config_path = ROOT / "GAIA" / modality / "config.yaml"
        summary_path = ROOT / "GAIA" / modality / "outputs" / f"gaia_{modality.lower()}" / "summary.json"
        if args.skip_existing and summary_path.exists():
            print(f"[skip] GAIA/{modality} (summary exists)")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summaries.append(summary)
        else:
            print(f"[run] GAIA/{modality}")
            result = run_experiment(config_path)
            summary = result["summary"]
            summaries.append(summary)

        fault_path = ROOT / "GAIA" / modality / "outputs" / f"gaia_{modality.lower()}" / "fault_type_summary.csv"
        if fault_path.exists():
            with fault_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    fault_rows.append(
                        {
                            "modality": modality,
                            "anomaly_type": row["anomaly_type"],
                            "cases": row["cases"],
                            "top1": row["top1"],
                            "top3": row["top3"],
                            "top5": row["top5"],
                        }
                    )

        rq2_path = (
            ROOT / "GAIA" / modality / "outputs" / "rq2" / f"gaia_{modality.lower()}_rq2_results.csv"
        )
        if rq2_path.exists():
            with rq2_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if rows:
                rq2_rows.append(rows[0])

    out_root = ROOT / "GAIA" / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)
    if fault_rows:
        write_csv(out_root / "rq1_gaia_ablation_by_fault_type.csv", fault_rows)
    write_json(out_root / "rq1_gaia_ablation_summary.json", summaries)
    if rq2_rows:
        write_csv(out_root / "rq2_gaia_tvdiag_results.csv", rq2_rows, RQ2_COLUMNS)

    print("\n[summary]")
    for item in summaries:
        print(
            f"{item['dataset']}/{item['modality']} cases={item['cases']} "
            f"top1={item['top1']:.4f} top3={item['top3']:.4f} top5={item['top5']:.4f}"
        )
    print(f"[combined] {out_root}")


if __name__ == "__main__":
    main()
