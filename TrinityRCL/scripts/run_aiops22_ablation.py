from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

METHOD = Path(__file__).resolve().parents[1]
ROOT = METHOD / "configs"
sys.path[:0] = [str(METHOD / "src"), str(METHOD / "preprocessing")]

from trinityrcl.runner import run_experiment


MODALITIES = ["TML", "TL", "TM", "ML", "T", "L", "M"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AIOps22 TrinityRCL modality ablation.")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    summaries = []
    combined_rows = []
    for modality in MODALITIES:
        config_path = ROOT / "AIOps22" / modality / "config.yaml"
        print(f"[run] AIOps22/{modality}")
        summary = run_experiment(config_path, max_cases=args.max_cases, force=args.force)
        summaries.append(summary)

        output_dir = Path(summary["output_dir"])
        fault_summary_path = output_dir / "fault_type_summary.csv"
        if fault_summary_path.exists():
            with fault_summary_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    combined_rows.append(
                        {
                            "modality": modality,
                            "anomaly_type": row["anomaly_type"],
                            "cases": row["cases"],
                            "top1": row["top1"],
                            "top3": row["top3"],
                            "top5": row["top5"],
                        }
                    )

    output_root = ROOT / "AIOps22" / ("outputs_smoke" if args.max_cases is not None else "outputs")
    output_root.mkdir(parents=True, exist_ok=True)
    combined_path = output_root / "rq1_aiops22_ablation_by_fault_type.csv"
    if combined_rows:
        with combined_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(combined_rows[0]))
            writer.writeheader()
            writer.writerows(combined_rows)
    (output_root / "rq1_aiops22_ablation_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n[summary]")
    for item in summaries:
        print(
            f"{item['dataset']}/{item['modality']} cases={item['cases']} "
            f"top1={item['top1']:.4f} top3={item['top3']:.4f} top5={item['top5']:.4f} "
            f"elapsed={item['elapsed_sec']:.2f}s"
        )
    print(f"[combined] {combined_path}")


if __name__ == "__main__":
    main()
