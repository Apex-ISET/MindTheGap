from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

METHOD = Path(__file__).resolve().parents[1]
ROOT = METHOD / "configs"
sys.path[:0] = [str(METHOD / "src"), str(METHOD / "preprocessing")]

from trinityrcl.runner import GAIA_FAULT_TYPES, run_experiment


MODALITIES = ["TML", "TL", "TM", "ML", "T", "L", "M"]
EXPECTED_FAULT_COUNTS = {
    "login failure": 527,
    "memory_anomalies": 505,
    "file moving program": 36,
    "normal memory freed label": 16,
    "access permission denied exception": 15,
}
EXPECTED_CASES = sum(EXPECTED_FAULT_COUNTS.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GAIA TrinityRCL modality ablation.")
    parser.add_argument("--modality", choices=MODALITIES, action="append", default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    modalities = args.modality or MODALITIES
    summaries = []
    combined_rows = []
    for modality in modalities:
        config_path = ROOT / "GAIA" / modality / "config.yaml"
        print(f"[run] GAIA/{modality}")
        summary = run_experiment(config_path, max_cases=args.max_cases, force=args.force)
        summaries.append(summary)
        if args.max_cases is None and int(summary["cases"]) != EXPECTED_CASES:
            raise ValueError(f"Expected {EXPECTED_CASES} GAIA cases, found {summary['cases']} for {modality}")

        output_dir = Path(summary["output_dir"])
        fault_summary_path = output_dir / "fault_type_summary.csv"
        fault_counts = {}
        if fault_summary_path.exists():
            with fault_summary_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    fault_counts[row["anomaly_type"]] = int(row["cases"])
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
        if args.max_cases is None:
            for fault_type in GAIA_FAULT_TYPES:
                expected = EXPECTED_FAULT_COUNTS[fault_type]
                actual = fault_counts.get(fault_type, 0)
                if actual != expected:
                    raise ValueError(f"Expected GAIA/{modality} {fault_type} cases={expected}, found {actual}")

    output_root = ROOT / "GAIA" / ("outputs_smoke" if args.max_cases is not None else "outputs")
    output_root.mkdir(parents=True, exist_ok=True)
    combined_path = output_root / "rq1_gaia_ablation_by_fault_type.csv"
    if combined_rows:
        with combined_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(combined_rows[0]))
            writer.writeheader()
            writer.writerows(combined_rows)
    (output_root / "rq1_gaia_ablation_summary.json").write_text(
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
