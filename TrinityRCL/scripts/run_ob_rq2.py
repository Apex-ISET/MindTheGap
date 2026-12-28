from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

METHOD = Path(__file__).resolve().parents[1]
ROOT = METHOD / "configs"
sys.path[:0] = [str(METHOD / "src"), str(METHOD / "preprocessing")]

from trinityrcl.rq2 import RQ2_COLUMNS, run_rq2_experiment, write_csv


MODALITIES = ["TML", "TL", "TM", "ML", "T", "L", "M"]
EXPECTED_CASES = 56


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OB TrinityRCL RQ2 cost profiling.")
    parser.add_argument("--modality", choices=MODALITIES, default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--force", action="store_true", default=True)
    parser.add_argument("--no-force", action="store_false", dest="force")
    args = parser.parse_args()

    if args.modality is None:
        run_all_modalities(args.max_cases, args.force)
        return

    config_path = ROOT / "OB" / args.modality / "config.yaml"
    print(f"[rq2] OB/{args.modality}")
    result = run_rq2_experiment(config_path, max_cases=args.max_cases, force=args.force)
    row = result["summary"]
    if args.max_cases is None and int(row["n_records"]) >= 0:
        profile_path = Path(result["profile_path"])
        with profile_path.open("r", encoding="utf-8", newline="") as handle:
            profile_rows = list(csv.DictReader(handle))
        if len(profile_rows) != EXPECTED_CASES:
            raise ValueError(f"Expected {EXPECTED_CASES} OB profile rows, found {len(profile_rows)}")
    print(
        f"[rq2-summary] {row['dataset_id']}/{row['modality']} "
        f"mrr={row['mrr']:.4f} top1={row['top1']:.4f} top3={row['top3']:.4f} top5={row['top5']:.4f} "
        f"preprocess={row['t_preprocess_sec']:.2f}s p95={row['t_infer_p95_ms']:.4f}ms "
        f"rss={row['peak_rss_gb']:.4f}GB"
    )
    print(f"[rq2-output] {result['result_path']}")


def run_all_modalities(max_cases: int | None, force: bool) -> None:
    for modality in MODALITIES:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--modality", modality]
        if max_cases is not None:
            cmd.extend(["--max-cases", str(max_cases)])
        cmd.append("--force" if force else "--no-force")
        subprocess.run(cmd, cwd=ROOT, check=True)

    output_root = ROOT / "OB" / ("outputs_smoke" if max_cases is not None else "outputs")
    combined_rows = []
    for modality in MODALITIES:
        result_path = (
            ROOT
            / "OB"
            / modality
            / ("outputs_smoke" if max_cases is not None else "outputs")
            / "rq2"
            / f"ob_{modality.lower()}_rq2_results.csv"
        )
        with result_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 1:
            raise ValueError(f"Expected one row in {result_path}, found {len(rows)}")
        combined_rows.append(rows[0])

    combined_path = output_root / "rq2_ob_trinityrcl_results.csv"
    write_csv(combined_path, combined_rows, RQ2_COLUMNS)
    print(f"[rq2-combined] {combined_path}")


if __name__ == "__main__":
    main()
