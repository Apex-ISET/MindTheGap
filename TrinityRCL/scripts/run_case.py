from __future__ import annotations

import argparse
from pathlib import Path

import sys

METHOD = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(METHOD / "src"), str(METHOD / "preprocessing")]

from trinityrcl.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a TrinityRCL experiment.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    summary = run_experiment(Path(args.config), max_cases=args.max_cases, force=args.force)
    print(
        f"{summary['dataset']}/{summary['modality']} "
        f"cases={summary['cases']} top1={summary['top1']:.4f} "
        f"top3={summary['top3']:.4f} top5={summary['top5']:.4f} "
        f"elapsed={summary['elapsed_sec']:.2f}s"
    )


if __name__ == "__main__":
    main()
