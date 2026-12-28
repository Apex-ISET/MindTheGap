"""Select a dataset-specific runner without duplicating it for each input modality."""
import argparse
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["GAIA", "AIOps22", "OB", "TT"])
    parser.add_argument("stage", choices=["tml", "tml-rq2", "ablation", "legacy-rq2"])
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Arguments for the original runner")
    args = parser.parse_args()
    source = ROOT / "src" / args.dataset
    if args.stage == "legacy-rq2" and args.dataset != "GAIA":
        parser.error("Only GAIA has a historical RQ2 reconstruction step.")
    if not (source / "models/He_DGL.py").is_file():
        parser.error("Prepare DiagFusion first with python scripts/prepare_source.py ../../DiagFusion-upstream")
    stage = "ablation_rq2" if args.stage == "legacy-rq2" else args.stage.replace("-", "_")
    entry = source / f"run_{args.dataset.lower()}_{stage}.py"
    sys.path[:0] = [str(source), str(ROOT / "src"), str(ROOT / "preprocessing")]
    sys.argv = [str(entry), *args.options]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
