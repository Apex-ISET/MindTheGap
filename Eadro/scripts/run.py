"""Launch one Eadro training process per modality and export RQ1 and RQ2 together."""
import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from report import DATASETS, EXPERIMENT, MODES, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--modalities", nargs="+", choices=list(MODES), default=list(MODES))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data", help="Parent of chunks/ and parsed_data/")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without loading any data")
    args = parser.parse_args()
    if len(set(args.modalities)) != len(args.modalities):
        parser.error("Duplicate modality")
    cfg = json.loads((ROOT / "configs" / (args.dataset + ".json")).read_bytes())
    data = args.data_root.resolve()
    name = cfg["data"]
    entry = ROOT / "src/main.py"
    output = ROOT / "runs" / args.dataset / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if not args.dry_run:
        if not entry.is_file():
            parser.error("First run scripts/prepare_source.py with the upstream checkout")
        chunks = data / "chunks" / name
        parsed = data / "parsed_data" / name
        for p in [chunks / "metadata.json", chunks / "chunk_train.pkl", chunks / "chunk_test.pkl",
                  parsed / "log/templates.json", parsed / "trace/traces0.json"]:
            if not p.is_file():
                parser.error(f"Missing {p}. Run preprocessing/prepare.py {args.dataset} first.")
        meta = json.loads((chunks / "metadata.json").read_bytes())
        expected = {"node_num": len(cfg["services"]), "metric_num": len(cfg["metrics"]),
                    "chunk_lenth": EXPERIMENT["window_seconds"], "chunk_num": cfg["window_count"]}
        if any(meta[k] != v for k, v in expected.items()):
            parser.error("Chunk metadata does not match the study configuration")
        output.mkdir(parents=True, exist_ok=False)
    print(f"Input: {data}\nOutput: {output}", flush=True)
    for mode in args.modalities:
        dest = output / mode
        command = [sys.executable, str(entry), "--data", name, "--modality", MODES[mode],
                   "--result_dir", str(dest), "--rq1_csv", str(dest / "rq1.csv"),
                   "--rq2_csv", str(dest / "rq2.csv")]
        for parameter, value in EXPERIMENT["training"].items():
            command.append("--" + parameter)
            command.extend(str(v) for v in (value if isinstance(value, list) else [value]))
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=data, check=True)
    if not args.dry_run:
        subprocess.run([sys.executable, str(ROOT / "scripts/report.py"), str(output)], check=True)


if __name__ == "__main__":
    main()
