"""Apply the repository's RQ3 transforms with repeatable seeds, one input file at a time."""
import argparse
import importlib
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .prepare_common import DATASETS, SCENARIOS, input_files
else:
    from prepare_common import DATASETS, SCENARIOS, input_files

SHARED = Path(__file__).resolve().parents[2] / "dataset_preprocessing" / "rq3_degradation"
GENERATORS = {"GAIA": "gaia", "AIOps22": "aiops", "TT": "tt", "OB": "ob"}


def generate(root, dest, dataset, seed):
    days = sorted(path for path in root.glob("????-??-??") if path.is_dir())
    if not days:
        raise ValueError(f"No dated folders in {root}")
    sys.path.insert(0, str(SHARED))
    suffix = GENERATORS[dataset]
    module = importlib.import_module(f"generate_{suffix}_rq3")
    random.seed(seed)
    np.random.seed(seed)
    outputs = [dest / f"{DATASETS[dataset]}_{name}" for name in SCENARIOS.values()]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Use a fresh target for degraded data")
    for output in outputs:
        output.mkdir(parents=True)
        (output / "seed.txt").write_text(str(seed) + "\n", encoding="utf-8")
    for day in days:
        print(dataset, day.name, flush=True)
        for output in outputs:
            (output / day.name).mkdir()
            if (day / "groundtruth.csv").is_file():
                shutil.copy2(day / "groundtruth.csv", output / day.name)
        for kind, path, kpi in input_files(day, dataset):
            if kpi and not path.is_file():
                print("Missing metric:", path)
                continue
            frame = pd.read_csv(path, dtype={"trace_id": str, "span_id": str, "parent_id": str})
            for i, output in enumerate(outputs, 1):
                method = f"process_scene{i}_{kind}"
                if i == 2 and kind == "log" and dataset != "GAIA":
                    method += f"_{suffix}"
                transformed = getattr(module, method)(frame.copy())
                target = output / day.name / kind / path.name
                target.parent.mkdir(exist_ok=True)
                transformed.to_csv(target, index=False)
                del transformed
            del frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2, help="Replay seed, not an archived RQ3 seed")
    args = parser.parse_args()
    generate(args.clean, args.out, args.dataset, args.seed)
