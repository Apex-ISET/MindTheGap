"""Re-evaluate trusted historical checkpoints against the archived RQ1 tables on CPU."""
import argparse
import json
import pickle
import sys
from pathlib import Path

from report import DATASETS, EXPERIMENT, MODES, ROOT, read


def checkpoints(folder, name, modes):
    result = {}
    for path in folder.rglob("params.json"):
        params = json.loads(path.read_bytes())
        if params.get("data") != name or not params.get("rq1"):
            continue
        for mode in modes:
            if params.get("modality") != MODES[mode]:
                continue
            if not all(params.get(k) == v for k, v in EXPERIMENT["training"].items()):
                continue
            if mode in result:
                raise ValueError(f"Multiple matches for {name}/{mode}. Select a narrower --model-root.")
            result[mode] = path.with_name("model.ckpt")
    for mode in modes:
        if mode not in result or not result[mode].is_file():
            raise FileNotFoundError(f"No matching model.ckpt for {name}/{mode} in {folder}")
    return result


def compare(dataset, mode, scores, faults):
    def matching(filename):
        return [r for r in read(ROOT / "results/rq1" / filename)
                if r["dataset"] == dataset and r["modality"] == mode]

    overall, = matching("overall.csv")
    by_type = {r["anomaly_type"]: r for r in matching("by_fault_type.csv")}
    if faults.keys() != by_type.keys():
        raise ValueError(f"Unexpected fault types for {dataset}/{mode}")
    checks = [("MRR", scores["MRR"], overall["mrr"])]
    for k in (1, 3, 5):
        checks.append((f"HR@{k}", scores[f"HR@{k}"], overall[f"top{k}"]))
        for name, values in faults.items():
            checks.append((f"{name} HR@{k}", values[f"HR@{k}"], by_type[name][f"top{k}"]))
    for name, values in faults.items():
        checks.append((f"{name} support", values["support"], by_type[name]["cases"]))
    errors = [f"{k}: got {x}, expected {y}" for k, x, y in checks if round(x, 6) != float(y)]
    if errors:
        raise ValueError(f"{dataset}/{mode}: " + "\n".join(errors))
    print(f"{dataset}/{mode}: {3*len(faults)} fault HRs, supports, overall HRs and MRR matched.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--modalities", nargs="+", choices=list(MODES), default=list(MODES))
    parser.add_argument("--model-root", type=Path, required=True, help="Trusted params.json + model.ckpt pairs")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data", help="Parent of chunks/")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs" / (args.dataset + ".json")).read_bytes())
    paths = checkpoints(args.model_root, cfg["data"], args.modalities)
    folder = args.data_root / "chunks" / cfg["data"]
    meta = json.loads((folder / "metadata.json").read_bytes())
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from torch.utils.data import DataLoader
    from main import BaseModel, chunkDataset, collate

    with (folder / "chunk_test.pkl").open("rb") as handle:
        chunks = pickle.load(handle)
    dataset = chunkDataset(chunks, meta["node_num"], meta["edges"])
    del chunks
    params = EXPERIMENT["training"]
    loader = DataLoader(dataset, batch_size=params["batch_size"], collate_fn=collate)
    for mode in args.modalities:
        model = BaseModel(meta["event_num"], meta["metric_num"], meta["node_num"], torch.device("cpu"),
                          data=cfg["data"], hash_id="replay", modality=MODES[mode],
                          chunk_lenth=meta["chunk_lenth"], **params)
        model.load_model(str(paths[mode]))
        scores = model.evaluate(loader, datatype="Test")
        compare(args.dataset, mode, scores, model.last_rq1_results)


if __name__ == "__main__":
    main()
