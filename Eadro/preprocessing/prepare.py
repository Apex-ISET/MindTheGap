"""Check or build the Eadro windows from daily telemetry or previously parsed files."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import telemetry

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


class Info:
    def __init__(self, cfg, data_root):
        self.name = cfg["data"]
        self.service_names = cfg["services"]
        self.service2nid = {name: i for i, name in enumerate(self.service_names)}
        self.node_num = len(self.service_names)
        self.metric_names = cfg["metrics"]
        self.parsed_dir = data_root / "parsed_data" / self.name
        self.chunk_dir = data_root / "chunks" / self.name
        pairs = [(self.service2nid[src], self.service2nid[dst])
                 for src, targets in cfg["edges"].items() for dst in targets]
        self.edges = [list(x) for x in zip(*pairs)]


def read_split(dataset, cfg):
    with gzip.open(CONFIGS / "splits" / f"{dataset}.csv.gz", "rb") as handle:
        raw = handle.read()
    if hashlib.sha256(raw).hexdigest() != cfg["split_sha256"]:
        raise ValueError("Unexpected split file")
    order = {"train": [], "test": []}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        order[row["partition"]].append(int(row["window_index"]))
    n = cfg["window_count"]
    indices = order["train"] + order["test"]
    if (len(order["train"]) != int(0.7*n) or len(order["test"]) != int(0.3*n)
            or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= n):
        raise ValueError("Split overlaps, has invalid indices or has the wrong size")
    return order


def windows(record, info, length):
    # Match the historical stop bound and first overlapping label, including ties.
    faults = [(f["s"], f["e"], info.service2nid[f["service"]], f["fault_type"])
              for f in record["faults"]]
    for start in range(record["start"], record["end"] - length + 1):
        end = start + length - 1
        for left, right, node, fault in faults:
            if left <= start <= right or left <= end <= right:
                yield (start, end), node, fault
                break
        else:
            yield (start, end), -1, None


def validate(dataset, cfg, records, groups, order):
    for day, record in zip(cfg["dates"], records):
        data = json.dumps(record, sort_keys=True).encode()
        if hashlib.sha256(data).hexdigest() != cfg["expected_labels_sha256"][day]:
            raise ValueError(f"{day}: labels differ from the study. Do not reuse its split.")
    flat = [row for group in groups for row in group]
    if len(flat) != cfg["window_count"]:
        raise ValueError("Unexpected number of windows")
    support = Counter(flat[i][2] for i in order["test"] if flat[i][1] >= 0)
    if "file moving program" in support:
        support["file moving problem"] += support.pop("file moving program")
    with (ROOT / "results/rq1/by_fault_type.csv").open(encoding="utf-8", newline="") as handle:
        expected = {r["anomaly_type"]: int(r["cases"]) for r in csv.DictReader(handle)
                    if r["dataset"] == dataset and r["modality"] == "TML"}
    if dict(support) != expected:
        raise ValueError(f"Test support differs from the archived results: {support}")
    print(f"{dataset}: {len(flat)} windows, {len(order['train'])} train, "
          f"{len(order['test'])} test, {sum(support.values())} faulty test windows", flush=True)


def build(info, groups, order, length):
    from single_process import deal_logs, deal_metrics, deal_traces

    started = time.perf_counter()
    chunks = []
    for index, group in enumerate(groups):
        day = str(index)
        intervals = [row[0] for row in group]
        logs = deal_logs(intervals, info, day, info.name)
        traces = deal_traces(intervals, info, day, info.name, length)["latency"]
        metrics = deal_metrics(intervals, info, day, info.name, length)
        for i, (interval, node, fault) in enumerate(group):
            chunks.append(dict(traces=traces[i], metrics=metrics[i], logs=logs[i],
                               culprit=node, fault_type=fault, interval=interval, source_id=day))
    info.chunk_dir.mkdir(parents=True, exist_ok=False)
    for partition, indices in order.items():
        selected = {str(i): chunks[i] for i in indices}
        with (info.chunk_dir / f"chunk_{partition}.pkl").open("xb") as handle:
            pickle.dump(selected, handle, protocol=4)
    metadata = dict(node_num=info.node_num, metric_num=len(info.metric_names), edges=info.edges,
                    chunk_lenth=length, chunk_num=len(chunks), event_num=logs.shape[-1],
                    t_preprocess_sec=time.perf_counter()-started)
    telemetry.save_json(info.chunk_dir / "metadata.json", metadata)
    print(f"Saved {info.chunk_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["GAIA", "AIOps22", "OB", "TT"])
    parser.add_argument("--input-root", type=Path, default=ROOT.parent / "datasets/processed")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--from-parsed", action="store_true", help="Reuse parsed_data in the data root")
    parser.add_argument("--check", action="store_true", help="Check inputs, label hashes, splits and supports only")
    args = parser.parse_args()
    cfg = telemetry.read_json(CONFIGS / f"{args.dataset}.json")
    length = telemetry.read_json(CONFIGS / "experiment.json")["window_seconds"]
    info = Info(cfg, args.data_root.resolve())
    order = read_split(args.dataset, cfg)
    days = [args.input_root / cfg["dataset_dir"] / day for day in cfg["dates"]]
    records = []
    for index, day in enumerate(days):
        if args.from_parsed:
            base = info.parsed_dir
            paths = [base / "log/templates.json", base / f"log/logs{index}.csv",
                     base / f"trace/traces{index}.json"]
            paths.extend(base / "metric" / str(index) / (s + ".csv") for s in info.service_names)
            record = telemetry.read_json(base / f"groundtruth/records{index}.json")
        else:
            paths = [day / "log/log.csv", day / "trace/trace.csv"]
            paths.extend(telemetry.metric_files(day, info).values())
            record = telemetry.labels(day / "groundtruth.csv", cfg)
        for path in paths:
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
        records.append(record)
    groups = [list(windows(record, info, length)) for record in records]
    validate(args.dataset, cfg, records, groups, order)
    if args.check:
        return
    if not (ROOT / "preprocessing/single_process.py").is_file():
        parser.error("Run scripts/prepare_source.py first")
    if info.chunk_dir.exists() or (not args.from_parsed and info.parsed_dir.exists()):
        parser.error("Refusing to replace existing data. Use --from-parsed or a different --data-root.")
    if not args.from_parsed:
        telemetry.parse(days, records, info)
    build(info, groups, order, length)


if __name__ == "__main__":
    main()
