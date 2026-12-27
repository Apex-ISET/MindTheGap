"""Extract Nezha minute windows from the study's common CSV schema (new adapter)."""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

# Keys are the dataset names used by the RQ3 generators.
DATASETS = {"GAIA": "new_GAIA", "AIOps22": "aiops", "TT": "tt", "OB": "ob"}
SCENARIOS = {"network": "scene1_network", "load": "scene2_load", "storage": "scene3_storage"}
# TT/OB reuse the original scripts. GAIA/AIOps22 references are new defaults.
REFERENCE = {
    "2022-08-22": "03:51", "2022-08-23": "17:00",
    "2023-01-29": "08:50", "2023-01-30": "11:39",
}
COLUMNS = {
    "trace": ["timestamp", "service_name", "trace_id", "span_id", "parent_id",
              "st_time", "ed_time", "message"],
    "log": ["timestamp", "service", "message"],
    "metric": ["timestamp", "cmdb_id", "value"],
}
KPIS = {
    "GAIA": ["docker_cpu_total_norm_pct", "docker_memory_usage_pct"],
    "AIOps22": ["container_cpu_usage_seconds", "container_memory_usage_MB",
                "container_spec_memory_limit_MB"],
    "pods": ["pod_cpu_usage_rate_percent", "pod_memory_usage_rate_percent"],
}


def cases(root, dataset, references=None):
    """Keep labels separate from telemetry. All scenarios use the same clean labels."""
    if references is not None and dataset in ("OB", "TT"):
        raise ValueError("TT/OB use fixed upstream construct_data reference windows")
    result = []
    seen = set()
    for path in sorted(root.glob("????-??-??/groundtruth.csv")):
        day = path.parent.name
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["level"].lower() == "node":
                    continue
                start = datetime.fromisoformat(row["st_time"])
                if references and day in references:
                    normal = references[day]
                elif dataset == "GAIA":
                    normal = "2021-07-02 12:00"
                elif dataset == "AIOps22":
                    normal = f"{day} 00:10"
                else:
                    normal = f"{day} {REFERENCE[day]}"
                pod_level = dataset == "AIOps22" and row["level"].lower() == "pod"
                target = row["instance"] if pod_level else row["service"]
                if not target.strip() or not row["anomaly_type"].strip():
                    raise ValueError(f"Empty target or failure type in {path}")
                label = (start, row["instance"], row["anomaly_type"])
                if label in seen:
                    raise ValueError(f"Duplicate fault label in {path}: {label}")
                seen.add(label)
                result.append({
                    "start": start.isoformat(), "instance": row["instance"],
                    "failure": row["anomaly_type"], "target": target.strip(),
                    "target_level": "pod" if pod_level else "service",
                    "normal": datetime.fromisoformat(normal).strftime("%Y-%m-%dT%H:%M"),
                    "fault": (start + timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M"),
                })
    if not result:
        raise ValueError(f"No usable labels in {root}")
    return sorted(result, key=lambda r: (r["start"], r["instance"], r["failure"]))


def input_files(day, dataset):
    for kind in ("trace", "log"):
        yield kind, day / kind / f"{kind}.csv", None
    for kpi in KPIS.get(dataset, KPIS["pods"]):
        path = day / "metric" / f"{kpi}.csv"
        if not path.exists():
            path = path.with_suffix(".csv.csv")
        yield "metric", path, kpi


def extract_day(day, dataset, minutes, out):
    """Read a day in chunks. Keep identifiers as text, including leading zeros."""
    offset = 8 if dataset in ("GAIA", "AIOps22") else 0
    zone = timezone(timedelta(hours=offset))
    wanted = {int(datetime.fromisoformat(s).replace(tzinfo=zone).timestamp()) // 60: s
              for s in minutes}
    counts = {s: dict.fromkeys(COLUMNS, 0) for s in minutes}
    missing_metrics = []
    for kind, path, kpi in input_files(day, dataset):
        if not path.is_file():
            if kpi:
                missing_metrics.append(kpi)
                continue
            raise FileNotFoundError(path)
        for frame in pd.read_csv(path, usecols=COLUMNS[kind], chunksize=100_000,
                                 dtype=str, keep_default_na=False, encoding="utf-8-sig"):
            minute = pd.to_numeric(frame["timestamp"], errors="raise") // 60
            selected = frame.loc[minute.isin(wanted), COLUMNS[kind]]
            for stamp, rows in selected.groupby(minute.loc[selected.index], sort=False):
                key = wanted[stamp]
                folder = out / key.replace(":", "-")
                folder.mkdir(exist_ok=True)
                if kpi:
                    rows = rows.assign(kpi=kpi)
                dest = folder / f"{kind}.csv"
                rows.to_csv(dest, mode="a", header=not dest.exists(), index=False)
                counts[key][kind] += len(rows)
    if len(missing_metrics) == len(KPIS.get(dataset, KPIS["pods"])):
        raise FileNotFoundError(f"No supported metrics in {day}")
    return counts, missing_metrics


def prepare(root, dataset, output, labels, scenario):
    # Never append to a previous or incomplete run.
    output.mkdir(parents=True, exist_ok=False)
    windows = defaultdict(set)
    # Always use clean references, including for RQ3. TT and OB read construct_data.
    include_normal = scenario == "clean" and dataset not in ("TT", "OB")
    for case in labels:
        for name in (("fault", "normal") if include_normal else ("fault",)):
            key = case[name]
            windows[key[:10]].add(key)
    counts = {}
    missing_metrics = {}
    for day in sorted(windows):
        print(dataset, scenario, day, len(windows[day]), "windows", flush=True)
        rows, absent = extract_day(root / day, dataset, windows[day], output)
        counts.update(rows)
        if absent:
            print("Unavailable metric series:", day, absent)
            missing_metrics[day] = absent
    missing = [k for k, v in counts.items() if not v["trace"]]
    if missing:
        print("Windows with no spans:", missing)
    manifest = {"dataset": dataset, "scenario": scenario, "cases": labels, "windows": counts,
                "reference_source": "construct_data" if dataset in ("OB", "TT") else "clean",
                "missing_metrics": missing_metrics}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                          encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--clean", type=Path, required=True, help="Directory of dated CSV folders")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rq3-root", type=Path, help="Parent of the three scenario directories")
    parser.add_argument("--limit", type=int, help="First N labels, for smoke tests only")
    parser.add_argument("--references", type=Path, help="JSON mapping label dates to normal times")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    refs = json.loads(args.references.read_text(encoding="utf-8")) if args.references else None
    labels = cases(args.clean, args.dataset, refs)[:args.limit]
    roots = {"clean": args.clean}
    if args.rq3_root:
        for name, suffix in SCENARIOS.items():
            roots[name] = args.rq3_root / f"{DATASETS[args.dataset]}_{suffix}"
    for name, root in roots.items():
        prepare(root, args.dataset, args.out / args.dataset / name, labels, name)


if __name__ == "__main__":
    main()
