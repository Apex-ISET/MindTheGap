"""Export study or rerun CSVs to the MindTheGap schema, or audit the bundled tables."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = json.loads((ROOT / "configs/experiment.json").read_bytes())
MODES = EXPERIMENT["modalities"]
ALIASES = {v: k for k, v in MODES.items()}
DATASETS = ("GAIA", "AIOps22", "OB", "TT")
TOP = ("top1", "top3", "top5")
COST = ("method_id", "dataset_id", "modality", "seed", "size_gb", "n_records",
        "t_preprocess_sec", "t_train_sec", "t_infer_p50_ms", "t_infer_p95_ms",
        "peak_rss_gb", "cpu_time_sec", "mrr", *TOP, "metrics_active_series",
        "logs_template_count", "traces_avg_spans_per_trace")
FILES = ("rq1/by_fault_type.csv", "rq1/overall.csv", "rq2/costs.csv")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def key(row):
    ds = row["dataset_id"]
    mode = ALIASES.get(row["modality"], row["modality"])
    require(ds in DATASETS and mode in MODES and row["method_id"] == "Eadro", row)
    return ds, mode


def convert(source):
    faults, costs = {}, {}
    for path in sorted(source.rglob("rq*.csv")):
        if path.name not in ("rq1.csv", "rq2.csv") and not path.name.startswith(
                ("rq1_fault_type_results_", "rq2_experiment_results_")):
            continue
        for row in read(path):
            ds, mode = key(row)
            require(int(row["seed"]) == EXPERIMENT["training"]["random_seed"], path)
            if path.name.startswith("rq2"):
                require((ds, mode) not in costs, f"Duplicate cost row for {ds}/{mode}")
                costs[ds, mode] = {k: row[k] for k in COST}
                costs[ds, mode]["modality"] = mode
                continue
            fault = row["fault_type"]
            require(row["metric"] in ("HR@1", "HR@3", "HR@5"), row)
            metric = "top" + row["metric"][-1]
            record = faults.setdefault((ds, mode, fault), dict(
                dataset=ds, modality=mode, anomaly_type=fault, cases=int(row["support"])))
            require(record["cases"] == int(row["support"]) and metric not in record, row)
            record[metric] = row["value"]

    per_type, overall, cost_rows = [], [], []
    require(set(costs) == {k[:2] for k in faults} and costs, "Missing or unmatched RQ1/RQ2 records")
    for ds in DATASETS:
        for mode in MODES:
            if (ds, mode) not in costs:
                continue
            cost = costs[ds, mode]
            subset = [r for k, r in sorted(faults.items()) if k[:2] == (ds, mode)]
            for record in subset:
                per_type.append({k: record[k] for k in ("dataset", "modality", "anomaly_type", "cases", *TOP)})
            row = dict(dataset=ds, modality=mode, cases=sum(r["cases"] for r in subset))
            row.update({k: cost[k] for k in (*TOP, "mrr")})
            overall.append(row)
            cost_rows.append(cost)
    return per_type, overall, cost_rows


def audit(per_type, overall, costs, complete):
    grouped = defaultdict(dict)
    for row in per_type:
        k = (row["dataset"], row["modality"])
        n = int(row["cases"])
        rates = [float(row[m]) for m in TOP]
        require(n > 0 and 0 <= rates[0] <= rates[1] <= rates[2] <= 1, row)
        require(all(abs(round(x*n)/n - x) <= 0.000000501 for x in rates), row)
        fault = row["anomaly_type"]
        require(fault and fault != "unknown" and fault not in grouped[k], row)
        grouped[k][fault] = row
    summaries = {(r["dataset"], r["modality"]): r for r in overall}
    expense = {key(r): r for r in costs}
    require(len(summaries) == len(overall) and len(expense) == len(costs), "Duplicate totals")
    require(grouped and grouped.keys() == summaries.keys() == expense.keys(), "Different result keys")
    if complete:
        require(len(per_type) == 161 and set(grouped) == {(d, m) for d in DATASETS for m in MODES},
                "Expected 161 fault rows across 28 configurations")
    supports = {}
    for k, faults in grouped.items():
        counts = {f: int(r["cases"]) for f, r in faults.items()}
        require(supports.setdefault(k[0], counts) == counts, f"Support mismatch for {k}")
        n = sum(counts.values())
        require(n == int(summaries[k]["cases"]), k)
        require(int(expense[k]["seed"]) == EXPERIMENT["training"]["random_seed"], k)
        for m in TOP:
            hits = sum(round(float(row[m])*counts[f]) for f, row in faults.items())
            require(abs(hits/n - float(summaries[k][m])) <= 0.000000501, (k, m))
        for m in (*TOP, "mrr"):
            require(float(summaries[k][m]) == float(expense[k][m]), (k, m))
    print(f"Verified {len(grouped)} configurations, {len(per_type)} fault rows, "
          f"{len(per_type)*3} HR values and {len(grouped)*3} weighted totals.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="One run directory. Omit to verify the archive.")
    args = parser.parse_args()
    if args.source is None:
        audit(*(list(read(ROOT / "results" / f)) for f in FILES), complete=True)
        return
    tables = convert(args.source)
    audit(*tables, complete=False)
    destination = args.source / "tables"
    destination.mkdir(exist_ok=False)
    for filename, rows in zip(FILES, tables):
        path = destination / filename
        path.parent.mkdir(exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Exported {destination}")


if __name__ == "__main__":
    main()
