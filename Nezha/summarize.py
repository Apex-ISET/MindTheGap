"""Summarize Nezha rankings without replacing them with manuscript measurements."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

MODES = ("TML", "TM", "TL", "T")
DATASETS = {"TT", "OB", "GAIA", "AIOps22"}
SCENARIOS = ("network", "load", "storage")
COMPUTE = {"t_preprocess_sec": .20, "t_train_sec": .20, "t_infer_p95_ms": .25,
           "peak_rss_gb": .20, "cpu_time_sec": .15}
STRUCTURE = {"metrics_active_series": "M", "logs_template_count": "L",
             "traces_avg_spans_per_trace": "T"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_results(root, archived=False):
    runs = {}
    paths = sorted(root.glob("*/*/*_inference_profile.csv" if archived else "*/*/*/cases.csv"))
    if not paths:
        raise ValueError(f"No Nezha cases under {root}")
    for path in paths:
        folder = path.parent
        if archived:
            ds, mode = folder.relative_to(root).parts
            scenario = "clean"
            stats, = read_csv(folder / f"{ds}_{mode}_rq2_results.csv")
            if (stats["dataset_id"], stats["modality"], stats["method_id"]) != (ds, mode, "Nezha"):
                raise ValueError(f"Unexpected profile for {path}")
        else:
            ds, scenario, mode = folder.relative_to(root).parts
            stats = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
            if (stats["dataset"], stats["scenario"], stats["modality"]) != (ds, scenario, mode):
                raise ValueError(f"Unexpected profile for {path}")
        key = ds, scenario, mode
        if key in runs or ds not in DATASETS or mode not in MODES or scenario not in ("clean", *SCENARIOS):
            raise ValueError(f"Duplicate or unknown run: {key}")
        ranks = {}
        rows = read_csv(path)
        for row in rows:
            if archived:
                label = (row["inject_time"], row["inject_pod"], row["inject_type"])
                rank = int(row["groundtruth_rank"])
            else:
                label = (row["start"], row["instance"], row["failure"])
                if row["status"] == "ok":
                    rank = int(row["rank"])
                elif row["status"] in ("no_fault_trace", "no_reference_trace") and not row["rank"]:
                    rank = None
                else:
                    raise ValueError(f"Invalid case status in {path}: {label}")
                label += (row["target"], row["target_level"], row["normal"], row["fault"])
            if label in ranks or (rank is not None and not 0 <= rank <= int(row["candidate_count"])):
                raise ValueError(f"Duplicate case or invalid rank in {path}: {label}")
            ranks[label] = rank
        if not ranks or len(ranks) != int(stats["n_records"]):
            raise ValueError(f"Case count mismatch in {path}")
        if not archived and sum(r is not None for r in ranks.values()) != stats["evaluated"]:
            raise ValueError(f"Evaluated count mismatch in {path}")
        if not archived and mode == "TML":
            usable = [row for row in rows if row["status"] == "ok"]
            stats["coverage"] = {
                "total": len(rows), "evaluated": len(usable),
                "no_fault_trace": sum(row["status"] == "no_fault_trace" for row in rows),
                "no_reference_trace": sum(row["status"] == "no_reference_trace" for row in rows),
                "no_logs": sum(not int(row["n_logs"]) for row in usable),
                "no_linked_logs": sum(not int(row["n_linked_logs"]) for row in usable),
                "no_metrics": sum(not int(row["n_metrics"]) for row in usable),
            }
        runs[key] = ranks, stats
    for (ds, scenario, mode), (ranks, _) in runs.items():
        baseline = runs.get((ds, "clean", mode))
        if baseline is None or ranks.keys() != baseline[0].keys():
            raise ValueError(f"Missing or mismatched clean cases: {ds} {scenario} {mode}")
        reference = runs.get((ds, scenario, "TML"))
        if reference and ranks.keys() != reference[0].keys():
            raise ValueError(f"Inconsistent modality cases: {ds} {scenario} {mode}")
    return runs


def accuracy(ranks):
    """None means no input. Zero is a scored case with no ranked target."""
    values = [r for r in ranks if r is not None]
    out = {"total": len(ranks), "evaluated": len(values), "missing": len(ranks) - len(values)}
    for k in (1, 3, 5):
        hits = sum(0 < r <= k for r in values)
        out[f"hits{k}"] = hits
        out[f"hr{k}"] = hits / len(values) if values else None
    out["mrr"] = fmean(1 / r if r else 0 for r in values) if values else None
    return out


def costs(profiles):
    """Normalize each resource term within a complete four-mode dataset."""
    if set(profiles) != set(MODES):
        raise ValueError("RQ2 requires TML, TM, TL and T")
    scaled = {}
    for term in ("size_gb", "n_records", *STRUCTURE, *COMPUTE):
        raw = {mode: (0. if term in STRUCTURE and STRUCTURE[term] not in mode
                      else float(profile[term])) for mode, profile in profiles.items()}
        if not all(math.isfinite(v) and v >= 0 for v in raw.values()):
            raise ValueError(f"Invalid cost term: {term}")
        lo, hi = min(raw.values()), max(raw.values())
        scaled[term] = {m: (v - lo) / (hi - lo) if hi > lo else 0. for m, v in raw.items()}
    for mode in MODES:
        complexity = fmean(scaled[k][mode] for k in STRUCTURE)
        data = .5 * scaled["size_gb"][mode] + .3 * scaled["n_records"][mode] + .2 * complexity
        compute = sum(weight * scaled[k][mode] for k, weight in COMPUTE.items())
        yield mode, {"data_cost": data, "compute_cost": compute, "total_cost": .4 * data + .6 * compute}


def paired(clean, degraded):
    if clean.keys() != degraded.keys():
        raise ValueError("Unmatched clean and degraded labels")
    keys = [k for k in clean if clean[k] is not None and degraded[k] is not None]
    base = accuracy([clean[k] for k in keys])["hr5"]
    test = accuracy([degraded[k] for k in keys])["hr5"]
    return {"total": len(clean), "paired": len(keys), "excluded": len(clean) - len(keys),
            "clean_hr5": base, "degraded_hr5": test,
            "absolute_drop": base - test if keys else None,
            "decline_pct": 100 * (base - test) / base if base else None}


def reports(runs, source):
    tables = defaultdict(list)
    for (ds, scenario, mode), (ranks, profile) in sorted(runs.items()):
        info = dict(source=source, dataset=ds, scenario=scenario, modality=mode)
        if "coverage" in profile:
            tables["coverage"].append(dict(info, **profile["coverage"]))
        if scenario == "clean":
            groups = defaultdict(list)
            for label, rank in ranks.items():
                groups[label[2]].append(rank)
            for name, group in [("ALL", list(ranks.values())), *sorted(groups.items())]:
                tables["rq1"].append(dict(info, failure=name, **accuracy(group)))
        else:
            clean = runs[ds, "clean", mode][0]
            tables["rq3"].append(dict(info, **paired(clean, ranks)))
    for ds in sorted({key[0] for key in runs}):
        data = {m: runs[ds, "clean", m] for m in MODES if (ds, "clean", m) in runs}
        if len(data) != len(MODES):
            print(f"{ds}: skipping RQ2, need all four clean modes")
            continue
        coverage = [{k for k, v in ranks.items() if v is not None} for ranks, _ in data.values()]
        if not coverage[0] or any(c != coverage[0] for c in coverage):
            print(f"{ds}: skipping RQ2, empty or inconsistent coverage")
            continue
        rows = []
        for mode, fields in costs({m: profile for m, (_, profile) in data.items()}):
            metrics = accuracy(list(data[mode][0].values()))
            score = metrics["mrr"] / (fields["total_cost"] + 1e-12)
            rows.append(dict(source=source, dataset=ds, modality=mode, **metrics, **fields,
                             efficiency=score, eligible=metrics["hr5"] >= .5))
        best = max((r["efficiency"] for r in rows if r["eligible"]), default=None)
        for row in rows:
            row["recommended"] = row["eligible"] and row["efficiency"] == best
        tables["rq2"].extend(rows)
    for scenario in SCENARIOS:
        values = {r["dataset"]: r["decline_pct"] for r in tables.get("rq3", [])
                  if r["scenario"] == scenario and r["modality"] == "TML"}
        if values.keys() == DATASETS and None not in values.values():
            tables["rq3_macro"].append(dict(source=source, scenario=scenario, modality="TML",
                                             mean_decline_pct=fmean(values.values())))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--results", type=Path, help="Output of run_study.py")
    inputs.add_argument("--archived", type=Path, help="Output of the TT and OB RQ2 runners")
    parser.add_argument("--out", type=Path, required=True, help="New report directory")
    args = parser.parse_args()
    runs = load_results(args.archived or args.results, archived=args.archived is not None)
    tables = reports(runs, "original-runner" if args.archived else "common-csv-replay")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
