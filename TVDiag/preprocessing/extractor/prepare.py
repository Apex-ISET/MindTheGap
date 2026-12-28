"""Build or validate the input directory read by TVDiag's EventProcess."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

NAMES = {"metrics": "metric", "traces": "trace", "logs": "log",
         "nodes": "nodes", "edges": "edges"}
WIDTHS = {"metrics": (4,), "traces": (3, 4), "logs": (2,)}
SPLITS = {"gaia": (160, 939), "aiops22": (134, 40), "tt": (7, 38), "ob": (8, 48)}
OFFSETS = {"gaia": 8, "aiops22": 8, "tt": 0, "ob": 0}
FIELDS = ("index", "service", "instance", "anomaly_type", "st_time", "data_type", "datetime")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_labels(rows):
    ids = set()
    for row in rows:
        if any(not (row.get(field) or "").strip() for field in
               ("index", "instance", "anomaly_type", "data_type")):
            raise ValueError("Each label needs index, instance, anomaly_type and data_type")
        key = row["index"]
        # EventProcess reads indices with pandas and converts them back to strings.
        if not key.isdecimal() or str(int(key)) != key or key in ids:
            raise ValueError("Invalid or duplicate case index: " + key)
        ids.add(key)
    if {r["data_type"] for r in rows} != {"train", "test"}:
        raise ValueError("Expected both train and test labels, with no other split")
    return ids


def daily_labels(root, dataset):
    """Preserve file order within each date. Refuse to guess a split for a subset."""
    train, test = SPLITS[dataset]
    rows = []
    for path in sorted(root.glob("????-??-??/groundtruth.csv")):
        if dataset == "gaia" and path.parent.name < "2021-07-04":
            continue
        for row in read_csv(path):
            # Some GAIA faults begin just before midnight and are filed by end date.
            if path.parent.name not in (row["st_time"][:10], row.get("ed_time", "")[:10]):
                raise ValueError("Date inconsistent with groundtruth directory: " + str(path))
            i = len(rows)
            label = {k: row.get(k, "") for k in FIELDS}
            label.update(index=str(i), data_type="train" if i < train else "test",
                         datetime=path.parent.name)
            if row.get("data_type") and row["data_type"] != label["data_type"]:
                raise ValueError("Unexpected data_type in groundtruth. Specify --labels explicitly.")
            rows.append(label)
    if len(rows) != train + test:
        raise ValueError(f"Expected {train + test} cases, found {len(rows)}. "
                         "For another split, supply --labels.")
    return rows


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated JSON key")
    return obj


def validate(folder):
    labels = read_csv(folder / "label.csv")
    ids = validate_labels(labels)
    nodes = {}
    counts = {}
    for name in ("nodes", "edges", *WIDTHS):
        path = folder / "raw" / (name + ".json")
        with path.open(encoding="utf8") as f:
            cases = json.load(f, object_pairs_hook=unique_object)
        if not isinstance(cases, dict) or set(cases) != ids:
            raise ValueError(f"{name}: keys do not match label.csv")
        for key, items in cases.items():
            if not isinstance(items, list):
                raise ValueError(f"{name}[{key}]: expected a list")
            if name == "nodes":
                if (not items or not all(isinstance(n, str) and n for n in items)
                        or len(items) != len(set(items))):
                    raise ValueError(f"Invalid or duplicate nodes in case {key}")
                nodes[key] = set(items)
            elif name == "edges":
                if not all(isinstance(e, list) and len(e) == 2 and
                           all(type(i) is int and 0 <= i < len(nodes[key]) for i in e)
                           for e in items):
                    raise ValueError(f"Invalid edge in case {key}")
            elif not all(isinstance(e, list) and len(e) in WIDTHS[name] and
                         all(isinstance(s, str) for s in e) for e in items):
                raise ValueError(f"Invalid {name} event in case {key}")
        counts[name] = sum(map(len, cases.values()))
    # Global labels are resolved before EventProcess skips missing local roots.
    missing = {r["instance"] for r in labels} - set().union(*nodes.values())
    if missing:
        raise ValueError(f"Roots absent from every graph: {sorted(missing)}. Check times and node mapping.")
    skipped = [r for r in labels if r["instance"] not in nodes[r["index"]]]
    return {"cases": dict(Counter(r["data_type"] for r in labels)),
            "skipped_by_EventProcess": dict(Counter(r["data_type"] for r in skipped)),
            "skipped_indices": [r["index"] for r in skipped], "records": counts}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect_pack(folder):
    report = validate(folder)
    files = [folder / "label.csv"] + [folder / "raw" / (n + ".json") for n in NAMES]
    report["sha256"] = {p.name: digest(p) for p in files}
    manifest = folder / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf8"), object_pairs_hook=unique_object)
        if saved.get("sha256") != report["sha256"]:
            raise ValueError("Package files differ from manifest.json")
    return report


def pack(source, labels, folder):
    shutil.copyfile(labels, folder / "label.csv")
    for name, alias in NAMES.items():
        matches = [source / (s + ".json") for s in sorted({name, alias})
                   if (source / (s + ".json")).is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one file for {name} in {source}")
        shutil.copyfile(matches[0], folder / "raw" / (name + ".json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode", required=True)
    check = modes.add_parser("verify", help="check a data/<dataset> directory without changing it")
    check.add_argument("folder", type=Path)
    old = modes.add_parser("pack", help="normalize archived events/ or raw/ filenames")
    old.add_argument("--events", type=Path, required=True)
    old.add_argument("--labels", type=Path, required=True)
    new = modes.add_parser("extract", help="regenerate events from daily telemetry")
    new.add_argument("--dataset", choices=sorted(SPLITS), type=str.lower, required=True)
    new.add_argument("--input", type=Path, required=True, help="directory of YYYY-MM-DD folders")
    new.add_argument("--labels", type=Path, help="explicit indexed train/test labels with st_time")
    new.add_argument("--utc-offset-hours", type=float, help="offset of naive groundtruth times")
    for parser in (old, new):
        parser.add_argument("--output", type=Path, required=True, help="new data/<dataset> directory")
    args = ap.parse_args()
    if args.mode == "verify":
        print(json.dumps(inspect_pack(args.folder), indent=2))
        return

    out = args.output
    if out.exists() or out.is_symlink():
        ap.error("Output already exists. Use a new path to avoid mixing events and old embeddings.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        stage = Path(work) / "pack"
        (stage / "raw").mkdir(parents=True)
        metadata = {"mode": args.mode}
        if args.mode == "pack":
            pack(args.events, args.labels, stage)
        else:
            from pipeline import extract
            labels = read_csv(args.labels) if args.labels else daily_labels(args.input, args.dataset)
            validate_labels(labels)
            for row in labels:
                if not row.get("st_time") or not row.get("service"):
                    raise ValueError("Extraction requires st_time and service for every label")
                # The experiment runner includes the source date in each prediction ID.
                row["datetime"] = row.get("datetime") or row.get("date") or row["st_time"][:10]
            offset = args.utc_offset_hours if args.utc_offset_hours is not None else OFFSETS[args.dataset]
            metadata.update(dataset=args.dataset, utc_offset_hours=offset)
            with (stage / "label.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(labels)
            # Keep third-party progress reports out of the JSON output.
            with redirect_stdout(sys.stderr):
                extract(args.input, args.dataset, labels, offset, stage / "raw")
        metadata.update(inspect_pack(stage))
        text = json.dumps(metadata, indent=2)
        (stage / "manifest.json").write_text(text + "\n", encoding="utf8")
        stage.rename(out)
        print(text)


if __name__ == "__main__":
    main()
