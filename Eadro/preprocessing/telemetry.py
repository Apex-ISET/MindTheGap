"""Convert the daily MindTheGap tables to Eadro's per-day inputs."""
import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_bytes())


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out)


def labels(path, cfg):
    zone = {"UTC": timezone.utc, "UTC+08:00": timezone(timedelta(hours=8))}[cfg["label_timezone"]]

    def timestamp(value):
        dt = datetime.fromisoformat(value)
        return int((dt if dt.tzinfo else dt.replace(tzinfo=zone)).timestamp())

    faults = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            fault = dict(service=row[cfg["label_field"]], fault_type=row["anomaly_type"].strip("[]"),
                         s=timestamp(row["st_time"]), e=timestamp(row["ed_time"]))
            if fault not in cfg["exclude_faults"]:
                faults.append(fault)
    if not faults:
        raise ValueError(f"No labels in {path}")
    return dict(start=min(f["s"] for f in faults), end=max(f["e"] for f in faults), faults=faults)


def clean_message(message):
    text = str(message) if message is not None else ""
    text = re.sub(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])", "", text)
    text = re.sub(r"\[[0-9]+m", "", text)
    return "".join(c for c in text if ord(c) >= 32 or c in "\t\n\r").strip()


def log_rows(path, nodes):
    import pandas as pd

    for frame in pd.read_csv(path, chunksize=10000, engine="python"):
        for ts, service, msg in zip(frame.timestamp, frame.service, frame.message):
            if service in nodes:
                yield ts, service, clean_message(msg)


def logs(days, info):
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    config = TemplateMinerConfig()
    config.load(str(Path(__file__).with_name("drain3.ini")))
    miner = TemplateMiner(config=config)
    paths = [d / "log/log.csv" for d in days]
    for path in paths:
        for _, _, message in log_rows(path, info.service2nid):
            if message:
                miner.add_log_message(message)
    folder = info.parsed_dir / "log"
    save_json(folder / "templates.json", [c.get_template() for c in miner.drain.clusters])
    for index, path in enumerate(paths):
        with (folder / f"logs{index}.csv").open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["timestamp", "service", "events"])
            for ts, service, message in log_rows(path, info.service2nid):
                match = miner.match(message) if message else None
                event = match.get_template() if match else ("Unseen" if message else "Empty")
                writer.writerow((ts, service, event))


def traces(day, index, info):
    spans = defaultdict(lambda: defaultdict(list))
    with (day / "trace/trace.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            service = row["service_name"]
            if service not in info.service2nid:
                continue
            key = f"{service}-{info.service2nid[service]}"
            latency = int(float(row["ed_time"])) - int(float(row["st_time"]))
            spans[int(float(row["timestamp"]))][key].append(latency)
    if not spans:
        raise ValueError(f"No traces mapped to graph nodes in {day}")
    save_json(info.parsed_dir / "trace" / f"traces{index}.json", spans)


def metric_service(name, cmdb):
    if name == "new_gaia":
        return cmdb.split(".")[-1]
    if name in ("ob", "tt"):
        # Kubernetes pod names end in a replica-set hash and pod suffix.
        return cmdb.rsplit("-", 2)[0]
    return cmdb


def metric_files(day, info):
    files = {}
    for path in (day / "metric").glob("*.csv"):
        name = path.name.replace(".csv", "")
        if info.name == "new_gaia":
            name = name.partition("_")[2]
        if name in info.metric_names:
            if name in files:
                raise ValueError(f"Duplicate metric {name} in {day}")
            files[name] = path
    missing = set(info.metric_names) - files.keys()
    if missing:
        raise ValueError(f"Missing metrics in {day}: {sorted(missing)}")
    return files


def metrics(day, index, info):
    import pandas as pd

    # Keep the final reading of a service at a timestamp, as in the study export.
    series = defaultdict(dict)
    for name, path in metric_files(day, info).items():
        df = pd.read_csv(path, usecols=["timestamp", "cmdb_id", "value"])
        df["service"] = df.cmdb_id.map(lambda x: metric_service(info.name, str(x)))
        for service, group in df.groupby("service"):
            if service in info.service2nid:
                ordered = group.drop_duplicates("timestamp", keep="last")
                series[service][name] = ordered.set_index("timestamp").value
    folder = info.parsed_dir / "metric" / str(index)
    folder.mkdir(parents=True, exist_ok=False)
    for service in info.service_names:
        if service not in series:
            raise ValueError(f"No metrics for {service} on {day}")
        values = pd.DataFrame(series[service])
        start, end = int(values.index.min()), int(values.index.max())
        if end - start > 172800:
            raise ValueError(f"Expected timestamps in seconds in {day}")
        values = values.reindex(index=range(start, end + 1), columns=info.metric_names).fillna(0)
        values.to_csv(folder / (service + ".csv"), index_label="timestamp")


def parse(days, records, info):
    info.parsed_dir.mkdir(parents=True, exist_ok=False)
    for index, day in enumerate(days):
        save_json(info.parsed_dir / "groundtruth" / f"records{index}.json", records[index])
        traces(day, index, info)
        metrics(day, index, info)
    logs(days, info)
