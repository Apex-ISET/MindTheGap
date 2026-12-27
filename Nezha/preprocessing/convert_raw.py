"""Convert public Nezha and GAIA data into the CSV fields needed by this replay."""
import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

JULY_SHA256 = "de56f41fa0f21ed22b084558d0a5149c627de46fd82f18a26903d1b4424166a1"
JULY_ROWS = Path(__file__).with_name("gaia_july_rows.txt")
DAYS = {"TT": {"2023-01-29": 28, "2023-01-30": 17},
        "OB": {"2022-08-22": 24, "2022-08-23": 32}}
GAIA_SERVICES = {f"{s}service{i}" for i in (1, 2) for s in ("redis", "log", "web", "db", "mob")}
GAIA_METRICS = re.compile(
    r"^([^_]+)_([\d.]+)_(docker_cpu_total_norm_pct|docker_memory_usage_pct)_2021-07-.*\.csv$"
)


def append(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, mode="a", header=not path.exists())


def chunks(paths, columns=None):
    if not paths:
        raise FileNotFoundError("No matching telemetry files")
    for path in paths:
        for frame in pd.read_csv(path, dtype=str, usecols=columns, keep_default_na=False, chunksize=50000,
                                 encoding="utf-8-sig"):
            yield frame


def label(instance, service, start, failure, duration, level):
    end = start + timedelta(seconds=duration)
    return dict(date=start.date().isoformat(), service=service, instance=instance,
                level=level, anomaly_type=failure, st_time=start.isoformat(" ", timespec="microseconds"),
                duration=duration, ed_time=end.isoformat(" ", timespec="microseconds"))


def write_labels(labels, dest):
    frame = pd.DataFrame(labels).sort_values(["st_time", "instance"])
    for day, rows in frame.groupby("date"):
        append(rows, dest / day / "groundtruth.csv")


DECODER = json.JSONDecoder()


def log_text(text):
    # TrainTicket wraps the log in JSON. Boutique may also use nested JSON.
    for key in ("log", "message"):
        try:
            # One upstream TT record has a trailing fragment after its complete object.
            text = DECODER.raw_decode(text.lstrip())[0][key]
        except (AttributeError, ValueError, TypeError, KeyError):
            break
    return str(text).strip()


def pod_service(name):
    return name.rsplit("-", 2)[0]


def convert_nezha(root, dest, dataset):
    for day, count in DAYS[dataset].items():
        print(dataset, day, flush=True)
        base = root / day
        raw = json.loads((base / f"{day}-fault_list.json").read_text(encoding="utf-8"))
        labels = []
        for group in raw.values():
            for item in group:
                instance = item["inject_pod"]
                start = datetime.fromisoformat(item["inject_time"])
                labels.append(label(instance, pod_service(instance), start, item["inject_type"], 600, "pod"))
        if len(labels) != count or {r["date"] for r in labels} != {day}:
            raise ValueError(f"Expected {count} annotations for {day}, got {len(labels)}")
        write_labels(labels, dest)

        for rows in chunks(sorted((base / "trace").glob("*_trace.csv"))):
            start = rows["StartTimeUnixNano"].astype("int64") / 1e9
            end = rows["EndTimeUnixNano"].astype("int64") / 1e9
            frame = pd.DataFrame(dict(timestamp=end, service_name=rows["PodName"].map(pod_service),
                                      trace_id=rows["TraceID"], span_id=rows["SpanID"],
                                      parent_id=rows["ParentID"], st_time=start, ed_time=end,
                                      status_code=0, message=rows["OperationName"], date=day))
            append(frame, dest / day / "trace" / "trace.csv")
        for rows in chunks(sorted((base / "log").glob("*_log.csv")), ["TimeUnixNano", "PodName", "Log"]):
            frame = pd.DataFrame(dict(timestamp=rows["TimeUnixNano"].astype("int64") / 1e9,
                                      service=rows["PodName"].map(pod_service),
                                      message=rows["Log"].map(log_text), date=day))
            append(frame, dest / day / "log" / "log.csv")
        for rows in chunks(sorted((base / "metric").glob("*_metric.csv"))):
            # Use the UTC wall clock. A subset of OB epoch values is inconsistent with Time.
            seconds = pd.to_datetime(rows["Time"].str[:19], utc=True).astype("int64") // 10**9
            for field, kpi in (("CpuUsageRate(%)", "pod_cpu_usage_rate_percent"),
                               ("MemoryUsageRate(%)", "pod_memory_usage_rate_percent")):
                frame = pd.DataFrame(dict(timestamp=seconds, cmdb_id=rows["PodName"], kpi_name=kpi,
                                          value=rows[field], date=day))
                append(frame, dest / day / "metric" / f"{kpi}.csv")


def gaia_label(row):
    text = row["message"].strip()
    match = re.search(r"start (?:at|with) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?)", text)
    stamp = match[1] if match else text.split("|", 1)[0].strip().replace(",", ".")
    for name, duration in (("memory_anomalies", 600), ("normal memory freed label", 600),
                           ("file moving program", 600), ("login failure", 11),
                           ("access permission denied exception", 3600)):
        if name in text:
            result = label(row["service"], re.sub(r"\d+$", "", row["service"]),
                           datetime.fromisoformat(stamp), f"[{name}]", duration, "WARNING")
            # Four faults began before midnight but were recorded the following day.
            result["date"] = row["datetime"][:10]
            return result
    raise ValueError("Unexpected GAIA annotation")


def gaia_labels(path):
    # Zero-based logical data rows, excluding the header. Messages contain newlines.
    if hashlib.sha256(path.read_bytes()).hexdigest() != JULY_SHA256:
        raise ValueError("Expected the unmodified MicroSS/run/run_table_2021-07.csv from release-v1.0")
    with path.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    indices = [int(v) for v in JULY_ROWS.read_text(encoding="utf-8").split()]
    if len(indices) != 1099 or len(set(indices)) != len(indices) or min(indices) < 0:
        raise ValueError("Invalid GAIA row selection")
    return [gaia_label(raw[i]) for i in indices]


def local_seconds(values):
    return pd.to_datetime(values.str[:19]).dt.tz_localize("Asia/Shanghai").astype("int64") // 10**9


def split_july(rows, dest, filename):
    for day, part in rows.groupby("date"):
        if day.startswith("2021-07-"):
            append(part, dest / day / filename)


def convert_gaia(root, dest):
    write_labels(gaia_labels(root / "run" / "run_table_2021-07.csv"), dest)
    for instance in sorted(GAIA_SERVICES):
        print("GAIA", instance, flush=True)
        for rows in chunks([root / "trace" / f"trace_table_{instance}_2021-07.csv"]):
            rows["date"] = rows["timestamp"].str[:10]
            rows["timestamp"] = local_seconds(rows["timestamp"])
            rows["st_time"] = local_seconds(rows.pop("start_time"))
            rows["ed_time"] = local_seconds(rows.pop("end_time"))
            split_july(rows, dest, "trace/trace.csv")
        for rows in chunks([root / "business" / f"business_table_{instance}_2021-07.csv"]):
            # 'datetime' may contain only a date. The message begins with local wall time.
            stamp = rows["message"].str.strip().str[:19]
            rows["timestamp"] = local_seconds(stamp)
            rows["date"] = stamp.str[:10]
            split_july(rows[["date", "service", "message", "timestamp"]], dest, "log/log.csv")
    found = set()
    for path in sorted((root / "metric").glob("*.csv")):
        match = GAIA_METRICS.match(path.name)
        if not match or match[1] not in GAIA_SERVICES:
            continue
        instance, host, kpi = match.groups()
        found.add(kpi)
        for rows in chunks([path]):
            ts = rows["timestamp"].astype("int64") // 1000
            day = pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert("Asia/Shanghai")
            frame = pd.DataFrame(dict(timestamp=ts, cmdb_id=f"{host}.{instance}",
                                      kpi_name=kpi, value=rows["value"], date=day.dt.strftime("%Y-%m-%d")))
            split_july(frame, dest, f"metric/{kpi}.csv")
    if len(found) != 2:
        raise FileNotFoundError("Missing GAIA CPU or memory series")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["TT", "OB", "GAIA"], required=True)
    parser.add_argument("--raw", type=Path, required=True,
                        help="Nezha rca_data or extracted GAIA release-v1.0 MicroSS root")
    parser.add_argument("--out", type=Path, required=True, help="New directory for one dataset")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.dataset == "GAIA":
        convert_gaia(args.raw, args.out)
    else:
        convert_nezha(args.raw, args.out, args.dataset)


if __name__ == "__main__":
    main()
