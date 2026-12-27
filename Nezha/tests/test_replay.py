"""Small, public-data-free regression tests. Run from Nezha/ on Linux."""
import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from preprocessing.common_windows import align_logs, metric_alarms, service, window
from preprocessing.convert_raw import gaia_label, log_text
from preprocessing.degrade import generate
from preprocessing.prepare_common import DATASETS, KPIS, SCENARIOS, cases, prepare
from RQ2.run_onlineboutique_rq2 import service_rank
from run_study import run
from summarize import COMPUTE, MODES, STRUCTURE, accuracy, costs, load_results, paired, reports


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seconds(stamp):
    return int(datetime.fromisoformat(stamp).replace(tzinfo=timezone(timedelta(hours=8))).timestamp())


class AdapterTest(unittest.TestCase):
    def test_cross_midnight_gaia(self):
        row = gaia_label(dict(service="dbservice1", datetime="2021-07-11",
                              message="2021-07-11 00:00:30,100 | [memory_anomalies] "
                                      "start at 2021-07-10 23:50:29.458523 and lasts 600 seconds"))
        self.assertEqual(row["date"], "2021-07-11")
        self.assertEqual(row["service"], "dbservice")
        self.assertEqual(row["st_time"], "2021-07-10 23:50:29.458523")
        self.assertEqual(row["ed_time"], "2021-07-11 00:00:29.458523")

    def test_aiops_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(level=l, instance="frontend2-0", service="frontend",
                         st_time=f"2022-05-01 02:0{i}:33.024000", anomaly_type="CPU")
                    for i, l in enumerate(["pod", "node", "service"])]
            write(root / "2022-05-01/groundtruth.csv", rows)
            labels = cases(root, "AIOps22")
            self.assertEqual([r["target"] for r in labels], ["frontend2-0", "frontend"])
            self.assertEqual(labels[0]["fault"], "2022-05-01T02:02")
            self.assertEqual(labels[0]["normal"], "2022-05-01T00:10")
            write(root / "2022-05-01T02-02/trace.csv",
                  [dict(service_name="frontend", st_time="0.25", ed_time="1.0")])
            spans, logs, metrics = window(root, labels[0]["fault"], "AIOps22", "T", {"trace": 1})
            self.assertEqual(spans[0]["pod"], "frontend2-0")
            self.assertEqual(service(spans[0]["pod"], "AIOps22"), "frontend")
            self.assertEqual(service("frontend-2", "AIOps22"), "frontend")
            self.assertEqual((logs, metrics), ([], []))

    def test_association(self):
        traces = [dict(pod="cart", trace_id="032", span_id="01", end=3.5)]
        logs = [dict(service="cart", timestamp=3, message="TraceID: 032 SpanID: 01 ok"),
                dict(service="cart", timestamp=3, message="TraceID: 032 SpanID: 99"),
                dict(service="other", timestamp=3, message="TraceID: 032 SpanID: 01")]
        self.assertEqual(len(align_logs(traces, logs, "TT")["032", "01"]), 1)
        logs[0]["message"] = "08:01 INFO  Cart#23 TraceID: 032 SpanID: 01 ok"
        self.assertEqual(align_logs(traces, logs, "TT")["032", "01"][0][1], "Cart#23")
        near = [dict(service="cart", timestamp=t, message="line") for t in (2.5, 2.4)]
        self.assertEqual(len(align_logs(traces, near, "AIOps22")["032", "01"]), 1)
        self.assertFalse(align_logs(traces, near, "TT"))
        self.assertEqual(log_text(json.dumps({"log": '{"message":"ok"}'}) + "trailer"), "ok")

    def test_metric_conversion_and_ties(self):
        alarms = metric_alarms([dict(cmdb_id="0.0.0.1.webservice1", kpi="docker_cpu_total_norm_pct",
                                     value="0.85")], [], "GAIA")
        self.assertEqual(alarms[0]["pod"], "webservice1")
        self.assertEqual(alarms[0]["alarm"][0]["metric_type"], "CpuUsageRate(%)")
        results = [dict(pod=p, score=s, deepth=1) for p, s in zip(("x", "y", "z"), (1, 1, .7))]
        self.assertEqual([service_rank(results, p) for p in ("x", "y", "z", "a")], [1, 1, 2, 0])


class MetricsTest(unittest.TestCase):
    def test_miss_missing_and_zero_baseline(self):
        scores = accuracy([1, 3, 6, 0, None])
        self.assertEqual((scores["hr1"], scores["hr3"], scores["hr5"]), (.25, .5, .5))
        self.assertAlmostEqual(scores["mrr"], .375)
        self.assertIsNone(accuracy([None])["hr5"])
        self.assertIsNone(paired({"a": 0}, {"a": 1})["decline_pct"])
        self.assertEqual(paired({"a": 1, "b": 0}, {"b": 1, "a": 1})["decline_pct"], -100)
        with self.assertRaises(ValueError):
            paired({"a": 1}, {"b": 1})

    def test_cost_and_gate(self):
        profiles = {m: dict.fromkeys(["size_gb", "n_records", *STRUCTURE, *COMPUTE], 1)
                    for m in MODES}
        profiles["TML"].update(size_gb=2, t_infer_p95_ms=2)
        row = dict(costs(profiles))["TML"]
        self.assertAlmostEqual(row["data_cost"], .5 + .2 * 2 / 3)
        self.assertAlmostEqual(row["compute_cost"], .25)
        ranks = {("time", "pod", "fault"): 0}
        runs = {("OB", "clean", m): (ranks, p) for m, p in profiles.items()}
        self.assertFalse(any(r["recommended"] for r in reports(runs, "test")["rq2"]))
        runs["OB", "clean", "TML"] = ({("time", "pod", "fault"): 1}, profiles["TML"])
        winners = [r["modality"] for r in reports(runs, "test")["rq2"] if r["recommended"]]
        self.assertEqual(winners, ["TML"])
        with self.assertRaises(ValueError):
            list(costs({"T": profiles["T"]}))


class ReplayTest(unittest.TestCase):
    def test_clean_and_degraded_end_to_end(self):
        # Six normal traces clear the original support > 5 threshold.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            day = "2021-07-04"
            source = base / "source"
            labels = [dict(st_time=f"{day} 08:{m:02}:18", instance="webservice1", level="WARNING",
                           service="webservice", anomaly_type="slow") for m in (0, 10)]
            write(source / day / "groundtruth.csv", labels)
            clean = base / "windows/GAIA/clean"
            load = base / "windows/GAIA/load"
            data = cases(source, "GAIA", {day: f"{day} 07:10"})
            times = [seconds(f"{day} {stamp}") for stamp in ("07:10", "08:02", "08:12")]
            traces, logs, metrics = [], [], []
            for t in times:
                for i in range(6):
                    tid = f"00{i}"
                    traces.append(dict(timestamp=t, service_name="webservice1", trace_id=tid,
                                       span_id="007", parent_id="root", st_time=t, ed_time=t + .25,
                                       message="expected" if t == times[0] else "abnormal"))
                    logs.append(dict(timestamp=t, service="webservice1",
                                     message=f"time|info|host|ip|service|{tid}|event"))
                metrics.append(dict(timestamp=t, cmdb_id="webservice1", value=.5))
            write(source / day / "trace/trace.csv", traces)
            write(source / day / "log/log.csv", logs)
            write(source / day / "metric/docker_cpu_total_norm_pct.csv.csv", metrics)
            prepare(source, "GAIA", clean, data, "clean")
            # The degraded input lacks the normal minute and one fault minute.
            write(source / day / "trace/trace.csv", traces[6:12])
            prepare(source, "GAIA", load, data, "load")
            out = base / "results"
            for mode in MODES:
                run(clean, out / "GAIA/clean" / mode, mode)
            run(load, out / "GAIA/load/TML", "TML", evidence=True)
            lines = (out / "GAIA/load/TML/evidence.jsonl").read_text(encoding="utf-8").splitlines()
            entry, absent = map(json.loads, lines)
            self.assertEqual(entry["candidates"][0]["normal_support"], 6)
            self.assertEqual(entry["candidates"][0]["fault_support"], 0)
            self.assertEqual(absent["candidates"], [])
            runs = load_results(out)
            self.assertEqual(list(runs["GAIA", "clean", "T"][0].values()), [1, 1])
            self.assertEqual(runs["GAIA", "load", "TML"][1]["evaluated"], 1)
            result = reports(runs, "test")
            self.assertEqual(len(result["rq2"]), 4)
            self.assertEqual(result["rq3"][0]["paired"], 1)
            self.assertEqual(result["rq3"][0]["excluded"], 1)
            self.assertEqual(result["coverage"][-1]["no_fault_trace"], 1)
            self.assertNotIn("rq3_macro", result)
            with self.assertRaises(FileExistsError):
                prepare(source, "GAIA", clean, data, "clean")

    def test_seeded_scenarios(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            day = "2021-07-04"
            for ds, prefix in DATASETS.items():
                source = root / ds / day
                write(source / "log/log.csv",
                      [dict(timestamp=100 + i, service="web", message=f"test {i}") for i in range(30)])
                write(source / "trace/trace.csv",
                      [dict(timestamp=100 + i, st_time=99, ed_time=100 + i, trace_id=f"t{i}", span_id=f"s{i}",
                            parent_id="root", service_name="web", message="call") for i in range(30)])
                for kpi in KPIS.get(ds, KPIS["pods"]):
                    write(source / f"metric/{kpi}.csv",
                          [dict(timestamp=100 + i, cmdb_id="web", value=i / 30) for i in range(30)])
                for target in ("first", "second"):
                    generate(source.parent, root / target, ds, 2)
                for scenario in SCENARIOS.values():
                    subdir = Path(f"{prefix}_{scenario}") / day
                    files = list((root / "first" / subdir).glob("*/*.csv"))
                    self.assertEqual(len(files), 2 + len(KPIS.get(ds, KPIS["pods"])))
                    for path in files:
                        other = root / "second" / path.relative_to(root / "first")
                        self.assertEqual(path.read_bytes(), other.read_bytes())


if __name__ == "__main__":
    unittest.main()
