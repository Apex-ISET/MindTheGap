"""Small CPU smoke test, isolated from the archived results and any real data."""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import telemetry
from prepare import CONFIGS, ROOT, Info, build, read_split, windows


def write_rows(path, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


class StudyTests(unittest.TestCase):
    def test_archived_partitions(self):
        for dataset in ("GAIA", "AIOps22", "OB", "TT"):
            cfg = telemetry.read_json(CONFIGS / f"{dataset}.json")
            order = read_split(dataset, cfg)
            self.assertEqual(len(order["train"]) + len(order["test"]), cfg["window_count"] - 1)

    def test_telemetry_to_report(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            day = tmp / "input"
            cfg = telemetry.read_json(CONFIGS / "OB.json")
            cfg["metrics"] = ["pod_cpu_usage_m"]
            info = Info(cfg, tmp)
            start = 1661126400  # 2022-08-22 00:00:00 UTC
            write_rows(day / "groundtruth.csv", ["service", "st_time", "ed_time", "anomaly_type"],
                       [["frontend", "2022-08-22 00:00:00", "2022-08-22 00:00:29", "cpu_contention"]])
            write_rows(day / "log/log.csv", ["timestamp", "service", "message"],
                       [(start+i+0.1, "frontend", "request received") for i in range(30)])
            write_rows(day / "trace/trace.csv", ["timestamp", "service_name", "st_time", "ed_time"],
                       [(start+i, "frontend", 0, i) for i in range(30)])
            write_rows(day / "metric/pod_cpu_usage_m.csv", ["timestamp", "cmdb_id", "value"],
                       [(start+i, f"{s}-abc-123", i) for s in info.service_names for i in range(30)])
            record = telemetry.labels(day / "groundtruth.csv", cfg)
            self.assertEqual(record["start"], start)
            group = list(windows(record, info, 10))
            self.assertEqual(len(group), 20)
            telemetry.parse([day], [record], info)
            build(info, [group], {"train": list(range(14)), "test": list(range(14, 20))}, 10)
            run = tmp / "output"
            subprocess.run([sys.executable, str(ROOT / "src/main.py"), "--data", "ob",
                            "--gpu", "false", "--epoches", "9", "--modality", "MLT",
                            "--result_dir", str(run), "--rq1_csv", str(run / "rq1.csv"),
                            "--rq2_csv", str(run / "rq2.csv")], cwd=tmp, check=True)
            subprocess.run([sys.executable, str(ROOT / "scripts/report.py"), str(run)], check=True)
            with (run / "tables/rq1/by_fault_type.csv").open(encoding="utf-8") as handle:
                row, = csv.DictReader(handle)
            self.assertEqual((row["modality"], row["cases"], row["anomaly_type"]),
                             ("TML", "6", "cpu_contention"))


if __name__ == "__main__":
    unittest.main()
