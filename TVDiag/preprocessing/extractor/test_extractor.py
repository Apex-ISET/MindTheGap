"""Regression tests with synthetic telemetry. Run directly from the method directory."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from detectors import calls
from pipeline import deployment, extract
from prepare import FIELDS, NAMES, inspect_pack, pack, validate_labels
from windows import COLUMNS


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


class TestExtractor(unittest.TestCase):
    def test_parent_is_scoped_to_trace(self):
        frame = pd.DataFrame([
            [1, 2, "a", "1", "", "first", "0", ""],
            [1, 2, "b", "1", "", "other", "0", ""],
            [1, 2, "a", "2", "1", "child", "0", "/route?q=s"],
        ], columns=COLUMNS["trace"] + ["url"])
        self.assertEqual([key for key, _ in calls(frame)], [("first", "child", "/route")])

    def test_observed_pods_and_edge_direction(self):
        pod = "cart-abc123456-98765"
        nodes, edges, logs, traces = deployment("tt", {pod, "cart", "web"}, {("cart", "web")},
                                                [["cart", "2"]], [["web", "cart", "PD"]])
        self.assertEqual(nodes, [pod, "web"])
        self.assertEqual(edges, [(0, 1)])
        self.assertEqual(logs, [[pod, "2"]])
        self.assertEqual(traces, [["web", pod, "PD"]])

    def test_midnight_and_pack_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            day = root / "2022-05-01"
            prev = root / "2022-04-30"
            t = 1651334400  # 00:00 UTC+8
            rows = [("0", "api", "api", "timeout", "2022-05-01 00:00:00", "train", "2022-05-01"),
                    ("1", "db", "db", "cpu", "2022-05-01 01:00:00", "test", "2022-05-01")]
            labels = [dict(zip(FIELDS, r)) for r in rows]
            package = root / "package"
            raw = package / "raw"
            raw.mkdir(parents=True)
            write_csv(package / "label.csv", FIELDS, rows)
            write_csv(prev / "metric/cpu.csv", COLUMNS["metric"],
                      [(t-30, "api", "cpu", 1), (t-10, "api", "cpu", 1)])
            write_csv(day / "metric/cpu.csv", COLUMNS["metric"],
                      [(t, "api", "cpu", -2), ((t+1)*1000, "api", "cpu", 4),
                       (t+2000, "api", "cpu", 99), (t+3601, "api", "cpu", 3)])
            write_csv(day / "log/log.csv", COLUMNS["log"],
                      [(t+1, "api", "connection failed"), (t+3602, "api", "new test template")])
            write_csv(prev / "trace/trace.csv", COLUMNS["trace"], [])
            write_csv(day / "trace/trace.csv", COLUMNS["trace"],
                      [[s*1000, (s+1)*1000, str(s), span, parent, name, "0"]
                       for s in (t+5, t+3605)
                       for span, parent, name in (("1", "", "api"), ("2", "1", "db"))])
            extract(root, "aiops22", labels, 8, raw)
            report = inspect_pack(package)
            self.assertEqual(report["skipped_indices"], [])
            self.assertEqual(report["records"]["edges"], 2)
            self.assertEqual(json.loads((raw / "logs.json").read_text()),
                             {"0": [["api", "1"]], "1": []})
            metrics = json.loads((raw / "metrics.json").read_text())
            self.assertEqual(metrics["0"], [["api", "unknown", "cpu", "up"]])
            self.assertEqual(metrics["0"], metrics["1"])
            cli = [sys.executable, str(Path(__file__).with_name("prepare.py")), "extract",
                   "--dataset", "aiops22", "--input", str(root), "--labels", str(package / "label.csv"),
                   "--output", str(root / "new")]
            result = subprocess.run(cli, check=True, stdout=subprocess.PIPE)
            self.assertEqual(json.loads(result.stdout)["sha256"], report["sha256"])
            self.assertEqual(inspect_pack(root / "new"), report)
            again = subprocess.run(cli, capture_output=True)
            self.assertIn(b"already exists", again.stderr)
            with (root / "new/label.csv").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "differ from manifest"):
                inspect_pack(root / "new")
            for name, alias in NAMES.items():
                if name != alias:
                    (raw / (name + ".json")).rename(raw / (alias + ".json"))
            dest = root / "archived"
            (dest / "raw").mkdir(parents=True)
            pack(raw, package / "label.csv", dest)
            self.assertEqual(inspect_pack(dest), report)
            (dest / "raw/edges.json").write_text('{"0":[[0,2]],"1":[]}')
            with self.assertRaisesRegex(ValueError, "Invalid edge"):
                inspect_pack(dest)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                validate_labels(labels + labels)


if __name__ == "__main__":
    unittest.main()
