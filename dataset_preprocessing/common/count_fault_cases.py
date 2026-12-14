#!/usr/bin/env python3
"""Count fault-case samples and ratios for multiple datasets.

By default, the script scans these dataset directories:
- datasets/NewDataset/aiops
- datasets/NewDataset/ob
- datasets/NewDataset/tt
- datasets/new_GAIA

Each dataset is scanned recursively for files named groundtruth.csv.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_DATASETS = [
    "datasets/NewDataset/aiops",
    "datasets/NewDataset/ob",
    "datasets/NewDataset/tt",
    "datasets/new_GAIA",
]

PREFERRED_FAULT_COLUMNS = [
    "anomaly_type",
    "fault_type",
    "failure_type",
    "anomaly",
    "inject_type",
    "fault",
    "type",
]


@dataclass
class DatasetStats:
    dataset_name: str
    total_cases: int
    fault_counter: Counter[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count case numbers and fault-type ratios from groundtruth.csv files."
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        default=DEFAULT_DATASETS,
        help="Dataset root paths. Defaults to the four target datasets.",
    )
    return parser.parse_args()


def find_groundtruth_files(dataset_root: Path) -> list[Path]:
    return sorted(dataset_root.rglob("groundtruth.csv"))


def detect_fault_column(fieldnames: Iterable[str]) -> str | None:
    fields = [f.strip() for f in fieldnames if f and f.strip()]
    lowered_map = {f.lower(): f for f in fields}

    for candidate in PREFERRED_FAULT_COLUMNS:
        if candidate in lowered_map:
            return lowered_map[candidate]

    for f in fields:
        low = f.lower()
        if any(k in low for k in ("anomaly", "fault", "failure")):
            return f

    return None


def normalize_fault_value(raw: str) -> str:
    value = (raw or "").strip()
    if not value:
        return "<EMPTY>"

    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1].strip()

    if (
        (value.startswith("\"") and value.endswith("\""))
        or (value.startswith("'") and value.endswith("'"))
    ):
        value = value[1:-1].strip()

    return value or "<EMPTY>"


def collect_dataset_stats(dataset_root: Path) -> DatasetStats:
    files = find_groundtruth_files(dataset_root)
    total_cases = 0
    fault_counter: Counter[str] = Counter()

    for csv_path in files:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue

            fault_column = detect_fault_column(reader.fieldnames)
            if not fault_column:
                raise ValueError(
                    f"Cannot detect fault-type column in file: {csv_path} "
                    f"(columns={reader.fieldnames})"
                )

            for row in reader:
                total_cases += 1
                fault_value = normalize_fault_value(row.get(fault_column, ""))
                fault_counter[fault_value] += 1

    return DatasetStats(
        dataset_name=dataset_root.name,
        total_cases=total_cases,
        fault_counter=fault_counter,
    )


def print_stats(stats: DatasetStats) -> None:
    print(f"\n=== Dataset: {stats.dataset_name} ===")
    print(f"Total cases: {stats.total_cases}")

    if stats.total_cases == 0:
        print("No cases found.")
        return

    print("Fault type distribution:")
    print("fault_type,count,ratio")

    for fault_type, count in sorted(
        stats.fault_counter.items(), key=lambda x: (-x[1], x[0])
    ):
        ratio = (count / stats.total_cases) * 100
        print(f"{fault_type},{count},{ratio:.2f}%")


def main() -> None:
    args = parse_args()

    for dataset in args.datasets:
        root = Path(dataset)
        if not root.exists() or not root.is_dir():
            print(f"\n=== Dataset: {root.name} ===")
            print(f"Skip: path does not exist or is not a directory: {root}")
            continue

        stats = collect_dataset_stats(root)
        print_stats(stats)


if __name__ == "__main__":
    main()
