"""Prepare the public IntelligentDDS/Nezha checkout for the two RQ2 runners."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"2022-08-22": 24, "2022-08-23": 32, "2023-01-29": 28, "2023-01-30": 17}
TEMPLATES = {
    "hipster.bin": "3fac6077635f05674315d04ea0093a25645f6924a52f1106401a14ee6374584f",
    "ts.bin": "4473bb637c32022a9a7f6a7e623060fa22fcbb8293b8b6c13c40cadd0f02d8f0",
}


def prepare(upstream: Path) -> None:
    upstream = upstream.resolve(strict=True)
    if upstream == ROOT:
        raise ValueError("Pass a separate IntelligentDDS/Nezha checkout.")
    for day, expected in COUNTS.items():
        labels = upstream / "rca_data" / day / f"{day}-fault_list.json"
        actual = sum(map(len, json.loads(labels.read_text(encoding="utf-8")).values()))
        if actual != expected:
            raise ValueError(f"{labels}: expected {expected} faults, found {actual}")
        for split in ("construct_data", "rca_data"):
            for kind in ("trace", "traceid", "metric", "log"):
                folder = upstream / split / day / kind
                if not any(folder.glob("*.csv")):
                    raise FileNotFoundError(f"No CSV files under {folder}")

    for name, digest in TEMPLATES.items():
        path = upstream / "log_template" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected Drain3 template: {path}")

    links = ("construct_data", "rca_data", "metric_threshold")
    for name in links:
        src, dst = upstream / name, ROOT / name
        if not src.is_dir():
            raise FileNotFoundError(src)
        if (dst.exists() or dst.is_symlink()) and dst.resolve() != src.resolve():
            raise FileExistsError(f"Refusing to replace {dst}")
    for name in links:
        if not (ROOT / name).exists():
            (ROOT / name).symlink_to(upstream / name, target_is_directory=True)
    for name, digest in TEMPLATES.items():
        dst = ROOT / "log_template" / name
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
                raise FileExistsError(f"Move the existing template aside first: {dst}")
        else:
            shutil.copyfile(upstream / "log_template" / name, dst)
    print("Ready: OnlineBoutique (56 cases), TrainTicket (45 cases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Path to the IntelligentDDS/Nezha checkout")
    prepare(parser.parse_args().upstream)
