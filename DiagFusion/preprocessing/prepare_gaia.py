"""Copy the five GAIA inputs from a local checkout of AIOps-Lab-NKU/DiagFusion."""
import argparse
import hashlib
from pathlib import Path


BASE = Path("data/gaia/demo/demo_1100")
DEST = Path(__file__).resolve().parents[1] / "runs/GAIA/TML" / BASE
# Git blob IDs, checked against both the study workspace and the upstream commit.
OBJECTS = {
    "gaia_resplit.csv": "fa3d9dd77fb41019fd36cc7ccfe3c1343fb48d2b",
    "anomalies/demo_metric.json": "54955e3097450cab81e44524db00e0938c9ad052",
    "anomalies/demo_trace.json": "fde4d0b0444535276f256a7424c1965ea34df1f8",
    "anomalies/stratification_logs.npy": "96fdb27a0d77749ea652543ce01410efa93a2709",
    "parse/stratification_texts.pkl": "578d5ed2b70fe48213f44277c897fac3f8ffd29c",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    files = {}
    for name, expected in OBJECTS.items():
        source = args.checkout / BASE / name
        data = source.read_bytes()
        oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if oid != expected:
            raise ValueError(f"Upstream file differs from the study version: {source}")
        target = DEST / name
        if target.exists():
            if target.read_bytes() != data:
                raise FileExistsError(f"Refusing to replace a different file: {target}")
        else:
            files[target] = data
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
    print(f"Verified {len(OBJECTS)} GAIA inputs in {DEST}")


if __name__ == "__main__":
    main()
