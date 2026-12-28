"""Rebuild the study modules from a local AIOps-Lab-NKU/DiagFusion checkout."""
import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "9ec3f73ad3de15cb7bbd51d02fde90af0af26514"
MODEL = "models/He_DGL.py"
DATASETS = ("GAIA", "AIOps22", "TT", "OB")
# SHA-256 after converting CRLF to LF. Only the six upstream inputs are needed.
INPUTS = {
    MODEL: (MODEL, "72ba3c65f99761023a05cf4b7674e20872d87a5c9f1bd3717bc0be8b024d2e8d"),
    "models/layers.py": ("src/layers.py", "bd21b180ccd5ecb3d0a6812d93d68b434f2c1c6039359c6ff4c95777dd258b51"),
    "public_function.py": ("src/public_function.py", "1b9fbd337893f695108b2061dfb0f333eab5dbc2c498b3808ec5ff98f38fe691"),
    "transforms/events/fasttext_with_DA.py": (
        "src/transforms/events/fasttext_with_DA.py", "fa4233f5f2d46bcd95ee0d58755225fb6dcc7437595dd7d83a0798ec176c1d3b"),
    "transforms/events/metric_trace_log_parse.py": (
        "preprocessing/metric_trace_log_parse.py", "888fd0e65b878ac1bb12a9d0aa40a053b41651375295ea72d769bfad6bff4b2e"),
    "transforms/events/sententce_embedding.py": (
        "src/transforms/events/sententce_embedding.py", "0b9ec6e97738917c28fd4f1e5a819b2ce08b1ab56670b170f29958c78ace5014"),
}
OUTPUTS = {
    "src/layers.py": "d6da6f57712b26c76cd0e9ba98f34c51279160677eea874e85b83d4e58992997",
    "src/public_function.py": "64efd580793732b219181d4a9496d2ecb8c75ebdb3b69d96f1b7a178474ae970",
    "src/transforms/events/fasttext_with_DA.py": "516e8f39395552912a92ea854e85b5866f7376ec05607c85bf0574f9bc351e96",
    "src/transforms/events/sententce_embedding.py": "bf10cb000c5e45a49db29c78cf932c38455c14335557708557221567ef93ba6e",
    "preprocessing/metric_trace_log_parse.py": "8750556c21e640147c71af81b85de47991c7a370a7bc3958f5eba0bf69578fc8",
    "src/GAIA/models/He_DGL.py": "a1aeea19446e693b8177442bcd5a1c91b57dc1c50e99c777f51c72aa4bf8f765",
    "src/AIOps22/models/He_DGL.py": "40f9a2da19124ed1fb98750edb551ea654ddccbc91025117356d2e040cf9eb1c",
    "src/TT/models/He_DGL.py": "b40d97e35ca0ecdee49cdf2113f6b086e012fafc2dcfcfd5e16e3369d8b462e1",
    "src/OB/models/He_DGL.py": "c72183c02c38c1b05ac490348612f963e25a414ade463ee3386f383a66f38416",
}


def apply_changes(work, patch):
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--unidiff-zero", "--whitespace=nowarn", "-"],
                   input=patch.read_bytes().replace(b"\r\n", b"\n"), cwd=work, check=True)


def prepare(checkout, work):
    for name, (output, checksum) in INPUTS.items():
        data = (checkout / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Unexpected {name}. Use upstream revision {REVISION}.")
        lines = data.decode("utf-8").rstrip().splitlines()
        if name.endswith("metric_trace_log_parse.py"):
            # Omit a commented-out machine-specific example from the upstream parser.
            lines = [s for s in lines if not (s.startswith("#") and "service_name = np.load(" in s)]
        target = work / output
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(("\n".join(s.rstrip() for s in lines) + "\n").encode())
    apply_changes(work, ROOT / "src/common.patch")
    for dataset in DATASETS:
        model = Path("src") / dataset / MODEL
        (work / model).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / MODEL, work / model)
        apply_changes(work, ROOT / model.with_suffix(".patch"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help=f"DiagFusion checkout at {REVISION}")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        prepare(args.checkout, work)
        # Check all results before installing any file. Preserve local edits on reruns.
        for name, expected in OUTPUTS.items():
            data = (work / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected reconstruction of {name}")
            target = ROOT / name
            if target.exists() and target.read_bytes().replace(b"\r\n", b"\n") != data:
                raise FileExistsError(f"Refusing to overwrite {target}")
        for name in OUTPUTS:
            target = ROOT / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:
                    handle.write((work / name).read_bytes())
    print(f"Verified {len(OUTPUTS)} study modules.")


if __name__ == "__main__":
    main()
