"""Apply the study changes to a verified local checkout of BEbillionaireUSD/Eadro."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "82ff9c9a7a58a9cd2b713aa78754a73c543a15db"


def rebuild(checkout, target=ROOT):
    manifest = json.loads((ROOT / "scripts/source.json").read_bytes())
    with tempfile.TemporaryDirectory() as folder:
        staging = Path(folder)
        for name, (original, before, after) in manifest.items():
            raw = (checkout / "codes" / original).read_text(encoding="utf-8")
            data = ("\n".join(line.rstrip() for line in raw.strip("\n").splitlines()) + "\n").encode()
            if hashlib.sha256(data).hexdigest() != before:
                raise ValueError(f"Unexpected {original}. Check out {REVISION} first.")
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            patch = (ROOT / name).with_suffix(".patch").read_bytes().replace(b"\r\n", b"\n")
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--unidiff-zero", "-"],
                           cwd=staging, input=patch, check=True)
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != after:
                raise ValueError(f"Failed to verify {name}")
            dest = target / name
            if dest.exists() and dest.read_bytes().replace(b"\r\n", b"\n") != data:
                raise FileExistsError(f"Refusing to overwrite local edits in {dest}")
        for name in manifest:
            dest = target / name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as output:
                    output.write((staging / name).read_bytes())
    print(f"Verified {len(manifest)} Eadro modules.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help=f"Upstream checkout at {REVISION}")
    rebuild(parser.parse_args().checkout)
