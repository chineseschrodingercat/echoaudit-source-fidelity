"""Verify v3.5 tables and archives. Optionally rerun both analyses in a new directory."""

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(p):
    # Git normalizes TSV newlines. The workbooks and archives are binary.
    x = p.read_bytes()
    if p.suffix == ".tsv":
        x = x.replace(b"\r\n", b"\n")
    return hashlib.sha256(x).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rerun",
        type=Path,
        help="Unpack both archives into a new directory and run the calculations",
    )
    args = parser.parse_args()
    files = json.loads((ROOT / "data/analysis_v3.5_sha256.json").read_text())
    published={p.relative_to(ROOT).as_posix() for p in (ROOT/"manuscript").rglob("*") if p.suffix in {".xlsx",".zip",".tsv"}}
    if set(files)!=published:
        raise ValueError(f"Files differ from the release manifest: {sorted(set(files)^published)}")
    for name, h in files.items():
        if digest(ROOT / name) != h:
            raise ValueError("Unexpected file content: " + name)
    print(f"Checked {len(files)} data and code files")
    if args.rerun:
        out = args.rerun.resolve()
        out.mkdir(parents=True, exist_ok=False)
    for i in [1, 2]:
        name = f"Supplementary_Code_{i}"
        with zipfile.ZipFile(ROOT / "manuscript/supplementary_code" / (name + ".zip")) as z:
            bad = z.testzip()
            if bad:
                raise ValueError("Damaged member: " + bad)
            if args.rerun:
                z.extractall(out)
        if args.rerun:
            subprocess.run([sys.executable, "-B", "rerun.py"], cwd=out / name, check=True)


if __name__ == "__main__":
    main()
