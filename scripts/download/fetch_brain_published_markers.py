"""Download verbatim published human brain cell-type & glial-state marker tables from official
open-access repositories (GitHub, Springer Nature static CDN, PanglaoDB).
Zero scraping or bot bypass; only direct static data URLs.
"""
import json
import urllib.request
from pathlib import Path

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
OUT = ROOT / "temp" / "data" / "brain_dlpfc" / "signatures_raw"
OUT.mkdir(parents=True, exist_ok=True)


def try_fetch(url: str, dest: Path, timeout: int = 12) -> bool:
    if dest.exists() and dest.stat().st_size > 500:
        print(f"  [CACHED] {dest.name} ({dest.stat().st_size // 1024} KB)", flush=True)
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (scientific-research)"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        if len(data) > 500 and not data[:200].lstrip().startswith(b"<!DOCTYPE"):
            dest.write_bytes(data)
            print(f"  [OK] {dest.name} ({len(data) // 1024} KB)", flush=True)
            return True
        else:
            print(f"  [SKIP-HTML/SMALL] {dest.name} ({len(data)} B)", flush=True)
            return False
    except Exception as e:
        print(f"  [MISS] {dest.name}: {e}", flush=True)
        return False


# 1. PanglaoDB official curated markers (Franzen et al., Database 2019, PMID 30951143)
print("=== 1. PanglaoDB ===")
try_fetch("https://panglaodb.se/markers/PanglaoDB_markers_27_Mar_2020.tsv.gz", OUT / "PanglaoDB_markers.tsv.gz")

# 2. Olah et al. Nat. Commun. 2020 (DOI 10.1038/s41467-020-19737-2) human microglia cluster markers (MOESM4..8)
print("\n=== 2. Olah et al. Nat. Commun. 2020 (human microglia clusters) ===")
for k in range(3, 10):
    for ext in ["xlsx", "csv", "txt"]:
        url = f"https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-19737-2/MediaObjects/41467_2020_19737_MOESM{k}_ESM.{ext}"
        if try_fetch(url, OUT / f"Olah2020_MOESM{k}.{ext}"):
            break

# 3. Gerrits et al. Acta Neuropathol. 2021 (DOI 10.1007/s00401-021-02263-w) human AD microglia & astrocyte states
print("\n=== 3. Gerrits et al. Acta Neuropathol. 2021 (human AD microglia/astrocytes) ===")
for k in range(1, 8):
    for ext in ["xlsx", "csv"]:
        url = f"https://static-content.springer.com/esm/art%3A10.1007%2Fs00401-021-02263-w/MediaObjects/401_2021_2263_MOESM{k}_ESM.{ext}"
        if try_fetch(url, OUT / f"Gerrits2021_MOESM{k}.{ext}"):
            break

# 4. Leng et al. Nat. Neurosci. 2022 (DOI 10.1038/s41593-022-01183-6) human reactive astrocyte states
print("\n=== 4. Leng et al. Nat. Neurosci. 2022 (human reactive astrocytes) ===")
for k in range(3, 9):
    for ext in ["xlsx", "csv"]:
        url = f"https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-022-01183-6/MediaObjects/41593_2022_1183_MOESM{k}_ESM.{ext}"
        if try_fetch(url, OUT / f"Leng2022_MOESM{k}.{ext}"):
            break

# 5. Green et al. Nature 2024 (DOI 10.1038/s41586-024-07871-6) human aging/AD brain states & communities
print("\n=== 5. Green et al. Nature 2024 (human aging/AD brain states) ===")
for k in range(3, 8):
    for ext in ["xlsx", "csv"]:
        url = f"https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-07871-6/MediaObjects/41586_2024_7871_MOESM{k}_ESM.{ext}"
        if try_fetch(url, OUT / f"Green2024_MOESM{k}.{ext}"):
            break

# 6. Voineagulab/BrainCellularComposition (Sutton et al., Nat. Commun. 2022) GitHub marker lists
print("\n=== 6. Voineagulab/BrainCellularComposition (Sutton et al. Nat. Commun. 2022) ===")
try:
    req = urllib.request.Request(
        "https://api.github.com/repos/Voineagulab/BrainCellularComposition/git/trees/master?recursive=1",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    tree = json.loads(urllib.request.urlopen(req, timeout=12).read().decode())
    hits = [x["path"] for x in tree.get("tree", []) if any(k in x["path"].lower() for k in ["marker", "sig", "gene", "kelley", "darmanis", "lake", "velmeshev", "mckenzie"])]
    print("  GH marker files:", hits[:25])
except Exception as e:
    print("  GH err:", e)
