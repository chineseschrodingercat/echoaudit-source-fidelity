"""Fetch additional public .rda signature collections and reference files
into data/signatures/.
"""
from pathlib import Path
import urllib.request

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA
ROOT = DATA / "signatures"
H = {"User-Agent": "Mozilla/5.0"}

targets = [
    ("https://raw.githubusercontent.com/Zhaoqing-wang/SlimR/main/data/Markers_list_PCTIT.rda",
     ROOT / "cns_pancan_atlases/zheng_science2021_tcell/Markers_list_PCTIT.rda"),
    ("https://raw.githubusercontent.com/Zhaoqing-wang/SlimR/main/man/Markers_list_PCTIT.Rd",
     ROOT / "cns_pancan_atlases/zheng_science2021_tcell/Markers_list_PCTIT.Rd"),
    ("https://raw.githubusercontent.com/Zhaoqing-wang/SlimR/main/data/Markers_list_PCTAM.rda",
     ROOT / "cns_pancan_atlases/cheng_cell2021_myeloid/Markers_list_PCTAM.rda"),
    ("https://raw.githubusercontent.com/IOBR/IOBR/master/data/signature_collection.rda",
     ROOT / "classic_bulk_immune/iobr_curated/signature_collection.rda"),
    ("https://raw.githubusercontent.com/IOBR/IOBR/master/data/sig_group.rda",
     ROOT / "classic_bulk_immune/iobr_curated/sig_group.rda"),
    ("https://raw.githubusercontent.com/meta-cancer/scPLC/main/codes/2-1.subclus_findmarker.R",
     ROOT / "cns_pancan_atlases/xue_nature2022_hcc_tan/2-1.subclus_findmarker.R"),
    ("https://raw.githubusercontent.com/meta-cancer/scPLC/main/codes/2-2.subclus_marker_plot.Rmd",
     ROOT / "cns_pancan_atlases/xue_nature2022_hcc_tan/2-2.subclus_marker_plot.Rmd"),
]

for url, dst in targets:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=25).read()
        dst.write_bytes(data)
        print(f"[OK] {dst.name}: {len(data):,} B", flush=True)
    except Exception as e:
        print(f"[ERR] {dst.name}: {e}", flush=True)
