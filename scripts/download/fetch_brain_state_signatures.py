"""Discover and download verbatim published human brain glial/neuronal state marker tables
(Sun et al. Cell 2023 microglia states, Olah et al. Nat. Commun. 2020 microglia states,
Leng et al. Nat. Neurosci. 2022 reactive astrocytes, Sadick et al. Neuron 2022 astrocytes/oligos,
Jakel et al. Nature 2019 oligodendrocytes, Mathys et al. Nature 2019).
"""
from pathlib import Path
import re
import urllib.request

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
OUT = ROOT / "temp" / "data" / "brain_dlpfc" / "signatures_raw"
OUT.mkdir(parents=True, exist_ok=True)

URLS = [
    ("Sun2023_portal", "https://compbio.mit.edu/scMicroglia/"),
    ("Olah2020_NatComm", "https://www.nature.com/articles/s41467-020-17186-5"),
    ("Leng2022_NatNeuro", "https://www.nature.com/articles/s41593-022-01183-6"),
    ("Jaekel2019_Nat", "https://www.nature.com/articles/s41586-019-0903-2"),
    ("Jaekel2019_GH", "https://api.github.com/repos/Castelo-Branco-lab/Jaekel_Agirre_et_al_2018/contents"),
    ("Sadick2022_GH", "https://api.github.com/repos/liddelowlab/Sadick_et_al._2022/contents"),
    ("Mathys2019_Nat", "https://www.nature.com/articles/s41586-019-1195-2"),
    ("Liddelow2017_Nat", "https://www.nature.com/articles/nature21029"),
]

pat = re.compile(r'https?://[^"\'\s<>]+(?:\.xlsx|\.xls|\.csv|\.tsv|\.txt|\.zip|MOESM\d+[^"\'\s<>]*)')

for label, url in URLS:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        txt = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore")
        links = sorted(set(pat.findall(txt)))
        print(f"=== {label} ({len(txt)}B) -> {len(links)} links ===")
        for lk in links[:15]:
            print("  ", lk)
        if "github.com" in url:
            names = re.findall(r'"name":\s*"([^"]+)"', txt)
            print("  GH files:", names[:20])
    except Exception as e:
        print(f"=== {label} ERROR: {e} ===")
