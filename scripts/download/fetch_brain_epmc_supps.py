"""Query Europe PMC REST API for open-access human brain glial/neuronal state studies
and download official supplementary tables cleanly (zero scraping, official scientific APIs only).
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path
import zipfile

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
OUT = ROOT / "temp" / "data" / "brain_dlpfc" / "signatures_raw"
OUT.mkdir(parents=True, exist_ok=True)

DOIS = [
    ("Olah2020_NatComm", "10.1038/s41467-020-17186-5"),
    ("Sun2023_Cell", "10.1016/j.cell.2023.08.037"),
    ("Leng2022_NatNeuro", "10.1038/s41593-022-01183-6"),
    ("Sadick2022_Neuron", "10.1016/j.neuron.2022.03.001"),
    ("Jaekel2019_Nat", "10.1038/s41586-019-0903-2"),
    ("Mathys2019_Nat", "10.1038/s41586-019-1195-2"),
    ("Green2024_Nat", "10.1038/s41586-024-07871-6"),
    ("McKenzie2018_SciRep", "10.1038/s41598-018-27293-5"),
    ("Darmanis2015_PNAS", "10.1073/pnas.1507125112"),
    ("Lake2018_NatBiotech", "10.1038/nbt.4038"),
    ("Velmeshev2019_Sci", "10.1126/science.aav8130"),
    ("Hasel2021_NatNeuro", "10.1038/s41593-021-00905-6"),
    ("Mathys2023_Cell", "10.1016/j.cell.2023.08.039"),
    ("Gerrits2021_ActaNeuro", "10.1007/s00401-021-02263-w"),
    ("KerenShaul2017_Cell", "10.1016/j.cell.2017.05.018"),
    ("Liddelow2017_Nat", "10.1038/nature21029"),
]

found = []
for name, doi in DOIS:
    q = urllib.parse.quote(f'DOI:"{doi}"')
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&format=json&resultType=core"
    try:
        data = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
        hits = data.get("resultList", {}).get("result", [])
        if hits:
            h = hits[0]
            pmcid = h.get("pmcid", "")
            oa = h.get("isOpenAccess", "")
            has_supp = h.get("hasSuppl", "")
            yr = h.get("pubYear", "")
            jrn = h.get("journalInfo", {}).get("journal", {}).get("medlineAbbreviation", "")
            vol = h.get("journalInfo", {}).get("volume", "")
            pg = h.get("pageInfo", "")
            au = h.get("authorString", "")[:45]
            print(f"{name:22s} | {pmcid:11s} | OA={oa} | supp={has_supp} | {jrn} {vol}, {pg} ({yr}) | {au}")
            found.append((name, pmcid, oa, has_supp, doi))
        else:
            print(f"{name:22s} | NOT FOUND")
    except Exception as e:
        print(f"{name:22s} | ERROR: {e}")

# Download supplementary ZIPs directly from Europe PMC for key OA studies with hasSuppl=Y!
target_download = ["Olah2020_NatComm", "Green2024_Nat", "McKenzie2018_SciRep", "Gerrits2021_ActaNeuro", "Sun2023_Cell", "Leng2022_NatNeuro", "Sadick2022_Neuron", "Darmanis2015_PNAS"]
for name, pmcid, oa, has_supp, doi in found:
    if name in target_download and pmcid and has_supp == "Y":
        supp_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"
        zpath = OUT / f"{name}_{pmcid}_supp.zip"
        if not zpath.exists():
            try:
                urllib.request.urlretrieve(supp_url, zpath)
                sz = zpath.stat().st_size
                print(f"  [EPMC SUPP] {name} ({pmcid}) -> {sz // 1024} KB")
                try:
                    with zipfile.ZipFile(zpath) as zf:
                        print("    contents:", zf.namelist()[:12])
                except Exception as ze:
                    print("    not zip:", ze)
            except Exception as e:
                print(f"  [EPMC SUPP FAIL] {name} ({pmcid}): {e}")
