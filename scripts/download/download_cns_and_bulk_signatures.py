"""Download public single-cell subcluster atlas supplementary tables and
classic bulk immune signature libraries into data/signatures/.
"""
from pathlib import Path
import json
import re
import urllib.parse
import urllib.request

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA as ROOT
SIG3 = ROOT / "signatures" / "cns_pancan_atlases"
SIG4 = ROOT / "signatures" / "classic_bulk_immune"
DECONV = ROOT / "deconvolution_tools"
for d in (SIG3, SIG4, DECONV):
    d.mkdir(parents=True, exist_ok=True)

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def fetch_bytes(url, timeout=25):
    return urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=timeout).read()

def save_url(url, dst: Path, label: str, timeout=35):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 200:
        print(f"  [SKIP] {label}: {dst.name} ({dst.stat().st_size:,} B)", flush=True)
        return True
    try:
        data = fetch_bytes(url, timeout=timeout)
        dst.write_bytes(data)
        print(f"  [OK] {label}: {dst.name} ({len(data):,} B)", flush=True)
        return True
    except Exception as e:
        print(f"  [MISS] {label}: {e}", flush=True)
        return False

# ==============================================================================
# Part 1: elsevier / cell press official supplementary tables (ars.els-cdn.com)
# ==============================================================================
print("=== PART 1: ELSEVIER / CELL PRESS OFFICIAL SUPPLEMENTARY TABLES ===", flush=True)
elsevier_papers = [
    ("tang_cell2023_nk", "10.1016/j.cell.2023.07.034", SIG3, range(1, 9)),
    ("cheng_cell2021_myeloid", "10.1016/j.cell.2021.01.010", SIG3, range(1, 9)),
    ("yang_cell2024_bcell_taab", "10.1016/j.cell.2024.06.038", SIG3, range(1, 9)),
    ("huang_cc2022_apcaf", "10.1016/j.ccell.2022.04.011", SIG3, range(1, 9)),
    ("goveia_cc2020_ec", "10.1016/j.ccell.2019.12.001", SIG3, range(1, 9)),
    ("thorsson_immunity2018", "10.1016/j.immuni.2018.03.023", SIG4, range(1, 8)),
    ("bindea_immunity2013", "10.1016/j.immuni.2013.10.003", SIG4, range(1, 6)),
    ("charoentong_celrep2017", "10.1016/j.celrep.2016.12.019", SIG4, range(1, 8)),
]

for tag, doi, base_dir, rng in elsevier_papers:
    try:
        cr = json.loads(fetch_bytes(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}", timeout=15).decode())
        pii = cr["message"].get("alternative-id", [""])[0]
        print(f"\n[{tag}] DOI={doi} PII={pii}", flush=True)
        if not pii:
            continue
        found_any = 0
        for i in rng:
            for ext in ("xlsx", "xls", "csv", "zip"):
                u = f"https://ars.els-cdn.com/content/image/1-s2.0-{pii}-mmc{i}.{ext}"
                try:
                    req = urllib.request.Request(u, headers=H, method="HEAD")
                    with urllib.request.urlopen(req, timeout=8) as r:
                        if r.status == 200:
                            save_url(u, base_dir / tag / f"{tag}_mmc{i}.{ext}", f"{tag}/mmc{i}.{ext}")
                            found_any += 1
                            break
                except Exception:
                    pass
        print(f"  -> {tag}: {found_any} tabular mmc files fetched.", flush=True)
    except Exception as e:
        print(f"  [{tag}] CrossRef err: {e}", flush=True)

# ==============================================================================
# Part 2: springer nature official ESM tables (Xue Nature 2022, Tharp Nat Cancer 2024)
# ==============================================================================
print("\n=== PART 2: SPRINGER NATURE ESM TABLES ===", flush=True)
nature_papers = [
    ("xue_nature2022_hcc_tan", "https://www.nature.com/articles/s41586-022-05400-x", SIG3),
    ("tharp_natcancer2024_coltam", "https://www.nature.com/articles/s43018-024-00775-4", SIG3),
]
for tag, url, base_dir in nature_papers:
    try:
        html = fetch_bytes(url, timeout=25).decode("utf-8", errors="ignore")
        esms = sorted(set(re.findall(r'https://static-content\.springer\.com/esm/[^"\']+', html)))
        print(f"\n[{tag}] found {len(esms)} ESM links:", flush=True)
        for u in esms:
            fn = u.split("/")[-1].split("?")[0]
            if fn.endswith((".xlsx", ".xls", ".csv", ".txt", ".zip")):
                save_url(u, base_dir / tag / fn, f"{tag}/{fn}")
    except Exception as e:
        print(f"  [{tag}] err: {e}", flush=True)

# ==============================================================================
# Part 3: europe PMC supplementary zips & science / cancer discovery papers
# ==============================================================================
print("\n=== PART 3: EUROPE PMC & SCIENCE / CANCER DISCOVERY ===", flush=True)
epmc_targets = [
    ("ng_science2024_neut", "10.1126/science.adf6493", SIG3),
    ("zheng_science2021_tcell", "10.1126/science.abe6474", SIG3),
    ("ma_science2024_bcell", "10.1126/science.adj4857", SIG3),
    ("elyada_cd2019_caf", "10.1158/2159-8290.CD-19-0094", SIG3),
    ("kieffer_cd2020_caf", "10.1158/2159-8290.CD-19-1384", SIG3),
]
for tag, doi, base_dir in epmc_targets:
    try:
        q = urllib.parse.quote(f'DOI:"{doi}"')
        res = json.loads(fetch_bytes(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&format=json", timeout=15).decode())
        hits = res.get("resultList", {}).get("result", [])
        pmcid = hits[0].get("pmcid", "") if hits else ""
        print(f"\n[{tag}] DOI={doi} PMCID={pmcid}", flush=True)
        if pmcid:
            u = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"
            save_url(u, base_dir / tag / f"{pmcid}_supp.zip", f"{tag}/{pmcid}_supp.zip", timeout=45)
    except Exception as e:
        print(f"  [{tag}] err: {e}", flush=True)

# ==============================================================================
# Part 4: github classic bulk immune libraries & deconvolution tools
# ==============================================================================
print("\n=== PART 4: GITHUB BULK IMMUNE & DECONVOLUTION REPOS ===", flush=True)

# 4A. xCell (dviraran/xCell)
for rel in ["data/xCell.data.rda", "R/xCell.R", "Dev_scripts/signatures_functions.R"]:
    save_url(f"https://raw.githubusercontent.com/dviraran/xCell/master/{rel}", SIG4 / "xcell_2017" / rel, f"xCell/{rel}")

# 4B. TIDEpy (liulab-dfci/TIDEpy)
for rel in ["tidepy/data/Gene_Ref.pkl", "tidepy/data/model.pkl", "tidepy/pred.py", "tidepy/model.py", "tidepy/utils.py"]:
    save_url(f"https://raw.githubusercontent.com/liulab-dfci/TIDEpy/master/{rel}", SIG4 / "tide_2018" / rel, f"TIDEpy/{rel}")

# 4C. BayesPrism (Danko-Lab/BayesPrism)
try:
    tree = json.loads(fetch_bytes("https://api.github.com/repos/Danko-Lab/BayesPrism/git/trees/main?recursive=1", timeout=15).decode())
    for t in tree.get("tree", []):
        p = t["path"]
        if t["type"] == "blob" and (p.startswith("BayesPrism/R/") or p.startswith("BayesPrism/inst/extdata/")):
            save_url(f"https://raw.githubusercontent.com/Danko-Lab/BayesPrism/main/{p}", DECONV / "BayesPrism" / p, f"BayesPrism/{p}")
except Exception as e:
    print(f"  BayesPrism tree err: {e}", flush=True)

# 4D. ruppinlab/decodem (check for codefacs code)
try:
    tree = json.loads(fetch_bytes("https://api.github.com/repos/ruppinlab/DECODEM/git/trees/main?recursive=1", timeout=15).decode())
    paths = [t["path"] for t in tree.get("tree", []) if t["type"] == "blob"]
    print(f"  [ruppinlab/DECODEM] {len(paths)} files: {paths[:20]}", flush=True)
    for p in paths:
        if any(k in p.lower() for k in ["codefacs", "deconv", ".r", ".py"]) and len(p) < 100:
            save_url(f"https://raw.githubusercontent.com/ruppinlab/DECODEM/main/{p}", DECONV / "CODEFACS_DECODEM" / p, f"DECODEM/{p}")
except Exception as e:
    print(f"  DECODEM err: {e}", flush=True)

# 4E. icbi-lab/immunedeconv key signature files
for rel in [
    "inst/extdata/quantiseq/TIL10_signature.txt",
    "inst/extdata/abis/sigmatrixRNAseq.txt",
    "inst/extdata/estimate/estimate_genes.rds",
]:
    save_url(f"https://raw.githubusercontent.com/icbi-lab/immunedeconv/master/{rel}", SIG4 / "immunedeconv" / rel, f"immunedeconv/{rel}")

print("\n=== GROUP 3 & 4 DOWNLOAD PASS COMPLETE ===", flush=True)
