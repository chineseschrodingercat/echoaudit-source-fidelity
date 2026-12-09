"""Download public EcoTyper repositories (Carcinoma, Lymphoma, Sarcoma,
Spatial EcoTyper) and curated ecosystem signature files into data/.
"""
from pathlib import Path
import json
import re
import time
import urllib.request

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA as ROOT
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def fetch_bytes(url, timeout=45):
    return urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=timeout).read()

def save_url(url, dst: Path, label: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100:
        print(f"  [SKIP] {label}: {dst.name} ({dst.stat().st_size:,} B)", flush=True)
        return True
    try:
        data = fetch_bytes(url, timeout=60)
        dst.write_bytes(data)
        print(f"  [OK] {label}: {dst.name} ({len(data):,} B)", flush=True)
        return True
    except Exception as e:
        print(f"  [ERR] {label} ({url}): {e}", flush=True)
        return False

# ==============================================================================
# 1A. spatial EcoTyper (Nature June 2026, digitalcytometry/spatialecotyper)
# ==============================================================================
print("=== 1A. SPATIAL ECOTYPER (Nature 2026) ===", flush=True)
se_dir = ROOT / "ecotyper_official" / "spatial_ecotyper_2026"
se_raw = "https://raw.githubusercontent.com/digitalcytometry/spatialecotyper/main"
for rel in [
    "R/DeconvoluteSE.R",
    "R/NMFpredict.R",
    "R/SpatialEcoTyper.R",
    "R/MultiSpatialEcoTyper.R",
    "R/IntegrateSpatialEcoTyper.R",
    "vignettes/Recovery_Bulk.Rmd",
    "inst/extdata/SE_CellStates.rds",
    "inst/extdata/SE_consensus_markers.rds",
    "inst/extdata/SE_recovery_model.rds",
]:
    save_url(f"{se_raw}/{rel}", se_dir / rel, f"SpatialEcoTyper/{rel}")

# Check spatialecotyper.stanford.edu/download.php for Bulk_SE_Recovery_W.rds
print("  Checking spatialecotyper.stanford.edu/download.php for Bulk_SE_Recovery_W.rds...", flush=True)
try:
    dl_html = fetch_bytes("https://spatialecotyper.stanford.edu/download.php", timeout=30).decode("utf-8", errors="ignore")
    (se_dir / "stanford_download_page.html").write_text(dl_html, encoding="utf-8")
    cand = sorted(set(re.findall(r'(?:href|src)=["\']([^"\']*(?:Bulk_SE_Recovery_W|\.rds|\.zip|\.txt|\.tsv)[^"\']*)["\']', dl_html, re.I)))
    print(f"  Found {len(cand)} candidate links on download.php: {cand[:20]}", flush=True)
    # Also check inc.public.vignettes.php / direct Bulk_SE_Recovery_W.rds paths
    for u in cand:
        full_u = u if u.startswith("http") else ("https://spatialecotyper.stanford.edu/" + u.lstrip("/"))
        if "bulk_se_recovery_w" in full_u.lower() or "w.rds" in full_u.lower():
            save_url(full_u, se_dir / "inst/extdata/Bulk_SE_Recovery_W.rds", "SpatialEcoTyper/Bulk_SE_Recovery_W.rds")
except Exception as e:
    print(f"  download.php err: {e}", flush=True)

# Also parse vignettes/Recovery_Bulk.Rmd for any explicit download.file URL
rmd_p = se_dir / "vignettes/Recovery_Bulk.Rmd"
if rmd_p.exists():
    txt = rmd_p.read_text(encoding="utf-8", errors="ignore")
    for line in txt.splitlines():
        if any(k in line.lower() for k in ["bulk_se", "recovery_w", "download.file", "readrds"]):
            print("    [Rmd]", line.strip(), flush=True)

# ==============================================================================
# 1B. sarcoma EcoTyper (Subramanian et al., Nature Cancer 2024, ejmoding/sarcomaecotyper)
# ==============================================================================
print("\n=== 1B. SARCOMA ECOTYPER (Nature Cancer 2024) ===", flush=True)
sarc_dir = ROOT / "ecotyper_official" / "sarcoma_ecotyper_2024"
try:
    tree = json.loads(fetch_bytes("https://api.github.com/repos/ejmoding/sarcomaecotyper/git/trees/master?recursive=1").decode())
    sarc_raw = "https://raw.githubusercontent.com/ejmoding/sarcomaecotyper/master"
    paths = [t["path"] for t in tree.get("tree", []) if t["type"] == "blob"]
    want = [
        p for p in paths
        if p.endswith(("W.txt", "gene_info.txt", "initial_gene_info.txt", "mapping_to_initial_states.txt",
                       "ecotypes.txt", "mapping_all_states.txt", "rank_data.txt"))
        or p.endswith(".R")
    ]
    print(f"  Found {len(want)} official Sarcoma EcoTyper files to fetch.", flush=True)
    for p in sorted(want):
        save_url(f"{sarc_raw}/{p}", sarc_dir / p, f"SarcomaEcoTyper/{p}")
except Exception as e:
    print(f"  Sarcoma EcoTyper tree err: {e}", flush=True)

# ==============================================================================
# 2. non-stanford multicellular ecosystem controls
#    (A) Wu sz / Swarbrick Nat Genet 2021 (10.1038/s41588-021-00911-1, PMC9044823)
#    (B) Combes / Krummel Cell 2022 (10.1016/j.cell.2021.12.004, PMC8862608)
#    (C) Kotlov / Bagaev Cancer Discov 2021 (10.1158/2159-8290.CD-20-0839, PMC8178179, BostonGene/LymphomaMap?)
# ==============================================================================
print("\n=== 2. NON-STANFORD MULTICELLULAR ECOSYSTEMS ===", flush=True)
ns_dir = ROOT / "signatures" / "non_stanford_ecosystems"
ns_dir.mkdir(parents=True, exist_ok=True)

# (A) Swarbrick Nat Genet 2021 — fetch Nature article HTML for Springer ESM links + check Swarbrick GitHub
try:
    html = fetch_bytes("https://www.nature.com/articles/s41588-021-00911-1", timeout=30).decode("utf-8", errors="ignore")
    esms = sorted(set(re.findall(r'https://static-content\.springer\.com/esm/[^"\']+', html)))
    print(f"  [Swarbrick NG 2021] found {len(esms)} Springer ESM files:", flush=True)
    for u in esms:
        fn = u.split("/")[-1].split("?")[0]
        print(f"    {fn} -> {u}", flush=True)
        if fn.endswith((".xlsx", ".xls", ".csv", ".txt", ".zip")):
            save_url(u, ns_dir / "swarbrick_ng2021" / fn, f"Swarbrick/{fn}")
except Exception as e:
    print(f"  [Swarbrick NG 2021] err: {e}", flush=True)

# (B) Combes / Krummel Cell 2022 — Elsevier pii lookup via CrossRef + ars.els-cdn.com mmc1..mmc8
try:
    cr = json.loads(fetch_bytes("https://api.crossref.org/works/10.1016%2Fj.cell.2021.12.004").decode())
    pii = cr["message"].get("alternative-id", [""])[0]
    print(f"  [Combes Cell 2022] PII={pii}", flush=True)
    if pii:
        for i in range(1, 9):
            for ext in ("xlsx", "csv", "zip"):
                u = f"https://ars.els-cdn.com/content/image/1-s2.0-{pii}-mmc{i}.{ext}"
                try:
                    req = urllib.request.Request(u, headers=H, method="HEAD")
                    with urllib.request.urlopen(req, timeout=10) as r:
                        if r.status == 200:
                            save_url(u, ns_dir / "combes_cell2022" / f"combes_cell2022_mmc{i}.{ext}", f"Combes/mmc{i}.{ext}")
                            break
                except Exception:
                    pass
except Exception as e:
    print(f"  [Combes Cell 2022] err: {e}", flush=True)

# (C) Kotlov / Bagaev Cancer Discovery 2021 (LymphomaMap / BostonGene GitHub check + EuropePMC supp zip)
for gh in ["BostonGene/DLBCL", "BostonGene/LME", "BostonGene/LymphomaMap", "BostonGene/Kassandra"]:
    try:
        info = json.loads(fetch_bytes(f"https://api.github.com/repos/{gh}", timeout=12).decode())
        br = info.get("default_branch", "main")
        tree = json.loads(fetch_bytes(f"https://api.github.com/repos/{gh}/git/trees/{br}?recursive=1", timeout=15).decode())
        paths = [t["path"] for t in tree.get("tree", []) if t["type"] == "blob"]
        print(f"  [GH OK] {gh} ({br}): {len(paths)} files -> {[p for p in paths if any(k in p.lower() for k in ['gmt','sig','fges','gene','tsv','csv','txt'])][:15]}", flush=True)
        for p in paths:
            if any(p.lower().endswith(ext) for ext in (".gmt", ".tsv", ".csv", ".txt", ".xlsx")) and len(p) < 100:
                save_url(f"https://raw.githubusercontent.com/{gh}/{br}/{p}", ns_dir / gh.replace("/", "_") / p, f"{gh}/{p}")
    except Exception as e:
        print(f"  [GH] {gh}: {e}", flush=True)

# Also check BostonGene org repos list
try:
    repos = json.loads(fetch_bytes("https://api.github.com/orgs/BostonGene/repos?per_page=50", timeout=15).decode())
    print("  [BostonGene org repos]:", [r["name"] for r in repos], flush=True)
except Exception as e:
    print("  [BostonGene org err]:", e, flush=True)

# Also check EuropePMC supplementary files API for Kotlov PMC8178179, Swarbrick PMC9044823, Combes PMC8862608, Ng PMC11087151
for tag, pmcid in [("Kotlov_CD2021", "PMC8178179"), ("Ng_Science2024", "PMC11087151"), ("Elyada_CD2019", "PMC6727640"), ("Sarcoma_NC2024", "PMC11058033")]:
    u = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"
    try:
        req = urllib.request.Request(u, headers=H, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as r:
            print(f"  [EPMC Supp OK] {tag} ({pmcid}): status={r.status}, len={r.headers.get('Content-Length')}", flush=True)
    except Exception as e:
        print(f"  [EPMC Supp] {tag} ({pmcid}): {e}", flush=True)
