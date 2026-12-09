"""Download additional public GitHub signature repositories and reference
deconvolution matrices into data/.
"""
from pathlib import Path
import json
import re
import urllib.parse
import urllib.request

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA as ROOT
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

# 1. GitHub repos: Swarbricklab-code/BrCa_cell_atlas, meta-cancer/scPLC, cansysbio/ConsensusTME, hanjunwei-lab/smdic
gh_repos = [
    ("Swarbricklab-code/BrCa_cell_atlas", ROOT / "signatures/non_stanford_ecosystems/swarbrick_ng2021"),
    ("meta-cancer/scPLC", ROOT / "signatures/cns_pancan_atlases/xue_nature2022_hcc_tan"),
    ("cansysbio/ConsensusTME", ROOT / "signatures/classic_bulk_immune/bindea_consensustme"),
    ("hanjunwei-lab/SMDIC", ROOT / "signatures/classic_bulk_immune/bindea_smdic"),
]
for repo, dst_root in gh_repos:
    try:
        info = json.loads(fetch_bytes(f"https://api.github.com/repos/{repo}", timeout=15).decode())
        br = info.get("default_branch", "main")
        tree = json.loads(fetch_bytes(f"https://api.github.com/repos/{repo}/git/trees/{br}?recursive=1", timeout=20).decode())
        paths = [t["path"] for t in tree.get("tree", []) if t["type"] == "blob"]
        print(f"\n[GH OK] {repo} ({br}): {len(paths)} files", flush=True)
        interesting = [p for p in paths if any(k in p.lower() for k in ["ecotype", "sig", "marker", "deg", "bindea", "neut", "tan", "data/", "gene", ".gmt", ".csv", ".tsv", ".xlsx", ".rda", ".rds"])]
        for p in interesting[:30]:
            print("   ", p, flush=True)
        for p in interesting:
            if p.lower().endswith((".gmt", ".csv", ".tsv", ".txt", ".xlsx", ".rda", ".rdata", ".rds")) and not any(x in p.lower() for x in ["seurat", "loom", "h5", "matrix", "counts"]):
                # Skip huge >20MB files by checking size from tree
                sz = next((t.get("size", 0) for t in tree["tree"] if t["path"] == p), 0)
                if sz < 25_000_000:
                    save_url(f"https://raw.githubusercontent.com/{repo}/{br}/{urllib.parse.quote(p)}", dst_root / p, f"{repo}/{p}")
    except Exception as e:
        print(f"[GH ERR] {repo}: {e}", flush=True)

# 2. Check Nature / Springer article pages with broad regex for any moesm / ESM / supp file URL
print("\n=== SPRINGER NATURE FULL ESM REGEX CHECK ===", flush=True)
nat_pages = [
    ("xue_nature2022", "https://www.nature.com/articles/s41586-022-05400-x", ROOT / "signatures/cns_pancan_atlases/xue_nature2022_hcc_tan"),
    ("tharp_natcancer2024", "https://www.nature.com/articles/s43018-024-00775-4", ROOT / "signatures/cns_pancan_atlases/tharp_natcancer2024_coltam"),
    ("swarbrick_ng2021", "https://www.nature.com/articles/s41588-021-00911-1", ROOT / "signatures/non_stanford_ecosystems/swarbrick_ng2021"),
    ("spatial_ecotyper_2026", "https://www.nature.com/articles/s41586-026-10452-4", ROOT / "ecotyper_official/spatial_ecotyper_2026/nature_esm"),
]
for tag, url, dst in nat_pages:
    try:
        html = fetch_bytes(url, timeout=25).decode("utf-8", errors="ignore")
        links = sorted(set(re.findall(r'https?://[^\s"\'<>]*(?:MOESM|ESM|esm)[^\s"\'<>]*\.(?:xlsx|xls|csv|tsv|txt|zip)', html, re.I)))
        print(f"\n[{tag}] html={len(html):,} B | MOESM/ESM tabular links ({len(links)}):", flush=True)
        for u in links:
            fn = u.split("/")[-1].split("?")[0]
            print(f"    {fn}: {u}", flush=True)
            save_url(u, dst / fn, f"{tag}/{fn}")
        # Also check if article has "Supplementary Table" text or open access
        supp_mentions = len(re.findall(r'MOESM\d+', html))
        print(f"    MOESM mentions in HTML: {supp_mentions}", flush=True)
        if supp_mentions > 0 and not links:
            moesms = sorted(set(re.findall(r'https?://[^\s"\'<>]*MOESM\d+[^\s"\'<>]*', html)))
            print(f"    Sample MOESM URLs: {moesms[:10]}", flush=True)
    except Exception as e:
        print(f"[{tag}] err: {e}", flush=True)

# 3. Search GitHub for official repos of Zheng 2021, Ma 2024 B cell, Ng 2024 T3, Kieffer 2020, Tharp 2024
print("\n=== GITHUB REPO SEARCH FOR REMAINING PAPERS ===", flush=True)
for q in ["adj4857", "abe6474", "adf6493", "CD-19-1384", "T_cell_pan_cancer zheng", "pan-cancer B cell Ma 2024", "SlimR Markers_list_PCTIT"]:
    try:
        res = json.loads(fetch_bytes(f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}&per_page=5", timeout=15).decode())
        items = [(i["full_name"], i["stargazers_count"], (i.get("description") or "")[:70]) for i in res.get("items", [])]
        print(f"  query='{q}': {items}", flush=True)
    except Exception as e:
        print(f"  query='{q}' err: {e}", flush=True)
