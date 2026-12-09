"""Download DepMap 24Q4 expression/copy-number files and TCGA Pan-Cancer
Atlas RNA-seq and survival tables from Figshare+ and UCSC Xena.
"""
from pathlib import Path
import time
import urllib.request

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA as ROOT
DEPMAP_DIR = ROOT / "depmap_24q4"
TCGA_DIR = ROOT / "tcga_pancan"
DEPMAP_DIR.mkdir(parents=True, exist_ok=True)
TCGA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

TARGETS = [
    (
        DEPMAP_DIR / "OmicsAbsoluteCNGene.csv",
        "https://ndownloader.figshare.com/files/51065303",
        "DepMap 24Q4 Absolute CN Gene",
    ),
    (
        DEPMAP_DIR / "OmicsCNGene.csv",
        "https://ndownloader.figshare.com/files/51065324",
        "DepMap 24Q4 Relative Log2 CN Gene",
    ),
    (
        TCGA_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp.tsv",
        "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp",
        "TCGA-CDR Curated Survival",
    ),
    (
        TCGA_DIR / "TCGA_phenotype_denseDataOnlyDownload.tsv.gz",
        "https://pancanatlas.xenahubs.net/download/TCGA_phenotype_denseDataOnlyDownload.tsv.gz",
        "TCGA Pan-Cancer Phenotype",
    ),
    (
        TCGA_DIR / "Subtype_Immune_Model_Based.txt.gz",
        "https://pancanatlas.xenahubs.net/download/Subtype_Immune_Model_Based.txt.gz",
        "Thorsson Immunity 2018 TCGA Immune Subtypes",
    ),
    (
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
        "https://pancanatlas.xenahubs.net/download/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
        "TCGA Pan-Cancer Batch-Corrected RNA-seq",
    ),
]


def download_stream(dst: Path, url: str, label: str):
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"[SKIP] {label}: {dst.name} already exists ({dst.stat().st_size:,} bytes)", flush=True)
        return
    t0 = time.time()
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[START] {label} -> {dst.name}", flush=True)
    req = urllib.request.Request(url, headers=HEADERS)
    total = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    tmp.replace(dst)
    print(f"[OK] {label}: {total:,} bytes in {time.time()-t0:.1f}s", flush=True)


def main():
    for dst, url, label in TARGETS:
        try:
            download_stream(dst, url, label)
        except Exception as e:
            print(f"[ERR] {label}: {e}", flush=True)


if __name__ == "__main__":
    main()
