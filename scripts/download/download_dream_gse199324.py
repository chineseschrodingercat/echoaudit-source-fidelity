"""Download DREAM 2024 GSE199324 physical wet-lab RNA-seq (symbol counts & TPM) and verify
directly against MOESM4 Supplementary Data 3-6 (16 cell types) vs Supplementary Data 7-8 (13 cell types)
to establish 100% ground-truth correspondence before any signature evaluation."""
from pathlib import Path
import sys
import urllib.request
import openpyxl
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

OUT = ROOT / "temp" / "data" / "dream_gse199324"
OUT.mkdir(parents=True, exist_ok=True)

urls = {
    "GSE199324_symbol_tpm.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199324/suppl/GSE199324_symbol_tpm.csv.gz",
    "GSE199324_symbol_counts.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199324/suppl/GSE199324_symbol_counts.csv.gz",
    "DREAM2024_MOESM4.xlsx": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-50618-0/MediaObjects/41467_2024_50618_MOESM4_ESM.xlsx",
}
for fn, u in urls.items():
    dst = OUT / fn
    if not dst.exists():
        print(f"Downloading {fn}...", flush=True)
        urllib.request.urlretrieve(u, dst)
    print(f"  [OK] {fn}: {dst.stat().st_size / 1e6:.2f} MB")

dst_xlsx = OUT / "DREAM2024_MOESM4.xlsx"

# Load TPM matrix and inspect sample column names & dimensions
tpm = pd.read_csv(OUT / "GSE199324_symbol_tpm.csv.gz", index_col=0)
print(f"\nTPM matrix shape: {tpm.shape}")
print("First 15 cols:", list(tpm.columns[:15]))
admix_cols = sorted([c for c in tpm.columns if c.startswith("BM") or c.startswith("RM")])
purif_cols = sorted([c for c in tpm.columns if c not in admix_cols])
print(f"Admixture cols: {len(admix_cols)} | Purified cols: {len(purif_cols)}")
print("Purified cols:", purif_cols)

# Load BOTH S3-6 (16 CT) and S7-8 (13 CT) cleanly
wb = openpyxl.load_workbook(dst_xlsx, read_only=True, data_only=True)
def load_s36(sheets):
    dfs = []
    for sh in sheets:
        rows = list(wb[sh].iter_rows(values_only=True))
        hdr = ["Mixture"] + [str(x).strip() for x in rows[0][1:]]
        data = [r[:len(hdr)] for r in rows[4:] if len(r) > 0 and r[0] is not None and (str(r[0]).startswith("BM") or str(r[0]).startswith("RM"))]
        df = pd.DataFrame(data, columns=hdr)
        df["Cohort"] = "A" if sh in ("Supplementary Data 3", "Supplementary Data 4") else "B"
        dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    for c in out.columns:
        if c not in ("Mixture", "Cohort"):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.set_index("Mixture")

def load_s78(sheets):
    dfs = []
    for sh in sheets:
        rows = list(wb[sh].iter_rows(values_only=True))
        hdr = ["Mixture"] + [str(x).strip() for x in rows[1][1:]]
        data = [r[:len(hdr)] for r in rows[4:] if len(r) > 0 and r[0] is not None and (str(r[0]).startswith("BM") or str(r[0]).startswith("RM"))]
        df = pd.DataFrame(data, columns=hdr)
        df["Cohort"] = "A" if sh == "Supplementary Data 7" else "B"
        dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    for c in out.columns:
        if c not in ("Mixture", "Cohort"):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.set_index("Mixture")

df36 = load_s36(["Supplementary Data 3", "Supplementary Data 4", "Supplementary Data 5", "Supplementary Data 6"])
df78 = load_s78(["Supplementary Data 7", "Supplementary Data 8"])
wb.close()

# PHYSICAL GROUND-TRUTH IDENTITY CHECK: Which table (S3-6 vs S7-8) actually produced GSE199324_symbol_tpm?!
# Check correlation of canonical markers (breast KRT19/ESR1, CRC CDX2/EPCAM, Fibro COL1A1/DCN, Endo PECAM1/CLDN5,
# Neutrophil CSF3R/FCGR3B/CXCR2, Naive_CD8 CD8A/CCR7, Treg FOXP3, Macro C1QA/CD163, NK NKG7/GNLY) against S3-6 vs S7-8!
print("\n=== PHYSICAL IDENTITY CHECK: DOES GSE199324 MATCH S3-6 (16 CT) OR S7-8 (13 CT)? ===")
common = sorted(set(admix_cols) & set(df36.index) & set(df78.index))
print(f"Common admixtures: {len(common)}")
checks = [
    ("Breast cancer (ESR1)", "ESR1", "breast"),
    ("CRC cancer (CDX2)", "CDX2", "CRC"),
    ("Fibroblasts (COL1A1)", "COL1A1", "Fibroblasts"),
    ("Endothelial (PECAM1)", "PECAM1", "Endothelial_cells"),
    ("Tregs (FOXP3)", "FOXP3", "Tregs"),
    ("Macrophages (C1QA)", "C1QA", "Macrophages"),
    ("Monocytes (CD14)", "CD14", "Monocytes"),
    ("NK cells (KIR2DL3/KLRF1)", "KLRF1", "NK_cells"),
    ("CD8 T (CD8A)", "CD8A", "Memory_CD8_T_cells"),
    ("Neutrophils (CSF3R)", "CSF3R", "Neutrophils"),
    ("Neutrophils (CXCR2)", "CXCR2", "Neutrophils"),
    ("Neutrophils (FCGR3B)", "FCGR3B", "Neutrophils"),
    ("B cells (MS4A1)", "MS4A1", "Naive_B_cells"),
    ("Memory B (CD27)", "CD27", "Memory_B_cells"),
]
for lbl, gene, col in checks:
    if gene not in tpm.index:
        print(f"  {lbl:26s}: gene missing")
        continue
    vals = tpm.loc[gene, common].to_numpy(dtype=float)
    r36 = spearmanr(vals, df36.loc[common, col].to_numpy(dtype=float)).statistic if col in df36.columns else np.nan
    r78 = spearmanr(vals, df78.loc[common, col].to_numpy(dtype=float)).statistic if col in df78.columns else np.nan
    med_v = np.median(vals); max_v = np.max(vals)
    print(f"  {lbl:26s}: med={med_v:7.1f}, max={max_v:8.1f} | vs S3-6 rho={r36:+.3f} | vs S7-8 rho={r78:+.3f}")

# Also check if linear combination of Purified cells with S3-6 vs S7-8 reconstructs the 96 admixtures!
# Check specifically BM1 (S3-6: CRC=0.80, Fibro=0.0175, Endo=0.0375 vs S7-8: CRC=0.82, Fibro=0.01, Endo=0.01)
df36.to_csv(OUT / "dream_props_S3_S6_16ct.tsv", sep="\t")
df78.to_csv(OUT / "dream_props_S7_S8_13ct.tsv", sep="\t")
print("\n[SAVED] dream_props_S3_S6_16ct.tsv & dream_props_S7_S8_13ct.tsv")
