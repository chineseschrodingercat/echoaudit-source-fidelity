"""Fast single-pass HDF5 aggregation of Huuki-Myers 2025 DLPFC snRNA-seq (77,604 nuclei x 36,601 genes)
into exact per-(Sample, cellType_broad_hc) UMI count matrices and nucleus counts,
and verify exact alignment with RNAScope_prop.tsv and rse_gene_coldata.tsv.
"""
from __future__ import annotations

import time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
D = ROOT / "temp" / "data" / "brain_dlpfc"
H5 = D / "bioc_cache" / "sce_DLPFC_unzipped" / "sce_DLPFC_annotated" / "assays.h5"

t0 = time.time()
meta = pd.read_table(D / "sce_cell_metadata.tsv.gz")
rd = pd.read_table(D / "sce_rowdata.tsv")
print(f"Meta shape: {meta.shape} | RowData shape: {rd.shape}")

with h5py.File(H5, "r") as f:
    print("HDF5 keys:", list(f.keys()))
    for k in f.keys():
        ds = f[k]
        print(f"  {k}: shape={ds.shape}, dtype={ds.dtype}, chunks={ds.chunks}")
    ds = f["assay001"]  # counts in SingleCellExperiment HDF5 export (usually cells x genes in C-order!)
    n0, n1 = ds.shape
    # Check orientation: meta has 77,604 cells, rd has 36,601 genes
    cells_first = (n0 == len(meta) and n1 == len(rd))
    print(f"Using assay001 shape=({n0}, {n1}), cells_first={cells_first}")
    assert cells_first or (n0 == len(rd) and n1 == len(meta)), "Shape mismatch!"

    # Build exact group index for (Sample, cellType_broad_hc)
    ct_vals = meta["cellType_broad_hc"].fillna("Ambiguous").astype(str).to_numpy()
    smp_vals = meta["Sample"].astype(str).to_numpy()
    grp_keys = np.array([f"{s}|{c}" for s, c in zip(smp_vals, ct_vals)])
    u_grps, inv = np.unique(grp_keys, return_inverse=True)
    G = len(rd)
    K = len(u_grps)
    agg = np.zeros((K, G), dtype=np.float64)

    chunk = 2000
    n_cells = len(meta)
    for start in range(0, n_cells, chunk):
        end = min(start + chunk, n_cells)
        block = ds[start:end, :] if cells_first else ds[:, start:end].T
        block = np.asarray(block, dtype=np.float64)
        np.add.at(agg, inv[start:end], block)
        if (start // chunk) % 10 == 0:
            print(f"  processed {end}/{n_cells} nuclei ({time.time()-t0:.1f}s)", flush=True)

# Verify library sums against meta['sum']!
cell_sums_meta = meta.groupby(["Sample", "cellType_broad_hc"], dropna=False)["sum"].sum()
agg_sums = agg.sum(axis=1)
chk_diffs = []
for i, gk in enumerate(u_grps):
    s, c = gk.split("|", 1)
    if (s, c) in cell_sums_meta.index:
        chk_diffs.append(abs(agg_sums[i] - float(cell_sums_meta.loc[(s, c)])))
print(f"Max UMI sum diff vs colData$sum: {max(chk_diffs) if chk_diffs else 'N/A'} (elapsed {time.time()-t0:.1f}s)")

# Save compact NPZ cache + metadata summary!
symbols = rd["gene_name"].astype(str).to_numpy()
ensembl = rd["gene_id"].astype(str).to_numpy()
np.savez_compressed(
    D / "dlpfc_snrna_pseudobulk_exact.npz",
    umi_counts=agg.T.astype(np.float64),  # (G, K)
    groups=u_grps,
    symbols=symbols,
    ensembl=ensembl,
)
print(f"[SAVED] dlpfc_snrna_pseudobulk_exact.npz shape=({G}, {K})")

# Verify exact alignment between snRNA nucleus fractions, RNAScope_prop, and rse_gene_coldata!
rse_cd = pd.read_table(D / "rse_gene_coldata.tsv")
rnascope = pd.read_table(D / "RNAScope_prop.tsv")
print("\n=== COHORT ALIGNMENT CHECK ===")
print("rse_gene samples:", len(rse_cd), "| unique Sample (blocks):", rse_cd["Sample"].nunique(), "| unique BrNum (donors):", rse_cd["BrNum"].nunique())
print("rse_gene library_combo counts:\n", rse_cd["library_combo"].value_counts().to_string())
print("snRNA unique Sample:", meta["Sample"].nunique(), "| unique BrNum:", meta["BrNum"].nunique())
print("Overlap Sample (rse vs snRNA):", len(set(rse_cd["Sample"]) & set(meta["Sample"])))
print("Overlap Sample (rse vs RNAScope):", len(set(rse_cd["Sample"]) & set(rnascope["Sample"])))
print("Overlap Sample (snRNA vs RNAScope):", len(set(meta["Sample"]) & set(rnascope["Sample"])))

# Check how prop_sn in RNAScope_prop matches cellType_broad_hc (excluding Ambiguous)!
non_amb = meta[meta["cellType_broad_hc"] != "Ambiguous"].copy()
non_amb["ct6"] = non_amb["cellType_broad_hc"].replace({"Oligo": "OligoOPC", "OPC": "OligoOPC"})
sn_p = non_amb.groupby(["Sample", "ct6"]).size().unstack(fill_value=0)
sn_p = sn_p.div(sn_p.sum(axis=1), axis=0)
r_chk = rnascope[rnascope["cell_type"] != "Other"].copy()
diffs_sn = []
for row in r_chk.itertuples():
    if row.Sample in sn_p.index and row.cell_type in sn_p.columns and pd.notna(row.prop_sn):
        diffs_sn.append(abs(float(sn_p.loc[row.Sample, row.cell_type]) - float(row.prop_sn)))
print(f"Max diff between our 7-CT (excl Ambiguous) snRNA props and official RNAScope_prop$prop_sn: {max(diffs_sn):.6f} (n={len(diffs_sn)})")
