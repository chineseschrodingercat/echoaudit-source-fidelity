"""Build lightweight harmonized cache of 54 unseen/external primary human solid tumors
across 4 cohorts (Breast n=26 + real matched bulk, HCC Liver n=10, Kidney ccRCC n=7, External LUAD n=11)
at BOTH 6-broad-compartment AND 12-fine-cell-type resolution."""

import gzip, io, tarfile, time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csc_matrix

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

SC_DIR = ROOT / "temp" / "data" / "scrna_unseen"
OUT_CACHE = SC_DIR / "unseen54_cache.npz"

LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
FINE12 = [
    "Epithelial",
    "Fibroblast",
    "Endothelial",
    "Macrophage",
    "DC",
    "Mast",
    "Neutrophil",
    "CD8_T",
    "CD4_T",
    "NK",
    "B_cell",
    "Plasma",
]
L6_IDX = {k: i for i, k in enumerate(LIN6)}
F12_IDX = {k: i for i, k in enumerate(FINE12)}


def _map_brca_minor(major: str, minor: str):
    m = str(minor).lower()
    M = str(major).lower()
    if "epithel" in M or "cancer" in m or "luminal" in m or "basal" in m or "myoepithel" in m:
        return "epithelial", "Epithelial"
    if "caf" in M or "caf" in m or "pvl" in M or "pvl" in m:
        return "stroma", "Fibroblast"
    if "endothel" in M or "endothel" in m:
        return "stroma", "Endothelial"
    if "plasmablast" in M or "plasma" in m:
        return "B", "Plasma"
    if "b-cell" in M or "b cell" in m:
        return "B", "B_cell"
    if "nk" in m or "nkt" in m:
        return "T_NK", "NK"
    if "cd8" in m:
        return "T_NK", "CD8_T"
    if "cd4" in m or "treg" in m or "t-cell" in M:
        return "T_NK", "CD4_T"
    if "dc" in m:
        return "myeloid", "DC"
    if "mast" in m:
        return "myeloid", "Mast"
    if "macroph" in m or "monocyt" in m or "myeloid" in M or "cycling_myeloid" in m:
        return "myeloid", "Macrophage"
    return None, None


def _map_luad_sub(ct: str, sub: str):
    s = str(sub).lower()
    c = str(ct).lower()
    if (
        "epithel" in c
        or "malignant" in s
        or "at1" in s
        or "at2" in s
        or "club" in s
        or "ciliated" in s
    ):
        return "epithelial", "Epithelial"
    if (
        "fibro" in c
        or "fibro" in s
        or "myofibro" in s
        or "pericyte" in s
        or "smooth" in s
        or "mesothe" in s
    ):
        return "stroma", "Fibroblast"
    if "endothel" in c or "endothel" in s:
        return "stroma", "Endothelial"
    if "mast" in c or "mast" in s:
        return "myeloid", "Mast"
    if "neutro" in s:
        return "Neutrophil", "Neutrophil"
    if "dc" in s:
        return "myeloid", "DC"
    if "myeloid" in c or "mac" in s or "mono" in s:
        return "myeloid", "Macrophage"
    if "nk" in c or s == "nk":
        return "T_NK", "NK"
    if "cd8" in s or "cytotoxic" in s:
        return "T_NK", "CD8_T"
    if "cd4" in s or "treg" in s or "t lymph" in c or "t cell" in s:
        return "T_NK", "CD4_T"
    if "plasma" in s:
        return "B", "Plasma"
    if "b lymph" in c or "b cell" in s:
        return "B", "B_cell"
    return None, None


def _map_hcc(ct: str):
    c = str(ct).lower()
    if "hepato" in c:
        return "epithelial", "Epithelial"
    if "fibro" in c:
        return "stroma", "Fibroblast"
    if "endothel" in c:
        return "stroma", "Endothelial"
    if "myeloid" in c:
        return "myeloid", "Macrophage"
    if "t/nk" in c:
        return "T_NK", None
    if c == "b":
        return "B", "B_cell"
    return None, None


def _map_ccrcc(anno: str):
    a = str(anno).lower()
    if "tumor" in a or "epithel" in a or "pt" == a:
        return "epithelial", "Epithelial"
    if "endo" in a:
        return "stroma", "Endothelial"
    if "vsmc" in a or "peri" in a or "fibro" in a:
        return "stroma", "Fibroblast"
    if "mast" in a:
        return "myeloid", "Mast"
    if "mac" in a or "mono" in a or "dc" in a or "myel" in a:
        return "myeloid", "Macrophage"
    if "cd8" in a:
        return "T_NK", "CD8_T"
    if "nk" in a:
        return "T_NK", "NK"
    if "tcell" in a or "cd4" in a:
        return "T_NK", "CD4_T"
    if "plasma" in a:
        return "B", "Plasma"
    if "bcell" in a:
        return "B", "B_cell"
    return None, None


def load_brca():
    t0 = time.time()
    print(
        "[1/4] Loading Wu 2021 Breast (GSE176078, n=26 primary tumors + matched bulk)...",
        flush=True,
    )
    with tarfile.open(SC_DIR / "GSE176078_BRCA_scRNA.tar.gz", "r:gz") as tar:
        m_mtx = [x for x in tar.getmembers() if x.name.endswith("count_matrix_sparse.mtx")][0]
        m_gen = [x for x in tar.getmembers() if x.name.endswith("count_matrix_genes.tsv")][0]
        m_bc = [x for x in tar.getmembers() if x.name.endswith("count_matrix_barcodes.tsv")][0]
        m_met = [x for x in tar.getmembers() if x.name.endswith("metadata.csv")][0]
        genes = (
            pd.read_table(io.BytesIO(tar.extractfile(m_gen).read()), header=None)[0]
            .astype(str)
            .to_numpy()
        )
        bcs = (
            pd.read_table(io.BytesIO(tar.extractfile(m_bc).read()), header=None)[0]
            .astype(str)
            .to_numpy()
        )
        meta = pd.read_csv(io.BytesIO(tar.extractfile(m_met).read()), index_col=0).reindex(bcs)
        mtx = mmread(io.BytesIO(tar.extractfile(m_mtx).read())).tocsc()

    _, fi = np.unique(genes, return_index=True)
    fi = np.sort(fi)
    genes = genes[fi]
    mtx = mtx[fi, :]
    G = len(genes)

    l6_arr = np.full(len(bcs), -1, dtype=np.int32)
    f12_arr = np.full(len(bcs), -1, dtype=np.int32)
    for i, (maj, mn) in enumerate(zip(meta["celltype_major"], meta["celltype_minor"])):
        l6, f12 = _map_brca_minor(maj, mn)
        if l6 is not None:
            l6_arr[i] = L6_IDX[l6]
        if f12 is not None:
            f12_arr[i] = F12_IDX[f12]

    pats = sorted(meta["orig.ident"].dropna().unique())
    res6, res12 = {}, {}
    for pat in pats:
        pm = meta["orig.ident"].to_numpy() == pat
        m6 = np.zeros((6, G), dtype=np.float64)
        for k in range(6):
            idx = np.flatnonzero(pm & (l6_arr == k))
            if len(idx):
                m6[k] = np.asarray(mtx[:, idx].sum(axis=1)).ravel()
        m12 = np.zeros((12, G), dtype=np.float64)
        for k in range(12):
            idx = np.flatnonzero(pm & (f12_arr == k))
            if len(idx):
                m12[k] = np.asarray(mtx[:, idx].sum(axis=1)).ravel()
        res6[("Breast", str(pat))] = (genes, m6)
        res12[("Breast", str(pat))] = (genes, m12)

    # Also load real matched bulk RNA-seq
    with tarfile.open(SC_DIR / "GSE176078_BRCA_bulk.txt.gz", "r:gz") as tar:
        mb = [x for x in tar.getmembers() if x.isfile()][0]
        bulk_df = pd.read_table(io.BytesIO(tar.extractfile(mb).read()), index_col=0)
    bulk_df = bulk_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    bulk_df = bulk_df.groupby(bulk_df.index).sum()
    print(
        f"  Breast done: {len(res6)} tumors, G={G}, matched bulk={bulk_df.shape} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return res6, res12, bulk_df


def load_ccrcc():
    t0 = time.time()
    print("[2/4] Loading Zhang 2021 ccRCC (GSE159115, n=7 primary tumors)...", flush=True)
    anno = pd.read_csv(SC_DIR / "GSE159115_ccRCC_anno.csv.gz")
    anno = anno[~anno["doublet"].astype(bool)].copy()
    # cell id format: SI_18854_AAACCTGCAAGTAGTA-1 -> sample=SI_18854, bc=AAACCTGCAAGTAGTA-1
    anno["bc_clean"] = anno["cell"].astype(str).apply(lambda x: x.split("_")[-1])
    samp_map = {s: df for s, df in anno.groupby("sample")}

    res6 = {}
    with tarfile.open(SC_DIR / "GSE159115_ccRCC_RAW.tar", "r") as tar:
        for m in tar.getmembers():
            if not m.name.endswith(".h5"):
                continue
            # Match sample ID (SI_xxxxx)
            matched_s = next((s for s in samp_map if s in m.name), None)
            if matched_s is None:
                continue
            raw_bytes = tar.extractfile(m).read()
            with h5py.File(io.BytesIO(raw_bytes), "r") as f:
                k0 = list(f.keys())[0]
                g = f[k0]
                data = g["data"][:]
                indices = g["indices"][:]
                indptr = g["indptr"][:]
                shape = tuple(int(x) for x in g["shape"][:])
                bcs = np.array([x.decode("utf-8") for x in g["barcodes"][:]])
                if "gene_names" in g:
                    genes = np.array([x.decode("utf-8") for x in g["gene_names"][:]])
                else:
                    genes = np.array([x.decode("utf-8") for x in g["features"]["name"][:]])
            mtx = csc_matrix((data, indices, indptr), shape=shape)
            _, fi = np.unique(genes, return_index=True)
            fi = np.sort(fi)
            genes = genes[fi]
            mtx = mtx[fi, :]
            G = len(genes)

            sdf = samp_map[matched_s].set_index("bc_clean")
            bc_clean_h5 = [b.split("_")[-1] for b in bcs]
            m6 = np.zeros((6, G), dtype=np.float64)
            col_by_k = [[] for _ in range(6)]
            for ci, bc in enumerate(bc_clean_h5):
                if bc in sdf.index:
                    a_val = sdf.loc[bc, "anno"]
                    if isinstance(a_val, pd.Series):
                        a_val = a_val.iloc[0]
                    l6, _ = _map_ccrcc(a_val)
                    if l6 is not None:
                        col_by_k[L6_IDX[l6]].append(ci)
            for k in range(6):
                if col_by_k[k]:
                    m6[k] = np.asarray(mtx[:, col_by_k[k]].sum(axis=1)).ravel()
            if m6.sum() > 1e5:
                res6[("ccRCC", matched_s)] = (genes, m6)
    print(f"  ccRCC done: {len(res6)} tumors ({time.time() - t0:.1f}s)", flush=True)
    return res6


def load_hcc():
    t0 = time.time()
    print("[3/4] Streaming Lu 2022 HCC (GSE149614, n=10 primary tumors)...", flush=True)
    meta = pd.read_table(SC_DIR / "GSE149614_HCC_meta.txt.gz")
    tum = meta[meta["site"] == "Tumor"].copy()
    pats = sorted(tum["sample"].unique())
    p2i = {p: i for i, p in enumerate(pats)}
    cell2pk = {}
    for cell, samp, ct in zip(tum["Cell"], tum["sample"], tum["celltype"]):
        l6, _ = _map_hcc(ct)
        if l6 is not None:
            cell2pk[str(cell)] = (p2i[samp], L6_IDX[l6])

    n_p = len(pats)
    genes = []
    agg_rows = []
    with gzip.open(SC_DIR / "GSE149614_HCC_counts.txt.gz", "rt", encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        # Map column indices (1-based because data rows have gene name in col 0!)
        keep_cols = []
        keep_p = []
        keep_k = []
        for idx, cname in enumerate(hdr):
            c_clean = cname.strip('"')
            if c_clean in cell2pk:
                keep_cols.append(idx + 1)
                pi, ki = cell2pk[c_clean]
                keep_p.append(pi)
                keep_k.append(ki)
        keep_cols = np.array(keep_cols, dtype=np.int32)
        group_ids = np.array(keep_p, dtype=np.int32) * 6 + np.array(keep_k, dtype=np.int32)
        n_groups = n_p * 6

        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            genes.append(parts[0].strip('"'))
            vals = np.fromiter(
                (float(parts[c]) for c in keep_cols), dtype=np.float64, count=len(keep_cols)
            )
            agg_rows.append(np.bincount(group_ids, weights=vals, minlength=n_groups))

    genes = np.array(genes, dtype=object)
    mat_all = np.vstack(agg_rows).T  # (n_p*6, G)
    _, fi = np.unique(genes, return_index=True)
    fi = np.sort(fi)
    genes = genes[fi]
    mat_all = mat_all[:, fi]
    res6 = {}
    for pi, pat in enumerate(pats):
        res6[("HCC", str(pat))] = (genes, mat_all[pi * 6 : (pi + 1) * 6])
    print(f"  HCC done: {len(res6)} tumors, G={len(genes)} ({time.time() - t0:.1f}s)", flush=True)
    return res6


def load_luad():
    t0 = time.time()
    print(
        "[4/4] Streaming Kim 2020 External LUAD (GSE131907, n=11 primary tLung tumors)...",
        flush=True,
    )
    meta = pd.read_table(SC_DIR / "GSE131907_LUAD_meta.txt.gz")
    tum = meta[meta["Sample_Origin"] == "tLung"].copy()
    pats = sorted(tum["Sample"].unique())
    p2i = {p: i for i, p in enumerate(pats)}
    cell2pk6, cell2pk12 = {}, {}
    for idx_cell, samp, ct, sub in zip(
        tum["Index"], tum["Sample"], tum["Cell_type"], tum["Cell_subtype"]
    ):
        l6, f12 = _map_luad_sub(ct, sub)
        if l6 is not None:
            cell2pk6[str(idx_cell)] = (p2i[samp], L6_IDX[l6])
        if f12 is not None:
            cell2pk12[str(idx_cell)] = (p2i[samp], F12_IDX[f12])

    n_p = len(pats)
    genes = []
    agg6_rows, agg12_rows = [], []
    with gzip.open(SC_DIR / "GSE131907_LUAD_counts.txt.gz", "rt", encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        # Note col 0 is 'Index'
        cols6, g6 = [], []
        cols12, g12 = [], []
        for ci, cname in enumerate(hdr):
            if ci == 0:
                continue
            cc = cname.strip('"')
            if cc in cell2pk6:
                cols6.append(ci)
                pi, ki = cell2pk6[cc]
                g6.append(pi * 6 + ki)
            if cc in cell2pk12:
                cols12.append(ci)
                pi, ki = cell2pk12[cc]
                g12.append(pi * 12 + ki)
        cols6 = np.array(cols6, dtype=np.int32)
        g6 = np.array(g6, dtype=np.int32)
        cols12 = np.array(cols12, dtype=np.int32)
        g12 = np.array(g12, dtype=np.int32)
        # Note cols12 is subset of cols6; read only unique union once per line
        all_c = np.union1d(cols6, cols12)
        pos6 = np.searchsorted(all_c, cols6)
        pos12 = np.searchsorted(all_c, cols12)

        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            genes.append(parts[0].strip('"'))
            vals_u = np.fromiter(
                (float(parts[c]) for c in all_c), dtype=np.float64, count=len(all_c)
            )
            agg6_rows.append(np.bincount(g6, weights=vals_u[pos6], minlength=n_p * 6))
            agg12_rows.append(np.bincount(g12, weights=vals_u[pos12], minlength=n_p * 12))

    genes = np.array(genes, dtype=object)
    m6_all = np.vstack(agg6_rows).T
    m12_all = np.vstack(agg12_rows).T
    _, fi = np.unique(genes, return_index=True)
    fi = np.sort(fi)
    genes = genes[fi]
    m6_all = m6_all[:, fi]
    m12_all = m12_all[:, fi]
    res6, res12 = {}, {}
    for pi, pat in enumerate(pats):
        res6[("LUAD_Ext", str(pat))] = (genes, m6_all[pi * 6 : (pi + 1) * 6])
        res12[("LUAD_Ext", str(pat))] = (genes, m12_all[pi * 12 : (pi + 1) * 12])
    print(
        f"  External LUAD done: {len(res6)} tumors, G={len(genes)} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return res6, res12


def main():
    t0 = time.time()
    b6, b12, b_bulk = load_brca()
    r6 = load_ccrcc()
    h6 = load_hcc()
    l6, l12 = load_luad()

    all6 = {}
    all6.update(b6)
    all6.update(r6)
    all6.update(h6)
    all6.update(l6)
    all12 = {}
    all12.update(b12)
    all12.update(l12)

    # Intersect genes across all 54 tumors cleanly
    common_g = sorted(set.intersection(*(set(v[0]) for v in all6.values())))
    gidx = pd.Index(common_g)
    keys6 = sorted(all6.keys())
    mat6 = np.zeros((len(keys6), 6, len(common_g)), dtype=np.float64)
    for i, k in enumerate(keys6):
        gi_k = pd.Index(all6[k][0])
        mat6[i] = all6[k][1][:, gi_k.get_indexer(gidx)]

    keys12 = sorted(all12.keys())
    mat12 = np.zeros((len(keys12), 12, len(common_g)), dtype=np.float64)
    for i, k in enumerate(keys12):
        gi_k = pd.Index(all12[k][0])
        mat12[i] = all12[k][1][:, gi_k.get_indexer(gidx)]

    b_bulk.to_csv(SC_DIR / "GSE176078_BRCA_bulk_clean.tsv.gz", sep="\t", compression="gzip")
    np.savez_compressed(
        OUT_CACHE,
        genes=np.array(common_g, dtype=object),
        keys6=np.array([f"{c}|{p}" for c, p in keys6], dtype=object),
        mat6=mat6,
        keys12=np.array([f"{c}|{p}" for c, p in keys12], dtype=object),
        mat12=mat12,
    )
    print(
        f"\n[SAVED CACHE] {OUT_CACHE.name}: {len(keys6)} tumors (6-comp) + {len(keys12)} tumors (12-fine), G={len(common_g)} in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
