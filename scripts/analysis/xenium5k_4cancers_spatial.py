"""Align Xenium barcodes with cell metadata and aggregate the four sections."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from probabilistic_source_weighting import build_training_posterior_table

XEN_DIR = ROOT / "temp" / "data" / "spatial_xenium5k"
TEMP_RES = ROOT / "temp" / "results"
TEMP_RES.mkdir(parents=True, exist_ok=True)

SLIDES = [
    ("Lung_Xenium5K", "Lung5K_matrix.h5", "Lung5K_cells.parquet", "NSCLC"),
    ("Breast_Xenium5K", "Breast5K_matrix.h5", "Breast5K_cells.parquet", "Unseen"),
    ("Ovarian_Xenium5K", "Ovarian5K_matrix.h5", "Ovarian5K_cells.parquet", "Unseen"),
    ("Prostate_Xenium5K", "Prostate5K_matrix.h5", "Prostate5K_cells.parquet", "Unseen"),
]

COMP6 = ["epithelial", "stroma", "myeloid", "T_NK", "B", "Neutrophil"]

# disjoint anchor panels for 56 um zero-anchor empty-tile check (identical to CRC Visium HD!)
DISJOINT_ANCHORS = {
    "T_NK": ["CD3D", "CD3E", "CD3G", "CD2", "TRAC", "NKG7"],
    "myeloid": ["C1QA", "C1QB", "C1QC", "LST1", "LYZ", "AIF1"],
    "B": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGKC"],
    "stroma": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "POSTN"],
    "Neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "S100A8", "S100A9", "G0S2"],
}

COLOC_PAIRS = [
    (
        "EcoTyper::Monocytes/Macrophages S06",
        "EcoTyper::NK cells S03",
        "myeloid",
        "T_NK",
        "CE1 Mac S06 - NK S03",
    ),
    (
        "EcoTyper::NK cells S03",
        "EcoTyper::Neutrophils S03",
        "T_NK",
        "Neutrophil",
        "CE1 NK S03 - PMN S03",
    ),
    (
        "EcoTyper::Monocytes/Macrophages S06",
        "EcoTyper::Neutrophils S03",
        "myeloid",
        "Neutrophil",
        "CE1 Mac S06 - PMN S03",
    ),
    (
        "EcoTyper::Dendritic cells S08",
        "EcoTyper::Mast cells S05",
        "myeloid",
        "myeloid",
        "CE1 DC S08 - Mast S05",
    ),
    (
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Plasma cells S06",
        "T_NK",
        "B",
        "CE7 CD4 S06 - PC S06",
    ),
    ("Bagaev::T_cells", "Bagaev::B_cells", "T_NK", "B", "Control: Bagaev T - B"),
    (
        "Bagaev::Neutrophil_signature",
        "Bagaev::CAF",
        "Neutrophil",
        "stroma",
        "Control: Bagaev PMN - CAF",
    ),
]


def load_xenium_slide(h5_path: Path, pq_path: Path, min_tx: int = 30):
    with h5py.File(h5_path, "r") as f:
        k0 = list(f.keys())[0]
        g = f[k0]
        data = g["data"][:]
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        shape = tuple(int(x) for x in g["shape"][:])
        names = np.array([x.decode("utf-8") for x in g["features"]["name"][:]])
        ftypes = np.array([x.decode("utf-8") for x in g["features"]["feature_type"][:]])
        barcodes = np.array([x.decode("utf-8") for x in g["barcodes"][:]])
    # Filter strictly to Gene Expression features
    ge_mask = ftypes == "Gene Expression"
    mat_csc = csc_matrix((data, indices, indptr), shape=shape)
    mat_csr = mat_csc.tocsr()[ge_mask, :]
    genes = names[ge_mask]
    # Deduplicate gene names if any
    _, fi = np.unique(genes, return_index=True)
    fi = np.sort(fi)
    mat_csr = mat_csr[fi, :]
    genes = genes[fi]

    cells_df = pd.read_parquet(
        pq_path, columns=["cell_id", "x_centroid", "y_centroid", "transcript_counts"]
    )
    cells_df["cell_id"] = cells_df["cell_id"].astype(str)
    # Align cells_df to barcodes
    cells_df = cells_df.set_index("cell_id").reindex(barcodes)
    tx = np.asarray(mat_csr.sum(axis=0)).ravel()
    keep = (tx >= min_tx) & cells_df["x_centroid"].notna().to_numpy()
    mat_csr = mat_csr[:, keep].tocsr()
    cells_df = cells_df.iloc[np.flatnonzero(keep)].reset_index()
    return genes, mat_csr, cells_df


def classify_xenium_cells(genes, mat_csr):
    """Strict mutual-exclusion true single-cell classification across 6 broad + 12 fine lineages."""
    gi = {g: i for i, g in enumerate(genes)}
    nc = mat_csr.shape[1]

    def gsum(gl):
        idx = [gi[g] for g in gl if g in gi]
        if not idx:
            return np.zeros(nc, dtype=np.float64), np.zeros(nc, dtype=np.int32)
        sub = mat_csr[idx, :]
        return np.asarray(sub.sum(axis=0)).ravel().astype(np.float64), np.asarray(
            (sub > 0).sum(axis=0)
        ).ravel().astype(np.int32)

    # Broad lineage detection counts & transcripts (using canonical markers in 5K panel)
    epi_u, epi_g = gsum(
        [
            "EPCAM",
            "KRT8",
            "KRT18",
            "KRT19",
            "KRT7",
            "CDH1",
            "TACSTD2",
            "MUC1",
            "KLK3",
            "FOXA1",
            "PAX8",
            "NKX2-1",
            "GATA3",
        ]
    )
    fib_u, fib_g = gsum(
        [
            "COL1A1",
            "COL1A2",
            "COL3A1",
            "DCN",
            "LUM",
            "FAP",
            "POSTN",
            "PDGFRA",
            "PDGFRB",
            "ACTA2",
            "THY1",
        ]
    )
    end_u, end_g = gsum(["PECAM1", "VWF", "CLDN5", "CDH5", "KDR", "ENG", "ERG", "ACKR1", "PROX1"])
    mac_u, mac_g = gsum(
        [
            "CD68",
            "C1QA",
            "C1QB",
            "C1QC",
            "CD14",
            "CD163",
            "CSF1R",
            "LYZ",
            "AIF1",
            "MRC1",
            "MARCO",
            "APOE",
        ]
    )
    dc_u, dc_g = gsum(["CD1C", "FCER1A", "CLEC9A", "LAMP3", "CLEC10A", "CCR7", "LILRA4", "IRF8"])
    mst_u, mst_g = gsum(["CPA3", "KIT", "MS4A2", "TPSAB1", "TPSB2", "GATA2", "HPGDS"])
    neu_u, neu_g = gsum(
        ["FCGR3B", "CSF3R", "CXCR2", "CEACAM8", "S100A8", "S100A9", "G0S2", "PROK2", "FPR1"]
    )
    t_u, t_g = gsum(["CD3D", "CD3E", "CD3G", "CD2", "TRAC", "CD8A", "CD8B", "CD4", "IL7R", "FOXP3"])
    nk_u, nk_g = gsum(["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1", "KLRB1", "PRF1", "GZMB"])
    b_u, b_g = gsum(["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "PAX5", "BLK"])
    pc_u, pc_g = gsum(
        ["MZB1", "JCHAIN", "SDC1", "TNFRSF17", "DERL3", "XBP1", "SLAMF7", "IGKC", "IGHG1"]
    )

    # Assign each cell to a broad compartment only when one compartment clearly dominates (>=2 markers & >=2x any other compartment's UMI)
    u_broad = np.column_stack(
        [
            epi_u,
            fib_u + end_u,
            mac_u + dc_u + mst_u,
            t_u + nk_u,
            b_u + pc_u,
            neu_u,
        ]
    )
    g_broad = np.column_stack(
        [
            epi_g,
            fib_g + end_g,
            mac_g + dc_g + mst_g,
            t_g + nk_g,
            b_g + pc_g,
            neu_g,
        ]
    )
    # Top and second-best broad UMI per cell
    part = np.partition(u_broad, -2, axis=1)
    top_u = part[:, -1]
    sec_u = part[:, -2]
    top_i = np.argmax(u_broad, axis=1)
    top_g = g_broad[np.arange(nc), top_i]

    # Strict singlet gate: >=2 distinct canonical genes expressed AND top compartment >= 3x second compartment (or second == 0)
    is_singlet = (top_g >= 2) & (top_u >= 3.0 * np.maximum(sec_u, 0.5))
    broad_id = np.where(is_singlet, top_i, -1)  # -1 = unclassified / mixed

    # Fine 12 assignment inside strict singlets
    cd8_u, cd8_g = gsum(["CD8A", "CD8B"])
    cd4_u, cd4_g = gsum(["CD4", "IL7R", "FOXP3"])
    fine = np.full(nc, "Unclassified", dtype=object)
    fine[broad_id == 0] = "Epithelial"
    fine[(broad_id == 1) & (fib_u >= end_u)] = "Fibroblast"
    fine[(broad_id == 1) & (end_u > fib_u)] = "Endothelial"
    fine[(broad_id == 2) & (mac_u >= np.maximum(dc_u, mst_u))] = "Macrophage"
    fine[(broad_id == 2) & (dc_u > mac_u) & (dc_u >= mst_u)] = "DC"
    fine[(broad_id == 2) & (mst_u > mac_u) & (mst_u > dc_u)] = "Mast"
    fine[(broad_id == 3) & (t_g >= 1) & (cd8_u > cd4_u) & (cd8_g >= 1)] = "CD8_T"
    fine[(broad_id == 3) & (t_g >= 1) & (cd4_u >= cd8_u) & (cd4_g >= 1)] = "CD4_T"
    fine[(broad_id == 3) & (t_g == 0) & (nk_g >= 2)] = "NK"
    fine[(broad_id == 3) & (fine == "Unclassified")] = "T_other"
    fine[(broad_id == 4) & (b_u >= pc_u)] = "B_cell"
    fine[(broad_id == 4) & (pc_u > b_u)] = "Plasma"
    fine[broad_id == 5] = "Neutrophil"
    return broad_id, fine


def main():
    t0 = time.time()
    print("Xenium sections from four cancers")

    # Load 522 catalog & out-of-sample training references
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    s6 = pd.read_table(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    strict_sids = s6[
        s6["strict_cell_type"].astype(bool) & (s6["named_parent"] != "epithelial")
    ].index.tolist()
    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )

    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values()))
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)
    refs = {}
    for tag, excl in [("Unseen", None), ("NSCLC", "NSCLC")]:
        tr = {k: v for k, v in samples_all.items() if (excl is None or k[0] != excl)}
        ref_df, post, _ = build_training_posterior_table(
            tr, expr_dm, dm_train_ids, gene_cis_rho_train
        )
        refs[tag] = (ref_df, post["q90Env"])

    def purify_genes(raw_g, par, ref_df):
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        kept = []
        for g in raw_g:
            if g not in ref_df.index:
                continue
            r = ref_df.loc[g]
            if (
                (r["DepMapTrain_med_log2TPM"] < 1.0)
                and (r["DepMapTrain_q90_log2TPM"] < 3.0)
                and (r[f"R_{par}"] >= 2.0)
                and (r[f"CPM_{par}"] >= 2.0)
                and (r[f"MolShare_{par}"] >= mol_thr)
            ):
                kept.append(g)
        min_k = min(4, max(2, len(raw_g)))
        return kept if len(kept) >= min_k else []

    sig_rows = []
    coloc_rows = []
    slide_meta_rows = []

    for sname, h5_fn, pq_fn, hold_tag in SLIDES:
        ts = time.time()
        genes, mat_csr, cells_df = load_xenium_slide(XEN_DIR / h5_fn, XEN_DIR / pq_fn, min_tx=30)
        broad_id, fine = classify_xenium_cells(genes, mat_csr)
        gi = {g: i for i, g in enumerate(genes)}
        n_cells = len(cells_df)
        n_cls = int((broad_id >= 0).sum())
        pct_cls = 100.0 * n_cls / n_cells
        comp_cnts = {COMP6[k]: int((broad_id == k).sum()) for k in range(6)}
        print(
            f"\n  [{sname}] {n_cells:,} cells (>=30 tx), {len(genes)} genes | Classified singlets: {n_cls:,} ({pct_cls:.1f}%) | {comp_cnts} ({time.time() - ts:.1f}s)",
            flush=True,
        )
        slide_meta_rows.append(
            dict(
                slide=sname,
                n_cells=n_cells,
                n_genes=len(genes),
                n_classified=n_cls,
                pct_classified=round(pct_cls, 1),
                **comp_cnts,
            )
        )

        # Aggregate total transcripts per broad compartment (6) + unclassified (1) for instant exact P/O/U & R
        # UMI sums: shape (G, 7) where col 0..5 = COMP6, col 6 = unclassified
        umi_comp = np.zeros((len(genes), 7), dtype=np.float64)
        for k in range(6):
            idx_c = np.flatnonzero(broad_id == k)
            if len(idx_c):
                umi_comp[:, k] = np.asarray(mat_csr[:, idx_c].sum(axis=1)).ravel()
        idx_u = np.flatnonzero(broad_id == -1)
        if len(idx_u):
            umi_comp[:, 6] = np.asarray(mat_csr[:, idx_u].sum(axis=1)).ravel()

        libs6 = umi_comp[:, :6].sum(axis=0)  # total transcripts per classified compartment
        cpm6 = np.divide(umi_comp[:, :6], np.maximum(libs6[None, :], 1.0)) * 1e6

        ref_df, post_map = refs[hold_tag]
        par2k = {ln: k for k, ln in enumerate(COMP6)}

        # Evaluate all strict signatures available in 5K panel (>=2 genes)
        for sid in strict_sids:
            par = str(s6.loc[sid, "named_parent"])
            if par not in par2k:
                continue
            pk = par2k[par]
            grd_full = str(s6.loc[sid, "EchoAudit_Grade"])
            grd = (
                "Grade_A"
                if grd_full.startswith("GRADE_A")
                else (
                    "Grade_B"
                    if grd_full.startswith("GRADE_B")
                    else (
                        "Grade_D"
                        if grd_full.startswith("GRADE_D")
                        else ("Grade_C_Canc" if "CANCER" in grd_full else "Grade_C_Cross")
                    )
                )
            )
            raw_g = sig_genes_raw.get(
                sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
            )
            av_raw = [g for g in raw_g if g in gi]
            if len(av_raw) < 2:
                continue
            ix_raw = [gi[g] for g in av_raw]

            def _spatial_metrics(idxs, weights=None):
                if len(idxs) == 0:
                    return np.nan, np.nan, np.nan, np.nan
                if weights is None:
                    P = float(umi_comp[idxs, pk].sum())
                    O = float(umi_comp[idxs, :6].sum() - P)
                    U = float(umi_comp[idxs, 6].sum())
                    par_cpm = float(cpm6[idxs, pk].mean())
                    other_lib = float(libs6.sum() - libs6[pk])
                    other_cpm = float(
                        (umi_comp[idxs, :6].sum() - P) / max(other_lib, 1.0) * 1e6 / len(idxs)
                    )
                else:
                    w = np.asarray(weights, dtype=np.float64)
                    w = w / max(w.sum(), 1e-12)
                    # Weighted per-gene parent share & weighted CPM ratio
                    P = float((w * umi_comp[idxs, pk]).sum())
                    O = float((w * (umi_comp[idxs, :6].sum(axis=1) - umi_comp[idxs, pk])).sum())
                    U = float((w * umi_comp[idxs, 6]).sum())
                    par_cpm = float((w * cpm6[idxs, pk]).sum())
                    other_lib = float(libs6.sum() - libs6[pk])
                    other_cpm = float(
                        (
                            w
                            * (
                                (umi_comp[idxs, :6].sum(axis=1) - umi_comp[idxs, pk])
                                / max(other_lib, 1.0)
                                * 1e6
                            )
                        ).sum()
                    )
                cond = 100.0 * P / max(P + O, 1e-12)
                lo = 100.0 * P / max(P + O + U, 1e-12)
                hi = 100.0 * (P + U) / max(P + O + U, 1e-12)
                R = (par_cpm + 0.05) / (other_cpm + 0.05)
                return cond, lo, hi, R

            c_r, lo_r, hi_r, R_r = _spatial_metrics(ix_raw)
            # Hard purify
            pur_g = purify_genes(raw_g, par, ref_df)
            av_pur = [g for g in pur_g if g in gi]
            surv_h = len(av_pur) >= 2
            c_h, lo_h, hi_h, R_h = (
                _spatial_metrics([gi[g] for g in av_pur])
                if surv_h
                else (np.nan, np.nan, np.nan, np.nan)
            )
            # Zero-threshold EchoAudit-Prob (gamma=3)
            ws = post_map[par]
            wv = np.power(
                np.nan_to_num(np.array([float(ws.get(g, 0.0)) for g in av_raw]), nan=0.0), 3.0
            )
            c_p, lo_p, hi_p, R_p = _spatial_metrics(ix_raw, wv if wv.sum() > 1e-12 else None)

            sig_rows.append(
                dict(
                    slide=sname,
                    sig_id=sid,
                    parent=par,
                    grade=grd,
                    n_in_5k=len(av_raw),
                    survived_hard=surv_h,
                    Cond_Raw=c_r,
                    Lo_Raw=lo_r,
                    Hi_Raw=hi_r,
                    R_Raw=R_r,
                    Cond_Hard=c_h,
                    Lo_Hard=lo_h,
                    R_Hard=R_h,
                    Cond_Prob=c_p,
                    Lo_Prob=lo_p,
                    R_Prob=R_p,
                )
            )

        # PART D: Exact 56 um x 56 um physical tile phantom co-localization on zero-CELL & zero-ANCHOR tiles!
        tx_x = np.floor(cells_df["x_centroid"].to_numpy() / 56.0).astype(np.int32)
        tx_y = np.floor(cells_df["y_centroid"].to_numpy() / 56.0).astype(np.int32)
        tile_keys = tx_x.astype(np.int64) * 100000 + tx_y.astype(np.int64)
        uniq_tiles, tile_inv = np.unique(tile_keys, return_inverse=True)
        n_tiles = len(uniq_tiles)

        # Build sparse indicator matrix T_mat (n_cells x n_tiles) and aggregate genes -> (G x n_tiles)
        cell_to_tile = csr_matrix(
            (np.ones(n_cells, dtype=np.float32), (np.arange(n_cells), tile_inv)),
            shape=(n_cells, n_tiles),
        )
        # Filter to tissue-bearing 56 um tiles with >= 5 cells
        tile_ncells = np.asarray(cell_to_tile.sum(axis=0)).ravel()
        valid_t = tile_ncells >= 5
        cell_to_tile = cell_to_tile[:, valid_t]
        n_vt = int(valid_t.sum())

        # Count classified singlets of each compartment per valid 56 um tile
        tile_comp_n = np.zeros((6, n_vt), dtype=np.int32)
        for k in range(6):
            tile_comp_n[k] = np.asarray((broad_id == k).astype(np.int32) @ cell_to_tile).ravel()

        # Collect only genes needed for COLOC_PAIRS + DISJOINT_ANCHORS to make tile aggregation ultra-fast (<0.5s!)
        needed_genes = set()
        for s1, s2, p1, p2, _ in COLOC_PAIRS:
            needed_genes.update(sig_genes_raw.get(s1, []))
            needed_genes.update(sig_genes_raw.get(s2, []))
            needed_genes.update(DISJOINT_ANCHORS[p1])
            needed_genes.update(DISJOINT_ANCHORS[p2])
        needed_av = sorted(g for g in needed_genes if g in gi)
        sub_ix = [gi[g] for g in needed_av]
        tile_tot_umi = np.asarray(mat_csr.sum(axis=0)).ravel() @ cell_to_tile  # total UMI per tile
        sub_tile = (mat_csr[sub_ix, :] @ cell_to_tile).toarray().astype(np.float64)
        sub_log = np.log2(sub_tile / np.maximum(tile_tot_umi[None, :], 1.0) * 1e4 + 1.0)
        sgi = {g: i for i, g in enumerate(needed_av)}

        def _tile_score(sid_k):
            gs = [g for g in sig_genes_raw.get(sid_k, []) if g in sgi]
            if len(gs) < 2:
                return None, len(gs)
            m = sub_log[[sgi[g] for g in gs], :]
            mu = m.mean(axis=1, keepdims=True)
            sd = m.std(axis=1, keepdims=True)
            sd[sd < 1e-8] = 1.0
            return ((m - mu) / sd).mean(axis=0), len(gs)

        def _tile_anc_umi(par_k, excl_set):
            gs = [g for g in DISJOINT_ANCHORS[par_k] if (g in sgi) and (g not in excl_set)]
            if not gs:
                return np.zeros(n_vt)
            return sub_tile[[sgi[g] for g in gs], :].sum(axis=0)

        for s1, s2, p1, p2, lbl in COLOC_PAIRS:
            sc1, ng1 = _tile_score(s1)
            sc2, ng2 = _tile_score(s2)
            if sc1 is None or sc2 is None:
                continue
            excl_pair = set(sig_genes_raw.get(s1, [])) | set(sig_genes_raw.get(s2, []))
            a1 = _tile_anc_umi(p1, excl_pair)
            a2 = _tile_anc_umi(p2, excl_pair)
            empty_m = (
                (tile_comp_n[par2k[p1]] == 0)
                & (tile_comp_n[par2k[p2]] == 0)
                & (a1 == 0)
                & (a2 == 0)
            )
            rho_all = float(spearmanr(sc1, sc2).statistic)
            rho_emp = (
                float(spearmanr(sc1[empty_m], sc2[empty_m]).statistic)
                if empty_m.sum() >= 30
                else np.nan
            )
            coloc_rows.append(
                dict(
                    slide=sname,
                    pair=lbl,
                    ng1=ng1,
                    ng2=ng2,
                    n_tiles=n_vt,
                    n_empty=int(empty_m.sum()),
                    rho_all=rho_all,
                    rho_empty=rho_emp,
                )
            )

    df_sig = pd.DataFrame(sig_rows)
    df_col = pd.DataFrame(coloc_rows)
    df_sig.to_csv(TEMP_RES / "c2_xenium5k_4cancers_singlecell_audit.tsv", sep="\t", index=False)
    df_col.to_csv(TEMP_RES / "c2_xenium5k_4cancers_56um_empty_coloc.tsv", sep="\t", index=False)
    pd.DataFrame(slide_meta_rows).to_csv(
        TEMP_RES / "c2_xenium5k_4cancers_slide_meta.tsv", sep="\t", index=False
    )

    print("\nSingle-cell assignments")
    g_sum = (
        df_sig.groupby(["sig_id", "grade"])
        .agg(
            n_5k=("n_in_5k", "median"),
            Cond=("Cond_Raw", "median"),
            Lo=("Lo_Raw", "median"),
            R=("R_Raw", "median"),
        )
        .reset_index()
    )
    for gr in ["Grade_A", "Grade_B", "Grade_C_Cross", "Grade_C_Canc", "Grade_D"]:
        sub = g_sum[g_sum["grade"] == gr]
        print(
            f"  {gr:14s} (n={len(sub):3d} sigs in 5K): Cond P/(P+O)={sub.Cond.median():5.1f}% | Uncond Lo={sub.Lo.median():5.1f}% | Single-Cell R={sub.R.median():5.2f}x"
        )

    print("\nRaw, filtered and weighted scores")
    for sname in [x[0] for x in SLIDES]:
        sub_s = df_sig[(df_sig["slide"] == sname) & df_sig["survived_hard"]]
        sub_a = df_sig[df_sig["slide"] == sname]
        print(
            f"  {sname:17s} [Surv n={len(sub_s):3d}]: R Raw={sub_s.R_Raw.median():4.1f}x -> Hard={sub_s.R_Hard.median():5.1f}x | Prob={sub_s.R_Prob.median():5.1f}x  ||  Cond P/(P+O): Raw={sub_s.Cond_Raw.median():4.1f}% -> Hard={sub_s.Cond_Hard.median():4.1f}% | Prob={sub_s.Cond_Prob.median():4.1f}%  [ALL n={len(sub_a)}: R {sub_a.R_Raw.median():.1f}x -> Prob {sub_a.R_Prob.median():.1f}x]"
        )

    print("\nColocalization in 56 µm tiles without lineage markers")
    c_med = (
        df_col.groupby("pair")
        .agg(
            n_slides=("rho_empty", lambda x: int(x.notna().sum())),
            med_empty_tiles=("n_empty", "median"),
            med_rho_all=("rho_all", "median"),
            med_rho_empty=("rho_empty", "median"),
        )
        .reset_index()
    )
    print(c_med.round(3).to_string(index=False))
    print("\n  Per-slide empty-tile rho:")
    print(df_col.pivot(index="pair", columns="slide", values="rho_empty").round(3).to_string())

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
