"""Compare single-cell (8 um RCTD singlet) and multi-cell (56 um 7x7 tile)
lineage attribution across three intact FFPE colorectal Visium HD sections.
"""

from pathlib import Path
import gzip
import io
import re
import time
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix
from scipy.stats import spearmanr


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

VHD_DIR = ROOT / "data/spatial_visium_hd"
CAT_DIR = ROOT / "results/expanded_atlas"

SAMPLES = {"P1CRC": "GSM8594567", "P2CRC": "GSM8594568", "P5CRC": "GSM8594569"}
COMPARTMENTS = {
    "epithelial": {
        "Tumor I",
        "Tumor II",
        "Tumor III",
        "Tumor IV",
        "Tumor V",
        "Epithelial",
        "Enterocyte",
        "Goblet",
        "Neuroendocrine",
        "Tuft",
    },
    "stroma": {
        "CAF",
        "Fibroblast",
        "Myofibroblast",
        "Proliferating Fibroblast",
        "Vascular Fibroblast",
        "Pericytes",
        "Smooth Muscle",
        "vSM",
        "SM Stress Response",
        "Unknown III (SM)",
        "Endothelial",
        "Lymphatic Endothelial",
        "Adipocyte",
    },
    "myeloid": {"Macrophage", "Proliferating Macrophages", "cDC I", "mRegDC", "pDC", "Mast"},
    "T_NK": {"CD4 T cell", "CD8 T cell", "NK", "T cell", "Treg"},
    "B": {"Mature B", "Memory B", "Plasma", "B cell"},
    "Neutrophil": {"Neutrophil"},
}
COMP_NAMES = list(COMPARTMENTS.keys())


def parse_grid_coords(barcodes):
    """Parse s_008um_{row:05d}_{col:05d}-1 -> integer arrays (row, col)."""
    n = len(barcodes)
    rows = np.empty(n, dtype=np.int32)
    cols = np.empty(n, dtype=np.int32)
    for i, bc in enumerate(barcodes):
        parts = bc.split("_")
        rows[i] = int(parts[2])
        cols[i] = int(parts[3].split("-")[0])
    return rows, cols


def fast_spearman_matrix_vs_matrix(A, B):
    """Exact rank Spearman correlation between rows of A (M x N) and rows of B (K x N) -> (M x K)."""
    # Rank along axis=1
    Ar = np.apply_along_axis(lambda x: pd.Series(x).rank().to_numpy(dtype=np.float64), 1, A)
    Br = np.apply_along_axis(lambda x: pd.Series(x).rank().to_numpy(dtype=np.float64), 1, B)
    Ar -= Ar.mean(axis=1, keepdims=True)
    Br -= Br.mean(axis=1, keepdims=True)
    An = np.linalg.norm(Ar, axis=1, keepdims=True)
    Bn = np.linalg.norm(Br, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = (Ar @ Br.T) / (An @ Bn.T)
    return corr


def main():
    t0 = time.time()
    cat = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_sig = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    sig_genes = {
        s: g["gene"].astype(str).unique().tolist() for s, g in cat.groupby("sig_id", sort=False)
    }
    sig_ids = list(sig_genes.keys())
    print(
        f"Auditing {len(sig_ids)} signatures across P1CRC, P2CRC, P5CRC (8 um native + 7x7 pseudo-55 um tiles)...",
        flush=True,
    )

    sec_rows = []
    coloc_rows = []

    for patient, gsm in SAMPLES.items():
        tp = time.time()
        h5_path = VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5"
        meta_path = VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz"

        with gzip.open(meta_path, "rb") as fh:
            meta = pd.read_parquet(io.BytesIO(fh.read()))

        with h5py.File(h5_path, "r") as f:
            m = f["matrix"]
            features = m["features/name"].asstr()[:]
            feat_to_idx = {}
            for idx_f, fname in enumerate(features):
                feat_to_idx.setdefault(fname, []).append(idx_f)

            sig_idx_map = {}
            all_gi = set()
            for sid in sig_ids:
                idxs = set()
                for g in sig_genes[sid]:
                    if g in feat_to_idx:
                        idxs.update(feat_to_idx[g])
                    elif g.replace(".", "-") in feat_to_idx:
                        idxs.update(feat_to_idx[g.replace(".", "-")])
                sig_idx_map[sid] = sorted(idxs)
                all_gi.update(idxs)

            all_gi = np.array(sorted(all_gi), dtype=np.int64)
            gi_pos = {gidx: k for k, gidx in enumerate(all_gi)}
            n_g = len(all_gi)

            # Build sparse indicator matrix S_mat (n_sigs x n_g) for ultra-fast vectorized signature aggregation
            s_rows_ix, s_cols_ix, s_vals = [], [], []
            sig_n_cov = np.zeros(len(sig_ids), dtype=np.int32)
            for si, sid in enumerate(sig_ids):
                idxs = sig_idx_map[sid]
                sig_n_cov[si] = len(idxs)
                for gi in idxs:
                    s_rows_ix.append(si)
                    s_cols_ix.append(gi_pos[gi])
                    s_vals.append(1.0)
            S_mat = csr_matrix(
                (s_vals, (s_rows_ix, s_cols_ix)), shape=(len(sig_ids), n_g), dtype=np.float64
            )

            barcodes = m["barcodes"].asstr()[:]
            indptr = m["indptr"][:].astype("int64")
            n_bins = len(barcodes)

            tissue = meta.loc[meta.tissue.astype(int).eq(1)].set_index("barcode").loc[barcodes]
            singlet = (
                tissue.DeconvolutionClass.fillna("unclassified")
                .astype(str)
                .eq("singlet")
                .to_numpy()
            )
            label = tissue.DeconvolutionLabel1.fillna("unclassified").astype(str)
            comp_masks = {
                c: (singlet & label.isin(lset)).to_numpy() for c, lset in COMPARTMENTS.items()
            }

            # Map each 8-um bin to its 7x7 (56 um x 56 um) pseudo-Visium tile
            gr, gc = parse_grid_coords(barcodes)
            tile_keys = (gr // 7).astype(np.int64) * 100000 + (gc // 7).astype(np.int64)
            uniq_tiles, tile_inv, tile_bin_counts = np.unique(
                tile_keys, return_inverse=True, return_counts=True
            )
            valid_tile_mask = (
                tile_bin_counts >= 20
            )  # >=20 in-tissue 8-um bins (~>=40% of 49-bin 56-um spot)
            valid_tile_ids = np.flatnonzero(valid_tile_mask)
            n_tiles = len(valid_tile_ids)
            old2new_tile = np.full(len(uniq_tiles), -1, dtype=np.int32)
            old2new_tile[valid_tile_ids] = np.arange(n_tiles, dtype=np.int32)
            bin_tile = old2new_tile[
                tile_inv
            ]  # -1 for edge/sparse tiles, 0..n_tiles-1 for valid 56-um spots

            # Accumulators for (1) Native 8-um singlets & (2) 56-um pseudo-Visium spots
            comp_gene_sums = {c: np.zeros(n_g, dtype=np.float64) for c in COMP_NAMES}
            total_gene_sums = np.zeros(n_g, dtype=np.float64)
            comp_lib_sums = {c: 0.0 for c in COMP_NAMES}
            total_lib_sum = 0.0

            tile_lib = np.zeros(n_tiles, dtype=np.float64)
            tile_comp_bins = np.zeros((len(COMP_NAMES), n_tiles), dtype=np.int32)
            tile_comp_lib = np.zeros((len(COMP_NAMES), n_tiles), dtype=np.float64)
            # Track exact signature UMI sums per tile (n_sigs x n_tiles) and per-tile gene counts for z-scoring
            # Wait: n_g ~ 11,000, n_tiles ~ 7,000 -> float32 (11000 x 7000) is ~300 mb (easily fits in RAM)
            tile_gene_counts = np.zeros((n_g, n_tiles), dtype=np.float32)
            # Also track parent-lineage signature UMIs inside each tile for exact top-decile purity
            # Even faster: accumulate tile_comp_sig_umi only for the 6 lineages (6 x n_sigs x n_tiles -> 6*522*7000*4 = 87 mb)
            tile_comp_sig_umi = np.zeros((len(COMP_NAMES), len(sig_ids), n_tiles), dtype=np.float32)

            for start in range(0, n_bins, 16384):
                stop = min(start + 16384, n_bins)
                sl = slice(indptr[start], indptr[stop])
                sp = csc_matrix(
                    (m["data"][sl], m["indices"][sl], indptr[start : stop + 1] - indptr[start]),
                    shape=(len(features), stop - start),
                )
                sub_sp = sp[all_gi, :]  # Sparse (n_g x chunk)
                lib = np.asarray(sp.sum(axis=0)).ravel().astype(np.float64)
                total_gene_sums += np.asarray(sub_sp.sum(axis=1)).ravel()
                total_lib_sum += float(lib.sum())

                bt = bin_tile[start:stop]
                v_mask = bt >= 0
                if v_mask.any():
                    bt_v = bt[v_mask]
                    np.add.at(tile_lib, bt_v, lib[v_mask])
                    # Build sparse aggregation matrix B_agg (chunk_valid x n_tiles)
                    n_v = int(v_mask.sum())
                    B_agg = csr_matrix(
                        (np.ones(n_v, dtype=np.float32), (np.arange(n_v), bt_v)),
                        shape=(n_v, n_tiles),
                    )
                    sub_v = sub_sp[:, v_mask]
                    tile_gene_counts += (sub_v @ B_agg).toarray().astype(np.float32)

                for ci, c in enumerate(COMP_NAMES):
                    cm = comp_masks[c][start:stop]
                    if cm.any():
                        sub_c = sub_sp[:, cm]
                        comp_gene_sums[c] += np.asarray(sub_c.sum(axis=1)).ravel()
                        comp_lib_sums[c] += float(lib[cm].sum())
                        cm_v = cm & v_mask
                        if cm_v.any():
                            bt_cv = bt[cm_v]
                            np.add.at(tile_comp_bins[ci], bt_cv, 1)
                            np.add.at(tile_comp_lib[ci], bt_cv, lib[cm_v])
                            n_cv = int(cm_v.sum())
                            B_c = csr_matrix(
                                (np.ones(n_cv, dtype=np.float32), (np.arange(n_cv), bt_cv)),
                                shape=(n_cv, n_tiles),
                            )
                            # (S_mat @ sub_sp[:, cm_v]) @ B_c -> (n_sigs x n_tiles)
                            tile_comp_sig_umi[ci] += (
                                ((S_mat @ sub_sp[:, cm_v]) @ B_c).toarray().astype(np.float32)
                            )

        print(
            f"  [{patient}] loaded {n_bins:,} 8-um bins -> {n_tiles:,} valid 56-um pseudo-Visium tiles in {time.time() - tp:.1f}s.",
            flush=True,
        )

        # Part A: Native 8-um singlet attribution
        tot_sig_umi_all = np.asarray(S_mat @ total_gene_sums).ravel()
        comp_sig_umi_8um = np.vstack(
            [np.asarray(S_mat @ comp_gene_sums[c]).ravel() for c in COMP_NAMES]
        )  # (6 x n_sigs)
        singlet_sig_sum = comp_sig_umi_8um.sum(axis=0)
        tot_singlet_lib = sum(comp_lib_sums.values())

        # Part B: 56-um Pseudo-Visium Spot Scoring (log1p(CP10K) -> gene z-score -> mean_z per sig)
        # Normalize each tile to CP10K & log1p
        denom_t = np.maximum(tile_lib, 1.0)[None, :].astype(np.float32)
        tile_log = np.log1p(tile_gene_counts * (10000.0 / denom_t))
        # Row-z-score each gene across tiles (standard Visium spot signature scoring)
        g_mean = tile_log.mean(axis=1, keepdims=True)
        g_std = tile_log.std(axis=1, ddof=1, keepdims=True)
        g_std[g_std == 0] = 1.0
        tile_z = (tile_log - g_mean) / g_std
        # Signature spot scores (n_sigs x n_tiles) = (S_mat @ tile_z) / n_cov
        sig_scores_55 = (S_mat @ tile_z) / np.maximum(sig_n_cov[:, None], 1)

        # Ground-truth singlet UMI fraction per compartment inside each 56-um tile (6 x n_tiles)
        tile_singlet_lib_tot = np.maximum(tile_comp_lib.sum(axis=0, keepdims=True), 1.0)
        tile_comp_frac = tile_comp_lib / tile_singlet_lib_tot

        # Exact Spearman correlations between all 522 signature 55-um spot scores and all 6 ground-truth lineage fractions
        corr_55_vs_frac = fast_spearman_matrix_vs_matrix(
            sig_scores_55, tile_comp_frac
        )  # (n_sigs x 6)
        tile_sig_singlet_tot = tile_comp_sig_umi.sum(axis=0)  # (n_sigs x n_tiles)

        # Top-decile (top 10%) hotspot audit for every signature
        k_top = max(1, int(0.10 * n_tiles))
        for si, sid in enumerate(sig_ids):
            if sig_n_cov[si] < 2 or tot_sig_umi_all[si] <= 0 or singlet_sig_sum[si] <= 0:
                continue
            m = meta_sig.loc[sid]
            par = str(m["named_parent"])
            s8_pcts = 100.0 * comp_sig_umi_8um[:, si] / singlet_sig_sum[si]
            top8_i = int(np.argmax(s8_pcts))

            # 55-um spot metrics
            rhos_55 = corr_55_vs_frac[si]
            top55_i = int(np.nanargmax(rhos_55))
            top_tiles = np.argpartition(sig_scores_55[si], -k_top)[-k_top:]

            if par in COMP_NAMES:
                pi = COMP_NAMES.index(par)
                par_8um_pct = float(s8_pcts[pi])
                p_u = comp_sig_umi_8um[pi, si]
                o_u = singlet_sig_sum[si] - p_u
                p_l = comp_lib_sums[par]
                o_l = tot_singlet_lib - p_l
                par_R = (
                    float((p_u / p_l) / (o_u / o_l))
                    if (p_l > 0 and o_u > 0 and o_l > 0)
                    else np.nan
                )
                rho_par_55 = float(rhos_55[pi])
                zero_par_pct = float(100.0 * (tile_comp_bins[pi, top_tiles] == 0).mean())
                top_par_u = float(tile_comp_sig_umi[pi, si, top_tiles].sum())
                top_tot_u = float(tile_sig_singlet_tot[si, top_tiles].sum())
                top_par_umi_pct = 100.0 * top_par_u / top_tot_u if top_tot_u > 0 else np.nan
            else:
                par_8um_pct, par_R, rho_par_55, zero_par_pct, top_par_umi_pct = (
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                )

            sec_rows.append(
                dict(
                    patient=patient,
                    sig_id=sid,
                    library=m["library"],
                    library_group=m["library_group"],
                    named_parent=par,
                    strict_cell_type=bool(m["strict_cell_type"]),
                    ecotype=m["ecotype"] if pd.notna(m["ecotype"]) else "",
                    n_genes_cov=int(sig_n_cov[si]),
                    n_tiles_55um=n_tiles,
                    # Native 8-um metrics
                    vhd8_parent_R=round(par_R, 2) if np.isfinite(par_R) else np.nan,
                    vhd8_parent_pct=round(par_8um_pct, 1) if np.isfinite(par_8um_pct) else np.nan,
                    vhd8_top_comp=COMP_NAMES[top8_i],
                    vhd8_top_pct=round(float(s8_pcts[top8_i]), 1),
                    vhd8_epi_pct=round(float(s8_pcts[0]), 1),
                    vhd8_stroma_pct=round(float(s8_pcts[1]), 1),
                    vhd8_myeloid_pct=round(float(s8_pcts[2]), 1),
                    vhd8_TNK_pct=round(float(s8_pcts[3]), 1),
                    vhd8_B_pct=round(float(s8_pcts[4]), 1),
                    vhd8_Neut_pct=round(float(s8_pcts[5]), 1),
                    # Pseudo-55 um spot metrics
                    spot55_rho_parent=round(rho_par_55, 3) if np.isfinite(rho_par_55) else np.nan,
                    spot55_top_driver=COMP_NAMES[top55_i],
                    spot55_top_driver_rho=round(float(rhos_55[top55_i]), 3),
                    spot55_rho_epi=round(float(rhos_55[0]), 3),
                    spot55_rho_stroma=round(float(rhos_55[1]), 3),
                    spot55_rho_myeloid=round(float(rhos_55[2]), 3),
                    spot55_rho_TNK=round(float(rhos_55[3]), 3),
                    spot55_rho_B=round(float(rhos_55[4]), 3),
                    spot55_rho_Neut=round(float(rhos_55[5]), 3),
                    spot55_top10pct_zero_parent_pct=round(zero_par_pct, 1)
                    if np.isfinite(zero_par_pct)
                    else np.nan,
                    spot55_top10pct_parent_umi_pct=round(top_par_umi_pct, 1)
                    if np.isfinite(top_par_umi_pct)
                    else np.nan,
                )
            )

        # Part C: 55-um absent-lineage Co-Localization inside spots with zero parent singlets of both states
        sid2i = {s: i for i, s in enumerate(sig_ids)}
        coloc_pairs = [
            (
                "CE1_Phantom",
                "EcoTyper::Monocytes/Macrophages S06",
                "myeloid",
                "EcoTyper::NK cells S03",
                "T_NK",
            ),
            (
                "CE1_Phantom",
                "EcoTyper::Dendritic cells S08",
                "myeloid",
                "EcoTyper::Mast cells S05",
                "myeloid",
            ),
            (
                "CE1_Phantom",
                "EcoTyper::NK cells S03",
                "T_NK",
                "EcoTyper::Neutrophils S03",
                "Neutrophil",
            ),
            (
                "CE1_Phantom",
                "EcoTyper::Monocytes/Macrophages S06",
                "myeloid",
                "EcoTyper::Neutrophils S03",
                "Neutrophil",
            ),
            (
                "CE8_Phantom",
                "EcoTyper::Endothelial cells S04",
                "stroma",
                "EcoTyper::B cells S04",
                "B",
            ),
            (
                "CE8_Phantom",
                "EcoTyper::Fibroblasts S05",
                "stroma",
                "EcoTyper::CD4 T cells S07",
                "T_NK",
            ),
            ("CE7_Phantom", "EcoTyper::CD4 T cells S06", "T_NK", "EcoTyper::Plasma cells S06", "B"),
            (
                "Wu2024_55um",
                "WuCell2024::HLA-DR+CD74+_top20",
                "Neutrophil",
                "Bagaev::Macrophages",
                "myeloid",
            ),
            (
                "Wu2024_55um",
                "WuCell2024::VEGFA+SPP1+_top20",
                "Neutrophil",
                "Bagaev::Macrophages",
                "myeloid",
            ),
            ("PosCtrl_Clean", "Bagaev::T_cells", "T_NK", "Bagaev::B_cells", "B"),
            (
                "PosCtrl_Clean",
                "Bagaev::Neutrophil_signature",
                "Neutrophil",
                "Bagaev::CAF",
                "stroma",
            ),
        ]
        for grp_nm, s1, p1, s2, p2 in coloc_pairs:
            if s1 not in sid2i or s2 not in sid2i:
                continue
            sc1 = sig_scores_55[sid2i[s1]]
            sc2 = sig_scores_55[sid2i[s2]]
            r_all = float(spearmanr(sc1, sc2).statistic)
            # Spots with zero singlets of parent 1 and zero singlets of parent 2
            m_zero = (tile_comp_bins[COMP_NAMES.index(p1)] == 0) & (
                tile_comp_bins[COMP_NAMES.index(p2)] == 0
            )
            r_zero = (
                float(spearmanr(sc1[m_zero], sc2[m_zero]).statistic)
                if m_zero.sum() >= 30
                else np.nan
            )
            coloc_rows.append(
                dict(
                    patient=patient,
                    group=grp_nm,
                    sig1=s1,
                    parent1=p1,
                    sig2=s2,
                    parent2=p2,
                    n_all_tiles=n_tiles,
                    rho_all_55um_tiles=round(r_all, 3),
                    n_zero_both_parents=int(m_zero.sum()),
                    rho_zero_parent_55um_tiles=round(r_zero, 3) if np.isfinite(r_zero) else np.nan,
                )
            )

    df_sec = pd.DataFrame(sec_rows)
    df_sec.to_csv(CAT_DIR / "v7_visium_hd_8um_vs_55um_per_section.tsv", sep="\t", index=False)

    df_coloc = pd.DataFrame(coloc_rows)
    df_coloc.to_csv(CAT_DIR / "v7_visium_hd_55um_false_colocalization.tsv", sep="\t", index=False)

    # Aggregate median across the 3 FFPE CRC sections
    num_cols = [c for c in df_sec.columns if c.startswith("vhd8_") or c.startswith("spot55_")]
    num_cols = [c for c in num_cols if c not in {"vhd8_top_comp", "spot55_top_driver"}]
    med = df_sec.groupby(
        ["sig_id", "library", "library_group", "named_parent", "strict_cell_type", "ecotype"],
        as_index=False,
    )[num_cols].median()
    # Recompute median top compartment & top 55-um driver
    s8_cols = [
        "vhd8_epi_pct",
        "vhd8_stroma_pct",
        "vhd8_myeloid_pct",
        "vhd8_TNK_pct",
        "vhd8_B_pct",
        "vhd8_Neut_pct",
    ]
    r55_cols = [
        "spot55_rho_epi",
        "spot55_rho_stroma",
        "spot55_rho_myeloid",
        "spot55_rho_TNK",
        "spot55_rho_B",
        "spot55_rho_Neut",
    ]
    med["vhd8_top_comp"] = [COMP_NAMES[i] for i in np.argmax(med[s8_cols].to_numpy(), axis=1)]
    med["vhd8_hijacked"] = (med["vhd8_top_comp"] != med["named_parent"]) & med["named_parent"].isin(
        COMP_NAMES
    )
    med["spot55_top_driver"] = [
        COMP_NAMES[i] for i in np.nanargmax(med[r55_cols].to_numpy(), axis=1)
    ]
    med["spot55_hijacked"] = (med["spot55_top_driver"] != med["named_parent"]) & med[
        "named_parent"
    ].isin(COMP_NAMES)
    med.to_csv(CAT_DIR / "v7_visium_hd_8um_vs_55um_522sigs_summary.tsv", sep="\t", index=False)

    strict = med[med["strict_cell_type"] & med["named_parent"].isin(COMP_NAMES)]
    print(
        f"\nINTACT FFPE CRC VISIUM HD: NATIVE 8-um vs PSEUDO-55-um SUMMARY BY LIBRARY (n={len(strict)} strict CT sigs)"
    )
    lib_s = (
        strict.groupby(["library_group", "library"])
        .agg(
            n=("sig_id", "count"),
            vhd8_hijack_pct=("vhd8_hijacked", lambda x: round(100.0 * x.mean(), 1)),
            spot55_hijack_pct=("spot55_hijacked", lambda x: round(100.0 * x.mean(), 1)),
            med_vhd8_par_pct=("vhd8_parent_pct", "median"),
            med_spot55_rho_par=("spot55_rho_parent", "median"),
            med_top10_zero_par_pct=("spot55_top10pct_zero_parent_pct", "median"),
            med_top10_par_umi_pct=("spot55_top10pct_parent_umi_pct", "median"),
        )
        .reset_index()
    )
    print(lib_s.to_string(index=False), flush=True)

    print("\nColocalization in 56 µm tiles lacking parent markers")
    col_med = df_coloc.groupby(["group", "sig1", "sig2"], as_index=False)[
        ["rho_all_55um_tiles", "n_zero_both_parents", "rho_zero_parent_55um_tiles"]
    ].median()
    print(col_med.to_string(index=False), flush=True)
    print(f"\nTotal V7b Visium HD 8um vs 55um runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
