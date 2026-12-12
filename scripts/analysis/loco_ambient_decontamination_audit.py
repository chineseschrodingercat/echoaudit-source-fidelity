"""Repeat four-cohort recovery after adjusting for doublets and ambient RNA."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = RESULTS / "v6_2_final"
OUT.mkdir(parents=True, exist_ok=True)

from echoaudit_benchmark import (
    DATA,
    SC_DIR,
    ECO_W_DIR,
    CAT_DIR,
    LINEAGES,
    BLADDER_MARKERS,
    load_46_tumors,
)
from echopurge_loco_ablation import load_depmap_split, build_training_reference
from bayesprism_native_and_controls import (
    LIN6,
    CT_TO_PAR,
    norm_to_one_bayesprism,
    load_ecotyper69_specs,
    _nmf_30boot_flexible_worker,
)
from dual_gated_nmf_fine_subtypes_ihc import sample_bayesprism_cohort, bayesprism_gibbs_numba

TAU_GATE = {
    "T_NK": 0.025,
    "myeloid": 0.025,
    "B": 0.025,
    "stroma": 0.025,
    "Neutrophil": 0.010,
    "epithelial": 0.0,
}

# Disjoint canonical non-overlapping lineage markers for independent ambient-soup rho estimation
# (strictly canonical textbook markers, identical to Visium HD/PDO canonical panels)
CANONICAL_ANCHORS = {
    "T_NK": ["CD3D", "CD3E", "CD3G", "CD8A", "CD8B", "TRAC"],
    "myeloid": ["C1QA", "C1QB", "C1QC", "CSF1R", "CD163", "MARCO"],
    "B": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGKC"],
    "stroma": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PECAM1", "VWF", "CLDN5"],
    "Neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"],
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1"],
}


def estimate_soup_rho_tumor(mat6, gidx):
    """SoupX autoEstCont-style ambient contamination fraction rho for a tumor's 6 singlet compartments.
    For each compartment c with sufficient UMI, measure its observed count of canonical markers belonging
    to OTHER lineages (specifically high-soup lineages where ambient profile p_soup > 0) vs expected
    count if 100% of those UMIs came from ambient soup p_soup = total_UMI / sum(total_UMI).
    Wait: for each marker set of lineage l evaluated inside strictly disjoint compartments k != l,
    observed_ratio(k, l) = [sum_{g in M_l} C_{k,g} / N_k] / [sum_{g in M_l} C_{tot,g} / N_tot].
    Taking the median (or lower-trimmed mean) across non-target compartments gives a conservative,
    outlier-resistant estimate of the droplet ambient RNA fraction rho_t (typically 1-8% in 10x/inDrop).
    """
    N_k = mat6.sum(axis=1)  # (6,)
    tot_vec = mat6.sum(axis=0)
    N_tot = tot_vec.sum()
    if N_tot <= 0:
        return 0.0, np.zeros(mat6.shape[1]), {}

    p_soup = tot_vec / N_tot
    ratios = []
    detail = {}
    for l_idx, ln in enumerate(LIN6):
        gs = [g for g in CANONICAL_ANCHORS[ln] if g in gidx]
        if not gs:
            continue
        pos = gidx.get_indexer(gs)
        soup_rate = p_soup[pos].sum()
        if soup_rate < 1e-5:
            continue
        # Evaluate leakage strictly in non-parent compartments (excluding closely adjacent myeloid<->Neutrophil)
        obs_ratios_l = []
        for k_idx, kn in enumerate(LIN6):
            if k_idx == l_idx or N_k[k_idx] < 5000:
                continue
            if {ln, kn} == {"myeloid", "Neutrophil"}:
                continue
            # Also exclude T_NK <-> B minor lymphoid overlap if needed? No, keep all distinct lineages; median resists any single pair
            obs_rate = mat6[k_idx, pos].sum() / N_k[k_idx]
            obs_ratios_l.append(obs_rate / soup_rate)
        if obs_ratios_l:
            med_r = float(np.median(obs_ratios_l))
            detail[ln] = med_r
            ratios.append(med_r)
    rho = float(np.clip(np.median(ratios), 0.0, 0.20)) if ratios else 0.0
    return rho, p_soup, detail


def soup_subtract_mat6(mat6, rho, p_soup):
    """SoupX linear ambient subtraction per compartment: C_clean[k, g] = max(0, C[k, g] - rho * N_k * p_soup[g])."""
    N_k = mat6.sum(axis=1, keepdims=True)
    ambient_expected = rho * N_k * p_soup[None, :]
    return np.maximum(mat6 - ambient_expected, 0.0)


def check_bladder_single_cell_ambient():
    """Direct single-cell verification on the 8 raw 10x Bladder matrices:
    Compare raw 7-compartment (with Conflicting+Unassigned), strict singlets (excluding Conflicting+Unassigned),
    and cell-level SoupX ambient-subtracted singlets (estimating rho directly inside strict epithelial singlets).
    """
    print("\nAmbient RNA estimates in bladder cells", flush=True)
    marker_genes = sum(BLADDER_MARKERS.values(), [])
    rows = []
    for mat_path in sorted((SC_DIR / "bladder_pre").glob("GSM*_Patient*Tumor_matrix.mtx.gz")):
        idx = mat_path.name.split("_")[1].replace("Tumor", "")
        if idx == "Patient7B":
            continue
        ap = str(mat_path).replace("matrix.mtx.gz", "")
        gs = pd.read_csv(ap + "genes.tsv.gz", sep="\t", header=None)
        with gzip.open(mat_path, "rb") as fh:
            counts = mmread(fh).tocsr()
        if gs.shape[1] > 2:
            good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
            counts = counts[good]
            gs = gs[good]
        genes = gs.iloc[:, 1].astype(str).to_numpy()
        row_idx = pd.Index(genes)
        m_pos = [np.flatnonzero(row_idx == g)[0] for g in marker_genes]
        m_sub = counts[m_pos].tocsr()
        mc = []
        offset = 0
        for _, glist in BLADDER_MARKERS.items():
            k = len(glist)
            mc.append(np.asarray((m_sub[offset : offset + k] > 0).sum(axis=0)).ravel())
            offset += k
        mc = np.column_stack(mc)
        gates = mc >= 2
        gates[gates[:, 0], 2] = False
        n_hit = gates.sum(axis=1)
        n_cells = counts.shape[1]
        cell_umi = np.asarray(counts.sum(axis=0)).ravel()
        tot_umi = cell_umi.sum()
        f_conf = float(cell_umi[n_hit > 1].sum() / tot_umi)
        f_unas = float(cell_umi[n_hit == 0].sum() / tot_umi)
        epi_mask = (n_hit == 1) & gates[:, 1]  # pure Epithelial singlets
        # Measure immune/stromal canonical markers inside strictly pure Epithelial singlets vs whole tumor soup
        soup_vec = np.asarray(counts.sum(axis=1)).ravel() / tot_umi
        epi_vec = np.asarray(counts[:, epi_mask].sum(axis=1)).ravel()
        epi_umi = epi_vec.sum()
        rho_parts = {}
        for ln in ["T_NK", "myeloid", "B", "stroma"]:
            pos = [np.flatnonzero(row_idx == g)[0] for g in CANONICAL_ANCHORS[ln] if g in row_idx]
            if pos and soup_vec[pos].sum() > 1e-5 and epi_umi > 0:
                obs_r = (epi_vec[pos].sum() / epi_umi) / soup_vec[pos].sum()
                rho_parts[ln] = obs_r
        rho_epi = float(np.median(list(rho_parts.values()))) if rho_parts else np.nan
        # Fraction of pure epithelial cells containing >=1 immune/stromal anchor UMI
        imm_pos = [
            np.flatnonzero(row_idx == g)[0]
            for ln in ["T_NK", "myeloid", "B", "stroma"]
            for g in CANONICAL_ANCHORS[ln]
            if g in row_idx
        ]
        epi_with_imm = (
            float((np.asarray(counts[imm_pos][:, epi_mask].sum(axis=0)).ravel() > 0).mean())
            if epi_mask.sum()
            else np.nan
        )
        rows.append(
            dict(
                Patient=idx,
                N_Cells=n_cells,
                Conflicting_Doublet_UMI_pct=round(100 * f_conf, 2),
                Unassigned_UMI_pct=round(100 * f_unas, 2),
                Pure_Epi_Cells=int(epi_mask.sum()),
                Epi_Cells_Carrying_TME_Anchor_pct=round(100 * epi_with_imm, 1),
                Ambient_Rho_T_NK_pct=round(100 * rho_parts.get("T_NK", np.nan), 2),
                Ambient_Rho_Myeloid_pct=round(100 * rho_parts.get("myeloid", np.nan), 2),
                Ambient_Rho_B_pct=round(100 * rho_parts.get("B", np.nan), 2),
                Ambient_Rho_Stroma_pct=round(100 * rho_parts.get("stroma", np.nan), 2),
                Median_Ambient_Rho_pct=round(100 * rho_epi, 2),
            )
        )
    df_bl = pd.DataFrame(rows)
    df_bl.to_csv(
        OUT / "bladder_8tumors_singlecell_ambient_decomposition.tsv", sep="\t", index=False
    )
    print(df_bl.to_string(index=False), flush=True)
    return df_bl


def main():
    t0 = time.time()
    check_bladder_single_cell_ambient()

    print("\nSensitivity to three decontamination rules", flush=True)
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    all_genes = set(cat_df["gene"].astype(str).unique())
    for wf in ECO_W_DIR.glob("*__W.txt"):
        W_df = pd.read_table(wf, index_col=0, usecols=[0])
        all_genes.update(r[:-5] for r in W_df.index if r.endswith("__pos"))
    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(
        all_genes, seed=42
    )

    all_keys = sorted(samples_all.keys())
    cohorts = sorted(set(k[0] for k in all_keys))
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    gidx = pd.Index(common_g)
    bp_genes = sorted(
        (set(common_g) & set(cat_df["gene"].astype(str).unique())) & set(expr_dm.index)
    )
    gidx_bp = pd.Index(bp_genes)
    bp_in_c = gidx.get_indexer(gidx_bp)
    mal_idx = LIN6.index("epithelial")

    # Warm up Numba
    bayesprism_gibbs_numba(
        np.full(20, 50.0), np.full((6, 20), 1.0 / 20.0), 1.0, 200, 100, 2, 1, True
    )

    # Build strict 4-fold LOCO training references, anchors, purified EcoTyper specs, and BayesPrism phi_co
    fold_refs, fold_specs, fold_anchors, fold_phi = {}, {}, {}, {}
    for co in cohorts:
        tr_s = {k: v for k, v in samples_all.items() if k[0] != co}
        ref_df, _ = build_training_reference(tr_s, expr_dm, dm_train_ids, gene_cis_rho_train)
        fold_refs[co] = ref_df
        fold_specs[co] = load_ecotyper69_specs(ref_df)
        anc = {}
        for ln in ["T_NK", "myeloid", "B", "stroma", "Neutrophil"]:
            mol_thr = 0.55 if ln == "Neutrophil" else 0.75
            sub = ref_df[
                (ref_df["DepMapTrain_med_log2TPM"] < 0.5)
                & (ref_df["DepMapTrain_q90_log2TPM"] < 1.5)
                & (ref_df[f"R_{ln}"] >= 10.0)
                & (ref_df[f"MolShare_{ln}"] >= mol_thr)
                & (ref_df[f"CPM_{ln}"] >= 15.0)
            ].sort_values(f"R_{ln}", ascending=False)
            anc[ln] = list(sub.index[:6])
        fold_anchors[co] = anc

        tot = np.zeros((6, len(bp_genes)), dtype=np.float64)
        for k in [kk for kk in all_keys if kk[0] != co]:
            c0, _ = k
            gi_s, mat, lsum = samples_all[k]
            pos = gi_s.get_indexer(gidx_bp)
            for li in range(6):
                if c0 == "Melanoma" and LIN6[li] == "Neutrophil":
                    continue
                if lsum[li] > 0:
                    tot[li] += mat[li, pos] / lsum[li] * 1e6
        fold_phi[co] = np.vstack(
            [norm_to_one_bayesprism(tot[li], pseudo_min=1e-8) for li in range(6)]
        )

    # Strict 4-fold consensus purified markers (same 18 states as manuscript!)
    consensus_specs = []
    for si in range(len(fold_specs[cohorts[0]])):
        base_sp = dict(fold_specs[cohorts[0]][si])
        km_all = np.ones_like(base_sp["keep_mask"], dtype=bool)
        for co in cohorts:
            km_all &= fold_specs[co][si]["keep_mask"]
        base_sp["keep_mask"] = km_all
        consensus_specs.append(base_sp)

    # Assemble 3 tiers of per-tumor matrices:
    # Tier 0: Raw 7-compartment (original manuscript: includes 'other' Conflicting/Unassigned)
    # Tier 1: Strict Singlet-Only 6-compartment (excludes 'other' Conflicting/Unassigned)
    # Tier 2: Strict Singlet + SoupX-style Ambient RNA Subtraction (per-tumor rho estimated strictly from non-parent canonical leakage)
    tum_t0 = np.zeros((len(all_keys), 7, len(common_g)), dtype=np.float64)
    tum_t1 = np.zeros((len(all_keys), 6, len(common_g)), dtype=np.float64)
    tum_t2 = np.zeros((len(all_keys), 6, len(common_g)), dtype=np.float64)
    rho_rows = []
    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        m7 = mat[:, gi_s.get_indexer(gidx)]
        tum_t0[ti] = m7
        m6 = m7[:6].copy()
        tum_t1[ti] = m6
        rho_t, p_soup, det = estimate_soup_rho_tumor(m6, gidx)
        tum_t2[ti] = soup_subtract_mat6(m6, rho_t, p_soup)
        other_pct = 100.0 * m7[6].sum() / max(m7.sum(), 1.0)
        rho_rows.append(
            dict(
                Cohort=k[0],
                Patient=k[1],
                Other_DoubletUnassigned_UMI_pct=round(other_pct, 2),
                Est_Ambient_Rho_pct=round(100 * rho_t, 2),
                Rho_TNK_pct=round(100 * det.get("T_NK", np.nan), 2),
                Rho_Myeloid_pct=round(100 * det.get("myeloid", np.nan), 2),
                Rho_B_pct=round(100 * det.get("B", np.nan), 2),
                Rho_Stroma_pct=round(100 * det.get("stroma", np.nan), 2),
            )
        )
    df_rho = pd.DataFrame(rho_rows)
    df_rho.to_csv(OUT / "all46_per_tumor_doublet_and_ambient_rho.tsv", sep="\t", index=False)
    print("\nUnassigned and doublet fractions by cohort")
    print(
        df_rho.groupby("Cohort")[["Other_DoubletUnassigned_UMI_pct", "Est_Ambient_Rho_pct"]]
        .median()
        .round(2)
        .to_string(),
        flush=True,
    )

    summary_rows = []
    gate_all_rows = []
    state_detail_rows = []

    with ProcessPoolExecutor(max_workers=10) as ex:
        for tier_name, tum_arr, n_comp in [
            ("Tier0_Original_WithOther_RawAmbient", tum_t0, 7),
            ("Tier1_StrictSinglet_NoOther", tum_t1, 6),
            ("Tier2_StrictSinglet_SoupXAmbientDecontam", tum_t2, 6),
        ]:
            t_tier = time.time()
            intact_sum = tum_arr.sum(axis=1)
            cols_all = [f"{k[0]}::{k[1]}" for k in all_keys]
            intact_log = pd.DataFrame(
                np.log2(
                    intact_sum / np.maximum(intact_sum.sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0
                ).T,
                index=common_g,
                columns=cols_all,
            )

            # Run Stage 1b BayesPrism on Intact (strict 4-fold LOCO)
            intact_tf = {}
            for ci, co in enumerate(cohorts):
                te_idxs = [ti for ti, k in enumerate(all_keys) if k[0] == co]
                nms = [cols_all[ti] for ti in te_idxs]
                Xs = [
                    intact_sum[ti, bp_in_c]
                    * min(1.0, 200000.0 / max(intact_sum[ti, bp_in_c].sum(), 1.0))
                    for ti in te_idxs
                ]
                _, _, _, tf_c, _, _, _ = sample_bayesprism_cohort(
                    nms,
                    Xs,
                    fold_phi[co],
                    mal_idx,
                    chain_len=2000,
                    burn_in=1000,
                    thin=2,
                    seed_base=30000 + ci * 100,
                    ex=ex,
                )
                intact_tf.update(tf_c)

            ablated_logs = {}
            gate_lu = {}
            for li, ln in enumerate(LIN6):
                if ln == "epithelial":
                    continue
                keep_l = [j for j in range(n_comp) if j != li]
                ab_sum = tum_arr[:, keep_l, :].sum(axis=1)
                ab_log = pd.DataFrame(
                    np.log2(
                        ab_sum / np.maximum(ab_sum.sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0
                    ).T,
                    index=common_g,
                    columns=cols_all,
                )
                ablated_logs[ln] = ab_log

                # Gate 1a strict OOF
                ab_g1a, int_g1a = [], []
                for ti, k in enumerate(all_keys):
                    co = k[0]
                    ag = [g for g in fold_anchors[co][ln] if g in ab_log.index]
                    ab_g1a.append(float(ab_log.loc[ag, cols_all[ti]].median()) if ag else 0.0)
                    int_g1a.append(float(intact_log.loc[ag, cols_all[ti]].median()) if ag else 0.0)
                q75_ab_1a = float(np.quantile(ab_g1a, 0.75))
                q75_int_1a = float(np.quantile(int_g1a, 0.75))

                # Gate 1b strict 4-fold LOCO BayesPrism on ablated
                ab_tf_vals = []
                for ci, co in enumerate(cohorts):
                    te_idxs = [ti for ti, k in enumerate(all_keys) if k[0] == co]
                    nms = [cols_all[ti] for ti in te_idxs]
                    Xs = [
                        ab_sum[ti, bp_in_c]
                        * min(1.0, 200000.0 / max(ab_sum[ti, bp_in_c].sum(), 1.0))
                        for ti in te_idxs
                    ]
                    _, _, _, tf_c, _, _, _ = sample_bayesprism_cohort(
                        nms,
                        Xs,
                        fold_phi[co],
                        mal_idx,
                        chain_len=2000,
                        burn_in=1000,
                        thin=2,
                        seed_base=40000 + li * 500 + ci * 50,
                        ex=ex,
                    )
                    ab_tf_vals.extend([tf_c[nm][li] for nm in nms])
                int_tf_vals = [intact_tf[nm][li] for nm in cols_all]
                q75_ab_1b = float(np.quantile(ab_tf_vals, 0.75))
                q75_int_1b = float(np.quantile(int_tf_vals, 0.75))

                tau = TAU_GATE[ln]
                pass_ab = (q75_ab_1a >= 1.0) and (q75_ab_1b >= tau)
                pass_int = (q75_int_1a >= 1.0) and (q75_int_1b >= tau)
                gate_lu[ln] = (pass_ab, pass_int)
                gate_all_rows.append(
                    dict(
                        Tier=tier_name,
                        Lineage=ln,
                        Ab_G1a_q75=round(q75_ab_1a, 3),
                        Ab_G1b_q75=round(q75_ab_1b, 4),
                        Ab_DualGate=pass_ab,
                        Int_G1a_q75=round(q75_int_1a, 3),
                        Int_G1b_q75=round(q75_int_1b, 4),
                        Int_DualGate=pass_int,
                    )
                )

            # Run Stage 2 NMF QC on All46 consensus + HeldOut Melanoma/CRC/Bladder
            for eval_name, mask, sp_list in [
                ("All46_Strict4FoldConsensus", np.ones(len(all_keys), dtype=bool), consensus_specs),
                (
                    "HeldOut_Melanoma_n22",
                    np.array([k[0] == "Melanoma" for k in all_keys]),
                    fold_specs["Melanoma"],
                ),
                ("HeldOut_CRC_n11", np.array([k[0] == "CRC" for k in all_keys]), fold_specs["CRC"]),
                (
                    "HeldOut_Bladder_n8",
                    np.array([k[0] == "Bladder" for k in all_keys]),
                    fold_specs["Bladder"],
                ),
            ]:
                cols_sel = [cols_all[i] for i in np.flatnonzero(mask)]
                for ctype in ["Ablated", "Intact"]:
                    rows_ct = []
                    for sp in sp_list:
                        if sp["ct"] == "Epithelial.cells":
                            continue
                        par = CT_TO_PAR[sp["ct"]]
                        src_df = ablated_logs[par] if ctype == "Ablated" else intact_log
                        raw_sub = (
                            src_df.loc[:, cols_sel]
                            .reindex(sp["genes"])
                            .fillna(0.0)
                            .to_numpy(dtype=np.float64)
                        )
                        for m_key, km in [("orig", None), ("echopurge_floor", sp["keep_mask"])]:
                            out = _nmf_30boot_flexible_worker(
                                (
                                    sp["ct"],
                                    m_key,
                                    f"{tier_name}_{eval_name}_{ctype}",
                                    raw_sub,
                                    sp["W_full"],
                                    sp["init_st"],
                                    sp["g_idx"],
                                    sp["mp_rows"],
                                    km,
                                    "row_indep",
                                    None,
                                    None,
                                )
                            )
                            for r in out:
                                r["Parent"] = par
                                rows_ct.append(r)
                    df_ct = pd.DataFrame(rows_ct)
                    for m_lbl, m_key, use_g in [
                        ("Original_EcoTyper", "orig", False),
                        ("Ungated_Purify", "echopurge_floor", False),
                        ("DualGated_StrictLOCO", "echopurge_floor", True),
                    ]:
                        sub = df_ct[df_ct["Mode"] == m_key].copy()
                        if use_g:
                            gi_idx = 0 if ctype == "Ablated" else 1
                            sub["Final_Pass"] = sub["Pass_QC"] & sub["Parent"].map(
                                lambda p: bool(gate_lu[p][gi_idx])
                            )
                        else:
                            sub["Final_Pass"] = sub["Pass_QC"]
                        testable = sub[sub["n_markers_kept"] >= 4]
                        summary_rows.append(
                            dict(
                                Tier=tier_name,
                                Eval_Set=eval_name,
                                Cohort=ctype,
                                Method=m_lbl,
                                N_Total=len(sub),
                                N_Testable=len(testable),
                                N_Pass=int(sub["Final_Pass"].sum()),
                                Pass_of_63_pct=round(
                                    100.0 * sub["Final_Pass"].sum() / max(len(sub), 1), 1
                                ),
                                Pass_of_Testable_pct=round(
                                    100.0 * testable["Final_Pass"].sum() / max(len(testable), 1), 1
                                ),
                            )
                        )
                        if (
                            eval_name == "All46_Strict4FoldConsensus"
                            and m_lbl == "DualGated_StrictLOCO"
                            and ctype == "Ablated"
                        ):
                            for _, rr in testable.iterrows():
                                state_detail_rows.append(
                                    dict(
                                        Tier=tier_name,
                                        CellType=rr["CellType"],
                                        State=rr["State"],
                                        Parent=rr["Parent"],
                                        n_markers_kept=int(rr["n_markers_kept"]),
                                        Z=round(float(rr["Z"]), 2),
                                        Stage2_Pass=bool(rr["Pass_QC"]),
                                        Gate_Pass=bool(gate_lu[rr["Parent"]][0]),
                                        Final_Pass=bool(rr["Final_Pass"]),
                                    )
                                )
            print(f"Completed {tier_name} in {time.time() - t_tier:.1f}s", flush=True)

    df_gates = pd.DataFrame(gate_all_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_det = pd.DataFrame(state_detail_rows)
    df_gates.to_csv(OUT / "loco_3tier_gates.tsv", sep="\t", index=False)
    df_sum.to_csv(OUT / "loco_3tier_summary.tsv", sep="\t", index=False)
    df_det.to_csv(OUT / "loco_3tier_18states_detail.tsv", sep="\t", index=False)

    print("\nEligibility under each decontamination rule")
    print(df_gates.to_string(index=False))
    print("\nConsensus and holdout results")
    print(
        df_sum[df_sum["Method"].isin(["Original_EcoTyper", "DualGated_StrictLOCO"])].to_string(
            index=False
        )
    )
    print("\nIndividual eligible states")
    piv = df_det.pivot(index=["Parent", "CellType", "State"], columns="Tier", values="Final_Pass")
    print(piv.to_string())
    print(f"\nTOTAL RUNTIME: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
