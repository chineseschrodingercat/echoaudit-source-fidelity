"""Score the four external tumor cohorts, paired breast RNA and fine sublineages.

The 54-tumor cache supplies the common gene index. The separate 45-tumor
comparison uses breast, lung and bladder samples."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from fixed_truth_baselines_spatial_cox import partial_spearman
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig
from state_titration_and_residual_baseline import (
    BLADDER_DIR,
    PROLIF_GENES,
    EPI_RNA_GENES,
    zscore_sig_matrix,
    ols_residual,
)

SC_DIR = ROOT / "temp" / "data" / "scrna_unseen"
CACHE_PATH = SC_DIR / "unseen54_cache.npz"
TEMP_RES = ROOT / "temp" / "results"
TEMP_RES.mkdir(parents=True, exist_ok=True)

LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
L6_IDX = {k: i for i, k in enumerate(LIN6)}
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
F12_IDX = {k: i for i, k in enumerate(FINE12)}
FINE_TO_BROAD = {
    "Epithelial": "epithelial",
    "Fibroblast": "stroma",
    "Endothelial": "stroma",
    "Macrophage": "myeloid",
    "DC": "myeloid",
    "Mast": "myeloid",
    "Neutrophil": "Neutrophil",
    "CD8_T": "T_NK",
    "CD4_T": "T_NK",
    "NK": "T_NK",
    "B_cell": "B",
    "Plasma": "B",
}


def load_bladder_fine12(common_g):
    """Build exact 12-fine-cell-type pseudobulk UMI matrices (8, 12, G) from GSE267718 Bladder singlets."""
    gidx = pd.Index(common_g)
    res = {}
    for mp in sorted(BLADDER_DIR.glob("GSM*_Patient*Tumor_matrix.mtx.gz")):
        pat = mp.name.split("_")[1]
        ap = str(mp).replace("matrix.mtx.gz", "")
        gs = pd.read_csv(ap + "genes.tsv.gz", sep="\t", header=None)
        with gzip.open(mp, "rb") as fh:
            counts = mmread(fh).tocsr()
        if gs.shape[1] > 2:
            good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
            counts = counts[good]
            gs = gs[good]
        genes = gs.iloc[:, 1].astype(str).to_numpy()
        _, fi = np.unique(genes, return_index=True)
        fi = np.sort(fi)
        counts = counts[fi]
        genes = genes[fi]
        gi = pd.Index(genes)
        nc = counts.shape[1]

        def ec(gl):
            h = [gi.get_loc(g) for g in gl if g in gi]
            return np.asarray((counts[h, :] > 0).sum(axis=0)).ravel() if h else np.zeros(nc, int)

        g_epi = ec(["EPCAM", "KRT8", "KRT18", "KRT19"]) >= 2
        g_fib = ec(["COL1A1", "COL1A2", "DCN", "LUM"]) >= 2
        g_end = ec(["PECAM1", "VWF", "CLDN5", "CDH5"]) >= 2
        g_mac = ec(["CD68", "C1QA", "C1QB", "CD14", "CD163", "CSF1R"]) >= 2
        g_dc = (
            (ec(["CD1C", "FCER1A", "CLEC9A", "LAMP3"]) >= 1)
            & (ec(["HLA-DRA", "HLA-DPB1", "CD74"]) >= 2)
            & (~g_mac)
        )
        g_mast = ec(["TPSAB1", "TPSB2", "CPA3", "KIT"]) >= 2
        g_neut = ec(["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"]) >= 2
        g_tc = ec(["CD3D", "CD3E"]) >= 1
        g_cd8 = g_tc & (ec(["CD8A", "CD8B"]) >= 1) & (ec(["CD4"]) == 0)
        g_cd4 = g_tc & (ec(["CD4", "IL7R", "FOXP3"]) >= 1) & (ec(["CD8A", "CD8B"]) == 0)
        g_nk = (~g_tc) & (ec(["NKG7", "GNLY", "KLRD1", "KLRF1"]) >= 2)
        g_b = (ec(["MS4A1", "CD79A", "CD79B"]) >= 2) & (ec(["MZB1", "SDC1"]) == 0)
        g_pc = ec(["MZB1", "JCHAIN", "SDC1", "IGHG1", "IGKC"]) >= 2
        comp = np.column_stack(
            [
                g_epi,
                g_fib,
                g_end,
                (g_mac | g_dc | g_mast | g_neut),
                (g_cd8 | g_cd4 | g_nk),
                (g_b | g_pc),
            ]
        )
        pure = comp.sum(axis=1) == 1
        fm = {
            "Epithelial": pure & g_epi,
            "Fibroblast": pure & g_fib,
            "Endothelial": pure & g_end,
            "Macrophage": pure & g_mac & (~g_mast) & (~g_neut),
            "DC": pure & g_dc & (~g_mast) & (~g_neut),
            "Mast": pure & g_mast & (~g_mac),
            "Neutrophil": pure & g_neut & (~g_mac),
            "CD8_T": pure & g_cd8,
            "CD4_T": pure & g_cd4,
            "NK": pure & g_nk,
            "B_cell": pure & g_b,
            "Plasma": pure & g_pc & (~g_b),
        }
        pos = gi.get_indexer(gidx)
        ok_p = pos >= 0
        m12 = np.zeros((12, len(common_g)), dtype=np.float64)
        for fi_k, fn in enumerate(FINE12):
            ci = np.flatnonzero(fm[fn])
            if len(ci):
                v = np.asarray(counts[:, ci].sum(axis=1)).ravel().astype(np.float64)
                m12[fi_k, ok_p] = v[pos[ok_p]]
        res[("Bladder", pat)] = m12
    return res


def safe_spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 6 or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def main():
    t0 = time.time()
    print("Four additional cohorts")
    print("Matched breast bulk data and sublineage estimates")

    # Load cached 54 unseen primary tumors
    npz = np.load(CACHE_PATH, allow_pickle=True)
    u_genes = [str(g) for g in npz["genes"]]
    keys6 = [tuple(str(k).split("|", 1)) for k in npz["keys6"]]
    mat6 = npz["mat6"].astype(np.float64)  # (54, 6, G)
    keys12 = [tuple(str(k).split("|", 1)) for k in npz["keys12"]]
    mat12 = npz["mat12"].astype(np.float64)  # (37, 12, G)
    g2i = {g: i for i, g in enumerate(u_genes)}

    coh_cnts = pd.Series([k[0] for k in keys6]).value_counts().to_dict()
    print(
        f"Loaded {len(keys6)} brand-new primary tumors across 4 cohorts: {coh_cnts} (G={len(u_genes)})",
        flush=True,
    )

    # Load catalog + frozen 4-cancer training reference (zero retraining on Breast/HCC/ccRCC; NSCLC-held-out for LUAD_Ext!)
    samples_46 = load_46_tumors()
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
        set.intersection(*(set(v[0]) for v in samples_46.values()))
        | set(u_genes)
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)

    ref_full, post_full, _ = build_training_posterior_table(
        samples_46, expr_dm, dm_train_ids, gene_cis_rho_train
    )
    tr_no_nsclc = {k: v for k, v in samples_46.items() if k[0] != "NSCLC"}
    ref_no_nsclc, post_no_nsclc, _ = build_training_posterior_table(
        tr_no_nsclc, expr_dm, dm_train_ids, gene_cis_rho_train
    )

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

    # PART C3a-1: zero-SHOT OWNERSHIP, (1-f)/f LAW & REMEDIATION ON 54 UNSEEN TUMORS

    cohorts_u = sorted(set(k[0] for k in keys6))
    # Precompute per-cohort bulk log2(CPM+1), pure-parent log2(CPM+1), and true parent fractions
    coh_data = {}
    for coh in cohorts_u:
        idxs = [i for i, k in enumerate(keys6) if k[0] == coh]
        m = mat6[idxs]  # (N_c, 6, G)
        bulk = m.sum(axis=1)  # (N_c, G)
        bulk_lib = np.maximum(bulk.sum(axis=1, keepdims=True), 1.0)
        bulk_log = np.log2(bulk / bulk_lib * 1e6 + 1.0).T  # (G, N_c)
        comp_libs = m.sum(axis=2)  # (N_c, 6)
        fracs = comp_libs / np.maximum(comp_libs.sum(axis=1, keepdims=True), 1.0)
        pure_log = {}
        for lk, ln in enumerate(LIN6):
            cl = np.maximum(m[:, lk, :].sum(axis=1, keepdims=True), 1.0)
            pure_log[ln] = np.log2(m[:, lk, :] / cl * 1e6 + 1.0).T  # (G, N_c)
        # Purity + Prolif OLS covariates
        epi_i = [g2i[g] for g in EPI_RNA_GENES if g in g2i]
        pro_i = [g2i[g] for g in PROLIF_GENES if g in g2i]
        X_cov = np.column_stack(
            [zscore_sig_matrix(bulk_log, epi_i), zscore_sig_matrix(bulk_log, pro_i)]
        )
        coh_data[coh] = dict(
            pats=[keys6[i][1] for i in idxs],
            m=m,
            bulk_log=bulk_log,
            pure_log=pure_log,
            fracs=fracs,
            X_cov=X_cov,
        )

    # Also load real MATCHED BULK RNA-SEQ for Wu 2021 Breast
    b_bulk_df = pd.read_table(SC_DIR / "GSE176078_BRCA_bulk_clean.tsv.gz", index_col=0)
    b_pats_sc = coh_data["Breast"]["pats"]
    b_common = [p for p in b_pats_sc if p in b_bulk_df.columns]
    b_sc_pos = [b_pats_sc.index(p) for p in b_common]
    b_bulk_sub = b_bulk_df[b_common]
    b_bulk_log = np.log2(b_bulk_sub.div(b_bulk_sub.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)
    bg2i = {g: i for i, g in enumerate(b_bulk_log.index)}
    b_bulk_mat = b_bulk_log.to_numpy(dtype=np.float64)
    b_epi_i = [bg2i[g] for g in EPI_RNA_GENES if g in bg2i]
    b_pro_i = [bg2i[g] for g in PROLIF_GENES if g in bg2i]
    b_Xcov = np.column_stack(
        [zscore_sig_matrix(b_bulk_mat, b_epi_i), zscore_sig_matrix(b_bulk_mat, b_pro_i)]
    )
    print(
        f"Matched REAL bulk RNA-seq for Wu 2021 Breast: n={len(b_common)} paired primary tumors (G={len(b_bulk_log)})",
        flush=True,
    )

    c3a_rows = []
    real_bulk_rows = []
    for sid in strict_sids:
        par = str(s6.loc[sid, "named_parent"])
        if par == "Neutrophil":
            # Note: Wu Breast / Lu HCC / Zhang ccRCC 10x datasets do not capture neutrophils (0 neutrophil cells annotated)
            continue
        pk = L6_IDX[par]
        grd = str(s6.loc[sid, "EchoAudit_Grade"])
        grd_s = (
            "Grade_A"
            if grd.startswith("GRADE_A")
            else (
                "Grade_B"
                if grd.startswith("GRADE_B")
                else ("Grade_D" if grd.startswith("GRADE_D") else "Grade_C")
            )
        )
        was_dom = bool(s6.loc[sid, "cross_lineage_dominated_in_46t"])
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        av_raw = [g for g in raw_g if g in g2i]
        if len(av_raw) < 2:
            continue
        ix_raw = [g2i[g] for g in av_raw]

        for coh in cohorts_u:
            cd = coh_data[coh]
            # Require parent lineage captured in >=6 tumors in this cohort
            valid_t = cd["fracs"][:, pk] > 1e-4
            if valid_t.sum() < 6:
                continue
            ref_df, post_map = (
                (ref_no_nsclc, post_no_nsclc["q90Env"])
                if coh == "LUAD_Ext"
                else (ref_full, post_full["q90Env"])
            )

            # Molecular ownership share across this cohort's tumors (exact S_mol = UMI_parent / UMI_total)
            m_sub = cd["m"][valid_t][:, :, ix_raw]  # (Nt, 6, Gsig)
            par_umi = m_sub[:, pk, :].sum(axis=1)
            tot_umi = np.maximum(m_sub.sum(axis=(1, 2)), 1e-12)
            mol_share = float(np.median(par_umi / tot_umi))
            # Check if parent holds highest compartment UMI share in this unseen cohort (rank-1)
            comp_shares = np.median(m_sub.sum(axis=2) / tot_umi[:, None], axis=0)
            rk1_mol = float(np.argmax(comp_shares) == pk)

            # Fixed unmodified pure-cell ground truth state score & true parent fraction
            gt_state = zscore_sig_matrix(cd["pure_log"][par][:, valid_t], ix_raw)
            gt_frac = cd["fracs"][valid_t, pk]
            bl = cd["bulk_log"][:, valid_t]
            xc = cd["X_cov"][valid_t]

            s_raw = zscore_sig_matrix(bl, ix_raw)
            s_res = ols_residual(s_raw, xc)
            pur_g = purify_genes(raw_g, par, ref_df)
            av_pur = [g for g in pur_g if g in g2i]
            surv = len(av_pur) >= min(4, max(2, len(raw_g)))
            s_hard = zscore_sig_matrix(bl, [g2i[g] for g in av_pur]) if surv else None
            ws = post_map[par]
            wv = np.nan_to_num(np.array([float(ws.get(g, 0.0)) for g in av_raw]), nan=0.0)
            s_p3 = weighted_zscore_sig(bl, ix_raw, np.power(wv, 3.0))

            # Post-purification molecular share
            if surv:
                m_p = cd["m"][valid_t][:, :, [g2i[g] for g in av_pur]]
                mol_pur = float(
                    np.median(m_p[:, pk, :].sum(axis=1) / np.maximum(m_p.sum(axis=(1, 2)), 1e-12))
                )
                rk1_pur = float(
                    np.argmax(
                        np.median(
                            m_p.sum(axis=2) / np.maximum(m_p.sum(axis=(1, 2)), 1e-12)[:, None],
                            axis=0,
                        )
                    )
                    == pk
                )
            else:
                mol_pur, rk1_pur = np.nan, np.nan

            c3a_rows.append(
                dict(
                    cohort=coh,
                    sig_id=sid,
                    parent=par,
                    grade=grd_s,
                    was_dom=was_dom,
                    survived=surv,
                    molShare_Raw=mol_share,
                    rk1_Raw=rk1_mol,
                    molShare_Hard=mol_pur,
                    rk1_Hard=rk1_pur,
                    PF_Raw=safe_spearman(s_raw, gt_frac),
                    PF_Res=safe_spearman(s_res, gt_frac),
                    PF_Hard=safe_spearman(s_hard, gt_frac) if surv else np.nan,
                    PF_Prob3=safe_spearman(s_p3, gt_frac),
                    Part_Raw=partial_spearman(s_raw, gt_state, gt_frac),
                    Part_Res=partial_spearman(s_res, gt_state, gt_frac),
                    Part_Hard=partial_spearman(s_hard, gt_state, gt_frac) if surv else np.nan,
                    Part_Prob3=partial_spearman(s_p3, gt_state, gt_frac),
                )
            )

        # real MATCHED BULK RNA-SEQ on Wu 2021 Breast (n=24 paired tumors — zero pseudobulk!)
        av_rb = [g for g in raw_g if g in bg2i]
        if len(av_rb) >= 2:
            gt_frac_b = coh_data["Breast"]["fracs"][b_sc_pos, pk]
            gt_state_b = zscore_sig_matrix(coh_data["Breast"]["pure_log"][par][:, b_sc_pos], ix_raw)
            if (gt_frac_b > 1e-4).sum() >= 10:
                sr = zscore_sig_matrix(b_bulk_mat, [bg2i[g] for g in av_rb])
                so = ols_residual(sr, b_Xcov)
                pur_g = purify_genes(raw_g, par, ref_full)
                av_pb = [g for g in pur_g if g in bg2i]
                surv_b = len(av_pb) >= min(4, max(2, len(raw_g)))
                sh = zscore_sig_matrix(b_bulk_mat, [bg2i[g] for g in av_pb]) if surv_b else None
                ws = post_full["q90Env"][par]
                wv = np.nan_to_num(np.array([float(ws.get(g, 0.0)) for g in av_rb]), nan=0.0)
                sp = weighted_zscore_sig(b_bulk_mat, [bg2i[g] for g in av_rb], np.power(wv, 3.0))
                real_bulk_rows.append(
                    dict(
                        sig_id=sid,
                        parent=par,
                        grade=grd_s,
                        was_dom=was_dom,
                        survived=surv_b,
                        PF_Raw=safe_spearman(sr, gt_frac_b),
                        PF_Res=safe_spearman(so, gt_frac_b),
                        PF_Hard=safe_spearman(sh, gt_frac_b) if surv_b else np.nan,
                        PF_Prob3=safe_spearman(sp, gt_frac_b),
                        Part_Raw=partial_spearman(sr, gt_state_b, gt_frac_b),
                        Part_Res=partial_spearman(so, gt_state_b, gt_frac_b),
                        Part_Hard=partial_spearman(sh, gt_state_b, gt_frac_b) if surv_b else np.nan,
                        Part_Prob3=partial_spearman(sp, gt_state_b, gt_frac_b),
                    )
                )

    df3a = pd.DataFrame(c3a_rows)
    df_rb = pd.DataFrame(real_bulk_rows)
    df3a.to_csv(TEMP_RES / "c3a_unseen54_zeroshot_audit.tsv", sep="\t", index=False)
    df_rb.to_csv(TEMP_RES / "c3a_breast24_real_matched_bulk.tsv", sep="\t", index=False)

    print("\nOwnership and molecular majority in new cohorts")
    g_u = (
        df3a.groupby(["sig_id", "grade"])
        .agg(mol=("molShare_Raw", "median"), rk1=("rk1_Raw", "mean"), pf=("PF_Raw", "median"))
        .reset_index()
    )
    for gr in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        sub = g_u[g_u["grade"] == gr]
        print(
            f"  {gr:8s} (n={len(sub):3d}): Unseen MolShare={100 * sub.mol.median():5.1f}% | Unseen Rank-1={100 * sub.rk1.mean():5.1f}% | ParentFrac rho={sub.pf.median():.3f}"
        )
    # Check (1-f)/f precision (>50% molShare -> rank-1) on the 54 brand-new tumors
    over50 = df3a[df3a["molShare_Raw"] > 0.50]
    print(
        f"  (1-f)/f >50% MolShare -> Rank-1 precision on 54 unseen tumors: {100 * over50.rk1_Raw.mean():.1f}% ({int(over50.rk1_Raw.sum())}/{len(over50)} cohort-sig pairs)"
    )

    print("\nScore comparisons across the four cohorts")
    for coh in cohorts_u:
        sub = df3a[(df3a["cohort"] == coh) & df3a["survived"]]
        sub_d = sub[sub["was_dom"]]
        print(
            f"  {coh:10s} [Surv n={len(sub):3d}]: MolShare {100 * sub.molShare_Raw.median():4.1f}%->{100 * sub.molShare_Hard.median():4.1f}% | "
            f"PF Raw={sub.PF_Raw.median():.3f}, Res={sub.PF_Res.median():.3f}, Hard={sub.PF_Hard.median():.3f}, Prob3={sub.PF_Prob3.median():.3f} | "
            f"Partial Raw={sub.Part_Raw.median():.3f}, Res={sub.Part_Res.median():.3f}, Hard={sub.Part_Hard.median():.3f}, Prob3={sub.Part_Prob3.median():.3f}"
        )

    print(
        f"\nC3a.3: TRUE PAIRED REAL BULK RNA-SEQ vs SINGLE-CELL GROUND TRUTH (Wu 2021 Breast, n={len(b_common)} REAL TUMORS!)"
    )
    for lbl, sub in [
        ("Surviving (hard)", df_rb[df_rb["survived"]]),
        ("Prev-dominated surv", df_rb[df_rb["survived"] & df_rb["was_dom"]]),
        ("ALL strict (100% cov)", df_rb),
    ]:
        print(
            f"  [{lbl:22s} n={len(sub):3d}] PF: Raw={sub.PF_Raw.median():.3f} | Res={sub.PF_Res.median():.3f} | Hard={sub.PF_Hard.median():.3f} | Prob3={sub.PF_Prob3.median():.3f}  ||  "
            f"Partial: Raw={sub.Part_Raw.median():.3f} | Res={sub.Part_Res.median():.3f} | Hard={sub.Part_Hard.median():.3f} | Prob3={sub.Part_Prob3.median():.3f}"
        )

    # PART C3b: MULTI-CANCER FINE-12 SUBLINEAGE AUDIT & LOCO FINE-12 POSTERIOR WEIGHTING
    # (45 Fine-12 primary tumors across 3 independent organs: Breast n=26, LUAD n=11, Bladder n=8!)

    print("\nFine-12 comparisons within each parent", flush=True)
    bl_f12 = load_bladder_fine12(u_genes)
    # Combine Breast (26), LUAD_Ext (11), Bladder (8) -> 45 Fine-12 primary tumors
    f12_cohorts = {"Breast": [], "LUAD_Ext": [], "Bladder": []}
    for i, (coh, pat) in enumerate(keys12):
        f12_cohorts[coh].append(mat12[i])
    for (_, pat), m12_b in sorted(bl_f12.items()):
        f12_cohorts["Bladder"].append(m12_b)
    for c in f12_cohorts:
        f12_cohorts[c] = np.stack(f12_cohorts[c], axis=0)  # (N_c, 12, G)
        print(f"  Fine-12 cohort {c:10s}: {f12_cohorts[c].shape[0]} tumors")

    # Map ALL strict non-epithelial non-neutrophil signatures that unambiguously name a Fine-12 sublineage
    def infer_fine12(sid: str, bpar: str):
        s = sid.lower()
        if bpar == "B":
            if any(k in s for k in ["plasma", "asc", "_pc_", "early-pc"]):
                return "Plasma"
            return "B_cell"
        if bpar == "stroma":
            if any(k in s for k in ["endothel", "angio", "goveiacc2020::"]):
                return "Endothelial"
            if any(k in s for k in ["caf", "fibro", "matrix", "kieffercd2020::", "pan-f-tbrs"]):
                return "Fibroblast"
            return None
        if bpar == "myeloid":
            if "mast" in s:
                return "Mast"
            if any(k in s for k in ["dendritic", "::dc", "cdc", "pdc", "adc", "idc", "dc_", " dc"]):
                return "DC"
            if any(
                k in s
                for k in [
                    "macroph",
                    "monocyt",
                    "tam",
                    "::m1",
                    "::m2",
                    "m1_",
                    "m2_",
                    "mdsc",
                    "phagocyt",
                ]
            ):
                return "Macrophage"
            return None
        if bpar == "T_NK":
            if "cd8" in s or "tc17" in s:
                return "CD8_T"
            if any(
                k in s for k in ["cd4", "treg", "th1", "th2", "th17", "tfh", "helper", "regulatory"]
            ):
                return "CD4_T"
            if any(k in s for k in ["nk", "tangcell2023::", "cd56"]):
                return "NK"
            return None
        return None

    fine_list = []
    for sid in strict_sids:
        bpar = str(s6.loc[sid, "named_parent"])
        if bpar in ("epithelial", "Neutrophil"):
            continue
        ft = infer_fine12(sid, bpar)
        if ft is not None:
            grd = str(s6.loc[sid, "EchoAudit_Grade"])
            grd_s = (
                "Grade_A"
                if grd.startswith("GRADE_A")
                else (
                    "Grade_B"
                    if grd.startswith("GRADE_B")
                    else ("Grade_D" if grd.startswith("GRADE_D") else "Grade_C")
                )
            )
            fine_list.append(dict(sig_id=sid, Fine_CellType=ft, Broad_Parent=bpar, Grade=grd_s))
    fine_sigs = pd.DataFrame(fine_list)
    print(
        f"  Mapped {len(fine_sigs)} unambiguous Fine-12 signatures across 10 multi-sibling sublineages: {fine_sigs['Fine_CellType'].value_counts().to_dict()}",
        flush=True,
    )

    # Precompute DepMap q90 linear TPM on u_genes (training 446 lines only!)
    dm_q90_lin = np.zeros(len(u_genes), dtype=np.float64)
    for gi_i, g in enumerate(u_genes):
        if g in ref_full.index:
            dm_q90_lin[gi_i] = max(
                2.0 ** float(ref_full.loc[g, "DepMapTrain_q90_log2TPM"]) - 1.0, 0.0
            )

    def build_fine12_posterior(train_cohs):
        """leave-one-cancer-out 12-cell-type mass-action posterior w_g(fine_target) + 6-coarse posterior."""
        mats = np.concatenate([f12_cohorts[c] for c in train_cohs], axis=0)  # (N_tr, 12, G)
        libs = mats.sum(axis=2)  # (N_tr, 12)
        tot = np.maximum(libs.sum(axis=1, keepdims=True), 1.0)
        f12 = (libs / tot).mean(axis=0)
        f12 = f12 / max(f12.sum(), 1e-12)
        # Mean CPM per fine cell type across training tumors that contain that cell type
        cpm12 = np.zeros((12, len(u_genes)), dtype=np.float64)
        for k in range(12):
            ok = libs[:, k] > 100.0
            if ok.any():
                cpm12[k] = (mats[ok, k, :] / libs[ok, k : k + 1] * 1e6).mean(axis=0)
        # Conservative malignant epithelial envelope
        epi_env = np.maximum(cpm12[0], dm_q90_lin)
        eps = 0.5
        denom = f12[0] * (epi_env + eps)
        for k in range(1, 12):
            denom = denom + f12[k] * (cpm12[k] + eps)
        w_f12 = {}
        for k, fn in enumerate(FINE12):
            num = f12[0] * (epi_env + eps) if k == 0 else f12[k] * (cpm12[k] + eps)
            p_det = cpm12[k] / (cpm12[k] + 1.0)
            w_f12[fn] = np.clip((num / np.maximum(denom, 1e-12)) * p_det, 0.0, 1.0)
        return w_f12

    # Leave-one-organ-out evaluation across all 3 Fine-12 organs (Breast, LUAD_Ext, Bladder)
    f12_rows = []
    for test_coh in ["Breast", "LUAD_Ext", "Bladder"]:
        train_cohs = [c for c in ["Breast", "LUAD_Ext", "Bladder"] if c != test_coh]
        w_f12_map = build_fine12_posterior(train_cohs)
        # Also get matching coarse-6 posterior (out-of-sample)
        c6_post = post_no_nsclc["q90Env"] if test_coh == "LUAD_Ext" else post_full["q90Env"]
        if test_coh == "Bladder":
            tr_no_bl = {k: v for k, v in samples_46.items() if k[0] != "Bladder"}
            _, p_no_bl, _ = build_training_posterior_table(
                tr_no_bl, expr_dm, dm_train_ids, gene_cis_rho_train
            )
            c6_post = p_no_bl["q90Env"]

        tm = f12_cohorts[test_coh]  # (Nt, 12, G)
        t_libs = tm.sum(axis=2)  # (Nt, 12)
        t_fracs = t_libs / np.maximum(t_libs.sum(axis=1, keepdims=True), 1.0)
        t_bulk = tm.sum(axis=1)  # (Nt, G)
        t_bulk_log = np.log2(
            t_bulk / np.maximum(t_bulk.sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0
        ).T
        # Aggregate per-fine-type CPM on held-out organ for exact fine specificity R_fine & sibling dominance check
        t_cpm12 = np.zeros((12, len(u_genes)), dtype=np.float64)
        for k in range(12):
            ok = t_libs[:, k] > 100.0
            if ok.any():
                t_cpm12[k] = (tm[ok, k, :] / t_libs[ok, k : k + 1] * 1e6).mean(axis=0)
        t_umi12 = tm.sum(axis=0)  # (12, G)

        for _, frow in fine_sigs.iterrows():
            sid, ft, bpar = frow["sig_id"], frow["Fine_CellType"], frow["Broad_Parent"]
            fk = F12_IDX[ft]
            # Check fine type captured in >=6 tumors in this organ
            valid_t = t_libs[:, fk] > 100.0
            if valid_t.sum() < 6:
                continue
            raw_g = sig_genes_raw.get(
                sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
            )
            av_g = [g for g in raw_g if g in g2i]
            if len(av_g) < 2:
                continue
            ix = [g2i[g] for g in av_g]

            # Broad-compartment sibling indices (same broad parent, different fine type!)
            sib_ks = [F12_IDX[fn2] for fn2 in FINE12 if FINE_TO_BROAD[fn2] == bpar and fn2 != ft]
            if not sib_ks:
                continue

            # Compute exact weighted fine-12 UMI share & sibling ratio
            def _f12_metrics(w_vec):
                w = np.asarray(w_vec, dtype=np.float64)
                w = w / max(w.sum(), 1e-12)
                # Fine-12 molecular shares across all 12 types
                u_per_k = (t_umi12[:, ix] * w[None, :]).sum(axis=1)  # (12,)
                tot_u = max(u_per_k.sum(), 1e-12)
                fine_share = float(u_per_k[fk] / tot_u)
                broad_share = float((u_per_k[fk] + u_per_k[sib_ks].sum()) / tot_u)
                top_fine_k = int(np.argmax(u_per_k))
                fine_rk1 = float(top_fine_k == fk)
                # Did it pass broad dominance yet FAIL fine-12 dominance because of a same-broad-compartment sibling?
                broad_rk1 = float(FINE_TO_BROAD[FINE12[top_fine_k]] == bpar)
                sib_hijack = float(broad_rk1 == 1.0 and fine_rk1 == 0.0)
                # Fine-vs-sibling CPM ratio
                ft_cpm = float((w * t_cpm12[fk, ix]).sum())
                sib_cpm = float(max((w * t_cpm12[sk, ix]).sum() for sk in sib_ks))
                r_sib = (ft_cpm + 0.5) / (sib_cpm + 0.5)
                # Bulk score correlation with true fine-cell-type fraction
                sc_b = weighted_zscore_sig(t_bulk_log[:, valid_t], ix, w)
                rho_f = safe_spearman(sc_b, t_fracs[valid_t, fk])
                return fine_share, broad_share, fine_rk1, broad_rk1, sib_hijack, r_sib, rho_f

            w_raw = np.ones(len(ix))
            w_c6 = np.power(
                np.nan_to_num(np.array([float(c6_post[bpar].get(g, 0.0)) for g in av_g]), nan=0.0),
                3.0,
            )
            w_f12 = np.power(w_f12_map[ft][ix], 3.0)
            if w_c6.sum() <= 1e-12:
                w_c6 = w_raw
            if w_f12.sum() <= 1e-12:
                w_f12 = w_raw

            fs_r, bs_r, fk1_r, bk1_r, sh_r, rs_r, rf_r = _f12_metrics(w_raw)
            fs_6, bs_6, fk1_6, bk1_6, sh_6, rs_6, rf_6 = _f12_metrics(w_c6)
            fs_12, bs_12, fk1_12, bk1_12, sh_12, rs_12, rf_12 = _f12_metrics(w_f12)

            f12_rows.append(
                dict(
                    organ=test_coh,
                    sig_id=sid,
                    fine_type=ft,
                    broad_parent=bpar,
                    grade=frow["Grade"],
                    fineShare_Raw=fs_r,
                    fineRk1_Raw=fk1_r,
                    broadRk1_Raw=bk1_r,
                    sibHijack_Raw=sh_r,
                    Rsib_Raw=rs_r,
                    rhoFine_Raw=rf_r,
                    fineShare_C6=fs_6,
                    fineRk1_C6=fk1_6,
                    broadRk1_C6=bk1_6,
                    sibHijack_C6=sh_6,
                    Rsib_C6=rs_6,
                    rhoFine_C6=rf_6,
                    fineShare_F12=fs_12,
                    fineRk1_F12=fk1_12,
                    broadRk1_F12=bk1_12,
                    sibHijack_F12=sh_12,
                    Rsib_F12=rs_12,
                    rhoFine_F12=rf_12,
                )
            )

    df12 = pd.DataFrame(f12_rows)
    df12.to_csv(TEMP_RES / "c3b_multicancer_fine12_sibling_audit.tsv", sep="\t", index=False)

    print(
        f"  Evaluated {df12.sig_id.nunique()} fine-mapped signatures across 3 held-out organs (n={len(df12)} organ-sig tests):"
    )
    # Key finding 1: Among coarse-6 Rank-1 passing tests, how many STILL suffer same-broad-compartment sibling hijack?
    pass_b_raw = df12[df12["broadRk1_Raw"] == 1.0]
    pass_b_c6 = df12[df12["broadRk1_C6"] == 1.0]
    print(f"  Within-broad-compartment sibling hijacking rate among broad-Rank-1 signatures:")
    print(
        f"    Raw:      {100 * pass_b_raw.sibHijack_Raw.mean():5.1f}% ({int(pass_b_raw.sibHijack_Raw.sum())}/{len(pass_b_raw)}) pass coarse-6 yet are dominated by a sibling sublineage!"
    )
    print(
        f"    Coarse-6: {100 * pass_b_c6.sibHijack_C6.mean():5.1f}% ({int(pass_b_c6.sibHijack_C6.sum())}/{len(pass_b_c6)}) STILL dominated by a sibling sublineage under Coarse-6 weighting!"
    )
    pass_b_f12 = df12[df12["broadRk1_F12"] == 1.0]
    print(
        f"    Fine-12:  {100 * pass_b_f12.sibHijack_F12.mean():5.1f}% ({int(pass_b_f12.sibHijack_F12.sum())}/{len(pass_b_f12)}) under LOCO Fine-12 posterior weighting!"
    )

    print(
        "\n  Overall LOCO Fine-12 comparison (Raw vs Coarse-6 Prob vs Fine-12 Prob across 3 held-out organs):"
    )
    for lbl, col_fs, col_fk, col_rs, col_rf in [
        ("Raw", "fineShare_Raw", "fineRk1_Raw", "Rsib_Raw", "rhoFine_Raw"),
        ("Coarse-6 EchoAudit-Prob", "fineShare_C6", "fineRk1_C6", "Rsib_C6", "rhoFine_C6"),
        ("Fine-12 EchoAudit-Prob", "fineShare_F12", "fineRk1_F12", "Rsib_F12", "rhoFine_F12"),
    ]:
        print(
            f"    {lbl:25s}: Fine12 MolShare={100 * df12[col_fs].median():5.1f}% | Fine12 Rank-1={100 * df12[col_fk].mean():5.1f}% | Sibling Ratio R={df12[col_rs].median():5.2f}x | FineFrac rho={df12[col_rf].median():.3f}"
        )

    print(
        "\n  Per fine-cell-type breakdown (Fine-12 Rank-1 % and Sibling Ratio R: Raw -> Coarse-6 -> Fine-12):"
    )
    for ft, sub in df12.groupby("fine_type"):
        print(
            f"    {ft:12s} (n={len(sub):3d}): Rk1 {100 * sub.fineRk1_Raw.mean():4.1f}% -> C6 {100 * sub.fineRk1_C6.mean():4.1f}% -> F12 {100 * sub.fineRk1_F12.mean():4.1f}% | "
            f"R_sib {sub.Rsib_Raw.median():4.2f}x -> C6 {sub.Rsib_C6.median():4.2f}x -> F12 {sub.Rsib_F12.median():5.2f}x | "
            f"FineShare {100 * sub.fineShare_Raw.median():4.1f}% -> C6 {100 * sub.fineShare_C6.median():4.1f}% -> F12 {100 * sub.fineShare_F12.median():4.1f}%"
        )

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
