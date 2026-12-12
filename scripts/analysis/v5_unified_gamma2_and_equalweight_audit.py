"""Recompute the squared-weight analyses and equal-cancer comparisons."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from fixed_truth_baselines_spatial_cox import partial_spearman
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig
from state_titration_and_residual_baseline import (
    PROLIF_GENES,
    EPI_RNA_GENES,
    zscore_sig_matrix,
    ols_residual,
)
from unseen54_zeroshot_and_realbulk import (
    LIN6,
    L6_IDX,
    FINE12,
    F12_IDX,
    FINE_TO_BROAD,
    load_bladder_fine12,
    safe_spearman,
)
from xenium5k_4cancers_spatial import (
    SLIDES,
    XEN_DIR,
    COMP6,
    load_xenium_slide,
    classify_xenium_cells,
)

OUT_V5 = ROOT / "results" / "v5_final"
OUT_V5.mkdir(parents=True, exist_ok=True)

BULK_LIBS = {
    "Bagaev_29_Fges",
    "Bindea_2013_26",
    "Charoentong_2017_28",
    "Clinical_ICB_IOBR",
    "Danaher_2017_14",
    "EcoTyper_69_States",
    "EcoTyper_Lymphoma_44",
    "EcoTyper_Sarcoma_23",
    "Kotlov_LymphomaMap_27",
    "Published_Clinical_Benchmarks",
    "Rooney_2015",
    "xCell_2017_64",
}


def main():
    t0 = time.time()
    s6 = pd.read_table(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )

    # Bulk-intended vs Within-lineage scRNA split

    st = s6[s6["strict_cell_type"].astype(bool)].copy()
    st["fail"] = st["EchoAudit_Grade"].str.startswith(("GRADE_C", "GRADE_D"))
    st["is_bulk_intended"] = st["library"].isin(BULK_LIBS)
    b_sub = st[st["is_bulk_intended"]]
    sc_sub = st[~st["is_bulk_intended"]]
    print("Source assignment by library design")
    print(
        f"  All strict       : {int(st['fail'].sum())}/{len(st)} ({100 * st['fail'].mean():.1f}%)"
    )
    print(
        f"  Bulk-designed    : {int(b_sub['fail'].sum())}/{len(b_sub)} ({100 * b_sub['fail'].mean():.1f}%)"
    )
    print(
        f"  scRNA subcluster : {int(sc_sub['fail'].sum())}/{len(sc_sub)} ({100 * sc_sub['fail'].mean():.1f}%)"
    )

    # Exact 4-cancer EQUAL-WEIGHT Shapley (25% each) & 7-cancer (100 tumors) robustness

    v7_pt = pd.read_table(
        ROOT / "results" / "expanded_atlas" / "v7_46tumors_522sigs_per_tumor.tsv.gz"
    )
    v7_st = v7_pt[v7_pt["sig_id"].isin(st.index)].copy()
    shap_cols = ["shap_Neut", "shap_myeloid", "shap_epi", "shap_TNK", "shap_B", "shap_stroma"]
    par_to_col = {
        "Neutrophil": "shap_Neut",
        "myeloid": "shap_myeloid",
        "epithelial": "shap_epi",
        "T_NK": "shap_TNK",
        "B": "shap_B",
        "stroma": "shap_stroma",
    }

    # Per-cohort median Shapley vector, then equal-weighted average across the 4 discovery cancers (25% each)
    c_med = v7_st.groupby(["sig_id", "cohort"])[shap_cols].median().reset_index()
    eq4_shap = c_med.groupby("sig_id")[shap_cols].mean()
    unw46_shap = v7_st.groupby("sig_id")[shap_cols].median()

    shap_eq_rows = []
    for sid in st.index:
        if sid not in eq4_shap.index:
            continue
        par = str(s6.loc[sid, "named_parent"])
        pcol = par_to_col[par]
        top_unw = unw46_shap.loc[sid].idxmax()
        top_eq4 = eq4_shap.loc[sid].idxmax()
        shap_eq_rows.append(
            dict(
                sig_id=sid,
                parent=par,
                is_bulk=bool(st.loc[sid, "is_bulk_intended"]),
                fail_unw46=(top_unw != pcol),
                fail_eq4=(top_eq4 != pcol),
                par_shap_unw46=float(unw46_shap.loc[sid, pcol]),
                par_shap_eq4=float(eq4_shap.loc[sid, pcol]),
            )
        )
    df_seq = pd.DataFrame(shap_eq_rows)
    df_seq.to_csv(OUT_V5 / "v5_exact_shapley_equal4cancer_robustness.tsv", sep="\t", index=False)
    print("\nPooled and equal-cancer Shapley estimates")
    print(
        f"  46-tumor unweighted failed : {int(df_seq.fail_unw46.sum())}/{len(df_seq)} ({100 * df_seq.fail_unw46.mean():.1f}%)"
    )
    print(
        f"  4-cancer EQUAL-WEIGHT fail : {int(df_seq.fail_eq4.sum())}/{len(df_seq)} ({100 * df_seq.fail_eq4.mean():.1f}%) | exact pass/fail agreement = {100 * (df_seq.fail_unw46 == df_seq.fail_eq4).mean():.1f}% | parent Shapley r = {df_seq.par_shap_unw46.corr(df_seq.par_shap_eq4):.4f}"
    )

    samples_46 = load_46_tumors()
    cancers_4 = sorted(set(k[0] for k in samples_46))
    common_46 = sorted(set.intersection(*(set(v[0]) for v in samples_46.values())))
    g2i_46 = {g: i for i, g in enumerate(common_46)}

    npz = np.load(ROOT / "temp" / "data" / "scrna_unseen" / "unseen54_cache.npz", allow_pickle=True)
    u_genes = [str(g) for g in npz["genes"]]
    keys6 = [tuple(str(k).split("|", 1)) for k in npz["keys6"]]
    mat6 = npz["mat6"].astype(np.float64)
    keys12 = [tuple(str(k).split("|", 1)) for k in npz["keys12"]]
    mat12 = npz["mat12"].astype(np.float64)
    g2i_u = {g: i for i, g in enumerate(u_genes)}

    c4_mats = {c: [] for c in cancers_4}
    for (coh, pat), val in samples_46.items():
        gs, mat_l = val[0], val[1]
        gi = pd.Index(gs)
        pos = gi.get_indexer(common_46)
        c4_mats[coh].append(mat_l[:6, pos])
    for c in cancers_4:
        c4_mats[c] = np.stack(c4_mats[c], axis=0)

    eq_rows = []
    strict_sids_all = st.index.tolist()
    for sid in strict_sids_all:
        par = str(s6.loc[sid, "named_parent"])
        pk = L6_IDX[par]
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        ix46 = [g2i_46[g] for g in raw_g if g in g2i_46]
        if len(ix46) < 2:
            continue
        per_t_shares, per_c_meds = [], []
        for c in cancers_4:
            m = c4_mats[c][:, :, ix46]
            cs = m.sum(axis=2)
            sh = cs / np.maximum(cs.sum(axis=1, keepdims=True), 1e-12)
            per_t_shares.append(sh)
            per_c_meds.append(np.median(sh, axis=0))
        dom46 = int(np.argmax(np.median(np.vstack(per_t_shares), axis=0))) != pk
        dom_eq4 = int(np.argmax(np.mean(np.vstack(per_c_meds), axis=0))) != pk
        ix_u = [g2i_u[g] for g in raw_g if g in g2i_u]
        dom_eq7 = dom_eq4
        if len(ix_u) >= 2 and par != "Neutrophil":
            c7_meds = list(per_c_meds)
            for uc in ["Breast", "HCC", "ccRCC"]:
                ui = [i for i, k in enumerate(keys6) if k[0] == uc]
                cs = mat6[ui][:, :, ix_u].sum(axis=2)
                c7_meds.append(
                    np.median(cs / np.maximum(cs.sum(axis=1, keepdims=True), 1e-12), axis=0)
                )
            dom_eq7 = int(np.argmax(np.mean(np.vstack(c7_meds), axis=0))) != pk
        eq_rows.append(
            dict(
                sig_id=sid,
                parent=par,
                orig_fail=bool(st.loc[sid, "fail"]),
                dom46_umi=dom46,
                dom_eq4_umi=dom_eq4,
                dom_eq7_umi=dom_eq7,
            )
        )
    df_eq = pd.DataFrame(eq_rows)
    df_eq.to_csv(OUT_V5 / "v5_equal_cancer_weight_robustness.tsv", sep="\t", index=False)
    ne_eq = df_eq[df_eq["parent"] != "Neutrophil"]
    print("\nEqual weighting across seven cancers")
    print(
        f"  4-cancer equal-weight UMI fail : {int(ne_eq.dom_eq4_umi.sum())}/{len(ne_eq)} ({100 * ne_eq.dom_eq4_umi.mean():.1f}%)"
    )
    print(
        f"  7-cancer equal-weight UMI fail : {int(ne_eq.dom_eq7_umi.sum())}/{len(ne_eq)} ({100 * ne_eq.dom_eq7_umi.mean():.1f}%) | agreement = {100 * (ne_eq.dom_eq4_umi == ne_eq.dom_eq7_umi).mean():.1f}%"
    )

    # Existing gamma=2 metrics from LOCO (S10j), Titration (S10l), CD8 IHC (S10k), CPTAC (S9i)

    print("\nSquared weights in the original controls")
    s10j = pd.read_table(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S10j_ZeroThreshold_PosteriorWeighting_LOCO_460Sigs.tsv"
    )
    print("  S10j columns:", s10j.columns.tolist())
    if "variant" in s10j.columns:
        print(s10j.to_string(index=False))
    else:
        for col_p in ["PF", "Part", "Fix"]:
            cs = [c for c in s10j.columns if c.startswith(col_p)]
            if cs:
                sm = (
                    s10j[s10j["survived_hard"].astype(bool)]
                    if "survived_hard" in s10j.columns
                    else s10j
                )
                print(
                    f"  LOCO {col_p} (n={len(sm)}):",
                    {c: round(float(sm[c].median()), 3) for c in cs},
                )
                if "was_dom" in sm.columns:
                    sd = sm[sm["was_dom"].astype(bool)]
                    print(
                        f"  LOCO {col_p} dom (n={len(sd)}):",
                        {c: round(float(sd[c].median()), 3) for c in cs},
                    )

    s10l = pd.read_table(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S10l_ZeroThreshold_PosteriorWeighting_NonCircular_Titration.tsv"
    )
    print("  S10l (Bladder Titration) shape:", s10l.shape, "cols:", s10l.columns.tolist()[:12])
    for lbl, sub in [("All 157", s10l), ("Dom 58", s10l[s10l["was_dom"].astype(bool)])]:
        cols_show = [
            c
            for c in s10l.columns
            if any(k in c for k in ["Raw", "Hard", "q90Env_g2", "q90Env_g3", "g2", "g3"])
        ]
        print(f"  Titration {lbl}:", {c: round(float(sub[c].median()), 3) for c in cols_show[:12]})

    # Compute exact GAMMA=2 on 54 Unseen Tumors + Wu Breast 24 Real Bulk + Hierarchical Fine-12

    all_genes = sorted(set(common_46) | set(u_genes) | set(cat_df["gene"].astype(str).unique()))
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)
    ref_full, post_full, _ = build_training_posterior_table(
        samples_46, expr_dm, dm_train_ids, gene_cis_rho_train
    )
    _, post_no_nsclc, _ = build_training_posterior_table(
        {k: v for k, v in samples_46.items() if k[0] != "NSCLC"},
        expr_dm,
        dm_train_ids,
        gene_cis_rho_train,
    )
    _, post_no_bl, _ = build_training_posterior_table(
        {k: v for k, v in samples_46.items() if k[0] != "Bladder"},
        expr_dm,
        dm_train_ids,
        gene_cis_rho_train,
    )

    # Unseen 54 + Real Bulk Breast 24 (gamma=2 vs gamma=3)
    cohorts_u = sorted(set(k[0] for k in keys6))
    coh_data = {}
    for coh in cohorts_u:
        idxs = [i for i, k in enumerate(keys6) if k[0] == coh]
        m = mat6[idxs]
        bulk = m.sum(axis=1)
        bulk_log = np.log2(bulk / np.maximum(bulk.sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0).T
        comp_libs = m.sum(axis=2)
        fracs = comp_libs / np.maximum(comp_libs.sum(axis=1, keepdims=True), 1.0)
        pure_log = {
            ln: np.log2(
                m[:, lk, :] / np.maximum(m[:, lk, :].sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0
            ).T
            for lk, ln in enumerate(LIN6)
        }
        coh_data[coh] = dict(
            pats=[keys6[i][1] for i in idxs], m=m, bulk_log=bulk_log, pure_log=pure_log, fracs=fracs
        )

    b_bulk_df = pd.read_table(
        ROOT / "temp" / "data" / "scrna_unseen" / "GSE176078_BRCA_bulk_clean.tsv.gz", index_col=0
    )
    b_pats_sc = coh_data["Breast"]["pats"]
    b_common = [p for p in b_pats_sc if p in b_bulk_df.columns]
    b_sc_pos = [b_pats_sc.index(p) for p in b_common]
    b_bulk_sub = b_bulk_df[b_common]
    b_bulk_log = np.log2(b_bulk_sub.div(b_bulk_sub.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)
    bg2i = {g: i for i, g in enumerate(b_bulk_log.index)}
    b_bulk_mat = b_bulk_log.to_numpy(dtype=np.float64)

    c3a_df = pd.read_table(ROOT / "results" / "v4_breadth" / "c3a_unseen54_zeroshot_audit.tsv")
    rb_df = pd.read_table(ROOT / "results" / "v4_breadth" / "c3a_breast24_real_matched_bulk.tsv")

    pf_p2_u, part_p2_u = [], []
    for _, row in c3a_df.iterrows():
        sid, par, coh = row["sig_id"], row["parent"], row["cohort"]
        pk = L6_IDX[par]
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        av = [g for g in raw_g if g in g2i_u]
        ix = [g2i_u[g] for g in av]
        cd = coh_data[coh]
        vt = cd["fracs"][:, pk] > 1e-4
        pm = post_no_nsclc["q90Env"] if coh == "LUAD_Ext" else post_full["q90Env"]
        wv = np.nan_to_num(np.array([float(pm[par].get(g, 0.0)) for g in av]), nan=0.0)
        s2 = weighted_zscore_sig(cd["bulk_log"][:, vt], ix, np.power(wv, 2.0))
        gt_f = cd["fracs"][vt, pk]
        gt_s = zscore_sig_matrix(cd["pure_log"][par][:, vt], ix)
        pf_p2_u.append(safe_spearman(s2, gt_f))
        part_p2_u.append(partial_spearman(s2, gt_s, gt_f))
    c3a_df["PF_Prob2"] = pf_p2_u
    c3a_df["Part_Prob2"] = part_p2_u
    c3a_df.to_csv(
        ROOT / "results" / "v4_breadth" / "c3a_unseen54_zeroshot_audit.tsv", sep="\t", index=False
    )
    c3a_df.to_csv(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S10m_Unseen54_4Cohorts_ZeroShot_Audit.tsv",
        sep="\t",
        index=False,
    )

    pf_p2_rb, part_p2_rb = [], []
    for _, row in rb_df.iterrows():
        sid, par = row["sig_id"], row["parent"]
        pk = L6_IDX[par]
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        av_rb = [g for g in raw_g if g in bg2i]
        ix_u = [g2i_u[g] for g in raw_g if g in g2i_u]
        wv = np.nan_to_num(
            np.array([float(post_full["q90Env"][par].get(g, 0.0)) for g in av_rb]), nan=0.0
        )
        s2 = weighted_zscore_sig(b_bulk_mat, [bg2i[g] for g in av_rb], np.power(wv, 2.0))
        gt_f = coh_data["Breast"]["fracs"][b_sc_pos, pk]
        gt_s = zscore_sig_matrix(coh_data["Breast"]["pure_log"][par][:, b_sc_pos], ix_u)
        pf_p2_rb.append(safe_spearman(s2, gt_f))
        part_p2_rb.append(partial_spearman(s2, gt_s, gt_f))
    rb_df["PF_Prob2"] = pf_p2_rb
    rb_df["Part_Prob2"] = part_p2_rb
    rb_df.to_csv(
        ROOT / "results" / "v4_breadth" / "c3a_breast24_real_matched_bulk.tsv",
        sep="\t",
        index=False,
    )
    rb_df.to_csv(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S10n_Wu2021_Breast24_RealMatchedBulk_Audit.tsv",
        sep="\t",
        index=False,
    )

    print("\nAdditional single-cell and breast bulk comparisons")
    for coh, s in c3a_df[c3a_df["was_dom"].astype(bool)].groupby("cohort"):
        print(
            f"  Unseen Dom {coh:10s}: Raw={s.PF_Raw.median():.3f} Res={s.PF_Res.median():.3f} Prob(g2)={s.PF_Prob2.median():.3f} Prob(g3)={s.PF_Prob3.median():.3f}"
        )
    for lbl, sub in [
        ("RealBulk Surv (205)", rb_df[rb_df["survived"].astype(bool)]),
        ("RealBulk All (390)", rb_df),
    ]:
        print(
            f"  {lbl:20s}: Raw={sub.PF_Raw.median():.3f} Res={sub.PF_Res.median():.3f} Hard={sub.PF_Hard.median():.3f} Prob(g2)={sub.PF_Prob2.median():.3f} Prob(g3)={sub.PF_Prob3.median():.3f}"
        )

    # Hierarchical Fine-12 (gamma=2 vs gamma=3)
    bl_f12 = load_bladder_fine12(u_genes)
    f12_cohorts = {"Breast": [], "LUAD_Ext": [], "Bladder": []}
    for i, (coh, pat) in enumerate(keys12):
        f12_cohorts[coh].append(mat12[i])
    for (_, pat), m12_b in sorted(bl_f12.items()):
        f12_cohorts["Bladder"].append(m12_b)
    for c in f12_cohorts:
        f12_cohorts[c] = np.stack(f12_cohorts[c], axis=0)

    def build_sib_cond(train_cohs):
        mats = np.concatenate([f12_cohorts[c] for c in train_cohs], axis=0)
        libs = mats.sum(axis=2)
        f12 = (libs / np.maximum(libs.sum(axis=1, keepdims=True), 1.0)).mean(axis=0)
        cpm12 = np.zeros((12, len(u_genes)), dtype=np.float64)
        for k in range(12):
            ok = libs[:, k] > 100.0
            if ok.any():
                cpm12[k] = (mats[ok, k, :] / libs[ok, k : k + 1] * 1e6).mean(axis=0)
        w_sib = {}
        for k, fn in enumerate(FINE12):
            bpar = FINE_TO_BROAD[fn]
            mems = [F12_IDX[fn2] for fn2 in FINE12 if FINE_TO_BROAD[fn2] == bpar]
            denom = sum(f12[m] * (cpm12[m] + 0.5) for m in mems)
            w_sib[fn] = np.clip((f12[k] * (cpm12[k] + 0.5)) / np.maximum(denom, 1e-12), 0.0, 1.0)
        return w_sib

    h12_df = pd.read_table(ROOT / "results" / "v4_breadth" / "c3b_hierarchical_fine12_audit.tsv")
    sib_cache = {
        tc: build_sib_cond([c for c in ["Breast", "LUAD_Ext", "Bladder"] if c != tc])
        for tc in ["Breast", "LUAD_Ext", "Bladder"]
    }
    t_cache = {}
    for tc in ["Breast", "LUAD_Ext", "Bladder"]:
        tm = f12_cohorts[tc]
        t_libs = tm.sum(axis=2)
        t_fracs = t_libs / np.maximum(t_libs.sum(axis=1, keepdims=True), 1.0)
        t_bulk = tm.sum(axis=1)
        t_bulk_log = np.log2(
            t_bulk / np.maximum(t_bulk.sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0
        ).T
        t_cpm12 = np.zeros((12, len(u_genes)), dtype=np.float64)
        for k in range(12):
            ok = t_libs[:, k] > 100.0
            if ok.any():
                t_cpm12[k] = (tm[ok, k, :] / t_libs[ok, k : k + 1] * 1e6).mean(axis=0)
        t_cache[tc] = (t_libs, t_fracs, t_bulk_log, t_cpm12, tm.sum(axis=0))

    new_cols = {
        k: []
        for k in [
            "fs6_g2",
            "fk6_g2",
            "bk6_g2",
            "sh6_g2",
            "rs6_g2",
            "rf6_g2",
            "fsh_g2",
            "fkh_g2",
            "bkh_g2",
            "shh_g2",
            "rsh_g2",
            "rfh_g2",
        ]
    }
    for _, r in h12_df.iterrows():
        tc, sid, ft, bpar = r["organ"], r["sig_id"], r["fine_type"], r["broad_parent"]
        fk = F12_IDX[ft]
        t_libs, t_fracs, t_bulk_log, t_cpm12, t_umi12 = t_cache[tc]
        vt = t_libs[:, fk] > 100.0
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        av_g = [g for g in raw_g if g in g2i_u]
        ix = [g2i_u[g] for g in av_g]
        sib_ks = [F12_IDX[fn2] for fn2 in FINE12 if FINE_TO_BROAD[fn2] == bpar and fn2 != ft]
        c6p = (
            post_no_nsclc["q90Env"]
            if tc == "LUAD_Ext"
            else (post_no_bl["q90Env"] if tc == "Bladder" else post_full["q90Env"])
        )
        p_b = np.nan_to_num(np.array([float(c6p[bpar].get(g, 0.0)) for g in av_g]), nan=0.0)
        p_s = sib_cache[tc][ft][ix]

        def _ev(w):
            if w.sum() <= 1e-12:
                w = np.ones_like(w)
            w = w / w.sum()
            u_k = (t_umi12[:, ix] * w[None, :]).sum(axis=1)
            fs = float(u_k[fk] / max(u_k.sum(), 1e-12))
            tk = int(np.argmax(u_k))
            fk1 = float(tk == fk)
            bk1 = float(FINE_TO_BROAD[FINE12[tk]] == bpar)
            sh = float(bk1 == 1.0 and fk1 == 0.0)
            ft_c = float((w * t_cpm12[fk, ix]).sum())
            sb_c = float(max((w * t_cpm12[sk, ix]).sum() for sk in sib_ks))
            rs = (ft_c + 0.5) / (sb_c + 0.5)
            rf = safe_spearman(weighted_zscore_sig(t_bulk_log[:, vt], ix, w), t_fracs[vt, fk])
            return fs, fk1, bk1, sh, rs, rf

        r6 = _ev(np.power(p_b, 2.0))
        rh = _ev(np.power(p_b * p_s, 2.0))
        for k, v in zip(["fs6_g2", "fk6_g2", "bk6_g2", "sh6_g2", "rs6_g2", "rf6_g2"], r6):
            new_cols[k].append(v)
        for k, v in zip(["fsh_g2", "fkh_g2", "bkh_g2", "shh_g2", "rsh_g2", "rfh_g2"], rh):
            new_cols[k].append(v)
    for k, v in new_cols.items():
        h12_df[k] = v
    h12_df.to_csv(
        ROOT / "results" / "v4_breadth" / "c3b_hierarchical_fine12_audit.tsv", sep="\t", index=False
    )
    h12_df.to_csv(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S10o_MultiCancer_45Tumors_Hierarchical_Fine12_Audit.tsv",
        sep="\t",
        index=False,
    )

    print("\nWeighting exponent for Fine-12")
    for lbl, sub in [
        ("All 357 (1041 tests)", h12_df),
        ("Grade A+B (409 tests)", h12_df[h12_df["grade"].isin(["Grade_A", "Grade_B"])]),
    ]:
        pb6 = sub[sub["bk6_g2"] == 1.0]
        pbh = sub[sub["bkh_g2"] == 1.0]
        print(f"  {lbl}:")
        print(
            f"    C6(g2): FineShare={100 * sub.fs6_g2.median():.1f}% FineRk1={100 * sub.fk6_g2.mean():.1f}% BroadRk1={100 * sub.bk6_g2.mean():.1f}% SibHijack={100 * pb6.sh6_g2.mean():.1f}% R_sib={sub.rs6_g2.median():.2f}x"
        )
        print(
            f"    H12(g2): FineShare={100 * sub.fsh_g2.median():.1f}% FineRk1={100 * sub.fkh_g2.mean():.1f}% BroadRk1={100 * sub.bkh_g2.mean():.1f}% SibHijack={100 * pbh.shh_g2.mean():.1f}% R_sib={sub.rsh_g2.median():.2f}x"
        )
    print("  Per-sublineage H12(g2) vs C6(g2) FineRk1:")
    for ft, s in h12_df.groupby("fine_type"):
        print(
            f"    {ft:12s}: Raw={100 * s.fk0.mean():4.1f}% C6(g2)={100 * s.fk6_g2.mean():4.1f}% H12(g2)={100 * s.fkh_g2.mean():4.1f}% | R_sib H12(g2)={s.rsh_g2.median():.2f}x"
        )

    # Xenium Prime 5K exact gamma=2
    c2_df = pd.read_table(
        ROOT / "results" / "v4_breadth" / "c2_xenium5k_4cancers_singlecell_audit.tsv"
    )
    x2_cond, x2_lo, x2_r = {}, {}, {}
    for sname, h5_fn, pq_fn, held_c in SLIDES:
        genes, mat_csr, _ = load_xenium_slide(XEN_DIR / h5_fn, XEN_DIR / pq_fn, min_tx=30)
        g2ix = {g: i for i, g in enumerate(genes)}
        broad, _ = classify_xenium_cells(genes, mat_csr)
        # Aggregate total transcripts per gene across each of the 6 compartments + unclassified
        comp_umi = np.zeros((7, len(genes)), dtype=np.float64)
        comp_n = np.zeros(7, dtype=np.float64)
        for k in range(6):
            ci = np.flatnonzero(broad == k)
            comp_n[k] = len(ci)
            if len(ci):
                comp_umi[k] = np.asarray(mat_csr[:, ci].sum(axis=1)).ravel()
        ci_u = np.flatnonzero(broad < 0)
        comp_n[6] = len(ci_u)
        if len(ci_u):
            comp_umi[6] = np.asarray(mat_csr[:, ci_u].sum(axis=1)).ravel()
        comp_lib = np.maximum(comp_umi[:6].sum(axis=1, keepdims=True), 1.0)
        comp_cpm = comp_umi[:6] / comp_lib * 1e6

        pm = post_no_nsclc["q90Env"] if held_c == "NSCLC" else post_full["q90Env"]
        sub_c2 = c2_df[c2_df["slide"] == sname]
        for _, r in sub_c2.iterrows():
            sid, par = r["sig_id"], r["parent"]
            pk = COMP6.index(par)
            raw_g = sig_genes_raw.get(
                sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
            )
            av = [g for g in raw_g if g in g2ix]
            ix = [g2ix[g] for g in av]
            wv = np.power(
                np.nan_to_num(np.array([float(pm[par].get(g, 0.0)) for g in av]), nan=0.0), 2.0
            )
            if wv.sum() <= 1e-12:
                wv = np.ones(len(av))
            wv = wv / wv.sum()
            up = float((wv * comp_umi[pk, ix]).sum())
            uo = float(sum((wv * comp_umi[k, ix]).sum() for k in range(6) if k != pk))
            uu = float((wv * comp_umi[6, ix]).sum())
            x2_cond[(sname, sid)] = 100.0 * up / max(up + uo, 1e-12)
            x2_lo[(sname, sid)] = 100.0 * up / max(up + uo + uu, 1e-12)
            # Single-cell specificity R_prob2
            cp_p = float((wv * comp_cpm[pk, ix]).sum())
            o_umi = sum(comp_umi[k, ix] for k in range(6) if k != pk)
            o_lib = sum(comp_lib[k, 0] for k in range(6) if k != pk)
            cp_o = float((wv * (o_umi / max(o_lib, 1.0) * 1e6)).sum())
            x2_r[(sname, sid)] = (cp_p + 0.5) / (cp_o + 0.5)

    c2_df["Cond_Prob2"] = [x2_cond[(r.slide, r.sig_id)] for r in c2_df.itertuples()]
    c2_df["Lo_Prob2"] = [x2_lo[(r.slide, r.sig_id)] for r in c2_df.itertuples()]
    c2_df["R_Prob2"] = [x2_r[(r.slide, r.sig_id)] for r in c2_df.itertuples()]
    c2_df.to_csv(
        ROOT / "results" / "v4_breadth" / "c2_xenium5k_4cancers_singlecell_audit.tsv",
        sep="\t",
        index=False,
    )
    c2_df.to_csv(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S7d_Xenium5K_4Cancers_SingleCell_Audit.tsv",
        sep="\t",
        index=False,
    )

    print("\nWeighting exponent in Xenium sections")
    for sl, s in c2_df[c2_df["survived_hard"].astype(bool)].groupby("slide"):
        print(
            f"  {sl:18s}: Cond Raw={s.Cond_Raw.median():.1f}% Hard={s.Cond_Hard.median():.1f}% Prob(g2)={s.Cond_Prob2.median():.1f}% Prob(g3)={s.Cond_Prob.median():.1f}% | R g2={s.R_Prob2.median():.1f}x g3={s.R_Prob.median():.1f}x"
        )

    print(f"\n")


if __name__ == "__main__":
    main()
