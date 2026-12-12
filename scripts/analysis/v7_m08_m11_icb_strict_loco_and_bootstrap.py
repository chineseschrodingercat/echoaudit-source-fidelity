"""Estimate trial-level associations and repeat pooling after each cohort omission."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "echoaudit_pkg" / "src"))

from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig
from state_titration_and_residual_baseline import (
    PROLIF_GENES,
    EPI_RNA_GENES,
    zscore_sig_matrix,
    ols_residual,
)
from icb_6cohort_reproducibility import load_all_6_icb_cohorts, auc_and_z, cox_z
from echoaudit.cox import prepare_strata_index, stratified_breslow_cox
from fixed_truth_baselines_spatial_cox import IMV_PATH, IMV_CLIN_PATH

OUT = ROOT / "results" / "v7_audit"
OUT.mkdir(parents=True, exist_ok=True)
V2_DIR = ROOT / "results" / "v2_remediation"
TABS = ROOT / "manuscript" / "tables"


def cox_beta_se_z(scores, time_v, event_v, covs=None):
    m = np.isfinite(scores) & np.isfinite(time_v) & np.isfinite(event_v) & (time_v > 0)
    if covs is not None:
        for c in covs:
            m &= np.isfinite(c)
    if m.sum() < 15 or event_v[m].sum() < 5:
        return np.nan, np.nan, np.nan, int(m.sum()), int(event_v[m].sum())
    x_s = scores[m]
    x_s = (x_s - x_s.mean()) / max(x_s.std(), 1e-8)
    if covs is None:
        X = x_s[:, None]
    else:
        cols = [x_s]
        for c in covs:
            cv = c[m]
            cols.append((cv - cv.mean()) / max(cv.std(), 1e-8))
        X = np.column_stack(cols)
    s_info = prepare_strata_index(
        time_v[m], event_v[m].astype(int), np.zeros(int(m.sum()), dtype=int)
    )
    beta, se, z0 = stratified_breslow_cox(s_info, X)
    # Return logHR (beta), SE, favorable survival Z (-z0), N, events
    return float(beta), float(se), float(-z0), int(m.sum()), int(event_v[m].sum())


def main():
    t0 = time.time()
    print("Patient-level resampling across six trials")

    cohorts = load_all_6_icb_cohorts()
    s6 = pd.read_table(
        TABS / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    cat = pd.read_table(TABS / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    sig2g = cat.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()

    # Build 3 strict leave-one-cancer-out references with explicit assertions
    samples_all = load_46_tumors()
    cat_exp = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values()))
        | set(cat_exp["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)

    loco_refs = {}
    cancer_excl_map = {"Urothelial": "Bladder", "Melanoma": "Melanoma", "NSCLC": "NSCLC"}
    for trial_cancer, excl_sc in cancer_excl_map.items():
        tr_sub = {k: v for k, v in samples_all.items() if k[0] != excl_sc}
        present_cancers = sorted(set(k[0] for k in tr_sub))
        assert excl_sc not in present_cancers, (
            f"LEAKAGE DETECTED: {excl_sc} present in {trial_cancer} training ref!"
        )
        ref_df, post_map, _ = build_training_posterior_table(
            tr_sub, expr_dm, dm_train_ids, gene_cis_rho_train
        )
        loco_refs[trial_cancer] = (ref_df, post_map["q90Env"], len(tr_sub), present_cancers)
        print(
            f"  [M09 ASSERT PASS] Trial cancer={trial_cancer:10s} | Excluded={excl_sc:8s} | Train tumors={len(tr_sub):2d} ({present_cancers})",
            flush=True,
        )

    # Also build full 4-cancer reference solely for before/after comparison logging
    ref_full, post_full, _ = build_training_posterior_table(
        samples_all, expr_dm, dm_train_ids, gene_cis_rho_train
    )

    strict_nonepi = s6[
        (s6["EchoAudit_Grade"] != "EXEMPT_FUNCTIONAL_OR_NONTME")
        & (s6["named_parent"].isin(["T_NK", "myeloid", "B", "stroma", "Neutrophil"]))
    ].copy()

    # Pre-build matrices & covariates per cohort + record exact cohort clinical counts (M08/M11)
    coh_pre = {}
    coh_meta_rows = []
    for cn, d in cohorts.items():
        expr = d["expr"]
        g2i = {g: i for i, g in enumerate(expr.index)}
        mat = expr.to_numpy(dtype=np.float64)
        pi = [g2i[g] for g in PROLIF_GENES if g in g2i]
        ei = [g2i[g] for g in EPI_RNA_GENES if g in g2i]
        prolif = zscore_sig_matrix(mat, pi)
        epi = zscore_sig_matrix(mat, ei)
        resp = d["resp"].to_numpy(dtype=np.float64)
        os_t = d["os_time"].to_numpy(dtype=np.float64)
        os_e = d["os_event"].to_numpy(dtype=np.float64)
        tmb = d["tmb"].to_numpy(dtype=np.float64)
        m_os = np.isfinite(os_t) & np.isfinite(os_e) & (os_t > 0)
        m_resp = np.isfinite(resp)
        coh_pre[cn] = dict(
            cancer=d["cancer"],
            endpoint=("PFS" if cn == "Jung2019_NSCLC" else "OS"),
            g2i=g2i,
            mat=mat,
            prolif=prolif,
            epi=epi,
            resp=resp,
            os_t=os_t,
            os_e=os_e,
            tmb=tmb,
        )
        coh_meta_rows.append(
            dict(
                cohort=cn,
                cancer=d["cancer"],
                excluded_training_cancer=cancer_excl_map[d["cancer"]],
                n_train_tumors=loco_refs[d["cancer"]][2],
                survival_endpoint=("PFS" if cn == "Jung2019_NSCLC" else "OS"),
                n_expr=int(mat.shape[1]),
                n_resp_eval=int(m_resp.sum()),
                n_responders=int(np.nansum(resp == 1.0)),
                n_surv_eval=int(m_os.sum()),
                n_surv_events=int(os_e[m_os].sum()),
                n_tmb_eval=int(np.isfinite(tmb).sum()),
            )
        )
    pd.DataFrame(coh_meta_rows).to_csv(
        OUT / "v7_m08_m09_icb_cohort_manifest.tsv", sep="\t", index=False
    )

    # Score all 442 strict non-epithelial signatures across all 6 cohorts under strict CANCER-HOLDOUT LOCO
    # Also cache T_NK score matrices (164 x N_patients per cohort) for fast paired patient-level bootstrap
    rows = []
    tnk_scores = {cn: {"raw": {}, "prob": {}, "hard": {}} for cn in cohorts}

    for sid, srow in strict_nonepi.iterrows():
        par = str(srow["named_parent"])
        grade = str(srow["EchoAudit_Grade"])
        g_short = (
            "Grade_A"
            if "GRADE_A" in grade
            else (
                "Grade_B"
                if "GRADE_B" in grade
                else ("Grade_D" if "GRADE_D" in grade else "Grade_C")
            )
        )
        raw_g = sig2g.get(sid, [])
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        min_req = min(4, max(2, len(raw_g)))

        # Precompute hard survival across all 3 LOCO folds (consensus surviving set = survives in all 3 cancer folds)
        pur_by_cancer = {}
        for tc, (rdf, _, _, _) in loco_refs.items():
            pg = [
                g
                for g in raw_g
                if g in rdf.index
                and rdf.loc[g, "DepMapTrain_med_log2TPM"] < 1.0
                and rdf.loc[g, "DepMapTrain_q90_log2TPM"] < 3.0
                and rdf.loc[g, f"R_{par}"] >= 2.0
                and rdf.loc[g, f"CPM_{par}"] >= 2.0
                and rdf.loc[g, f"MolShare_{par}"] >= mol_thr
            ]
            pur_by_cancer[tc] = pg
        surv_hard_all_loco = all(len(pur_by_cancer[tc]) >= min_req for tc in loco_refs)

        for cn, cp in coh_pre.items():
            tc = cp["cancer"]
            g2i, mat = cp["g2i"], cp["mat"]
            r_av = [g for g in raw_g if g in g2i]
            if len(r_av) < 2:
                continue
            r_idx = [g2i[g] for g in r_av]
            s_raw = zscore_sig_matrix(mat, r_idx)
            s_res_p = ols_residual(s_raw, cp["prolif"][:, None])

            # strict LOCO Prob (gamma=2)
            ws_loco = loco_refs[tc][1][par]
            wv_loco = np.nan_to_num(
                np.array([float(ws_loco.get(g, 0.0)) for g in r_av], dtype=np.float64), nan=0.0
            )
            s_prob = weighted_zscore_sig(mat, r_idx, np.power(wv_loco, 2.0))

            # Full-4-cancer reference sensitivity
            ws_full = post_full["q90Env"][par]
            wv_full = np.nan_to_num(
                np.array([float(ws_full.get(g, 0.0)) for g in r_av], dtype=np.float64), nan=0.0
            )
            s_prob_full = weighted_zscore_sig(mat, r_idx, np.power(wv_full, 2.0))

            # strict LOCO Hard purify
            pur_g = pur_by_cancer[tc]
            surv_here = len(pur_g) >= min_req
            p_idx = [g2i[g] for g in pur_g if g in g2i] if surv_here else []
            s_hard = zscore_sig_matrix(mat, p_idx) if len(p_idx) >= 2 else None

            if par == "T_NK":
                tnk_scores[cn]["raw"][sid] = s_raw
                tnk_scores[cn]["prob"][sid] = s_prob
                if s_hard is not None:
                    tnk_scores[cn]["hard"][sid] = s_hard

            auc_r, z_r = auc_and_z(s_raw, cp["resp"])
            auc_rp, z_rp = auc_and_z(s_res_p, cp["resp"])
            auc_pr, z_pr = auc_and_z(s_prob, cp["resp"])
            auc_h, z_h = auc_and_z(s_hard, cp["resp"]) if s_hard is not None else (np.nan, np.nan)

            b_r, se_r, os_z_r, n_ev_s, n_ev = cox_beta_se_z(s_raw, cp["os_t"], cp["os_e"])
            b_rp, se_rp, os_z_rp, _, _ = cox_beta_se_z(
                s_raw, cp["os_t"], cp["os_e"], covs=[cp["prolif"]]
            )
            _, _, os_z_res_pre, _, _ = cox_beta_se_z(s_res_p, cp["os_t"], cp["os_e"])
            b_pr, se_pr, os_z_pr, _, _ = cox_beta_se_z(s_prob, cp["os_t"], cp["os_e"])
            _, _, os_z_pr_full, _, _ = cox_beta_se_z(s_prob_full, cp["os_t"], cp["os_e"])
            if s_hard is not None:
                b_h, se_h, os_z_h, _, _ = cox_beta_se_z(s_hard, cp["os_t"], cp["os_e"])
            else:
                b_h, se_h, os_z_h = np.nan, np.nan, np.nan

            rows.append(
                dict(
                    sig_id=sid,
                    parent=par,
                    grade_full=grade,
                    grade=g_short,
                    survived_hard=surv_hard_all_loco,
                    survived_hard_fold=surv_here,
                    cohort=cn,
                    cancer=tc,
                    endpoint=cp["endpoint"],
                    excluded_training_cancer=cancer_excl_map[tc],
                    auc_raw=auc_r,
                    z_raw=z_r,
                    auc_prolifAdj=auc_rp,
                    z_prolifAdj=z_rp,
                    auc_hard=auc_h,
                    z_hard=z_h,
                    auc_prob=auc_pr,
                    z_prob=z_pr,
                    osBeta_raw=b_r,
                    osSE_raw=se_r,
                    osZ_raw=os_z_r,
                    osBeta_prolifCoxAdj=b_rp,
                    osSE_prolifCoxAdj=se_rp,
                    osZ_prolifAdj=os_z_rp,
                    osZ_prolifPreResid=os_z_res_pre,
                    osBeta_hard=b_h,
                    osSE_hard=se_h,
                    osZ_hard=os_z_h,
                    osBeta_prob=b_pr,
                    osSE_prob=se_pr,
                    osZ_prob=os_z_pr,
                    osZ_prob_fullRef4=os_z_pr_full,
                    rho_prolif_raw=float(spearmanr(s_raw, cp["prolif"]).statistic),
                )
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "v7_m09_icb_6cohorts_strict_loco_long.tsv", sep="\t", index=False)
    # Also update canonical v2_remediation file so S9g and Fig 4d pick up strict LOCO automatically
    df.to_csv(V2_DIR / "v18_icb_6cohorts_442sigs_long.tsv", sep="\t", index=False)

    # Full Leave-One-Cohort-Out & 5-OS-only vs 6-Trial-Combined Sensitivity under strict LOCO
    tnk = df[df["parent"] == "T_NK"]
    piv_r = tnk.pivot(index="sig_id", columns="cohort", values="osZ_raw")
    piv_p = tnk.pivot(index="sig_id", columns="cohort", values="osZ_prob")
    piv_pf = tnk.pivot(index="sig_id", columns="cohort", values="osZ_prob_fullRef4")
    piv_rc = tnk.pivot(index="sig_id", columns="cohort", values="osZ_prolifAdj")
    piv_rp = tnk.pivot(index="sig_id", columns="cohort", values="osZ_prolifPreResid")

    def pooled(p):
        return p.sum(axis=1) / np.sqrt(p.shape[1])

    loco_sens = []
    for label, drop in [
        ("All_6_Trials (5 OS + 1 PFS)", []),
        ("OS_Only_5_Trials (omit Jung PFS)", ["Jung2019_NSCLC"]),
        ("Omit_IMvigor210", ["IMvigor210_Urothelial"]),
        ("Omit_Rose", ["Rose2021_Urothelial"]),
        ("Omit_Liu", ["Liu2019_Melanoma"]),
        ("Omit_Riaz", ["Riaz2017_Melanoma"]),
        ("Omit_Hugo", ["Hugo2016_Melanoma"]),
        ("Omit_Both_Urothelial", ["IMvigor210_Urothelial", "Rose2021_Urothelial"]),
        ("Omit_All_3_Melanoma", ["Hugo2016_Melanoma", "Liu2019_Melanoma", "Riaz2017_Melanoma"]),
    ]:
        keep = [c for c in piv_r.columns if c not in drop]
        hr = int((pooled(piv_r[keep]) >= 1.96).sum())
        hp = int((pooled(piv_p[keep]) >= 1.96).sum())
        hpf = int((pooled(piv_pf[keep]) >= 1.96).sum())
        hrc = int((pooled(piv_rc[keep]) >= 1.96).sum())
        hrp = int((pooled(piv_rp[keep]) >= 1.96).sum())
        loco_sens.append(
            dict(
                subset=label,
                k_cohorts=len(keep),
                Raw_hits=hr,
                ProlifCoxAdj_hits=hrc,
                ProlifPreResid_hits=hrp,
                Prob_StrictLOCO_hits=hp,
                Prob_FullRef4_hits=hpf,
                Diff_LOCO_minus_Raw_pp=round(100.0 * (hp - hr) / len(piv_r), 2),
            )
        )
    df_ls = pd.DataFrame(loco_sens)
    df_ls.to_csv(OUT / "v7_m08_icb_strict_loco_sensitivity.tsv", sep="\t", index=False)
    print("\nT and NK survival estimates in held-out cancers")
    print(df_ls.to_string(index=False))

    # Surviving T/NK (consensus across all 3 LOCO folds)
    surv_tnk = tnk[tnk["survived_hard"]]
    n_surv_tnk = surv_tnk["sig_id"].nunique()
    print(f"\nSurviving T/NK across all 3 LOCO folds: n={n_surv_tnk}")
    for col in ["osZ_raw", "osZ_prolifAdj", "osZ_prolifPreResid", "osZ_hard", "osZ_prob"]:
        p6 = surv_tnk.pivot(index="sig_id", columns="cohort", values=col)
        p5 = p6.drop(columns=["Jung2019_NSCLC"])
        print(
            f"  {col:20s}: 6-trial={(pooled(p6) >= 1.96).sum():2d}/{len(p6)} ({100 * (pooled(p6) >= 1.96).mean():4.1f}%) | "
            f"5-OS-only={(pooled(p5) >= 1.96).sum():2d}/{len(p5)} ({100 * (pooled(p5) >= 1.96).mean():4.1f}%)"
        )

    # Per-cohort T/NK medians under strict LOCO
    print("\nPer-cohort T/NK osZ medians (STRICT LOCO):")
    for cn, g in tnk.groupby("cohort"):
        print(
            f"  {cn:22s}: Raw={g.osZ_raw.median():+.3f} | Prob_LOCO={g.osZ_prob.median():+.3f} (%>0: {100 * (g.osZ_prob > 0).mean():4.1f}%) | Prob_Full4={g.osZ_prob_fullRef4.median():+.3f}"
        )

    # Rebuild IMvigor210 -> 5 External Replication table cleanly
    coh_names = sorted(cohorts.keys())
    ext_cohs = [c for c in coh_names if c != "IMvigor210_Urothelial"]
    piv_zr = df.pivot(index="sig_id", columns="cohort", values="z_raw")
    piv_zp = df.pivot(index="sig_id", columns="cohort", values="z_prolifAdj")
    piv_osr = df.pivot(index="sig_id", columns="cohort", values="osZ_raw")
    piv_osp = df.pivot(index="sig_id", columns="cohort", values="osZ_prolifAdj")
    gmap = df.drop_duplicates("sig_id").set_index("sig_id")["grade"]
    imv_sub = df[df["cohort"] == "IMvigor210_Urothelial"].set_index("sig_id")
    rep_df = pd.DataFrame(
        {
            "grade": gmap,
            "parent": df.drop_duplicates("sig_id").set_index("sig_id")["parent"],
            "IMv_AUC": imv_sub["auc_raw"],
            "IMv_Z": imv_sub["z_raw"],
            "IMv_OSZ": imv_sub["osZ_raw"],
            "Ext5_MeanAUC": df[df["cohort"].isin(ext_cohs)].groupby("sig_id")["auc_raw"].mean(),
            "Ext5_MetaZ_Resp": piv_zr[ext_cohs].apply(
                lambda r: np.nansum(r) / np.sqrt(max(r.notna().sum(), 1)), axis=1
            ),
            "Ext5_MetaZ_Resp_ProlifAdj": piv_zp[ext_cohs].apply(
                lambda r: np.nansum(r) / np.sqrt(max(r.notna().sum(), 1)), axis=1
            ),
            "Ext5_MetaZ_OS": piv_osr[ext_cohs].apply(
                lambda r: np.nansum(r) / np.sqrt(max(r.notna().sum(), 1)), axis=1
            ),
            "Ext5_MetaZ_OS_ProlifAdj": piv_osp[ext_cohs].apply(
                lambda r: np.nansum(r) / np.sqrt(max(r.notna().sum(), 1)), axis=1
            ),
            "Ext5_PctPos": piv_zr[ext_cohs].apply(lambda r: (r > 0).mean(), axis=1),
        }
    )
    rep_df.to_csv(V2_DIR / "v18_imv_to_5external_replication.tsv", sep="\t")
    top20 = rep_df.nlargest(20, "IMv_AUC")
    print("\nReplication outside IMvigor210")
    print(
        top20.groupby("grade")
        .agg(
            n=("IMv_AUC", "size"),
            unadj_Resp_hits=("Ext5_MetaZ_Resp", lambda x: int((x >= 1.96).sum())),
            prolifAdj_Resp_hits=("Ext5_MetaZ_Resp_ProlifAdj", lambda x: int((x >= 1.96).sum())),
        )
        .to_string()
    )

    # M11A: IMvigor210 Complete-Case n=272 Unadjusted vs TMB-Adjusted OS on Top-20 Signatures
    cp_imv = coh_pre["IMvigor210_Urothelial"]
    m_tmb = (
        np.isfinite(cp_imv["tmb"])
        & np.isfinite(cp_imv["os_t"])
        & np.isfinite(cp_imv["os_e"])
        & (cp_imv["os_t"] > 0)
    )
    imv_cc_rows = []
    for sid in top20.index:
        raw_g = sig2g.get(sid, [])
        r_idx = [cp_imv["g2i"][g] for g in raw_g if g in cp_imv["g2i"]]
        s_all = zscore_sig_matrix(cp_imv["mat"], r_idx)
        _, _, z_348, n348, e348 = cox_beta_se_z(s_all, cp_imv["os_t"], cp_imv["os_e"])
        # Unadjusted OS on the exact SAME n=272 TMB-complete patients
        _, _, z_272_unadj, n272, e272 = cox_beta_se_z(
            s_all[m_tmb], cp_imv["os_t"][m_tmb], cp_imv["os_e"][m_tmb]
        )
        _, _, z_272_tmb, _, _ = cox_beta_se_z(
            s_all[m_tmb], cp_imv["os_t"][m_tmb], cp_imv["os_e"][m_tmb], covs=[cp_imv["tmb"][m_tmb]]
        )
        imv_cc_rows.append(
            dict(
                sig_id=sid,
                grade=top20.loc[sid, "grade"],
                IMv_AUC=round(float(top20.loc[sid, "IMv_AUC"]), 3),
                N_all=n348,
                Events_all=e348,
                OS_Z_n348_unadj=round(z_348, 3),
                N_cc=n272,
                Events_cc=e272,
                OS_Z_n272_unadj=round(z_272_unadj, 3),
                OS_Z_n272_TMBadj=round(z_272_tmb, 3),
                delta_sample_drop=round(z_272_unadj - z_348, 3),
                delta_tmb_adj=round(z_272_tmb - z_272_unadj, 3),
            )
        )
    df_imv_cc = pd.DataFrame(imv_cc_rows)
    df_imv_cc.to_csv(OUT / "v7_m11_imvigor210_top20_completecase_n272.tsv", sep="\t", index=False)
    print("\nIMvigor210 complete cases for survival")
    print(df_imv_cc.to_string(index=False))

    # M11B: PAIRED PATIENT-LEVEL BOOTSTRAP (B=1,000, seed=42)
    print("\nPaired bootstrap of patients", flush=True)
    rng = np.random.default_rng(42)
    B = 1000
    boot_rows = []

    # (1) 6-Trial & 5-OS-Only ICB T/NK survival (n=164) — fast vectorized patient resampling per cohort
    # Use fast Cox per bootstrap? 1000 * 6 * 164 * 2 = ~2M Cox fits is slow; use B=500 with vectorized score-test OR
    # exact Breslow Cox for B=200 (check timing!). Actually let's time 1 replicate of 164 sigs x 6 cohorts first
    tnk_sids = sorted(piv_r.index.tolist())
    t_b0 = time.time()
    # Pre-stack (164 x N_valid) matrices per cohort for OS-valid patients
    coh_boot_data = {}
    for cn in coh_names:
        cp = coh_pre[cn]
        m_os = np.isfinite(cp["os_t"]) & np.isfinite(cp["os_e"]) & (cp["os_t"] > 0)
        R_mat = np.vstack([tnk_scores[cn]["raw"][s][m_os] for s in tnk_sids])  # (164, N)
        P_mat = np.vstack([tnk_scores[cn]["prob"][s][m_os] for s in tnk_sids])  # (164, N)
        coh_boot_data[cn] = (R_mat, P_mat, cp["os_t"][m_os], cp["os_e"][m_os].astype(int))

    # Vectorized exact Breslow score-test / Wald approximation check? No, let's check exact Cox speed for 1 replicate
    def _fast_univar_cox_z_batch(X_mat, t_v, e_v):
        """Exact Breslow univariate Cox Wald Z for all K signatures simultaneously (Newton-Raphson, 4 steps)."""
        order = np.argsort(t_v, kind="mergesort")
        t_s = t_v[order]
        e_s = e_v[order]
        # Standardize each signature across the resampled patients
        X = X_mat[:, order]
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        sd[sd < 1e-8] = 1.0
        X = (X - mu) / sd  # (K, N)
        # Identify tie blocks (Breslow: all events at same t share risk set starting at first index of that t)
        uniq_t, first_idx = np.unique(t_s, return_index=True)
        # Map each sample to its tie-group start index
        # Faster: reverse cumsum at every index, then gather at first_idx for each unique time
        d_by_t = np.add.reduceat(e_s, first_idx)
        ev_mask = d_by_t > 0
        ev_starts = first_idx[ev_mask]
        d_ev = d_by_t[ev_mask]  # (E,)
        # Sum of X over events at each unique event time
        Xe = X * e_s[None, :]
        sum_X_ev = np.add.reduceat(Xe, first_idx, axis=1)[:, ev_mask]  # (K, E)

        beta = np.zeros(X.shape[0], dtype=np.float64)
        for _ in range(6):
            eb = np.exp(np.clip(beta[:, None] * X, -20.0, 20.0))
            ebX = eb * X
            ebX2 = ebX * X
            # Reverse cumulative sums
            S0_all = np.cumsum(eb[:, ::-1], axis=1)[:, ::-1]
            S1_all = np.cumsum(ebX[:, ::-1], axis=1)[:, ::-1]
            S2_all = np.cumsum(ebX2[:, ::-1], axis=1)[:, ::-1]
            S0 = S0_all[:, ev_starts]
            S1 = S1_all[:, ev_starts]
            S2 = S2_all[:, ev_starts]
            mean_x = S1 / np.maximum(S0, 1e-12)
            var_x = np.maximum(S2 / np.maximum(S0, 1e-12) - mean_x * mean_x, 0.0)
            grad = np.sum(sum_X_ev - d_ev[None, :] * mean_x, axis=1)
            info = np.sum(d_ev[None, :] * var_x, axis=1)
            step = grad / np.maximum(info, 1e-12)
            beta = np.clip(beta + step, -5.0, 5.0)
            if np.max(np.abs(step)) < 1e-6:
                break
        se = 1.0 / np.sqrt(np.maximum(info, 1e-12))
        # Favorable survival Z = -beta / se
        return -beta / se

    # Sanity-verify our vectorized batch Breslow Cox matches stratified_breslow_cox to <1e-5
    R0, P0, t0_v, e0_v = coh_boot_data["IMvigor210_Urothelial"]
    z_vec_check = _fast_univar_cox_z_batch(R0, t0_v, e0_v)
    z_ref_check = piv_r.loc[tnk_sids, "IMvigor210_Urothelial"].to_numpy()
    max_err = float(np.max(np.abs(z_vec_check - z_ref_check)))
    assert max_err < 1e-4, f"Batch Cox mismatch: {max_err}"
    print(f"  Batch Breslow Cox verified vs echoaudit.cox (max |err| = {max_err:.2e})", flush=True)

    # Run B=1,000 paired patient-level bootstrap replicates across all 6 cohorts
    diffs_6 = np.empty(B, dtype=np.float64)
    diffs_5os = np.empty(B, dtype=np.float64)
    hits_r6 = np.empty(B, dtype=np.float64)
    hits_p6 = np.empty(B, dtype=np.float64)
    hits_r5 = np.empty(B, dtype=np.float64)
    hits_p5 = np.empty(B, dtype=np.float64)
    os5_idx = [i for i, cn in enumerate(coh_names) if cn != "Jung2019_NSCLC"]

    for b in range(B):
        Zr = np.empty((len(tnk_sids), len(coh_names)), dtype=np.float64)
        Zp = np.empty((len(tnk_sids), len(coh_names)), dtype=np.float64)
        for ci, cn in enumerate(coh_names):
            Rm, Pm, tv, ev = coh_boot_data[cn]
            N = len(tv)
            idx = rng.integers(0, N, size=N)
            # Ensure >=3 events in resampled cohort
            while ev[idx].sum() < 3:
                idx = rng.integers(0, N, size=N)
            Zr[:, ci] = _fast_univar_cox_z_batch(Rm[:, idx], tv[idx], ev[idx])
            Zp[:, ci] = _fast_univar_cox_z_batch(Pm[:, idx], tv[idx], ev[idx])
        mz_r6 = Zr.sum(axis=1) / np.sqrt(6.0)
        mz_p6 = Zp.sum(axis=1) / np.sqrt(6.0)
        mz_r5 = Zr[:, os5_idx].sum(axis=1) / np.sqrt(5.0)
        mz_p5 = Zp[:, os5_idx].sum(axis=1) / np.sqrt(5.0)
        hits_r6[b] = 100.0 * (mz_r6 >= 1.96).mean()
        hits_p6[b] = 100.0 * (mz_p6 >= 1.96).mean()
        diffs_6[b] = hits_p6[b] - hits_r6[b]
        hits_r5[b] = 100.0 * (mz_r5 >= 1.96).mean()
        hits_p5[b] = 100.0 * (mz_p5 >= 1.96).mean()
        diffs_5os[b] = hits_p5[b] - hits_r5[b]

    pt_d6 = float(
        df_ls.loc[df_ls["subset"].str.startswith("All_6"), "Diff_LOCO_minus_Raw_pp"].iloc[0]
    )
    pt_d5 = float(
        df_ls.loc[df_ls["subset"].str.startswith("OS_Only"), "Diff_LOCO_minus_Raw_pp"].iloc[0]
    )
    for name, pt, arr in [
        ("ICB_6Trial_TNK164_Prob_minus_Raw_pp", pt_d6, diffs_6),
        ("ICB_5OSOnly_TNK164_Prob_minus_Raw_pp", pt_d5, diffs_5os),
    ]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p2 = min(1.0, 2.0 * min((np.sum(arr <= 0) + 1) / (B + 1), (np.sum(arr >= 0) + 1) / (B + 1)))
        boot_rows.append(
            dict(
                contrast=name,
                resample_unit="Patients_Paired (within-cohort)",
                B=B,
                point_est=round(pt, 3),
                CI95_lo=round(float(lo), 3),
                CI95_hi=round(float(hi), 3),
                boot_SE=round(float(np.std(arr, ddof=1)), 3),
                P_two_sided=round(float(p2), 4),
            )
        )

    # (2) Patient-level bootstrap on Wu 2021 Breast 24 Real Matched Bulk (n=24 patients, B=1,000)
    npz = np.load(ROOT / "temp" / "data" / "scrna_unseen" / "unseen54_cache.npz", allow_pickle=True)
    keys6 = [tuple(str(k).split("|", 1)) for k in npz["keys6"]]
    mat6 = npz["mat6"].astype(np.float64)
    b_idx = [i for i, k in enumerate(keys6) if k[0] == "Breast"]
    b_pats_sc = [keys6[i][1] for i in b_idx]
    b_libs = mat6[b_idx].sum(axis=2)
    b_fracs = b_libs / np.maximum(b_libs.sum(axis=1, keepdims=True), 1.0)
    b_bulk_df = pd.read_table(
        ROOT / "temp" / "data" / "scrna_unseen" / "GSE176078_BRCA_bulk_clean.tsv.gz", index_col=0
    )
    b_common = [p for p in b_pats_sc if p in b_bulk_df.columns]
    b_sc_pos = [b_pats_sc.index(p) for p in b_common]
    b_sub = b_bulk_df[b_common]
    b_log = np.log2(b_sub.div(b_sub.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)
    bg2i = {g: i for i, g in enumerate(b_log.index)}
    b_mat = b_log.to_numpy(dtype=np.float64)
    gt_f_mat = b_fracs[b_sc_pos]  # (24, 6)
    L6_IDX = {"Neutrophil": 0, "myeloid": 1, "epithelial": 2, "T_NK": 3, "B": 4, "stroma": 5}

    s10n = pd.read_table(
        TABS / "Supplementary_Table_S10n_Wu2021_Breast24_RealMatchedBulk_Audit.tsv"
    )
    wu_sids = s10n["sig_id"].tolist()
    wu_raw_mat = np.zeros((len(wu_sids), len(b_common)), dtype=np.float64)
    wu_p2_mat = np.zeros((len(wu_sids), len(b_common)), dtype=np.float64)
    wu_pk = np.zeros(len(wu_sids), dtype=int)
    wu_grd = s10n["grade"].to_numpy()
    for si, (_, r) in enumerate(s10n.iterrows()):
        sid, par = r["sig_id"], r["parent"]
        wu_pk[si] = L6_IDX[par]
        raw_g = sig2g.get(sid, [])
        av = [g for g in raw_g if g in bg2i]
        ix = [bg2i[g] for g in av]
        wu_raw_mat[si] = zscore_sig_matrix(b_mat, ix)
        wv = np.nan_to_num(
            np.array([float(post_full["q90Env"][par].get(g, 0.0)) for g in av]), nan=0.0
        )
        wu_p2_mat[si] = weighted_zscore_sig(b_mat, ix, np.power(wv, 2.0))

    # Vectorized Spearman helper for bootstrap (ranks along axis=1)
    from scipy.stats import rankdata

    def _batch_spearman(S_mat, F_mat, pk_arr):
        # S_mat: (K, N), F_mat: (N, 6) -> (K,)
        rS = np.apply_along_axis(rankdata, 1, S_mat)
        rF = np.apply_along_axis(rankdata, 0, F_mat)  # (N, 6)
        rFt = rF[:, pk_arr].T  # (K, N)
        rS -= rS.mean(axis=1, keepdims=True)
        rFt -= rFt.mean(axis=1, keepdims=True)
        num = (rS * rFt).sum(axis=1)
        den = np.sqrt((rS * rS).sum(axis=1) * (rFt * rFt).sum(axis=1))
        return np.where(den > 1e-12, num / den, np.nan)

    rho_raw_0 = _batch_spearman(wu_raw_mat, gt_f_mat, wu_pk)
    rho_p2_0 = _batch_spearman(wu_p2_mat, gt_f_mat, wu_pk)
    is_A = wu_grd == "Grade_A"
    is_D = wu_grd == "Grade_D"
    wu_ad_pt = float(np.nanmedian(rho_raw_0[is_A]) - np.nanmedian(rho_raw_0[is_D]))
    wu_pr_pt = float(np.nanmedian(rho_p2_0) - np.nanmedian(rho_raw_0))
    wu_ad_b, wu_pr_b = np.empty(B), np.empty(B)
    for b in range(B):
        idx = rng.integers(0, len(b_common), size=len(b_common))
        rr = _batch_spearman(wu_raw_mat[:, idx], gt_f_mat[idx], wu_pk)
        rp = _batch_spearman(wu_p2_mat[:, idx], gt_f_mat[idx], wu_pk)
        wu_ad_b[b] = np.nanmedian(rr[is_A]) - np.nanmedian(rr[is_D])
        wu_pr_b[b] = np.nanmedian(rp) - np.nanmedian(rr)
    for name, pt, arr in [
        ("Wu24_RealBulk_GradeA_minus_GradeD", wu_ad_pt, wu_ad_b),
        ("Wu24_RealBulk_All390_Prob2_minus_Raw", wu_pr_pt, wu_pr_b),
    ]:
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        p2 = min(1.0, 2.0 * min((np.sum(arr <= 0) + 1) / (B + 1), (np.sum(arr >= 0) + 1) / (B + 1)))
        boot_rows.append(
            dict(
                contrast=name,
                resample_unit="Patients_Paired (n=24 Wu2021)",
                B=B,
                point_est=round(pt, 4),
                CI95_lo=round(float(lo), 4),
                CI95_hi=round(float(hi), 4),
                boot_SE=round(float(np.nanstd(arr, ddof=1)), 4),
                P_two_sided=round(float(p2), 4),
            )
        )

    # (3) Patient-level bootstrap on IMvigor210 Pathologist CD8 IHC (n=150 inflamed vs desert, B=1,000)
    clin_imv = pd.read_table(IMV_CLIN_PATH).set_index("sample")
    imv_expr = cohorts["IMvigor210_Urothelial"]["expr"]
    ihc_col = [c for c in clin_imv.columns if "immune" in c.lower() and "pheno" in c.lower()][0]
    common_i = [s for s in imv_expr.columns if s in clin_imv.index]
    ph = clin_imv.loc[common_i, ihc_col].astype(str).str.lower()
    ivd_mask = ph.isin(["inflamed", "desert"]).to_numpy()
    y_ivd = (ph[ivd_mask] == "inflamed").to_numpy(dtype=int)
    imv_ivd_mat = imv_expr[common_i].to_numpy(dtype=np.float64)[:, ivd_mask]
    imv_g2i = {g: i for i, g in enumerate(imv_expr.index)}

    s10k = pd.read_table(
        TABS / "Supplementary_Table_S10k_ZeroThreshold_PosteriorWeighting_IMvigor210_CD8.tsv"
    )
    cd8_sids = s10k["sig_id"].tolist()
    cd8_dom = s10k["was_dom"].to_numpy(dtype=bool)
    ws_nb = loco_refs["Urothelial"][1]["T_NK"]
    cd8_r = np.zeros((len(cd8_sids), len(y_ivd)))
    cd8_p = np.zeros((len(cd8_sids), len(y_ivd)))
    for si, sid in enumerate(cd8_sids):
        raw_g = sig2g.get(sid, [])
        av = [g for g in raw_g if g in imv_g2i]
        ix = [imv_g2i[g] for g in av]
        cd8_r[si] = zscore_sig_matrix(imv_ivd_mat, ix)
        wv = np.nan_to_num(np.array([float(ws_nb.get(g, 0.0)) for g in av]), nan=0.0)
        cd8_p[si] = weighted_zscore_sig(imv_ivd_mat, ix, np.power(wv, 2.0))

    def _batch_auc(S_mat, y):
        # Exact AUROC via Mann-Whitney ranks: (sum(ranks[y==1]) - n1*(n1+1)/2) / (n1*n0)
        n1 = int(y.sum())
        n0 = len(y) - n1
        r = np.apply_along_axis(rankdata, 1, S_mat)
        return (r[:, y == 1].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)

    a_r0 = _batch_auc(cd8_r, y_ivd)
    a_p0 = _batch_auc(cd8_p, y_ivd)
    pt_cd8_all = float(np.median(a_p0) - np.median(a_r0))
    pt_cd8_dom = float(np.median(a_p0[cd8_dom]) - np.median(a_r0[cd8_dom]))
    b_all, b_dom = np.empty(B), np.empty(B)
    for b in range(B):
        idx = rng.integers(0, len(y_ivd), size=len(y_ivd))
        while y_ivd[idx].sum() < 5 or (1 - y_ivd[idx]).sum() < 5:
            idx = rng.integers(0, len(y_ivd), size=len(y_ivd))
        ar = _batch_auc(cd8_r[:, idx], y_ivd[idx])
        ap = _batch_auc(cd8_p[:, idx], y_ivd[idx])
        b_all[b] = np.median(ap) - np.median(ar)
        b_dom[b] = np.median(ap[cd8_dom]) - np.median(ar[cd8_dom])
    for name, pt, arr in [
        ("IMvigor210_CD8IHC_All40_Prob2_minus_Raw", pt_cd8_all, b_all),
        ("IMvigor210_CD8IHC_Dom17_Prob2_minus_Raw", pt_cd8_dom, b_dom),
    ]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p2 = min(1.0, 2.0 * min((np.sum(arr <= 0) + 1) / (B + 1), (np.sum(arr >= 0) + 1) / (B + 1)))
        boot_rows.append(
            dict(
                contrast=name,
                resample_unit="Patients_Paired (n=150 IvD IMvigor210)",
                B=B,
                point_est=round(pt, 4),
                CI95_lo=round(float(lo), 4),
                CI95_hi=round(float(hi), 4),
                boot_SE=round(float(np.std(arr, ddof=1)), 4),
                P_two_sided=round(float(p2), 4),
            )
        )

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(OUT / "v7_m11_patient_level_paired_bootstrap.tsv", sep="\t", index=False)
    print(df_boot.to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
