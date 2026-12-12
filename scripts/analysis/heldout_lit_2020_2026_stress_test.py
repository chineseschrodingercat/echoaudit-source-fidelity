"""Rebuild S12b–h from the 140 entries extracted by heldout_lit_2020_2026_extract.

The primary analysis uses all 46 tumors. The alternative omits melanoma for
neutrophil targets and uses the restricted expression denominators in S12l.
Inputs and output paths are relative to ECHOAUDIT_ROOT.
"""

import argparse
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

OUT_DATA = ROOT / "temp" / "v6_sandbox" / "data"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "echoaudit_pkg" / "src"))

from echoaudit.auditor import grade_signature_table
from echoaudit.echopurge import echopurge_signature_catalog
from echoaudit.probabilistic import compute_mass_action_posterior

# Read-only reuse of mainline data loaders
from echoaudit_benchmark import LINEAGES, load_46_tumors, shapley_shares_fast
from echopurge_loco_ablation import load_depmap_split
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig
from state_titration_and_residual_baseline import (
    EPI_RNA_GENES,
    PROLIF_GENES,
    ols_residual,
    zscore_sig_matrix,
)
from fixed_truth_baselines_spatial_cox import partial_spearman
from cptac_7cohorts_proteomics import (
    COHORT_SPECS,
    PROT_ANCHORS,
    compute_prot_anchor,
    load_cptac_cohort,
)
from unseen54_zeroshot_and_realbulk import LIN6, L6_IDX, CACHE_PATH, SC_DIR
from xenium5k_4cancers_spatial import (
    COMP6,
    SLIDES,
    XEN_DIR,
    classify_xenium_cells,
    load_xenium_slide,
)
from icb_6cohort_reproducibility import auc_and_z, cox_z, load_all_6_icb_cohorts
from gavish_mp41_mechanistic_decomp import (
    cv_r2_score,
    load_depmap_carcinoma_899,
    load_gavish_41_mps,
    zscore_sig_vec,
)


def safe_spearman(x, y, min_n=6):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def main(catalog_reference=True):
    """Use S6 biopsy and expression-denominator rules only when explicitly requested."""
    folder = "external_catalog_reference" if catalog_reference else "external_restricted_reference"
    output = ROOT / "results" / folder
    output.mkdir(parents=True, exist_ok=True)
    print(f"External signature results: {output}")
    t0 = time.time()

    prov = pd.read_table(OUT_DATA / "heldout_lit_provenance.tsv").set_index("sig_id")
    gdf = pd.read_table(OUT_DATA / "heldout_lit_genes.tsv")
    sig2g = (
        gdf.groupby("sig_id")["gene"].apply(lambda s: list(dict.fromkeys(s.astype(str)))).to_dict()
    )
    all_lit_genes = sorted(set(gdf["gene"].astype(str)))
    print(
        f"Loaded frozen provenance catalog: {len(prov)} signatures ({int(prov.strict_cell_type.sum())} strict, {len(all_lit_genes)} unique genes).",
        flush=True,
    )

    # Frozen Training Reference (46 Discovery Tumors + 446 Train DepMap + 856 Train DNA-CN)

    samples_46 = load_46_tumors()
    npz_u = np.load(CACHE_PATH, allow_pickle=True)
    u_genes = [str(g) for g in npz_u["genes"]]
    keys6 = [tuple(str(k).split("|", 1)) for k in npz_u["keys6"]]
    mat6 = npz_u["mat6"].astype(np.float64)
    g2i_u = {g: i for i, g in enumerate(u_genes)}

    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_46.values()))
        | set(u_genes)
        | set(all_lit_genes)
    )
    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(
        all_genes, seed=42
    )

    # Build full 4-cancer training reference & holdout references (NSCLC-held-out, CRC-held-out, Bladder-held-out)
    refs = {}
    for tag, excl in [
        ("Full4", None),
        ("NoNSCLC", "NSCLC"),
        ("NoCRC", "CRC"),
        ("NoBladder", "Bladder"),
        ("NoMel", "Melanoma"),
    ]:
        tr_s = {k: v for k, v in samples_46.items() if (excl is None or k[0] != excl)}
        ref_df, _, f_mean = build_training_posterior_table(
            tr_s, expr_dm, dm_train_ids, gene_cis_rho_train
        )
        # Call frozen echoaudit v1.3.0 compute_mass_action_posterior directly
        w_pkg = {
            ln: compute_mass_action_posterior(ref_df, ln, compartment_fractions=f_mean)
            for ln in LIN6
        }
        refs[tag] = (ref_df, w_pkg, f_mean)
    ref_full, w_full, _ = refs["Full4"]

    # Training DepMap 446 expression & 856 cis DNA-CN for held-out deterministic grading
    dm_tr_mat = expr_dm[dm_train_ids]
    dm_te_mat = expr_dm[dm_test_ids]

    # Exact 128-Coalition Shapley Attribution on 46 Discovery Tumors -> frozen echoaudit.grade_signature_table

    print("\nEstimating signature sources and assigning grades", flush=True)
    metric_rows = []
    denominators = []
    for sid, prow in prov.iterrows():
        par = str(prow["named_parent"])
        is_st = bool(prow["strict_cell_type"])
        raw_g = sig2g.get(sid, [])
        raw_set = set(raw_g)

        shaps, par_rs, par_fs, par_mols = [], [], [], []
        for (coh, pat), (gi_s, mat, lsum) in samples_46.items():
            # Reproduce the external catalog. S6 used all evaluable tumor types.
            if not catalog_reference and par == "Neutrophil" and coh == "Melanoma":
                continue
            pos = gi_s.get_indexer(raw_g)
            ix = pos[pos >= 0]
            if catalog_reference and len(ix) < 2:
                repaired = [g if g in gi_s else g.replace(".", "-") for g in raw_g]
                mapped = gi_s.get_indexer(repaired)
                ix = np.unique(mapped[mapped >= 0])
            if len(ix) < 2:
                continue
            sh = shapley_shares_fast(mat, ix)
            if not np.all(np.isfinite(sh)):
                continue
            shaps.append(sh)
            if par in LINEAGES:
                pk = LINEAGES.index(par)
                if catalog_reference:
                    # Match S6: include other and keep zero-parent biopsies for f and share.
                    total = lsum.sum()
                    signal = mat[:, ix].sum(axis=1)
                    par_fs.append(lsum[pk] / total)
                    par_mols.append(signal[pk] / signal.sum())
                    remaining = signal.sum() - signal[pk]
                    if lsum[pk] > 0 and remaining > 0 and total > lsum[pk]:
                        par_rs.append((signal[pk] / lsum[pk]) / (remaining / (total - lsum[pk])))
                    continue
                libs = mat[:6].sum(axis=1)
                tot_l = max(libs.sum(), 1.0)
                if libs[pk] > 0:
                    f_p = libs[pk] / tot_l
                    sig_p_umi = mat[pk, ix].sum()
                    sig_o_umi = mat[:6, ix].sum() - sig_p_umi
                    o_lib = max(tot_l - libs[pk], 1.0)
                    cpm_p = sig_p_umi / libs[pk] * 1e6
                    cpm_o = sig_o_umi / o_lib * 1e6
                    par_rs.append((cpm_p + 0.5) / (cpm_o + 0.5))
                    par_fs.append(f_p)
                    par_mols.append(sig_p_umi / max(sig_p_umi + sig_o_umi, 1e-12))

        denominators.append((sid, len(shaps), len(par_fs), len(par_rs)))
        if shaps:
            sh_arr = np.vstack(shaps) * 100.0
            med_sh = np.nanmedian(sh_arr, axis=0)
            top_i = int(np.nanargmax(med_sh[:6]))
            top_lin = LINEAGES[top_i]
            top_sh = float(med_sh[top_i])
            if par in LINEAGES:
                pk = LINEAGES.index(par)
                par_sh = float(med_sh[pk])
                dom = bool(top_lin != par)
            else:
                par_sh = np.nan
                dom = False
        else:
            top_lin, top_sh, par_sh, dom = "unknown", np.nan, np.nan, False

        # Training DepMap 446 median log2(TPM+1) and training 856 DNA-CN median cis rho
        av_dm = [g for g in raw_g if g in dm_tr_mat.index]
        dm_tr_med = float(np.median(dm_tr_mat.loc[av_dm].mean(axis=0))) if av_dm else np.nan
        dm_te_med = float(np.median(dm_te_mat.loc[av_dm].mean(axis=0))) if av_dm else np.nan
        cn_vals = [
            float(gene_cis_rho_train[g])
            for g in raw_g
            if g in gene_cis_rho_train and np.isfinite(gene_cis_rho_train[g])
        ]
        cn_med = float(np.median(cn_vals)) if cn_vals else np.nan

        metric_rows.append(
            dict(
                sig_id=sid,
                paper_id=prow["paper_id"],
                paper_label=prow["paper_label"],
                year=int(prow["year"]),
                projection_status=prow["projection_status"],
                named_parent=par,
                strict_cell_type=is_st,
                n_genes_raw=len(raw_g),
                cross_lineage_dominated=dom,
                med_parent_shap_pct=round(par_sh, 2) if np.isfinite(par_sh) else np.nan,
                med_parent_R=round(float(np.nanmedian(par_rs)), 2) if par_rs else np.nan,
                med_parent_f=round(float(np.nanmedian(par_fs)), 5) if par_fs else np.nan,
                med_parent_mol_pct=round(100.0 * float(np.nanmedian(par_mols)), 2)
                if par_mols
                else np.nan,
                top_med_lineage=top_lin,
                top_med_shap_pct=round(top_sh, 2) if np.isfinite(top_sh) else np.nan,
                DepMap_899_med_log2TPM=round(dm_tr_med, 3) if np.isfinite(dm_tr_med) else np.nan,
                DepMap_Test453_med_log2TPM=round(dm_te_med, 3)
                if np.isfinite(dm_te_med)
                else np.nan,
                DepMap_med_cis_DNA_CN_rho=round(cn_med, 3) if np.isfinite(cn_med) else np.nan,
            )
        )

    if catalog_reference:
        pd.DataFrame(denominators, columns=["sig_id", "n_shapley", "n_f", "n_R"]).to_csv(
            output / "reference_coverage.tsv", sep="\t", index=False
        )
    df_m = pd.DataFrame(metric_rows)
    # CALL frozen echoaudit v1.3.0 grade_signature_table
    graded = grade_signature_table(df_m, strict=True).set_index("sig_id")
    graded["grade_short"] = graded["EchoAudit_Grade"].map(
        lambda g: "Grade_A"
        if g.startswith("GRADE_A")
        else (
            "Grade_B"
            if g.startswith("GRADE_B")
            else (
                "Grade_D"
                if g.startswith("GRADE_D")
                else ("Grade_C" if g.startswith("GRADE_C") else "EXEMPT")
            )
        )
    )

    # CALL frozen echoaudit v1.3.0 echopurge_signature_catalog on strict non-epi
    st_sids = graded[
        graded["strict_cell_type"] & (graded["named_parent"] != "epithelial")
    ].index.tolist()
    ep_df, pur_map_full, _ = echopurge_signature_catalog(
        {s: sig2g[s] for s in st_sids},
        {s: str(graded.loc[s, "named_parent"]) for s in st_sids},
        ref_full,
        strict=True,
    )
    ep_df = ep_df.set_index("sig_id")
    graded["EchoPurge_status"] = ep_df["EchoPurge_status"].reindex(graded.index).fillna("EXEMPT")
    graded["n_purified"] = ep_df["n_purified"].reindex(graded.index).fillna(0).astype(int)

    # Precompute E[w] and gamma=2 expected fidelity for every strict non-epi signature
    ew_mean, ew_g2 = {}, {}
    for sid in st_sids:
        par = str(graded.loc[sid, "named_parent"])
        ws = w_full[par]
        wv = np.nan_to_num(
            np.array([float(ws.get(g, 0.0)) for g in sig2g[sid]], dtype=np.float64), nan=0.0
        )
        w2 = np.power(wv, 2.0)
        ew_mean[sid] = float(np.mean(wv)) if len(wv) else np.nan
        ew_g2[sid] = float(np.dot(w2, wv) / w2.sum()) if w2.sum() > 1e-12 else 0.0
    graded["mean_post_w"] = pd.Series(ew_mean)
    graded["expected_fidelity_g2"] = pd.Series(ew_g2)

    # Cross-link E1: Gavish 36 Solid Cancer MPs overlap & DepMap 453 held-out R^2
    mp_genes, mp_meta = load_gavish_41_mps()
    mp_ids_solid = mp_meta[mp_meta["is_solid"]]["mp_id"].tolist()
    mp_name_map = dict(zip(mp_meta["mp_id"], mp_meta["mp_name"]))
    solid_mp_union = set().union(*(mp_genes[m] for m in mp_ids_solid))
    dm_899, _ = load_depmap_carcinoma_899()
    dm_g2i = {g: i for i, g in enumerate(dm_899.index)}
    te_cols = [c for c in dm_899.columns if c in set(dm_test_ids)]
    dm_te_np = dm_899[te_cols].to_numpy(dtype=np.float64)
    mp_te_sc = np.vstack(
        [
            zscore_sig_vec(dm_te_np, [dm_g2i[g] for g in mp_genes[m] if g in dm_g2i])
            for m in mp_ids_solid
        ]
    )
    X_mp_te = mp_te_sc.T
    bg_genes = set(dm_899.index)

    mp_top_name, mp_top_q, mp_pct, mp_te_rho, mp_te_r2 = {}, {}, {}, {}, {}
    for sid in graded.index:
        raw_g = sig2g[sid]
        rs = set(raw_g)
        rs_bg = rs & bg_genes
        mp_pct[sid] = round(100.0 * len(rs & solid_mp_union) / max(len(rs), 1), 1)
        pvs = []
        for mpid in mp_ids_solid:
            ms = mp_genes[mpid] & bg_genes
            k = len(rs_bg & ms)
            pvs.append(
                fisher_exact(
                    [
                        [k, len(rs_bg) - k],
                        [len(ms) - k, len(bg_genes) - len(ms) - (len(rs_bg) - k)],
                    ],
                    alternative="greater",
                )[1]
                if k > 0
                else 1.0
            )
        _, qvs, _, _ = multipletests(pvs, method="fdr_bh")
        bi = int(np.argmin(pvs))
        mp_top_name[sid] = mp_name_map[mp_ids_solid[bi]]
        mp_top_q[sid] = float(qvs[bi])
        av = [dm_g2i[g] for g in raw_g if g in dm_g2i]
        if len(av) >= 2:
            sc = zscore_sig_vec(dm_te_np, av)
            rhos = [spearmanr(sc, mp_te_sc[j]).statistic for j in range(len(mp_ids_solid))]
            mp_te_rho[sid] = round(float(np.nanmax(rhos)), 3)
            mp_te_r2[sid] = round(float(cv_r2_score(X_mp_te, sc, alpha=10.0)), 3)
        else:
            mp_te_rho[sid], mp_te_r2[sid] = np.nan, np.nan
    graded["solid36_MP_gene_pct"] = pd.Series(mp_pct)
    graded["top_solid_MP_fisher"] = pd.Series(mp_top_name)
    graded["top_solid_MP_q"] = pd.Series(mp_top_q)
    graded["dm_te453_max_MP_rho"] = pd.Series(mp_te_rho)
    graded["dm_te453_MP_r2_cv36"] = pd.Series(mp_te_r2)

    # The frozen v1.3.0 scoring interface uses the legacy column name. Label the actual training subset in the export.
    graded.rename(columns={"DepMap_899_med_log2TPM": "DepMap_Train446_med_log2TPM"}).to_csv(
        output / "e2_heldout_140sigs_grade_card.tsv", sep="\t"
    )

    print("\nSource grades for the external literature panels")
    st_g = graded[graded["strict_cell_type"]]
    for lbl, sub in [
        ("ALL 124 strict unseen", st_g),
        (
            "Bulk/Spatial Projected (11 papers, n=112)",
            st_g[st_g["projection_status"] != "Pure_scRNA_Counterfactual"],
        ),
        (
            "Pure scRNA Counterfactual (Mulder 2021, n=12)",
            st_g[st_g["projection_status"] == "Pure_scRNA_Counterfactual"],
        ),
    ]:
        vc = sub["grade_short"].value_counts().to_dict()
        n_fail = int(sub["grade_short"].isin(["Grade_C", "Grade_D"]).sum())
        print(
            f"  {lbl:48s}: Fail(C/D)={n_fail}/{len(sub)} ({100 * n_fail / len(sub):.1f}%) | Grades={vc}"
        )

    print("\n  Per-paper breakdown (strict cell-type):")
    ptab = pd.crosstab(st_g["paper_label"], st_g["grade_short"])
    for g in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        if g not in ptab.columns:
            ptab[g] = 0
    ptab = ptab[["Grade_A", "Grade_B", "Grade_C", "Grade_D"]]
    ptab["Total"] = ptab.sum(axis=1)
    ptab["Fail_CD_pct"] = (100.0 * (ptab["Grade_C"] + ptab["Grade_D"]) / ptab["Total"]).round(1)
    print(ptab.to_string())

    def get_purified(sid, par, ref_tag):
        r_df = refs[ref_tag][0]
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        raw_g = sig2g[sid]
        kept = [
            g
            for g in raw_g
            if g in r_df.index
            and r_df.loc[g, "DepMapTrain_med_log2TPM"] < 1.0
            and r_df.loc[g, "DepMapTrain_q90_log2TPM"] < 3.0
            and r_df.loc[g, f"R_{par}"] >= 2.0
            and r_df.loc[g, f"CPM_{par}"] >= 2.0
            and r_df.loc[g, f"MolShare_{par}"] >= mol_thr
        ]
        min_req = min(4, max(2, len(raw_g)))
        return kept if len(kept) >= min_req else []

    # Zero-Shot Validation on 54 Unseen Primary scRNA-seq Tumors + Wu 24 Real Bulk Breast

    print(
        "\nEvaluating external on 54 unseen primary tumors + 24 Wu Breast REAL bulk...", flush=True
    )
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
        epi_i = [g2i_u[g] for g in EPI_RNA_GENES if g in g2i_u]
        pro_i = [g2i_u[g] for g in PROLIF_GENES if g in g2i_u]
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

    b_bulk_df = pd.read_table(SC_DIR / "GSE176078_BRCA_bulk_clean.tsv.gz", index_col=0)
    b_pats_sc = coh_data["Breast"]["pats"]
    b_common = [p for p in b_pats_sc if p in b_bulk_df.columns]
    b_sc_pos = [b_pats_sc.index(p) for p in b_common]
    b_bulk_sub = b_bulk_df[b_common]
    b_bulk_log = np.log2(b_bulk_sub.div(b_bulk_sub.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)
    bg2i = {g: i for i, g in enumerate(b_bulk_log.index)}
    b_bulk_mat = b_bulk_log.to_numpy(dtype=np.float64)
    b_Xcov = np.column_stack(
        [
            zscore_sig_matrix(b_bulk_mat, [bg2i[g] for g in EPI_RNA_GENES if g in bg2i]),
            zscore_sig_matrix(b_bulk_mat, [bg2i[g] for g in PROLIF_GENES if g in bg2i]),
        ]
    )

    u54_rows, rb24_rows = [], []
    for sid in st_sids:
        par = str(graded.loc[sid, "named_parent"])
        if par == "Neutrophil":
            continue
        pk = L6_IDX[par]
        gs = str(graded.loc[sid, "grade_short"])
        dom = bool(graded.loc[sid, "cross_lineage_dominated"])
        proj_st = str(graded.loc[sid, "projection_status"])
        raw_g = sig2g[sid]
        av_u = [g for g in raw_g if g in g2i_u]
        if len(av_u) < 2:
            continue
        ix_u = [g2i_u[g] for g in av_u]

        for coh in cohorts_u:
            cd = coh_data[coh]
            vt = cd["fracs"][:, pk] > 1e-4
            if vt.sum() < 6:
                continue
            rtag = "NoNSCLC" if coh == "LUAD_Ext" else "Full4"
            ws = refs[rtag][1][par]
            m_sub = cd["m"][vt][:, :, ix_u]
            par_umi = m_sub[:, pk, :].sum(axis=1)
            tot_umi = np.maximum(m_sub.sum(axis=(1, 2)), 1e-12)
            mol_sh = float(np.median(par_umi / tot_umi))
            comp_sh = np.median(m_sub.sum(axis=2) / tot_umi[:, None], axis=0)
            rk1 = float(np.argmax(comp_sh) == pk)

            bl = cd["bulk_log"][:, vt]
            gt_f = cd["fracs"][vt, pk]
            gt_s = zscore_sig_matrix(cd["pure_log"][par][:, vt], ix_u)
            s_raw = zscore_sig_matrix(bl, ix_u)
            s_res = ols_residual(s_raw, cd["X_cov"][vt])
            wv = np.nan_to_num(np.array([float(ws.get(g, 0.0)) for g in av_u]), nan=0.0)
            s_p2 = weighted_zscore_sig(bl, ix_u, np.power(wv, 2.0))
            pur_g = get_purified(sid, par, rtag)
            av_p = [g for g in pur_g if g in g2i_u]
            surv = len(av_p) >= min(4, max(2, len(raw_g)))
            s_hd = zscore_sig_matrix(bl, [g2i_u[g] for g in av_p]) if surv else None
            u54_rows.append(
                dict(
                    cohort=coh,
                    sig_id=sid,
                    parent=par,
                    grade=gs,
                    was_dom=dom,
                    projection_status=proj_st,
                    survived=surv,
                    molShare_Raw=mol_sh,
                    rk1_Raw=rk1,
                    PF_Raw=safe_spearman(s_raw, gt_f),
                    PF_Res=safe_spearman(s_res, gt_f),
                    PF_Hard=safe_spearman(s_hd, gt_f) if surv else np.nan,
                    PF_Prob2=safe_spearman(s_p2, gt_f),
                    Part_Raw=partial_spearman(s_raw, gt_s, gt_f),
                    Part_Res=partial_spearman(s_res, gt_s, gt_f),
                    Part_Hard=partial_spearman(s_hd, gt_s, gt_f) if surv else np.nan,
                    Part_Prob2=partial_spearman(s_p2, gt_s, gt_f),
                )
            )

        # Wu 24 matched real bulk breast RNA-seq
        av_rb = [g for g in raw_g if g in bg2i]
        if len(av_rb) >= 2:
            gt_f_b = coh_data["Breast"]["fracs"][b_sc_pos, pk]
            gt_s_b = zscore_sig_matrix(coh_data["Breast"]["pure_log"][par][:, b_sc_pos], ix_u)
            sr = zscore_sig_matrix(b_bulk_mat, [bg2i[g] for g in av_rb])
            so = ols_residual(sr, b_Xcov)
            wv = np.nan_to_num(np.array([float(w_full[par].get(g, 0.0)) for g in av_rb]), nan=0.0)
            sp2 = weighted_zscore_sig(b_bulk_mat, [bg2i[g] for g in av_rb], np.power(wv, 2.0))
            pur_g = get_purified(sid, par, "Full4")
            av_pb = [g for g in pur_g if g in bg2i]
            surv_b = len(av_pb) >= min(4, max(2, len(raw_g)))
            sh = zscore_sig_matrix(b_bulk_mat, [bg2i[g] for g in av_pb]) if surv_b else None
            rb24_rows.append(
                dict(
                    sig_id=sid,
                    parent=par,
                    grade=gs,
                    was_dom=dom,
                    projection_status=proj_st,
                    survived=surv_b,
                    PF_Raw=safe_spearman(sr, gt_f_b),
                    PF_Res=safe_spearman(so, gt_f_b),
                    PF_Hard=safe_spearman(sh, gt_f_b) if surv_b else np.nan,
                    PF_Prob2=safe_spearman(sp2, gt_f_b),
                    Part_Raw=partial_spearman(sr, gt_s_b, gt_f_b),
                    Part_Prob2=partial_spearman(sp2, gt_s_b, gt_f_b),
                )
            )

    df_u54 = pd.DataFrame(u54_rows)
    df_rb24 = pd.DataFrame(rb24_rows)
    df_u54.to_csv(output / "e2_unseen54_zeroshot.tsv", sep="\t", index=False)
    df_rb24.to_csv(output / "e2_wu24_realbulk_zeroshot.tsv", sep="\t", index=False)

    # Zero-Shot Validation on 7 CPTAC Mass-Spec Proteomics Cohorts (n=770, 0% overlap)

    print(
        "\nEvaluating external on 7 CPTAC mass-spec proteomics cohorts (n=770, 0% overlap)...",
        flush=True,
    )
    cptac_rows = []
    # Also evaluate Bill CXCL9:SPP1 ratio directly on CPTAC myeloid/T_NK/prolif proteins
    cs_cptac_rows = []
    for cname, tar_fn, rna_fn, prot_fn, hold_tag in COHORT_SPECS:
        rna, prot = load_cptac_cohort(cname, tar_fn, rna_fn, prot_fn)
        rna_mat = rna.fillna(0.0).to_numpy(dtype=np.float64)
        g2i = {g: i for i, g in enumerate(rna.index)}
        epi_idx = [g2i[g] for g in EPI_RNA_GENES if g in g2i]
        pro_idx = [g2i[g] for g in PROLIF_GENES if g in g2i]
        X_cov = np.column_stack(
            [zscore_sig_matrix(rna_mat, epi_idx), zscore_sig_matrix(rna_mat, pro_idx)]
        )
        rtag = "NoCRC" if hold_tag == "CRC" else ("NoNSCLC" if hold_tag == "NSCLC" else "Full4")
        w_map = refs[rtag][1]
        is_cns = cname == "GBM"

        # Bill CXCL9:SPP1 ratio check on CPTAC
        if "CXCL9" in g2i and "SPP1" in g2i:
            cs_ratio = rna_mat[g2i["CXCL9"]] - rna_mat[g2i["SPP1"]]
            p_mye, _ = compute_prot_anchor(prot, PROT_ANCHORS["myeloid"], {"CXCL9", "SPP1"})
            p_tnk, _ = compute_prot_anchor(prot, PROT_ANCHORS["T_NK"], {"CXCL9", "SPP1"})
            p_pro, _ = compute_prot_anchor(prot, PROT_ANCHORS["prolif"], {"CXCL9", "SPP1"})
            p_epi, _ = compute_prot_anchor(prot, PROT_ANCHORS["epithelial"], {"CXCL9", "SPP1"})
            cs_cptac_rows.append(
                dict(
                    cohort=cname,
                    is_cns=is_cns,
                    rho_mye=safe_spearman(cs_ratio, p_mye, 15) if p_mye is not None else np.nan,
                    rho_tnk=safe_spearman(cs_ratio, p_tnk, 15) if p_tnk is not None else np.nan,
                    rho_prolif=safe_spearman(cs_ratio, p_pro, 15) if p_pro is not None else np.nan,
                    rho_epi=safe_spearman(cs_ratio, p_epi, 15) if p_epi is not None else np.nan,
                )
            )

        for sid in st_sids:
            par = str(graded.loc[sid, "named_parent"])
            gs = str(graded.loc[sid, "grade_short"])
            dom = bool(graded.loc[sid, "cross_lineage_dominated"])
            proj_st = str(graded.loc[sid, "projection_status"])
            raw_g = sig2g[sid]
            av = [g for g in raw_g if g in g2i]
            if len(av) < 2:
                continue
            excl = set(raw_g)
            p_par, _ = compute_prot_anchor(prot, PROT_ANCHORS[par], excl)
            if p_par is None:
                continue
            p_pro, _ = compute_prot_anchor(prot, PROT_ANCHORS["prolif"], excl)
            p_all = {}
            for ln in ["T_NK", "myeloid", "B", "stroma", "Neutrophil", "epithelial"]:
                pv, _ = compute_prot_anchor(prot, PROT_ANCHORS[ln], excl)
                if pv is not None:
                    p_all[ln] = pv

            ix = [g2i[g] for g in av]
            s_raw = zscore_sig_matrix(rna_mat, ix)
            s_res = ols_residual(s_raw, X_cov)
            wv = np.nan_to_num(np.array([float(w_map[par].get(g, 0.0)) for g in av]), nan=0.0)
            s_p2 = weighted_zscore_sig(rna_mat, ix, np.power(wv, 2.0))
            pur_g = get_purified(sid, par, rtag)
            av_p = [g for g in pur_g if g in g2i]
            surv = len(av_p) >= min(4, max(2, len(raw_g)))
            s_hd = zscore_sig_matrix(rna_mat, [g2i[g] for g in av_p]) if surv else None

            def _ev(sc):
                if sc is None:
                    return np.nan, np.nan
                rp = safe_spearman(sc, p_par, 15)
                rm = {ln: safe_spearman(sc, pv, 15) for ln, pv in p_all.items()}
                rm = {k: v for k, v in rm.items() if np.isfinite(v)}
                rk1 = float(max(rm, key=rm.get) == par) if (par in rm and len(rm) >= 4) else np.nan
                return rp, rk1

            rp_r, rk_r = _ev(s_raw)
            rp_o, rk_o = _ev(s_res)
            rp_h, rk_h = _ev(s_hd)
            rp_2, rk_2 = _ev(s_p2)
            cptac_rows.append(
                dict(
                    cohort=cname,
                    is_cns=is_cns,
                    sig_id=sid,
                    parent=par,
                    grade=gs,
                    was_dom=dom,
                    projection_status=proj_st,
                    survived_hard=surv,
                    protPar_Raw=rp_r,
                    protRk1_Raw=rk_r,
                    protPar_Resid=rp_o,
                    protRk1_Resid=rk_o,
                    protPar_Hard=rp_h,
                    protRk1_Hard=rk_h,
                    protPar_Prob2=rp_2,
                    protRk1_Prob2=rk_2,
                )
            )

    df_cptac = pd.DataFrame(cptac_rows)
    df_cptac.to_csv(output / "e2_cptac7_proteomics_zeroshot.tsv", sep="\t", index=False)

    # Zero-Shot Validation on 4-Organ Xenium Prime 5K Single-Cell Spatial

    print("\nEvaluating external on 4-organ Xenium Prime 5K subcellular spatial...", flush=True)
    xen_rows = []
    for sname, h5_fn, pq_fn, held_c in SLIDES:
        genes, mat_csr, _ = load_xenium_slide(XEN_DIR / h5_fn, XEN_DIR / pq_fn, min_tx=30)
        g2ix = {g: i for i, g in enumerate(genes)}
        broad, _ = classify_xenium_cells(genes, mat_csr)
        comp_umi = np.zeros((7, len(genes)), dtype=np.float64)
        for k in range(6):
            ci = np.flatnonzero(broad == k)
            if len(ci):
                comp_umi[k] = np.asarray(mat_csr[:, ci].sum(axis=1)).ravel()
        ci_u = np.flatnonzero(broad < 0)
        if len(ci_u):
            comp_umi[6] = np.asarray(mat_csr[:, ci_u].sum(axis=1)).ravel()
        comp_lib = np.maximum(comp_umi[:6].sum(axis=1, keepdims=True), 1.0)
        comp_cpm = comp_umi[:6] / comp_lib * 1e6
        rtag = "NoNSCLC" if held_c == "NSCLC" else "Full4"
        w_map = refs[rtag][1]

        for sid in st_sids:
            par = str(graded.loc[sid, "named_parent"])
            gs = str(graded.loc[sid, "grade_short"])
            dom = bool(graded.loc[sid, "cross_lineage_dominated"])
            proj_st = str(graded.loc[sid, "projection_status"])
            pk = COMP6.index(par)
            raw_g = sig2g[sid]
            av = [g for g in raw_g if g in g2ix]
            if len(av) < 2:
                continue
            ix = [g2ix[g] for g in av]

            def _xen_metrics(ix_list, w_vec):
                w = np.asarray(w_vec, dtype=np.float64)
                if w.sum() <= 1e-12:
                    w = np.ones_like(w)
                w = w / w.sum()
                up = float((w * comp_umi[pk, ix_list]).sum())
                uo = float(sum((w * comp_umi[k, ix_list]).sum() for k in range(6) if k != pk))
                uu = float((w * comp_umi[6, ix_list]).sum())
                cond = 100.0 * up / max(up + uo, 1e-12)
                lo = 100.0 * up / max(up + uo + uu, 1e-12)
                cp_p = float((w * comp_cpm[pk, ix_list]).sum())
                o_u = sum(comp_umi[k, ix_list] for k in range(6) if k != pk)
                o_l = sum(comp_lib[k, 0] for k in range(6) if k != pk)
                cp_o = float((w * (o_u / max(o_l, 1.0) * 1e6)).sum())
                return cond, lo, (cp_p + 0.5) / (cp_o + 0.5)

            c_r, l_r, r_r = _xen_metrics(ix, np.ones(len(ix)))
            wv = np.power(
                np.nan_to_num(np.array([float(w_map[par].get(g, 0.0)) for g in av]), nan=0.0), 2.0
            )
            c_2, l_2, r_2 = _xen_metrics(ix, wv)
            pur_g = get_purified(sid, par, rtag)
            av_p = [g for g in pur_g if g in g2ix]
            surv = len(av_p) >= min(4, max(2, len(raw_g)))
            c_h, l_h, r_h = (
                _xen_metrics([g2ix[g] for g in av_p], np.ones(len(av_p)))
                if surv
                else (np.nan, np.nan, np.nan)
            )
            xen_rows.append(
                dict(
                    slide=sname,
                    sig_id=sid,
                    parent=par,
                    grade=gs,
                    was_dom=dom,
                    projection_status=proj_st,
                    n_in_5k=len(av),
                    survived_hard=surv,
                    Cond_Raw=c_r,
                    Lo_Raw=l_r,
                    R_Raw=r_r,
                    Cond_Hard=c_h,
                    Lo_Hard=l_h,
                    R_Hard=r_h,
                    Cond_Prob2=c_2,
                    Lo_Prob2=l_2,
                    R_Prob2=r_2,
                )
            )

    df_xen = pd.DataFrame(xen_rows)
    df_xen.to_csv(output / "e2_xenium5k_4organs_zeroshot.tsv", sep="\t", index=False)

    # Zero-Shot Clinical Validation Across 6 ICB Trials (n=662) + Spotlights

    print("\nEvaluating external across 6 ICB trials (n=662) + clinical spotlights...", flush=True)
    cohorts_icb = load_all_6_icb_cohorts()
    coh_pre = {}
    for cn, d in cohorts_icb.items():
        expr = d["expr"]
        g2i = {g: i for i, g in enumerate(expr.index)}
        mat = expr.to_numpy(dtype=np.float64)
        prolif = zscore_sig_matrix(mat, [g2i[g] for g in PROLIF_GENES if g in g2i])
        rtag = (
            "NoBladder"
            if d["cancer"] == "Urothelial"
            else ("NoMel" if d["cancer"] == "Melanoma" else "NoNSCLC")
        )
        coh_pre[cn] = dict(
            cancer=d["cancer"],
            rtag=rtag,
            g2i=g2i,
            mat=mat,
            prolif=prolif,
            resp=d["resp"].to_numpy(dtype=np.float64),
            os_t=d["os_time"].to_numpy(dtype=np.float64),
            os_e=d["os_event"].to_numpy(dtype=np.float64),
            tmb=d["tmb"].to_numpy(dtype=np.float64),
        )

    icb_rows = []
    # Include strict non-epi + Cabrita TLS & Nalio Ramos TLS & Tang TLS for spotlight
    icb_eval_sids = list(st_sids) + [
        s
        for s in [
            "CabritaNat2020::TLS_9gene_EDTable4",
            "NalioRamosCell2022::TLS",
            "TangCC2025::TLS_signature",
            "TangCC2025::Conforming_TLS",
            "TangCC2025::Deviating_TLS",
        ]
        if s in graded.index
    ]
    for sid in icb_eval_sids:
        par = str(graded.loc[sid, "named_parent"])
        gs = str(graded.loc[sid, "grade_short"])
        raw_g = sig2g[sid]
        # For EXEMPT TLS controls, also test B-parent weighting in Prob2 to verify no harm if someone passes B
        w_par = par if par in LIN6 else "B"
        for cn, cp in coh_pre.items():
            g2i, mat = cp["g2i"], cp["mat"]
            av = [g for g in raw_g if g in g2i]
            if len(av) < 2:
                continue
            ix = [g2i[g] for g in av]
            s_raw = zscore_sig_matrix(mat, ix)
            s_res_p = ols_residual(s_raw, cp["prolif"][:, None])
            ws = refs[cp["rtag"]][1][w_par]
            wv = np.nan_to_num(np.array([float(ws.get(g, 0.0)) for g in av]), nan=0.0)
            s_p2 = weighted_zscore_sig(mat, ix, np.power(wv, 2.0))
            pur_g = get_purified(sid, w_par, cp["rtag"]) if par in LIN6 else []
            av_p = [g for g in pur_g if g in g2i]
            surv = len(av_p) >= min(4, max(2, len(raw_g)))
            s_hd = zscore_sig_matrix(mat, [g2i[g] for g in av_p]) if surv else None

            auc_r, z_r = auc_and_z(s_raw, cp["resp"])
            auc_rp, z_rp = auc_and_z(s_res_p, cp["resp"])
            auc_2, z_2 = auc_and_z(s_p2, cp["resp"])
            auc_h, z_h = auc_and_z(s_hd, cp["resp"]) if s_hd is not None else (np.nan, np.nan)
            os_r = cox_z(s_raw, cp["os_t"], cp["os_e"])
            os_2 = cox_z(s_p2, cp["os_t"], cp["os_e"])
            os_h = cox_z(s_hd, cp["os_t"], cp["os_e"]) if s_hd is not None else np.nan
            icb_rows.append(
                dict(
                    sig_id=sid,
                    parent=par,
                    grade=gs,
                    cohort=cn,
                    survived_hard=surv,
                    auc_raw=auc_r,
                    z_raw=z_r,
                    auc_prolifAdj=auc_rp,
                    z_prolifAdj=z_rp,
                    auc_prob2=auc_2,
                    z_prob2=z_2,
                    auc_hard=auc_h,
                    z_hard=z_h,
                    osZ_raw=os_r,
                    osZ_prob2=os_2,
                    osZ_hard=os_h,
                    rho_prolif_raw=safe_spearman(s_raw, cp["prolif"], 15),
                )
            )
    # Also evaluate Bill CXCL9:SPP1 ratio directly on all 6 ICB cohorts
    for cn, cp in coh_pre.items():
        g2i, mat = cp["g2i"], cp["mat"]
        if "CXCL9" in g2i and "SPP1" in g2i:
            cs = mat[g2i["CXCL9"]] - mat[g2i["SPP1"]]
            auc_r, z_r = auc_and_z(cs, cp["resp"])
            os_r = cox_z(cs, cp["os_t"], cp["os_e"])
            icb_rows.append(
                dict(
                    sig_id="BillSci2023::CXCL9_SPP1_LogRatio",
                    parent="myeloid",
                    grade="RATIO_POLARITY",
                    cohort=cn,
                    survived_hard=True,
                    auc_raw=auc_r,
                    z_raw=z_r,
                    auc_prolifAdj=np.nan,
                    z_prolifAdj=np.nan,
                    auc_prob2=auc_r,
                    z_prob2=z_r,
                    auc_hard=auc_r,
                    z_hard=z_r,
                    osZ_raw=os_r,
                    osZ_prob2=os_r,
                    osZ_hard=os_r,
                    rho_prolif_raw=safe_spearman(cs, cp["prolif"], 15),
                )
            )

    df_icb = pd.DataFrame(icb_rows)
    df_icb.to_csv(output / "e2_icb6_zeroshot.tsv", sep="\t", index=False)

    # PRINT COMPREHENSIVE SUMMARY TABLES

    print("\n" + "=" * 98)
    print("Literature panel summary")

    # Unseen 54 primary scRNA-seq tumors
    print("\nFour additional single-cell cohorts")
    gu = (
        df_u54.groupby(["sig_id", "grade"])
        .agg(
            mol=("molShare_Raw", "median"),
            rk1=("rk1_Raw", "mean"),
            pf_raw=("PF_Raw", "median"),
            pf_res=("PF_Res", "median"),
            pf_hard=("PF_Hard", "median"),
            pf_p2=("PF_Prob2", "median"),
            part_raw=("Part_Raw", "median"),
            part_p2=("Part_Prob2", "median"),
        )
        .reset_index()
    )
    for gr in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        s = gu[gu["grade"] == gr]
        if len(s):
            print(
                f"  {gr:8s} (n={len(s):2d}): MolShare={100 * s.mol.median():5.1f}% | Rank-1={100 * s.rk1.mean():5.1f}% | PF Raw={s.pf_raw.median():.3f} -> Prob2={s.pf_p2.median():.3f} (Resid={s.pf_res.median():.3f})"
            )
    ov50 = df_u54[df_u54["molShare_Raw"] > 0.50]
    print(
        f"  (1-f)/f precision (>50% MolShare -> Rank-1): {100 * ov50.rk1_Raw.mean():.1f}% ({int(ov50.rk1_Raw.sum())}/{len(ov50)} cohort-sig pairs)"
    )
    for lbl, sub in [
        ("ALL unseen-lit sigs", df_u54),
        ("Cross-lineage dominated (Grade C/D)", df_u54[df_u54["was_dom"]]),
        ("Grade A positive controls", df_u54[df_u54["grade"] == "Grade_A"]),
    ]:
        gs_s = sub.groupby("sig_id").median(numeric_only=True)
        print(
            f"  [{lbl:35s} n={len(gs_s):3d}]: PF Raw={gs_s.PF_Raw.median():.3f} | Resid={gs_s.PF_Res.median():.3f} | Prob2={gs_s.PF_Prob2.median():.3f} | Hard={gs_s.PF_Hard.dropna().median():.3f} (n_hard={gs_s.PF_Hard.notna().sum()})"
        )

    # CPTAC 7 Proteomics Cohorts
    print("\nSeven CPTAC cohorts")
    carc = df_cptac[~df_cptac["is_cns"]]
    gbm = df_cptac[df_cptac["is_cns"]]
    gc = (
        carc.groupby(["sig_id", "grade"])
        .agg(
            rp=("protPar_Raw", "median"),
            rk=("protRk1_Raw", "mean"),
            rp_res=("protPar_Resid", "median"),
            rp_h=("protPar_Hard", "median"),
            rp_2=("protPar_Prob2", "median"),
            rk_2=("protRk1_Prob2", "mean"),
        )
        .reset_index()
    )
    for gr in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        s = gc[gc["grade"] == gr]
        if len(s):
            print(
                f"  6 Carcinomas {gr:8s} (n={len(s):2d}): ProtRaw rho={s.rp.median():.3f} (Rk1={100 * s.rk.mean():5.1f}%) | Resid={s.rp_res.median():.3f} | Prob2={s.rp_2.median():.3f} (Rk1={100 * s.rk_2.mean():5.1f}%)"
            )
    for lbl, sub in [
        ("6-Carc ALL", carc),
        ("6-Carc Dominated (C/D)", carc[carc["was_dom"]]),
        ("6-Carc Grade A", carc[carc["grade"] == "Grade_A"]),
        ("OOD CNS GBM ALL", gbm),
        ("OOD CNS GBM Dominated", gbm[gbm["was_dom"]]),
    ]:
        gs_s = sub.groupby("sig_id").median(numeric_only=True)
        print(
            f"  [{lbl:24s} n={len(gs_s):3d}]: Raw={gs_s.protPar_Raw.median():.3f} | Resid={gs_s.protPar_Resid.median():.3f} | Hard={gs_s.protPar_Hard.dropna().median():.3f} | Prob2={gs_s.protPar_Prob2.median():.3f}"
        )

    # Wu 24 Matched real Bulk Breast
    print("\nTwenty-four breast tumors with matched bulk profiles")
    for gr in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        s = df_rb24[df_rb24["grade"] == gr]
        if len(s):
            print(
                f"  {gr:8s} (n={len(s):2d}): PF Raw={s.PF_Raw.median():.3f} | Resid={s.PF_Res.median():.3f} | Prob2={s.PF_Prob2.median():.3f}"
            )
    print(
        f"  [ALL n={len(df_rb24)}]: Raw={df_rb24.PF_Raw.median():.3f} -> Resid={df_rb24.PF_Res.median():.3f} | Hard={df_rb24.PF_Hard.dropna().median():.3f} | Prob2={df_rb24.PF_Prob2.median():.3f}"
    )
    dom_rb = df_rb24[df_rb24["was_dom"]]
    print(
        f"  [Dominated n={len(dom_rb)}]: Raw={dom_rb.PF_Raw.median():.3f} -> Resid={dom_rb.PF_Res.median():.3f} | Hard={dom_rb.PF_Hard.dropna().median():.3f} | Prob2={dom_rb.PF_Prob2.median():.3f}"
    )

    # Xenium Prime 5K 4 Organs
    print("\nXenium sections from four organs")
    gx = (
        df_xen.groupby(["sig_id", "grade"])
        .agg(
            cond_r=("Cond_Raw", "median"),
            lo_r=("Lo_Raw", "median"),
            r_r=("R_Raw", "median"),
            cond_2=("Cond_Prob2", "median"),
            lo_2=("Lo_Prob2", "median"),
            r_2=("R_Prob2", "median"),
        )
        .reset_index()
    )
    for gr in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        s = gx[gx["grade"] == gr]
        if len(s):
            print(
                f"  {gr:8s} (n={len(s):2d}): Raw Cond={s.cond_r.median():5.1f}% (Lo={s.lo_r.median():4.1f}%, R={s.r_r.median():4.1f}x) -> Prob2 Cond={s.cond_2.median():5.1f}% (Lo={s.lo_2.median():4.1f}%, R={s.r_2.median():4.1f}x)"
            )

    # 6 ICB Trials Cross-Trial Reproducibility & Spotlights
    print("\nCheckpoint blockade cohorts")
    st_icb = df_icb[df_icb["sig_id"].isin(st_sids)]
    coh_names = sorted(cohorts_icb.keys())
    piv_r = st_icb.pivot(index="sig_id", columns="cohort", values="z_raw")
    piv_p = st_icb.pivot(index="sig_id", columns="cohort", values="z_prolifAdj")
    gmap = st_icb.drop_duplicates("sig_id").set_index("sig_id")["grade"]
    for gr in ["Grade_A", "Grade_B", "Grade_C"]:
        sids_g = gmap[gmap == gr].index
        pr_list, pp_list = [], []
        for i in range(len(coh_names)):
            for j in range(i + 1, len(coh_names)):
                a, b = piv_r.loc[sids_g, coh_names[i]], piv_r.loc[sids_g, coh_names[j]]
                m = a.notna() & b.notna()
                if m.sum() >= 6:
                    pr_list.append(spearmanr(a[m], b[m]).statistic)
                a2, b2 = piv_p.loc[sids_g, coh_names[i]], piv_p.loc[sids_g, coh_names[j]]
                m2 = a2.notna() & b2.notna()
                if m2.sum() >= 6:
                    pp_list.append(spearmanr(a2[m2], b2[m2]).statistic)
        if pr_list:
            print(
                f"  Cross-trial 15-pair response rho {gr:8s} (n={len(sids_g):2d}): Raw={np.nanmedian(pr_list):.3f} | ProlifAdj={np.nanmedian(pp_list):.3f}"
            )

    # Spotlights
    spots = [
        "ChuNatMed2023::CD4/CD8_c4_Tstr",
        "ChuNatMed2023::CD8_c5_Tisg",
        "ChuNatMed2023::CD8_c1_Tex",
        "DominguezCD2020::LRRC15_TGFb_CAF_11g",
        "CabritaNat2020::TLS_9gene_EDTable4",
        "NalioRamosCell2022::Folr2_macrophages",
        "NalioRamosCell2022::Trem2_macrophages",
        "NgSci2024::Neutrophil_T1",
        "NgSci2024::Neutrophil_T2",
        "NgSci2024::Neutrophil_T3",
        "XueNat2022::Neu_08_CD74",
        "XueNat2022::Neu_10_SPP1",
        "XueNat2022::Neu_11_CCL4",
        "ZhangCell2020::S3B_hM12_TAM-C1QC_top30",
        "ZhangCell2020::S3B_hM13_TAM-SPP1_top30",
        "CaronniNat2023::MNPfilt_IL1B+_TAMs",
        "CaronniNat2023::scRaw_IL1B+_TAMs",
        "CaronniNat2023::scRaw_HSP+_TAMs",
        "CaronniNat2023::scRaw_Proliferating_TAMs",
        "BillSci2023::S5_Mac_CXCL9_pos_top30",
        "BillSci2023::S5_Mac_SPP1_neg_top30",
        "BillSci2023::S2_BulkDom_Macrophages",
        "MaSci2024::B03.HSP+B",
        "MaSci2024::B13.Cycling GCB",
        "MaSci2024::B15.MZB1+ASC",
        "TangCC2025::B-_and_T-cell_proliferation",
        "TangCC2025::TLS_signature",
        "SimkinNG2026::MP_Fibroblast",
        "SimkinNG2026::MP_T_cell",
        "SimkinNG2026::MP_B_cell",
        "MulderImm2021::MoMac_c03_TREM2_Mac",
        "MulderImm2021::MoMac_c06_IL4I1_Mac",
    ]
    print("\nExamples from the literature panels")
    spot_rows = []
    for s in spots:
        if s not in graded.index:
            continue
        r = graded.loc[s]
        c_sub = carc[carc["sig_id"] == s]
        x_sub = df_xen[df_xen["sig_id"] == s]
        i_sub = df_icb[df_icb["sig_id"] == s]
        imv = i_sub[i_sub["cohort"] == "IMvigor210_Urothelial"]
        meta_z_r = (
            float(np.nansum(i_sub["z_raw"]) / np.sqrt(max(i_sub["z_raw"].notna().sum(), 1)))
            if len(i_sub)
            else np.nan
        )
        meta_z_2 = (
            float(np.nansum(i_sub["z_prob2"]) / np.sqrt(max(i_sub["z_prob2"].notna().sum(), 1)))
            if len(i_sub)
            else np.nan
        )
        meta_os_r = (
            float(np.nansum(i_sub["osZ_raw"]) / np.sqrt(max(i_sub["osZ_raw"].notna().sum(), 1)))
            if len(i_sub)
            else np.nan
        )
        meta_os_2 = (
            float(np.nansum(i_sub["osZ_prob2"]) / np.sqrt(max(i_sub["osZ_prob2"].notna().sum(), 1)))
            if len(i_sub)
            else np.nan
        )
        spot_rows.append(
            dict(
                sig_id=s,
                proj=r["projection_status"][:9],
                par=r["named_parent"],
                grade=r["grade_short"],
                parShap=r["med_parent_shap_pct"],
                topLin=r["top_med_lineage"],
                dmTe=r["DepMap_Test453_med_log2TPM"],
                mpTop=str(r["top_solid_MP_fisher"])[:20],
                mpPct=r["solid36_MP_gene_pct"],
                cptacRaw=round(float(c_sub.protPar_Raw.median()), 3) if len(c_sub) else np.nan,
                cptacP2=round(float(c_sub.protPar_Prob2.median()), 3) if len(c_sub) else np.nan,
                xenRaw=round(float(x_sub.Cond_Raw.median()), 1) if len(x_sub) else np.nan,
                xenP2=round(float(x_sub.Cond_Prob2.median()), 1) if len(x_sub) else np.nan,
                imvAUC=round(float(imv.auc_raw.iloc[0]), 3) if len(imv) else np.nan,
                imvOSZ=round(float(imv.osZ_raw.iloc[0]), 2) if len(imv) else np.nan,
                icbMetaZ=round(meta_z_r, 2),
                icbMetaZ_P2=round(meta_z_2, 2),
                icbMetaOS=round(meta_os_r, 2),
                icbMetaOS_P2=round(meta_os_2, 2),
            )
        )
    df_spot = pd.DataFrame(spot_rows)
    df_spot.to_csv(output / "e2_landmark_spotlights.tsv", sep="\t", index=False)
    print(df_spot.to_string(index=False))

    # Bill CXCL9:SPP1 Ratio vs Single-Branch Polarity comparison
    print("\nCXCL9 to SPP1 ratio and component scores")
    df_cs_c = pd.DataFrame(cs_cptac_rows)
    cs_carc = df_cs_c[~df_cs_c["is_cns"]]
    print(
        f"  CXCL9:SPP1 LogRatio on 6 CPTAC Carcinomas: median rho_Myeloid={cs_carc.rho_mye.median():.3f}, rho_TNK={cs_carc.rho_tnk.median():.3f}, rho_Prolif={cs_carc.rho_prolif.median():.3f}, rho_Epi={cs_carc.rho_epi.median():.3f}"
    )
    cs_icb = df_icb[df_icb["sig_id"] == "BillSci2023::CXCL9_SPP1_LogRatio"]
    print(
        f"  CXCL9:SPP1 LogRatio on 6 ICB trials: mean AUROC={cs_icb.auc_raw.mean():.3f}, Resp Meta-Z={cs_icb.z_raw.sum() / np.sqrt(len(cs_icb)):.2f}, OS Meta-Z={cs_icb.osZ_raw.sum() / np.sqrt(len(cs_icb)):.2f}, med rho_prolif={cs_icb.rho_prolif_raw.median():.3f}"
    )
    for s_b in [
        "BillSci2023::S5_Mac_CXCL9_pos_top30",
        "BillSci2023::S5_Mac_SPP1_neg_top30",
        "BillSci2023::S6_CXCL9_assoc_MacLR",
        "BillSci2023::S6_SPP1_assoc_MacLR",
    ]:
        sub_i = df_icb[df_icb["sig_id"] == s_b]
        sub_c = carc[carc["sig_id"] == s_b]
        print(
            f"  {s_b:38s}: Grade={graded.loc[s_b, 'grade_short']} | CPTAC Mye Raw={sub_c.protPar_Raw.median():.3f} -> Prob2={sub_c.protPar_Prob2.median():.3f} | ICB Resp Meta-Z={sub_i.z_raw.sum() / np.sqrt(len(sub_i)):.2f} | OS Meta-Z={sub_i.osZ_raw.sum() / np.sqrt(len(sub_i)):.2f} | rho_prolif={sub_i.rho_prolif_raw.median():.3f}"
        )

    # Also check Mulder Pure scRNA Counterfactual separately vs Bulk-Projected
    print("\nResults by intended assay")
    for ptag in ["Bulk_Projected", "Bulk_Spatial_Projected", "Pure_scRNA_Counterfactual"]:
        sub_c = (
            carc[carc["projection_status"] == ptag]
            .groupby(["sig_id", "grade"])
            .median(numeric_only=True)
            .reset_index()
        )
        if len(sub_c):
            print(
                f"  [{ptag:26s}]: n_sigs={len(sub_c)} | CPTAC Raw={sub_c.protPar_Raw.median():.3f} -> Prob2={sub_c.protPar_Prob2.median():.3f}"
            )
            for gr in ["Grade_A", "Grade_B", "Grade_C"]:
                sg = sub_c[sub_c["grade"] == gr]
                if len(sg):
                    print(
                        f"      {gr}: n={len(sg):2d}, CPTAC Raw={sg.protPar_Raw.median():.3f} -> Prob2={sg.protPar_Prob2.median():.3f}"
                    )

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument(
        "--catalog-reference",
        action="store_true",
        help="Use the common 46-biopsy series (default).",
    )
    reference.add_argument(
        "--restricted-reference", action="store_true", help="Run the alternative analysis in S12l."
    )
    main(not parser.parse_args().restricted_reference)
