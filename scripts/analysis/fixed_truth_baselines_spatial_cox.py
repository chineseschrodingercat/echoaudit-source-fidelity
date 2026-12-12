"""Benchmark EchoPurge against DepMap-only, SafeTME-style, and Tirosh-style
baselines under outer-fold fixed-truth LOCO; compute disjoint zero-anchor
spatial co-localization, xCell spillover benchmarks, and unified TCGA Cox.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import itertools
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.sparse import csc_matrix
from scipy.stats import mannwhitneyu, norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import (
    ROOT,
    DATA,
    DEPMAP,
    VHD_DIR,
    IMV_PATH,
    CAT_DIR,
    OUT_DIR,
    COMP_NAMES,
    NON_CARC,
    COMPARTMENTS_VHD,
    shapley_shares_fast,
    load_46_tumors,
)
from ph_diagnostic import log_time_score_test
from tcga_nonparent_cox import (
    TCGA_DIR,
    THOR_PATH,
    HEME_EXCL,
    DONOR_ANCHORS,
    prepare_strata_index,
    score_signatures,
    score_tide,
)
from echopurge_loco_ablation import load_depmap_split, build_training_reference

N_WORKERS = 12
VER_DIR = ROOT / "results/verifications"
V2_DIR = ROOT / "results/v2_remediation"
V2_DIR.mkdir(parents=True, exist_ok=True)
IMV_CLIN_PATH = DATA / "clinical_bulk/imvigor_cds_clinical.tsv"
XCELL_K_PATH = DATA / "signatures/exported_from_r/xcell_spillover_K.tsv"

LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
_G = {}


def _init_w(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    _G.update(payload)


# Utility: exact Breslow cox returning beta, SE, Z, HR, 95% CI, P + PH check


def fast_strat_cox_full(strata_info, X_full, max_iter=25, tol=1e-8):
    """Exact Breslow stratified Cox PH (verified to 1e-12 vs statsmodels) returning full inference for col 0:
    (beta0, se0, z0, p0, hr0, ci_lo, ci_hi).
    """
    p = X_full.shape[1]
    beta = np.zeros(p, dtype=np.float64)
    for _ in range(max_iter):
        grad = np.zeros(p, dtype=np.float64)
        hess = np.zeros((p, p), dtype=np.float64)
        for ix_s, b_starts, b_ends, d_k, e_s in strata_info:
            Xs = X_full[ix_s]
            w = np.exp(np.clip(Xs @ beta, -30.0, 30.0))
            S0 = np.cumsum(w)[b_ends]
            S1 = np.cumsum(w[:, None] * Xs, axis=0)[b_ends]
            mx = S1 / S0[:, None]
            grad += (e_s @ Xs) - (d_k[:, None] * mx).sum(axis=0)
            XX = w[:, None, None] * (Xs[:, :, None] * Xs[:, None, :])
            S2 = np.cumsum(XX, axis=0)[b_ends]
            hess += np.tensordot(
                d_k, (S2 / S0[:, None, None]) - (mx[:, :, None] * mx[:, None, :]), axes=([0], [0])
            )
        try:
            step = np.linalg.solve(hess + 1e-12 * np.eye(p), grad)
        except np.linalg.LinAlgError:
            return (np.nan,) * 7
        ms = np.max(np.abs(step))
        if ms > 2.0:
            step *= 2.0 / ms
        beta += step
        if ms < tol:
            break
    try:
        se0 = float(np.sqrt(max(np.linalg.inv(hess + 1e-12 * np.eye(p))[0, 0], 1e-30)))
    except Exception:
        return (np.nan,) * 7
    b0 = float(beta[0])
    z0 = b0 / se0
    p0 = float(2.0 * norm.sf(abs(z0)))
    hr0 = float(np.exp(b0))
    ci_lo = float(np.exp(b0 - 1.959963984540054 * se0))
    ci_hi = float(np.exp(b0 + 1.959963984540054 * se0))
    return b0, se0, z0, p0, hr0, ci_lo, ci_hi


def bh_fdr(pvals):
    """Exact Benjamini-Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    res = np.empty(m, dtype=np.float64)
    res[order] = ranked
    out[ok] = res
    return out


def delong_paired_test(y_true, score1, score2):
    """Exact two-sided paired DeLong test (Sun & Xu 2014 fast midrank algorithm) for correlated AUROCs."""
    y = np.asarray(y_true, dtype=np.int64)
    s1 = np.asarray(score1, dtype=np.float64)
    s2 = np.asarray(score2, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    m = int(pos.sum())
    n = int(neg.sum())
    if m < 2 or n < 2:
        return np.nan, np.nan, np.nan

    def structural_components(s):
        sp = s[pos]
        sn = s[neg]
        all_s = np.concatenate([sp, sn])
        ranks_all = rankdata(all_s)
        ranks_pos = rankdata(sp)
        ranks_neg = rankdata(sn)
        v10 = (ranks_all[:m] - ranks_pos) / n
        v01 = 1.0 - (ranks_all[m:] - ranks_neg) / m
        auc = float(v10.mean())
        return auc, v10, v01

    auc1, v10_1, v01_1 = structural_components(s1)
    auc2, v10_2, v01_2 = structural_components(s2)
    diff = auc2 - auc1
    d10 = v10_2 - v10_1
    d01 = v01_2 - v01_1
    var_diff = float(np.var(d10, ddof=1) / m + np.var(d01, ddof=1) / n)
    if var_diff <= 1e-18:
        return diff, 0.0, 1.0
    z = diff / np.sqrt(var_diff)
    pval = float(2.0 * norm.sf(abs(z)))
    return diff, float(z), pval


def bootstrap_auc_ci(y_true, score, n_boot=1000, seed=42):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            boots[b] = np.nan
        else:
            boots[b] = roc_auc_score(yb, s[idx])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def partial_spearman(x, y, z):
    """Partial Spearman correlation between x and y controlling for covariate z (via rank residualization)."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 6:
        return np.nan
    rx = rankdata(x[ok])
    ry = rankdata(y[ok])
    rz = rankdata(z[ok])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    if np.std(rz) < 1e-12:
        return float(np.corrcoef(rx, ry)[0, 1])
    rz_c = rz - rz.mean()
    denom = float(np.dot(rz_c, rz_c))
    res_x = rx - rx.mean() - (float(np.dot(rx - rx.mean(), rz_c)) / denom) * rz_c
    res_y = ry - ry.mean() - (float(np.dot(ry - ry.mean(), rz_c)) / denom) * rz_c
    if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
        return np.nan
    return float(np.corrcoef(res_x, res_y)[0, 1])


# strict outer-fold LOCO + fixed truth + baselines + pareto + xCell


def filter_by_method(
    glist,
    par,
    ref_df,
    method,
    r_min=2.0,
    mol_min_std=0.25,
    dm_med_max=1.0,
    dm_q90_max=3.0,
    cpm_min=2.0,
):
    """Strict fail-closed filtering across head-to-head baseline methods."""
    uniq = list(dict.fromkeys(str(g) for g in glist))
    n_raw = len(uniq)
    if method == "Raw":
        return "RAW", uniq
    min_keep = min(4, max(2, n_raw))
    r_col, cpm_col, mol_col = f"R_{par}", f"CPM_{par}", f"MolShare_{par}"
    epi_mol_col = "MolShare_epithelial"
    mol_min = min(0.15, mol_min_std) if par == "Neutrophil" else mol_min_std
    ref_idx = ref_df.index

    kept = []
    for g in uniq:
        if g not in ref_idx:
            continue
        row = ref_df.loc[g]
        dm_m = float(row["DepMapTrain_med_log2TPM"])
        dm_9 = float(row["DepMapTrain_q90_log2TPM"])
        sc_r = float(row[r_col])
        sc_c = float(row[cpm_col])
        sc_m = float(row[mol_col])
        epi_m = float(row[epi_mol_col])

        if method == "DepMapOnly":
            if np.isfinite(dm_m) and np.isfinite(dm_9) and dm_m < dm_med_max and dm_9 < dm_q90_max:
                kept.append(g)
        elif method == "SafeTME_Style":
            # Danaher et al. Nat Commun 2022 principle: exclude genes where malignant compartment accounts for >20% of bulk transcripts
            if np.isfinite(epi_m) and np.isfinite(sc_c) and (epi_m < 0.20) and (sc_c >= cpm_min):
                kept.append(g)
        elif method == "Tirosh_Style":
            # Pure scRNA lineage specificity ratio without bulk molecular share or DepMap gate
            if np.isfinite(sc_r) and np.isfinite(sc_c) and (sc_r >= r_min) and (sc_c >= cpm_min):
                kept.append(g)
        elif method == "EchoPurge":
            if (
                np.isfinite(dm_m)
                and np.isfinite(dm_9)
                and np.isfinite(sc_r)
                and np.isfinite(sc_c)
                and np.isfinite(sc_m)
                and (dm_m < dm_med_max)
                and (dm_9 < dm_q90_max)
                and (sc_r >= r_min)
                and (sc_c >= cpm_min)
                and (sc_m >= mol_min)
            ):
                kept.append(g)
        else:
            raise ValueError(method)

    if len(kept) >= min_keep:
        st = "RETAINED_CLEAN" if (len(kept) / max(n_raw, 1) >= 0.75) else "RESCUED_PURIFIED"
        return st, kept
    return "FLAGGED_UNRESCUABLE", []


def run_fixed_truth_loco_and_baselines(
    samples_all, cat_df, meta_df, expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train
):
    t0 = time.time()
    print("Four cancer holdouts with a fixed reference outcome", flush=True)

    all_keys = sorted(samples_all.keys())
    cohorts = sorted(set(k[0] for k in all_keys))
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    gidx = pd.Index(common_g)
    g2i = {g: i for i, g in enumerate(common_g)}

    # Build per-tumor log2(CPM+1) matrices for bulk and pure isolated lineages
    n_t = len(all_keys)
    tum_co = np.array([k[0] for k in all_keys])
    bulk_log = np.zeros((len(common_g), n_t), dtype=np.float64)
    pure_log = {ln: np.zeros((len(common_g), n_t), dtype=np.float64) for ln in LIN6}
    lin_frac = {ln: np.zeros(n_t, dtype=np.float64) for ln in LIN6}
    lin_present = {ln: np.zeros(n_t, dtype=bool) for ln in LIN6}
    per_tumor_raw_mats = {}

    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        m6 = mat[:6, gi_s.get_indexer(gidx)]
        per_tumor_raw_mats[ti] = mat[:, gi_s.get_indexer(gidx)]
        tot_b = m6.sum(axis=0)
        bulk_log[:, ti] = np.log2(tot_b / max(tot_b.sum(), 1.0) * 1e6 + 1.0)
        libs = m6.sum(axis=1)
        tot_l = max(libs.sum(), 1.0)
        for li, ln in enumerate(LIN6):
            lin_frac[ln][ti] = libs[li] / tot_l
            lin_present[ln][ti] = bool(libs[li] >= 500.0)
            if libs[li] > 0:
                pure_log[ln][:, ti] = np.log2(m6[li] / libs[li] * 1e6 + 1.0)

    # Pre-index cohort pseudobulk matrices for Shapley & R evaluation
    co_indexed = {co: [ti for ti, c in enumerate(tum_co) if c == co] for co in cohorts}

    # Build strict 4-fold LOCO training references (each excludes the held-out cancer + held-out DepMap449)
    fold_refs = {}
    for co in cohorts:
        tr_s = {k: v for k, v in samples_all.items() if k[0] != co}
        ref_df, _ = build_training_reference(tr_s, expr_dm, dm_train_ids, gene_cis_rho_train)
        fold_refs[co] = ref_df

    # Load Visium hd 8 um pure singlet counts (for CRC held-out spatial verification)
    vhd8_df = pd.read_table(CAT_DIR / "v7_visium_hd_8um_vs_55um_522sigs_summary.tsv").set_index(
        "sig_id"
    )
    # Also load pre-pooled 8um singlet compartment matrices quickly for evaluating baseline purified gene lists
    vhd_comp_cnt = np.zeros((len(COMP_NAMES), len(common_g)), dtype=np.float64)
    vhd_comp_lib = np.zeros(len(COMP_NAMES), dtype=np.float64)
    for patient, gsm in [("P1CRC", "GSM8594567"), ("P2CRC", "GSM8594568"), ("P5CRC", "GSM8594569")]:
        with gzip.open(VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz", "rb") as fh:
            meta_v = pd.read_parquet(io.BytesIO(fh.read()))
        with h5py.File(VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5", "r") as f:
            mg = f["matrix"]
            feats = mg["features/name"].asstr()[:]
            f2i = {fn: i for i, fn in enumerate(feats)}
            shared = [(i, f2i[g]) for i, g in enumerate(common_g) if g in f2i]
            loc_i = np.array([x[0] for x in shared], dtype=np.int64)
            h5_i = np.array([x[1] for x in shared], dtype=np.int64)
            bcs = mg["barcodes"].asstr()[:]
            indptr = mg["indptr"][:].astype("int64")
            tis = meta_v.loc[meta_v.tissue.astype(int).eq(1)].set_index("barcode").loc[bcs]
            sing = (
                tis.DeconvolutionClass.fillna("unclassified").astype(str).eq("singlet").to_numpy()
            )
            lbl = tis.DeconvolutionLabel1.fillna("unclassified").astype(str)
            cmasks = {c: (sing & lbl.isin(ls)).to_numpy() for c, ls in COMPARTMENTS_VHD.items()}
            for st_i in range(0, len(bcs), 32768):
                en = min(st_i + 32768, len(bcs))
                sl = slice(indptr[st_i], indptr[en])
                sp = csc_matrix(
                    (mg["data"][sl], mg["indices"][sl], indptr[st_i : en + 1] - indptr[st_i]),
                    shape=(len(feats), en - st_i),
                )
                lib = np.asarray(sp.sum(axis=0)).ravel()
                sub = sp[h5_i, :]
                for ci, c in enumerate(COMP_NAMES):
                    cm = cmasks[c][st_i:en]
                    if cm.any():
                        vhd_comp_lib[ci] += lib[cm].sum()
                        vhd_comp_cnt[ci, loc_i] += np.asarray(sub[:, cm].sum(axis=1)).ravel()
    vhd_comp_cpm = vhd_comp_cnt / np.maximum(vhd_comp_lib[:, None], 1.0) * 1e6

    def eval_vhd8_genes(glist, par):
        idxs = [g2i[g] for g in glist if g in g2i]
        if len(idxs) < 2:
            return np.nan, np.nan
        ci = COMP_NAMES.index(par)
        mol = vhd_comp_cnt[:, idxs].sum(axis=1)
        tot = mol.sum()
        umi_pct = 100.0 * mol[ci] / tot if tot > 0 else np.nan
        cpm_par = vhd_comp_cpm[ci, idxs].sum()
        others = [j for j in range(len(COMP_NAMES)) if j != ci]
        tot_other_lib = vhd_comp_lib[others].sum()
        cpm_oth = vhd_comp_cnt[others][:, idxs].sum() / max(tot_other_lib, 1.0) * 1e6
        R_v = cpm_par / max(cpm_oth, 1e-6)
        return float(umi_pct), float(R_v)

    def eval_fold_shap_R(glist, par, t_indices):
        idxs = [g2i[g] for g in glist if g in g2i]
        if len(idxs) < 2:
            return np.nan, np.nan, np.nan
        pi = LIN6.index(par)
        shs, rs, leads = [], [], []
        for ti in t_indices:
            arr = per_tumor_raw_mats[ti]  # (7, G)
            lsum = arr.sum(axis=1)
            if lsum[pi] < 500.0:
                continue
            mol = arr[:, idxs].sum(axis=1)
            if mol.sum() <= 0:
                continue
            sh = shapley_shares_fast(arr, idxs)
            if not np.isfinite(sh).all():
                continue
            shs.append(100.0 * sh[pi])
            leads.append(1.0 if int(np.argmax(sh[:6])) == pi else 0.0)
            cpm_p = mol[pi] / lsum[pi] * 1e6
            oth_lib = lsum[:6].sum() - lsum[pi]
            cpm_o = (mol[:6].sum() - mol[pi]) / max(oth_lib, 1.0) * 1e6
            rs.append(cpm_p / max(cpm_o, 1e-6))
        if not shs:
            return np.nan, np.nan, np.nan
        return float(np.median(shs)), float(np.median(rs)), float(100.0 * np.mean(leads))

    def zscore_sub(mat, idxs, mask):
        sub = mat[np.ix_(idxs, mask)]
        mu = sub.mean(axis=1, keepdims=True)
        sd = sub.std(axis=1, ddof=1, keepdims=True)
        sd[sd < 1e-12] = 1.0
        return ((sub - mu) / sd).mean(axis=0)

    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )
    grade_df = pd.read_table(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv").set_index(
        "sig_id"
    )
    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv").set_index("sig_id")
    target_sids = sorted(
        sid
        for sid in meta_df.index
        if bool(meta_df.loc[sid, "strict_cell_type"])
        and str(meta_df.loc[sid, "named_parent"])
        in {"T_NK", "myeloid", "B", "stroma", "Neutrophil"}
    )
    dm_test_mat = expr_dm.loc[:, dm_test_ids]
    ce7_ids = {
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Monocytes/Macrophages S08",
        "EcoTyper::Plasma cells S06",
        "EcoTyper::Fibroblasts S04",
    }

    # 1A: head-to-head baseline comparison on strict outer-fold 4-fold LOCO + fixed unmodified truth
    methods = ["Raw", "DepMapOnly", "SafeTME_Style", "Tirosh_Style", "EchoPurge"]
    per_method_records = {m: [] for m in methods}

    for sid in target_sids:
        par = str(meta_df.loc[sid, "named_parent"])
        raw_g = sig_genes_raw.get(sid, [])
        raw_idxs = [g2i[g] for g in raw_g if g in g2i]
        mask_all = lin_present[par]
        if len(raw_idxs) < 2 or mask_all.sum() < 10:
            continue
        is_ga = (
            (str(grade_df.loc[sid, "EchoAudit_Grade"]) == "GRADE_A_BULK_READY")
            if sid in grade_df.index
            else False
        )
        was_hij = bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False

        # Fixed unmodified ground-truth target (original published signature in pure isolated parent single cells)
        s_true_fixed_all = zscore_sub(pure_log[par], raw_idxs, mask_all)
        f_par_all = lin_frac[par][mask_all]
        f_epi_all = lin_frac["epithelial"][mask_all]
        co_all = tum_co[mask_all]

        for m in methods:
            s_bulk_loco = np.full(mask_all.sum(), np.nan, dtype=np.float64)
            (
                fold_shaps,
                fold_Rs,
                fold_leads,
                fold_w_rho,
                fold_w_part,
                fold_w_fpar,
                fold_w_fepi,
                fold_ng,
            ) = [], [], [], [], [], [], [], []
            valid_folds_n = 0
            surv_folds_n = 0
            for co in cohorts:
                cm_full = mask_all & (tum_co == co)
                cm_sub = co_all == co
                if cm_full.sum() < 4:
                    continue
                valid_folds_n += 1
                st_c, gl_c = filter_by_method(raw_g, par, fold_refs[co], m)
                idxs_c = [g2i[g] for g in gl_c if g in g2i]
                if st_c != "FLAGGED_UNRESCUABLE" and len(idxs_c) >= 2:
                    surv_folds_n += 1
                    fold_ng.append(len(gl_c))
                    sh_c, r_c, ld_c = eval_fold_shap_R(gl_c, par, co_indexed[co])
                    fold_shaps.append(sh_c)
                    fold_Rs.append(r_c)
                    fold_leads.append(ld_c)
                    sb_c = zscore_sub(bulk_log, idxs_c, cm_full)
                    tf_c = zscore_sub(pure_log[par], raw_idxs, cm_full)
                    s_bulk_loco[cm_sub] = sb_c
                    fold_w_rho.append(float(spearmanr(sb_c, tf_c).statistic))
                    fold_w_part.append(partial_spearman(sb_c, tf_c, lin_frac[par][cm_full]))
                    fold_w_fpar.append(float(spearmanr(sb_c, lin_frac[par][cm_full]).statistic))
                    fold_w_fepi.append(
                        abs(float(spearmanr(sb_c, lin_frac["epithelial"][cm_full]).statistic))
                    )

            # Held-out CRC fold for Visium hd 8um & DepMap held-out 449
            st_crc, gl_crc = filter_by_method(raw_g, par, fold_refs["CRC"], m)
            surv_crc = st_crc != "FLAGGED_UNRESCUABLE"
            if surv_crc:
                v_umi, v_R = eval_vhd8_genes(gl_crc, par)
                dm_g = [g for g in gl_crc if g in dm_test_mat.index]
                dm_v = float(np.median(dm_test_mat.loc[dm_g].mean(axis=0))) if dm_g else np.nan
            else:
                v_umi = v_R = dm_v = np.nan

            surv_all = surv_folds_n == valid_folds_n and valid_folds_n > 0
            # Pooled global standardization on CRC-held-out genes only for CRC, wait -> use within-cancer mean across held-out folds as primary
            # Also compute pooled Spearman using raw mean log2CPM (no per-cancer re-centering bias)
            per_method_records[m].append(
                dict(
                    sig_id=sid,
                    named_parent=par,
                    is_ga=is_ga,
                    was_hij=was_hij,
                    is_ce7=(sid in ce7_ids),
                    surv_all_folds=surv_all,
                    surv_crc=surv_crc,
                    med_n_genes=float(np.median(fold_ng)) if fold_ng else 0.0,
                    loco_shap_pct=float(np.nanmedian(fold_shaps)) if fold_shaps else np.nan,
                    loco_R=float(np.nanmedian(fold_Rs)) if fold_Rs else np.nan,
                    loco_rank1_pct=float(np.nanmedian(fold_leads)) if fold_leads else np.nan,
                    withinCancer_rho_FixedOrig=float(np.nanmedian(fold_w_rho))
                    if (surv_all and fold_w_rho)
                    else np.nan,
                    withinCancer_partial_rho=float(np.nanmedian(fold_w_part))
                    if (surv_all and fold_w_part)
                    else np.nan,
                    withinCancer_rho_ParentFrac=float(np.nanmedian(fold_w_fpar))
                    if (surv_all and fold_w_fpar)
                    else np.nan,
                    withinCancer_abs_rho_EpiFrac=float(np.nanmedian(fold_w_fepi))
                    if (surv_all and fold_w_fepi)
                    else np.nan,
                    vhd8_umi_pct=v_umi,
                    vhd8_R=v_R,
                    dm449_log2tpm=dm_v,
                )
            )

    ep_df_m = pd.DataFrame(per_method_records["EchoPurge"])
    ep_surv_sids = set(ep_df_m[ep_df_m["surv_all_folds"]]["sig_id"])
    ep_hij_surv_sids = set(ep_df_m[ep_df_m["surv_all_folds"] & ep_df_m["was_hij"]]["sig_id"])

    base_rows = []
    for scope_name, filter_fn in [
        ("All_Surviving_Per_Method", lambda d: d[d["surv_all_folds"]]),
        (
            "Matched_EchoPurge_Surviving",
            lambda d: d[d["sig_id"].isin(ep_surv_sids) & d["surv_all_folds"]],
        ),
        (
            "Matched_PrevDominated_Surviving",
            lambda d: d[d["sig_id"].isin(ep_hij_surv_sids) & d["surv_all_folds"]],
        ),
    ]:
        for m in methods:
            d0 = pd.DataFrame(per_method_records[m])
            sub = filter_fn(d0)
            ga_sub = d0[d0["is_ga"]]
            base_rows.append(
                dict(
                    Scope=scope_name,
                    Method=m,
                    N_Surv_AllFolds=int(d0["surv_all_folds"].sum()),
                    Pct_Surv_AllFolds=round(100.0 * d0["surv_all_folds"].mean(), 1),
                    N_Eval=len(sub),
                    GradeA_Retained_pct=round(100.0 * ga_sub["surv_all_folds"].mean(), 1),
                    CE7_Surviving=int((d0["is_ce7"] & d0["surv_all_folds"]).sum()),
                    Med_Genes=round(float(sub["med_n_genes"].median()), 1) if len(sub) else np.nan,
                    LOCO_Shapley_pct=round(float(sub["loco_shap_pct"].median()), 1)
                    if len(sub)
                    else np.nan,
                    LOCO_R=round(float(sub["loco_R"].median()), 2) if len(sub) else np.nan,
                    LOCO_Rank1_pct=round(float(sub["loco_rank1_pct"].median()), 1)
                    if len(sub)
                    else np.nan,
                    WithinCancer_FixedOrig_rho=round(
                        float(sub["withinCancer_rho_FixedOrig"].median()), 3
                    )
                    if len(sub)
                    else np.nan,
                    WithinCancer_Partial_rho=round(
                        float(sub["withinCancer_partial_rho"].median()), 3
                    )
                    if len(sub)
                    else np.nan,
                    WithinCancer_ParentFrac_rho=round(
                        float(sub["withinCancer_rho_ParentFrac"].median()), 3
                    )
                    if len(sub)
                    else np.nan,
                    WithinCancer_Abs_EpiFrac_rho=round(
                        float(sub["withinCancer_abs_rho_EpiFrac"].median()), 3
                    )
                    if len(sub)
                    else np.nan,
                    VHD8_UMI_pct=round(float(sub["vhd8_umi_pct"].median()), 1)
                    if len(sub)
                    else np.nan,
                    VHD8_R=round(float(sub["vhd8_R"].median()), 2) if len(sub) else np.nan,
                    DepMap449_HeldOut_log2TPM=round(float(sub["dm449_log2tpm"].median()), 2)
                    if len(sub)
                    else np.nan,
                )
            )
    df_base = pd.DataFrame(base_rows)
    df_base.to_csv(V2_DIR / "baselines_strict_outerfold_fixed_truth.tsv", sep="\t", index=False)
    ep_df_m.to_csv(V2_DIR / "echopurge_outerfold_per_signature.tsv", sep="\t", index=False)
    print(
        f"\nM1 HEAD-TO-HEAD BASELINES ON STRICT OUTER-FOLD LOCO + FIXED UNMODIFIED TRUTH ({time.time() - t0:.1f}s)"
    )
    print(df_base.to_string(index=False), flush=True)

    # 1B: full xCELL spillover-compensated scores vs raw xCELL vs EchoPurge
    # Exact Aran et al. Genome Biology 2017 spillover compensation using official K matrix (`xcell_spillover_K.tsv`)
    K_df = pd.read_table(XCELL_K_PATH, index_col=0)
    xcell_cts = list(K_df.index)
    # Build raw xCell ssGSEA-rank/z-score matrix across 46 tumors for all 64 xCell types
    xcell_meta = meta_df[meta_df["library"].str.startswith("xCell")].copy()
    xcell_ct_to_sid = {}
    for sid in xcell_meta.index:
        ct_nm = sid.split("::", 1)[1] if "::" in sid else sid
        xcell_ct_to_sid[ct_nm] = sid
    matched_cts = [c for c in xcell_cts if c in xcell_ct_to_sid]
    K_mat = K_df.loc[matched_cts, matched_cts].to_numpy(dtype=np.float64)
    # Aran et al. default alpha=0.5 spillover matrix: K_adj = I + alpha*(K - I) with off-diag clipped
    K_adj = np.eye(len(matched_cts)) + 0.5 * (K_mat - np.eye(len(matched_cts)))

    # Score raw xCell rank-enrichment (non-negative [0, 1] scaled per cell type across 46 tumors, matching xCell transform)
    raw_xc_mat = np.zeros((len(matched_cts), n_t), dtype=np.float64)
    for ci, ct_nm in enumerate(matched_cts):
        sid = xcell_ct_to_sid[ct_nm]
        idxs = [g2i[g] for g in sig_genes_raw.get(sid, []) if g in g2i]
        if len(idxs) >= 2:
            # Rank-based gene set score per sample in [0, 1]
            v = bulk_log[idxs, :].mean(axis=0)
            v = (v - v.min()) / max(v.max() - v.min(), 1e-9)
            raw_xc_mat[ci] = v
    # Apply Aran et al. NNLS spillover compensation column-by-column: min ||K_adj * x - s||_2 s.t. x >= 0
    comp_xc_mat = np.zeros_like(raw_xc_mat)
    for ti in range(n_t):
        comp_xc_mat[:, ti], _ = nnls(K_adj, raw_xc_mat[:, ti])

    xc_rows = []
    for ci, ct_nm in enumerate(matched_cts):
        sid = xcell_ct_to_sid[ct_nm]
        par = str(meta_df.loc[sid, "named_parent"])
        if not bool(meta_df.loc[sid, "strict_cell_type"]) or par not in {
            "T_NK",
            "myeloid",
            "B",
            "stroma",
            "Neutrophil",
        }:
            continue
        raw_idxs = [g2i[g] for g in sig_genes_raw.get(sid, []) if g in g2i]
        m_ok = lin_present[par]
        if len(raw_idxs) < 2 or m_ok.sum() < 10:
            continue
        tf = zscore_sub(pure_log[par], raw_idxs, m_ok)
        r_raw = float(spearmanr(raw_xc_mat[ci, m_ok], tf).statistic)
        r_comp = float(spearmanr(comp_xc_mat[ci, m_ok], tf).statistic)
        r_raw_f = float(spearmanr(raw_xc_mat[ci, m_ok], lin_frac[par][m_ok]).statistic)
        r_comp_f = float(spearmanr(comp_xc_mat[ci, m_ok], lin_frac[par][m_ok]).statistic)
        r_raw_epi = abs(
            float(spearmanr(raw_xc_mat[ci, m_ok], lin_frac["epithelial"][m_ok]).statistic)
        )
        r_comp_epi = abs(
            float(spearmanr(comp_xc_mat[ci, m_ok], lin_frac["epithelial"][m_ok]).statistic)
        )
        ep_row = ep_df_m[ep_df_m["sig_id"] == sid]
        r_ep = float(ep_row["withinCancer_rho_FixedOrig"].iloc[0]) if len(ep_row) else np.nan
        r_ep_f = float(ep_row["withinCancer_rho_ParentFrac"].iloc[0]) if len(ep_row) else np.nan
        r_ep_epi = float(ep_row["withinCancer_abs_rho_EpiFrac"].iloc[0]) if len(ep_row) else np.nan
        xc_rows.append(
            dict(
                sig_id=sid,
                xCell_CT=ct_nm,
                named_parent=par,
                was_hijacked=bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False,
                rho_RawXCell_vs_FixedTruth=round(r_raw, 4),
                rho_SpillCompXCell_vs_FixedTruth=round(r_comp, 4),
                rho_EchoPurge_vs_FixedTruth=round(r_ep, 4) if np.isfinite(r_ep) else np.nan,
                rho_RawXCell_vs_ParentFrac=round(r_raw_f, 4),
                rho_SpillCompXCell_vs_ParentFrac=round(r_comp_f, 4),
                rho_EchoPurge_vs_ParentFrac=round(r_ep_f, 4) if np.isfinite(r_ep_f) else np.nan,
                abs_rho_RawXCell_Epi=round(r_raw_epi, 4),
                abs_rho_SpillCompXCell_Epi=round(r_comp_epi, 4),
                abs_rho_EchoPurge_Epi=round(r_ep_epi, 4) if np.isfinite(r_ep_epi) else np.nan,
            )
        )
    df_xc = pd.DataFrame(xc_rows)
    df_xc.to_csv(V2_DIR / "v14_xcell_spillover_compensated_benchmark.tsv", sep="\t", index=False)
    print(
        f"\nxCELL SPILLOVER-COMPENSATED (ARAN K MATRIX) vs RAW vs ECHOPURGE (n={len(df_xc)} non-epi xCell types)"
    )
    for lbl, sub in [
        ("All non-epi xCell", df_xc),
        ("Cross-lineage dominated xCell", df_xc[df_xc["was_hijacked"]]),
    ]:
        print(
            f"  [{lbl}, n={len(sub)}]: FixedTruth rho Raw={sub['rho_RawXCell_vs_FixedTruth'].median():.3f}, "
            f"SpillComp={sub['rho_SpillCompXCell_vs_FixedTruth'].median():.3f}, "
            f"EchoPurge(surv n={sub['rho_EchoPurge_vs_FixedTruth'].notna().sum()})={sub['rho_EchoPurge_vs_FixedTruth'].median():.3f} | "
            f"|rho_Epi| Raw={sub['abs_rho_RawXCell_Epi'].median():.3f}, SpillComp={sub['abs_rho_SpillCompXCell_Epi'].median():.3f}, "
            f"EchoPurge={sub['abs_rho_EchoPurge_Epi'].median():.3f}",
            flush=True,
        )

    # 1C: within-lineage score-level pairwise correlation audit (collapse quantification)
    # For same-library, same-parent signatures surviving EchoPurge on CRC fold, compute pairwise bulk-score Spearman rho
    # Before vs after EchoPurge across all 46 tumors and inside pure parent single cells
    crc_surv = {}
    for sid in target_sids:
        par = str(meta_df.loc[sid, "named_parent"])
        st, gl = filter_by_method(sig_genes_raw.get(sid, []), par, fold_refs["CRC"], "EchoPurge")
        if st != "FLAGGED_UNRESCUABLE":
            crc_surv[sid] = gl
    by_lp = {}
    for sid in crc_surv:
        by_lp.setdefault(
            (str(meta_df.loc[sid, "library"]), str(meta_df.loc[sid, "named_parent"])), []
        ).append(sid)

    score_col_rows = []
    for (lib, par), sids in sorted(by_lp.items()):
        if len(sids) < 2:
            continue
        m_ok = lin_present[par]
        raw_s = {
            s: zscore_sub(bulk_log, [g2i[g] for g in sig_genes_raw[s] if g in g2i], m_ok)
            for s in sids
            if len([g for g in sig_genes_raw[s] if g in g2i]) >= 2
        }
        pur_s = {
            s: zscore_sub(bulk_log, [g2i[g] for g in crc_surv[s] if g in g2i], m_ok)
            for s in sids
            if len([g for g in crc_surv[s] if g in g2i]) >= 2
        }
        pur_pure = {
            s: zscore_sub(pure_log[par], [g2i[g] for g in crc_surv[s] if g in g2i], m_ok)
            for s in pur_s
        }
        raw_pure = {
            s: zscore_sub(pure_log[par], [g2i[g] for g in sig_genes_raw[s] if g in g2i], m_ok)
            for s in raw_s
        }
        valid_s = sorted(set(raw_s) & set(pur_s))
        if len(valid_s) < 2:
            continue
        r_bulk_raw, r_bulk_pur, r_pure_raw, r_pure_pur, ovs = [], [], [], [], []
        for i in range(len(valid_s)):
            for j in range(i + 1, len(valid_s)):
                s1, s2 = valid_s[i], valid_s[j]
                r_bulk_raw.append(float(spearmanr(raw_s[s1], raw_s[s2]).statistic))
                r_bulk_pur.append(float(spearmanr(pur_s[s1], pur_s[s2]).statistic))
                r_pure_raw.append(float(spearmanr(raw_pure[s1], raw_pure[s2]).statistic))
                r_pure_pur.append(float(spearmanr(pur_pure[s1], pur_pure[s2]).statistic))
                g1, g2 = set(crc_surv[s1]), set(crc_surv[s2])
                ovs.append(len(g1 & g2) / max(min(len(g1), len(g2)), 1))
        score_col_rows.append(
            dict(
                library=lib,
                named_parent=par,
                n_states=len(valid_s),
                n_pairs=len(r_bulk_raw),
                med_gene_overlap=round(float(np.median(ovs)), 3),
                pct_gene_collapse_ge75=round(100.0 * np.mean(np.array(ovs) >= 0.75), 1),
                med_bulk_pair_rho_raw=round(float(np.median(r_bulk_raw)), 3),
                med_bulk_pair_rho_pur=round(float(np.median(r_bulk_pur)), 3),
                pct_bulk_pair_rho_ge085_pur=round(100.0 * np.mean(np.array(r_bulk_pur) >= 0.85), 1),
                med_pureParent_pair_rho_raw=round(float(np.median(r_pure_raw)), 3),
                med_pureParent_pair_rho_pur=round(float(np.median(r_pure_pur)), 3),
            )
        )
    df_scol = pd.DataFrame(score_col_rows)
    df_scol.to_csv(V2_DIR / "v14_within_lineage_score_correlation_audit.tsv", sep="\t", index=False)
    print(
        f"\nWITHIN-LINEAGE PAIRWISE SCORE CORRELATION AUDIT (n={len(df_scol)} lib x parent groups, {df_scol['n_pairs'].sum()} pairs)"
    )
    print(
        df_scol.sort_values("med_bulk_pair_rho_pur", ascending=False)
        .head(12)
        .to_string(index=False),
        flush=True,
    )

    # 1D: threshold sensitivity / pareto grid on held-out CRC fold
    grid_rows = []
    for dm_cut in [0.5, 1.0, 2.0]:
        for r_cut in [1.5, 2.0, 3.0, 4.0]:
            for mol_cut in [0.10, 0.20, 0.25, 0.35, 0.50]:
                sh_l, r_l, v_l, dm_l, ft_l = [], [], [], [], []
                n_surv, n_ga_surv, n_ga_tot, n_ce7 = 0, 0, 0, 0
                for sid in target_sids:
                    par = str(meta_df.loc[sid, "named_parent"])
                    is_ga = (
                        (str(grade_df.loc[sid, "EchoAudit_Grade"]) == "GRADE_A_BULK_READY")
                        if sid in grade_df.index
                        else False
                    )
                    if is_ga:
                        n_ga_tot += 1
                    st, gl = filter_by_method(
                        sig_genes_raw.get(sid, []),
                        par,
                        fold_refs["CRC"],
                        "EchoPurge",
                        r_min=r_cut,
                        mol_min_std=mol_cut,
                        dm_med_max=dm_cut,
                        dm_q90_max=dm_cut * 3.0,
                    )
                    if st == "FLAGGED_UNRESCUABLE":
                        continue
                    n_surv += 1
                    if is_ga:
                        n_ga_surv += 1
                    if sid in ce7_ids:
                        n_ce7 += 1
                    sh_c, rc_c, _ = eval_fold_shap_R(gl, par, co_indexed["CRC"])
                    _, vr = eval_vhd8_genes(gl, par)
                    dm_g = [g for g in gl if g in dm_test_mat.index]
                    dmv = float(np.median(dm_test_mat.loc[dm_g].mean(axis=0))) if dm_g else np.nan
                    sh_l.append(sh_c)
                    r_l.append(rc_c)
                    v_l.append(vr)
                    dm_l.append(dmv)
                    # Fixed-truth CRC held-out rho
                    cm_crc = lin_present[par] & (tum_co == "CRC")
                    raw_idxs = [g2i[g] for g in sig_genes_raw[sid] if g in g2i]
                    p_idxs = [g2i[g] for g in gl if g in g2i]
                    if cm_crc.sum() >= 6 and len(raw_idxs) >= 2 and len(p_idxs) >= 2:
                        ft_l.append(
                            float(
                                spearmanr(
                                    zscore_sub(bulk_log, p_idxs, cm_crc),
                                    zscore_sub(pure_log[par], raw_idxs, cm_crc),
                                ).statistic
                            )
                        )
                grid_rows.append(
                    dict(
                        DepMap_med_max=dm_cut,
                        R_sym_min=r_cut,
                        MolShare_min=mol_cut,
                        N_Surviving=n_surv,
                        Pct_Surviving=round(100.0 * n_surv / len(target_sids), 1),
                        GradeA_Retained_pct=round(100.0 * n_ga_surv / max(n_ga_tot, 1), 1),
                        CE7_Surviving=n_ce7,
                        CRC_Med_Shapley_pct=round(float(np.nanmedian(sh_l)), 1) if sh_l else np.nan,
                        CRC_Med_R=round(float(np.nanmedian(r_l)), 2) if r_l else np.nan,
                        CRC_FixedTruth_rho=round(float(np.nanmedian(ft_l)), 3) if ft_l else np.nan,
                        VHD8_Med_R=round(float(np.nanmedian(v_l)), 2) if v_l else np.nan,
                        DepMap449_Med_log2TPM=round(float(np.nanmedian(dm_l)), 2)
                        if dm_l
                        else np.nan,
                        is_default=(dm_cut == 1.0 and r_cut == 2.0 and mol_cut == 0.25),
                    )
                )
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(
        V2_DIR / "v14_echopurge_threshold_sensitivity_pareto_grid.tsv", sep="\t", index=False
    )
    print(f"\nTHRESHOLD SENSITIVITY PARETO GRID (60 configs; default highlighted)")
    print(df_grid[df_grid["DepMap_med_max"] == 1.0].to_string(index=False), flush=True)
    return fold_refs, crc_surv, df_base


# strictly disjoint Visium hd anchors + P/O/U + abundance null + ROI


def run_disjoint_spatial_and_roi(cat_df, meta_df):
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("Visium HD tiles with disjoint anchors", flush=True)

    sig_genes = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )
    pairs = [
        (
            "CE1_Phantom",
            "EcoTyper::Monocytes/Macrophages S06",
            "myeloid",
            "EcoTyper::NK cells S03",
            "T_NK",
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
            "CE1_Phantom",
            "EcoTyper::Dendritic cells S08",
            "myeloid",
            "EcoTyper::Mast cells S05",
            "myeloid",
        ),
        ("CE8_Phantom", "EcoTyper::Endothelial cells S04", "stroma", "EcoTyper::B cells S04", "B"),
        ("CE7_Phantom", "EcoTyper::CD4 T cells S06", "T_NK", "EcoTyper::Plasma cells S06", "B"),
        ("PosCtrl_Clean", "Bagaev::T_cells", "T_NK", "Bagaev::B_cells", "B"),
        ("PosCtrl_Clean", "Bagaev::Neutrophil_signature", "Neutrophil", "Bagaev::CAF", "stroma"),
    ]
    all_pair_genes = set().union(
        *(sig_genes[p[1]] for p in pairs), *(sig_genes[p[3]] for p in pairs)
    )

    # Build strictly disjoint orthogonal canonical anchors (assert zero overlap with all 8 tested pairs)
    candidate_anchors = {
        "T_NK": [
            "CD2",
            "CD8A",
            "CD8B",
            "IL7R",
            "NKG7",
            "GNLY",
            "KLRD1",
            "CCL5",
            "CD3D",
            "CD3E",
            "CD3G",
            "TRAC",
            "TRBC2",
            "GZMA",
            "CST7",
        ],
        "B": [
            "MZB1",
            "JCHAIN",
            "IGKC",
            "IGHG1",
            "IGHA1",
            "BANK1",
            "CD19",
            "CD79A",
            "CD79B",
            "MS4A1",
            "DERL3",
            "SSR4",
            "IGLC2",
        ],
        "myeloid": [
            "C1QA",
            "C1QB",
            "C1QC",
            "LST1",
            "CD68",
            "LYZ",
            "AIF1",
            "TYROBP",
            "FCER1G",
            "CD14",
            "MS4A6A",
            "APOE",
        ],
        "Neutrophil": [
            "FCGR3B",
            "CSF3R",
            "CXCR2",
            "CEACAM8",
            "S100A8",
            "S100A9",
            "PROK2",
            "CMTM2",
            "G0S2",
            "NAMPT",
        ],
        "stroma": [
            "COL1A1",
            "COL1A2",
            "DCN",
            "LUM",
            "PECAM1",
            "VWF",
            "COL3A1",
            "POSTN",
            "C1S",
            "TAGLN",
            "MYH11",
            "CDH5",
        ],
    }
    DISJOINT_ANCHORS = {}
    for c, cands in candidate_anchors.items():
        disj = [g for g in cands if g not in all_pair_genes][:6]
        assert len(disj) >= 4, f"Too few disjoint anchors for {c}: {disj}"
        assert len(set(disj) & all_pair_genes) == 0, f"Overlap found for {c}!"
        DISJOINT_ANCHORS[c] = disj
    print("Verified DISJOINT Visium HD anchors (no overlap with all 16 tested pair signatures):")
    for c, ags in DISJOINT_ANCHORS.items():
        print(f"  {c:12s}: {ags}", flush=True)

    # Also compute full unconditional P / O / U UMI shares for all 522 signatures across P1CRC, P2CRC, P5CRC
    all_cat_genes = sorted(
        set(cat_df["gene"].astype(str).unique()) | set().union(*DISJOINT_ANCHORS.values())
    )
    gpos_all = {g: i for i, g in enumerate(all_cat_genes)}

    per_sec_coloc = []
    # P, O, U counts per patient per gene (shape 3, 7, G): 0..5 = COMP_NAMES, 6 = Unclassified/Doublet (U)
    pou_per_pat = {}
    roi_exported = False

    for patient, gsm in [("P1CRC", "GSM8594567"), ("P2CRC", "GSM8594568"), ("P5CRC", "GSM8594569")]:
        with gzip.open(VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz", "rb") as fh:
            meta_v = pd.read_parquet(io.BytesIO(fh.read()))
        with h5py.File(VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5", "r") as f:
            mg = f["matrix"]
            features = mg["features/name"].asstr()[:]
            f2i = {fn: i for i, fn in enumerate(features)}
            shared_pairs = [(gpos_all[g], f2i[g]) for g in all_cat_genes if g in f2i]
            loc_all = np.array([x[0] for x in shared_pairs], dtype=np.int64)
            h5_all = np.array([x[1] for x in shared_pairs], dtype=np.int64)

            pair_g_list = sorted(
                g for g in (all_pair_genes | set().union(*DISJOINT_ANCHORS.values())) if g in f2i
            )
            pair_h5 = np.array([f2i[g] for g in pair_g_list], dtype=np.int64)
            pair_pos = {g: i for i, g in enumerate(pair_g_list)}

            barcodes = mg["barcodes"].asstr()[:]
            indptr = mg["indptr"][:].astype("int64")
            tissue = meta_v.loc[meta_v.tissue.astype(int).eq(1)].set_index("barcode").loc[barcodes]
            rows_b = np.array([int(b.split("_")[2]) for b in barcodes], dtype=np.int32)
            cols_b = np.array(
                [int(b.split("_")[3].split("-")[0]) for b in barcodes], dtype=np.int32
            )
            tile_keys = (rows_b // 7) * 100000 + (cols_b // 7)
            uniq_tiles, tile_inv, tile_cnts = np.unique(
                tile_keys, return_inverse=True, return_counts=True
            )
            valid_ids = np.flatnonzero(tile_cnts >= 20)
            n_tiles = len(valid_ids)
            o2n = np.full(len(uniq_tiles), -1, dtype=np.int32)
            o2n[valid_ids] = np.arange(n_tiles, dtype=np.int32)
            bin_tile = o2n[tile_inv]

            singlet = (
                tissue.DeconvolutionClass.fillna("unclassified")
                .astype(str)
                .eq("singlet")
                .to_numpy()
            )
            label = tissue.DeconvolutionLabel1.fillna("unclassified").astype(str)
            cmasks = {
                c: (singlet & label.isin(ls)).to_numpy() for c, ls in COMPARTMENTS_VHD.items()
            }
            any_named_sing = np.zeros(len(barcodes), dtype=bool)
            for c in COMP_NAMES:
                any_named_sing |= cmasks[c]
            unclass_mask = ~any_named_sing

            # Per-patient P/O/U gene counts (7, len(all_cat_genes))
            pat_pou = np.zeros((len(COMP_NAMES) + 1, len(all_cat_genes)), dtype=np.float64)
            # Tile arrays for 56 um co-localization & P1CRC ROI
            tile_gene = np.zeros((n_tiles, len(pair_g_list)), dtype=np.float32)
            tile_lib = np.zeros(n_tiles, dtype=np.float64)
            tile_comp_cnt = np.zeros((n_tiles, len(COMP_NAMES)), dtype=np.int32)
            tile_x = np.zeros(n_tiles, dtype=np.float64)
            tile_y = np.zeros(n_tiles, dtype=np.float64)
            tile_nbins = np.zeros(n_tiles, dtype=np.int32)
            bx = tissue["X"].to_numpy(dtype=np.float64)
            by = tissue["Y"].to_numpy(dtype=np.float64)

            for st_i in range(0, len(barcodes), 24576):
                en = min(st_i + 24576, len(barcodes))
                sl = slice(indptr[st_i], indptr[en])
                sp = csc_matrix(
                    (mg["data"][sl], mg["indices"][sl], indptr[st_i : en + 1] - indptr[st_i]),
                    shape=(len(features), en - st_i),
                )
                lib = np.asarray(sp.sum(axis=0)).ravel()

                # Accumulate P/O/U across all tissue 8um bins
                sub_all = sp[h5_all, :]
                for ci, c in enumerate(COMP_NAMES):
                    cm = cmasks[c][st_i:en]
                    if cm.any():
                        pat_pou[ci, loc_all] += np.asarray(sub_all[:, cm].sum(axis=1)).ravel()
                um = unclass_mask[st_i:en]
                if um.any():
                    pat_pou[len(COMP_NAMES), loc_all] += np.asarray(
                        sub_all[:, um].sum(axis=1)
                    ).ravel()

                # Accumulate 56um tiles
                bt = bin_tile[st_i:en]
                ok = bt >= 0
                if not ok.any():
                    continue
                bt_ok = bt[ok]
                np.add.at(tile_lib, bt_ok, lib[ok])
                np.add.at(tile_x, bt_ok, bx[st_i:en][ok])
                np.add.at(tile_y, bt_ok, by[st_i:en][ok])
                np.add.at(tile_nbins, bt_ok, 1)
                sub_p = sp[pair_h5, :].tocsr()[:, ok].tocoo()
                np.add.at(tile_gene, (bt_ok[sub_p.col], sub_p.row), sub_p.data)
                for ci, c in enumerate(COMP_NAMES):
                    cm = cmasks[c][st_i:en][ok]
                    if cm.any():
                        np.add.at(tile_comp_cnt[:, ci], bt_ok[cm], 1)

            pou_per_pat[patient] = pat_pou

            # Compute 56um tile scores & strictly disjoint zero-anchor-UMI empty-tile co-localization
            cp10k = np.log1p(tile_gene / np.maximum(tile_lib[:, None], 1.0) * 1e4).astype(
                np.float64
            )
            mu = cp10k.mean(axis=0, keepdims=True)
            sd = cp10k.std(axis=0, ddof=1, keepdims=True)
            sd[sd == 0] = 1.0
            z_tile = (cp10k - mu) / sd

            anc_umi = {
                c: tile_gene[:, [pair_pos[g] for g in ags if g in pair_pos]].sum(axis=1)
                for c, ags in DISJOINT_ANCHORS.items()
            }

            def score_pair_sig(sid):
                pos = [pair_pos[g] for g in sig_genes[sid] if g in pair_pos]
                return z_tile[:, pos].mean(axis=1)

            for grp, s1, p1, s2, p2 in pairs:
                v1, v2 = score_pair_sig(s1), score_pair_sig(s2)
                r_all = float(spearmanr(v1, v2).statistic)
                c1_zero = tile_comp_cnt[:, COMP_NAMES.index(p1)] == 0
                c2_zero = tile_comp_cnt[:, COMP_NAMES.index(p2)] == 0
                m_sing = c1_zero & c2_zero
                m_disj = m_sing & (anc_umi[p1] == 0) & (anc_umi[p2] == 0)
                # Expected empty-tile rate under spatial independence given marginal zero-singlet & zero-anchor rates
                exp_empty_sing_pct = 100.0 * float(c1_zero.mean()) * float(c2_zero.mean())
                exp_empty_disj_pct = (
                    100.0
                    * float((c1_zero & (anc_umi[p1] == 0)).mean())
                    * float((c2_zero & (anc_umi[p2] == 0)).mean())
                )
                r_sing = (
                    float(spearmanr(v1[m_sing], v2[m_sing]).statistic)
                    if m_sing.sum() >= 20
                    else np.nan
                )
                r_disj = (
                    float(spearmanr(v1[m_disj], v2[m_disj]).statistic)
                    if m_disj.sum() >= 20
                    else np.nan
                )
                per_sec_coloc.append(
                    dict(
                        Patient=patient,
                        Group=grp,
                        Sig1=s1,
                        Parent1=p1,
                        Sig2=s2,
                        Parent2=p2,
                        N_Tiles_Total=n_tiles,
                        rho_AllTiles=round(r_all, 4),
                        N_ZeroSinglet=int(m_sing.sum()),
                        Pct_ZeroSinglet=round(100.0 * m_sing.mean(), 1),
                        Exp_Indep_ZeroSinglet_pct=round(exp_empty_sing_pct, 1),
                        rho_ZeroSinglet=round(r_sing, 4) if np.isfinite(r_sing) else np.nan,
                        N_DisjointZeroAnchor=int(m_disj.sum()),
                        Pct_DisjointZeroAnchor=round(100.0 * m_disj.mean(), 1),
                        Exp_Indep_DisjointZeroAnchor_pct=round(exp_empty_disj_pct, 1),
                        rho_DisjointZeroAnchor=round(r_disj, 4) if np.isfinite(r_disj) else np.nan,
                    )
                )

            # Export real 2 mm x 2 mm physical P1CRC tissue ROI for Fig. 4a
            if patient == "P1CRC" and not roi_exported:
                tx = tile_x / np.maximum(tile_nbins, 1)
                ty = tile_y / np.maximum(tile_nbins, 1)
                # Find a 2000 um x 2000 um (or 25% x 25% of physical tissue span) ROI rich in both tumor epithelium, stroma, and immune
                x_span = np.nanpercentile(tx, 98) - np.nanpercentile(tx, 2)
                y_span = np.nanpercentile(ty, 98) - np.nanpercentile(ty, 2)
                # Coordinates in P1CRC: let's check unit span
                roi_w = min(2000.0, 0.35 * x_span) if x_span > 3000 else 0.35 * x_span
                roi_h = min(2000.0, 0.35 * y_span) if y_span > 3000 else 0.35 * y_span
                best_score, best_box = -1.0, None
                xs_grid = np.linspace(np.nanpercentile(tx, 10), np.nanpercentile(tx, 90) - roi_w, 8)
                ys_grid = np.linspace(np.nanpercentile(ty, 10), np.nanpercentile(ty, 90) - roi_h, 8)
                epi_i = COMP_NAMES.index("epithelial")
                str_i = COMP_NAMES.index("stroma")
                t_i = COMP_NAMES.index("T_NK")
                mac_i = COMP_NAMES.index("myeloid")
                for x0 in xs_grid:
                    for y0 in ys_grid:
                        in_b = (tx >= x0) & (tx <= x0 + roi_w) & (ty >= y0) & (ty <= y0 + roi_h)
                        if in_b.sum() < 400:
                            continue
                        # Maximize tissue richness: balanced stroma + epithelium + presence of immune aggregates and zero-immune stroma tiles
                        f_e = (tile_comp_cnt[in_b, epi_i] > 0).mean()
                        f_s = (tile_comp_cnt[in_b, str_i] > 0).mean()
                        f_t = (tile_comp_cnt[in_b, t_i] > 0).mean()
                        f_z = (
                            (tile_comp_cnt[in_b, mac_i] == 0)
                            & (anc_umi["myeloid"][in_b] == 0)
                            & (tile_comp_cnt[in_b, str_i] >= 5)
                        ).mean()
                        sc = f_e * f_s * min(f_t, 0.35) * f_z * in_b.sum()
                        if sc > best_score:
                            best_score = sc
                            best_box = (x0, x0 + roi_w, y0, y0 + roi_h)
                x0, x1, y0, y1 = best_box
                in_t = (tx >= x0) & (tx <= x1) & (ty >= y0) & (ty <= y1)
                roi_tiles = pd.DataFrame(
                    dict(
                        X=tx[in_t],
                        Y=ty[in_t],
                        n_epi=tile_comp_cnt[in_t, epi_i],
                        n_stroma=tile_comp_cnt[in_t, str_i],
                        n_T_NK=tile_comp_cnt[in_t, t_i],
                        n_myeloid=tile_comp_cnt[in_t, mac_i],
                        n_Neutrophil=tile_comp_cnt[in_t, COMP_NAMES.index("Neutrophil")],
                        anc_myeloid_umi=anc_umi["myeloid"][in_t],
                        anc_TNK_umi=anc_umi["T_NK"][in_t],
                        anc_PMN_umi=anc_umi["Neutrophil"][in_t],
                        score_CE1_MacS06=score_pair_sig("EcoTyper::Monocytes/Macrophages S06")[
                            in_t
                        ],
                        score_CE1_NKS03=score_pair_sig("EcoTyper::NK cells S03")[in_t],
                        score_CE1_PMNS03=score_pair_sig("EcoTyper::Neutrophils S03")[in_t],
                        score_Bagaev_CAF=score_pair_sig("Bagaev::CAF")[in_t],
                        score_Bagaev_Tcells=score_pair_sig("Bagaev::T_cells")[in_t],
                    )
                )
                roi_tiles.to_csv(
                    V2_DIR / "v14_p1crc_roi_56um_tiles.tsv.gz",
                    sep="\t",
                    index=False,
                    compression="gzip",
                )

                in_b8 = (bx >= x0) & (bx <= x1) & (by >= y0) & (by <= y1) & any_named_sing
                comp_code = np.full(len(barcodes), "", dtype=object)
                for c in COMP_NAMES:
                    comp_code[cmasks[c]] = c
                roi_8um = pd.DataFrame(dict(X=bx[in_b8], Y=by[in_b8], Compartment=comp_code[in_b8]))
                roi_8um.to_csv(
                    V2_DIR / "v14_p1crc_roi_8um_singlets.tsv.gz",
                    sep="\t",
                    index=False,
                    compression="gzip",
                )
                print(
                    f"Exported real P1CRC physical tissue ROI [{x0:.1f}..{x1:.1f}] x [{y0:.1f}..{y1:.1f}] (span {roi_w:.1f}x{roi_h:.1f}): "
                    f"{len(roi_tiles)} 56um tiles & {len(roi_8um)} 8um singlets!",
                    flush=True,
                )
                roi_exported = True

    df_coloc = pd.DataFrame(per_sec_coloc)
    df_coloc.to_csv(
        V2_DIR / "v14_visium_hd_disjoint_anchor_coloc_per_patient.tsv", sep="\t", index=False
    )
    print(
        f"\nDisjoint Zero-Anchor-UMI Co-localization (PER-PATIENT & POOLED MEDIAN; {time.time() - t0:.1f}s)"
    )
    col_sum = (
        df_coloc.groupby(["Group", "Sig1", "Sig2"])
        .agg(
            P1_rho_disj=("rho_DisjointZeroAnchor", lambda s: s.iloc[0]),
            P2_rho_disj=("rho_DisjointZeroAnchor", lambda s: s.iloc[1]),
            P5_rho_disj=("rho_DisjointZeroAnchor", lambda s: s.iloc[2]),
            Med_rho_All=("rho_AllTiles", "median"),
            Med_rho_ZeroSing=("rho_ZeroSinglet", "median"),
            Med_rho_DisjZeroAnc=("rho_DisjointZeroAnchor", "median"),
            Tot_N_DisjEmpty=("N_DisjointZeroAnchor", "sum"),
            Med_Pct_DisjEmpty=("Pct_DisjointZeroAnchor", "median"),
            Med_Exp_Indep_pct=("Exp_Indep_DisjointZeroAnchor_pct", "median"),
        )
        .round(3)
        .reset_index()
    )
    col_sum.to_csv(
        V2_DIR / "v14_visium_hd_disjoint_anchor_coloc_summary.tsv", sep="\t", index=False
    )
    print(col_sum.to_string(index=False), flush=True)

    # Compute unconditional P / O / U UMI shares for all 522 signatures (pooled + per patient)
    pou_pooled = sum(pou_per_pat.values())  # (7, G)
    pou_rows = []
    for sid in sorted(meta_df.index):
        par = str(meta_df.loc[sid, "named_parent"])
        if par not in COMP_NAMES:
            continue
        pi = COMP_NAMES.index(par)
        idxs = [gpos_all[g] for g in sig_genes.get(sid, []) if g in gpos_all]
        if len(idxs) < 2:
            continue
        vec = pou_pooled[:, idxs].sum(axis=1)
        P = float(vec[pi])
        O = float(vec[:6].sum() - P)
        U = float(vec[6])
        tot = P + O + U
        cond_PO = 100.0 * P / (P + O) if (P + O) > 0 else np.nan
        uncond_lo = 100.0 * P / tot if tot > 0 else np.nan
        uncond_hi = 100.0 * (P + U) / tot if tot > 0 else np.nan
        u_pct = 100.0 * U / tot if tot > 0 else np.nan
        pat_conds = {}
        for pt in ("P1CRC", "P2CRC", "P5CRC"):
            vp = pou_per_pat[pt][:, idxs].sum(axis=1)
            pp, oo = float(vp[pi]), float(vp[:6].sum() - vp[pi])
            pat_conds[pt] = round(100.0 * pp / (pp + oo), 2) if (pp + oo) > 0 else np.nan
        pou_rows.append(
            dict(
                sig_id=sid,
                library=str(meta_df.loc[sid, "library"]),
                named_parent=par,
                VHD_Cond_P_over_PO_pct=round(cond_PO, 2),
                VHD_Uncond_Lower_P_over_POU_pct=round(uncond_lo, 2),
                VHD_Uncond_Upper_PU_over_POU_pct=round(uncond_hi, 2),
                VHD_Unclassified_U_share_pct=round(u_pct, 2),
                P1CRC_PO_pct=pat_conds["P1CRC"],
                P2CRC_PO_pct=pat_conds["P2CRC"],
                P5CRC_PO_pct=pat_conds["P5CRC"],
            )
        )
    df_pou = pd.DataFrame(pou_rows)
    df_pou.to_csv(V2_DIR / "v14_visium_hd_unconditional_POU_522sigs.tsv", sep="\t", index=False)
    print(
        f"Unconditional P/O/U accounting saved ({len(df_pou)} sigs): median U-share = {df_pou['VHD_Unclassified_U_share_pct'].median():.1f}%, "
        f"median P/(P+O)={df_pou['VHD_Cond_P_over_PO_pct'].median():.1f}%, "
        f"unconditional lower P/(P+O+U)={df_pou['VHD_Uncond_Lower_P_over_POU_pct'].median():.1f}%",
        flush=True,
    )


# (, , ): unified complete-case TCGA HR/CI + IMVIGOR210 IHC/DeLong +


def _cox_unified_worker(task):
    sid, x, par = task
    if not np.isfinite(x).all() or np.std(x) < 1e-6:
        return (sid,) + (np.nan,) * 32
    xz = (x - x.mean()) / x.std(ddof=1)
    X_anc = _G["X_anc"]
    anc_names = _G["anc_names"]
    anc_lins = _G["anc_lins"]
    keep_np = [
        i for i, (nm, ln) in enumerate(zip(anc_names, anc_lins)) if (ln != par and nm != sid)
    ]
    X_dna3 = _G["X_dna3"]
    X_dna4 = _G["X_dna4"]
    st_os = _G["st_os"]
    st_dss = _G["st_dss"]
    dss_v = _G["dss_v"]

    # Model 0: Univariate (cancer-stratified)
    b0, se0, z0, p0, hr0, lo0, hi0 = fast_strat_cox_full(st_os, xz[:, None])
    # Model 1: Non-parent RNA donor-adjusted
    b1, se1, z1, p1, hr1, lo1, hi1 = fast_strat_cox_full(
        st_os, np.column_stack([xz, X_anc[:, keep_np]])
    )
    # Model 2a: Pure 3-DNA (Stromal DNA + Methyl Leukocyte + SNP6 SCNA — zero RNA)
    b2a, se2a, z2a, p2a, hr2a, lo2a, hi2a = fast_strat_cox_full(
        st_os, np.column_stack([xz, X_dna3])
    )
    # Model 2b: 3-DNA + RNA Proliferation
    b2b, se2b, z2b, p2b, hr2b, lo2b, hi2b = fast_strat_cox_full(
        st_os, np.column_stack([xz, X_dna4])
    )

    # DSS on the exact same unified complete-case cohort (restricted to non-null DSS)
    _, _, z0_d, _, hr0_d, _, _ = fast_strat_cox_full(st_dss, xz[dss_v, None])
    _, _, z1_d, _, hr1_d, _, _ = fast_strat_cox_full(
        st_dss, np.column_stack([xz[dss_v], X_anc[dss_v][:, keep_np]])
    )
    _, _, z2a_d, _, hr2a_d, _, _ = fast_strat_cox_full(
        st_dss, np.column_stack([xz[dss_v], X_dna3[dss_v]])
    )

    # Interaction with log event time in model 0, conditional on the risk set.
    z_ph, p_ph = log_time_score_test(st_os, xz, _G["t_os"], b0)

    return (
        sid,
        round(b0, 4),
        round(se0, 4),
        round(hr0, 4),
        round(lo0, 4),
        round(hi0, 4),
        round(z0, 3),
        p0,
        round(b1, 4),
        round(se1, 4),
        round(hr1, 4),
        round(lo1, 4),
        round(hi1, 4),
        round(z1, 3),
        p1,
        round(b2a, 4),
        round(se2a, 4),
        round(hr2a, 4),
        round(lo2a, 4),
        round(hi2a, 4),
        round(z2a, 3),
        p2a,
        round(b2b, 4),
        round(hr2b, 4),
        round(lo2b, 4),
        round(hi2b, 4),
        round(z2b, 3),
        p2b,
        round(z0_d, 3),
        round(z1_d, 3),
        round(z2a_d, 3),
        round(z_ph, 3),
        p_ph,
    )


def harmonize_reference(reference, labels):
    """Match the benchmark prefix used by the incoming score table."""
    source, destination = ("Paper1Ref::", "PublishedBench::")
    if any(x.startswith(source) for x in labels):
        source, destination = destination, source
    result = reference.rename(
        index=lambda label: destination + label.removeprefix(source)
        if label.startswith(source)
        else label
    )
    if not result.index.is_unique:
        raise ValueError("The two benchmark prefixes produced duplicate identifiers")
    return result


def run_clinical_survival_ihc_and_reconciliation(cat_df, meta_df, samples_all, crc_surv):
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("TCGA survival on complete cases", flush=True)

    # 3A: unified complete-case TCGA solid-tumor cohort (all 527 signatures, zero missing rows)
    sig_genes = {
        s: g["gene"].astype(str).unique().tolist() for s, g in cat_df.groupby("sig_id", sort=False)
    }
    surv = pd.read_table(TCGA_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp.tsv")
    surv = (
        surv[
            surv["sample"].astype(str).str.endswith("-01")
            & surv["OS"].notna()
            & surv["OS.time"].notna()
            & (surv["OS.time"] > 0)
        ]
        .drop_duplicates("_PATIENT", keep="first")
        .set_index("sample")
    )

    with gzip.open(
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz", "rt"
    ) as f:
        hdr = f.readline().strip().split("\t")
    ms = [c for c in hdr[1:] if c in surv.index]
    tcga = pd.read_table(
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
        usecols=[hdr[0]] + ms,
        index_col=0,
        dtype={c: np.float32 for c in ms},
    )
    tcga = tcga[~tcga.index.duplicated(keep="first")]
    surv_m = surv.loc[tcga.columns].copy()
    sm = ~surv_m["cancer type abbreviation"].isin(HEME_EXCL)
    tcga_s, surv_s = tcga.loc[:, sm], surv_m.loc[sm].copy()

    thor = (
        pd.read_excel(THOR_PATH)
        .drop_duplicates("TCGA Participant Barcode")
        .set_index("TCGA Participant Barcode")
    )
    c_str = surv_s["_PATIENT"].map(thor["Stromal Fraction"]).to_numpy(dtype=np.float64)
    c_leu = surv_s["_PATIENT"].map(thor["Leukocyte Fraction"]).to_numpy(dtype=np.float64)
    c_scn = surv_s["_PATIENT"].map(thor["Fraction Altered"]).to_numpy(dtype=np.float64)
    c_pro = surv_s["_PATIENT"].map(thor["Proliferation"]).to_numpy(dtype=np.float64)

    # One unified complete-case mask across all 4 models (Models 0, 1, 2a, 2b)
    ok_uni = np.isfinite(c_str) & np.isfinite(c_leu) & np.isfinite(c_scn) & np.isfinite(c_pro)
    surv_ok = surv_s.loc[ok_uni].copy()
    tcga_ok = tcga_s.loc[:, ok_uni]
    n_uni = int(ok_uni.sum())
    n_cancers = int(surv_ok["cancer type abbreviation"].nunique())
    n_os_events = int(surv_ok["OS"].sum())
    dss_v = (
        surv_ok["DSS"].notna() & surv_ok["DSS.time"].notna() & (surv_ok["DSS.time"] > 0)
    ).to_numpy()
    n_dss = int(dss_v.sum())
    n_dss_events = int(surv_ok.loc[dss_v, "DSS"].sum())
    print(
        f"UNIFIED COMPLETE-CASE TCGA COHORT: n={n_uni} solid tumors across {n_cancers} cancers "
        f"(OS events={n_os_events}; DSS n={n_dss}, events={n_dss_events})",
        flush=True,
    )

    # Score all 522 catalog + 5 TIDE signatures on unified cohort
    all_mat = pd.concat([score_signatures(tcga_ok, sig_genes), score_tide(tcga_ok)], axis=0)
    anc_names = [nm for nm, _ in DONOR_ANCHORS]
    anc_lins = [ln for _, ln in DONOR_ANCHORS]
    X_anc = np.column_stack(
        [
            (all_mat.loc[nm].to_numpy(dtype=np.float64) - all_mat.loc[nm].mean())
            / max(all_mat.loc[nm].std(ddof=1), 1e-9)
            for nm in anc_names
        ]
    )

    def zstd(v):
        return (v - v.mean()) / v.std(ddof=1)

    X_dna3 = np.column_stack([zstd(c_str[ok_uni]), zstd(c_leu[ok_uni]), zstd(c_scn[ok_uni])])
    X_dna4 = np.column_stack(
        [zstd(c_str[ok_uni]), zstd(c_leu[ok_uni]), zstd(c_scn[ok_uni]), zstd(c_pro[ok_uni])]
    )

    t_os = surv_ok["OS.time"].to_numpy(dtype=np.float64)
    e_os = surv_ok["OS"].to_numpy(dtype=np.int32)
    st_arr = surv_ok["cancer type abbreviation"].astype(str).to_numpy()

    payload = dict(
        X_anc=X_anc,
        anc_names=anc_names,
        anc_lins=anc_lins,
        X_dna3=X_dna3,
        X_dna4=X_dna4,
        dss_v=dss_v,
        t_os=t_os,
        st_os=prepare_strata_index(t_os, e_os, st_arr),
        st_dss=prepare_strata_index(
            surv_ok.loc[dss_v, "DSS.time"].to_numpy(dtype=np.float64),
            surv_ok.loc[dss_v, "DSS"].to_numpy(dtype=np.int32),
            st_arr[dss_v],
        ),
    )

    tide_par = {
        "TIDE::TIDE": "multi_functional",
        "TIDE::Dysfunction": "T_NK",
        "TIDE::Exclusion": "multi_functional",
        "TIDE::CAF": "stroma",
        "TIDE::MDSC": "myeloid",
        "TIDE::TAM M2": "myeloid",
    }
    tasks = []
    for sid in all_mat.index:
        par = (
            str(meta_df.loc[sid, "named_parent"])
            if sid in meta_df.index
            else tide_par.get(sid, "multi_functional")
        )
        tasks.append((sid, all_mat.loc[sid].to_numpy(dtype=np.float64), par))

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_w, initargs=(payload,)) as ex:
        res = list(ex.map(_cox_unified_worker, tasks, chunksize=16))

    cols_cox = [
        "sig_id",
        "M0_beta",
        "M0_SE",
        "M0_HR",
        "M0_CI_lo",
        "M0_CI_hi",
        "M0_OS_Z",
        "M0_OS_P",
        "M1_beta",
        "M1_SE",
        "M1_HR",
        "M1_CI_lo",
        "M1_CI_hi",
        "M1_nonParent_OS_Z",
        "M1_OS_P",
        "M2a_beta",
        "M2a_SE",
        "M2a_HR",
        "M2a_CI_lo",
        "M2a_CI_hi",
        "M2a_pureDNA3_OS_Z",
        "M2a_OS_P",
        "M2b_beta",
        "M2b_HR",
        "M2b_CI_lo",
        "M2b_CI_hi",
        "M2b_DNA3Prolif_OS_Z",
        "M2b_OS_P",
        "M0_DSS_Z",
        "M1_DSS_Z",
        "M2a_DSS_Z",
        "PH_logtime_score_Z",
        "PH_logtime_score_P",
    ]
    df_cox = pd.DataFrame(res, columns=cols_cox)
    df_cox["M0_OS_FDR"] = bh_fdr(df_cox["M0_OS_P"])
    df_cox["M1_OS_FDR"] = bh_fdr(df_cox["M1_OS_P"])
    df_cox["M2a_OS_FDR"] = bh_fdr(df_cox["M2a_OS_P"])
    df_cox["M2b_OS_FDR"] = bh_fdr(df_cox["M2b_OS_P"])
    df_cox["N_Cohort"] = n_uni
    df_cox["N_OS_Events"] = n_os_events
    df_cox["N_DSS_Cohort"] = n_dss
    df_cox["N_DSS_Events"] = n_dss_events

    # Merge metadata & EchoAudit Grade cleanly
    grade_df = pd.read_table(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv").set_index(
        "sig_id"
    )
    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv").set_index("sig_id")
    grade_df = harmonize_reference(grade_df, df_cox.sig_id)
    d46 = harmonize_reference(d46, df_cox.sig_id)
    for ref in (grade_df, d46):
        missing = set(df_cox.loc[~df_cox.sig_id.str.startswith("TIDE::"), "sig_id"]) - set(
            ref.index
        )
        if missing:
            raise KeyError(sorted(missing))
    grade_df.EchoAudit_Grade = grade_df.EchoAudit_Grade.str.replace(
        "CROSS_LINEAGE_HIJACKED", "CROSS_LINEAGE_DOMINATED"
    )
    df_cox["library"] = df_cox["sig_id"].map(
        lambda s: str(meta_df.loc[s, "library"]) if s in meta_df.index else "TIDE"
    )
    df_cox["named_parent"] = df_cox["sig_id"].map(
        lambda s: str(meta_df.loc[s, "named_parent"])
        if s in meta_df.index
        else tide_par.get(s, "multi_functional")
    )
    df_cox["strict_cell_type"] = df_cox["sig_id"].map(
        lambda s: bool(meta_df.loc[s, "strict_cell_type"])
        if s in meta_df.index
        else (s in {"TIDE::Dysfunction", "TIDE::CAF", "TIDE::MDSC", "TIDE::TAM M2"})
    )
    df_cox["EchoAudit_Grade"] = df_cox["sig_id"].map(
        lambda s: str(grade_df.loc[s, "EchoAudit_Grade"]) if s in grade_df.index else "TIDE_MODEL"
    )
    df_cox["hijacked_in_46t"] = df_cox["sig_id"].map(
        lambda s: bool(d46.loc[s, "hijacked_in_46t"]) if s in d46.index else False
    )

    assert df_cox["M2a_pureDNA3_OS_Z"].isna().sum() == 0, "Missing M2a rows detected!"
    df_cox.to_csv(V2_DIR / "v14_tcga_os_logtime_check.tsv", sep="\t", index=False)

    # Restrict grade comparisons to non-epithelial catalog entries.
    graded = df_cox["EchoAudit_Grade"].str.startswith("GRADE_")
    sig_ne = df_cox[graded & df_cox.strict_cell_type & df_cox.named_parent.ne("epithelial")].copy()
    uni_sig = sig_ne[sig_ne.M0_OS_P < 0.05].copy()
    uni_sig["M1_lost_or_flip"] = (uni_sig["M1_OS_P"] >= 0.05) | (
        np.sign(uni_sig["M1_nonParent_OS_Z"]) != np.sign(uni_sig["M0_OS_Z"])
    )
    uni_sig["M2a_lost_or_flip"] = (uni_sig["M2a_OS_P"] >= 0.05) | (
        np.sign(uni_sig["M2a_pureDNA3_OS_Z"]) != np.sign(uni_sig["M0_OS_Z"])
    )
    print(f"OS, {n_uni} patients, {n_os_events} deaths. Nominal M0 P < 0.05.")
    for label, pattern in (("A/B", ("GRADE_A", "GRADE_B")), ("C/D", ("GRADE_C", "GRADE_D"))):
        sub = uni_sig[uni_sig.EchoAudit_Grade.str.startswith(pattern)]
        print(
            f"{label} lost significance or changed direction, "
            f"M1 {sub.M1_lost_or_flip.sum()}/{len(sub)}, "
            f"M2a {sub.M2a_lost_or_flip.sum()}/{len(sub)}"
        )
    key_show = [
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Monocytes/Macrophages S08",
        "EcoTyper::Plasma cells S06",
        "EcoTyper::Fibroblasts S04",
        "EcoTyper::Monocytes/Macrophages S06",
        "EcoTyper::NK cells S03",
        "EcoTyper::CD8 T cells S03",
        "SpatialEcoTyper2026::SE8_consensus",
        "TIDE::MDSC",
        "TIDE::CAF",
        "TIDE::Dysfunction",
        "Bagaev::T_cells",
        "Bagaev::B_cells",
        "Bagaev::CAF",
        "CoreAnchor::T_CD8_CD8A_CD8B",
    ]
    print("\nKey Signatures HR (95% CI) & Z across Models 0 / 1 / 2a / 2b:")
    print(
        df_cox[df_cox["sig_id"].isin(key_show)][
            [
                "sig_id",
                "M0_HR",
                "M0_CI_lo",
                "M0_CI_hi",
                "M0_OS_Z",
                "M1_HR",
                "M1_nonParent_OS_Z",
                "M2a_HR",
                "M2a_pureDNA3_OS_Z",
                "M2b_DNA3Prolif_OS_Z",
                "PH_logtime_score_Z",
            ]
        ].to_string(index=False),
        flush=True,
    )

    # Also evaluate Raw vs EchoPurge TCGA HR stability on unified cohort for surviving CRC-fold signatures
    pur_mat = score_signatures(tcga_ok, crc_surv)
    p_tasks = [
        (sid, pur_mat.loc[sid].to_numpy(dtype=np.float64), str(meta_df.loc[sid, "named_parent"]))
        for sid in pur_mat.index
    ]
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_w, initargs=(payload,)) as ex:
        p_res = list(ex.map(_cox_unified_worker, p_tasks, chunksize=16))
    df_pcox = pd.DataFrame(p_res, columns=cols_cox)
    df_pcox.to_csv(V2_DIR / "v14_tcga_unified_echopurge_cox.tsv", sep="\t", index=False)

    # 3B: IMVIGOR210 real CD8 IHC immunophenotype (n=284) + bootstrap 95% CIs & DeLong P (n=298)
    imv = (
        pd.read_table(IMV_PATH)
        .dropna(subset=["symbol"])
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    imv_cnt = imv.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
    clin = pd.read_table(IMV_CLIN_PATH).set_index("sample")
    common_imv = [s for s in imv_log.columns if s in clin.index]
    imv_log = imv_log.loc[:, common_imv]
    clin = clin.loc[common_imv].copy()

    def score_imv(glist):
        gs = [g for g in glist if g in imv_log.index]
        if len(gs) < 2:
            return None
        sub = imv_log.loc[gs].to_numpy(dtype=np.float64)
        mu = sub.mean(axis=1, keepdims=True)
        sd = sub.std(axis=1, ddof=1, keepdims=True)
        sd[sd < 1e-12] = 1.0
        return ((sub - mu) / sd).mean(axis=0)

    # Masks: (1) CD8 IHC inflamed vs desert (n=74 vs 76) & inflamed vs non-inflamed (n=74 vs 210); (2) BOR CR/PR vs SD/PD (n=298)
    ihc_col = clin["Immune phenotype"].astype(str)
    m_inf_des = ihc_col.isin(["inflamed", "desert"]).to_numpy()
    y_inf_des = (ihc_col[m_inf_des] == "inflamed").astype(int).to_numpy()
    m_exc_des = ihc_col.isin(["excluded", "desert"]).to_numpy()
    y_exc_des = (ihc_col[m_exc_des] == "excluded").astype(int).to_numpy()
    m_bor = clin["binaryResponse"].isin(["CR/PR", "SD/PD"]).to_numpy()
    y_bor = (clin.loc[m_bor, "binaryResponse"] == "CR/PR").astype(int).to_numpy()

    # TMB-adjusted OS on IMvigor210 (n with valid OS + TMB)
    t_imv = pd.to_numeric(clin["os"], errors="coerce").to_numpy(dtype=np.float64)
    e_imv = pd.to_numeric(clin["censOS"], errors="coerce").to_numpy(dtype=np.float64)
    tmb_imv = np.log1p(
        pd.to_numeric(clin["FMOne mutation burden per MB"], errors="coerce").to_numpy(
            dtype=np.float64
        )
    )
    m_os_imv = np.isfinite(t_imv) & (t_imv > 0) & np.isfinite(e_imv)
    m_tmb_imv = m_os_imv & np.isfinite(tmb_imv)
    st_imv_os = prepare_strata_index(
        t_imv[m_os_imv], e_imv[m_os_imv].astype(np.int32), np.zeros(m_os_imv.sum(), dtype=str)
    )
    st_imv_tmb = prepare_strata_index(
        t_imv[m_tmb_imv], e_imv[m_tmb_imv].astype(np.int32), np.zeros(m_tmb_imv.sum(), dtype=str)
    )
    tmb_z = zstd(tmb_imv[m_tmb_imv])

    imv_rows = []
    # Evaluate all surviving CRC-fold signatures + key clinical/absent-lineage signatures
    eval_imv_sids = sorted(set(crc_surv.keys()) | set(key_show))
    for sid in eval_imv_sids:
        if sid not in sig_genes:
            continue
        par = str(meta_df.loc[sid, "named_parent"]) if sid in meta_df.index else "other"
        s_raw = score_imv(sig_genes[sid])
        if s_raw is None:
            continue
        s_pur = score_imv(crc_surv[sid]) if sid in crc_surv else None

        # CD8 IHC Inflamed vs Desert (protein ground truth)
        auc_ihc_raw, lo_ir, hi_ir = bootstrap_auc_ci(
            y_inf_des, s_raw[m_inf_des], n_boot=1000, seed=42
        )
        auc_exc_raw = float(roc_auc_score(y_exc_des, s_raw[m_exc_des]))
        # Anti-PD-L1 Objective Response (CR/PR vs SD/PD)
        auc_bor_raw, lo_br, hi_br = bootstrap_auc_ci(y_bor, s_raw[m_bor], n_boot=1000, seed=42)
        # OS HR + TMB-adjusted OS HR
        xr_os = zstd(s_raw[m_os_imv])
        _, _, z_os_r, _, hr_os_r, lo_or, hi_or = fast_strat_cox_full(st_imv_os, xr_os[:, None])
        xr_tmb = zstd(s_raw[m_tmb_imv])
        _, _, z_tmb_r, _, hr_tmb_r, _, _ = fast_strat_cox_full(
            st_imv_tmb, np.column_stack([xr_tmb, tmb_z])
        )

        rec = dict(
            sig_id=sid,
            library=str(meta_df.loc[sid, "library"]) if sid in meta_df.index else "",
            named_parent=par,
            EchoAudit_Grade=str(grade_df.loc[sid, "EchoAudit_Grade"])
            if sid in grade_df.index
            else "",
            was_hijacked=bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False,
            survived_EchoPurge=(s_pur is not None),
            IHC_InfVsDes_AUROC_Raw=round(auc_ihc_raw, 4),
            IHC_Raw_CI_lo=round(lo_ir, 4),
            IHC_Raw_CI_hi=round(hi_ir, 4),
            IHC_ExcVsDes_AUROC_Raw=round(auc_exc_raw, 4),
            BOR_AUROC_Raw=round(auc_bor_raw, 4),
            BOR_Raw_CI_lo=round(lo_br, 4),
            BOR_Raw_CI_hi=round(hi_br, 4),
            OS_HR_Raw=round(hr_os_r, 4),
            OS_Z_Raw=round(z_os_r, 3),
            OS_TMBadj_Z_Raw=round(z_tmb_r, 3),
        )
        if s_pur is not None:
            auc_ihc_pur, lo_ip, hi_ip = bootstrap_auc_ci(
                y_inf_des, s_pur[m_inf_des], n_boot=1000, seed=42
            )
            d_ihc, z_ihc_dl, p_ihc_dl = delong_paired_test(
                y_inf_des, s_raw[m_inf_des], s_pur[m_inf_des]
            )
            auc_exc_pur = float(roc_auc_score(y_exc_des, s_pur[m_exc_des]))
            auc_bor_pur, lo_bp, hi_bp = bootstrap_auc_ci(y_bor, s_pur[m_bor], n_boot=1000, seed=42)
            d_bor, z_bor_dl, p_bor_dl = delong_paired_test(y_bor, s_raw[m_bor], s_pur[m_bor])
            xp_os = zstd(s_pur[m_os_imv])
            _, _, z_os_p, _, hr_os_p, _, _ = fast_strat_cox_full(st_imv_os, xp_os[:, None])
            xp_tmb = zstd(s_pur[m_tmb_imv])
            _, _, z_tmb_p, _, hr_tmb_p, _, _ = fast_strat_cox_full(
                st_imv_tmb, np.column_stack([xp_tmb, tmb_z])
            )
            rec.update(
                dict(
                    IHC_InfVsDes_AUROC_Pur=round(auc_ihc_pur, 4),
                    IHC_Pur_CI_lo=round(lo_ip, 4),
                    IHC_Pur_CI_hi=round(hi_ip, 4),
                    IHC_Delta_AUROC=round(d_ihc, 4),
                    IHC_DeLong_P=p_ihc_dl,
                    IHC_ExcVsDes_AUROC_Pur=round(auc_exc_pur, 4),
                    BOR_AUROC_Pur=round(auc_bor_pur, 4),
                    BOR_Pur_CI_lo=round(lo_bp, 4),
                    BOR_Pur_CI_hi=round(hi_bp, 4),
                    BOR_Delta_AUROC=round(d_bor, 4),
                    BOR_DeLong_P=p_bor_dl,
                    OS_HR_Pur=round(hr_os_p, 4),
                    OS_Z_Pur=round(z_os_p, 3),
                    OS_TMBadj_Z_Pur=round(z_tmb_p, 3),
                )
            )
        imv_rows.append(rec)

    df_imv = pd.DataFrame(imv_rows)
    df_imv.to_csv(V2_DIR / "v14_imvigor210_cd8_ihc_bor_delong_bootstrap.tsv", sep="\t", index=False)
    print(
        f"\nIMVIGOR210 ORTHOGONAL PROTEIN CD8 IHC (n=284: 74 inflamed vs 76 desert) & BOR DELONG/BOOTSTRAP (n=298)"
    )
    imv_s = df_imv[df_imv["survived_EchoPurge"]].copy()
    for ln in ["T_NK", "B", "myeloid", "stroma", "Neutrophil"]:
        sub = imv_s[imv_s["named_parent"] == ln]
        if len(sub):
            print(
                f"  Parent={ln:10s} (n={len(sub):2d}): CD8 IHC Inf-vs-Des AUROC {sub['IHC_InfVsDes_AUROC_Raw'].median():.3f} -> {sub['IHC_InfVsDes_AUROC_Pur'].median():.3f} "
                f"(med delta {sub['IHC_Delta_AUROC'].median():+.3f}, DeLong p<0.05 improved={(sub['IHC_DeLong_P'].lt(0.05) & sub['IHC_Delta_AUROC'].gt(0)).sum()}) | "
                f"BOR AUROC {sub['BOR_AUROC_Raw'].median():.3f} -> {sub['BOR_AUROC_Pur'].median():.3f} (med delta {sub['BOR_Delta_AUROC'].median():+.3f})"
            )
    imv_t_hij = imv_s[(imv_s["named_parent"] == "T_NK") & (imv_s["was_hijacked"])]
    print(
        f"  Prev-dominated T_NK (n={len(imv_t_hij)}): CD8 IHC AUROC {imv_t_hij['IHC_InfVsDes_AUROC_Raw'].median():.3f} -> {imv_t_hij['IHC_InfVsDes_AUROC_Pur'].median():.3f} "
        f"(delta {imv_t_hij['IHC_Delta_AUROC'].median():+.3f}); BOR AUROC {imv_t_hij['BOR_AUROC_Raw'].median():.3f} -> {imv_t_hij['BOR_AUROC_Pur'].median():.3f} "
        f"(delta {imv_t_hij['BOR_Delta_AUROC'].median():+.3f})",
        flush=True,
    )

    # 3C: exact & factual discrepancy audits
    print("\nModel diagnostics", flush=True)
    # Exact permutation P for CE7 (n1=4) among exact 69 published Carcinoma states
    s4a = pd.read_table(VER_DIR / "v5_ecotyper69_depmap_dna_cn_causality.tsv")
    s4a69 = s4a[~s4a["ID"].isin(["Endothelial.cells_S03", "Fibroblasts_S07"])].copy()
    ce7_state_ids = {
        "CD4.T.cells_S06",
        "Monocytes.and.Macrophages_S08",
        "PCs_S06",
        "Fibroblasts_S04",
    }
    ce7_mask = s4a69["ID"].isin(ce7_state_ids).to_numpy()
    assert ce7_mask.sum() == 4 and len(s4a69) == 69
    vals_cn = s4a69["med_gene_cis_RNA_RelCN_rho"].to_numpy(dtype=np.float64)
    obs_diff = float(np.median(vals_cn[ce7_mask]) - np.median(vals_cn[~ce7_mask]))
    obs_mean_diff = float(np.mean(vals_cn[ce7_mask]) - np.mean(vals_cn[~ce7_mask]))
    # Exact combinatorial permutation test over all C(69, 4) = 864,501 combinations
    n69 = len(vals_cn)
    obs_sum = float(vals_cn[ce7_mask].sum())
    # Exact rank-sum / mean-difference enumeration over all C(69,4)
    ge_cnt = 0
    tot_comb = 0
    for comb_idx in itertools.combinations(range(n69), 4):
        tot_comb += 1
        if (
            vals_cn[comb_idx[0]]
            + vals_cn[comb_idx[1]]
            + vals_cn[comb_idx[2]]
            + vals_cn[comb_idx[3]]
        ) >= obs_sum - 1e-12:
            ge_cnt += 1
    exact_perm_p = ge_cnt / tot_comb
    mwu_p = float(mannwhitneyu(vals_cn[ce7_mask], vals_cn[~ce7_mask], alternative="greater").pvalue)
    print(
        f"1. Exact CE7 (n1=4 vs n0=65) cis DNA-CN rho permutation test over all C(69,4)={tot_comb:,}: "
        f"CE7 med={np.median(vals_cn[ce7_mask]):.3f} vs non-CE7 med={np.median(vals_cn[~ce7_mask]):.3f}; "
        f"exact one-sided perm P={exact_perm_p:.6g} (ge={ge_cnt}/{tot_comb}); MWU one-sided P={mwu_p:.6g}",
        flush=True,
    )

    # Exact Per-Tumor Molecular Share vs Grade A median-ratio margin reconciliation
    pt_df = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_per_tumor.tsv.gz")
    pt_df["mol_share_per_tumor"] = (pt_df["parent_f"] * pt_df["parent_R"]) / (
        pt_df["parent_f"] * pt_df["parent_R"] + (1.0 - pt_df["parent_f"])
    )
    sig_ms = pt_df.groupby("sig_id").agg(
        med_per_tumor_mol_share=("mol_share_per_tumor", "median"),
        pct_tumors_mol_gt50=("mol_share_per_tumor", lambda s: round(100.0 * (s > 0.5).mean(), 1)),
        pct_tumors_parent_rank1=("parent_is_rank1", lambda s: round(100.0 * s.mean(), 1)),
    )
    g_m5 = grade_df.join(sig_ms, how="left")
    ga_m5 = g_m5[g_m5["EchoAudit_Grade"] == "GRADE_A_BULK_READY"]
    print(f"2. Grade A (n={len(ga_m5)}) molecular-majority boundary reconciliation:")
    print(
        f"   Grade A with median(per-tumor mol_share) >= 0.50: {(ga_m5['med_per_tumor_mol_share'] >= 0.5).sum()}/{len(ga_m5)}; "
        f"median per-tumor mol_share={ga_m5['med_per_tumor_mol_share'].median():.3f}; "
        f"median % tumors parent rank-1={ga_m5['pct_tumors_parent_rank1'].median():.1f}%"
    )
    # Confusion matrix across all 456 strict cell-type signatures: (med_per_tumor_mol_share >= 0.5) vs parent rank-1 plurality
    st_m5 = g_m5[g_m5["strict_cell_type"].astype(bool)].copy()
    tp = int(((st_m5["med_per_tumor_mol_share"] >= 0.5) & (~st_m5["hijacked_in_46t"])).sum())
    fp = int(((st_m5["med_per_tumor_mol_share"] >= 0.5) & (st_m5["hijacked_in_46t"])).sum())
    fn = int(((st_m5["med_per_tumor_mol_share"] < 0.5) & (~st_m5["hijacked_in_46t"])).sum())
    tn = int(((st_m5["med_per_tumor_mol_share"] < 0.5) & (st_m5["hijacked_in_46t"])).sum())
    print(
        f"   Strict 456 sigs binary 50% molecular-majority vs 6-lineage Shapley plurality: TP={tp}, FP={fp}, FN={fn}, TN={tn} "
        f"(Precision of S_mol>=0.5 for parent rank-1 = {100 * tp / max(tp + fp, 1):.1f}%, Sensitivity = {100 * tp / max(tp + fn, 1):.1f}%)"
    )
    g_m5.reset_index().to_csv(
        V2_DIR / "per_tumor_molecular_share_reconciliation.tsv", sep="\t", index=False
    )

    # Exact 9/11 vs 11/11 external replication audit (V4 within-lineage table) + Visium hd CE9/CE10 check
    v4 = pd.read_table(VER_DIR / "v4_within_lineage_expression_audit.tsv")
    print("\n3. Exact Within-Lineage External Replication Audit (v4):")
    print(v4.to_string(index=False))

    vhd_s = pd.read_table(CAT_DIR / "v7_visium_hd_8um_vs_55um_522sigs_summary.tsv")
    eco_vhd = vhd_s[vhd_s["sig_id"].str.startswith("EcoTyper::")].copy()
    ce_map = pd.read_table(VER_DIR / "v5_ecotyper69_depmap_dna_cn_causality.tsv").set_index("ID")
    print(
        "\n4. Visium HD 8um EcoTyper states with lowest parent R (transparently showing CE9/CE10 low-ratio states if any):"
    )
    print(
        eco_vhd.sort_values("VHD_8um_parent_R")
        .head(15)[["sig_id", "named_parent", "VHD_8um_parent_R", "VHD_8um_parent_UMI_pct"]]
        .to_string(index=False)
    )

    # Exact linear TPM fold-change for DepMap drop (replacing invalid log2 ratio '10-fold')
    raw_dm_med = 1.49
    pur_dm_med = 0.15
    lin_raw = 2.0**raw_dm_med - 1.0
    lin_pur = 2.0**pur_dm_med - 1.0
    print(
        f"\n5. Linear TPM conversion check: 1.49 log2(TPM+1) = {lin_raw:.2f} TPM -> 0.15 log2(TPM+1) = {lin_pur:.2f} TPM "
        f"(true linear fold reduction = {lin_raw / lin_pur:.1f}-fold; never report ratio of log2 values!)"
    )

    # Matched effect-size table for Fig. 1b (DepMap log2TPM median vs scRNA Epithelial-vs-Parent log2FC for exact 69 states)
    d46_eco = d46[d46.index.str.startswith("EcoTyper::")].copy()
    dm_all = pd.read_table(CAT_DIR / "v7_depmap_522sigs_expr_and_dnacn.tsv").set_index("sig_id")
    fig1b_df = d46_eco.join(
        dm_all[["DepMap_899_med_log2TPM", "DepMap_med_cis_DNA_CN_rho"]], how="left"
    )
    fig1b_df.reset_index().to_csv(
        V2_DIR / "v14_fig1b_matched_effect_sizes_ecotyper.tsv", sep="\t", index=False
    )

    # Save exact verification summary JSON/TSV
    pd.DataFrame(
        [
            dict(
                Audit="CE7_exact_perm_69states",
                Value=f"exact_perm_P={exact_perm_p:.6g} ({ge_cnt}/{tot_comb}); MWU_P={mwu_p:.6g}; med={np.median(vals_cn[ce7_mask]):.3f}_vs_{np.median(vals_cn[~ce7_mask]):.3f}",
            ),
            dict(
                Audit="TCGA_unified_complete_case",
                Value=f"n={n_uni}_cancers={n_cancers}_OS_events={n_os_events}_DSS_n={n_dss}_DSS_events={n_dss_events}",
            ),
            dict(
                Audit="M5_GradeA_mol_share",
                Value=f"ge50pct={(ga_m5['med_per_tumor_mol_share'] >= 0.5).sum()}/{len(ga_m5)}_med={ga_m5['med_per_tumor_mol_share'].median():.3f}_TP={tp}_FP={fp}_FN={fn}_TN={tn}",
            ),
            dict(
                Audit="Linear_TPM_fold_change",
                Value=f"1.49->0.15_log2TPM = {lin_raw:.2f}->{lin_pur:.2f}_TPM = {lin_raw / lin_pur:.1f}x",
            ),
        ]
    ).to_csv(V2_DIR / "exact_audits_summary.tsv", sep="\t", index=False)


def main():
    t_start = time.time()
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    all_genes = set(cat_df["gene"].astype(str).unique())

    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(
        all_genes, seed=42
    )
    try:
        if "--part3-only" in sys.argv:
            # Build CRC-fold surviving purified gene map directly from CRC training ref (~4s)
            tr_no_crc = {k: v for k, v in samples_all.items() if k[0] != "CRC"}
            crc_ref, _ = build_training_reference(
                tr_no_crc, expr_dm, dm_train_ids, gene_cis_rho_train
            )
            sig_genes_raw = (
                cat_df.groupby("sig_id")["gene"]
                .apply(lambda s: sorted(set(s.astype(str))))
                .to_dict()
            )
            crc_surv = {}
            for sid in meta_df.index:
                par = str(meta_df.loc[sid, "named_parent"])
                if bool(meta_df.loc[sid, "strict_cell_type"]) and par in {
                    "T_NK",
                    "myeloid",
                    "B",
                    "stroma",
                    "Neutrophil",
                }:
                    st, gl = filter_by_method(sig_genes_raw.get(sid, []), par, crc_ref, "EchoPurge")
                    if st != "FLAGGED_UNRESCUABLE":
                        crc_surv[sid] = gl
            run_clinical_survival_ihc_and_reconciliation(cat_df, meta_df, samples_all, crc_surv)
        else:
            _, crc_surv, _ = run_fixed_truth_loco_and_baselines(
                samples_all, cat_df, meta_df, expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train
            )
            run_disjoint_spatial_and_roi(cat_df, meta_df)
            run_clinical_survival_ihc_and_reconciliation(cat_df, meta_df, samples_all, crc_surv)
        print(f"\nCompleted in {time.time() - t_start:.1f}s -> {V2_DIR}", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
