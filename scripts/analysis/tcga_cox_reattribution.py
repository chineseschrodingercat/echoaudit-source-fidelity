"""Run stratified pan-cancer Cox proportional hazards models across TCGA
and donor-correlation audits in IMvigor210 for all catalog signatures.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip
import time
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
TCGA_DIR = DATA / "tcga_pancan"
THOR_PATH = (
    DATA / "signatures/classic_bulk_immune/thorsson_immunity2018/thorsson_immunity2018_mmc2.xlsx"
)
IMV_PATH = DATA / "clinical_bulk/IMvigor_package_counts.tsv.gz"
TIDE_DIR = DATA / "signatures/classic_bulk_immune/tide_2018/tidepy/data"
CAT_DIR = ROOT / "results/expanded_atlas"

HEME_EXCL = {"LAML", "DLBC", "THYM"}
N_WORKERS = 12


def prepare_strata_index(time_arr, status_arr, strata_arr):
    """Pre-index each stratum sorted descending by time with exact Breslow tie-group end indices."""
    strata_info = []
    for st in np.unique(strata_arr):
        ix = np.flatnonzero(strata_arr == st)
        t = time_arr[ix]
        e = status_arr[ix]
        if e.sum() == 0:
            continue
        # Sort descending by time (so risk set for time t is prefix 0..end_of_tie_group)
        order = np.argsort(-t, kind="mergesort")
        ix_s = ix[order]
        t_s = t[order]
        e_s = e[order].astype(np.float64)
        # For Breslow ties: all subjects with time >= t_i are in risk set;
        # Since t_s is descending, the last index with t == t_i is the end of the tie block
        # Find where time changes:
        change = np.r_[np.flatnonzero(t_s[1:] != t_s[:-1]), len(t_s) - 1]
        # Map every position to its tie-block end index
        block_starts = np.r_[0, change[:-1] + 1]
        ev_counts = np.add.reduceat(e_s, block_starts)
        # Keep only tie blocks with >=1 event
        nz = ev_counts > 0
        strata_info.append((ix_s, block_starts[nz], change[nz], ev_counts[nz], e_s))
    return strata_info


def fast_strat_cox_breslow(strata_info, X_full, max_iter=25, tol=1e-8):
    """Exact Breslow stratified Cox PH via Newton-Raphson; returns (beta0, se0, z0, p0)."""
    p = X_full.shape[1]
    beta = np.zeros(p, dtype=np.float64)
    for _ in range(max_iter):
        grad = np.zeros(p, dtype=np.float64)
        hess = np.zeros((p, p), dtype=np.float64)
        for ix_s, b_starts, b_ends, d_k, e_s in strata_info:
            Xs = X_full[ix_s]  # (ns x p)
            eta = np.clip(Xs @ beta, -30.0, 30.0)
            w = np.exp(eta)
            # Prefix sums along descending time -> evaluated at b_ends give exact Breslow risk-set sums
            S0 = np.cumsum(w)[b_ends]  # (K,)
            S1 = np.cumsum(w[:, None] * Xs, axis=0)[b_ends]  # (K x p)
            mean_x = S1 / S0[:, None]  # (K x p)
            # Sum of X over events in each stratum
            ev_sum_x = e_s @ Xs
            grad += ev_sum_x - (d_k[:, None] * mean_x).sum(axis=0)
            # prefix sum of w * X_i X_i^T (p <= 10 so outer product is tiny)
            XX = w[:, None, None] * (Xs[:, :, None] * Xs[:, None, :])  # (ns x p x p)
            S2 = np.cumsum(XX, axis=0)[b_ends]  # (K x p x p)
            cov_k = (S2 / S0[:, None, None]) - (mean_x[:, :, None] * mean_x[:, None, :])
            hess += np.tensordot(d_k, cov_k, axes=([0], [0]))
        try:
            step = np.linalg.solve(hess + 1e-12 * np.eye(p), grad)
        except np.linalg.LinAlgError:
            return np.nan, np.nan, np.nan, np.nan
        # Step damping if large
        max_s = np.max(np.abs(step))
        if max_s > 2.0:
            step *= 2.0 / max_s
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    try:
        cov = np.linalg.inv(hess)
        se0 = float(np.sqrt(cov[0, 0]))
        b0 = float(beta[0])
        z0 = b0 / se0 if se0 > 0 else np.nan
        p0 = float(2.0 * norm.sf(abs(z0))) if np.isfinite(z0) else np.nan
        return b0, se0, z0, p0
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


def zscore_series(s):
    v = s.to_numpy(dtype=np.float64)
    mu = np.nanmean(v)
    sd = np.nanstd(v, ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return pd.Series((v - mu) / sd, index=s.index)


def fast_spearman_rows_vs_cols(mat_sigs, mat_covs):
    n_s, n_c = mat_sigs.shape[0], mat_covs.shape[0]
    out = np.full((n_s, n_c), np.nan, dtype=np.float64)
    for j in range(n_c):
        cv = mat_covs[j]
        valid = np.isfinite(cv)
        if valid.sum() < 30:
            continue
        cr = pd.Series(cv[valid]).rank().to_numpy(dtype=np.float64)
        cr -= cr.mean()
        cn = np.linalg.norm(cr)
        if cn == 0:
            continue
        sub = mat_sigs[:, valid]
        sr = np.apply_along_axis(lambda x: pd.Series(x).rank().to_numpy(dtype=np.float64), 1, sub)
        sr -= sr.mean(axis=1, keepdims=True)
        sn = np.linalg.norm(sr, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, j] = np.where(sn > 0, (sr @ cr) / (sn * cn), np.nan)
    return out


def score_signatures_on_expr(expr_df, sig_genes):
    vals = expr_df.to_numpy(dtype=np.float32)
    mu = np.nanmean(vals, axis=1, keepdims=True)
    sd = np.nanstd(vals, axis=1, ddof=1, keepdims=True)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    zvals = (vals - mu) / sd
    zvals[~np.isfinite(zvals)] = 0.0
    g2i = {g: i for i, g in enumerate(expr_df.index)}

    sig_ids = list(sig_genes.keys())
    scores = np.full((len(sig_ids), expr_df.shape[1]), np.nan, dtype=np.float64)
    for si, sid in enumerate(sig_ids):
        idxs = [g2i[g] for g in sig_genes[sid] if g in g2i]
        if len(idxs) < 2:
            idxs = [
                g2i.get(g) if g in g2i else g2i.get(g.replace(".", "-")) for g in sig_genes[sid]
            ]
            idxs = [x for x in idxs if x is not None]
        if len(idxs) >= 2:
            sc = zvals[idxs, :].mean(axis=0, dtype=np.float64)
            s_sd = np.std(sc, ddof=1)
            scores[si] = (sc - np.mean(sc)) / s_sd if s_sd > 0 else 0.0
    return pd.DataFrame(scores, index=sig_ids, columns=expr_df.columns)


def score_tide_on_expr(expr_df):
    tide_db = pd.read_pickle(TIDE_DIR / "model.pkl")
    gene_ref = pd.read_pickle(TIDE_DIR / "Gene_Ref.pkl")
    sym2ent = gene_ref["Symbol"].dropna().to_dict()
    excl_mod = tide_db["tide"]["Exclusion"]
    dysf_mod = tide_db["tide"]["Dysfunction"]
    sd_mel = tide_db["tide"]["SD"].loc["SKCM.RNASeq"]

    e = expr_df.copy()
    e.index = [sym2ent.get(str(g).upper(), np.nan) for g in e.index]
    e = e[pd.notna(e.index)].copy()
    e.index = e.index.astype(np.int64)
    e = e.groupby(level=0).mean()
    e_norm = e.sub(e.mean(axis=1), axis=0)
    out = {}
    for col in ["MDSC", "CAF", "TAM M2"]:
        v = excl_mod[col].dropna()
        common = e_norm.index.intersection(v.index)
        X = np.nan_to_num(e_norm.loc[common].to_numpy(dtype=np.float64), nan=0.0)
        y = v.loc[common].to_numpy(dtype=np.float64)
        Xm = X - X.mean(axis=0, keepdims=True)
        ym = y - y.mean()
        den = np.sqrt((Xm**2).sum(axis=0) * (ym**2).sum())
        out[f"TIDE::{col}"] = pd.Series(
            np.where(den > 0, (ym @ Xm) / den, np.nan), index=e_norm.columns
        )
    for col in ["Dysfunction", "Exclusion"]:
        v = dysf_mod[col].dropna()
        common = e_norm.index.intersection(v.index)
        X = np.nan_to_num(e_norm.loc[common].to_numpy(dtype=np.float64), nan=0.0)
        y = v.loc[common].to_numpy(dtype=np.float64)
        Xm = X - X.mean(axis=0, keepdims=True)
        ym = y - y.mean()
        den = np.sqrt((Xm**2).sum(axis=0) * (ym**2).sum())
        out[f"TIDE::{col}"] = pd.Series(
            np.where(den > 0, (ym @ Xm) / den / float(sd_mel[col]), np.nan), index=e_norm.columns
        )
    df_t = pd.DataFrame(out).T
    return df_t.apply(lambda r: (r - r.mean()) / r.std(ddof=1), axis=1)


def main():
    t0 = time.time()
    cat = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_sig = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    sig_genes = {
        s: g["gene"].astype(str).unique().tolist() for s, g in cat.groupby("sig_id", sort=False)
    }

    print("1. Loading TCGA Pan-Cancer RNA-seq (EBPlusPlusAdjustPANCAN)...", flush=True)
    surv = pd.read_table(TCGA_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp.tsv")
    surv = surv[surv["sample"].astype(str).str.endswith("-01")].copy()
    surv = surv[surv["OS"].notna() & surv["OS.time"].notna() & (surv["OS.time"] > 0)].copy()
    surv = surv.drop_duplicates("_PATIENT", keep="first").set_index("sample")

    with gzip.open(
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz", "rt"
    ) as f:
        hdr = f.readline().strip().split("\t")
    matched_samples = [c for c in hdr[1:] if c in surv.index]
    tcga = pd.read_table(
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
        usecols=[hdr[0]] + matched_samples,
        index_col=0,
        dtype={c: np.float32 for c in matched_samples},
    )
    tcga = tcga[~tcga.index.duplicated(keep="first")]

    surv_m = surv.loc[tcga.columns].copy()
    solid_mask = ~surv_m["cancer type abbreviation"].isin(HEME_EXCL)
    tcga_solid = tcga.loc[:, solid_mask]
    surv_solid = surv_m.loc[solid_mask].copy()
    print(
        f"   Loaded n={len(surv_solid)} primary solid tumors across {surv_solid['cancer type abbreviation'].nunique()} cancer types (OS events={int(surv_solid['OS'].sum())}) in {time.time() - t0:.1f}s.",
        flush=True,
    )

    thor = (
        pd.read_excel(THOR_PATH)
        .drop_duplicates("TCGA Participant Barcode")
        .set_index("TCGA Participant Barcode")
    )
    for c in [
        "Leukocyte Fraction",
        "Stromal Fraction",
        "Fraction Altered",
        "Number of Segments",
        "Proliferation",
        "Wound Healing",
        "Intratumor Heterogeneity",
        "Immune Subtype",
    ]:
        surv_solid[c] = surv_solid["_PATIENT"].map(thor[c])

    ts = time.time()
    all_mat = pd.concat(
        [score_signatures_on_expr(tcga_solid, sig_genes), score_tide_on_expr(tcga_solid)], axis=0
    )
    print(f"   Scored {len(all_mat)} signatures in {time.time() - ts:.1f}s.", flush=True)

    cov_dict = {
        "DNA_Stromal_Frac": surv_solid["Stromal Fraction"].to_numpy(dtype=np.float64),
        "DNA_Leukocyte_Frac": surv_solid["Leukocyte Fraction"].to_numpy(dtype=np.float64),
        "DNA_SCNA_FracAltered": surv_solid["Fraction Altered"].to_numpy(dtype=np.float64),
        "DNA_SCNA_nSegments": surv_solid["Number of Segments"].to_numpy(dtype=np.float64),
        "Thorsson_Proliferation": surv_solid["Proliferation"].to_numpy(dtype=np.float64),
        "RNA_Bagaev_CAF": all_mat.loc["Bagaev::CAF"].to_numpy(dtype=np.float64),
        "RNA_Bagaev_Endothelium": all_mat.loc["Bagaev::Endothelium"].to_numpy(dtype=np.float64),
        "RNA_Bagaev_Macrophages": all_mat.loc["Bagaev::Macrophages"].to_numpy(dtype=np.float64),
        "RNA_Bagaev_T_cells": all_mat.loc["Bagaev::T_cells"].to_numpy(dtype=np.float64),
        "RNA_Bagaev_B_cells": all_mat.loc["Bagaev::B_cells"].to_numpy(dtype=np.float64),
        "RNA_Bagaev_Proliferation": all_mat.loc["Bagaev::Proliferation_rate"].to_numpy(
            dtype=np.float64
        ),
        "RNA_EcoTyper_FibroS03": all_mat.loc["EcoTyper::Fibroblasts S03"].to_numpy(
            dtype=np.float64
        ),
        "RNA_EcoTyper_MacS03": all_mat.loc["EcoTyper::Monocytes/Macrophages S03"].to_numpy(
            dtype=np.float64
        ),
    }
    cov_names = list(cov_dict.keys())
    corr_tcga = fast_spearman_rows_vs_cols(
        all_mat.to_numpy(dtype=np.float64), np.vstack([cov_dict[k] for k in cov_names])
    )
    df_corr = pd.DataFrame(
        corr_tcga, index=all_mat.index, columns=[f"TCGA_rho_{k}" for k in cov_names]
    ).round(3)

    # Pre-index strata for OS, DNA-subset OS, and DSS
    time_os = surv_solid["OS.time"].to_numpy(dtype=np.float64)
    stat_os = surv_solid["OS"].to_numpy(dtype=np.int32)
    strata_os = surv_solid["cancer type abbreviation"].astype(str).to_numpy()
    st_os = prepare_strata_index(time_os, stat_os, strata_os)

    donor_cols = [
        "Bagaev::CAF",
        "Bagaev::Endothelium",
        "Bagaev::Macrophages",
        "Bagaev::T_cells",
        "Bagaev::Proliferation_rate",
    ]
    X_donor = np.column_stack([all_mat.loc[c].to_numpy(dtype=np.float64) for c in donor_cols])

    dna_df = pd.DataFrame(
        {
            "Stromal": zscore_series(surv_solid["Stromal Fraction"]),
            "Leuko": zscore_series(surv_solid["Leukocyte Fraction"]),
            "SCNA": zscore_series(surv_solid["Fraction Altered"]),
            "Prolif": zscore_series(surv_solid["Proliferation"]),
        }
    )
    dna_valid = dna_df.notna().all(axis=1).to_numpy()
    X_dna = dna_df.loc[dna_valid].to_numpy(dtype=np.float64)
    X_comb_dna = np.column_stack([X_donor[dna_valid], X_dna[:, :3]])
    st_dna = prepare_strata_index(time_os[dna_valid], stat_os[dna_valid], strata_os[dna_valid])

    dss_v = (
        surv_solid["DSS"].notna() & surv_solid["DSS.time"].notna() & (surv_solid["DSS.time"] > 0)
    ).to_numpy()
    st_dss = prepare_strata_index(
        surv_solid.loc[dss_v, "DSS.time"].to_numpy(dtype=np.float64),
        surv_solid.loc[dss_v, "DSS"].to_numpy(dtype=np.int32),
        strata_os[dss_v],
    )
    X_donor_dss = X_donor[dss_v]

    # Exact verification against statsmodels.PHReg(ties='breslow') on 2 representative signatures
    test_x = all_mat.loc["EcoTyper::Monocytes/Macrophages S06"].to_numpy(dtype=np.float64)
    test_X1 = np.column_stack([test_x, X_donor])
    b_fast, se_fast, z_fast, _ = fast_strat_cox_breslow(st_os, test_X1)
    ref_fit = PHReg(time_os, test_X1, status=stat_os, strata=strata_os, ties="breslow").fit()
    err_b = abs(b_fast - float(ref_fit.params[0]))
    err_z = abs(z_fast - float(ref_fit.tvalues[0]))
    print(
        f"2. Exact Breslow Stratified Cox solver cross-checked vs statsmodels.PHReg: |dBeta|={err_b:.2e}, |dZ|={err_z:.2e}!",
        flush=True,
    )
    assert err_z < 1e-4, f"Mismatch vs statsmodels PHReg: {err_z}"

    tc = time.time()
    cox_rows = []
    for sid in all_mat.index:
        x = all_mat.loc[sid].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all() or np.std(x) < 1e-6:
            continue
        b0, _, z0, p0 = fast_strat_cox_breslow(st_os, x[:, None])
        if sid in donor_cols:
            other_idx = [i for i, c in enumerate(donor_cols) if c != sid]
            X1 = np.column_stack([x, X_donor[:, other_idx]])
            X1_dss = np.column_stack([x[dss_v], X_donor_dss[:, other_idx]])
            X3 = np.column_stack([x[dna_valid], X_donor[dna_valid][:, other_idx], X_dna[:, :3]])
        else:
            X1 = np.column_stack([x, X_donor])
            X1_dss = np.column_stack([x[dss_v], X_donor_dss])
            X3 = np.column_stack([x[dna_valid], X_comb_dna])

        b1, _, z1, p1 = fast_strat_cox_breslow(st_os, X1)
        b2, _, z2, p2 = fast_strat_cox_breslow(st_dna, np.column_stack([x[dna_valid], X_dna]))
        b3, _, z3, p3 = fast_strat_cox_breslow(st_dna, X3)
        _, _, z0_dss, _ = fast_strat_cox_breslow(st_dss, x[dss_v][:, None])
        _, _, z1_dss, _ = fast_strat_cox_breslow(st_dss, X1_dss)

        if sid in meta_sig.index:
            m = meta_sig.loc[sid]
            lib, lg, par, sct, ec = (
                m["library"],
                m["library_group"],
                m["named_parent"],
                bool(m["strict_cell_type"]),
                ("" if pd.isna(m["ecotype"]) else str(m["ecotype"])),
            )
        else:
            lib, lg, par, sct, ec = (
                "TIDE_2018_Official",
                "Group4_ClassicBulk",
                (
                    "myeloid"
                    if ("MDSC" in sid or "TAM" in sid)
                    else ("stroma" if "CAF" in sid else "T_NK")
                ),
                True,
                "",
            )

        sig_uni = abs(z0) > 1.96 if np.isfinite(z0) else False
        sig_adj = abs(z1) > 1.96 if np.isfinite(z1) else False
        sign_flip = (z0 * z1 < 0) if (np.isfinite(z0) and np.isfinite(z1)) else False
        att_pct = (
            (1.0 - (abs(z1) / abs(z0))) * 100.0
            if (np.isfinite(z0) and np.isfinite(z1) and abs(z0) > 0.5)
            else np.nan
        )

        cox_rows.append(
            dict(
                sig_id=sid,
                library=lib,
                library_group=lg,
                named_parent=par,
                strict_cell_type=sct,
                ecotype=ec,
                n_tcga_solid=len(surv_solid),
                n_tcga_dna=int(dna_valid.sum()),
                OS_beta_uni=round(b0, 4),
                OS_Z_uni=round(z0, 2),
                OS_P_uni=p0,
                OS_beta_donorAdj=round(b1, 4),
                OS_Z_donorAdj=round(z1, 2),
                OS_P_donorAdj=p1,
                OS_Z_dnaSCNA_Adj=round(z2, 2),
                OS_Z_fullAdj=round(z3, 2),
                DSS_Z_uni=round(z0_dss, 2),
                DSS_Z_donorAdj=round(z1_dss, 2),
                OS_sig_uni=sig_uni,
                OS_sig_donorAdj=sig_adj,
                OS_lost_sig_or_flipped=(sig_uni and ((not sig_adj) or sign_flip)),
                OS_sign_flipped=sign_flip,
                OS_Z_attenuation_pct=round(att_pct, 1) if np.isfinite(att_pct) else np.nan,
            )
        )

    df_cox = pd.DataFrame(cox_rows).set_index("sig_id").join(df_corr).reset_index()
    df_cox.to_csv(CAT_DIR / "v8_tcga_pancan_cox_reattribution_527sigs.tsv", sep="\t", index=False)
    print(
        f"   Finished ALL {len(df_cox)} signatures x 6 stratified Cox models ({len(df_cox) * 6:,} fits!) in {time.time() - tc:.1f}s!",
        flush=True,
    )

    print(
        "3. Auditing IMvigor210 (n=348) bulk donor correlations across all 527 signatures...",
        flush=True,
    )
    imv = (
        pd.read_table(IMV_PATH)
        .dropna(subset=["symbol"])
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    imv_cnt = imv.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
    imv_all = pd.concat(
        [score_signatures_on_expr(imv_log, sig_genes), score_tide_on_expr(imv_log)], axis=0
    )
    imv_anchors = [
        "Bagaev::CAF",
        "Bagaev::Endothelium",
        "Bagaev::Macrophages",
        "Bagaev::T_cells",
        "Bagaev::B_cells",
        "Bagaev::Proliferation_rate",
        "Bagaev::Neutrophil_signature",
    ]
    imv_corr = fast_spearman_rows_vs_cols(
        imv_all.to_numpy(dtype=np.float64), imv_all.loc[imv_anchors].to_numpy(dtype=np.float64)
    )
    df_imv = (
        pd.DataFrame(
            imv_corr,
            index=imv_all.index,
            columns=[f"IMv_rho_{c.split('::')[1]}" for c in imv_anchors],
        )
        .round(3)
        .reset_index()
        .rename(columns={"index": "sig_id"})
    )
    df_imv.to_csv(CAT_DIR / "v8_imvigor210_527sigs_donor_correlations.tsv", sep="\t", index=False)

    print("\nTCGA survival models")
    sig_u = df_cox[df_cox["OS_sig_uni"]].copy()
    lib_cox = (
        sig_u.groupby(["library_group", "library"])
        .agg(
            n_uni_sig=("sig_id", "count"),
            n_lost_or_flip=("OS_lost_sig_or_flipped", "sum"),
            pct_lost_or_flip=("OS_lost_sig_or_flipped", lambda x: round(100.0 * x.mean(), 1)),
            n_sign_flip=("OS_sign_flipped", "sum"),
            med_absZ_uni=("OS_Z_uni", lambda x: round(float(np.median(np.abs(x))), 2)),
            med_absZ_donorAdj=("OS_Z_donorAdj", lambda x: round(float(np.median(np.abs(x))), 2)),
            med_absZ_dnaAdj=("OS_Z_dnaSCNA_Adj", lambda x: round(float(np.median(np.abs(x))), 2)),
        )
        .reset_index()
    )
    print(lib_cox.to_string(index=False), flush=True)

    print("\nExamples before and after covariate adjustment")
    flagship = [
        "EcoTyper::Monocytes/Macrophages S06",
        "EcoTyper::Dendritic cells S08",
        "EcoTyper::Mast cells S05",
        "EcoTyper::NK cells S03",
        "EcoTyper::Neutrophils S03",
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Monocytes/Macrophages S08",
        "EcoTyper::Plasma cells S06",
        "EcoTyper::Fibroblasts S04",
        "EcoTyper::Endothelial cells S04",
        "EcoTyper::Fibroblasts S05",
        "EcoTyper::B cells S04",
        "EcoTyper::Plasma cells S03",
        "EcoTyper::CD8 T cells S02",
        "EcoTyper::CD8 T cells S03",
        "EcoTyper::B cells S01",
        "EcoTyper::Fibroblasts S03",
        "SpatialEcoTyper2026::SE1_consensus",
        "SpatialEcoTyper2026::SE6_consensus",
        "SpatialEcoTyper2026::SE7_consensus",
        "SpatialEcoTyper2026::SE8_consensus",
        "WuCell2024::HLA-DR+CD74+_top20",
        "WuCell2024::VEGFA+SPP1+_top20",
        "Salcher::TRN_38 (Table S4)",
        "TangCell2023::CD56dimCD16hi-c6-DNAJB1_top50",
        "YangCell2024::c09_ABC_FGR",
        "YangCell2024::c06_Bm_stress-response",
        "TIDE::MDSC",
        "TIDE::CAF",
        "TIDE::TAM M2",
        "TIDE::Exclusion",
        "TIDE::Dysfunction",
        "Bagaev::T_cells",
        "Bagaev::B_cells",
        "Bagaev::CAF",
        "Danaher2017::CD8_T_cells",
        "Danaher2017::B_cells",
    ]
    sub_f = df_cox[df_cox["sig_id"].isin(flagship)].copy()
    sub_f["ord"] = sub_f["sig_id"].map({s: i for i, s in enumerate(flagship)})
    sub_f = sub_f.sort_values("ord")
    cols_show = [
        "sig_id",
        "ecotype",
        "OS_Z_uni",
        "OS_Z_donorAdj",
        "OS_Z_dnaSCNA_Adj",
        "OS_Z_fullAdj",
        "DSS_Z_uni",
        "DSS_Z_donorAdj",
        "TCGA_rho_DNA_SCNA_FracAltered",
        "TCGA_rho_RNA_Bagaev_CAF",
        "TCGA_rho_RNA_Bagaev_Proliferation",
    ]
    print(sub_f[cols_show].to_string(index=False), flush=True)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
