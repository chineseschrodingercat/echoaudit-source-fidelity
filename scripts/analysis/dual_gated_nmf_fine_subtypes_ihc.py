"""Evaluate Dual-Gated EchoPurge-NMF across five cohorts, 6,000-step
BayesPrism MCMC diagnostics, fine 12-cell-type bladder LOPO BayesPrism,
and disaggregated IMvigor210 CD8 IHC and response benchmarks.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import gzip
from pathlib import Path
import re
import sys
import time

import numba
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import (
    ROOT,
    DATA,
    DEPMAP,
    ECO_W_DIR,
    CAT_DIR,
    OUT_DIR,
    NON_CARC,
    load_46_tumors,
    _scale_rows_r,
    _nmf_predict_scaled,
    _avg_fc,
)
from echopurge_loco_ablation import load_depmap_split, build_training_reference
from bayesprism_native_and_controls import (
    LIN6,
    CT_TO_PAR,
    PDX_PATH,
    VER_DIR,
    V2_DIR,
    norm_to_one_bayesprism,
    optimize_psi_map_exact,
    split_chain_rhat_ess,
    strict_echopurge_genes,
    load_ecotyper69_specs,
    _nmf_30boot_flexible_worker,
)
from fixed_truth_baselines_spatial_cox import (
    IMV_PATH,
    IMV_CLIN_PATH,
    bootstrap_auc_ci,
    delong_paired_test,
    fast_strat_cox_full,
    filter_by_method,
)
from tcga_nonparent_cox import prepare_strata_index

N_WORKERS = 12
BLADDER_DIR = DATA / "sc_4cancer" / "bladder_pre"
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


# Numba-exact native BayesPrism Gibbs sampler (10-15x speedup, exact math)


@numba.njit(cache=True)
def _gibbs_core_numba(X_nz, phi_nz, alpha, chain_len, burn_in, thin, seed, return_Z):
    np.random.seed(seed)
    K, G_nz = phi_nz.shape
    n_keep = (chain_len - burn_in + thin - 1) // thin
    theta = np.full(K, 1.0 / K, dtype=np.float64)
    theta_draws = np.empty((n_keep, K), dtype=np.float64)
    Z_sum = np.zeros((K, G_nz), dtype=np.float64)
    Z_nk = np.empty(K, dtype=np.float64)
    p = np.empty((K, G_nz), dtype=np.float64)
    draw_ptr = 0

    for it in range(1, chain_len + 1):
        # Compute posterior multinomial probabilities p[k, g] proportional to phi[k, g] * theta[k]
        for g in range(G_nz):
            ps = 0.0
            for k in range(K):
                v = phi_nz[k, g] * theta[k]
                p[k, g] = v
                ps += v
            if ps > 0.0:
                inv_ps = 1.0 / ps
                for k in range(K):
                    p[k, g] *= inv_ps
            else:
                inv_k = 1.0 / K
                for k in range(K):
                    p[k, g] = inv_k

        for k in range(K):
            Z_nk[k] = 0.0

        keep_now = (it > burn_in) and (((it - burn_in - 1) % thin) == 0)

        for g in range(G_nz):
            rem_n = X_nz[g]
            rem_p = 1.0
            for k in range(K - 1):
                if rem_n <= 0:
                    d = 0
                else:
                    pk = p[k, g] / rem_p if rem_p > 1e-300 else 0.0
                    if pk < 0.0:
                        pk = 0.0
                    elif pk > 1.0:
                        pk = 1.0
                    d = np.random.binomial(rem_n, pk)
                    rem_n -= d
                rem_p -= p[k, g]
                Z_nk[k] += d
                if keep_now and return_Z:
                    Z_sum[k, g] += d
            Z_nk[K - 1] += rem_n
            if keep_now and return_Z:
                Z_sum[K - 1, g] += rem_n

        # Sample theta ~ Dirichlet(Z_nk + alpha) via independent Gamma(shape, 1) draws
        gam_sum = 0.0
        for k in range(K):
            gv = np.random.gamma(Z_nk[k] + alpha, 1.0)
            theta[k] = gv
            gam_sum += gv
        if gam_sum > 0.0:
            inv_g = 1.0 / gam_sum
            for k in range(K):
                theta[k] *= inv_g
        else:
            for k in range(K):
                theta[k] = 1.0 / K

        if keep_now and draw_ptr < n_keep:
            for k in range(K):
                theta_draws[draw_ptr, k] = theta[k]
            draw_ptr += 1

    return Z_sum, theta_draws[:draw_ptr]


def bayesprism_gibbs_numba(
    X_n, phi, alpha=1.0, chain_len=6000, burn_in=3000, thin=5, seed=42, return_Z=True
):
    K, G = phi.shape
    X_int = np.maximum(np.rint(X_n), 0).astype(np.int64)
    nz = X_int > 0
    X_nz = np.ascontiguousarray(X_int[nz], dtype=np.int64)
    phi_nz = np.ascontiguousarray(phi[:, nz], dtype=np.float64)
    Z_sum, theta_draws = _gibbs_core_numba(
        X_nz,
        phi_nz,
        float(alpha),
        int(chain_len),
        int(burn_in),
        int(thin),
        int(seed),
        bool(return_Z),
    )
    theta_mean = theta_draws.mean(axis=0)
    rhat_max, ess_med = split_chain_rhat_ess(theta_draws)
    if return_Z:
        Z_full = np.zeros((G, K), dtype=np.float64)
        Z_full[nz, :] = (Z_sum / max(len(theta_draws), 1)).T
    else:
        Z_full = None
    return Z_full, theta_mean, rhat_max, ess_med


def _nb_s1_worker(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    nm, X_n, phi, cl, bi, th, seed = args
    Z1, t1, rh1, ess1 = bayesprism_gibbs_numba(X_n, phi, 1.0, cl, bi, th, seed, return_Z=True)
    return nm, Z1, t1, rh1, ess1


def _nb_s2_worker(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    nm, X_n, phi_upd, cl, bi, th, seed, ret_z = args
    Z2, t2, rh2, ess2 = bayesprism_gibbs_numba(X_n, phi_upd, 1.0, cl, bi, th, seed, return_Z=ret_z)
    return nm, Z2, t2, rh2, ess2


def sample_bayesprism_cohort(
    names,
    X_list,
    phi,
    mal_idx,
    chain_len=6000,
    burn_in=3000,
    thin=5,
    seed_base=100,
    ex=None,
    return_Z2=False,
):
    """Exact two-stage BayesPrism with MCMC (6000/3000/5, MAP sigma=2)."""
    K = phi.shape[0]
    env_idx = [k for k in range(K) if k != mal_idx]
    tasks1 = [
        (nm, X_n, phi, chain_len, burn_in, thin, seed_base + i)
        for i, (nm, X_n) in enumerate(zip(names, X_list))
    ]
    res1 = (
        list(ex.map(_nb_s1_worker, tasks1))
        if ex is not None
        else [_nb_s1_worker(t) for t in tasks1]
    )

    Z1_map = {nm: Z1 for nm, Z1, _, _, _ in res1}
    th1_map = {nm: t1 for nm, _, t1, _, _ in res1}
    diag1 = {nm: (rh, ess) for nm, _, _, rh, ess in res1}

    Z_gt_env = np.zeros((phi.shape[1], len(env_idx)), dtype=np.float64)
    for nm in names:
        Z_gt_env += Z1_map[nm][:, env_idx]
    psi_env, _ = optimize_psi_map_exact(phi[env_idx, :], Z_gt_env, sigma=2.0)

    tasks2 = []
    for i, (nm, X_n) in enumerate(zip(names, X_list)):
        phi_upd = np.empty_like(phi)
        phi_upd[mal_idx] = norm_to_one_bayesprism(Z1_map[nm][:, mal_idx], pseudo_min=1e-8)
        for ei, k in enumerate(env_idx):
            phi_upd[k] = psi_env[ei]
        tasks2.append((nm, X_n, phi_upd, chain_len, burn_in, thin, seed_base + 5000 + i, return_Z2))

    res2 = (
        list(ex.map(_nb_s2_worker, tasks2))
        if ex is not None
        else [_nb_s2_worker(t) for t in tasks2]
    )
    Z2_map = {nm: Z2 for nm, Z2, _, _, _ in res2}
    thf_map = {nm: t2 for nm, _, t2, _, _ in res2}
    diag2 = {nm: (rh, ess) for nm, _, _, rh, ess in res2}
    return Z1_map, th1_map, Z2_map, thf_map, psi_env, diag1, diag2


# converged BayesPrism (Rhat < 1.03) + deconvolution-gated EchoPurge-NMF


def run_gated_recovery(samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train, ex):
    t0 = time.time()
    print("BayesPrism long-chain runs and gated recovery", flush=True)

    # Warm-up Numba jit before launching workers
    _w_phi = np.full((6, 20), 1.0 / 20.0)
    _w_x = np.full(20, 50.0)
    bayesprism_gibbs_numba(_w_x, _w_phi, 1.0, 200, 100, 2, 1, True)

    mal_idx = LIN6.index("epithelial")
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    cat_genes = set(cat_df["gene"].astype(str).unique())
    bp_genes = sorted((set(common_g) & cat_genes) & set(expr_dm.index))
    gidx_bp = pd.Index(bp_genes)
    g2i = {g: i for i, g in enumerate(bp_genes)}

    all_keys = sorted(samples_all.keys())
    cohorts = sorted(set(k[0] for k in all_keys))

    def build_phi(train_keys):
        tot = np.zeros((6, len(bp_genes)), dtype=np.float64)
        for k in train_keys:
            co, _ = k
            gi_s, mat, lsum = samples_all[k]
            pos = gi_s.get_indexer(gidx_bp)
            for li in range(6):
                if co == "Melanoma" and LIN6[li] == "Neutrophil":
                    continue
                if lsum[li] > 0:
                    tot[li] += mat[li, pos] / lsum[li] * 1e6
        return np.vstack([norm_to_one_bayesprism(tot[li], pseudo_min=1e-8) for li in range(6)])

    phi_all4 = build_phi(all_keys)
    phi_no_crc = build_phi([k for k in all_keys if k[0] != "CRC"])

    # 1A: Converged Native BayesPrism (6000/3000/5) on 46 LOCO Tumors + 100 DepMap
    Z1_46, th1_46, thf_46 = {}, {}, {}
    truth_theta, truth_lin_cpm, truth_lin_lib, bulk_cpm = {}, {}, {}, {}
    diag_rows = []
    for ci, co in enumerate(cohorts):
        tr_keys = [k for k in all_keys if k[0] != co]
        te_keys = [k for k in all_keys if k[0] == co]
        phi_co = build_phi(tr_keys)
        names_co, X_co = [], []
        for k in te_keys:
            nm = f"{co}::{k[1]}"
            gi_s, mat, _ = samples_all[k]
            mat6 = mat[:6, gi_s.get_indexer(gidx_bp)]
            bc = mat6.sum(axis=0)
            t_lib = mat6.sum(axis=1)
            truth_theta[nm] = t_lib / max(t_lib.sum(), 1.0)
            truth_lin_lib[nm] = t_lib
            truth_lin_cpm[nm] = np.where(
                t_lib[:, None] > 0, mat6 / np.maximum(t_lib[:, None], 1.0) * 1e6, 0.0
            )
            bulk_cpm[nm] = bc / max(bc.sum(), 1.0) * 1e6
            names_co.append(nm)
            X_co.append(bc * min(1.0, 200000.0 / max(bc.sum(), 1.0)))

        z1, t1, _, tf, _, d1, d2 = sample_bayesprism_cohort(
            names_co,
            X_co,
            phi_co,
            mal_idx,
            chain_len=6000,
            burn_in=3000,
            thin=5,
            seed_base=1000 + ci * 100,
            ex=ex,
        )
        Z1_46.update(z1)
        th1_46.update(t1)
        thf_46.update(tf)
        for nm in names_co:
            diag_rows.append(
                dict(
                    Cohort=co,
                    Sample=nm,
                    S1_Rhat=round(d1[nm][0], 4),
                    S1_ESS=round(d1[nm][1], 1),
                    S2_Rhat=round(d2[nm][0], 4),
                    S2_ESS=round(d2[nm][1], 1),
                )
            )

    # 100 DepMap pure carcinoma (6000 steps with burn-in 3000 and thinning 5)
    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    carc_ids = [
        c
        for c in expr_dm.columns
        if c in models.index and models.loc[c, "OncotreeLineage"] not in NON_CARC
    ]
    rng = np.random.default_rng(42)
    dm100_ids = sorted(rng.choice(carc_ids, size=100, replace=False))
    dm_mat_tpm = np.maximum(
        np.power(2.0, expr_dm.loc[bp_genes, dm100_ids].to_numpy(dtype=np.float64)) - 1.0, 0.0
    )
    dm_X_list = [dm_mat_tpm[:, j] / max(dm_mat_tpm[:, j].sum(), 1.0) * 200000.0 for j in range(100)]
    _, dm_t1, _, dm_tf, _, dm_d1, dm_d2 = sample_bayesprism_cohort(
        dm100_ids,
        dm_X_list,
        phi_all4,
        mal_idx,
        chain_len=6000,
        burn_in=3000,
        thin=5,
        seed_base=9000,
        ex=ex,
    )
    for nm in dm100_ids:
        diag_rows.append(
            dict(
                Cohort="DepMap100_PureCarc",
                Sample=nm,
                S1_Rhat=round(dm_d1[nm][0], 4),
                S1_ESS=round(dm_d1[nm][1], 1),
                S2_Rhat=round(dm_d2[nm][0], 4),
                S2_ESS=round(dm_d2[nm][1], 1),
            )
        )

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(V2_DIR / "v15_bayesprism_6000_mcmc_diagnostics.tsv", sep="\t", index=False)
    for lbl, sub_d in [
        ("46 Real Tumors", diag_df[diag_df["Cohort"] != "DepMap100_PureCarc"]),
        ("100 DepMap", diag_df[diag_df["Cohort"] == "DepMap100_PureCarc"]),
    ]:
        print(
            f"MCMC (6000/3000/5) [{lbl}, n={len(sub_d)}]: "
            f"S1 med Rhat={sub_d['S1_Rhat'].median():.4f} (q90={sub_d['S1_Rhat'].quantile(0.9):.4f}, med ESS={sub_d['S1_ESS'].median():.1f}); "
            f"S2 med Rhat={sub_d['S2_Rhat'].median():.4f} (q90={sub_d['S2_Rhat'].quantile(0.9):.4f}, med ESS={sub_d['S2_ESS'].median():.1f})",
            flush=True,
        )

    # Compare 6000 steps with burn-in 3000 and thinning 5 vs v13 1000/500/2 proportion accuracy
    tum_names = sorted(thf_46.keys())
    prop_rows = []
    for li, ln in enumerate(LIN6):
        y_t = np.array([truth_theta[nm][li] for nm in tum_names])
        y_p1 = np.array([th1_46[nm][li] for nm in tum_names])
        y_pf = np.array([thf_46[nm][li] for nm in tum_names])
        dm_pf = np.array([dm_tf[nm][li] for nm in dm100_ids])
        prop_rows.append(
            dict(
                Lineage=ln,
                Tumors46_S1_rho=round(float(spearmanr(y_t, y_p1).statistic), 4),
                Tumors46_S2_thetaf_rho=round(float(spearmanr(y_t, y_pf).statistic), 4),
                Tumors46_S2_thetaf_MAE=round(float(np.mean(np.abs(y_t - y_pf))), 4),
                Tumors46_S2_q75=round(float(np.quantile(y_pf, 0.75)), 4),
                DepMap100_S2_med=round(float(np.median(dm_pf)), 4),
                DepMap100_S2_q75=round(float(np.quantile(dm_pf, 0.75)), 4),
                DepMap100_S2_q90=round(float(np.quantile(dm_pf, 0.90)), 4),
            )
        )
    prop_df = pd.DataFrame(prop_rows)
    prop_df.to_csv(V2_DIR / "v15_bayesprism_coarse_proportions.tsv", sep="\t", index=False)
    print("\nCoarse proportions after 6,000 iterations")
    print(prop_df.to_string(index=False), flush=True)

    # 1B: Stage-1 BayesPrism theta_f Lineage-Presence Gate across all 6 Cohorts
    # Pre-specified biologically principled presence gate (well above zero-TME floor & below intact primary tumors):
    #   tau_q75 = 0.025 for major compartments (T_NK, myeloid, B, stroma); 0.010 for rare Neutrophil
    TAU_GATE = {
        "T_NK": 0.025,
        "myeloid": 0.025,
        "B": 0.025,
        "stroma": 0.025,
        "Neutrophil": 0.010,
        "epithelial": 0.0,
    }

    # Prepare PDX GSE183187 (n=93)
    pdx_raw = pd.read_table(PDX_PATH)
    gcol = pdx_raw.columns[0]
    pdx_num = (
        pdx_raw.dropna(subset=[gcol])
        .set_index(gcol)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .groupby(level=0, sort=False)
        .sum()
    )
    pdx_cpm = pdx_num.div(pdx_num.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0) * 1e6
    pdx_log = np.log2(pdx_cpm + 1.0)
    pdx_bp_mat = pdx_num.reindex(bp_genes).fillna(0.0).to_numpy(dtype=np.float64)
    pdx_names = list(pdx_num.columns)
    pdx_X_list = [
        pdx_bp_mat[:, j] / max(pdx_bp_mat[:, j].sum(), 1.0) * 200000.0
        for j in range(len(pdx_names))
    ]
    _, _, _, pdx_tf, _, _, _ = sample_bayesprism_cohort(
        pdx_names,
        pdx_X_list,
        phi_all4,
        mal_idx,
        chain_len=3000,
        burn_in=1500,
        thin=3,
        seed_base=11000,
        ex=ex,
    )

    # Prepare IMvigor210 (n=348 real urothelial bulk tumors)
    imv = (
        pd.read_table(IMV_PATH)
        .dropna(subset=["symbol"])
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    imv_cnt = imv.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
    imv_bp_mat = imv_cnt.reindex(bp_genes).fillna(0.0).to_numpy(dtype=np.float64)
    imv_names = list(imv_cnt.columns)
    imv_X_list = [
        imv_bp_mat[:, j] / max(imv_bp_mat[:, j].sum(), 1.0) * 200000.0
        for j in range(len(imv_names))
    ]
    _, _, _, imv_tf, _, _, _ = sample_bayesprism_cohort(
        imv_names,
        imv_X_list,
        phi_all4,
        mal_idx,
        chain_len=2000,
        burn_in=1000,
        thin=2,
        seed_base=13000,
        ex=ex,
    )

    # Prepare 5 Lineage-Ablated 46-Tumor Cohorts (using strict held-out cancer-fold phi_co)
    gidx_c = pd.Index(common_g)
    tum_mats = np.zeros((len(all_keys), 7, len(common_g)), dtype=np.float64)
    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        tum_mats[ti] = mat[:, gi_s.get_indexer(gidx_c)]
    bp_in_c = gidx_c.get_indexer(gidx_bp)

    ablated_tf = {}  # ablated_tf[ablated_ln] -> array (46,) of Stage-2 theta_f[ablated_ln]
    for li, ln in enumerate(LIN6):
        if ln == "epithelial":
            continue
        keep_l = [j for j in range(7) if j != li]
        ab_bp_all = tum_mats[:, keep_l, :][:, :, bp_in_c].sum(axis=1)  # (46, G_bp)
        tf_vals = []
        for ci, co in enumerate(cohorts):
            tr_keys = [k for k in all_keys if k[0] != co]
            te_idxs = [ti for ti, k in enumerate(all_keys) if k[0] == co]
            phi_co = build_phi(tr_keys)
            nms_c = [f"{co}::{all_keys[ti][1]}" for ti in te_idxs]
            Xs_c = [
                ab_bp_all[ti] * min(1.0, 200000.0 / max(ab_bp_all[ti].sum(), 1.0)) for ti in te_idxs
            ]
            _, _, _, tf_c, _, _, _ = sample_bayesprism_cohort(
                nms_c,
                Xs_c,
                phi_co,
                mal_idx,
                chain_len=2000,
                burn_in=1000,
                thin=2,
                seed_base=15000 + li * 500 + ci * 50,
                ex=ex,
            )
            tf_vals.extend([tf_c[nm][li] for nm in nms_c])
        ablated_tf[ln] = np.array(tf_vals)

    # Inspect Stage-1 Gate q75(theta_f) across all 5 cohorts
    gate_rows = []
    for li, ln in enumerate(LIN6):
        if ln == "epithelial":
            continue
        d_dm = np.array([dm_tf[nm][li] for nm in dm100_ids])
        d_pdx = np.array([pdx_tf[nm][li] for nm in pdx_names])
        d_ab = ablated_tf[ln]
        d_int = np.array([thf_46[nm][li] for nm in tum_names])
        d_imv = np.array([imv_tf[nm][li] for nm in imv_names])
        tau = TAU_GATE[ln]
        gate_rows.append(
            dict(
                Lineage=ln,
                Tau_q75=tau,
                DepMap100_q75=round(float(np.quantile(d_dm, 0.75)), 4),
                DepMap100_Pass=bool(np.quantile(d_dm, 0.75) >= tau),
                PDX93_q75=round(float(np.quantile(d_pdx, 0.75)), 4),
                PDX93_Pass=bool(np.quantile(d_pdx, 0.75) >= tau),
                Ablated46_q75=round(float(np.quantile(d_ab, 0.75)), 4),
                Ablated46_Pass=bool(np.quantile(d_ab, 0.75) >= tau),
                Intact46_q75=round(float(np.quantile(d_int, 0.75)), 4),
                Intact46_Pass=bool(np.quantile(d_int, 0.75) >= tau),
                IMvigor348_q75=round(float(np.quantile(d_imv, 0.75)), 4),
                IMvigor348_Pass=bool(np.quantile(d_imv, 0.75) >= tau),
            )
        )
    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(V2_DIR / "v15_deconv_gate_thetaf_across_5cohorts.tsv", sep="\t", index=False)
    print("\nLineage eligibility based on final fractions")
    print(gate_df.to_string(index=False), flush=True)

    # Also run 30-bootstrap EcoTyper/EchoPurge-NMF on IMvigor210 (n=348) so we have all 5 cohorts side by side
    tr_no_crc = {k: v for k, v in samples_all.items() if k[0] != "CRC"}
    crc_ref_df, _ = build_training_reference(tr_no_crc, expr_dm, dm_train_ids, gene_cis_rho_train)
    specs = load_ecotyper69_specs(crc_ref_df)
    tasks_imv = []
    for sp in specs:
        raw_sub = imv_log.reindex(sp["genes"]).fillna(0.0).to_numpy(dtype=np.float64)
        for mode in ["orig", "floor_only", "echopurge_floor"]:
            km = sp["keep_mask"] if mode == "echopurge_floor" else None
            tasks_imv.append(
                (
                    sp["ct"],
                    mode,
                    "IMvigor210_n348",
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
    df_imv_nmf = pd.DataFrame(
        [r for sub in ex.map(_nmf_30boot_flexible_worker, tasks_imv) for r in sub]
    )
    df_imv_nmf["is_non_epi"] = df_imv_nmf["CellType"] != "Epithelial.cells"
    df_imv_nmf.to_csv(V2_DIR / "v15_imvigor210_n348_ecotyper69_nmf_qc.tsv", sep="\t", index=False)

    # Combine all 5 cohorts (DepMap899, PDX93, Ablated46, Intact46, IMvigor348) under all 4 methods
    df_dm899 = pd.read_table(V2_DIR / "v13_depmap899_block_permutation_null_comparison.tsv")
    df_pdx = pd.read_table(V2_DIR / "v13_pdx_gse183187_ecotyper69_qc.tsv")
    df_ab_int = pd.read_table(V2_DIR / "v13_real46_lineage_ablated_vs_intact_ecotyper69.tsv")
    # Also run floor_only on DepMap899? Already have v10/v13 -> wait check if DepMap899 has echopurge_floor in df_dm899
    # In v13 df_dm899, echopurge_floor was run under chr_arm_block; let's run row_indep echopurge_floor & floor_only on DepMap899 (fast ~3s)
    carc899_ids = [
        c
        for c in expr_dm.columns
        if c in models.index and models.loc[c, "OncotreeLineage"] not in NON_CARC
    ]
    dm899 = expr_dm.loc[:, carc899_ids]
    tasks_dm = []
    for sp in specs:
        raw_sub = dm899.reindex(sp["genes"]).fillna(0.0).to_numpy(dtype=np.float64)
        for mode in ["orig", "floor_only", "echopurge_floor"]:
            km = sp["keep_mask"] if mode == "echopurge_floor" else None
            tasks_dm.append(
                (
                    sp["ct"],
                    mode,
                    "DepMap899_PureCarc",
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
    df_dm_all = pd.DataFrame(
        [r for sub in ex.map(_nmf_30boot_flexible_worker, tasks_dm) for r in sub]
    )
    df_dm_all["is_non_epi"] = df_dm_all["CellType"] != "Epithelial.cells"
    df_dm_all.to_csv(V2_DIR / "v15_depmap899_ecotyper69_nmf_qc.tsv", sep="\t", index=False)

    gate_lookup = gate_df.set_index("Lineage")
    cohort_dfs = [
        ("DepMap_PureCarc_n899", "Negative_Control_ZeroTME", df_dm_all, "DepMap100_Pass"),
        ("PDX_InVivo_GSE183187_n93", "Negative_Control_InVivoPDX", df_pdx, "PDX93_Pass"),
        (
            "Real46_TargetLineageAblated",
            "Negative_Control_InDistAblated",
            df_ab_int[df_ab_int["Cohort"] == "Real46Tumors_TargetLineageAblated"],
            "Ablated46_Pass",
        ),
        (
            "Real46_IntactPrimaryTumors",
            "Positive_Control_Intact",
            df_ab_int[df_ab_int["Cohort"] == "Real46Tumors_Intact"],
            "Intact46_Pass",
        ),
        (
            "IMvigor210_Urothelial_n348",
            "Positive_Control_ClinicalBulk",
            df_imv_nmf,
            "IMvigor348_Pass",
        ),
    ]
    sum5_rows = []
    for cname, ctype, df_c, gcol_name in cohort_dfs:
        ne = df_c[df_c["CellType"] != "Epithelial.cells"].copy()
        ne["Parent"] = ne["CellType"].map(CT_TO_PAR)
        for mode_lbl, mode_key, apply_gate in [
            ("1_Original_EcoTyper", "orig", False),
            ("2_FloorAware_Only", "floor_only", False),
            ("3_EchoPurge_NMF_Ungated", "echopurge_floor", False),
            ("4_DeconvGated_EchoPurge_NMF", "echopurge_floor", True),
        ]:
            sub = ne[ne["Mode"] == mode_key].copy()
            if apply_gate:
                sub["Gate_Pass"] = sub["Parent"].map(lambda p: bool(gate_lookup.loc[p, gcol_name]))
                sub["Final_Pass"] = sub["Pass_QC"] & sub["Gate_Pass"]
            else:
                sub["Gate_Pass"] = True
                sub["Final_Pass"] = sub["Pass_QC"]
            testable = sub[sub["n_markers_kept"] >= 4]
            n_tot = len(sub)
            n_test = len(testable)
            n_pass = int(sub["Final_Pass"].sum())
            n_pass_test = int(testable["Final_Pass"].sum())
            sum5_rows.append(
                dict(
                    Cohort=cname,
                    Control_Type=ctype,
                    Method=mode_lbl,
                    N_Total_NonEpi=n_tot,
                    N_Testable=n_test,
                    N_Pass=n_pass,
                    Pass_of_Total63_pct=round(100.0 * n_pass / max(n_tot, 1), 1),
                    Pass_of_Testable21_pct=round(100.0 * n_pass_test / max(n_test, 1), 1),
                    Med_Z_Testable=round(float(testable["Z"].median()), 2) if n_test else np.nan,
                )
            )
    df_sum5 = pd.DataFrame(sum5_rows)
    df_sum5.to_csv(V2_DIR / "v15_deconv_gated_nmf_5cohorts_summary.tsv", sep="\t", index=False)
    print("\nRecovery after two-stage gating")
    print(df_sum5.to_string(index=False), flush=True)

    # 1C: Deconvolution-Gated Spike-In Titration Curve (0%, 0.5%, 1%, 2%, 5%, 10%, 20%)
    print(
        "\nRunning Stage-1 BayesPrism theta_f across Spike-In Titration (0% -> 20%)...", flush=True
    )
    spike_fracs = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
    rng_sp = np.random.default_rng(777)
    lin_prof_bp = {}
    for li, ln in enumerate(LIN6):
        if ln == "epithelial":
            continue
        libs = tum_mats[:, li, :].sum(axis=1)
        valid_donors = np.flatnonzero(libs >= 500.0)
        prof = np.zeros((len(all_keys), len(bp_genes)), dtype=np.float64)
        for ti in range(len(all_keys)):
            src = ti if libs[ti] >= 500.0 else int(rng_sp.choice(valid_donors))
            p_full = tum_mats[src, li, :] / tum_mats[src, li, :].sum()
            prof[ti] = p_full[bp_in_c]
        lin_prof_bp[ln] = prof

    sp_gate_map = {}  # (f_pct, ln) -> (q75_thetaf, pass_bool)
    for f_sp in spike_fracs:
        f_pct = round(100.0 * f_sp, 1)
        for li, ln in enumerate(LIN6):
            if ln == "epithelial":
                continue
            keep_l = [j for j in range(7) if j != li]
            bg_cnt = tum_mats[:, keep_l, :].sum(axis=1)
            bg_prof_bp = (bg_cnt / np.maximum(bg_cnt.sum(axis=1, keepdims=True), 1.0))[:, bp_in_c]
            mix_bp = (1.0 - f_sp) * bg_prof_bp + f_sp * lin_prof_bp[ln]
            tf_vals = []
            for ci, co in enumerate(cohorts):
                tr_keys = [k for k in all_keys if k[0] != co]
                te_idxs = [ti for ti, k in enumerate(all_keys) if k[0] == co]
                phi_co = build_phi(tr_keys)
                nms_c = [f"{co}::{all_keys[ti][1]}" for ti in te_idxs]
                Xs_c = [mix_bp[ti] / max(mix_bp[ti].sum(), 1.0) * 200000.0 for ti in te_idxs]
                _, _, _, tf_c, _, _, _ = sample_bayesprism_cohort(
                    nms_c,
                    Xs_c,
                    phi_co,
                    mal_idx,
                    chain_len=1500,
                    burn_in=750,
                    thin=2,
                    seed_base=20000 + int(f_sp * 1000) * 10 + li,
                    ex=ex,
                )
                tf_vals.extend([tf_c[nm][li] for nm in nms_c])
            q75_v = float(np.quantile(tf_vals, 0.75))
            sp_gate_map[(f_pct, ln)] = (q75_v, bool(q75_v >= TAU_GATE[ln]))

    # Merge with v13_spikein_titration_63nonepi_4endpoints.tsv to add DeconvGated_EchoPurge_NMF
    df_sp13 = pd.read_table(V2_DIR / "v13_spikein_titration_63nonepi_4endpoints.tsv")
    df_sp_ep = df_sp13[df_sp13["Mode"] == "echopurge_floor"].copy()
    df_sp_ep["Parent"] = df_sp_ep["CellType"].map(CT_TO_PAR)
    df_sp_ep["Mode"] = "deconv_gated_echopurge"
    df_sp_ep["Gate_q75"] = [
        round(sp_gate_map[(round(f, 1), p)][0], 4)
        for f, p in zip(df_sp_ep["SpikeIn_pct"], df_sp_ep["Parent"])
    ]
    df_sp_ep["Gate_Pass"] = [
        sp_gate_map[(round(f, 1), p)][1]
        for f, p in zip(df_sp_ep["SpikeIn_pct"], df_sp_ep["Parent"])
    ]
    df_sp_ep["Pass_QC"] = df_sp_ep["Pass_QC"] & df_sp_ep["Gate_Pass"]
    df_sp_all = pd.concat(
        [df_sp13, df_sp_ep.drop(columns=["Parent", "Gate_q75", "Gate_Pass"])], ignore_index=True
    )

    sp_sum_rows = []
    for (f_pct, mode), grp in df_sp_all.groupby(["SpikeIn_pct", "Mode"], sort=True):
        testable = grp[grp["n_markers_kept"] >= 4]
        pa = int(grp["Pass_QC"].sum())
        pt = int(testable["Pass_QC"].sum())
        sp_sum_rows.append(
            dict(
                SpikeIn_pct=f_pct,
                Mode=mode,
                Testable_n=len(testable),
                Pass_n=pa,
                Pass_of_63_pct=round(100.0 * pa / 63.0, 1),
                Pass_of_Testable21_pct=round(100.0 * pt / max(len(testable), 1), 1),
                Med_FixedTruth_rho_Testable=round(float(testable["rho_H_vs_TrueState"].median()), 3)
                if len(testable)
                else np.nan,
            )
        )
    sp_sum_df = pd.DataFrame(sp_sum_rows)
    sp_sum_df.to_csv(V2_DIR / "v15_deconv_gated_spikein_4endpoints.tsv", sep="\t", index=False)
    print(f"\nDECONVOLUTION-GATED SPIKE-IN TITRATION CURVE ({time.time() - t0:.1f}s)")
    print(
        sp_sum_df[
            sp_sum_df["Mode"].isin(["orig", "echopurge_floor", "deconv_gated_echopurge"])
        ].to_string(index=False),
        flush=True,
    )


# fine 12-cell-type native BayesPrism (8 bladder 10x tumors, LOPO CV)


def run_part2_bladder_fine12_bayesprism(
    samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train, ex
):
    t0 = time.time()
    print("\n" + "=" * 100, flush=True)
    print("Twelve cell types in bladder tumors", flush=True)

    # Load all 8 Bladder tumors & aggregate pure-singlet UMI counts across all 12 fine cell types
    cat_genes = set(cat_df["gene"].astype(str).unique())
    pat_data = {}
    gene_sets = []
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
        mat12 = np.zeros((12, len(genes)), dtype=np.float64)
        for fi_k, fn in enumerate(FINE12):
            if fm[fn].any():
                mat12[fi_k] = np.asarray(counts[:, fm[fn]].sum(axis=1)).ravel()
        pat_data[pat] = (gi, mat12)
        gene_sets.append(set(genes))

    pats = sorted(pat_data.keys())
    bl_genes = sorted(set.intersection(*gene_sets) & cat_genes)
    gi_bl = pd.Index(bl_genes)
    g2i_bl = {g: i for i, g in enumerate(bl_genes)}
    print(
        f"Bladder 12-fine-cell-type BayesPrism universe: N={len(pats)} patients, G={len(bl_genes)} catalog genes",
        flush=True,
    )

    # Align all 8 patients to bl_genes -> mats12[pat] shape (12, G)
    mats12 = {}
    for p in pats:
        gi, m12 = pat_data[p]
        mats12[p] = m12[:, gi.get_indexer(gi_bl)]

    # Strict LOPO CV: for each held-out patient p, train 12-cell-type phi strictly on the other 7 patients
    mal_idx_12 = FINE12.index("Epithelial")
    Z1_bl, th1_bl, thf_bl = {}, {}, {}
    truth_th12, truth_cpm12, truth_lib12, bulk_cpm12 = {}, {}, {}, {}
    diag_bl = []

    for pi, p_te in enumerate(pats):
        tr_pats = [p for p in pats if p != p_te]
        tot12 = np.zeros((12, len(bl_genes)), dtype=np.float64)
        for pt in tr_pats:
            m = mats12[pt]
            ls = m.sum(axis=1)
            for k in range(12):
                if ls[k] > 0:
                    tot12[k] += m[k] / ls[k] * 1e6
        phi12 = np.vstack([norm_to_one_bayesprism(tot12[k], pseudo_min=1e-8) for k in range(12)])

        m_te = mats12[p_te]
        bc = m_te.sum(axis=0)
        t_lib = m_te.sum(axis=1)
        truth_th12[p_te] = t_lib / max(t_lib.sum(), 1.0)
        truth_lib12[p_te] = t_lib
        truth_cpm12[p_te] = np.where(
            t_lib[:, None] > 0, m_te / np.maximum(t_lib[:, None], 1.0) * 1e6, 0.0
        )
        bulk_cpm12[p_te] = bc / max(bc.sum(), 1.0) * 1e6
        x_te = bc * min(1.0, 200000.0 / max(bc.sum(), 1.0))

        # Run single-sample Stage 1 + patient-specific Stage 2 (MAP update with N=1 cohort) at 6000 steps with burn-in 3000 and thinning 5
        z1, t1, _, tf, _, d1, d2 = sample_bayesprism_cohort(
            [p_te],
            [x_te],
            phi12,
            mal_idx_12,
            chain_len=6000,
            burn_in=3000,
            thin=5,
            seed_base=30000 + pi * 10,
            ex=None,
        )
        Z1_bl[p_te] = z1[p_te]
        th1_bl[p_te] = t1[p_te]
        thf_bl[p_te] = tf[p_te]
        diag_bl.append(
            dict(
                Patient=p_te,
                S1_Rhat=round(d1[p_te][0], 4),
                S1_ESS=round(d1[p_te][1], 1),
                S2_Rhat=round(d2[p_te][0], 4),
                S2_ESS=round(d2[p_te][1], 1),
            )
        )

    df_diag_bl = pd.DataFrame(diag_bl)
    df_diag_bl.to_csv(V2_DIR / "fine_diagnostics.tsv", sep="\t", index=False)
    print(
        f"Fine-12 Bladder MCMC (6000/3000/5): S1 med Rhat={df_diag_bl['S1_Rhat'].median():.4f} (ESS={df_diag_bl['S1_ESS'].median():.1f}); "
        f"S2 med Rhat={df_diag_bl['S2_Rhat'].median():.4f} (ESS={df_diag_bl['S2_ESS'].median():.1f})",
        flush=True,
    )

    prop12_rows = []
    for k, fn in enumerate(FINE12):
        yt = np.array([truth_th12[p][k] for p in pats])
        yp1 = np.array([th1_bl[p][k] for p in pats])
        ypf = np.array([thf_bl[p][k] for p in pats])
        prop12_rows.append(
            dict(
                Fine_CellType=fn,
                True_Med_Frac=round(float(np.median(yt)), 4),
                Stage1_Spearman_rho=round(float(spearmanr(yt, yp1).statistic), 4),
                Stage2_thetaf_Spearman_rho=round(float(spearmanr(yt, ypf).statistic), 4),
                Stage2_thetaf_MAE=round(float(np.mean(np.abs(yt - ypf))), 4),
            )
        )
    df_prop12 = pd.DataFrame(prop12_rows)
    df_prop12.to_csv(
        V2_DIR / "v15_bladder_fine12_bayesprism_proportions.tsv", sep="\t", index=False
    )
    print("\nBladder estimates with each patient held out")
    print(df_prop12.to_string(index=False), flush=True)

    # Fine-resolution Z1 state fidelity (before vs after strict Bladder-heldout EchoPurge)
    # Use v11_within_lineage_substate_fidelity.tsv fine-target mapping
    sf_map = pd.read_table(OUT_DIR / "v11_within_lineage_substate_fidelity.tsv").set_index("sig_id")
    fine_rename = {"CAF_Fibro": "Fibroblast", "Treg": "CD4_T"}
    tr_no_bl = {k: v for k, v in samples_all.items() if k[0] != "Bladder"}
    bl_ref_df, _ = build_training_reference(tr_no_bl, expr_dm, dm_train_ids, gene_cis_rho_train)
    sig_groups = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )
    grade_df = pd.read_table(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv").set_index(
        "sig_id"
    )

    n_p = len(pats)
    true12_log = {fn: np.zeros((len(bl_genes), n_p)) for fn in FINE12}
    bp12_z1_log = {fn: np.zeros((len(bl_genes), n_p)) for fn in FINE12}
    bulk12_log = np.zeros((len(bl_genes), n_p))
    pres12 = {fn: np.zeros(n_p, dtype=bool) for fn in FINE12}

    for pi, p in enumerate(pats):
        bulk12_log[:, pi] = np.log2(bulk_cpm12[p] + 1.0)
        z1m = Z1_bl[p]
        for k, fn in enumerate(FINE12):
            pres12[fn][pi] = bool(truth_lib12[p][k] >= 200.0)
            true12_log[fn][:, pi] = np.log2(truth_cpm12[p][k] + 1.0)
            s1 = z1m[:, k].sum()
            bp12_z1_log[fn][:, pi] = np.log2((z1m[:, k] / s1 * 1e6 if s1 > 0 else 0.0) + 1.0)

    def zscore_sub(mat, idxs, mask):
        sub = mat[np.ix_(idxs, mask)]
        mu = sub.mean(axis=1, keepdims=True)
        sd = sub.std(axis=1, ddof=1, keepdims=True)
        sd[sd < 1e-12] = 1.0
        return ((sub - mu) / sd).mean(axis=0)

    st12_rows = []
    for sid in sf_map.index:
        ft = fine_rename.get(
            str(sf_map.loc[sid, "fine_target"]), str(sf_map.loc[sid, "fine_target"])
        )
        if ft not in FINE12 or ft == "Epithelial":
            continue
        par = (
            str(meta_df.loc[sid, "named_parent"])
            if sid in meta_df.index
            else str(sf_map.loc[sid, "broad_parent"])
        )
        mask = pres12[ft]
        if mask.sum() < 5:
            continue
        raw_g = sig_groups.get(sid, [])
        raw_idxs = [g2i_bl[g] for g in raw_g if g in g2i_bl]
        if len(raw_idxs) < 2:
            continue
        st_ep, p_g = strict_echopurge_genes(raw_g, par, bl_ref_df, use_cn=False)
        p_idxs = [g2i_bl[g] for g in p_g if g in g2i_bl]

        s_true = zscore_sub(true12_log[ft], raw_idxs, mask)
        s_rb = zscore_sub(bulk12_log, raw_idxs, mask)
        s_rz = zscore_sub(bp12_z1_log[ft], raw_idxs, mask)
        row = dict(
            sig_id=sid,
            Fine_CellType=ft,
            Broad_Parent=par,
            EchoAudit_Grade=str(grade_df.loc[sid, "EchoAudit_Grade"])
            if sid in grade_df.index
            else "",
            n_patients=int(mask.sum()),
            rho_RawBulk_vs_FineTruth=round(float(spearmanr(s_rb, s_true).statistic), 4),
            rho_RawBP12_Z1_vs_FineTruth=round(float(spearmanr(s_rz, s_true).statistic), 4),
            survived_EchoPurge=(st_ep != "FLAGGED_UNRESCUABLE" and len(p_idxs) >= 2),
        )
        if row["survived_EchoPurge"]:
            s_eb = zscore_sub(bulk12_log, p_idxs, mask)
            s_ez = zscore_sub(bp12_z1_log[ft], p_idxs, mask)
            row["rho_EchoPurgeBulk_vs_FineTruth"] = round(
                float(spearmanr(s_eb, s_true).statistic), 4
            )
            row["rho_EchoPurgeBP12_Z1_vs_FineTruth"] = round(
                float(spearmanr(s_ez, s_true).statistic), 4
            )
        st12_rows.append(row)

    df_st12 = pd.DataFrame(st12_rows)
    df_st12.to_csv(
        V2_DIR / "v15_bladder_fine12_bayesprism_state_fidelity.tsv", sep="\t", index=False
    )
    surv12 = df_st12[df_st12["survived_EchoPurge"]]
    print(
        f"\nFINE 12-CELL-TYPE BLADDER Z1 STATE FIDELITY (n={len(df_st12)} all / n={len(surv12)} surviving; {time.time() - t0:.1f}s)"
    )
    print(
        f"All (n={len(df_st12)}): RawBulk={df_st12['rho_RawBulk_vs_FineTruth'].median():.3f}, RawBP12_Z1={df_st12['rho_RawBP12_Z1_vs_FineTruth'].median():.3f}"
    )
    print(
        f"Surviving (n={len(surv12)}): RawBulk={surv12['rho_RawBulk_vs_FineTruth'].median():.3f}, RawBP12_Z1={surv12['rho_RawBP12_Z1_vs_FineTruth'].median():.3f}, "
        f"EchoPurgeBulk={surv12['rho_EchoPurgeBulk_vs_FineTruth'].median():.3f}, EchoPurgeBP12_Z1={surv12['rho_EchoPurgeBP12_Z1_vs_FineTruth'].median():.3f}"
    )
    print(
        surv12.groupby("Fine_CellType")
        .agg(
            n=("sig_id", "count"),
            RawBulk=("rho_RawBulk_vs_FineTruth", "median"),
            RawBP12_Z1=("rho_RawBP12_Z1_vs_FineTruth", "median"),
            EP_Bulk=("rho_EchoPurgeBulk_vs_FineTruth", "median"),
            EP_BP12_Z1=("rho_EchoPurgeBP12_Z1_vs_FineTruth", "median"),
        )
        .round(3)
        .to_string(),
        flush=True,
    )


# disaggregated IMVIGOR210 CD8 IHC (3 classes, CD8 vs NK) + top-20 spurious signals


def classify_tnk_sublineage(sig_id, named_parent):
    if named_parent != "T_NK":
        return named_parent
    s = sig_id.lower()
    if any(k in s for k in ["cd8", "cytotoxic", "ctl", "tc_"]):
        return "T_CD8"
    if any(k in s for k in ["nk_", "nk ", "nk.", "nk-", "cd56", "natural_killer", "ilc", "nkt"]):
        return "NK"
    if any(
        k in s
        for k in ["cd4", "treg", "th1", "th2", "th17", "tfh", "follicular", "helper", "regulatory"]
    ):
        return "T_CD4_Treg"
    return "T_Pan_Other"


def run_part3_disaggregated_imvigor210(
    samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train
):
    t0 = time.time()
    print("\n" + "=" * 100, flush=True)
    print("IMvigor210 pathology and clinical endpoints", flush=True)

    tr_no_crc = {k: v for k, v in samples_all.items() if k[0] != "CRC"}
    crc_ref, _ = build_training_reference(tr_no_crc, expr_dm, dm_train_ids, gene_cis_rho_train)
    sig_genes = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )
    grade_df = pd.read_table(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv").set_index(
        "sig_id"
    )
    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv").set_index("sig_id")

    # Compute EchoPurge surviving genes on CRC-heldout reference for all strict non-epithelial signatures
    crc_surv = {}
    strict_ne_sids = sorted(
        sid
        for sid in meta_df.index
        if bool(meta_df.loc[sid, "strict_cell_type"])
        and str(meta_df.loc[sid, "named_parent"])
        in {"T_NK", "myeloid", "B", "stroma", "Neutrophil"}
    )
    for sid in strict_ne_sids:
        par = str(meta_df.loc[sid, "named_parent"])
        st, gl = filter_by_method(sig_genes.get(sid, []), par, crc_ref, "EchoPurge")
        if st != "FLAGGED_UNRESCUABLE":
            crc_surv[sid] = gl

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

    def zstd(v):
        return (v - v.mean()) / max(v.std(ddof=1), 1e-12)

    ihc_col = clin["Immune phenotype"].astype(str)
    # 1) Inflamed (n=74) vs Desert (n=76)
    m_id = ihc_col.isin(["inflamed", "desert"]).to_numpy()
    y_id = (ihc_col[m_id] == "inflamed").astype(int).to_numpy()
    # 2) Inflamed (n=74) vs Non-Inflamed [Excluded+Desert] (n=210) -> all n=284 IHC patients
    m_in = ihc_col.isin(["inflamed", "excluded", "desert"]).to_numpy()
    y_in = (ihc_col[m_in] == "inflamed").astype(int).to_numpy()
    # 3) Excluded (n=134) vs Desert (n=76) -> stromal/exclusion contrast
    m_ed = ihc_col.isin(["excluded", "desert"]).to_numpy()
    y_ed = (ihc_col[m_ed] == "excluded").astype(int).to_numpy()
    # 4) BOR CR/PR vs SD/PD (n=298)
    m_bor = clin["binaryResponse"].isin(["CR/PR", "SD/PD"]).to_numpy()
    y_bor = (clin.loc[m_bor, "binaryResponse"] == "CR/PR").astype(int).to_numpy()

    t_imv = pd.to_numeric(clin["os"], errors="coerce").to_numpy(dtype=np.float64)
    e_imv = pd.to_numeric(clin["censOS"], errors="coerce").to_numpy(dtype=np.float64)
    tmb_imv = np.log1p(
        pd.to_numeric(clin["FMOne mutation burden per MB"], errors="coerce").to_numpy(
            dtype=np.float64
        )
    )
    m_os = np.isfinite(t_imv) & (t_imv > 0) & np.isfinite(e_imv)
    m_tmb = m_os & np.isfinite(tmb_imv)
    st_os = prepare_strata_index(
        t_imv[m_os], e_imv[m_os].astype(np.int32), np.zeros(m_os.sum(), dtype=str)
    )
    st_tmb = prepare_strata_index(
        t_imv[m_tmb], e_imv[m_tmb].astype(np.int32), np.zeros(m_tmb.sum(), dtype=str)
    )
    tmb_z = zstd(tmb_imv[m_tmb])
    print(
        f"IMvigor210 exact sample sizes: IHC total={m_in.sum()} (inflamed={(ihc_col == 'inflamed').sum()}, "
        f"excluded={(ihc_col == 'excluded').sum()}, desert={(ihc_col == 'desert').sum()}); BOR={m_bor.sum()}; OS={m_os.sum()}; TMB+OS={m_tmb.sum()}",
        flush=True,
    )

    rows = []
    for sid in strict_ne_sids:
        par = str(meta_df.loc[sid, "named_parent"])
        sublin = classify_tnk_sublineage(sid, par)
        s_raw = score_imv(sig_genes.get(sid, []))
        if s_raw is None:
            continue
        s_pur = score_imv(crc_surv[sid]) if sid in crc_surv else None

        # Only run 1,000-bootstrap CI on surviving signatures or top signatures (still super fast for all 456)
        auc_id_r, lo_idr, hi_idr = bootstrap_auc_ci(y_id, s_raw[m_id], n_boot=1000, seed=42)
        auc_in_r, lo_inr, hi_inr = bootstrap_auc_ci(y_in, s_raw[m_in], n_boot=1000, seed=42)
        auc_ed_r = float(roc_auc_score(y_ed, s_raw[m_ed]))
        auc_bor_r, lo_br, hi_br = bootstrap_auc_ci(y_bor, s_raw[m_bor], n_boot=1000, seed=42)

        _, _, z_os_r, _, hr_os_r, lo_osr, hi_osr = fast_strat_cox_full(
            st_os, zstd(s_raw[m_os])[:, None]
        )
        _, _, z_tmb_r, _, hr_tmb_r, lo_tmbr, hi_tmbr = fast_strat_cox_full(
            st_tmb, np.column_stack([zstd(s_raw[m_tmb]), tmb_z])
        )

        clean_sid = sid.replace("Paper1Ref::", "PublishedBench::")
        clean_lib = (
            str(meta_df.loc[sid, "library"])
            .replace("Paper1_Anchors", "Published_Clinical_Benchmarks")
            .replace("CNS_Neutrophils", "PanCancer_Neutrophil_Atlases")
        )

        rec = dict(
            sig_id=clean_sid,
            library=clean_lib,
            named_parent=par,
            fine_sublineage=sublin,
            EchoAudit_Grade=str(grade_df.loc[sid, "EchoAudit_Grade"])
            if sid in grade_df.index
            else "",
            cross_lineage_dominated=bool(d46.loc[sid, "hijacked_in_46t"])
            if sid in d46.index
            else False,
            survived_EchoPurge=(s_pur is not None),
            IHC_InfVsDes_Raw=round(auc_id_r, 4),
            IHC_InfVsDes_Raw_CI=f"{lo_idr:.3f}-{hi_idr:.3f}",
            IHC_InfVsNonInf_Raw=round(auc_in_r, 4),
            IHC_InfVsNonInf_Raw_CI=f"{lo_inr:.3f}-{hi_inr:.3f}",
            IHC_ExcVsDes_Raw=round(auc_ed_r, 4),
            BOR_AUROC_Raw=round(auc_bor_r, 4),
            BOR_Raw_CI=f"{lo_br:.3f}-{hi_br:.3f}",
            OS_HR_Raw=round(hr_os_r, 3),
            OS_Z_Raw=round(z_os_r, 2),
            OS_TMBadj_HR_Raw=round(hr_tmb_r, 3),
            OS_TMBadj_Z_Raw=round(z_tmb_r, 2),
        )
        if s_pur is not None:
            auc_id_p, lo_idp, hi_idp = bootstrap_auc_ci(y_id, s_pur[m_id], n_boot=1000, seed=42)
            d_id, _, p_id = delong_paired_test(y_id, s_raw[m_id], s_pur[m_id])
            auc_in_p, lo_inp, hi_inp = bootstrap_auc_ci(y_in, s_pur[m_in], n_boot=1000, seed=42)
            d_in, _, p_in = delong_paired_test(y_in, s_raw[m_in], s_pur[m_in])
            auc_ed_p = float(roc_auc_score(y_ed, s_pur[m_ed]))
            auc_bor_p, lo_bp, hi_bp = bootstrap_auc_ci(y_bor, s_pur[m_bor], n_boot=1000, seed=42)
            d_bor, _, p_bor = delong_paired_test(y_bor, s_raw[m_bor], s_pur[m_bor])
            _, _, z_os_p, _, hr_os_p, _, _ = fast_strat_cox_full(st_os, zstd(s_pur[m_os])[:, None])
            _, _, z_tmb_p, _, hr_tmb_p, _, _ = fast_strat_cox_full(
                st_tmb, np.column_stack([zstd(s_pur[m_tmb]), tmb_z])
            )
            rec.update(
                dict(
                    IHC_InfVsDes_Pur=round(auc_id_p, 4),
                    IHC_InfVsDes_Pur_CI=f"{lo_idp:.3f}-{hi_idp:.3f}",
                    IHC_InfVsDes_Delta=round(d_id, 4),
                    IHC_InfVsDes_DeLong_P=p_id,
                    IHC_InfVsNonInf_Pur=round(auc_in_p, 4),
                    IHC_InfVsNonInf_Pur_CI=f"{lo_inp:.3f}-{hi_inp:.3f}",
                    IHC_InfVsNonInf_Delta=round(d_in, 4),
                    IHC_InfVsNonInf_DeLong_P=p_in,
                    IHC_ExcVsDes_Pur=round(auc_ed_p, 4),
                    BOR_AUROC_Pur=round(auc_bor_p, 4),
                    BOR_Pur_CI=f"{lo_bp:.3f}-{hi_bp:.3f}",
                    BOR_Delta=round(d_bor, 4),
                    BOR_DeLong_P=p_bor,
                    OS_HR_Pur=round(hr_os_p, 3),
                    OS_Z_Pur=round(z_os_p, 2),
                    OS_TMBadj_HR_Pur=round(hr_tmb_p, 3),
                    OS_TMBadj_Z_Pur=round(z_tmb_p, 2),
                )
            )
        rows.append(rec)

    df_all = pd.DataFrame(rows)
    df_all.to_csv(
        V2_DIR / "v15_imvigor210_disaggregated_ihc3class_bor_tmbos.tsv", sep="\t", index=False
    )

    # Top-20 Raw Non-Epithelial BOR Response-spurious signals Leaderboard
    top20 = df_all.sort_values("BOR_AUROC_Raw", ascending=False).head(20).copy()
    top20.insert(0, "Raw_BOR_Rank", range(1, 21))
    top20.to_csv(V2_DIR / "v15_imvigor210_top20_raw_bor_ghost_audit.tsv", sep="\t", index=False)
    gc_top20 = top20["EchoAudit_Grade"].value_counts().to_dict()
    n_cd = int(
        top20["EchoAudit_Grade"]
        .isin(["GRADE_C_CANCER_AUTONOMOUS_LEAK", "GRADE_D_SCNA_DOSAGE_ARTIFACT"])
        .sum()
    )
    print(
        f"\nTOP-20 RAW NON-EPITHELIAL ANTI-PD-L1 BOR PREDICTORS (n=298): {n_cd}/20 ({100 * n_cd / 20:.1f}%) ARE GRADE C/D!"
    )
    print("Grade counts:", gc_top20)
    print(
        top20[
            [
                "Raw_BOR_Rank",
                "sig_id",
                "fine_sublineage",
                "EchoAudit_Grade",
                "BOR_AUROC_Raw",
                "BOR_Raw_CI",
                "OS_Z_Raw",
                "OS_TMBadj_Z_Raw",
            ]
        ].to_string(index=False)
    )

    # Disaggregated summary table across fine sublineages (surviving EchoPurge signatures)
    surv = df_all[df_all["survived_EchoPurge"]].copy()
    sum_rows = []
    for grp_name, sub in [
        ("ALL_SURVIVING_NON_EPI", surv),
        ("T_CD8 (CD8-specific T)", surv[surv["fine_sublineage"] == "T_CD8"]),
        (
            "T_CD8 (Prev-Dominated)",
            surv[(surv["fine_sublineage"] == "T_CD8") & surv["cross_lineage_dominated"]],
        ),
        ("T_CD4_Treg", surv[surv["fine_sublineage"] == "T_CD4_Treg"]),
        ("T_Pan_Other", surv[surv["fine_sublineage"] == "T_Pan_Other"]),
        ("NK (Co-infiltration)", surv[surv["fine_sublineage"] == "NK"]),
        ("ALL_T_NK_Combined", surv[surv["named_parent"] == "T_NK"]),
        (
            "ALL_T_NK_PrevDominated",
            surv[(surv["named_parent"] == "T_NK") & surv["cross_lineage_dominated"]],
        ),
        ("B_and_Plasma", surv[surv["named_parent"] == "B"]),
        ("Myeloid", surv[surv["named_parent"] == "myeloid"]),
        ("Stroma_CAF_Endo", surv[surv["named_parent"] == "stroma"]),
        ("Neutrophil", surv[surv["named_parent"] == "Neutrophil"]),
    ]:
        if len(sub) == 0:
            continue
        sum_rows.append(
            dict(
                Sublineage_Group=grp_name,
                N=len(sub),
                InfVsDes_Raw=round(float(sub["IHC_InfVsDes_Raw"].median()), 3),
                InfVsDes_Pur=round(float(sub["IHC_InfVsDes_Pur"].median()), 3),
                InfVsDes_MedDelta=round(float(sub["IHC_InfVsDes_Delta"].median()), 3),
                InfVsDes_DeLong_SigImp=int(
                    ((sub["IHC_InfVsDes_DeLong_P"] < 0.05) & (sub["IHC_InfVsDes_Delta"] > 0)).sum()
                ),
                InfVsNonInf_All284_Raw=round(float(sub["IHC_InfVsNonInf_Raw"].median()), 3),
                InfVsNonInf_All284_Pur=round(float(sub["IHC_InfVsNonInf_Pur"].median()), 3),
                InfVsNonInf_DeLong_SigImp=int(
                    (
                        (sub["IHC_InfVsNonInf_DeLong_P"] < 0.05)
                        & (sub["IHC_InfVsNonInf_Delta"] > 0)
                    ).sum()
                ),
                ExcVsDes_Raw=round(float(sub["IHC_ExcVsDes_Raw"].median()), 3),
                ExcVsDes_Pur=round(float(sub["IHC_ExcVsDes_Pur"].median()), 3),
                BOR_Raw=round(float(sub["BOR_AUROC_Raw"].median()), 3),
                BOR_Pur=round(float(sub["BOR_AUROC_Pur"].median()), 3),
                BOR_MedDelta=round(float(sub["BOR_Delta"].median()), 3),
                OS_TMBadj_Z_Raw=round(float(sub["OS_TMBadj_Z_Raw"].median()), 2),
                OS_TMBadj_Z_Pur=round(float(sub["OS_TMBadj_Z_Pur"].median()), 2),
            )
        )
    df_sum_imv = pd.DataFrame(sum_rows)
    df_sum_imv.to_csv(V2_DIR / "v15_imvigor210_disaggregated_summary.tsv", sep="\t", index=False)
    print(
        f"\nDISAGGREGATED IMVIGOR210 SUMMARY (ALL 3 IHC CLASSES + BOR + TMB-ADJ OS; {time.time() - t0:.1f}s)"
    )
    print(df_sum_imv.to_string(index=False), flush=True)

    # Print representative individual CD8-specific & stromal examples with exact CIs & DeLong P
    flag_sids = [
        "Bindea2013::T_CD8",
        "xCell::CD8+ T-cells",
        "xCell::CD8+ Tem",
        "xCell::CD8+ Tcm",
        "EcoTyper::CD8 T cells S03",
        "Danaher2017::NK_cells",
        "xCell::NK cells",
        "Bagaev::CAF",
        "xCell::Fibroblasts",
        "EcoTyper::Plasma cells S06",
    ]
    print("\nFlagship Individual IMvigor210 Signatures:")
    print(
        df_all[df_all["sig_id"].isin(flag_sids)][
            [
                "sig_id",
                "fine_sublineage",
                "IHC_InfVsDes_Raw",
                "IHC_InfVsDes_Pur",
                "IHC_InfVsDes_DeLong_P",
                "IHC_InfVsNonInf_Raw",
                "IHC_InfVsNonInf_Pur",
                "IHC_ExcVsDes_Raw",
                "IHC_ExcVsDes_Pur",
                "BOR_AUROC_Raw",
                "BOR_AUROC_Pur",
                "OS_Z_Raw",
                "OS_TMBadj_Z_Raw",
                "OS_TMBadj_Z_Pur",
            ]
        ].to_string(index=False),
        flush=True,
    )


def main():
    t_start = time.time()
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    all_genes = set(cat_df["gene"].astype(str).unique())
    for wf in ECO_W_DIR.glob("*__W.txt"):
        W_df = pd.read_table(wf, index_col=0, usecols=[0])
        all_genes.update(r[:-5] for r in W_df.index if r.endswith("__pos"))

    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(
        all_genes, seed=42
    )

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        run_gated_recovery(
            samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train, ex
        )
        run_part2_bladder_fine12_bayesprism(
            samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train, ex
        )
    run_part3_disaggregated_imvigor210(
        samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train
    )
    print(f"\nCompleted in {time.time() - t_start:.1f}s -> {V2_DIR}", flush=True)


if __name__ == "__main__":
    main()
