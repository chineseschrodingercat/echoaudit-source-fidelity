"""Evaluate native two-stage BayesPrism deconvolution (with R parity checks),
in-vivo breast PDX controls, lineage-ablated primary tumors, block-permutation
nulls, and spike-in titration curves.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import (
    ROOT, DATA, DEPMAP, ECO_W_DIR, CAT_DIR, OUT_DIR,
    NON_CARC, load_46_tumors, _scale_rows_r, _nmf_predict_scaled, _avg_fc,
)
from echopurge_loco_ablation import load_depmap_split, build_training_reference

N_WORKERS = 12
VER_DIR = ROOT / "results/verifications"
V2_DIR = ROOT / "results/v2_remediation"
V2_DIR.mkdir(parents=True, exist_ok=True)
BAYES_R_DIR = DATA / "deconvolution_tools/BayesPrism/BayesPrism/R"
PDX_PATH = DATA / "pdx_in_vivo/GSE183187_BCM_PDX_RNAseq_RSEM_ExpectedCounts.txt.gz"
HGNC_PATH = DATA / "reference/hgnc_complete_set.txt"

LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
CT_TO_PAR = {
    "B.cells": "B",
    "PCs": "B",
    "CD4.T.cells": "T_NK",
    "CD8.T.cells": "T_NK",
    "NK.cells": "T_NK",
    "Dendritic.cells": "myeloid",
    "Mast.cells": "myeloid",
    "Monocytes.and.Macrophages": "myeloid",
    "PMNs": "Neutrophil",
    "Endothelial.cells": "stroma",
    "Fibroblasts": "stroma",
    "Epithelial.cells": "epithelial",
}


# ==============================================================================
# Exact native BayesPrism (chu ET AL., nat. cancer 2022)
# ==============================================================================
def split_chain_rhat_ess(draws_2d):
    """Compute split-chain Gelman-Rubin R-hat and lag-1 ESS across K coordinates.
    draws_2d: shape (M, K) where M is number of retained draws (e.g. 250).
    """
    M, K = draws_2d.shape
    half = M // 2
    if half < 10:
        return np.nan, np.nan
    c1 = draws_2d[:half]
    c2 = draws_2d[half:2 * half]
    m1 = c1.mean(axis=0)
    m2 = c2.mean(axis=0)
    v1 = c1.var(axis=0, ddof=1)
    v2 = c2.var(axis=0, ddof=1)
    W = 0.5 * (v1 + v2)
    B = half * 0.5 * ((m1 - 0.5 * (m1 + m2)) ** 2 + (m2 - 0.5 * (m1 + m2)) ** 2) * 2.0
    # Standard split-Rhat for 2 chains of length half: B = half * (m1 - m2)^2 / 2
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    with np.errstate(divide="ignore", invalid="ignore"):
        rhat = np.where(W > 1e-18, np.sqrt(var_hat / W), 1.0)
    # Approximate ESS via lag-1 autocorrelation across full chain
    ess_list = []
    for k in range(K):
        x = draws_2d[:, k]
        s = x.std(ddof=1)
        if s < 1e-12:
            ess_list.append(float(M))
            continue
        xc = x - x.mean()
        r1 = float(np.dot(xc[:-1], xc[1:]) / np.dot(xc, xc))
        r1 = np.clip(r1, -0.95, 0.99)
        ess_list.append(float(M * (1.0 - r1) / (1.0 + r1)))
    return float(np.nanmax(rhat)), float(np.nanmedian(ess_list))


def bayesprism_gibbs_sample_exact(
    X_n, phi, alpha=1.0, chain_len=1000, burn_in=500, thin=2, seed=42, return_Z=True
):
    """Exact port of BayesPrism/R/run_gibbs.R :: sample.Z.theta_n & sample.theta_n.
    Default official parameters: chain.length=1000, burn.in=500, thinning=2, alpha=1.
    """
    K, G = phi.shape
    rng = np.random.default_rng(seed)
    X_int = np.maximum(np.rint(X_n), 0).astype(np.int64)
    nz = X_int > 0
    X_nz = X_int[nz]
    phi_nz = phi[:, nz]  # (K, G_nz)

    theta = np.full(K, 1.0 / K, dtype=np.float64)
    Z_sum = np.zeros((K, len(X_nz)), dtype=np.float64) if return_Z else None
    keep_iters = list(range(burn_in + 1, chain_len + 1, thin))
    keep_set = set(keep_iters)
    theta_draws = np.empty((len(keep_iters), K), dtype=np.float64)
    draw_ptr = 0

    for it in range(1, chain_len + 1):
        p = phi_nz * theta[:, None]
        p_sum = p.sum(axis=0, keepdims=True)
        p = np.where(p_sum > 0.0, p / np.maximum(p_sum, 1e-300), 1.0 / K)

        Z_cur = np.zeros((K, len(X_nz)), dtype=np.int64)
        rem_n = X_nz.copy()
        rem_p = np.ones(len(X_nz), dtype=np.float64)
        for k in range(K - 1):
            pk = np.clip(p[k] / np.maximum(rem_p, 1e-300), 0.0, 1.0)
            draw = rng.binomial(rem_n, pk)
            Z_cur[k] = draw
            rem_n -= draw
            rem_p -= p[k]
        Z_cur[K - 1] = rem_n

        Z_nk = Z_cur.sum(axis=1)
        theta = rng.dirichlet(Z_nk + alpha)
        if it in keep_set:
            if return_Z:
                Z_sum += Z_cur
            theta_draws[draw_ptr] = theta
            draw_ptr += 1

    theta_mean = theta_draws.mean(axis=0)
    rhat_max, ess_med = split_chain_rhat_ess(theta_draws)
    if return_Z:
        Z_full = np.zeros((G, K), dtype=np.float64)
        Z_full[nz, :] = (Z_sum / max(draw_ptr, 1)).T
    else:
        Z_full = None
    return Z_full, theta_mean, rhat_max, ess_med


def norm_to_one_bayesprism(ref_row, pseudo_min=1e-8):
    """Exact port of BayesPrism/R/new_prism.R :: norm.to.one."""
    v = np.asarray(ref_row, dtype=np.float64).copy()
    G = len(v)
    s = v.sum()
    if s <= 0:
        return np.full(G, 1.0 / G, dtype=np.float64)
    if v.min() > 0.0:
        return v / s
    phi = (v / s) * (1.0 - pseudo_min * G) + pseudo_min
    return phi / phi.sum()


def optimize_psi_map_exact(phi_env, Z_gt_env, sigma=2.0):
    """Exact port of BayesPrism/R/optim_functions_MAP.R :: optimize.psi.
    phi_env: (K_env, G) normalized prior reference profiles (>0)
    Z_gt_env: (G, K_env) cohort-summed Stage-1 posterior counts across all N samples
    Returns: psi_env (K_env, G), opt_gamma (K_env, G)
    """
    K_env, G = phi_env.shape
    prior_num = -1.0 / (2.0 * (sigma ** 2))
    psi_env = np.empty_like(phi_env)
    opt_gammas = np.zeros_like(phi_env)

    for t in range(K_env):
        phi_t = np.maximum(phi_env[t], 1e-300)
        phi_t_log = np.log(phi_t)
        Z_gt_t = Z_gt_env[:, t]
        Z_t_t = float(Z_gt_t.sum())
        if Z_t_t <= 0.0:
            psi_env[t] = phi_t / phi_t.sum()
            continue

        def obj_and_grad(gamma_t):
            x = phi_t_log + gamma_t
            lse = float(logsumexp(x))
            psi_t_log = x - lse
            psi_t = np.exp(psi_t_log)
            neg_log_post = -(float(np.dot(Z_gt_t, psi_t_log)) + prior_num * float(np.dot(gamma_t, gamma_t)))
            grad = -(Z_gt_t - Z_t_t * psi_t + 2.0 * prior_num * gamma_t)
            return neg_log_post, grad

        res = minimize(
            obj_and_grad,
            x0=np.zeros(G, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 2000},
        )
        gam = res.x
        # Exact BayesPrism official guard (optim_functions_MAP.R line 97)
        if np.max(np.abs(gam)) > 20.0:
            gam = np.zeros(G, dtype=np.float64)
        opt_gammas[t] = gam
        x = phi_t_log + gam
        psi_t = np.exp(x - float(logsumexp(x)))
        psi_env[t] = psi_t / psi_t.sum()

    return psi_env, opt_gammas


def _gibbs_stage1_worker(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    name, X_n, phi, chain_len, burn_in, thin, seed = args
    Z1, th1, rh1, ess1 = bayesprism_gibbs_sample_exact(
        X_n, phi, alpha=1.0, chain_len=chain_len, burn_in=burn_in, thin=thin, seed=seed, return_Z=True
    )
    return name, Z1, th1, rh1, ess1


def _gibbs_stage2_worker(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    name, X_n, phi_upd, chain_len, burn_in, thin, seed = args
    Z2, th2, rh2, ess2 = bayesprism_gibbs_sample_exact(
        X_n, phi_upd, alpha=1.0, chain_len=chain_len, burn_in=burn_in, thin=thin, seed=seed, return_Z=True
    )
    return name, Z2, th2, rh2, ess2


def run_bayesprism_cohort_native(names, X_list, phi, mal_idx, chain_len=1000, burn_in=500, thin=2, seed_base=100, ex=None):
    """Run exact cohort-level two-stage BayesPrism (Chu et al. run_prism.R + update_reference.R):
      1. Stage 1 Gibbs on all N samples -> Z1[n], theta1[n]
      2. Cohort-shared MAP psi_env via optimize.psi(phi_env, sum_n Z1[n, :, env], sigma=2)
         + Patient-specific MLE psi_mal[n] = norm_to_one(Z1[n, :, mal_idx], 1e-8)
      3. Stage 2 Gibbs on all N samples using [psi_mal[n], psi_env] -> theta_f[n] (plus Z2[n])
    """
    K = phi.shape[0]
    env_idx = [k for k in range(K) if k != mal_idx]
    tasks1 = [(nm, X_n, phi, chain_len, burn_in, thin, seed_base + i) for i, (nm, X_n) in enumerate(zip(names, X_list))]
    res1 = list(ex.map(_gibbs_stage1_worker, tasks1)) if ex is not None else [_gibbs_stage1_worker(t) for t in tasks1]

    Z1_map = {nm: Z1 for nm, Z1, _, _, _ in res1}
    th1_map = {nm: th1 for nm, _, th1, _, _ in res1}
    diag1 = {nm: (rh, ess) for nm, _, _, rh, ess in res1}

    # Exact cohort-summed Z_gt_env across all N samples in this cohort (update_reference.R line 104)
    Z_gt_env = np.zeros((phi.shape[1], len(env_idx)), dtype=np.float64)
    for nm in names:
        Z_gt_env += Z1_map[nm][:, env_idx]
    psi_env, _ = optimize_psi_map_exact(phi[env_idx, :], Z_gt_env, sigma=2.0)

    # Build patient-specific Stage-2 reference combining patient psi_mal + cohort-shared psi_env
    tasks2 = []
    for i, (nm, X_n) in enumerate(zip(names, X_list)):
        phi_upd = np.empty_like(phi)
        phi_upd[mal_idx] = norm_to_one_bayesprism(Z1_map[nm][:, mal_idx], pseudo_min=1e-8)
        for ei, k in enumerate(env_idx):
            phi_upd[k] = psi_env[ei]
        tasks2.append((nm, X_n, phi_upd, chain_len, burn_in, thin, seed_base + 5000 + i))

    res2 = list(ex.map(_gibbs_stage2_worker, tasks2)) if ex is not None else [_gibbs_stage2_worker(t) for t in tasks2]
    Z2_map = {nm: Z2 for nm, Z2, _, _, _ in res2}
    thf_map = {nm: th2 for nm, _, th2, _, _ in res2}
    diag2 = {nm: (rh, ess) for nm, _, _, rh, ess in res2}
    return Z1_map, th1_map, Z2_map, thf_map, psi_env, diag1, diag2


# ==============================================================================
# Part A0: end-to-end official R 4.6.2 parity (including cohort MAP psi_env)
# ==============================================================================
def verify_end_to_end_r_parity():
    print("=" * 95, flush=True)
    print("PART A0: END-TO-END OFFICIAL R 4.6.2 PARITY (GIBBS 1000/500/2 + COHORT MAP psi_env + STAGE-2 theta_f)", flush=True)
    print("=" * 95, flush=True)
    from paths import get_rscript
    rscript_bin = get_rscript()

    tmp = V2_DIR / "_r_parity_v13"
    tmp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    N_p, G_p, K_p = 8, 100, 6
    mal_idx = 2
    phi_p = rng.dirichlet(np.ones(G_p) * 0.6, size=K_p)
    # Introduce realistic cohort environment shift so MAP gamma is non-trivial
    shift = rng.normal(0.0, 0.5, size=(K_p, G_p))
    phi_true = phi_p * np.exp(shift)
    phi_true /= phi_true.sum(axis=1, keepdims=True)
    X_mat = np.zeros((N_p, G_p), dtype=np.int64)
    for n in range(N_p):
        th = rng.dirichlet(np.array([0.4, 1.2, 4.0, 1.5, 0.8, 1.8]))
        X_mat[n] = rng.multinomial(60000, th @ phi_true)

    pd.DataFrame(phi_p).to_csv(tmp / "phi.tsv", sep="\t", index=False)
    pd.DataFrame(X_mat).to_csv(tmp / "X.tsv", sep="\t", index=False)

    # Run official R source directly (run_gibbs.R + optim_functions_MAP.R + Rcgminu.R + norm.to.one/transform.phi)
    r_code = f'''
source("{str(BAYES_R_DIR / 'new_prism.R').replace(chr(92), '/')}")
source("{str(BAYES_R_DIR / 'run_gibbs.R').replace(chr(92), '/')}")
source("{str(BAYES_R_DIR / 'Rcgminu.R').replace(chr(92), '/')}")
source("{str(BAYES_R_DIR / 'optim_functions_MAP.R').replace(chr(92), '/')}")
source("{str(BAYES_R_DIR / 'update_reference.R').replace(chr(92), '/')}")

phi <- as.matrix(read.table("{str(tmp / 'phi.tsv').replace(chr(92), '/')}", sep="\\t", header=TRUE))
X <- as.matrix(read.table("{str(tmp / 'X.tsv').replace(chr(92), '/')}", sep="\\t", header=TRUE))
N <- nrow(X); G <- ncol(X); K <- nrow(phi)
mal_idx <- 3 # 1-indexed epithelial
env_idx <- setdiff(1:K, mal_idx)

set.seed(42)
gidx <- get.gibbs.idx(list(chain.length=1000, burn.in=500, thinning=2))
Z1 <- array(0, dim=c(N, G, K))
th1 <- matrix(0, nrow=N, ncol=K)
for (n in 1:N) {{
  res <- sample.Z.theta_n(X_n=as.numeric(X[n,]), phi=phi, alpha=1.0, gibbs.idx=gidx, compute.elbo=FALSE)
  Z1[n,,] <- res$Z_n
  th1[n,] <- res$theta_n
}}

# Cohort-shared MAP psi_env using official BayesPrism Rcgminu + log.posterior.gamma (sigma=2)
Z_gt_env <- apply(Z1[,,env_idx], c(2, 3), sum) # G x K_env
Z_t <- colSums(Z_gt_env)
prior_num <- -1 / (2 * 2^2)
opt_ctrl <- list(maxit=100000, maximize=FALSE, trace=0, eps=1e-07, dowarn=FALSE, tol=0)
psi_env <- matrix(0, nrow=length(env_idx), ncol=G)
for (t in 1:length(env_idx)) {{
  phi_t <- phi[env_idx[t], ]
  opt <- Rcgminu(par=rep(0, G), fn=log.posterior.gamma, gr=log.posterior.gamma.grad,
                 control=opt_ctrl, phi_t=phi_t, phi_t.log=log(phi_t),
                 Z_gt.t=Z_gt_env[, t], Z_t.t=Z_t[t], prior.num=prior_num)
  gam <- opt$par
  if (max(abs(gam)) > 20) gam <- rep(0, G)
  psi_env[t, ] <- transform.phi_t(phi_t, gam)
}}

# Stage 2 sample.theta_n with patient psi_mal + cohort-shared psi_env
th_f <- matrix(0, nrow=N, ncol=K)
for (n in 1:N) {{
  psi_mal <- as.numeric(norm.to.one(matrix(Z1[n,,mal_idx], nrow=1), pseudo.min=1e-8))
  phi_upd <- matrix(0, nrow=K, ncol=G)
  phi_upd[mal_idx, ] <- psi_mal
  phi_upd[env_idx, ] <- psi_env
  res2 <- sample.theta_n(X_n=as.numeric(X[n,]), phi=phi_upd, alpha=1.0, gibbs.idx=gidx)
  th_f[n, ] <- res2$theta_n
}}

write.table(th1, "{str(tmp / 'th1_R.tsv').replace(chr(92), '/')}", sep="\\t", row.names=FALSE, col.names=FALSE)
write.table(psi_env, "{str(tmp / 'psi_env_R.tsv').replace(chr(92), '/')}", sep="\\t", row.names=FALSE, col.names=FALSE)
write.table(th_f, "{str(tmp / 'thf_R.tsv').replace(chr(92), '/')}", sep="\\t", row.names=FALSE, col.names=FALSE)
write.table(Z_gt_env, "{str(tmp / 'Z_gt_env_R.tsv').replace(chr(92), '/')}", sep="\\t", row.names=FALSE, col.names=FALSE)
'''
    (tmp / "run_bp_e2e.R").write_text(r_code, encoding="utf-8")
    subprocess.run([rscript_bin, str(tmp / "run_bp_e2e.R")], check=True)

    th1_r = np.loadtxt(tmp / "th1_R.tsv")
    psi_env_r = np.loadtxt(tmp / "psi_env_R.tsv")
    thf_r = np.loadtxt(tmp / "thf_R.tsv")
    Z_gt_r = np.loadtxt(tmp / "Z_gt_env_R.tsv")

    # Direct exact optimizer parity on the exact same Z_gt_env from R
    env_idx = [k for k in range(K_p) if k != mal_idx]
    psi_env_py_exact, _ = optimize_psi_map_exact(phi_p[env_idx, :], Z_gt_r, sigma=2.0)
    opt_r = float(np.corrcoef(psi_env_r.ravel(), psi_env_py_exact.ravel())[0, 1])
    opt_mae = float(np.mean(np.abs(psi_env_r - psi_env_py_exact)))

    # End-to-end cohort parity (independent MCMC seeds between R and Python)
    names_p = [f"P{n}" for n in range(N_p)]
    Z1_py, th1_py, _, thf_py, psi_env_py, diag1, diag2 = run_bayesprism_cohort_native(
        names_p, [X_mat[n] for n in range(N_p)], phi_p, mal_idx, chain_len=1000, burn_in=500, thin=2, seed_base=42
    )
    th1_py_mat = np.vstack([th1_py[nm] for nm in names_p])
    thf_py_mat = np.vstack([thf_py[nm] for nm in names_p])

    # Load prior EcoTyper parity rows to merge into one comprehensive S11c table
    old_p = pd.read_table(OUT_DIR / "v12_r_vs_python_parity_verification.tsv")
    eco_rows = old_p[old_p["Algorithm"].str.startswith("EcoTyper")].copy()
    bp_rows = pd.DataFrame([
        dict(
            Algorithm="BayesPrism_Stage1_Gibbs_1000_500_2",
            Metric="Stage1_theta_proportions_N8_K6",
            Pearson_r=round(float(np.corrcoef(th1_r.ravel(), th1_py_mat.ravel())[0, 1]), 6),
            MAE=round(float(np.mean(np.abs(th1_r - th1_py_mat))), 6),
            R_Reference_Source="Verbatim sourced BayesPrism/R/run_gibbs.R :: sample.Z.theta_n (1000/500/2) in R 4.6.2",
        ),
        dict(
            Algorithm="BayesPrism_Stage2_CohortMAP_psi_env",
            Metric="Cohort_shared_psi_env_same_Zgt_sigma2",
            Pearson_r=round(opt_r, 8),
            MAE=round(opt_mae, 10),
            R_Reference_Source="Verbatim sourced BayesPrism/R/optim_functions_MAP.R + Rcgminu.R (MAP sigma=2) in R 4.6.2",
        ),
        dict(
            Algorithm="BayesPrism_Stage2_EndToEnd_Cohort",
            Metric="Cohort_shared_psi_env_end_to_end",
            Pearson_r=round(float(np.corrcoef(psi_env_r.ravel(), psi_env_py.ravel())[0, 1]), 6),
            MAE=round(float(np.mean(np.abs(psi_env_r - psi_env_py))), 6),
            R_Reference_Source="End-to-end Stage 1 + MAP psi_env + Stage 2 in R 4.6.2 vs Python",
        ),
        dict(
            Algorithm="BayesPrism_Stage2_Final_theta_f",
            Metric="Updated_theta_f_proportions_N8_K6",
            Pearson_r=round(float(np.corrcoef(thf_r.ravel(), thf_py_mat.ravel())[0, 1]), 6),
            MAE=round(float(np.mean(np.abs(thf_r - thf_py_mat))), 6),
            R_Reference_Source="Verbatim sourced BayesPrism/R/run_gibbs.R :: sample.theta_n + update_reference.R in R 4.6.2",
        ),
    ])
    full_p = pd.concat([eco_rows, bp_rows], ignore_index=True)
    full_p.to_csv(V2_DIR / "v13_r_vs_python_end_to_end_parity.tsv", sep="\t", index=False)
    print(full_p.to_string(index=False), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return full_p


# ==============================================================================
# Part A1: native BayesPrism (46 LOCO tumors + 100 DepMap) + fixed-truth LOCO
# ==============================================================================
def strict_echopurge_genes(glist, par, ref_df, use_cn=False):
    """Strict fail-closed EchoPurge gene filter (matches echoaudit_pkg v1.0.0 fix)."""
    uniq = list(dict.fromkeys(str(g) for g in glist))
    n_raw = len(uniq)
    if par == "epithelial":
        return "EXEMPT_EPITHELIAL_NATIVE", uniq
    min_keep = min(4, max(2, n_raw))
    r_col, cpm_col, mol_col = f"R_{par}", f"CPM_{par}", f"MolShare_{par}"
    mol_min = 0.15 if par == "Neutrophil" else 0.25
    ref_idx = ref_df.index
    kept = []
    for g in uniq:
        if g not in ref_idx:
            continue
        row = ref_df.loc[g]
        dm_m = float(row["DepMapTrain_med_log2TPM"])
        dm_9 = float(row["DepMapTrain_q90_log2TPM"])
        cn_r = float(row["DepMapTrain_cis_DNACN_rho"])
        sc_r = float(row[r_col])
        sc_c = float(row[cpm_col])
        sc_m = float(row[mol_col])
        if not (np.isfinite(dm_m) and np.isfinite(dm_9) and np.isfinite(sc_r) and np.isfinite(sc_c) and np.isfinite(sc_m)):
            continue
        if dm_m >= 1.0 or dm_9 >= 3.0:
            continue
        if use_cn and np.isfinite(cn_r) and cn_r >= 0.35:
            continue
        if sc_r >= 2.0 and sc_c >= 2.0 and sc_m >= mol_min:
            kept.append(g)
    if len(kept) >= min_keep:
        st = "RETAINED_CLEAN" if (len(kept) / max(n_raw, 1) >= 0.75) else "RESCUED_PURIFIED"
        return st, kept
    return "FLAGGED_UNRESCUABLE", []


def run_native_bayesprism_benchmark(samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train, ex):
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("PART A1: EXACT NATIVE BAYESPRISM (1000/500/2 + COHORT-SHARED MAP psi_env) ON 46 LOCO TUMORS & 100 DEPMAP", flush=True)
    print("=" * 95, flush=True)

    mal_idx = LIN6.index("epithelial")
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    cat_genes = set(cat_df["gene"].astype(str).unique())
    bp_genes = sorted((set(common_g) & cat_genes) & set(expr_dm.index))
    gidx_bp = pd.Index(bp_genes)
    g2i = {g: i for i, g in enumerate(bp_genes)}
    print(f"Native BayesPrism gene universe: G={len(bp_genes)} (all catalog genes shared across 46 tumors & DepMap)", flush=True)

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
        phi = np.vstack([norm_to_one_bayesprism(tot[li], pseudo_min=1e-8) for li in range(6)])
        return phi

    all_keys = sorted(samples_all.keys())
    cohorts = sorted(set(k[0] for k in all_keys))

    # Build strict outer-fold LOCO EchoPurge reference per held-out cancer
    fold_refs = {}
    for co in cohorts:
        tr_samples = {k: v for k, v in samples_all.items() if k[0] != co}
        ref_df, _ = build_training_reference(tr_samples, expr_dm, dm_train_ids, gene_cis_rho_train)
        fold_refs[co] = ref_df

    # Run native cohort-level BayesPrism for each of the 4 held-out cancer cohorts
    Z1_all, th1_all, Z2_all, thf_all = {}, {}, {}, {}
    diag_rows = []
    truth_theta, truth_lin_cpm, truth_lin_lib, bulk_cpm = {}, {}, {}, {}

    for ci, co in enumerate(cohorts):
        tr_keys = [k for k in all_keys if k[0] != co]
        te_keys = [k for k in all_keys if k[0] == co]
        phi_co = build_phi(tr_keys)
        names_co, X_co = [], []
        for k in te_keys:
            _, pat = k
            nm = f"{co}::{pat}"
            gi_s, mat, _ = samples_all[k]
            mat6 = mat[:6, gi_s.get_indexer(gidx_bp)]
            bulk_cnt = mat6.sum(axis=0)
            t_lib = mat6.sum(axis=1)
            truth_theta[nm] = t_lib / max(t_lib.sum(), 1.0)
            truth_lin_lib[nm] = t_lib
            truth_lin_cpm[nm] = np.where(t_lib[:, None] > 0, mat6 / np.maximum(t_lib[:, None], 1.0) * 1e6, 0.0)
            bulk_cpm[nm] = bulk_cnt / max(bulk_cnt.sum(), 1.0) * 1e6
            scale_f = min(1.0, 200000.0 / max(bulk_cnt.sum(), 1.0))
            names_co.append(nm)
            X_co.append(bulk_cnt * scale_f)

        z1, t1, z2, tf, _, d1, d2 = run_bayesprism_cohort_native(
            names_co, X_co, phi_co, mal_idx, chain_len=1000, burn_in=500, thin=2, seed_base=1000 + ci * 100, ex=ex
        )
        Z1_all.update(z1)
        th1_all.update(t1)
        Z2_all.update(z2)
        thf_all.update(tf)
        for nm in names_co:
            diag_rows.append(dict(
                Cohort=co, Sample=nm, Stage1_Rhat_max=round(d1[nm][0], 4), Stage1_ESS_med=round(d1[nm][1], 1),
                Stage2_Rhat_max=round(d2[nm][0], 4), Stage2_ESS_med=round(d2[nm][1], 1),
            ))

    # Run native cohort-level BayesPrism on 100 stratified DepMap pure-carcinoma lines (zero TME)
    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    carc_ids = [c for c in expr_dm.columns if c in models.index and models.loc[c, "OncotreeLineage"] not in NON_CARC]
    rng = np.random.default_rng(42)
    dm100_ids = sorted(rng.choice(carc_ids, size=100, replace=False))
    phi_all4 = build_phi(all_keys)
    dm_mat_tpm = np.maximum(np.power(2.0, expr_dm.loc[bp_genes, dm100_ids].to_numpy(dtype=np.float64)) - 1.0, 0.0)
    dm_X_list = [dm_mat_tpm[:, j] / max(dm_mat_tpm[:, j].sum(), 1.0) * 200000.0 for j in range(100)]
    _, dm_t1, _, dm_tf, _, dm_d1, dm_d2 = run_bayesprism_cohort_native(
        dm100_ids, dm_X_list, phi_all4, mal_idx, chain_len=1000, burn_in=500, thin=2, seed_base=9000, ex=ex
    )
    for nm in dm100_ids:
        diag_rows.append(dict(
            Cohort="DepMap100_PureCarc", Sample=nm, Stage1_Rhat_max=round(dm_d1[nm][0], 4), Stage1_ESS_med=round(dm_d1[nm][1], 1),
            Stage2_Rhat_max=round(dm_d2[nm][0], 4), Stage2_ESS_med=round(dm_d2[nm][1], 1),
        ))
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(V2_DIR / "v13_bayesprism_mcmc_convergence_diagnostics.tsv", sep="\t", index=False)
    for lbl, sub_d in [("46 Real Tumors", diag_df[diag_df["Cohort"] != "DepMap100_PureCarc"]), ("100 DepMap", diag_df[diag_df["Cohort"] == "DepMap100_PureCarc"])]:
        print(f"MCMC convergence [{lbl}, n={len(sub_d)}]: Stage1 med Rhat={sub_d['Stage1_Rhat_max'].median():.4f} "
              f"(q90={sub_d['Stage1_Rhat_max'].quantile(0.9):.4f}, med ESS={sub_d['Stage1_ESS_med'].median():.1f}); "
              f"Stage2 med Rhat={sub_d['Stage2_Rhat_max'].median():.4f} (q90={sub_d['Stage2_Rhat_max'].quantile(0.9):.4f}, "
              f"med ESS={sub_d['Stage2_ESS_med'].median():.1f})", flush=True)

    # Coarse lineage proportion summary (46 LOCO tumors + 100 DepMap pure carcinoma)
    tum_names = sorted(th1_all.keys())
    prop_rows = []
    for li, ln in enumerate(LIN6):
        y_t = np.array([truth_theta[nm][li] for nm in tum_names])
        y_p1 = np.array([th1_all[nm][li] for nm in tum_names])
        y_pf = np.array([thf_all[nm][li] for nm in tum_names])
        dm_p1 = np.array([dm_t1[nm][li] for nm in dm100_ids])
        dm_pf = np.array([dm_tf[nm][li] for nm in dm100_ids])
        prop_rows.append(dict(
            Lineage=ln,
            Tumors46_Stage1_rho=round(float(spearmanr(y_t, y_p1).statistic), 4),
            Tumors46_Stage2_thetaf_rho=round(float(spearmanr(y_t, y_pf).statistic), 4),
            Tumors46_Stage2_thetaf_MAE=round(float(np.mean(np.abs(y_t - y_pf))), 4),
            DepMap100_Stage1_med_frac=round(float(np.median(dm_p1)), 4),
            DepMap100_Stage2_thetaf_med_frac=round(float(np.median(dm_pf)), 4),
            DepMap100_Stage2_thetaf_q90_frac=round(float(np.quantile(dm_pf, 0.90)), 4),
            DepMap100_Stage2_pct_gt_5pct=round(float(100.0 * (dm_pf > 0.05).mean()), 1),
        ))
    prop_df = pd.DataFrame(prop_rows)
    prop_df.to_csv(V2_DIR / "v13_bayesprism_native_coarse_proportions.tsv", sep="\t", index=False)
    print("\n=== NATIVE BAYESPRISM COARSE LINEAGE PROPORTIONS (COHORT MAP psi_env + 1000/500/2) ===")
    print(prop_df.to_string(index=False), flush=True)

    # Build log2(CPM+1) matrices across 46 tumors for:
    #   true_log[ln], bulk_log, bp_Z1_log[ln] (official BayesPrism `get.exp`), bp_Z2_log[ln] (Stage-2 diagnostic)
    n_t = len(tum_names)
    tum_co = np.array([nm.split("::")[0] for nm in tum_names])
    epi_frac = np.array([truth_theta[nm][mal_idx] for nm in tum_names])
    true_log = {ln: np.zeros((len(bp_genes), n_t), dtype=np.float64) for ln in LIN6}
    bp_z1_log = {ln: np.zeros((len(bp_genes), n_t), dtype=np.float64) for ln in LIN6}
    bp_z2_log = {ln: np.zeros((len(bp_genes), n_t), dtype=np.float64) for ln in LIN6}
    bulk_log = np.zeros((len(bp_genes), n_t), dtype=np.float64)
    present_mask = {ln: np.zeros(n_t, dtype=bool) for ln in LIN6}

    for ti, nm in enumerate(tum_names):
        bulk_log[:, ti] = np.log2(bulk_cpm[nm] + 1.0)
        z1m = Z1_all[nm]
        z2m = Z2_all[nm]
        for li, ln in enumerate(LIN6):
            # Identical presence mask: parent lineage has >= 500 UMIs in tumor (excludes zero-cell tumors)
            present_mask[ln][ti] = bool(truth_lin_lib[nm][li] >= 500.0)
            true_log[ln][:, ti] = np.log2(truth_lin_cpm[nm][li] + 1.0)
            s1 = z1m[:, li].sum()
            bp_z1_log[ln][:, ti] = np.log2((z1m[:, li] / s1 * 1e6 if s1 > 0 else 0.0) + 1.0)
            s2 = z2m[:, li].sum()
            bp_z2_log[ln][:, ti] = np.log2((z2m[:, li] / s2 * 1e6 if s2 > 0 else 0.0) + 1.0)

    def zscore_sub(mat, idxs, mask):
        sub = mat[np.ix_(idxs, mask)]
        mu = sub.mean(axis=1, keepdims=True)
        sd = sub.std(axis=1, ddof=1, keepdims=True)
        sd[sd < 1e-12] = 1.0
        return ((sub - mu) / sd).mean(axis=0)

    # Strict outer-fold 4-fold LOCO evaluation against fixed unmodified ground-truth target
    d46 = pd.read_table(ROOT / "results/expanded_atlas/v7_46tumors_522sigs_summary.tsv").set_index("sig_id")
    sig_groups = cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    grade_df = pd.read_table(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv").set_index("sig_id")

    target_sids = sorted(
        sid for sid in meta_df.index
        if bool(meta_df.loc[sid, "strict_cell_type"])
        and str(meta_df.loc[sid, "named_parent"]) in {"T_NK", "myeloid", "B", "stroma", "Neutrophil"}
    )

    cs_rows = []
    for sid in target_sids:
        par = str(meta_df.loc[sid, "named_parent"])
        raw_g = sig_groups.get(sid, [])
        raw_idxs = [g2i[g] for g in raw_g if g in g2i]
        mask = present_mask[par]
        if len(raw_idxs) < 2 or mask.sum() < 10:
            continue

        # Fixed unmodified ground truth: original published signature scored strictly inside pure parent cells
        s_true_fixed = zscore_sub(true_log[par], raw_idxs, mask)
        s_raw_bulk = zscore_sub(bulk_log, raw_idxs, mask)
        s_raw_bp1 = zscore_sub(bp_z1_log[par], raw_idxs, mask)
        s_raw_bp2 = zscore_sub(bp_z2_log[par], raw_idxs, mask)
        epi_m = epi_frac[mask]
        co_m = tum_co[mask]

        # Strict outer-fold LOCO EchoPurge score: each cancer fold scored only with that fold's held-out purified genes
        s_ep_bulk = np.full(mask.sum(), np.nan, dtype=np.float64)
        s_ep_bp1 = np.full(mask.sum(), np.nan, dtype=np.float64)
        s_ep_bp2 = np.full(mask.sum(), np.nan, dtype=np.float64)
        s_true_pur_loco = np.full(mask.sum(), np.nan, dtype=np.float64)
        fold_surv_cnt = 0
        fold_within_raw_bp1, fold_within_ep_bp1, fold_within_raw_bulk, fold_within_ep_bulk = [], [], [], []

        for co in cohorts:
            cm_full = mask & (tum_co == co)
            cm_sub = co_m == co
            if cm_full.sum() < 4:
                continue
            st_co, pgenes_co = strict_echopurge_genes(raw_g, par, fold_refs[co], use_cn=False)
            pidxs_co = [g2i[g] for g in pgenes_co if g in g2i]
            # Within-cancer raw rho against fixed unmodified truth
            tf_c = zscore_sub(true_log[par], raw_idxs, cm_full)
            rb_c = zscore_sub(bulk_log, raw_idxs, cm_full)
            r1_c = zscore_sub(bp_z1_log[par], raw_idxs, cm_full)
            fold_within_raw_bulk.append(float(spearmanr(rb_c, tf_c).statistic))
            fold_within_raw_bp1.append(float(spearmanr(r1_c, tf_c).statistic))
            if st_co != "FLAGGED_UNRESCUABLE" and len(pidxs_co) >= 2:
                fold_surv_cnt += 1
                eb_c = zscore_sub(bulk_log, pidxs_co, cm_full)
                e1_c = zscore_sub(bp_z1_log[par], pidxs_co, cm_full)
                e2_c = zscore_sub(bp_z2_log[par], pidxs_co, cm_full)
                tp_c = zscore_sub(true_log[par], pidxs_co, cm_full)
                s_ep_bulk[cm_sub] = eb_c
                s_ep_bp1[cm_sub] = e1_c
                s_ep_bp2[cm_sub] = e2_c
                s_true_pur_loco[cm_sub] = tp_c
                fold_within_ep_bulk.append(float(spearmanr(eb_c, tf_c).statistic))
                fold_within_ep_bp1.append(float(spearmanr(e1_c, tf_c).statistic))

        # Pooled across held-out folds where purified survived (using strict outer-fold standardized z-scores)
        ep_ok = np.isfinite(s_ep_bulk)
        surv_all4 = (fold_surv_cnt == len([co for co in cohorts if (mask & (tum_co == co)).sum() >= 4]))
        row = dict(
            sig_id=sid,
            library=str(meta_df.loc[sid, "library"]),
            named_parent=par,
            EchoAudit_Grade=str(grade_df.loc[sid, "EchoAudit_Grade"]) if sid in grade_df.index else "UNKNOWN",
            was_hijacked=bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False,
            n_tumors_valid=int(mask.sum()),
            n_folds_surviving=fold_surv_cnt,
            survives_all_valid_folds=surv_all4,
            rho_RawBulk_vs_FixedOrigTruth=round(float(spearmanr(s_raw_bulk, s_true_fixed).statistic), 4),
            rho_RawBP_Z1_vs_FixedOrigTruth=round(float(spearmanr(s_raw_bp1, s_true_fixed).statistic), 4),
            rho_RawBP_Z2_vs_FixedOrigTruth=round(float(spearmanr(s_raw_bp2, s_true_fixed).statistic), 4),
            rho_RawBulk_vs_EpiFrac=round(float(spearmanr(s_raw_bulk, epi_m).statistic), 4),
            rho_RawBP_Z1_vs_EpiFrac=round(float(spearmanr(s_raw_bp1, epi_m).statistic), 4),
            withinCancer_RawBulk_vs_FixedOrig=round(float(np.nanmedian(fold_within_raw_bulk)), 4) if fold_within_raw_bulk else np.nan,
            withinCancer_RawBP_Z1_vs_FixedOrig=round(float(np.nanmedian(fold_within_raw_bp1)), 4) if fold_within_raw_bp1 else np.nan,
        )
        if ep_ok.sum() >= 10 and surv_all4:
            row.update(dict(
                rho_LOCOEchoPurgeBulk_vs_FixedOrigTruth=round(float(spearmanr(s_ep_bulk[ep_ok], s_true_fixed[ep_ok]).statistic), 4),
                rho_LOCOEchoPurgeBP_Z1_vs_FixedOrigTruth=round(float(spearmanr(s_ep_bp1[ep_ok], s_true_fixed[ep_ok]).statistic), 4),
                rho_LOCOEchoPurgeBP_Z2_vs_FixedOrigTruth=round(float(spearmanr(s_ep_bp2[ep_ok], s_true_fixed[ep_ok]).statistic), 4),
                rho_LOCOEchoPurgeBulk_vs_PurifiedTruth=round(float(spearmanr(s_ep_bulk[ep_ok], s_true_pur_loco[ep_ok]).statistic), 4),
                rho_LOCOEchoPurgeBP_Z1_vs_PurifiedTruth=round(float(spearmanr(s_ep_bp1[ep_ok], s_true_pur_loco[ep_ok]).statistic), 4),
                rho_LOCOEchoPurgeBulk_vs_EpiFrac=round(float(spearmanr(s_ep_bulk[ep_ok], epi_m[ep_ok]).statistic), 4),
                rho_LOCOEchoPurgeBP_Z1_vs_EpiFrac=round(float(spearmanr(s_ep_bp1[ep_ok], epi_m[ep_ok]).statistic), 4),
                withinCancer_LOCOEchoPurgeBulk_vs_FixedOrig=round(float(np.nanmedian(fold_within_ep_bulk)), 4) if fold_within_ep_bulk else np.nan,
                withinCancer_LOCOEchoPurgeBP_Z1_vs_FixedOrig=round(float(np.nanmedian(fold_within_ep_bp1)), 4) if fold_within_ep_bp1 else np.nan,
            ))
        cs_rows.append(row)

    cs_df = pd.DataFrame(cs_rows)
    cs_df.to_csv(V2_DIR / "v13_bayesprism_native_fixed_truth_loco_442sigs.tsv", sep="\t", index=False)

    print(f"\n=== NATIVE BAYESPRISM OFFICIAL get.exp (Z1) FIXED-TRUTH STRICT OUTER-FOLD LOCO ({time.time()-t0:.1f}s) ===")
    print(f"All n={len(cs_df)} non-epi signatures (Raw):")
    print(f"  Raw Bulk vs FixedOrigTruth:       med rho = {cs_df['rho_RawBulk_vs_FixedOrigTruth'].median():.3f} (within-cancer {cs_df['withinCancer_RawBulk_vs_FixedOrig'].median():.3f}, |rho_Epi|={cs_df['rho_RawBulk_vs_EpiFrac'].abs().median():.3f})")
    print(f"  Official BP Z1 vs FixedOrigTruth: med rho = {cs_df['rho_RawBP_Z1_vs_FixedOrigTruth'].median():.3f} (within-cancer {cs_df['withinCancer_RawBP_Z1_vs_FixedOrig'].median():.3f}, |rho_Epi|={cs_df['rho_RawBP_Z1_vs_EpiFrac'].abs().median():.3f})")
    print(f"  Stage-2 BP Z2 vs FixedOrigTruth:  med rho = {cs_df['rho_RawBP_Z2_vs_FixedOrigTruth'].median():.3f}")
    print("\nBy EchoAudit Grade (Raw Official BP Z1):")
    print(cs_df.groupby("EchoAudit_Grade").agg(
        n=("sig_id", "count"),
        RawBulk=("rho_RawBulk_vs_FixedOrigTruth", "median"),
        BP_Z1=("rho_RawBP_Z1_vs_FixedOrigTruth", "median"),
        withinC_BP_Z1=("withinCancer_RawBP_Z1_vs_FixedOrig", "median"),
        BP_Z1_Epi=("rho_RawBP_Z1_vs_EpiFrac", lambda x: x.abs().median()),
    ).round(3).to_string())

    sub_s = cs_df[cs_df["survives_all_valid_folds"]].copy()
    print(f"\nStrict Outer-Fold LOCO Surviving Across All Valid Folds (n={len(sub_s)}):")
    for lbl, df_x in [("All strict-LOCO surviving", sub_s), ("Previously cross-lineage dominated", sub_s[sub_s["was_hijacked"]])]:
        print(f"  [{lbl}, n={len(df_x)}]:")
        print(f"    FIXED-ORIG TRUTH -> RawBulk={df_x['rho_RawBulk_vs_FixedOrigTruth'].median():.3f}, RawBP_Z1={df_x['rho_RawBP_Z1_vs_FixedOrigTruth'].median():.3f}, "
              f"EchoPurgeBulk={df_x['rho_LOCOEchoPurgeBulk_vs_FixedOrigTruth'].median():.3f}, EchoPurgeBP_Z1={df_x['rho_LOCOEchoPurgeBP_Z1_vs_FixedOrigTruth'].median():.3f}")
        print(f"    WITHIN-CANCER    -> RawBulk={df_x['withinCancer_RawBulk_vs_FixedOrig'].median():.3f}, RawBP_Z1={df_x['withinCancer_RawBP_Z1_vs_FixedOrig'].median():.3f}, "
              f"EchoPurgeBulk={df_x['withinCancer_LOCOEchoPurgeBulk_vs_FixedOrig'].median():.3f}, EchoPurgeBP_Z1={df_x['withinCancer_LOCOEchoPurgeBP_Z1_vs_FixedOrig'].median():.3f}")
        print(f"    |rho_EpiFrac|    -> RawBulk={df_x['rho_RawBulk_vs_EpiFrac'].abs().median():.3f}, RawBP_Z1={df_x['rho_RawBP_Z1_vs_EpiFrac'].abs().median():.3f}, "
              f"EchoPurgeBulk={df_x['rho_LOCOEchoPurgeBulk_vs_EpiFrac'].abs().median():.3f}, EchoPurgeBP_Z1={df_x['rho_LOCOEchoPurgeBP_Z1_vs_EpiFrac'].abs().median():.3f}")
        print(f"    PURIFIED TRUTH   -> EchoPurgeBulk={df_x['rho_LOCOEchoPurgeBulk_vs_PurifiedTruth'].median():.3f}, EchoPurgeBP_Z1={df_x['rho_LOCOEchoPurgeBP_Z1_vs_PurifiedTruth'].median():.3f}")
    return prop_df, cs_df, fold_refs


# ==============================================================================
# Part B : PDX in-vivo + lineage-ablated real tumors + block-perm + spike-in
# ==============================================================================
def load_ecotyper69_specs(ref_df):
    """Load exact 69 published Carcinoma EcoTyper states (63 non-epi + 6 epi) & EchoPurge masks."""
    v1_df = pd.read_table(VER_DIR / "v1_ecotyper_recovery_significance_depmap.tsv")
    pub69_ids = set(v1_df["ID"]) - {"Endothelial.cells_S03", "Fibroblasts_S07"}
    assert len(pub69_ids) == 69

    specs = []
    for wf in sorted(ECO_W_DIR.glob("*__W.txt")):
        ct, k_str = wf.name.split("__")[:2]
        W_df = pd.read_table(wf, index_col=0)
        igi = pd.read_table(ECO_W_DIR / f"{ct}__{k_str}__initial_gene_info.txt")
        mp = pd.read_table(ECO_W_DIR / f"{ct}__{k_str}__mapping_to_initial_states.txt")
        genes = [r[:-5] for r in W_df.index if r.endswith("__pos")]
        igi_a = igi.set_index("Gene").loc[genes].reset_index()
        W_full = W_df.reindex([g + "__pos" for g in genes] + [g + "__neg" for g in genes]).fillna(0.0).to_numpy(dtype=np.float64)
        init_st = list(W_df.columns)
        s2i = {s: i for i, s in enumerate(init_st)}
        g_idx = np.array([s2i[s] for s in igi_a["State"]], dtype=np.int64)
        mp_rows = [(str(r["State"]), str(r["InitialState"])) for _, r in mp.iterrows() if f"{ct}_{r['State']}" in pub69_ids]
        par = CT_TO_PAR[ct]

        # Strict fail-closed EchoPurge mask (without DNA-CN filter — parsimonious a)
        keep_mask = np.ones(len(genes), dtype=bool)
        if par != "epithelial":
            r_col, cpm_col, mol_col = f"R_{par}", f"CPM_{par}", f"MolShare_{par}"
            mol_min = 0.15 if par == "Neutrophil" else 0.25
            for i, g in enumerate(genes):
                if g not in ref_df.index:
                    keep_mask[i] = False
                    continue
                row = ref_df.loc[g]
                dm_m, dm_9 = float(row["DepMapTrain_med_log2TPM"]), float(row["DepMapTrain_q90_log2TPM"])
                sc_r, sc_c, sc_m = float(row[r_col]), float(row[cpm_col]), float(row[mol_col])
                keep_mask[i] = bool(
                    np.isfinite(dm_m) and np.isfinite(dm_9) and np.isfinite(sc_r) and np.isfinite(sc_c) and np.isfinite(sc_m)
                    and (dm_m < 1.0) and (dm_9 < 3.0) and (sc_r >= 2.0) and (sc_c >= 2.0) and (sc_m >= mol_min)
                )
        specs.append(dict(
            ct=ct, par=par, genes=genes, W_full=W_full, init_st=init_st,
            g_idx=g_idx, mp_rows=mp_rows, keep_mask=keep_mask
        ))
    return specs


def _nmf_30boot_flexible_worker(args):
    """30-bootstrap EcoTyper recovery worker supporting:
      - mode in ('orig', 'floor_only', 'echopurge_floor')
      - perm_type in ('row_indep', 'chr_arm_block', 'corr_module_block')
      - optional ground_truth_state_scores dict (for spike-in state fidelity)
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    ct, mode, cohort_name, raw_sub, W_full, init_st, g_idx, mp_rows, keep_gene_mask, perm_type, block_ids, gt_scores = args
    if keep_gene_mask is not None:
        raw_sub = raw_sub[keep_gene_mask]
        g_idx = g_idx[keep_gene_mask]
        W_full = W_full[np.concatenate([keep_gene_mask, keep_gene_mask])]
        if block_ids is not None:
            block_ids = block_ids[keep_gene_mask]

    n_st = len(init_st)
    n_g, n_s = raw_sub.shape
    if mode in ("floor_only", "echopurge_floor"):
        expr_pass = (raw_sub >= 1.0).mean(axis=1) >= 0.10
        scaled = np.zeros_like(raw_sub)
        if expr_pass.any():
            scaled[expr_pass] = _scale_rows_r(raw_sub[expr_pass])
    else:
        expr_pass = np.ones(n_g, dtype=bool)
        scaled = _scale_rows_r(raw_sub)

    if scaled.shape[0] < 4 or (np.abs(scaled).sum() == 0):
        return [dict(
            Cohort=cohort_name, Mode=mode, PermNull=perm_type, CellType=ct, State=fs, ID=f"{ct}_{fs}",
            n_markers_kept=int((g_idx == init_st.index(ins)).sum()), pct_markers_expressed=0.0,
            state_med_expr=0.0, Z=0.0, Pass_QC=False, rho_H_vs_TrueState=np.nan,
        ) for fs, ins in mp_rows]

    H = _nmf_predict_scaled(W_full, scaled, np.random.default_rng(42), max_iter=300)
    ass = np.argmax(H, axis=0)
    ref_m = _avg_fc(scaled, g_idx, ass, n_st)

    # Precompute block groups for covariance-preserving block permutation
    uniq_blocks = None
    if perm_type in ("chr_arm_block", "corr_module_block") and block_ids is not None:
        uniq_blocks = [np.flatnonzero(block_ids == b) for b in np.unique(block_ids)]

    boots = np.full((30, n_st), np.nan)
    for b in range(30):
        rb = np.random.default_rng(101 + b)
        rd = np.empty_like(scaled)
        if uniq_blocks is not None:
            for b_rows in uniq_blocks:
                perm = rb.permutation(n_s)
                rd[b_rows, :] = scaled[b_rows][:, perm]
        else:
            for gi in range(n_g):
                rd[gi] = scaled[gi, rb.permutation(n_s)]
        Hb = _nmf_predict_scaled(W_full, rd, rb, max_iter=200)
        boots[b] = _avg_fc(rd, g_idx, np.argmax(Hb, axis=0), n_st)

    with np.errstate(all="ignore"):
        zs = (ref_m - np.nanmean(boots, axis=0)) / np.nanstd(boots, axis=0, ddof=1)

    s2i = {s: i for i, s in enumerate(init_st)}
    out = []
    for fs, ins in mp_rows:
        si = s2i[ins]
        gm = g_idx == si
        n_mk = int(gm.sum())
        n_ex = int((gm & expr_pass).sum())
        pct_ex = 100.0 * n_ex / max(n_mk, 1)
        st_med = float(np.median(raw_sub[gm].mean(axis=0))) if n_mk > 0 else 0.0
        z_val = float(zs[si]) if np.isfinite(zs[si]) else 0.0
        if mode == "orig":
            passed = bool(np.isfinite(zs[si]) and zs[si] > 1.65)
        else:
            passed = bool((n_mk >= 4) and (pct_ex >= 50.0) and (st_med >= 0.75) and np.isfinite(zs[si]) and (zs[si] > 1.65))
        rho_gt = np.nan
        if gt_scores is not None and f"{ct}_{fs}" in gt_scores:
            gt_v = gt_scores[f"{ct}_{fs}"]
            v_ok = np.isfinite(gt_v) & np.isfinite(H[si])
            if v_ok.sum() >= 6 and np.std(H[si, v_ok]) > 1e-12 and np.std(gt_v[v_ok]) > 1e-12:
                rho_gt = round(float(spearmanr(H[si, v_ok], gt_v[v_ok]).statistic), 4)
        out.append(dict(
            Cohort=cohort_name, Mode=mode, PermNull=perm_type, CellType=ct, State=fs, ID=f"{ct}_{fs}",
            n_markers_kept=n_mk, pct_markers_expressed=round(pct_ex, 1), state_med_expr=round(st_med, 2),
            Z=round(z_val, 2), Pass_QC=passed, rho_H_vs_TrueState=rho_gt,
        ))
    return out


def run_negative_controls_and_spikein(samples_all, expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, ex):
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("PART B (): IN-VIVO PDX + LINEAGE-ABLATED REAL TUMORS + BLOCK-PERM NULL + SPIKE-IN TITRATION", flush=True)
    print("=" * 95, flush=True)

    # Strict training reference (excluding CRC for out-of-sample purity; also build full-4-cancer ref? No — use CRC-heldout ref consistently)
    tr_no_crc = {k: v for k, v in samples_all.items() if k[0] != "CRC"}
    crc_ref_df, _ = build_training_reference(tr_no_crc, expr_dm, dm_train_ids, gene_cis_rho_train)
    specs = load_ecotyper69_specs(crc_ref_df)
    print(f"EcoTyper 69 specs loaded: non-epi states with >=4 EchoPurge markers = "
          f"{sum(int((sp['g_idx'][sp['keep_mask']] == sp['init_st'].index(ins)).sum() >= 4) for sp in specs if sp['par'] != 'epithelial' for _, ins in sp['mp_rows'])}/63", flush=True)

    # ---- B1: in-vivo human PDX negative control (GSE183187, n=93 BCM Breast PDX) ----
    pdx_raw = pd.read_table(PDX_PATH)
    gcol = pdx_raw.columns[0]
    pdx_raw = pdx_raw.dropna(subset=[gcol])
    pdx_num = pdx_raw.set_index(gcol).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    pdx_num = pdx_num.groupby(level=0, sort=False).sum()
    pdx_cpm = pdx_num.div(pdx_num.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0) * 1e6
    pdx_log = np.log2(pdx_cpm + 1.0)
    print(f"Loaded GSE183187 BCM PDX in-vivo human-read transcriptome: genes={pdx_log.shape[0]}, models={pdx_log.shape[1]}", flush=True)

    tasks_b1 = []
    for sp in specs:
        raw_sub = pdx_log.reindex(sp["genes"]).fillna(0.0).to_numpy(dtype=np.float64)
        for mode in ["orig", "floor_only", "echopurge_floor"]:
            km = sp["keep_mask"] if mode == "echopurge_floor" else None
            tasks_b1.append((sp["ct"], mode, f"PDX_GSE183187_n{pdx_log.shape[1]}", raw_sub, sp["W_full"],
                             sp["init_st"], sp["g_idx"], sp["mp_rows"], km, "row_indep", None, None))
    df_pdx = pd.DataFrame([r for sub in ex.map(_nmf_30boot_flexible_worker, tasks_b1) for r in sub])
    df_pdx["is_non_epi"] = df_pdx["CellType"] != "Epithelial.cells"
    df_pdx.to_csv(V2_DIR / "v13_pdx_gse183187_ecotyper69_qc.tsv", sep="\t", index=False)
    print("\n--- B1: IN-VIVO HUMAN PDX NEGATIVE CONTROL (GSE183187, n=93, ZERO HUMAN TME) ---")
    print(df_pdx.groupby(["Mode", "is_non_epi"]).agg(
        n_states=("ID", "count"), n_testable=("n_markers_kept", lambda x: int((x >= 4).sum())),
        n_pass=("Pass_QC", "sum"), pct_pass=("Pass_QC", lambda x: round(100.0 * x.mean(), 1)),
        med_Z=("Z", "median"),
    ).reset_index().to_string(index=False), flush=True)

    # ---- B2: in-distribution lineage-ablated real primary human tumors (n=46) vs intact real 46 tumors ----
    all_keys = sorted(samples_all.keys())
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    gidx_c = pd.Index(common_g)
    # Pre-stack (46, 7, G) raw UMI counts across all 46 real human primary tumors
    tum_mats = np.zeros((len(all_keys), 7, len(common_g)), dtype=np.float64)
    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        tum_mats[ti] = mat[:, gi_s.get_indexer(gidx_c)]

    intact_cnt = tum_mats.sum(axis=1).T  # (G, 46)
    intact_log = pd.DataFrame(
        np.log2(intact_cnt / np.maximum(intact_cnt.sum(axis=0, keepdims=True), 1.0) * 1e6 + 1.0),
        index=gidx_c, columns=[f"{k[0]}::{k[1]}" for k in all_keys],
    )
    ablated_logs = {}
    for li, ln in enumerate(LIN6):
        if ln == "epithelial":
            continue
        keep_l = [j for j in range(7) if j != li]
        ab_cnt = tum_mats[:, keep_l, :].sum(axis=1).T
        ablated_logs[ln] = pd.DataFrame(
            np.log2(ab_cnt / np.maximum(ab_cnt.sum(axis=0, keepdims=True), 1.0) * 1e6 + 1.0),
            index=gidx_c, columns=intact_log.columns,
        )

    tasks_b2 = []
    for sp in specs:
        par = sp["par"]
        # Intact 46 real primary tumors
        raw_int = intact_log.reindex(sp["genes"]).fillna(0.0).to_numpy(dtype=np.float64)
        for mode in ["orig", "floor_only", "echopurge_floor"]:
            km = sp["keep_mask"] if mode == "echopurge_floor" else None
            tasks_b2.append((sp["ct"], mode, "Real46Tumors_Intact", raw_int, sp["W_full"],
                             sp["init_st"], sp["g_idx"], sp["mp_rows"], km, "row_indep", None, None))
        # Target-lineage-ablated 46 real primary tumors (zeroing only target parent lineage)
        if par != "epithelial":
            raw_ab = ablated_logs[par].reindex(sp["genes"]).fillna(0.0).to_numpy(dtype=np.float64)
            for mode in ["orig", "floor_only", "echopurge_floor"]:
                km = sp["keep_mask"] if mode == "echopurge_floor" else None
                tasks_b2.append((sp["ct"], mode, "Real46Tumors_TargetLineageAblated", raw_ab, sp["W_full"],
                                 sp["init_st"], sp["g_idx"], sp["mp_rows"], km, "row_indep", None, None))

    df_ab = pd.DataFrame([r for sub in ex.map(_nmf_30boot_flexible_worker, tasks_b2) for r in sub])
    df_ab["is_non_epi"] = df_ab["CellType"] != "Epithelial.cells"
    df_ab.to_csv(V2_DIR / "v13_real46_lineage_ablated_vs_intact_ecotyper69.tsv", sep="\t", index=False)
    print("\n--- B2: IN-DISTRIBUTION LINEAGE-ABLATED REAL 46 PRIMARY TUMORS vs INTACT 46 TUMORS ---")
    print(df_ab.groupby(["Cohort", "Mode", "is_non_epi"]).agg(
        n_states=("ID", "count"), n_testable=("n_markers_kept", lambda x: int((x >= 4).sum())),
        n_pass=("Pass_QC", "sum"), pct_pass=("Pass_QC", lambda x: round(100.0 * x.mean(), 1)),
        med_Z=("Z", "median"),
    ).reset_index().to_string(index=False), flush=True)

    # ---- B3: covariance-preserving block-permutation null on DepMap (n=899 pure carcinoma) ----
    hgnc = pd.read_table(HGNC_PATH, usecols=["symbol", "location"], low_memory=False).dropna()
    gene_to_arm = {}
    for sym, loc in zip(hgnc["symbol"], hgnc["location"]):
        m = re.match(r"^([0-9XY]+[pq])", str(loc).strip())
        if m:
            gene_to_arm[str(sym)] = m.group(1)

    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    carc899_ids = [c for c in expr_dm.columns if c in models.index and models.loc[c, "OncotreeLineage"] not in NON_CARC]
    dm899 = expr_dm.loc[:, carc899_ids]
    print(f"\nRunning covariance-preserving block-permutation nulls on DepMap pure carcinoma (n={dm899.shape[1]})...", flush=True)

    tasks_b3 = []
    for sp in specs:
        raw_sub = dm899.reindex(sp["genes"]).fillna(0.0).to_numpy(dtype=np.float64)
        # Block IDs 1: Chromosome arm blocks (genes on same chr arm permuted jointly)
        arm_labels = np.array([gene_to_arm.get(g, f"unmapped_{i}") for i, g in enumerate(sp["genes"])], dtype=object)
        # Block IDs 2: Empirical co-expression clusters (8 clusters per cell-type W matrix on DepMap899)
        sc_tmp = _scale_rows_r(raw_sub)
        n_cl = min(8, max(2, len(sp["genes"]) // 10))
        if len(sp["genes"]) >= n_cl + 2 and np.abs(sc_tmp).sum() > 0:
            corr_m = np.corrcoef(sc_tmp)
            corr_m = np.nan_to_num(corr_m, nan=0.0)
            dist_m = np.clip(1.0 - np.abs(corr_m), 0.0, 2.0)
            np.fill_diagonal(dist_m, 0.0)
            cl_labels = AgglomerativeClustering(n_clusters=n_cl, metric="precomputed", linkage="average").fit_predict(dist_m)
        else:
            cl_labels = np.arange(len(sp["genes"]))

        tasks_b3.append((sp["ct"], "orig", "DepMap899_RowIndepNull", raw_sub, sp["W_full"],
                         sp["init_st"], sp["g_idx"], sp["mp_rows"], None, "row_indep", None, None))
        tasks_b3.append((sp["ct"], "orig", "DepMap899_ChrArmBlockNull", raw_sub, sp["W_full"],
                         sp["init_st"], sp["g_idx"], sp["mp_rows"], None, "chr_arm_block", arm_labels, None))
        tasks_b3.append((sp["ct"], "orig", "DepMap899_CorrModuleBlockNull", raw_sub, sp["W_full"],
                         sp["init_st"], sp["g_idx"], sp["mp_rows"], None, "corr_module_block", cl_labels, None))
        tasks_b3.append((sp["ct"], "echopurge_floor", "DepMap899_EchoPurge_ChrArmBlockNull", raw_sub, sp["W_full"],
                         sp["init_st"], sp["g_idx"], sp["mp_rows"], sp["keep_mask"], "chr_arm_block", arm_labels, None))

    df_blk = pd.DataFrame([r for sub in ex.map(_nmf_30boot_flexible_worker, tasks_b3) for r in sub])
    df_blk["is_non_epi"] = df_blk["CellType"] != "Epithelial.cells"
    df_blk.to_csv(V2_DIR / "v13_depmap899_block_permutation_null_comparison.tsv", sep="\t", index=False)
    print("--- B3: COVARIANCE-PRESERVING BLOCK-PERMUTATION NULL ON DEPMAP (n=899) ---")
    print(df_blk.groupby(["Cohort", "Mode", "PermNull", "is_non_epi"]).agg(
        n_states=("ID", "count"), n_testable=("n_markers_kept", lambda x: int((x >= 4).sum())),
        n_pass=("Pass_QC", "sum"), pct_pass=("Pass_QC", lambda x: round(100.0 * x.mean(), 1)),
        med_Z=("Z", "median"),
    ).reset_index().to_string(index=False), flush=True)

    # ---- B4: known-positive target-lineage spike-in titration (0%, 0.5%, 1%, 2%, 5%, 10%, 20%) ----
    print("\nRunning Known-Positive Spike-In Titration (0% -> 20% target lineage into 46 ablated real tumors)...", flush=True)
    spike_fracs = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
    # For each non-epi lineage, get normalized real patient-specific target profiles (for tumors with >= 500 parent UMIs;
    # For tumors lacking that lineage, sample a donor patient profile deterministically so all 46 tumors have realistic variance)
    rng_sp = np.random.default_rng(777)
    lin_profiles = {}
    lin_true_log = {}
    for li, ln in enumerate(LIN6):
        if ln == "epithelial":
            continue
        libs = tum_mats[:, li, :].sum(axis=1)
        valid_donors = np.flatnonzero(libs >= 500.0)
        prof = np.zeros((len(all_keys), len(common_g)), dtype=np.float64)
        for ti in range(len(all_keys)):
            src = ti if libs[ti] >= 500.0 else int(rng_sp.choice(valid_donors))
            prof[ti] = tum_mats[src, li, :] / tum_mats[src, li, :].sum()
        lin_profiles[ln] = prof  # Rows sum to 1 (46, G)
        lin_true_log[ln] = pd.DataFrame(np.log2(prof.T * 1e6 + 1.0), index=gidx_c, columns=intact_log.columns)

    # Precompute fixed unmodified true state scores inside the pure spiked-in target lineage cells for each of 63 states
    fixed_gt_scores = {}
    for sp in specs:
        if sp["par"] == "epithelial":
            continue
        tmat = lin_true_log[sp["par"]].reindex(sp["genes"]).fillna(0.0).to_numpy(dtype=np.float64)
        s2i = {s: i for i, s in enumerate(sp["init_st"])}
        for fs, ins in sp["mp_rows"]:
            gm = sp["g_idx"] == s2i[ins]
            if gm.sum() >= 2:
                sub = tmat[gm, :]
                mu = sub.mean(axis=1, keepdims=True)
                sd = sub.std(axis=1, ddof=1, keepdims=True)
                sd[sd < 1e-12] = 1.0
                fixed_gt_scores[f"{sp['ct']}_{fs}"] = ((sub - mu) / sd).mean(axis=0)

    tasks_b4 = []
    for f_sp in spike_fracs:
        # Build spiked-in log2(CPM+1) matrix per non-epithelial lineage
        spiked_logs = {}
        for li, ln in enumerate(LIN6):
            if ln == "epithelial":
                continue
            keep_l = [j for j in range(7) if j != li]
            bg_cnt = tum_mats[:, keep_l, :].sum(axis=1)  # (46, G)
            bg_prof = bg_cnt / np.maximum(bg_cnt.sum(axis=1, keepdims=True), 1.0)
            mix_prof = (1.0 - f_sp) * bg_prof + f_sp * lin_profiles[ln]
            spiked_logs[ln] = pd.DataFrame(
                np.log2(mix_prof.T * 1e6 + 1.0), index=gidx_c, columns=intact_log.columns
            )
        for sp in specs:
            if sp["par"] == "epithelial":
                continue
            raw_sub = spiked_logs[sp["par"]].reindex(sp["genes"]).fillna(0.0).to_numpy(dtype=np.float64)
            cname = f"SpikeIn_{100.0*f_sp:.1f}pct"
            for mode in ["orig", "floor_only", "echopurge_floor"]:
                km = sp["keep_mask"] if mode == "echopurge_floor" else None
                gt_use = fixed_gt_scores if f_sp > 0.0 else None
                tasks_b4.append((sp["ct"], mode, cname, raw_sub, sp["W_full"],
                                 sp["init_st"], sp["g_idx"], sp["mp_rows"], km, "row_indep", None, gt_use))

    df_sp = pd.DataFrame([r for sub in ex.map(_nmf_30boot_flexible_worker, tasks_b4) for r in sub])
    df_sp["SpikeIn_pct"] = df_sp["Cohort"].str.extract(r"SpikeIn_([0-9.]+)pct").astype(float)
    df_sp.to_csv(V2_DIR / "v13_spikein_titration_63nonepi_4endpoints.tsv", sep="\t", index=False)

    # Summarize all 4 endpoints side-by-side cleanly
    sp_sum_rows = []
    for (f_pct, mode), grp in df_sp.groupby(["SpikeIn_pct", "Mode"], sort=True):
        testable = grp[grp["n_markers_kept"] >= 4]
        passed_all = int(grp["Pass_QC"].sum())
        passed_test = int(testable["Pass_QC"].sum())
        sp_sum_rows.append(dict(
            SpikeIn_pct=f_pct, Mode=mode,
            Testable_Coverage_n=len(testable), Testable_Coverage_pct=round(100.0 * len(testable) / 63.0, 1),
            Pass_of_All63_n=passed_all, Pass_of_All63_pct=round(100.0 * passed_all / 63.0, 1),
            Pass_of_Testable_pct=round(100.0 * passed_test / max(len(testable), 1), 1),
            Med_Z_Testable=round(float(testable["Z"].median()), 2) if len(testable) else np.nan,
            Med_FixedTruth_State_rho_All=round(float(grp["rho_H_vs_TrueState"].median()), 3),
            Med_FixedTruth_State_rho_Testable=round(float(testable["rho_H_vs_TrueState"].median()), 3) if len(testable) else np.nan,
        ))
    sp_sum = pd.DataFrame(sp_sum_rows)
    sp_sum.to_csv(V2_DIR / "v13_spikein_titration_4endpoints_summary.tsv", sep="\t", index=False)
    print(f"\n--- B4: KNOWN-POSITIVE SPIKE-IN TITRATION — ALL 4 ENDPOINTS SIDE-BY-SIDE ({time.time()-t0:.1f}s) ---")
    print(sp_sum.to_string(index=False), flush=True)
    return df_pdx, df_ab, df_blk, sp_sum


def main():
    t_start = time.time()
    verify_end_to_end_r_parity()

    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    all_genes = set(cat_df["gene"].astype(str).unique())
    for wf in ECO_W_DIR.glob("*__W.txt"):
        W_df = pd.read_table(wf, index_col=0, usecols=[0])
        all_genes.update(r[:-5] for r in W_df.index if r.endswith("__pos"))

    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        run_native_bayesprism_benchmark(samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train, ex)
        run_negative_controls_and_spikein(samples_all, expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, ex)

    print(f"\n[DONE] Completed in {time.time() - t_start:.1f}s -> {V2_DIR}", flush=True)


if __name__ == "__main__":
    main()
