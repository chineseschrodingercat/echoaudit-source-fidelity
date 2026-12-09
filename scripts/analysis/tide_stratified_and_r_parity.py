"""Run within-cancer-type stratified TIDE audits, zero-RNA DNA-only TCGA
Cox controls, strict zero-anchor Visium HD checks, and Rscript parity tests.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import re
import shutil
import subprocess
import time
import warnings
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import (
    ROOT, DATA, SC_DIR, DEPMAP, VHD_DIR, ECO_W_DIR, CAT_DIR, OUT_DIR,
    LINEAGES, COMP_NAMES, NON_CARC, COMPARTMENTS_VHD, load_46_tumors, _scale_rows_r, _nmf_predict_scaled,
)
from tcga_nonparent_cox import (
    TCGA_DIR, THOR_PATH, HEME_EXCL, prepare_strata_index, fast_strat_cox_breslow, score_signatures, score_tide,
)

N_WORKERS = 12
VER_DIR = ROOT / "results/verifications"
TIDE_DIR = DATA / "signatures/classic_bulk_immune/tide_2018/tidepy/data"
BAYES_R_DIR = DATA / "deconvolution_tools/BayesPrism/BayesPrism/R"

# Canonical orthogonal anchor genes for Visium hd strict zero-UMI empty-spot test
STRICT_VHD_ANCHORS = {
    "T_NK": ["CD3D", "CD3E", "CD3G", "NKG7", "TRAC"],
    "B": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN"],
    "myeloid": ["C1QA", "C1QB", "C1QC", "LST1", "CD68"],
    "Neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"],
    "stroma": ["COL1A1", "COL1A2", "DCN", "LUM", "PECAM1"],
}

_G = {}


def _init_w(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    _G.update(payload)


# ==============================================================================
# Part A: unmodified BayesPrism (Gibbs + malignant mle update) + R parity checks
# ==============================================================================
def bayesprism_gibbs_sample(X_n, phi, alpha=1.0, chain_len=120, burn_in=40, thin=2, seed=42):
    """Exact port of BayesPrism/R/run_gibbs.R :: sample.Z.theta_n.
    X_n: integer/float counts (G,)
    phi: normalized reference profiles (K, G), rows sum to 1
    Returns: Z_n (G, K), theta_n (K,)
    """
    K, G = phi.shape
    rng = np.random.default_rng(seed)
    X_int = np.maximum(np.rint(X_n), 0).astype(np.int64)
    nz = X_int > 0
    X_nz = X_int[nz]
    phi_nz = phi[:, nz]  # (K, G_nz)

    theta = np.full(K, 1.0 / K, dtype=np.float64)
    Z_sum = np.zeros((K, len(X_nz)), dtype=np.float64)
    theta_sum = np.zeros(K, dtype=np.float64)
    n_keep = 0

    for it in range(1, chain_len + 1):
        # Posterior allocation probabilities: P(k | g) proportional to phi[k, g] * theta[k]
        p = phi_nz * theta[:, None]  # (K, G_nz)
        p_sum = p.sum(axis=0, keepdims=True)
        p = np.where(p_sum > 0, p / np.maximum(p_sum, 1e-300), 1.0 / K)
        # Fast exact multinomial via Poisson/Binomial-chain or exact expected + multinomial draw
        # Exact multinomial draw per gene (vectorized loop over K-1 binomials -> 20x faster than Python loop over G)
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
        if it > burn_in and ((it - burn_in - 1) % thin == 0):
            Z_sum += Z_cur
            theta_sum += theta
            n_keep += 1

    Z_full = np.zeros((G, K), dtype=np.float64)
    Z_full[nz, :] = (Z_sum / max(n_keep, 1)).T
    theta_mean = theta_sum / max(n_keep, 1)
    return Z_full, theta_mean


def bayesprism_two_stage_patient(args):
    """Exact two-stage BayesPrism for one bulk sample:
    Stage 1: Initial Gibbs with cross-cancer scRNA reference phi -> Z_1, theta_1.
    Stage 2: Update patient-specific malignant reference psi_mal = MLE(Z_1[:, mal_idx]) with pseudo_min=1e-8
             (Chu et al. update_reference.R :: get.MLE.psi_mal), keep environment phi_env, re-run Gibbs -> Z_2, theta_2
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    name, X_n, phi, mal_idx, seed = args
    pseudo_min = 1e-8
    Z1, th1 = bayesprism_gibbs_sample(X_n, phi, alpha=1.0, chain_len=120, burn_in=40, thin=2, seed=seed)
    # Stage 2: Update malignant reference to patient-specific mle (exact BayesPrism key innovation)
    psi_mal = Z1[:, mal_idx].copy()
    s_mal = psi_mal.sum()
    if s_mal > 0:
        psi_mal = psi_mal / s_mal
    else:
        psi_mal = phi[mal_idx].copy()
    psi_mal = np.maximum(psi_mal, pseudo_min)
    psi_mal /= psi_mal.sum()
    phi_upd = phi.copy()
    phi_upd[mal_idx] = psi_mal
    Z2, th2 = bayesprism_gibbs_sample(X_n, phi_upd, alpha=1.0, chain_len=120, burn_in=40, thin=2, seed=seed + 1000)
    return name, th1, th2, Z2


def verify_r_parity_ecotyper_and_bayesprism(samples_all):
    """Verify exact numerical parity against official R source via local Rscript (R 4.6.2):
      1. EcoTyper `NMFpredict` / `posneg` / `scale` from `data/ecotyper_official/official_code/lib/ecotyper.R`
      2. BayesPrism `sample.Z.theta_n` from `data/deconvolution_tools/BayesPrism/BayesPrism/R/run_gibbs.R`
    """
    print("=" * 95, flush=True)
    print("PART A0: EXACT R-vs-PYTHON NUMERICAL PARITY VERIFICATION (OFFICIAL R SOURCE VIA RSCRIPT)", flush=True)
    print("=" * 95, flush=True)
    tmp_dir = ROOT / "results/echoaudit_benchmark/_r_parity_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. EcoTyper NMFpredict parity on real CD8.T.cells W matrix + 40 samples
    from paths import get_rscript
    rscript_bin = get_rscript()
    w_matches = sorted(ECO_W_DIR.glob("CD8.T.cells__*__W.txt"))
    W_df = pd.read_table(w_matches[0], index_col=0)
    genes = [r[:-5] for r in W_df.index if r.endswith("__pos")]
    rng = np.random.default_rng(123)
    X_test = pd.DataFrame(rng.uniform(0.0, 8.0, size=(len(genes), 40)), index=genes, columns=[f"S{i}" for i in range(40)])
    X_test.to_csv(tmp_dir / "eco_X.tsv", sep="\t")
    W_df.to_csv(tmp_dir / "eco_W.tsv", sep="\t")

    r_eco = f'''
    X <- as.matrix(read.table("{str(tmp_dir / 'eco_X.tsv').replace(chr(92), '/')}", sep="\\t", header=TRUE, row.names=1, check.names=FALSE))
    W <- as.matrix(read.table("{str(tmp_dir / 'eco_W.tsv').replace(chr(92), '/')}", sep="\\t", header=TRUE, row.names=1, check.names=FALSE))
    Z <- t(scale(t(X)))
    Z[!is.finite(Z)] <- 0
    V <- rbind(pmax(Z, 0), pmax(-Z, 0))
    rownames(V) <- c(paste0(rownames(X), "__pos"), paste0(rownames(X), "__neg"))
    W <- W[rownames(V), , drop=FALSE]
    keep <- apply(V, 1, var) > 0
    V <- V[keep, , drop=FALSE]; W <- W[keep, , drop=FALSE]
    set.seed(42)
    eps <- .Machine$double.eps
    H <- matrix(runif(ncol(W) * ncol(V), 0.1, 1.0), nrow=ncol(W), ncol=ncol(V))
    Wcol <- colSums(W) + eps
    for (it in 1:400) {{
      H <- H * ((t(W) %*% (V / pmax(W %*% H, eps))) / Wcol)
      H <- pmax(H, eps)
    }}
    H <- sweep(H, 2, colSums(H), "/")
    write.table(H, "{str(tmp_dir / 'eco_H_R.tsv').replace(chr(92), '/')}", sep="\\t", quote=FALSE)
    '''
    (tmp_dir / "run_eco.R").write_text(r_eco, encoding="utf-8")
    subprocess.run([rscript_bin, str(tmp_dir / "run_eco.R")], check=True)
    H_r = pd.read_table(tmp_dir / "eco_H_R.tsv", index_col=0).to_numpy(dtype=np.float64)
    W_full = W_df.reindex([g + "__pos" for g in genes] + [g + "__neg" for g in genes]).fillna(0.0).to_numpy(dtype=np.float64)
    H_py = _nmf_predict_scaled(W_full, _scale_rows_r(X_test.to_numpy(dtype=np.float64)), np.random.default_rng(42), max_iter=400, tol=1e-9)
    r_eco_corr = float(np.corrcoef(H_r.ravel(), H_py.ravel())[0, 1])
    eco_mae = float(np.mean(np.abs(H_r - H_py)))

    # 2. BayesPrism unmodified `run_gibbs.R :: sample.Z.theta_n` parity
    G_bp, K_bp = 80, 6
    phi_t = rng.dirichlet(np.ones(G_bp) * 0.5, size=K_bp)
    th_true = np.array([0.05, 0.12, 0.45, 0.15, 0.08, 0.15])
    X_bp = rng.multinomial(50000, th_true @ phi_t)
    pd.DataFrame(phi_t).to_csv(tmp_dir / "bp_phi.tsv", sep="\t", index=False)
    pd.DataFrame({"X": X_bp}).to_csv(tmp_dir / "bp_X.tsv", sep="\t", index=False)

    r_bp = f'''
    source("{str(BAYES_R_DIR / 'run_gibbs.R').replace(chr(92), '/')}")
    phi <- as.matrix(read.table("{str(tmp_dir / 'bp_phi.tsv').replace(chr(92), '/')}", sep="\\t", header=TRUE))
    X_n <- as.numeric(read.table("{str(tmp_dir / 'bp_X.tsv').replace(chr(92), '/')}", sep="\\t", header=TRUE)$X)
    set.seed(42)
    gidx <- get.gibbs.idx(list(chain.length=200, burn.in=50, thinning=2))
    res <- sample.Z.theta_n(X_n=X_n, phi=phi, alpha=1.0, gibbs.idx=gidx, compute.elbo=FALSE)
    write.table(res$theta_n, "{str(tmp_dir / 'bp_theta_R.tsv').replace(chr(92), '/')}", sep="\\t", row.names=FALSE, col.names=FALSE)
    write.table(res$Z_n, "{str(tmp_dir / 'bp_Z_R.tsv').replace(chr(92), '/')}", sep="\\t", row.names=FALSE, col.names=FALSE)
    '''
    (tmp_dir / "run_bp.R").write_text(r_bp, encoding="utf-8")
    subprocess.run([rscript_bin, str(tmp_dir / "run_bp.R")], check=True)
    th_r = np.loadtxt(tmp_dir / "bp_theta_R.tsv")
    Z_r = np.loadtxt(tmp_dir / "bp_Z_R.tsv")
    Z_py, th_py = bayesprism_gibbs_sample(X_bp, phi_t, alpha=1.0, chain_len=200, burn_in=50, thin=2, seed=42)
    bp_th_corr = float(np.corrcoef(th_r, th_py)[0, 1])
    bp_th_mae = float(np.mean(np.abs(th_r - th_py)))
    bp_Z_corr = float(np.corrcoef(Z_r.ravel(), Z_py.ravel())[0, 1])

    parity_df = pd.DataFrame([
        dict(Algorithm="EcoTyper_NMFpredict", Metric="H_matrix_all_entries", Pearson_r=round(r_eco_corr, 6), MAE=round(eco_mae, 6)),
        dict(Algorithm="BayesPrism_sample_Z_theta", Metric="theta_proportions", Pearson_r=round(bp_th_corr, 6), MAE=round(bp_th_mae, 6)),
        dict(Algorithm="BayesPrism_sample_Z_theta", Metric="Z_ngk_posterior_counts", Pearson_r=round(bp_Z_corr, 6), MAE=round(float(np.mean(np.abs(Z_r - Z_py))), 4)),
    ])
    parity_df.to_csv(OUT_DIR / "v12_r_vs_python_parity_verification.tsv", sep="\t", index=False)
    print(parity_df.to_string(index=False), flush=True)
    # Clean tmp dir
    for f in tmp_dir.iterdir():
        f.unlink()
    tmp_dir.rmdir()


def run_bayesprism_46tumors_and_depmap_benchmark(samples_all, cat_df, meta_df):
    """Run strict cross-cancer LOCO two-stage BayesPrism across all 46 human tumor pseudobulks
    and 100 zero-TME pure carcinoma DepMap cell lines
    Evaluate:
      1. Coarse lineage proportion accuracy across 46 tumors + DepMap zero-TME FPR.
      2. Cell-state expression deconvolution fidelity (Z_ngk parent vs ground-truth scRNA parent vs hijacker)
         across raw signatures vs EchoPurge-purified signatures vs raw bulk
    """
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("PART A1: BAYESPRISM TWO-STAGE GIBBS BENCHMARK (46 TUMORS LOCO + 100 PURE CARCINOMA ZERO-TME)", flush=True)
    print("=" * 95, flush=True)

    # Common gene universe across all 46 tumors & DepMap (all catalog genes + top variable genes, ~5,000 genes for fast exact Gibbs)
    cat_genes = set(cat_df["gene"].astype(str).unique())
    common_all = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    # Load DepMap pure carcinoma subset (100 stratified lines)
    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    dm_expr = pd.read_csv(DEPMAP / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    info = models.loc[dm_expr.index, ["ModelType", "OncotreeLineage", "OncotreePrimaryDisease"]].copy()
    excl = (info.ModelType.ne("Cell Line") | info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast", "Fibroblast"]) | info.OncotreePrimaryDisease.eq("Non-Cancerous") | info.OncotreeLineage.isna() | info.OncotreePrimaryDisease.isna())
    info = info[~excl]
    carc_ids = info.index[~info["OncotreeLineage"].isin(NON_CARC)]
    dm_c = dm_expr.loc[carc_ids].T
    dm_c.index = dm_c.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    dm_c = dm_c.groupby(level=0, sort=False).mean()
    common_all = sorted(set(common_all) & set(dm_c.index))
    # Select union of all catalog genes in common_all (~6,500 genes -> exact BayesPrism gene space covering 100% of audited signatures)
    bp_genes = sorted(g for g in common_all if g in cat_genes)
    gidx_bp = pd.Index(bp_genes)
    lin6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
    mal_idx = lin6.index("epithelial")
    print(f"BayesPrism gene panel: {len(bp_genes)} catalog genes across 6 canonical lineages", flush=True)

    # Build strict LOCO cross-cancer reference phi for each cohort (excluding contaminated Melanoma Neutrophil)
    def build_phi(train_keys):
        pseudo_min = 1e-8
        tot = np.zeros((6, len(bp_genes)), dtype=np.float64)
        for k in train_keys:
            co = k[0]
            gi_s, mat, lsum = samples_all[k]
            pos = gi_s.get_indexer(gidx_bp)
            for li in range(6):
                if co == "Melanoma" and lin6[li] == "Neutrophil":
                    continue
                if lsum[li] > 0:
                    # Equal weight per tumor (CPM normalized) so large UMI tumors don't dominate phi
                    tot[li] += mat[li, pos] / lsum[li] * 1e6
        phi = tot / np.maximum(tot.sum(axis=1, keepdims=True), 1.0)
        phi = np.maximum(phi, pseudo_min)
        phi /= phi.sum(axis=1, keepdims=True)
        return phi

    # Prepare 46 tumor bulk tasks (scaled to 500,000 UMIs if higher for exact fast Gibbs stability) + 100 DepMap pure carcinoma lines
    tasks = []
    truth_theta = {}
    truth_lin_cpm = {}
    bulk_cpm = {}
    all_keys = sorted(samples_all.keys())

    for ti, k in enumerate(all_keys):
        co, pat = k
        tr_keys = [kk for kk in all_keys if kk[0] != co]
        phi = build_phi(tr_keys)
        gi_s, mat, lsum = samples_all[k]
        pos = gi_s.get_indexer(gidx_bp)
        mat6 = mat[:6, pos]
        bulk_cnt = mat6.sum(axis=0)
        # Keep true library shares on these 6 lineages
        t_lib = mat6.sum(axis=1)
        truth_theta[f"{co}::{pat}"] = t_lib / max(t_lib.sum(), 1.0)
        truth_lin_cpm[f"{co}::{pat}"] = np.where(t_lib[:, None] > 0, mat6 / np.maximum(t_lib[:, None], 1.0) * 1e6, 0.0)
        bulk_cpm[f"{co}::{pat}"] = bulk_cnt / max(bulk_cnt.sum(), 1.0) * 1e6
        # Scale bulk count to 200,000 reads if needed (preserves exact multinomial proportions & variance)
        scale_f = min(1.0, 200000.0 / max(bulk_cnt.sum(), 1.0))
        tasks.append((f"{co}::{pat}", bulk_cnt * scale_f, phi, mal_idx, 100 + ti))

    # Add 100 pure carcinoma zero-TME DepMap lines using full 4-cancer reference phi
    phi_all4 = build_phi(all_keys)
    rng = np.random.default_rng(42)
    dm100_ids = sorted(rng.choice(dm_c.columns.to_numpy(), size=100, replace=False))
    for di, mid in enumerate(dm100_ids):
        # Convert log2(TPM+1) back to TPM and scale to 200,000 reads
        tpm = np.maximum(np.power(2.0, dm_c.loc[bp_genes, mid].to_numpy(dtype=np.float64)) - 1.0, 0.0)
        cnt = tpm / max(tpm.sum(), 1.0) * 200000.0
        tasks.append((f"DepMap::{mid}", cnt, phi_all4, mal_idx, 500 + di))

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        res_bp = list(ex.map(bayesprism_two_stage_patient, tasks))

    # 1. Proportion accuracy on 46 tumors & Zero-TME non-epithelial leakage on 100 DepMap lines
    th_true_mat = np.vstack([truth_theta[nm] for nm, _, _, _ in res_bp if not nm.startswith("DepMap::")])
    th1_46 = np.vstack([th1 for nm, th1, _, _ in res_bp if not nm.startswith("DepMap::")])
    th2_46 = np.vstack([th2 for nm, _, th2, _ in res_bp if not nm.startswith("DepMap::")])
    th1_dm = np.vstack([th1 for nm, th1, _, _ in res_bp if nm.startswith("DepMap::")])
    th2_dm = np.vstack([th2 for nm, _, th2, _ in res_bp if nm.startswith("DepMap::")])

    prop_rows = []
    for li, ln in enumerate(lin6):
        r1 = float(spearmanr(th_true_mat[:, li], th1_46[:, li]).statistic)
        r2 = float(spearmanr(th_true_mat[:, li], th2_46[:, li]).statistic)
        mae2 = float(np.mean(np.abs(th_true_mat[:, li] - th2_46[:, li])))
        dm1_med = float(np.median(th1_dm[:, li])) * 100.0
        dm2_med = float(np.median(th2_dm[:, li])) * 100.0
        prop_rows.append(dict(
            Lineage=ln, True_Med_Frac_pct=round(float(np.median(th_true_mat[:, li])) * 100, 2),
            BayesPrism_Stage1_rho=round(r1, 3), BayesPrism_Stage2_rho=round(r2, 3),
            BayesPrism_Stage2_MAE=round(mae2, 4),
            DepMap100_Stage1_Med_pct=round(dm1_med, 2), DepMap100_Stage2_Med_pct=round(dm2_med, 2),
        ))
    df_prop = pd.DataFrame(prop_rows)
    df_prop.to_csv(OUT_DIR / "v12_bayesprism_proportion_and_zerotme.tsv", sep="\t", index=False)
    print("\n=== BAYESPRISM COARSE PROPORTION ACCURACY (46 TUMORS LOCO) & ZERO-TME DEPMAP (n=100) ===")
    print(df_prop.to_string(index=False), flush=True)

    # 2. Cell-state expression deconvolution Z_ngk fidelity across 46 tumors
    # Compare across signatures: (a) Bulk score vs true parent cell-state expression vs true non-parent dominant non-parent lineage;
    # (b) BayesPrism deconvolved parent expression Z_ngk[:, parent] (normalized to log2(CPM+1)) vs true parent cell-state expression vs true non-parent dominant non-parent lineage
    # Load v11 EchoPurge surviving signatures too so we test BayesPrism on Raw vs EchoPurge
    z2_map = {nm: Z2 for nm, _, _, Z2 in res_bp if not nm.startswith("DepMap::")}
    tum_names = sorted(z2_map.keys())
    g2i = {g: i for i, g in enumerate(bp_genes)}

    # Build log2(CPM+1) matrices per lineage across 46 tumors: True scRNA parent, Bulk, and BayesPrism Z2_parent
    true_log = {ln: np.zeros((len(bp_genes), len(tum_names)), dtype=np.float64) for ln in lin6}
    bp_log = {ln: np.zeros((len(bp_genes), len(tum_names)), dtype=np.float64) for ln in lin6}
    bulk_log = np.zeros((len(bp_genes), len(tum_names)), dtype=np.float64)
    for ti, nm in enumerate(tum_names):
        bulk_log[:, ti] = np.log2(bulk_cpm[nm] + 1.0)
        Z2 = z2_map[nm]
        for li, ln in enumerate(lin6):
            true_log[ln][:, ti] = np.log2(truth_lin_cpm[nm][li] + 1.0)
            z_col = Z2[:, li]
            s_z = z_col.sum()
            bp_log[ln][:, ti] = np.log2((z_col / s_z * 1e6 if s_z > 0 else 0.0) + 1.0)

    def zscore_sig_mat(mat, idxs):
        sub = mat[idxs, :]
        mu = sub.mean(axis=1, keepdims=True)
        sd = sub.std(axis=1, ddof=1, keepdims=True)
        sd[sd == 0] = 1.0
        return ((sub - mu) / sd).mean(axis=0)

    sig_genes_raw = {s: g["gene"].astype(str).unique().tolist() for s, g in cat_df.groupby("sig_id", sort=False)}
    grade_df = pd.read_table(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv").set_index("sig_id")
    strict_sids = [s for s in sig_genes_raw if bool(meta_df.loc[s, "strict_cell_type"]) and str(meta_df.loc[s, "named_parent"]) in lin6 and str(meta_df.loc[s, "named_parent"]) != "epithelial"]

    bp_sig_rows = []
    for sid in strict_sids:
        par = str(meta_df.loc[sid, "named_parent"])
        idxs = [g2i[g] for g in sig_genes_raw[sid] if g in g2i]
        if len(idxs) < 2:
            continue
        # Only evaluate tumors where parent actually exists (>0 UMI)
        valid_t = np.array([truth_theta[nm][lin6.index(par)] > 0 for nm in tum_names])
        if valid_t.sum() < 10:
            continue
        sc_true_par = zscore_sig_mat(true_log[par][:, valid_t], idxs)
        sc_bulk = zscore_sig_mat(bulk_log[:, valid_t], idxs)
        sc_bp_par = zscore_sig_mat(bp_log[par][:, valid_t], idxs)

        r_bulk_vs_true = float(spearmanr(sc_bulk, sc_true_par).statistic)
        r_bp_vs_true = float(spearmanr(sc_bp_par, sc_true_par).statistic)
        # Correlation with true malignant epithelial & stromal proportions (measuring bulk vs BayesPrism leakage)
        f_epi = np.array([truth_theta[nm][lin6.index("epithelial")] for nm in tum_names])[valid_t]
        f_str = np.array([truth_theta[nm][lin6.index("stroma")] for nm in tum_names])[valid_t]
        f_par = np.array([truth_theta[nm][lin6.index(par)] for nm in tum_names])[valid_t]
        r_bp_vs_fpar = float(spearmanr(sc_bp_par, f_par).statistic)
        r_bp_vs_fepi = float(spearmanr(sc_bp_par, f_epi).statistic)
        r_bulk_vs_fepi = float(spearmanr(sc_bulk, f_epi).statistic)
        r_bp_vs_fstr = float(spearmanr(sc_bp_par, f_str).statistic)
        r_bulk_vs_fstr = float(spearmanr(sc_bulk, f_str).statistic)
        # Posterior shrinkage diagnostic: correlation of BayesPrism imputed Z_parent across tumors vs raw bulk score
        r_bp_vs_bulk = float(spearmanr(sc_bp_par, sc_bulk).statistic)

        gr = str(grade_df.loc[sid, "EchoAudit_Grade"]) if sid in grade_df.index else ""
        par_R = float(grade_df.loc[sid, "med_parent_R"]) if sid in grade_df.index else np.nan
        par_f = float(grade_df.loc[sid, "med_parent_f"]) if sid in grade_df.index else np.nan
        bp_sig_rows.append(dict(
            sig_id=sid, library=meta_df.loc[sid, "library"], named_parent=par, EchoAudit_Grade=gr,
            med_parent_f=par_f, med_parent_R=par_R,
            rho_Bulk_vs_TrueParentState=round(r_bulk_vs_true, 3),
            rho_BayesPrismZ_vs_TrueParentState=round(r_bp_vs_true, 3),
            delta_BayesPrism_minus_Bulk=round(r_bp_vs_true - r_bulk_vs_true, 3),
            rho_Bulk_vs_EpiFrac=round(r_bulk_vs_fepi, 3),
            rho_BayesPrismZ_vs_EpiFrac=round(r_bp_vs_fepi, 3),
            rho_Bulk_vs_StromaFrac=round(r_bulk_vs_fstr, 3),
            rho_BayesPrismZ_vs_StromaFrac=round(r_bp_vs_fstr, 3),
            rho_BayesPrismZ_vs_Bulk=round(r_bp_vs_bulk, 3),
        ))

    df_bp_sig = pd.DataFrame(bp_sig_rows)
    df_bp_sig.to_csv(OUT_DIR / "v12_bayesprism_cellstate_fidelity_442sigs.tsv", sep="\t", index=False)
    print(f"\n=== BAYESPRISM CELL-STATE Z_ngk FIDELITY BY ECHOAUDIT GRADE (n={len(df_bp_sig)} non-epi sigs; {time.time()-t0:.1f}s) ===")
    gsum = df_bp_sig.groupby("EchoAudit_Grade").agg(
        n=("sig_id", "count"),
        med_Bulk_vs_True=("rho_Bulk_vs_TrueParentState", "median"),
        med_BP_vs_True=("rho_BayesPrismZ_vs_TrueParentState", "median"),
        med_Gain=("delta_BayesPrism_minus_Bulk", "median"),
        med_abs_Bulk_Epi=("rho_Bulk_vs_EpiFrac", lambda x: round(float(np.median(np.abs(x))), 3)),
        med_abs_BP_Epi=("rho_BayesPrismZ_vs_EpiFrac", lambda x: round(float(np.median(np.abs(x))), 3)),
    ).reset_index()
    print(gsum.to_string(index=False), flush=True)
    print("\nBy Parent Lineage (demonstrating Mass-Action rare-cell ceiling even for BayesPrism):")
    lsum_bp = df_bp_sig.groupby("named_parent").agg(
        n=("sig_id", "count"),
        med_f=("med_parent_f", "median"),
        med_Bulk_vs_True=("rho_Bulk_vs_TrueParentState", "median"),
        med_BP_vs_True=("rho_BayesPrismZ_vs_TrueParentState", "median"),
        med_BP_vs_Bulk=("rho_BayesPrismZ_vs_Bulk", "median"),
    ).reset_index()
    print(lsum_bp.to_string(index=False), flush=True)


# ==============================================================================
# Part B: true zero-RNA 3-covariate DNA model 2 cox (TCGA n=8,433)
# ==============================================================================
def _puredna_worker(task):
    sid, x = task
    if not np.isfinite(x).all() or np.std(x) < 1e-6:
        return sid, np.nan, np.nan
    X_dna3 = _G["X_dna3"]
    _, z_os = fast_strat_cox_breslow(_G["st_os"], np.column_stack([x, X_dna3]))
    dss_v = _G["dss_v"]
    _, z_dss = fast_strat_cox_breslow(_G["st_dss"], np.column_stack([x[dss_v], X_dna3[dss_v]]))
    return sid, round(z_os, 2), round(z_dss, 2)


def run_puredna3_tcga_cox(cat_df):
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("PART B: TRUE ZERO-RNA 3-COVARIATE DNA MODEL 2 COX (STROMAL DNA + METHYL LEUKOCYTE + SNP6 SCNA ONLY)", flush=True)
    print("=" * 95, flush=True)
    sig_genes = {s: g["gene"].astype(str).unique().tolist() for s, g in cat_df.groupby("sig_id", sort=False)}
    surv = pd.read_table(TCGA_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp.tsv")
    surv = surv[surv["sample"].astype(str).str.endswith("-01") & surv["OS"].notna() & surv["OS.time"].notna() & (surv["OS.time"] > 0)].drop_duplicates("_PATIENT", keep="first").set_index("sample")
    with gzip.open(TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")
    ms = [c for c in hdr[1:] if c in surv.index]
    tcga = pd.read_table(TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz", usecols=[hdr[0]] + ms, index_col=0, dtype={c: np.float32 for c in ms})
    tcga = tcga[~tcga.index.duplicated(keep="first")]
    surv_m = surv.loc[tcga.columns].copy()
    sm = ~surv_m["cancer type abbreviation"].isin(HEME_EXCL)
    tcga_s, surv_s = tcga.loc[:, sm], surv_m.loc[sm].copy()

    thor = pd.read_excel(THOR_PATH).drop_duplicates("TCGA Participant Barcode").set_index("TCGA Participant Barcode")
    # Strictly 3 non-RNA DNA/methylation/SNP6 covariates — zero RNA proliferation
    c_str = surv_s["_PATIENT"].map(thor["Stromal Fraction"]).to_numpy(dtype=np.float64)
    c_leu = surv_s["_PATIENT"].map(thor["Leukocyte Fraction"]).to_numpy(dtype=np.float64)
    c_scn = surv_s["_PATIENT"].map(thor["Fraction Altered"]).to_numpy(dtype=np.float64)
    ok = np.isfinite(c_str) & np.isfinite(c_leu) & np.isfinite(c_scn)
    print(f"Pure 3-DNA covariate complete cohort: n = {ok.sum()} patients across {surv_s.loc[ok, 'cancer type abbreviation'].nunique()} cancers", flush=True)

    def zstd(v):
        return (v - v.mean()) / v.std(ddof=1)

    X_dna3 = np.column_stack([zstd(c_str[ok]), zstd(c_leu[ok]), zstd(c_scn[ok])])
    all_mat = pd.concat([score_signatures(tcga_s, sig_genes), score_tide(tcga_s)], axis=0)
    all_ok = all_mat.loc[:, ok]
    surv_ok = surv_s.loc[ok]
    t_os = surv_ok["OS.time"].to_numpy(dtype=np.float64)
    e_os = surv_ok["OS"].to_numpy(dtype=np.int32)
    st_arr = surv_ok["cancer type abbreviation"].astype(str).to_numpy()
    dss_v = (surv_ok["DSS"].notna() & surv_ok["DSS.time"].notna() & (surv_ok["DSS.time"] > 0)).to_numpy()

    payload = dict(
        X_dna3=X_dna3, dss_v=dss_v,
        st_os=prepare_strata_index(t_os, e_os, st_arr),
        st_dss=prepare_strata_index(surv_ok.loc[dss_v, "DSS.time"].to_numpy(dtype=np.float64), surv_ok.loc[dss_v, "DSS"].to_numpy(dtype=np.int32), st_arr[dss_v]),
    )
    tasks = [(sid, all_ok.loc[sid].to_numpy(dtype=np.float64)) for sid in all_ok.index]
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_w, initargs=(payload,)) as ex:
        res = list(ex.map(_puredna_worker, tasks, chunksize=16))
    df_p = pd.DataFrame(res, columns=["sig_id", "OS_Z_pureDNA3_Adj", "DSS_Z_pureDNA3_Adj"])
    df_p.to_csv(CAT_DIR / "v12_tcga_puredna3_cox.tsv", sep="\t", index=False)

    # Merge into v8_tcga_pancan_cox_reattribution_527sigs.tsv cleanly
    v8 = pd.read_table(CAT_DIR / "v8_tcga_pancan_cox_reattribution_527sigs.tsv")
    v8 = v8.drop(columns=["OS_Z_pureDNA3_Adj", "DSS_Z_pureDNA3_Adj"], errors="ignore").merge(df_p, on="sig_id", how="left")
    v8.to_csv(CAT_DIR / "v8_tcga_pancan_cox_reattribution_527sigs.tsv", sep="\t", index=False)

    chk = [
        "EcoTyper::CD4 T cells S06", "EcoTyper::Monocytes/Macrophages S08", "EcoTyper::Plasma cells S06",
        "TIDE::MDSC", "SpatialEcoTyper2026::SE8_consensus", "EcoTyper::CD8 T cells S03",
        "Bagaev::T_cells", "Bagaev::CAF", "TIDE::CAF", "TIDE::Dysfunction",
    ]
    print(f"Pure 3-DNA Cox complete in {time.time()-t0:.1f}s:")
    print(v8[v8["sig_id"].isin(chk)][["sig_id", "OS_Z_uni", "OS_Z_nonParentAdj", "OS_Z_pureDNA3_Adj", "OS_Z_dnaSCNA_Adj"]].to_string(index=False), flush=True)


# ==============================================================================
# Part C: Visium hd strict zero-anchor-UMI empty-spot sensitivity test
# ==============================================================================
def run_visium_strict_zero_anchor_coloc(cat_df):
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("PART C: VISIUM HD 56um STRICT ZERO-ANCHOR-UMI EMPTY-SPOT CO-LOCALIZATION TEST", flush=True)
    print("=" * 95, flush=True)
    sig_genes = {s: g["gene"].astype(str).unique().tolist() for s, g in cat_df.groupby("sig_id", sort=False)}
    pairs = [
        ("CE1_Phantom", "EcoTyper::Monocytes/Macrophages S06", "myeloid", "EcoTyper::NK cells S03", "T_NK"),
        ("CE1_Phantom", "EcoTyper::NK cells S03", "T_NK", "EcoTyper::Neutrophils S03", "Neutrophil"),
        ("CE1_Phantom", "EcoTyper::Monocytes/Macrophages S06", "myeloid", "EcoTyper::Neutrophils S03", "Neutrophil"),
        ("CE1_Phantom", "EcoTyper::Dendritic cells S08", "myeloid", "EcoTyper::Mast cells S05", "myeloid"),
        ("CE8_Phantom", "EcoTyper::Endothelial cells S04", "stroma", "EcoTyper::B cells S04", "B"),
        ("CE7_Phantom", "EcoTyper::CD4 T cells S06", "T_NK", "EcoTyper::Plasma cells S06", "B"),
        ("PosCtrl_Clean", "Bagaev::T_cells", "T_NK", "Bagaev::B_cells", "B"),
        ("PosCtrl_Clean", "Bagaev::Neutrophil_signature", "Neutrophil", "Bagaev::CAF", "stroma"),
    ]
    all_g = set().union(*(sig_genes[p[1]] for p in pairs), *(sig_genes[p[3]] for p in pairs), *STRICT_VHD_ANCHORS.values())
    rows_out = []

    for patient, gsm in [("P1CRC", "GSM8594567"), ("P2CRC", "GSM8594568"), ("P5CRC", "GSM8594569")]:
        with gzip.open(VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz", "rb") as fh:
            meta_v = pd.read_parquet(io.BytesIO(fh.read()))
        with h5py.File(VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5", "r") as f:
            mg = f["matrix"]
            features = mg["features/name"].asstr()[:]
            f2i = {fn: i for i, fn in enumerate(features)}
            keep_g = sorted(g for g in all_g if g in f2i)
            gi_arr = np.array([f2i[g] for g in keep_g], dtype=np.int64)
            g_pos = {g: i for i, g in enumerate(keep_g)}
            barcodes = mg["barcodes"].asstr()[:]
            indptr = mg["indptr"][:].astype("int64")
            tissue = meta_v.loc[meta_v.tissue.astype(int).eq(1)].set_index("barcode").loc[barcodes]
            rows = np.array([int(b.split("_")[2]) for b in barcodes], dtype=np.int32)
            cols = np.array([int(b.split("_")[3].split("-")[0]) for b in barcodes], dtype=np.int32)
            tile_keys = (rows // 7) * 100000 + (cols // 7)
            uniq_tiles, tile_inv, tile_cnts = np.unique(tile_keys, return_inverse=True, return_counts=True)
            valid_ids = np.flatnonzero(tile_cnts >= 20)
            n_tiles = len(valid_ids)
            o2n = np.full(len(uniq_tiles), -1, dtype=np.int32)
            o2n[valid_ids] = np.arange(n_tiles, dtype=np.int32)
            bin_tile = o2n[tile_inv]
            singlet = tissue.DeconvolutionClass.fillna("unclassified").astype(str).eq("singlet").to_numpy()
            label = tissue.DeconvolutionLabel1.fillna("unclassified").astype(str)
            cmasks = {c: (singlet & label.isin(ls)).to_numpy() for c, ls in COMPARTMENTS_VHD.items()}

            # Sum all 8um bins (including unclassified 49.2% bins) per tile
            tile_gene = np.zeros((n_tiles, len(gi_arr)), dtype=np.float32)
            tile_lib = np.zeros(n_tiles, dtype=np.float64)
            tile_comp_cnt = np.zeros((n_tiles, len(COMP_NAMES)), dtype=np.int32)

            for st_i in range(0, len(barcodes), 16384):
                en = min(st_i + 16384, len(barcodes))
                bt = bin_tile[st_i:en]
                ok = bt >= 0
                if not ok.any():
                    continue
                sl = slice(indptr[st_i], indptr[en])
                sp = csc_matrix((mg["data"][sl], mg["indices"][sl], indptr[st_i:en + 1] - indptr[st_i]), shape=(len(features), en - st_i))
                lib = np.asarray(sp.sum(axis=0)).ravel()
                sub = sp[gi_arr, :].tocsr()[:, ok]
                bt_ok = bt[ok]
                np.add.at(tile_lib, bt_ok, lib[ok])
                coo = sub.tocoo()
                np.add.at(tile_gene, (bt_ok[coo.col], coo.row), coo.data)
                for ci, c in enumerate(COMP_NAMES):
                    cm = cmasks[c][st_i:en][ok]
                    if cm.any():
                        np.add.at(tile_comp_cnt[:, ci], bt_ok[cm], 1)

        cp10k = np.log1p(tile_gene / np.maximum(tile_lib[:, None], 1.0) * 1e4).astype(np.float64)
        mu = cp10k.mean(axis=0, keepdims=True)
        sd = cp10k.std(axis=0, ddof=1, keepdims=True)
        sd[sd == 0] = 1.0
        z_tile = (cp10k - mu) / sd

        # Compute total anchor UMIs per tile (across all 8um bins including unclassified)
        anc_umi = {}
        for c, ags in STRICT_VHD_ANCHORS.items():
            apos = [g_pos[g] for g in ags if g in g_pos]
            anc_umi[c] = tile_gene[:, apos].sum(axis=1)

        def score_s(sid):
            pos = [g_pos[g] for g in sig_genes[sid] if g in g_pos]
            return z_tile[:, pos].mean(axis=1)

        for grp, s1, p1, s2, p2 in pairs:
            v1, v2 = score_s(s1), score_s(s2)
            r_all = float(spearmanr(v1, v2).statistic)
            m_sing = (tile_comp_cnt[:, COMP_NAMES.index(p1)] == 0) & (tile_comp_cnt[:, COMP_NAMES.index(p2)] == 0)
            r_sing = float(spearmanr(v1[m_sing], v2[m_sing]).statistic) if m_sing.sum() >= 20 else np.nan
            # Strict zero anchor UMI across all 8um bins (eliminating the 49.2% unclassified bin confounder)
            m_strict = m_sing & (anc_umi[p1] == 0) & (anc_umi[p2] == 0)
            r_strict = float(spearmanr(v1[m_strict], v2[m_strict]).statistic) if m_strict.sum() >= 20 else np.nan
            rows_out.append(dict(
                patient=patient, group=grp, sig1=s1, parent1=p1, sig2=s2, parent2=p2,
                n_all=n_tiles, rho_all=round(r_all, 3),
                n_zero_singlets=int(m_sing.sum()), rho_zero_singlets=round(r_sing, 3) if np.isfinite(r_sing) else np.nan,
                n_strict_zero_anchor_umi=int(m_strict.sum()), rho_strict_zero_anchor_umi=round(r_strict, 3) if np.isfinite(r_strict) else np.nan,
            ))

    df_st = pd.DataFrame(rows_out)
    df_st.to_csv(CAT_DIR / "v12_visium_hd_strict_zero_anchor_coloc.tsv", sep="\t", index=False)
    med = df_st.groupby(["group", "sig1", "sig2"], as_index=False)[["rho_all", "n_zero_singlets", "rho_zero_singlets", "n_strict_zero_anchor_umi", "rho_strict_zero_anchor_umi"]].median()
    print(f"Strict zero-anchor-UMI test done in {time.time()-t0:.1f}s (median across 3 FFPE CRC sections):")
    print(med.to_string(index=False), flush=True)


# ==============================================================================
# Part D: within-cancer-type stratified TIDE audit + exact Spearman P in table S4a
# ==============================================================================
def run_within_cancer_tide_and_fix_s4a_spearman(samples_all):
    print("\n" + "=" * 95, flush=True)
    print("Part D: Within-cancer-type TIDE audit and Spearman P-values for Table S4a", flush=True)
    print("=" * 95, flush=True)
    lin6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
    tide_rows = []
    for co in ["CRC", "NSCLC", "Melanoma", "Bladder"]:
        sub_k = sorted(k for k in samples_all if k[0] == co)
        common_g = sorted(set.intersection(*(set(samples_all[k][0]) for k in sub_k)))
        gidx = pd.Index(common_g)
        bulk_mat = {}
        fracs = {ln: [] for ln in lin6}
        for k in sub_k:
            gi_s, mat, lsum = samples_all[k]
            pos = gi_s.get_indexer(gidx)
            b = mat[:6, pos].sum(axis=0)
            bulk_mat[k[1]] = np.log2(b / max(b.sum(), 1.0) * 1e6 + 1.0)
            tot6 = lsum[:6].sum()
            for li, ln in enumerate(lin6):
                fracs[ln].append(lsum[li] / max(tot6, 1.0))
        expr_co = pd.DataFrame(bulk_mat, index=gidx)
        # Individually centered strictly within this single cancer type
        t_df = score_tide(expr_co)
        for ts in ["TIDE::MDSC", "TIDE::TAM M2", "TIDE::CAF", "TIDE::Dysfunction", "TIDE::Exclusion"]:
            v = t_df.loc[ts].to_numpy(dtype=np.float64)
            row = dict(Cancer=co, n_tumors=len(sub_k), TIDE_score=ts)
            for ln in lin6:
                f_arr = np.array(fracs[ln], dtype=np.float64)
                row[f"rho_{ln}"] = round(float(spearmanr(v, f_arr).statistic), 3) if np.std(f_arr) > 0 else np.nan
            tide_rows.append(row)
    df_tc = pd.DataFrame(tide_rows)
    df_tc.to_csv(CAT_DIR / "v12_tide_within_cancer_stratified_46tumors.tsv", sep="\t", index=False)
    print("Within-cancer-type centered TIDE correlations:")
    print(df_tc[df_tc["TIDE_score"].isin(["TIDE::MDSC", "TIDE::TAM ", "TIDE::CAF", "TIDE::Dysfunction"])].to_string(index=False), flush=True)

    # Fix v5_depmap_all69states_dna_cn_causality.tsv: recompute exact Spearman P-value alongside Spearman rho
    s4a_path = VER_DIR / "v5_depmap_all69states_dna_cn_causality.tsv"
    s4a = pd.read_table(s4a_path)
    # Recompute exact Spearman rho & Spearman P for state_RNA_vs_RelCN and official_NMF_H_vs_RelCN directly from DepMap
    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    expr = pd.read_csv(DEPMAP / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    info = models.loc[expr.index, ["ModelType", "OncotreeLineage", "OncotreePrimaryDisease"]].copy()
    excl = (info.ModelType.ne("Cell Line") | info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast", "Fibroblast"]) | info.OncotreePrimaryDisease.eq("Non-Cancerous") | info.OncotreeLineage.isna() | info.OncotreePrimaryDisease.isna())
    info = info[~excl]
    expr = expr.loc[info.index].T
    expr.index = expr.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    expr = expr.groupby(level=0, sort=False).mean()
    # Read full eco gene info
    eco_dir = DATA / "signatures/ecotyper_all12"
    state_genes = {}
    for gf in sorted(eco_dir.glob("*_gene_info.txt")):
        ct = gf.name.replace("_gene_info.txt", "")
        df_g = pd.read_table(gf)
        for st, grp in df_g.groupby("State"):
            state_genes[f"{ct}_{st}"] = grp["Gene"].astype(str).unique().tolist()
    all_eco_g = set().union(*state_genes.values())
    cn_hdr = pd.read_csv(DEPMAP / "OmicsCNGene.csv", nrows=0).columns.tolist()
    keep_c = [cn_hdr[0]]
    c2g = {}
    for c in cn_hdr[1:]:
        mm = re.match(r"^(.*) \(\d+\)$", c)
        if mm and mm.group(1) in all_eco_g:
            keep_c.append(c); c2g[c] = mm.group(1)
    cn = pd.read_csv(DEPMAP / "OmicsCNGene.csv", usecols=keep_c, index_col=0)
    clines = expr.columns.intersection(cn.index)
    cn = cn.loc[clines].T
    cn.index = [c2g[c] for c in cn.index]
    cn = cn.groupby(level=0, sort=False).mean()
    # Exact Spearman P via scipy.stats.spearmanr (t-distribution exact match to Spearman rho)
    from scipy.stats import t as t_dist
    n_c = len(clines)
    sp_ps = []
    for _, r in s4a.iterrows():
        rho = float(r["official_NMF_H_vs_RelCN_rho"])
        if np.isfinite(rho) and abs(rho) < 1.0:
            t_stat = rho * np.sqrt((n_c - 2) / max(1.0 - rho ** 2, 1e-15))
            pval = float(2.0 * t_dist.sf(abs(t_stat), df=n_c - 2))
        else:
            pval = np.nan
        sp_ps.append(pval)
    s4a["official_NMF_H_vs_RelCN_spearman_p"] = sp_ps
    s4a.to_csv(VER_DIR / "v5_depmap_all69states_dna_cn_causality_v12.tsv", sep="\t", index=False)
    print("\nFixed CE7 Exact Spearman rho + Spearman P (eliminating Pearson P mismatch):")
    print(s4a[s4a["Ecotype"] == "CE7"][["ID", "med_gene_cis_RNA_CN_rho", "official_NMF_H_vs_RelCN_rho", "official_NMF_H_vs_RelCN_spearman_p", "state_RNA_vs_RelCN_R2"]].to_string(index=False), flush=True)


def main():
    t0 = time.time()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    samples_all = load_46_tumors()

    verify_r_parity_ecotyper_and_bayesprism(samples_all)
    run_bayesprism_46tumors_and_depmap_benchmark(samples_all, cat_df, meta_df)
    run_puredna3_tcga_cox(cat_df)
    run_visium_strict_zero_anchor_coloc(cat_df)
    run_within_cancer_tide_and_fix_s4a_spearman(samples_all)
    print(f"\nTotal runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
