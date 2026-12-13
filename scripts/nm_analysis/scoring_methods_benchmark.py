"""Authoritative multi-method scoring benchmark for Nature Methods Analysis (v4.0).

Evaluates six canonical published gene-set scoring methods (mean log-expression, gene z-score,
singscore, ssGSEA, GSVA, PLAGE) plus six extended baselines (median log-expression, AddModuleScore,
ULM, residualized z-score, AUCell, UCell) and source-aware comparators on matched physical-truth
denominators across DREAM RNA mixtures (GSE199324), CPTAC 6-carcinoma proteomics (0% overlap),
IFN-beta (13 external donors) and IFN-alpha (6 Wood donors) reconstructions, and external
presence-calibration controls (PaMIX, GeoMx).

Every v3.8 baseline value is verified against the locked manuscript tables (S14c, S14d, S14j,
S9i, S16ab) to <1e-9 before emitting Supplementary Tables S18a-S18h and Supplementary Data 17.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import io
import itertools
import sys
import tarfile
import time
import warnings
import zipfile
from pathlib import Path

import gseapy as gp
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
PROJECT_ROOT = REPO_ROOT.parent
PKG_SRC = REPO_ROOT / "echoaudit_pkg" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from echoaudit import benchmark as bm
from echoaudit import probabilistic as pr

NM_TABLES = PROJECT_ROOT / "manuscript_NM" / "tables"
REPO_TABLES = REPO_ROOT / "manuscript" / "tables"
NM_SUPP = PROJECT_ROOT / "manuscript_NM" / "supplementary_data"
REPO_SUPP = REPO_ROOT / "manuscript" / "supplementary_data"

EPI_RNA_GENES = ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "ESR1", "CDX2"]
PROLIF_GENES = ["MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "BUB1", "BIRC5", "UBE2C", "PCNA", "MCM2"]

PROT_ANCHORS = {
    "T_NK": ["CD3D", "CD3E", "CD3G", "CD8A", "CD2", "LCK", "ZAP70", "GZMA", "GZMK", "NKG7", "PTPRC", "CORO1A", "CD247", "PRF1"],
    "myeloid": ["CD68", "CD163", "CSF1R", "C1QA", "C1QB", "C1QC", "LYZ", "AIF1", "MRC1", "ITGAM", "MS4A6A", "TYROBP", "FCER1G", "CD14"],
    "B": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGHG1", "IGHG2", "IGHG3", "IGHG4", "IGKC", "IGLC2", "IGHM", "IGHA1", "CD19", "BLK", "BANK1", "TNFRSF17", "DERL3", "POU2AF1", "PIM2"],
    "stroma": ["COL1A1", "COL1A2", "COL3A1", "COL6A3", "FAP", "POSTN", "DCN", "LUM", "FN1", "PECAM1", "VWF", "CDH5", "THY1", "BGN"],
    "Neutrophil": ["MPO", "ELANE", "CTSG", "PRTN3", "AZU1", "S100A8", "S100A9", "S100A12", "LCN2", "MMP9", "CSF3R", "FCGR3B", "CAMP", "LTF"],
}

CPTAC6_SPECS = [
    ("BRCA", "brca_cptac_2020.tar.gz", "data_mrna_seq_fpkm.txt", "data_protein_quantification.txt"),
    ("LUAD", "luad_cptac_2020.tar.gz", "data_mrna_seq_rpkm.txt", "data_protein_quantification.txt"),
    ("LUSC", "lusc_cptac_2021.tar.gz", "data_mrna_seq_fpkm.txt", "data_protein_quantification.txt"),
    ("COAD", "coad_cptac_2019.tar.gz", "data_mrna_seq_v2_rsem.txt", "data_protein_quantification.txt"),
    ("UCEC", "ucec_cptac_2020.tar.gz", "data_mrna_seq_rsem.txt", "data_protein_quantification.txt"),
    ("PAAD", "paad_cptac_2021.tar.gz", "data_mrna_seq_v2_rsem.txt", "data_protein_quantification.txt"),
]

CORE6 = ["mean_expr", "zscore", "singscore", "ssgsea", "gsva", "plage"]
EXT10_NONTRUNC = [
    "mean_expr", "median_expr", "singscore", "ssgsea", "addmodulescore",
    "ulm", "zscore", "gsva", "plage", "residualized",
]


# =============================================================================
# Scoring method implementations (explicitly documented local / GSEApy 1.3.2)
# =============================================================================

def _clean_sets(genes_index: pd.Index, gene_sets: dict[str, list[str]], min_genes: int = 2) -> dict[str, list[str]]:
    gset = set(genes_index)
    out = {}
    for sid, gl in gene_sets.items():
        present = list(dict.fromkeys(g for g in gl if g in gset))
        if len(present) >= min_genes:
            out[sid] = present
    return out


def _sanitize_df(X: pd.DataFrame) -> pd.DataFrame:
    df = X.loc[X.index.notna()].copy()
    df.index = df.index.astype(str)
    df = df.loc[(df.index != "") & (df.index != "nan")]
    if df.index.duplicated().any():
        df = df.groupby(level=0).mean()
    return df.fillna(0.0)


def _zscore_matrix(X: pd.DataFrame, ddof: int = 1) -> np.ndarray:
    arr = X.to_numpy(dtype=np.float64)
    mu = arr.mean(axis=1, keepdims=True)
    sd = arr.std(axis=1, ddof=ddof, keepdims=True)
    z = np.zeros_like(arr)
    mask = sd[:, 0] > 0.0
    z[mask] = (arr[mask] - mu[mask]) / sd[mask]
    return z


def score_mean_expr(X: pd.DataFrame, gene_sets: dict[str, list[str]], min_genes: int = 2) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    arr = X.to_numpy(dtype=np.float64)
    keys = list(valid.keys())
    out = np.full((len(keys), X.shape[1]), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        out[k] = arr[[g2i[g] for g in valid[sid]]].mean(axis=0)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_median_expr(X: pd.DataFrame, gene_sets: dict[str, list[str]], min_genes: int = 2) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    arr = X.to_numpy(dtype=np.float64)
    keys = list(valid.keys())
    out = np.full((len(keys), X.shape[1]), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        out[k] = np.median(arr[[g2i[g] for g in valid[sid]]], axis=0)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_singscore(X: pd.DataFrame, gene_sets: dict[str, list[str]], min_genes: int = 2, rank_method: str = "average") -> pd.DataFrame:
    """Unidirectional normalized mean rank in [0, 1] (Foroutan et al. 2018)."""
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    arr = X.to_numpy(dtype=np.float64)
    n_genes, n_samp = arr.shape
    R = np.empty_like(arr)
    for j in range(n_samp):
        R[:, j] = rankdata(arr[:, j], method=rank_method)
    keys = list(valid.keys())
    out = np.full((len(keys), n_samp), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        idx = [g2i[g] for g in valid[sid]]
        m = len(idx)
        s_min = (m + 1.0) / 2.0
        s_max = (2.0 * n_genes - m + 1.0) / 2.0
        out[k] = (R[idx].mean(axis=0) - s_min) / max(s_max - s_min, 1e-12)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_ucell(X: pd.DataFrame, gene_sets: dict[str, list[str]], max_rank: int = 1500, min_genes: int = 2) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    arr = X.to_numpy(dtype=np.float64)
    n_genes, n_samp = arr.shape
    rmax = min(int(max_rank), n_genes)
    Rdesc = np.empty_like(arr)
    for j in range(n_samp):
        Rdesc[:, j] = rankdata(-arr[:, j], method="average")
    Rcap = np.minimum(Rdesc, float(rmax))
    keys = list(valid.keys())
    out = np.full((len(keys), n_samp), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        idx = [g2i[g] for g in valid[sid]]
        m = len(idx)
        u_min = m * (m + 1.0) / 2.0
        denom = m * float(rmax) - u_min
        if denom <= 0:
            denom = m * float(rmax)
        out[k] = 1.0 - (Rcap[idx].sum(axis=0) - u_min) / max(denom, 1e-12)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_aucell(X: pd.DataFrame, gene_sets: dict[str, list[str]], auc_frac: float = 0.05, min_genes: int = 2) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    arr = X.to_numpy(dtype=np.float64)
    n_genes, n_samp = arr.shape
    K = max(10, int(np.ceil(auc_frac * n_genes)))
    Rdesc = np.empty_like(arr)
    for j in range(n_samp):
        Rdesc[:, j] = rankdata(-arr[:, j], method="average")
    contrib = np.maximum(0.0, float(K) - Rdesc + 1.0)
    keys = list(valid.keys())
    out = np.full((len(keys), n_samp), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        idx = [g2i[g] for g in valid[sid]]
        m = len(idx)
        m_eff = min(m, K)
        max_auc = m_eff * (2.0 * K - m_eff + 1.0) / 2.0
        out[k] = contrib[idx].sum(axis=0) / max(max_auc, 1e-12)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_addmodulescore(
    X: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    n_bins: int = 25,
    ctrl_size: int = 100,
    seed: int = 42,
    min_genes: int = 2,
    ref_gene_means: pd.Series | None = None,
) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    arr = X.to_numpy(dtype=np.float64)
    n_genes, n_samp = arr.shape
    g_avg = ref_gene_means.reindex(X.index).fillna(0.0).to_numpy(dtype=np.float64) if ref_gene_means is not None else arr.mean(axis=1)
    order = np.argsort(g_avg, kind="mergesort")
    bins = np.empty(n_genes, dtype=int)
    bin_edges = np.linspace(0, n_genes, n_bins + 1, dtype=int)
    bin_members = []
    for b in range(n_bins):
        mem = order[bin_edges[b]:bin_edges[b + 1]]
        bins[mem] = b
        bin_members.append(mem)
    rng = np.random.default_rng(seed)
    bin_ctrl_means = np.zeros((n_bins, n_samp), dtype=np.float64)
    for b in range(n_bins):
        mem = bin_members[b]
        if len(mem) == 0:
            continue
        chosen = rng.choice(mem, size=min(ctrl_size, len(mem)), replace=False)
        bin_ctrl_means[b] = arr[chosen].mean(axis=0)
    keys = list(valid.keys())
    out = np.full((len(keys), n_samp), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        idx = np.array([g2i[g] for g in valid[sid]], dtype=int)
        out[k] = arr[idx].mean(axis=0) - bin_ctrl_means[bins[idx]].mean(axis=0)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_ulm(X: pd.DataFrame, gene_sets: dict[str, list[str]], min_genes: int = 2) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    arr = X.to_numpy(dtype=np.float64)
    G, n_samp = arr.shape
    mu_c = arr.mean(axis=0, keepdims=True)
    sd_c = arr.std(axis=0, ddof=0, keepdims=True)
    sd_c = np.where(sd_c > 1e-12, sd_c, 1.0)
    Xc = (arr - mu_c) / sd_c
    df_sqrt = np.sqrt(max(G - 2.0, 1.0))
    keys = list(valid.keys())
    out = np.full((len(keys), n_samp), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        idx = [g2i[g] for g in valid[sid]]
        m = len(idx)
        if m >= G:
            out[k] = 0.0
            continue
        p = m / float(G)
        sw = np.sqrt(p * (1.0 - p))
        r = np.clip((Xc[idx].sum(axis=0) / float(G)) / max(sw, 1e-12), -0.999999999, 0.999999999)
        out[k] = r * df_sqrt / np.sqrt(1.0 - r * r)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_ssgsea(X: pd.DataFrame, gene_sets: dict[str, list[str]], min_genes: int = 2, threads: int = 4) -> pd.DataFrame:
    """Official GSEApy 1.3.2 ssGSEA (rank normalization, weight=0.25, raw ES)."""
    X_clean = _sanitize_df(X)
    valid = _clean_sets(X_clean.index, gene_sets, min_genes)
    if not valid:
        return pd.DataFrame(index=[], columns=X.columns)
    res = gp.ssgsea(
        data=X_clean, gene_sets=valid, sample_norm_method="rank", correl_norm_type="rank",
        weight=0.25, min_size=min_genes, max_size=5000, outdir=None, no_plot=True, threads=threads, verbose=False,
    )
    piv = res.res2d.pivot(index="Term", columns="Name", values="ES").astype(np.float64)
    return piv.reindex(index=list(valid.keys()), columns=X.columns)


def score_gsva(X: pd.DataFrame, gene_sets: dict[str, list[str]], min_genes: int = 2, threads: int = 4) -> pd.DataFrame:
    """Official GSEApy 1.3.2 GSVA (Gaussian kcdf, weight=1.0, mx_diff=True)."""
    X_clean = _sanitize_df(X)
    valid = _clean_sets(X_clean.index, gene_sets, min_genes)
    if not valid:
        return pd.DataFrame(index=[], columns=X.columns)
    X_use = X_clean.loc[X_clean.std(axis=1) > 1e-8]
    valid_use = _clean_sets(X_use.index, valid, min_genes)
    if not valid_use:
        return pd.DataFrame(index=list(valid.keys()), columns=X.columns, dtype=np.float64)
    res = gp.gsva(
        data=X_use, gene_sets=valid_use, kcdf="Gaussian", weight=1.0, mx_diff=True,
        min_size=min_genes, max_size=5000, outdir=None, threads=threads, verbose=False,
    )
    piv = res.res2d.pivot(index="Term", columns="Name", values="ES").astype(np.float64)
    return piv.reindex(index=list(valid.keys()), columns=X.columns)


def score_zscore(X: pd.DataFrame, gene_sets: dict[str, list[str]], min_genes: int = 2, ddof: int = 1) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    Z = _zscore_matrix(X, ddof=ddof)
    keys = list(valid.keys())
    out = np.full((len(keys), X.shape[1]), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        out[k] = Z[[g2i[g] for g in valid[sid]]].mean(axis=0)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_plage(
    X: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    min_genes: int = 2,
    ddof: int = 0,
    align_mode: str = "mean",
    return_flip_stats: bool = False,
):
    """First right singular vector of gene-standardized matrix, sign-aligned to signature mean (Tomfohr et al. 2005)."""
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    Z = _zscore_matrix(X, ddof=ddof)
    keys = list(valid.keys())
    out = np.full((len(keys), X.shape[1]), np.nan, dtype=np.float64)
    n_flipped = 0
    n_near_ortho = 0
    for k, sid in enumerate(keys):
        sub = Z[[g2i[g] for g in valid[sid]]]
        nz = np.any(sub != 0.0, axis=1)
        if nz.sum() == 0:
            out[k] = 0.0
            continue
        sub_nz = sub[nz]
        u, _, vt = np.linalg.svd(sub_nz, full_matrices=False)
        pc1 = vt[0].copy()
        if align_mode == "mean":
            mvec = sub_nz.mean(axis=0)
            dot = float(np.dot(pc1, mvec))
            cos = dot / max(float(np.linalg.norm(pc1) * np.linalg.norm(mvec)), 1e-12)
            if abs(cos) < 0.10:
                n_near_ortho += 1
            if dot < 0:
                pc1 = -pc1
                n_flipped += 1
        elif align_mode == "loading_sum":
            if float(u[:, 0].sum()) < 0:
                pc1 = -pc1
                n_flipped += 1
        out[k] = pc1
    df = pd.DataFrame(out, index=keys, columns=X.columns)
    if return_flip_stats:
        return df, {"n_sigs": len(keys), "n_flipped": n_flipped, "n_near_ortho_cos_lt_010": n_near_ortho}
    return df


def score_residualized(X: pd.DataFrame, gene_sets: dict[str, list[str]], min_genes: int = 2, ddof: int = 1) -> pd.DataFrame:
    Z = pd.DataFrame(_zscore_matrix(X, ddof=ddof), index=X.index, columns=X.columns)
    raw = score_mean_expr(Z, gene_sets, min_genes=min_genes)
    cols = [np.ones(X.shape[1])]
    for gl in (EPI_RNA_GENES, PROLIF_GENES):
        av = [g for g in gl if g in Z.index]
        if av:
            cols.append(Z.loc[av].mean(axis=0).to_numpy(dtype=np.float64))
    A = np.column_stack(cols)
    Y = raw.to_numpy(dtype=np.float64).T
    beta, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
    return pd.DataFrame((Y - A @ beta).T, index=raw.index, columns=X.columns)


def score_weighted_zscore(
    X: pd.DataFrame, gene_sets: dict[str, list[str]], sig_weights: dict[str, dict[str, float]],
    gamma: float = 2.0, min_genes: int = 2, ddof: int = 0,
) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    Z = _zscore_matrix(X, ddof=ddof)
    keys = list(valid.keys())
    out = np.full((len(keys), X.shape[1]), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        genes = valid[sid]
        idx = [g2i[g] for g in genes]
        wmap = sig_weights.get(sid, {})
        w = np.array([max(0.0, float(wmap.get(g, 0.0))) ** gamma for g in genes], dtype=np.float64)
        wsum = w.sum()
        out[k] = (w / wsum) @ Z[idx] if wsum > 1e-12 else Z[idx].mean(axis=0)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_weighted_singscore(
    X: pd.DataFrame, gene_sets: dict[str, list[str]], sig_weights: dict[str, dict[str, float]],
    gamma: float = 2.0, min_genes: int = 2,
) -> pd.DataFrame:
    valid = _clean_sets(X.index, gene_sets, min_genes)
    g2i = {g: i for i, g in enumerate(X.index)}
    arr = X.to_numpy(dtype=np.float64)
    n_genes, n_samp = arr.shape
    R = np.empty_like(arr)
    for j in range(n_samp):
        R[:, j] = (rankdata(arr[:, j], method="average") - 1.0) / max(n_genes - 1.0, 1.0)
    keys = list(valid.keys())
    out = np.full((len(keys), n_samp), np.nan, dtype=np.float64)
    for k, sid in enumerate(keys):
        genes = valid[sid]
        idx = [g2i[g] for g in genes]
        wmap = sig_weights.get(sid, {})
        w = np.array([max(0.0, float(wmap.get(g, 0.0))) ** gamma for g in genes], dtype=np.float64)
        wsum = w.sum()
        out[k] = (w / wsum) @ R[idx] if wsum > 1e-12 else R[idx].mean(axis=0)
    return pd.DataFrame(out, index=keys, columns=X.columns)


def score_hard_filtered_zscore(
    X: pd.DataFrame, gene_sets: dict[str, list[str]], sig_parents: dict[str, str],
    ref_df: pd.DataFrame, min_genes: int = 2,
) -> pd.DataFrame:
    filt_sets = {}
    for sid, genes in gene_sets.items():
        par = sig_parents.get(sid)
        if not par or f"CPM_{par}" not in ref_df.columns:
            continue
        kept = []
        for g in genes:
            if g not in ref_df.index:
                continue
            r = ref_df.loc[g]
            if par != "epithelial":
                if float(r.get("DepMapTrain_med_log2TPM", 0.0)) >= 1.5:
                    continue
                if float(r[f"CPM_{par}"]) < 1.0 or float(r[f"R_{par}"]) < 2.0:
                    continue
                thr = 0.25 if par == "Neutrophil" else 0.40
                if float(r[f"MolShare_{par}"]) < thr:
                    continue
            kept.append(g)
        if len(kept) >= min_genes:
            filt_sets[sid] = kept
    return score_zscore(X, filt_sets, min_genes=min_genes, ddof=0).reindex(list(gene_sets.keys()))


def corr_rows(X: np.ndarray, y: np.ndarray, z: np.ndarray | None = None, spline: bool = False) -> np.ndarray:
    x = rankdata(X, axis=1).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    ry -= ry.mean()
    if z is not None:
        if spline:
            B = SplineTransformer(n_knots=4, degree=3, include_bias=True).fit_transform(z[:, None])
        else:
            B = np.column_stack((np.ones(len(z)), rankdata(z)))
        H = np.eye(len(z)) - B @ np.linalg.pinv(B)
        x = x @ H
        ry = ry @ H
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(ry)
    return np.divide(x @ ry, den, out=np.full(len(x), np.nan), where=(den > 1e-9) & (np.std(X, axis=1) > 1e-12))


def freeze_z(train_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    mu = train_df.mean(axis=1)
    sd = train_df.std(axis=1, ddof=0)
    return target_df.sub(mu, axis=0).div(sd.where(sd > 1e-8), axis=0).fillna(0.0)


def load_tab(code: str) -> pd.DataFrame:
    (path,) = NM_TABLES.glob(f"Supplementary_Table_{code}_*")
    return pd.read_table(path)


def save_dual(df: pd.DataFrame, filename: str) -> None:
    for folder in (NM_TABLES, REPO_TABLES):
        folder.mkdir(parents=True, exist_ok=True)
        df.to_csv(folder / filename, sep="\t", index=False, lineterminator="\n")


# =============================================================================
# 1. DREAM Multi-Method Parity, Common Failure, Pairwise Choice & Sanity Audit
# =============================================================================

def run_dream_suite():
    print("[1/5] Running DREAM multi-method suite & exact v3.8 parity checks...", flush=True)
    D = bm.load_dream(PROJECT_ROOT / "temp/data/dream_gse199324")
    s14a = load_tab("S14a").set_index("sig_id")
    s14c = load_tab("S14c")
    s14d = load_tab("S14d")
    s14j = load_tab("S14j")
    s2b = load_tab("S2b")
    s6e = load_tab("S6e").set_index("sig_id")

    C = s14c.query("cohort == 'ALL_96'").set_index("sig_id")
    J = s14j.query("cohort == 'ALL_96' and has_fine_marker").set_index("sig_id")
    U = s14d.query("cohort == 'ALL_96'").set_index("sig_id")
    assert (len(C), len(J), len(U)) == (390, 274, 31)

    sig_genes = s2b.groupby("sig_id", sort=False)["gene"].apply(lambda s: s.dropna().astype(str).unique().tolist()).to_dict()
    genes = {s: sig_genes[s] for s in sorted(C.index)}
    parents = C["parent"].to_dict()

    ref = pd.read_table(REPO_ROOT / "echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz").set_index("gene")
    wt = {p: pr.compute_mass_action_posterior(ref, p).to_dict() for p in C["parent"].unique()}
    sib = pr.load_fine12_sibling_posteriors()
    manifest = s14a.loc[C.index, "fine12_frozen"]
    fw = {p: pr.compute_hierarchical_fine12_posterior(ref, p, sibling_df=sib).to_dict() for p in manifest.dropna().unique()}
    wc = {s: wt[p] for s, p in parents.items()}
    wf = wc.copy()
    for s, p in manifest.dropna().items():
        if sum(fw[p].get(g, 0.0) ** 2 for g in genes[s] if g in D.expr.index) > 1e-12:
            wf[s] = fw[p]

    method_list = [
        ("mean_expr", lambda x, g: score_mean_expr(x, g)),
        ("median_expr", lambda x, g: score_median_expr(x, g)),
        ("singscore", lambda x, g: score_singscore(x, g)),
        ("ssgsea", lambda x, g: score_ssgsea(x, g, threads=4)),
        ("aucell", lambda x, g: score_aucell(x, g)),
        ("ucell", lambda x, g: score_ucell(x, g, max_rank=1500)),
        ("addmodulescore", lambda x, g: score_addmodulescore(x, g)),
        ("ulm", lambda x, g: score_ulm(x, g)),
        ("zscore", lambda x, g: score_zscore(x, g, ddof=1)),
        ("gsva", lambda x, g: score_gsva(x, g, threads=4)),
        ("plage", lambda x, g: score_plage(x, g, ddof=0, align_mode="mean")),
        ("residualized", lambda x, g: score_residualized(x, g, ddof=1)),
        ("hard_filtered_z", lambda x, g: score_hard_filtered_zscore(x, g, parents, ref)),
        ("source_weighted_z", lambda x, g: score_weighted_zscore(x, g, wc, ddof=0)),
        ("source_weighted_sing", lambda x, g: score_weighted_singscore(x, g, wc)),
        ("fine12_weighted_z", lambda x, g: score_weighted_zscore(x, g, wf, ddof=0)),
        ("fine12_weighted_sing", lambda x, g: score_weighted_singscore(x, g, wf)),
    ]

    tabs = []
    parity_rows = []
    for pname, plabel in [("all_96", "ALL_96"), ("panel_A", "CohortA_48"), ("panel_B", "CohortB_48"), ("tumor_like_60", "BM_60_TumorLike")]:
        cols = D.cohorts()[pname]
        x = D.expr[cols]
        s = D.shares.loc[cols]
        for m, fn in method_list:
            sc = fn(x, genes).reindex(index=C.index, columns=cols)
            df = pd.DataFrame(index=C.index)
            df["panel"] = pname
            df["method"] = m
            df["parent"] = C["parent"]
            df["target"] = J["fine_target"]
            df["cd4_target"] = U["target"]
            for par, grp in C.groupby("parent"):
                df.loc[grp.index, "abund"] = corr_rows(sc.loc[grp.index].to_numpy(), s[par].to_numpy())
            for snap, tcol, field in [(J, "fine_target", "sub"), (U, "target", "cd4")]:
                for q, grp in snap.groupby(tcol):
                    pops, fixed, _ = bm.SUBLINEAGES[q]
                    y = s[pops].sum(axis=1).to_numpy()
                    z = s[fixed].to_numpy()
                    r = y / np.maximum(z, 1e-9)
                    v = sc.loc[grp.index].to_numpy()
                    df.loc[grp.index, field] = corr_rows(v, r, z)
                    if pname == "all_96":
                        df.loc[grp.index, field + "_spline"] = corr_rows(v, r, z, spline=True)
                        I, H = np.where(np.triu((np.abs(z[:, None] - z) <= 0.03) & (np.abs(r[:, None] - r) >= 0.005), 1))
                        df.loc[grp.index, field + "_pair"] = np.sign((v[:, I] - v[:, H]) * (r[I] - r[H])).mean(axis=1)
            tabs.append(df.reset_index())

            # Exact parity assertions vs S14c, S14j, S14d on ALL_96, Panel A, Panel B
            if pname in ("all_96", "panel_A", "panel_B") and m in ("zscore", "source_weighted_z", "fine12_weighted_z", "residualized", "hard_filtered_z"):
                cc = {"zscore": "Raw", "source_weighted_z": "Prob_C6", "fine12_weighted_z": "Prob_F12", "residualized": "Resid", "hard_filtered_z": "Hard"}[m]
                for metric, ref_df, idx_s, pref in [("abund", s14c, C.index, "rho_"), ("sub", s14j, J.index, "part_"), ("cd4", s14d, U.index, "part_")]:
                    base = ref_df[ref_df["cohort"] == plabel].set_index("sig_id").loc[idx_s, pref + cc]
                    got = df.loc[idx_s, metric]
                    ok = np.isclose(base, got, atol=1e-9, rtol=0, equal_nan=True)
                    assert bool(ok.all()), f"Parity failure on {pname}/{m}/{metric}: maxdiff={(base - got).abs().max()}"
                    parity_rows.append(dict(
                        check=f"DREAM_{pname}_{m}_{metric}", n=len(idx_s),
                        n_finite=int(base.notna().sum()), max_abs_diff=float((base - got).abs().max()), status="PASS",
                    ))

    all_df = pd.concat(tabs, ignore_index=True)

    # Build S18a summary table
    ids274 = sorted(J.index.tolist())
    v274 = all_df[all_df["target"].notna()].copy()
    sum_rows = []
    for m, _ in method_list:
        u = all_df[(all_df["method"] == m) & (all_df["panel"] == "all_96")]
        bm60 = all_df[(all_df["method"] == m) & (all_df["panel"] == "tumor_like_60")]
        pa = v274[(v274["method"] == m) & (v274["panel"] == "panel_A")].set_index("sig_id").loc[ids274]
        pb = v274[(v274["method"] == m) & (v274["panel"] == "panel_B")].set_index("sig_id").loc[ids274]
        zb_a = v274[(v274["method"] == "zscore") & (v274["panel"] == "panel_A")].set_index("sig_id").loc[ids274]
        zb_b = v274[(v274["method"] == "zscore") & (v274["panel"] == "panel_B")].set_index("sig_id").loc[ids274]
        da_ab, db_ab = (pa["abund"] - zb_a["abund"]).to_numpy(), (pb["abund"] - zb_b["abund"]).to_numpy()
        da_sb, db_sb = (pa["sub"] - zb_a["sub"]).to_numpy(), (pb["sub"] - zb_b["sub"]).to_numpy()
        up_both = (da_ab > 1e-12) & (db_ab > 1e-12)
        u_sub = u[u["target"].notna()]
        sum_rows.append(dict(
            method=m,
            tier="core6" if m in CORE6 else ("extended_published" if m in EXT10_NONTRUNC + ["aucell", "ucell"] else "source_aware"),
            n_abund390=int(u["abund"].count()),
            abund390_all96=float(u["abund"].median()),
            abund390_bm60=float(bm60["abund"].median()),
            n_sub274=int(u_sub["sub"].count()),
            abund274_all96=float(u_sub.loc[u_sub["sub"].notna(), "abund"].median()),
            sub274_all96=float(u_sub["sub"].median()),
            sub274_panelA=float(pa["sub"].median()),
            sub274_panelB=float(pb["sub"].median()),
            sub274_spline=float(u_sub["sub_spline"].median()),
            sub274_near_matched=float(u_sub["sub_pair"].median()),
            treg14_all96=float(u.loc[u["cd4_target"] == "Treg", "cd4"].median()),
            vs_zscore_both_up=int((up_both & (da_sb > 1e-12) & (db_sb > 1e-12)).sum()),
            vs_zscore_abund_up_sub_down=int((up_both & (da_sb < -1e-12) & (db_sb < -1e-12)).sum()),
            vs_zscore_up_down_gt005=int(((da_ab > 0.05) & (db_ab > 0.05) & (da_sb < -0.05) & (db_sb < -0.05)).sum()),
        ))
    s18a = pd.DataFrame(sum_rows)
    sw_row = s18a.set_index("method").loc["source_weighted_z"]
    assert int(sw_row["vs_zscore_abund_up_sub_down"]) == 57 and int(sw_row["vs_zscore_both_up"]) == 100
    f12_row = s18a.set_index("method").loc["fine12_weighted_z"]
    assert int(f12_row["vs_zscore_abund_up_sub_down"]) == 39 and int(f12_row["vs_zscore_both_up"]) == 101

    # S18b: 6-method common failure table (13/116 at >=0.60)
    base6 = v274[(v274["method"].isin(CORE6)) & (v274["panel"].isin(["panel_A", "panel_B"]))].pivot(
        index="sig_id", columns=["panel", "method"], values=["abund", "sub"]
    )
    common_df = pd.DataFrame(index=ids274)
    common_df["library"] = s14a.loc[ids274, "library"]
    common_df["target"] = J.loc[ids274, "fine_target"]
    common_df["panel_A_min_abund"] = base6["abund", "panel_A"].loc[ids274].min(axis=1)
    common_df["panel_B_min_abund"] = base6["abund", "panel_B"].loc[ids274].min(axis=1)
    common_df["min_abund_all6_bothPanels"] = common_df[["panel_A_min_abund", "panel_B_min_abund"]].min(axis=1)
    common_df["panel_A_max_sub"] = base6["sub", "panel_A"].loc[ids274].max(axis=1)
    common_df["panel_B_max_sub"] = base6["sub", "panel_B"].loc[ids274].max(axis=1)
    common_df["max_sub_all6_bothPanels"] = common_df[["panel_A_max_sub", "panel_B_max_sub"]].max(axis=1)
    common_df["fail_sub_le0_given_abund_ge060"] = (common_df["min_abund_all6_bothPanels"] >= 0.60) & (common_df["max_sub_all6_bothPanels"] <= 0.0)
    assert int((common_df["min_abund_all6_bothPanels"] >= 0.60).sum()) == 116
    assert int(common_df["fail_sub_le0_given_abund_ge060"].sum()) == 13
    s18b = common_df.sort_values("min_abund_all6_bothPanels", ascending=False).reset_index().rename(columns={"index": "sig_id"})

    # S18c: Exploratory cross-panel pairwise signature choice (fixed scoring method, 6,000 eligible pairs)
    clusters = pd.factorize(s6e.loc[ids274, "cluster_AvgLink_J10"], sort=True)[0]
    ncl = int(clusters.max()) + 1
    rng_cl = np.random.default_rng(20261212)
    Wg = np.vstack([np.ones(ncl), rng_cl.multinomial(ncl, np.ones(ncl) / ncl, size=2000).astype(float)])
    cl_s = pd.Series(clusters, index=ids274)
    choice_rows = []
    choice_by_target_rows = []
    choice_methods = CORE6 + ["median_expr", "ulm", "addmodulescore", "residualized", "source_weighted_z", "fine12_weighted_z"]
    for m in choice_methods:
        pa = v274[(v274["method"] == m) & (v274["panel"] == "panel_A")].set_index("sig_id").loc[ids274]
        pb = v274[(v274["method"] == m) & (v274["panel"] == "panel_B")].set_index("sig_id").loc[ids274]
        for a, b, dlab in [(pa, pb, "A_to_B"), (pb, pa, "B_to_A")]:
            grp_meas = []
            t_rows = []
            for tgt, g in a.groupby("target"):
                ii, jj = np.triu_indices(len(g), 1)
                cidx = cl_s[g.index].to_numpy()
                w = Wg[:, cidx[ii]] * Wg[:, cidx[jj]]
                S = np.column_stack([g["abund"], g["sub"], b.loc[g.index, "abund"], b.loc[g.index, "sub"]])
                delta = S[ii] - S[jj]
                sgn = np.sign(np.round(delta, 12))
                res_cols = []
                for tr_c, te_c in [(0, 3), (1, 3), (0, 2), (1, 2)]:
                    ok = sgn[:, te_c] != 0
                    c_hit = 0.5 + 0.5 * sgn[:, tr_c] * sgn[:, te_c]
                    res_cols.append((w @ (c_hit * ok)) / (w @ ok.astype(float)))
                M = np.column_stack(res_cols)
                grp_meas.append(M)
                ok1 = sgn[:, 3] != 0
                d0 = 0.5 + 0.5 * sgn[:, 0] * sgn[:, 3]
                d1 = 0.5 + 0.5 * sgn[:, 1] * sgn[:, 3]
                keep = s6e.loc[g.index, "in_disjoint_J05"].astype(bool).to_numpy()
                ds = ok1 & keep[ii] & keep[jj]
                t_rows.append(dict(
                    method=m, direction=dlab, target=tgt, n_sigs=len(g), pairs=len(ii), eligible=int(ok1.sum()),
                    select_by_abund=float(M[0, 0]), select_by_share=float(M[0, 1]),
                    share_gain=float(M[0, 1] - M[0, 0]),
                    disjoint_n=int(keep.sum()),
                    disjoint_gain=float((d1[ds] - d0[ds]).mean()) if ds.any() else np.nan,
                    abund_eval_by_abund=float(M[0, 2]), abund_eval_by_share=float(M[0, 3]),
                ))
            choice_by_target_rows.extend(t_rows)
            u = np.mean(grp_meas, axis=0)
            imp = u[:, 1] - u[:, 0]
            lo, hi = np.quantile(imp[1:], [0.025, 0.975])
            tdf = pd.DataFrame(t_rows)
            choice_rows.append(dict(
                method=m, direction=dlab, n_sigs=len(ids274), pairs=int(tdf["pairs"].sum()),
                eligible=int(tdf["eligible"].sum()),
                select_by_abund=float(u[0, 0]), select_by_share=float(u[0, 1]),
                gain=float(imp[0]), cluster_ci_lo=float(lo), cluster_ci_hi=float(hi),
                targets_better=int((tdf["share_gain"] > 0).sum()),
                abund_eval_by_abund=float(u[0, 2]), abund_eval_by_share=float(u[0, 3]),
                disjoint_n=int(tdf["disjoint_n"].sum()), disjoint_gain=float(tdf["disjoint_gain"].mean()),
            ))
    s18c = pd.DataFrame(choice_rows)
    s18c_tgt = pd.DataFrame(choice_by_target_rows)
    ss_ab = s18c[(s18c["method"] == "ssgsea") & (s18c["direction"] == "A_to_B")].iloc[0]
    assert abs(ss_ab["select_by_abund"] - 0.5678839) < 1e-4 and abs(ss_ab["select_by_share"] - 0.7420712) < 1e-4

    # Implementation sanity check: singscore ties (average vs min/max) & PLAGE sign alignment (mean vs loading_sum)
    cols_all = D.cohorts()["all_96"]
    X_all = D.expr[cols_all]
    s_all = D.shares.loc[cols_all]
    sing_avg = score_singscore(X_all, genes, rank_method="average").reindex(index=ids274)
    sing_min = score_singscore(X_all, genes, rank_method="min").reindex(index=ids274)
    tie_frac = float(np.mean([1.0 - len(np.unique(X_all.iloc[:, j])) / len(X_all) for j in range(X_all.shape[1])]))
    pl_mean, fl_mean = score_plage(X_all, genes, ddof=0, align_mode="mean", return_flip_stats=True)
    pl_load, fl_load = score_plage(X_all, genes, ddof=0, align_mode="loading_sum", return_flip_stats=True)
    pl_mean = pl_mean.reindex(index=ids274)
    pl_load = pl_load.reindex(index=ids274)

    def _med_sub(S_df):
        out = pd.Series(index=ids274, dtype=float)
        for q, grp in J.groupby("fine_target"):
            pops, fixed, _ = bm.SUBLINEAGES[q]
            r = s_all[pops].sum(axis=1).to_numpy() / np.maximum(s_all[fixed].to_numpy(), 1e-9)
            out.loc[grp.index] = corr_rows(S_df.loc[grp.index].to_numpy(), r, s_all[fixed].to_numpy())
        return float(out.median())

    sanity_rows = parity_rows + [
        dict(check="singscore_tie_rate_mean_across_96_mixtures", n=96, n_finite=96, max_abs_diff=tie_frac, status="INFO"),
        dict(check="singscore_average_vs_min_tie_sub274_median_diff", n=274, n_finite=274, max_abs_diff=abs(_med_sub(sing_avg) - _med_sub(sing_min)), status="PASS"),
        dict(check="PLAGE_mean_align_flips_of_390", n=fl_mean["n_sigs"], n_finite=fl_mean["n_flipped"], max_abs_diff=float(fl_mean["n_near_ortho_cos_lt_010"]), status="INFO"),
        dict(check="PLAGE_mean_vs_loadingSum_sub274_median_diff", n=274, n_finite=274, max_abs_diff=abs(_med_sub(pl_mean) - _med_sub(pl_load)), status="PASS"),
    ]
    print(f"  DREAM parity PASSED ({len(parity_rows)} checks, max diff <1e-9); 13/116 common failures & 57/100 paired shifts confirmed.", flush=True)
    return s18a, s18b, s18c, s18c_tgt, sanity_rows


# =============================================================================
# 2. CPTAC 6 Carcinomas (n=440, 0%-overlap proteomics) Across 10 Non-Truncated Methods
# =============================================================================

def _read_tar_table(tar: tarfile.TarFile, suffix: str) -> pd.DataFrame:
    matches = [m for m in tar.getmembers() if m.name.endswith("/" + suffix) or m.name == suffix]
    if not matches:
        matches = [m for m in tar.getmembers() if suffix.replace(".txt", "") in m.name and "zscores" not in m.name and "meta_" not in m.name and m.name.endswith(".txt")]
    return pd.read_table(io.BytesIO(tar.extractfile(matches[0]).read()), comment="#", low_memory=False)


def _clean_mat(df: pd.DataFrame, is_protein: bool = False) -> pd.DataFrame:
    sym_col = next((c for c in ["Hugo_Symbol", "Composite.Element.REF", "ENTITY_STABLE_ID", "Gene", "Symbol"] if c in df.columns), df.columns[0])
    syms = df[sym_col].astype(str).str.split("|").str[0].str.strip()
    drop_cols = [c for c in [sym_col, "Entrez_Gene_Id", "Description", "NAME"] if c in df.columns]
    val = df.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce")
    val.index = syms
    val = val[(val.index != "") & (val.index != "nan") & val.index.notna()].groupby(level=0).mean()
    if not is_protein:
        arr = val.to_numpy(dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        if len(fin) and np.nanmin(fin) >= -0.01 and np.nanpercentile(fin, 99) > 30.0:
            val = np.log2(val.clip(lower=0.0) + 1.0)
    return val


def run_cptac6_10methods():
    print("[2/5] Running CPTAC 6 carcinomas (440 sigs, 671 tumors) across 10 non-truncated scoring methods...", flush=True)
    s2b = load_tab("S2b")
    s6 = load_tab("S6").set_index("sig_id")
    s9i = load_tab("S9i")
    s9i_carc = s9i[~s9i["is_cns"].astype(bool)].groupby("sig_id")["protPar_Raw"].median()

    strict_sids = s6[s6["strict_cell_type"].astype(bool) & (s6["named_parent"] != "epithelial")].index.tolist()
    sig_genes = s2b.groupby("sig_id")["gene"].apply(lambda s: [str(x) for x in s.dropna().unique()]).to_dict()
    gs = {sid: sig_genes[sid] for sid in strict_sids if sid in sig_genes}

    cptac_dir = PROJECT_ROOT / "temp/data/cptac"
    cohorts = []
    for name, tfn, rfn, pfn in CPTAC6_SPECS:
        with tarfile.open(cptac_dir / tfn, "r:gz") as tar:
            rna = _clean_mat(_read_tar_table(tar, rfn), is_protein=False)
            prot = _clean_mat(_read_tar_table(tar, pfn), is_protein=True)
            try:
                ds = _read_tar_table(tar, "data_clinical_sample.txt")
            except Exception:
                ds = None
        common = sorted(set(rna.columns) & set(prot.columns))
        if ds is not None and "SAMPLE_ID" in ds.columns:
            sc = next((c for c in ds.columns if "SAMPLE_TYPE" in c.upper() or "TISSUE_TYPE" in c.upper()), None)
            if sc:
                ss = ds.set_index("SAMPLE_ID")[sc].astype(str).str.lower()
                tids = [s for s in common if (s not in ss.index) or ("normal" not in ss.loc[s] and "nat" not in ss.loc[s])]
                if len(tids) >= 30:
                    common = tids
        rna = rna[common]; rna = rna[rna.notna().mean(axis=1) >= 0.50].fillna(0.0)
        prot = prot[common]; prot = prot[prot.notna().mean(axis=1) >= 0.50]
        anchors = {}
        for sid in strict_sids:
            par = str(s6.loc[sid, "named_parent"])
            if par not in PROT_ANCHORS:
                continue
            excl = set(sig_genes.get(sid, []))
            avail = [g for g in PROT_ANCHORS[par] if g in prot.index and g not in excl]
            if len(avail) >= 2:
                sub = prot.loc[avail].to_numpy(dtype=np.float64)
                mu = np.nanmean(sub, axis=1, keepdims=True)
                sd = np.nanstd(sub, axis=1, keepdims=True); sd[sd < 1e-8] = 1.0
                anchors[sid] = np.nanmean((sub - mu) / sd, axis=0)
        cohorts.append((name, rna, anchors))

    methods = [
        ("mean_expr", lambda X: score_mean_expr(X, gs)),
        ("median_expr", lambda X: score_median_expr(X, gs)),
        ("singscore", lambda X: score_singscore(X, gs)),
        ("ssgsea", lambda X: score_ssgsea(X, gs, threads=4)),
        ("addmodulescore", lambda X: score_addmodulescore(X, gs)),
        ("ulm", lambda X: score_ulm(X, gs)),
        ("zscore", lambda X: score_zscore(X, gs, ddof=0)),
        ("gsva", lambda X: score_gsva(X, gs, threads=4)),
        ("plage", lambda X: score_plage(X, gs, ddof=0)),
        ("residualized", lambda X: score_residualized(X, gs, ddof=0)),
    ]

    persig = {}
    for mname, fn in methods:
        d_map = {sid: [] for sid in strict_sids}
        for _, rna, anchors in cohorts:
            S = fn(rna)
            for sid, y in anchors.items():
                if sid not in S.index:
                    continue
                x = S.loc[sid].to_numpy(dtype=np.float64)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 15 and np.std(x[ok]) > 1e-12 and np.std(y[ok]) > 1e-12:
                    d_map[sid].append(float(spearmanr(x[ok], y[ok]).statistic))
        persig[mname] = pd.Series({sid: float(np.median(v)) for sid, v in d_map.items() if v})

    df_ps = pd.DataFrame(persig)
    assert len(df_ps) == 440
    max_diff_z = float((df_ps["zscore"] - s9i_carc.reindex(df_ps.index)).abs().max())
    assert max_diff_z < 1e-12, f"CPTAC6 zscore parity failure: {max_diff_z}"

    ab = s6.loc[df_ps.index, "EchoAudit_Grade"].str.startswith(("GRADE_A", "GRADE_B"))
    cd = s6.loc[df_ps.index, "EchoAudit_Grade"].str.startswith(("GRADE_C", "GRADE_D"))
    parent = s6.loc[df_ps.index, "named_parent"]

    rows = []
    for grp_name in ["all"] + sorted(parent.unique()):
        idx = df_ps.index if grp_name == "all" else df_ps.index[parent == grp_name]
        for mname in EXT10_NONTRUNC:
            v_all = df_ps.loc[idx, mname]
            v_ab = df_ps.loc[idx[ab.loc[idx]], mname]
            v_cd = df_ps.loc[idx[cd.loc[idx]], mname]
            rows.append(dict(
                parent=grp_name, method=mname, tier="core6" if mname in CORE6 else "extended",
                n_all=len(v_all), n_AB=len(v_ab), n_CD=len(v_cd),
                median_all=float(v_all.median()), median_AB=float(v_ab.median()),
                median_CD=float(v_cd.median()), delta_AB_minus_CD=float(v_ab.median() - v_cd.median()),
            ))
    s18d = pd.DataFrame(rows)
    n_pos_50 = int((s18d[s18d["parent"] != "all"]["delta_AB_minus_CD"] > 0).sum())
    assert n_pos_50 == 50
    print(f"  CPTAC6 parity PASSED (440/440 zscore maxdiff={max_diff_z:.2e}); 50/50 method x parent gaps positive.", flush=True)
    return s18d, dict(check="CPTAC6_440_zscore_vs_S9i", n=440, n_finite=440, max_abs_diff=max_diff_z, status="PASS")


# =============================================================================
# 3. IFN-beta (13 External Donors) & Wood IFN-alpha (6 Donors) Multi-Method Audit
# =============================================================================

def run_ifn_and_wood():
    print("[3/5] Running IFN-beta (13 external donors) & Wood IFN-alpha (6 donors) multi-method audit...", flush=True)
    with zipfile.ZipFile(PROJECT_ROOT / "manuscript_NM/Supplementary_Code_1.zip") as z1:
        npz = np.load(io.BytesIO(z1.read("Supplementary_Code_1/derived/response_profiles.npz")), allow_pickle=False)
        cpm = npz["cpm"]; ids = npz["ids"].astype(str); genes = npz["genes"].astype(str)
        sig_df = pd.read_table(z1.open("Supplementary_Code_1/derived/signatures.tsv"))

    gmap, wmap, tmap = {}, {}, {}
    for (t, sname), gg in sig_df[sig_df["use"].astype(bool)].groupby(["target", "set"]):
        gmap[sname] = gg["gene"].astype(str).tolist()
        tmap[sname] = str(t)
        wmap[sname] = gg.set_index("gene")["posterior"].astype(float).to_dict()

    arms = np.array(list(itertools.product([0, 1], repeat=3)))
    profs = np.array([np.log2(1.0 + np.mean(cpm[:, a, np.arange(3), :], axis=1)) for a in arms]).transpose(1, 0, 2)

    def _to_df(mask):
        return pd.DataFrame(profs[mask].reshape(-1, len(genes)).T, index=genes, columns=[f"c{i}" for i in range(int(mask.sum()) * 8)])

    ext_mask = ids[:, 0] != "Kang"
    X_tr = _to_df(~ext_mask)
    X_te = _to_df(ext_mask)
    ext_ids = ids[ext_mask]

    # Wood IFN-alpha (bulk327 & sc327)
    wood_mats = {}
    with zipfile.ZipFile(PROJECT_ROOT / "manuscript_NM/Supplementary_Code_2.zip") as z2:
        for wname in ("bulk327", "sc327"):
            obj = np.load(io.BytesIO(z2.read(f"Supplementary_Code_2/derived/{wname}_profiles.npz")), allow_pickle=False)
            assert np.array_equal(obj["genes"].astype(str), genes)
            xmap = {(str(k[0]), str(k[1]), str(k[2])): obj["x"][i] for i, k in enumerate(obj["ids"])}
            for (d, c, t) in list(xmap):
                if t == "CD4" and (d, c, "CD8") in xmap:
                    xmap[(d, c, "T")] = (xmap[(d, c, "CD4")] + xmap[(d, c, "CD8")]) / 2.0
            d_ids = sorted({d for (d, c, t) in xmap if c == "IFNa"})
            arr = np.array([[[xmap[(d, c, t)] for t in ("T", "B", "M")] for c in ("Baseline", "IFNa")] for d in d_ids])
            wp = np.array([np.log2(1.0 + np.mean(arr[:, a, np.arange(3), :], axis=1)) for a in arms]).transpose(1, 0, 2)
            wood_mats[wname] = (
                np.column_stack([np.full(len(d_ids), wname), d_ids]),
                pd.DataFrame(wp.reshape(-1, len(genes)).T, index=genes, columns=[f"{wname}_{i}" for i in range(len(d_ids) * 8)]),
            )

    def _score_set(mname, X_eval):
        if mname == "zscore_kang":
            return score_mean_expr(freeze_z(X_tr, X_eval), gmap)
        if mname == "source_weighted_z":
            Z = freeze_z(X_tr, X_eval)
            return pd.DataFrame({k: np.average(Z.loc[gl], axis=0, weights=[wmap[k][a] ** 2 for a in gl]) for k, gl in gmap.items()}).T
        if mname == "source_weighted_sing":
            return score_weighted_singscore(X_eval, gmap, wmap)
        if mname == "addmodulescore":
            return score_addmodulescore(X_eval, gmap, ref_gene_means=X_tr.mean(axis=1))
        fn_map = {
            "mean_expr": score_mean_expr, "median_expr": score_median_expr, "singscore": score_singscore,
            "ssgsea": lambda x, g: score_ssgsea(x, g, threads=4), "aucell": score_aucell, "ucell": score_ucell,
            "ulm": score_ulm, "zscore_cohort": lambda x, g: score_zscore(x, g, ddof=0),
            "gsva": lambda x, g: score_gsva(x, g, threads=4), "plage": lambda x, g: score_plage(x, g, ddof=0),
        }
        return fn_map[mname](X_eval, gmap)

    ifn_methods = [
        "mean_expr", "zscore_kang", "zscore_cohort", "singscore", "ssgsea", "gsva", "plage",
        "median_expr", "addmodulescore", "ulm", "aucell", "ucell", "source_weighted_z", "source_weighted_sing",
    ]

    trial_rows = []
    for ds_name, meta_ids, X_eval in [("IFNb_Ext13", ext_ids, X_te), ("Wood_bulk327", *wood_mats["bulk327"]), ("Wood_sc327", *wood_mats["sc327"])]:
        for m in ifn_methods:
            S = _score_set(m, X_eval)
            for sname in gmap:
                tgt = tmap[sname]
                ti = "TBM".index(tgt)
                for (st, dn), vals in zip(meta_ids, S.loc[sname].to_numpy().reshape(-1, 8)):
                    delta = vals[[4, 2, 1]] - vals[0]
                    rk = rankdata(-delta, method="average")
                    trial_rows.append(dict(
                        dataset=ds_name, study=st, donor=dn, signature=sname, target=tgt, method=m,
                        rank=float(rk[ti]), top1=float(rk[ti] == 1.0),
                        auroc=float(roc_auc_score(arms[:, ti], vals)),
                        mono1=int(rk[2] == 1.0), mono_gt_T=int(delta[2] > delta[0]),
                    ))
    tdf = pd.DataFrame(trial_rows)

    # Exact parity vs S16ab
    s16ab = load_tab("S16ab")
    s16ab["donor"] = s16ab["donor"].astype(str)
    s16ab = s16ab.set_index(["study", "donor", "signature", "target"])
    ext_t = tdf[tdf["dataset"] == "IFNb_Ext13"].set_index(["study", "donor", "signature", "target"])
    p0 = ext_t[ext_t["method"] == "zscore_kang"].loc[s16ab.index]
    p1 = ext_t[ext_t["method"] == "source_weighted_z"].loc[s16ab.index]
    md_ifn = max(
        float((p0["top1"] - s16ab["top1_raw"]).abs().max()),
        float((p0["auroc"] - s16ab["auroc_raw"]).abs().max()),
        float((p1["top1"] - s16ab["top1_weighted"]).abs().max()),
        float((p1["auroc"] - s16ab["auroc_weighted"]).abs().max()),
    )
    assert md_ifn < 1e-9, f"S16ab parity error: {md_ifn}"
    assert int(((p1["top1"] > p0["top1"]) & (p1["auroc"] < p0["auroc"])).sum()) == 0

    # Summary per dataset x method (+ study heterogeneity & 3-method / 6-method intersections)
    sum_rows = []
    for ds_name, gds in tdf.groupby("dataset", sort=False):
        per_dn = gds.groupby(["method", "study", "donor", "target"])[["top1", "auroc"]].mean().groupby(level=[0, 1, 2]).mean()
        t_only = gds[gds["target"] == "T"]
        for m in ifn_methods:
            sub_dn = per_dn.loc[m]
            sub_t = t_only[t_only["method"] == m]
            row = dict(
                dataset=ds_name, method=m,
                n_donors=len(sub_dn), n_T_comparisons=len(sub_t),
                top1_equal_lineage=float(sub_dn["top1"].mean()),
                auroc_equal_lineage=float(sub_dn["auroc"].mean()),
                T_mono1_count=int(sub_t["mono1"].sum()),
                T_mono_gt_T_count=int(sub_t["mono_gt_T"].sum()),
                T_donors_any_mono1=int(sub_t.groupby(["study", "donor"])["mono1"].max().sum()),
            )
            if ds_name == "IFNb_Ext13":
                row["Parse_mono1_of24"] = int(sub_t[sub_t["study"] == "Parse"]["mono1"].sum())
                row["HIRISA_mono1_of15"] = int(sub_t[sub_t["study"] == "HIRISA"]["mono1"].sum())
            sum_rows.append(row)

        # Intersections: 3-method (singscore, ssgsea, gsva) and 6-method (+ mean_expr, zscore_kang, plage)
        piv_m1 = t_only.pivot_table(index=["study", "donor", "signature"], columns="method", values="mono1")
        for tag, mlist in [("INTERSECTION_3M_sing_ssgsea_gsva", ["singscore", "ssgsea", "gsva"]),
                           ("INTERSECTION_6M_core6_kangZ", ["mean_expr", "zscore_kang", "singscore", "ssgsea", "gsva", "plage"])]:
            both = piv_m1[mlist].all(axis=1)
            row = dict(
                dataset=ds_name, method=tag, n_donors=int(t_only["donor"].nunique()), n_T_comparisons=len(both),
                top1_equal_lineage=np.nan, auroc_equal_lineage=np.nan,
                T_mono1_count=int(both.sum()), T_mono_gt_T_count=np.nan,
                T_donors_any_mono1=int(both.groupby(level=[0, 1]).any().sum()),
            )
            if ds_name == "IFNb_Ext13":
                row["Parse_mono1_of24"] = int(both.loc["Parse"].sum())
                row["HIRISA_mono1_of15"] = int(both.loc["HIRISA"].sum())
            sum_rows.append(row)

    s18e = pd.DataFrame(sum_rows)
    chk_3m = s18e[(s18e["dataset"] == "IFNb_Ext13") & (s18e["method"] == "INTERSECTION_3M_sing_ssgsea_gsva")].iloc[0]
    assert int(chk_3m["T_mono1_count"]) == 24 and int(chk_3m["Parse_mono1_of24"]) == 21 and int(chk_3m["HIRISA_mono1_of15"]) == 3
    chk_wd = s18e[(s18e["dataset"] == "Wood_bulk327") & (s18e["method"] == "INTERSECTION_3M_sing_ssgsea_gsva")].iloc[0]
    assert int(chk_wd["T_mono1_count"]) == 11
    print(f"  IFN parity PASSED (S16ab maxdiff={md_ifn:.2e}); 3-method mono#1 = 24/39 (Parse 21/24, HIRISA 3/15), Wood bulk = 11/18.", flush=True)
    return s18e, dict(check="IFN_Ext13_91pairs_vs_S16ab", n=91, n_finite=91, max_abs_diff=md_ifn, status="PASS")


# =============================================================================
# 4. Presence Scale Calibration Sensitivity (z_frozen vs z_refit) & Rank Truncation Sweep
# =============================================================================

def run_calibration_and_truncation():
    print("[4/5] Running presence calibration sensitivity (z_frozen vs z_refit) & rank-truncation sweep...", flush=True)
    D = bm.load_dream(PROJECT_ROOT / "temp/data/dream_gse199324")
    pur = sorted(D.purified)
    mix = sorted(D.mixtures)
    X = D.expr

    # 4A. DREAM z_refit vs z_frozen vs mean_expr / singscore / ssGSEA
    cal_rows = []
    for m in ("z_refit", "z_frozen", "mean_expr", "singscore", "ssgsea"):
        def _sc(a, b, gs):
            if m == "z_frozen":
                return score_mean_expr(freeze_z(a, b), gs)
            if m == "z_refit":
                return score_zscore(b, gs, ddof=0)
            if m == "ssgsea":
                return score_ssgsea(b, gs, threads=4)
            return score_mean_expr(b, gs) if m == "mean_expr" else score_singscore(b, gs)

        s_pur = _sc(X[pur], X[pur], bm.DETECTION_MARKERS)
        s_mix = _sc(X[pur], X[mix], bm.DETECTION_MARKERS)
        sens_w1, sens_cli = [], []
        neut_fp = None
        for lin in bm.DETECTION_MARKERS:
            blanks = bm._blanks(D, lin)
            cut = float(np.quantile(s_pur.loc[lin, blanks], 0.95))
            sf = D.shares.loc[mix, lin]
            if lin == "Neutrophil":
                neut_fp = int((s_mix.loc[lin] > cut).sum())
            else:
                m_w1 = (sf >= 0.05) & (sf <= 0.10)
                m_cli = (sf.round(9) >= 0.05) & (sf.round(9) < 0.10)
                sens_w1.append(float((s_mix.loc[lin, m_w1.index[m_w1]] > cut).mean()))
                sens_cli.append(float((s_mix.loc[lin, m_cli.index[m_cli]] > cut).mean()))
        cal_rows.append(dict(
            study="DREAM_internal", method=m,
            four_lineage_sens_5_10_incl=float(np.mean(sens_w1)),
            four_lineage_sens_5_10_cli=float(np.mean(sens_cli)),
            neutrophil_FP_of96=neut_fp,
            neutrophil_spec=float(1.0 - neut_fp / 96.0),
        ))

    # External PaMIX & GeoMx controls
    cnt = pd.read_csv(PROJECT_ROOT / "temp/data/dream_gse199324/GSE199324_symbol_counts.csv.gz", index_col=0).astype(float)
    dream_cpm = np.log2(cnt.div(np.maximum(cnt.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
    E = PROJECT_ROOT / "results/P1_public_validation_round2"
    for study, src in [("GeoMx_T_NK", "GSE174746_HEK393-CCRF_mixture_raw_data.csv.gz"), ("PaMIX_T_NK", "GSE281204_gene_counts_filtered.txt.gz")]:
        isg = study.startswith("GeoMx")
        rec = pd.read_table(E / "derived" / f"{'GeoMx' if isg else 'PaMIX'}_recipe.tsv").set_index("sample")
        if isg:
            Xe = np.log2(pd.read_csv(E / "input" / src, index_col=0).T[rec.index].astype(float) + 1.0)
        else:
            raw_pm = pd.read_table(E / "input" / src, index_col=0)[rec.index].astype(float)
            Xe = np.log2(raw_pm.div(np.maximum(raw_pm.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
        common = dream_cpm.index.intersection(Xe.index)
        tr_c = dream_cpm.loc[common, pur]; Xe_c = Xe.loc[common]
        gs_t = {"T_NK": bm.DETECTION_MARKERS["T_NK"]}
        blanks = bm._blanks(D, "T_NK")
        y = rec["T_NK"]
        b_mask = (y == 0)
        t_mask = np.isclose(y, 0.01) if isg else (y > 0)
        for m in ("z_refit", "z_frozen", "mean_expr", "singscore", "ssgsea"):
            def _sc2(a, b):
                if m == "z_frozen": return score_mean_expr(freeze_z(a, b), gs_t)
                if m == "z_refit": return score_zscore(b, gs_t, ddof=0)
                if m == "ssgsea": return score_ssgsea(b, gs_t, threads=4)
                return score_mean_expr(b, gs_t) if m == "mean_expr" else score_singscore(b, gs_t)
            cut = float(np.quantile(_sc2(tr_c, tr_c).loc["T_NK", blanks], 0.95))
            v = _sc2(tr_c, Xe_c).loc["T_NK"]
            fp = int((v[b_mask] > cut).sum()) if b_mask.any() else np.nan
            tp = int((v[t_mask] > cut).sum())
            loc_fp, loc_tp = np.nan, np.nan
            if isg:
                pl = rec.index.str.contains("PP02")
                lfp, ltp = 0, 0
                for trp in (pl, ~pl):
                    thr = 0.5 * (float(v[b_mask & trp].max()) + float(v[t_mask & trp].min()))
                    lfp += int((v[b_mask & ~trp] > thr).sum())
                    ltp += int((v[t_mask & ~trp] > thr).sum())
                loc_fp, loc_tp = lfp, ltp
            cal_rows.append(dict(
                study=study, method=m,
                transferred_FP=fp, transferred_TP=tp, n_pos=int(t_mask.sum()),
                spearman_rho=float(spearmanr(v, y).statistic),
                xplate_midpoint_FP=loc_fp, xplate_midpoint_TP=loc_tp,
            ))
    s18f = pd.DataFrame(cal_rows)
    dr_cal = s18f[s18f["study"] == "DREAM_internal"].set_index("method")
    assert abs(dr_cal.loc["z_frozen", "four_lineage_sens_5_10_incl"] - 0.987805) < 1e-4
    assert int(dr_cal.loc["z_frozen", "neutrophil_FP_of96"]) == 2 and int(dr_cal.loc["z_refit", "neutrophil_FP_of96"]) == 22

    # 4B. Unified Rank-Truncation Sensitivity Sweep (exact consistent constant-score reporting + AUCell/UCell identity)
    s14c = load_tab("S14c").query("cohort == 'ALL_96'").set_index("sig_id")
    s14j = load_tab("S14j").query("cohort == 'ALL_96' and has_fine_marker").set_index("sig_id")
    s2b = load_tab("S2b")
    sig_genes = s2b.groupby("sig_id", sort=False)["gene"].apply(lambda s: s.dropna().astype(str).unique().tolist()).to_dict()
    gs_390 = {s: sig_genes[s] for s in sorted(s14c.index)}

    X_mix = X[mix]
    G = len(X_mix)
    K = int(np.ceil(0.05 * G))
    # Mathematical identity assertions
    sc_auc = score_aucell(X_mix, gs_390, auc_frac=0.05)
    sc_uc_k = score_ucell(X_mix, gs_390, max_rank=K + 1)
    id_diff_aucell = float(np.max(np.abs(sc_auc.to_numpy() - sc_uc_k.to_numpy())))
    assert id_diff_aucell < 1e-12
    sc_sing = score_singscore(X_mix, gs_390)
    sc_uc_full = score_ucell(X_mix, gs_390, max_rank=G)
    sizes = np.array([len(set(gs_390[k]) & set(X_mix.index)) for k in sc_sing.index], dtype=float)[:, None]
    id_diff_sing = float(np.max(np.abs(((sc_sing.to_numpy() * (G - sizes) + (sizes - 1.0) / 2.0) / (G - (sizes + 1.0) / 2.0)) - sc_uc_full.to_numpy())))
    assert id_diff_sing < 1e-12

    s_mix_sh = D.shares.loc[mix]
    trunc_rows = []
    for rmax in [500, 1000, K + 1, 1500, 3000, 5000, 10000, 15000, G]:
        # T1 DREAM 5-10%
        p_t1 = score_ucell(X[pur], bm.DETECTION_MARKERS, max_rank=rmax)
        m_t1 = score_ucell(X_mix, bm.DETECTION_MARKERS, max_rank=rmax)
        sens_l = []
        for lin in ["T_NK", "myeloid", "B", "stroma"]:
            cut = float(np.quantile(p_t1.loc[lin, bm._blanks(D, lin)], 0.95))
            sf = s_mix_sh[lin]
            m5 = (sf >= 0.05) & (sf <= 0.10)
            sens_l.append(float((m_t1.loc[lin, m5.index[m5]] > cut).mean()))
        # T2 390 & T3 274 with BOTH non-constant median AND zero-imputed median
        S390 = score_ucell(X_mix, gs_390, max_rank=rmax).reindex(index=s14c.index)
        r390 = pd.Series(np.nan, index=s14c.index)
        for par, grp in s14c.groupby("parent"):
            r390.loc[grp.index] = corr_rows(S390.loc[grp.index].to_numpy(), s_mix_sh[par].to_numpy())
        r274 = pd.Series(np.nan, index=s14j.index)
        for q, grp in s14j.groupby("fine_target"):
            pops, fixed, _ = bm.SUBLINEAGES[q]
            rv = s_mix_sh[pops].sum(axis=1).to_numpy() / np.maximum(s_mix_sh[fixed].to_numpy(), 1e-9)
            r274.loc[grp.index] = corr_rows(S390.loc[grp.index].to_numpy(), rv, s_mix_sh[fixed].to_numpy())
        const_390 = int((S390.std(axis=1) <= 1e-12).sum())
        const_274 = int((S390.loc[s14j.index].std(axis=1) <= 1e-12).sum())
        trunc_rows.append(dict(
            max_rank=rmax, frac_genome=round(rmax / float(G), 4),
            note="AUCell_5pct_equivalent" if rmax == K + 1 else ("UCell_default" if rmax == 1500 else ("Full_genome_singscore_affine" if rmax == G else "")),
            DREAM_T1_sens_5_10=float(np.mean(sens_l)),
            T2_390_n_nonconst=390 - const_390, T2_390_const_zero_pct=round(100.0 * const_390 / 390.0, 2),
            T2_390_med_nonconst=float(r390.median()), T2_390_med_zero_imputed=float(r390.fillna(0.0).median()),
            T3_274_n_nonconst=274 - const_274,
            T3_274_med_nonconst=float(r274.median()), T3_274_med_zero_imputed=float(r274.fillna(0.0).median()),
        ))
    s18g = pd.DataFrame(trunc_rows)
    id_checks = [
        dict(check="AUCell_5pct_vs_UCell_Kplus1_identity", n=390, n_finite=390, max_abs_diff=id_diff_aucell, status="PASS"),
        dict(check="singscore_vs_UCell_fullRank_affine_identity", n=390, n_finite=390, max_abs_diff=id_diff_sing, status="PASS"),
    ]
    print(f"  Calibration & truncation PASSED (z_frozen=98.8% vs z_refit=42.8%; AUCell/UCell identity diff={id_diff_aucell:.2e}).", flush=True)
    return s18f, s18g, id_checks


# =============================================================================
# 5. Export Tables + Supplementary_Data_17_MultiMethod_Scoring_Benchmark.xlsx
# =============================================================================

def main():
    t0 = time.time()
    s18a, s18b, s18c, s18c_tgt, sanity_dream = run_dream_suite()
    s18d, sanity_cptac = run_cptac6_10methods()
    s18e, sanity_ifn = run_ifn_and_wood()
    s18f, s18g, sanity_id = run_calibration_and_truncation()

    s18h = pd.DataFrame(sanity_dream + [sanity_cptac, sanity_ifn] + sanity_id)

    save_dual(s18a, "Supplementary_Table_S18a_DREAM_MultiMethod_Summary.tsv")
    save_dual(s18b, "Supplementary_Table_S18b_DREAM_6Method_CommonFailure_274Sigs.tsv")
    save_dual(s18c, "Supplementary_Table_S18c_DREAM_Pairwise_SignatureChoice_Summary.tsv")
    save_dual(s18c_tgt, "Supplementary_Table_S18c2_DREAM_Pairwise_SignatureChoice_ByTarget.tsv")
    save_dual(s18d, "Supplementary_Table_S18d_CPTAC6_10Method_Grade_Stratification.tsv")
    save_dual(s18e, "Supplementary_Table_S18e_IFN_MultiMethod_Overlap_and_StudyHeterogeneity.tsv")
    save_dual(s18f, "Supplementary_Table_S18f_Presence_Scale_Calibration_Sensitivity.tsv")
    save_dual(s18g, "Supplementary_Table_S18g_RankTruncation_Sensitivity_UCell_AUCell.tsv")
    save_dual(s18h, "Supplementary_Table_S18h_Implementation_Sanity_and_Parity.tsv")

    print("[5/5] Writing Supplementary_Data_17_MultiMethod_Scoring_Benchmark.xlsx...", flush=True)
    readme = pd.DataFrame([
        ("S18a_DREAM_Summary", "17 scoring/weighting methods on DREAM physical RNA mixtures (exact within-parent sublineage share, spline, near-matched pairs, Treg, paired shifts vs z-score)"),
        ("S18b_CommonFailure_274", "Per-signature min parent abundance and max sublineage partial rho across 6 canonical methods x 2 panels (13/116 with abund >=0.60 and sub <=0)"),
        ("S18c_PairwiseChoice", "Exploratory cross-panel pairwise signature selection within mapped sublineages (fixed scoring method, cluster bootstrap CIs, reverse abundance cost, disjoint sensitivity)"),
        ("S18c2_ChoiceByTarget", "Per-target breakdown of exploratory pairwise signature selection (showing CD4_T heterogeneity vs Endothelial/Macrophage/CD8_T/NK)"),
        ("S18d_CPTAC6_10Methods", "CPTAC 6 solid carcinomas (n=440 sigs, 671 tumors, 0% overlap) across 10 non-truncated scoring methods, Grade A/B vs C/D and 5-parent breakdown"),
        ("S18e_IFN_MultiMethod", "External 13 IFN-beta donors & Wood 6 IFN-alpha donors across published & source-weighted methods, Parse vs HIRISA heterogeneity, 3-method and 6-method intersections"),
        ("S18f_PresenceCalib", "DREAM z_frozen (98.8%) vs z_refit (42.8%) calibration sensitivity plus PaMIX and GeoMx transferred vs cross-plate midpoint checks"),
        ("S18g_RankTruncation", "UCell R_max sweep (500 to 28,511) with unified non-constant and zero-imputed reporting plus exact AUCell(5%)/UCell(K+1) mathematical equivalence"),
        ("S18h_ParityAndSanity", "Automated parity checks vs S14c/S14d/S14j/S9i/S16ab (<1e-9), singscore tie-method check, and PLAGE sign-alignment check"),
    ], columns=["Sheet", "Description"])

    sheets = [
        ("README", readme),
        ("S18a_DREAM_Summary", s18a),
        ("S18b_CommonFailure_274", s18b),
        ("S18c_PairwiseChoice", s18c),
        ("S18c2_ChoiceByTarget", s18c_tgt),
        ("S18d_CPTAC6_10Methods", s18d),
        ("S18e_IFN_MultiMethod", s18e),
        ("S18f_PresenceCalib", s18f),
        ("S18g_RankTruncation", s18g),
        ("S18h_ParityAndSanity", s18h),
    ]
    for supp_dir in (NM_SUPP, REPO_SUPP):
        supp_dir.mkdir(parents=True, exist_ok=True)
        out_xlsx = supp_dir / "Supplementary_Data_17_MultiMethod_Scoring_Benchmark.xlsx"
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
            for sname, df in sheets:
                df.to_excel(writer, sheet_name=sname[:31], index=False)

    print(f"COMPLETE in {time.time() - t0:.1f}s -> S18a-S18h & Supplementary_Data_17 written to manuscript_NM and _github_repo_echoaudit.")


if __name__ == "__main__":
    main()
