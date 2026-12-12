"""Molecular-majority boundary and exact 2^L multi-lineage Shapley attribution."""
from __future__ import annotations

from functools import lru_cache
from math import comb
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_LINEAGES: Tuple[str, ...] = (
    "Neutrophil",
    "myeloid",
    "epithelial",
    "T_NK",
    "B",
    "stroma",
    "other",
)


def molecular_majority_threshold(f: float) -> float:
    """Return the parent expression ratio R*(f) = (1 - f) / f required for 50% molecular share."""
    if not np.isfinite(f) or f <= 0.0 or f >= 1.0:
        return float("nan")
    return float((1.0 - f) / f)


def mass_action_threshold(f: float) -> float:
    """Alias for molecular_majority_threshold(f) = (1 - f) / f."""
    return molecular_majority_threshold(f)


def molecular_ownership_share(f: float, R: float) -> float:
    """Return parent molecular share f*R / (f*R + 1 - f) in [0, 1]."""
    if not (np.isfinite(f) and np.isfinite(R)) or f <= 0.0 or f >= 1.0 or R < 0.0:
        return float("nan")
    num = f * R
    den = num + (1.0 - f)
    return float(num / den) if den > 0.0 else float("nan")


def molecular_majority_margin_log2(f: float, R: float) -> float:
    """Return log2(R / R*(f)); >0 denotes >50% parent molecular share."""
    r_star = molecular_majority_threshold(f)
    if not (np.isfinite(r_star) and np.isfinite(R)) or r_star <= 0.0 or R <= 0.0:
        return float("nan")
    return float(np.log2(R / r_star))


def mass_action_margin_log2(f: float, R: float) -> float:
    """Alias for molecular_majority_margin_log2(f, R)."""
    return molecular_majority_margin_log2(f, R)


@lru_cache(maxsize=16)
def _shapley_tables(n_lineages: int):
    if n_lineages < 2 or n_lineages > 14:
        raise ValueError(f"n_lineages must be in [2, 14], got {n_lineages}")
    masks = (np.arange(1 << n_lineages)[:, None] & (1 << np.arange(n_lineages))) != 0
    shap_ix = [np.flatnonzero(~masks[:, i]) for i in range(n_lineages)]
    shap_w = [
        np.array(
            [1.0 / (n_lineages * comb(n_lineages - 1, int(k))) for k in masks[ix].sum(axis=1)],
            dtype=np.float64,
        )
        for ix in shap_ix
    ]
    return masks, shap_ix, shap_w


def exact_shapley_shares(counts: np.ndarray, gene_indices: Sequence[int]) -> np.ndarray:
    """Compute exact normalized 2^L lineage Shapley shares for a signature.

    Parameters
    ----------
    counts : np.ndarray, shape (L, G)
        Non-negative pseudobulk UMI/count matrix with L lineages (rows) and G genes (columns).
    gene_indices : Sequence[int]
        Column indices of signature genes in `counts`.

    Returns
    -------
    np.ndarray, shape (L,)
        Normalized Shapley ownership shares summing to 1.0 (or NaN if degenerate).
    """
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("counts must be a 2D array of shape (n_lineages, n_genes)")
    n_lin, n_genes = arr.shape
    if not np.isfinite(arr).all() or np.any(arr < 0):
        raise ValueError("Counts must be finite and nonnegative")
    indices = list(gene_indices)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
           or i < 0 or i >= n_genes for i in indices):
        raise ValueError("Signature indices must be integers in [0, n_genes)")
    idx = np.asarray(sorted(set(indices)), dtype=np.int64)
    if idx.size == 0:
        return np.full(n_lin, np.nan, dtype=np.float64)

    masks, shap_ix, shap_w = _shapley_tables(n_lin)
    target = arr[:, idx]
    keep = np.ones(n_genes, dtype=bool)
    keep[idx] = False
    background = np.sort(arr[:, keep].sum(axis=0))

    values = masks @ target  # (2^L, |S|)
    scores = (
        idx.size
        + 1.0
        + np.searchsorted(background, values, "left")
        + np.searchsorted(background, values, "right")
    ).mean(axis=1) / (2.0 * n_genes)

    parts = np.empty(n_lin, dtype=np.float64)
    for i in range(n_lin):
        ix = shap_ix[i]
        parts[i] = float(np.dot(shap_w[i], scores[ix | (1 << i)] - scores[ix]))
    total = float(parts.sum())
    return parts / total if total > 0.0 else np.full(n_lin, np.nan, dtype=np.float64)


def audit_signature_on_pseudobulk(
    samples: Dict[str, Tuple[pd.Index, np.ndarray]],
    genes: Iterable[str],
    named_parent: str,
    lineages: Sequence[str] = DEFAULT_LINEAGES,
    named_count: int = 6,
) -> Dict[str, float | str | bool]:
    """Audit a single gene signature across a collection of tumor pseudobulk matrices.

    Parameters
    ----------
    samples : dict
        Mapping sample_id -> (gene_index: pd.Index, counts: np.ndarray[L, G]).
    genes : Iterable[str]
        Gene symbols in the signature.
    named_parent : str
        Target parent lineage name present in `lineages`.
    lineages : Sequence[str]
        Ordered lineage names matching rows of `counts`.
    named_count : int
        Number of leading named lineages considered for cross-lineage dominance (excludes trailing 'other').
    """
    lin_list = list(lineages)
    if named_parent not in lin_list:
        raise ValueError(f"named_parent '{named_parent}' not in lineages {lin_list}")
    pi = lin_list.index(named_parent)
    gene_set = set(str(g) for g in genes)

    shaps, fs, rs, leads = [], [], [], []
    all_sh = []
    for _, (gidx, mat) in samples.items():
        arr = np.asarray(mat, dtype=np.float64)
        g2i = {str(g): i for i, g in enumerate(gidx)}
        idxs = [g2i[g] for g in gene_set if g in g2i]
        if len(idxs) < 2:
            continue
        ia = np.asarray(sorted(idxs), dtype=np.int64)
        mol = arr[:, ia].sum(axis=1)
        lsum = arr.sum(axis=1)
        if mol.sum() <= 0.0 or lsum.sum() <= 0.0:
            continue
        sh = exact_shapley_shares(arr, ia)
        if not np.isfinite(sh).all():
            continue
        all_sh.append(sh)
        shaps.append(100.0 * sh[pi])
        leads.append(int(np.nanargmax(sh[:named_count]) == pi))
        f_val = float(lsum[pi] / lsum.sum())
        fs.append(f_val)
        o_mol = float(mol.sum() - mol[pi])
        o_lib = float(lsum.sum() - lsum[pi])
        if lsum[pi] > 0.0 and o_mol > 0.0 and o_lib > 0.0:
            rs.append(float((mol[pi] / lsum[pi]) / (o_mol / o_lib)))

    if not all_sh:
        return dict(
            n_tumors_scored=0,
            med_parent_f=np.nan,
            med_parent_R=np.nan,
            R_star_50pct=np.nan,
            mass_action_margin_log2=np.nan,
            med_parent_shap_pct=np.nan,
            top_med_lineage="NA",
            top_med_shap_pct=np.nan,
            pct_tumors_parent_rank1=np.nan,
            cross_lineage_dominated=False,
        )

    sh_mat = np.vstack(all_sh)
    med_by_lin = np.nanmedian(sh_mat[:, :named_count], axis=0) * 100.0
    top_idx = int(np.nanargmax(med_by_lin))
    med_f = float(np.nanmedian(fs))
    med_R = float(np.nanmedian(rs)) if rs else float("nan")
    return dict(
        n_tumors_scored=len(all_sh),
        med_parent_f=round(med_f, 5),
        med_parent_R=round(med_R, 3) if np.isfinite(med_R) else np.nan,
        R_star_50pct=round(mass_action_threshold(med_f), 2),
        mass_action_margin_log2=round(mass_action_margin_log2(med_f, med_R), 3) if np.isfinite(med_R) else np.nan,
        med_parent_shap_pct=round(float(np.nanmedian(shaps)), 2),
        top_med_lineage=lin_list[top_idx],
        top_med_shap_pct=round(float(med_by_lin[top_idx]), 2),
        pct_tumors_parent_rank1=round(100.0 * float(np.mean(leads)), 1),
        cross_lineage_dominated=bool(top_idx != pi),
    )
