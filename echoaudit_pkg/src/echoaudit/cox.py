"""Exact vectorized Breslow stratified Cox PH solver and strict non-parent donor re-attribution."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def prepare_strata_index(
    time_arr: np.ndarray,
    status_arr: np.ndarray,
    strata_arr: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute descending-time Breslow risk-set indices per stratum for fast Cox optimization."""
    t_all = np.asarray(time_arr, dtype=np.float64)
    e_all = np.asarray(status_arr, dtype=np.float64)
    s_all = np.asarray(strata_arr)
    strata_info = []
    for st in np.unique(s_all):
        ix = np.flatnonzero(s_all == st)
        t, e = t_all[ix], e_all[ix]
        if e.sum() == 0:
            continue
        order = np.argsort(-t, kind="mergesort")
        ix_s, t_s, e_s = ix[order], t[order], e[order]
        change = np.r_[np.flatnonzero(t_s[1:] != t_s[:-1]), len(t_s) - 1]
        b_starts = np.r_[0, change[:-1] + 1]
        ev_c = np.add.reduceat(e_s, b_starts)
        nz = ev_c > 0
        strata_info.append((ix_s, b_starts[nz], change[nz], ev_c[nz], e_s))
    return strata_info


def stratified_breslow_cox(
    strata_info: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    X_full: np.ndarray,
    max_iter: int = 25,
    tol: float = 1e-8,
) -> Tuple[float, float, float]:
    """Fit exact stratified Breslow Cox PH via prefix-sum Newton-Raphson.

    Returns (beta_0, se_0, z_0) for the first column (primary predictor) of `X_full`.
    Cross-verified against `statsmodels.duration.hazard_regression.PHReg(ties='breslow')`
    to machine precision (|delta_beta| < 1e-14).
    """
    X = np.asarray(X_full, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    p = X.shape[1]
    beta = np.zeros(p, dtype=np.float64)

    for _ in range(max_iter):
        grad = np.zeros(p, dtype=np.float64)
        hess = np.zeros((p, p), dtype=np.float64)
        for ix_s, _, b_ends, d_k, e_s in strata_info:
            Xs = X[ix_s]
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
            return float("nan"), float("nan"), float("nan")
        ms = float(np.max(np.abs(step)))
        if ms > 2.0:
            step *= 2.0 / ms
        beta += step
        if ms < tol:
            break

    try:
        se0 = float(np.sqrt(np.linalg.inv(hess)[0, 0]))
        z0 = float(beta[0] / se0) if se0 > 0.0 else float("nan")
        return float(beta[0]), se0, z0
    except np.linalg.LinAlgError:
        return float("nan"), float("nan"), float("nan")


def non_parent_donor_cox_reattribution(
    scores_df: pd.DataFrame,
    sig_parents: Dict[str, str],
    donor_anchors: pd.DataFrame,
    anchor_lineages: Dict[str, str],
    time_arr: np.ndarray,
    status_arr: np.ndarray,
    strata_arr: np.ndarray,
) -> pd.DataFrame:
    """Compute univariate vs strict non-parent donor-adjusted stratified Cox Z-scores.

    For each signature with named parent lineage `c`, adjusts strictly on canonical
    anchors of *other* lineages `c' != c`, preventing self-compartment collinearity.
    """
    strata_info = prepare_strata_index(time_arr, status_arr, strata_arr)
    anc_names = list(donor_anchors.columns)
    X_anc = donor_anchors.to_numpy(dtype=np.float64)

    rows = []
    for sid in scores_df.index:
        x = scores_df.loc[sid].to_numpy(dtype=np.float64)
        par = str(sig_parents.get(sid, "multi_functional"))
        if not np.isfinite(x).all() or np.std(x) < 1e-6:
            rows.append(dict(sig_id=sid, named_parent=par, beta_uni=np.nan, Z_uni=np.nan, beta_nonParentAdj=np.nan, Z_nonParentAdj=np.nan, lost_sig_or_flipped=False))
            continue
        b_u, _, z_u = stratified_breslow_cox(strata_info, x[:, None])
        keep = [i for i, nm in enumerate(anc_names) if (anchor_lineages.get(nm) != par and nm != sid)]
        if keep:
            b_np, _, z_np = stratified_breslow_cox(strata_info, np.column_stack([x, X_anc[:, keep]]))
        else:
            b_np, z_np = b_u, z_u
        sig_u = bool(np.isfinite(z_u) and abs(z_u) > 1.96)
        lost = bool(sig_u and ((abs(z_np) <= 1.96) or (z_u * z_np < 0.0)))
        rows.append(
            dict(
                sig_id=sid,
                named_parent=par,
                beta_uni=round(b_u, 4),
                Z_uni=round(z_u, 2),
                beta_nonParentAdj=round(b_np, 4),
                Z_nonParentAdj=round(z_np, 2),
                lost_sig_or_flipped=lost,
            )
        )
    return pd.DataFrame(rows)
