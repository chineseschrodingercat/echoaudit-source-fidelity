"""Discrete-threshold-free mass-action posterior source-probability weighting (EchoAudit-Prob)
and Hierarchical Factorized Fine-12 Bayesian Posterior weighting.

Given compartment-level single-cell expression rates (CPM_k), compartment transcript
mass fractions (f_k), and pure-carcinoma upper-envelope expression (DepMap linear TPM),
every gene g receives a closed-form posterior probability of originating from its named
parent lineage p:

    w_g(p) = [ f_p (mu_{g,p} + eps) / ( f_p (mu_{g,p} + eps)
             + sum_{k != p, epi} f_k (mu_{g,k} + eps)
             + f_epi (max(mu_{g,epi}^{sc}, mu_{g,DM}^{q90}) + eps) ) ]
             * [ mu_{g,p} / (mu_{g,p} + det_scale) ]

For fine-grained cell sublineages s inside a multi-sibling broad compartment C(s)
(e.g., CD8_T/CD4_T/NK inside T_NK, Endothelial/Fibroblast inside stroma,
Macrophage/DC/Mast inside myeloid, B_cell/Plasma inside B), hierarchical Bayesian
factorization combines the pan-cancer broad posterior with the within-compartment
sibling conditional probability:

    w_g^{hier}(s) = P(Z_g in C(s) | bulk) * P(Z_g = s | Z_g in C(s))

No arbitrary discrete gene cutoffs on fold-change, DepMap TPM, or molecular share are
required. The unregularized physical mass-action share S_mol = f_p*mu_{g,p} / sum_k f_k*mu_{g,k}
exceeds 0.5 if and only if R > (1 - f_p) / f_p; the regularized score w_g(p) incorporates
three conservative safeguards (pseudocount eps, DepMap q90 malignant upper envelope, and
smooth detection shrinkage mu_{g,p}/(mu_{g,p}+det_scale)) so w_g(p) <= S_mol for modest
expression or cancer-line excess and converges asymptotically to S_mol when mu_{g,p} >> 1
and cancer-line expression does not exceed scRNA epithelium.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

CANONICAL_TME_LINEAGES: Tuple[str, ...] = (
    "Neutrophil",
    "myeloid",
    "epithelial",
    "T_NK",
    "B",
    "stroma",
)

FINE12_TO_BROAD: Dict[str, str] = {
    "Epithelial": "epithelial",
    "Fibroblast": "stroma",
    "Endothelial": "stroma",
    "Macrophage": "myeloid",
    "DC": "myeloid",
    "Mast": "myeloid",
    "Neutrophil": "Neutrophil",
    "CD8_T": "T_NK",
    "CD4_T": "T_NK",
    "NK": "T_NK",
    "B_cell": "B",
    "Plasma": "B",
}

FINE12_MULTI_SIBLING: Tuple[str, ...] = (
    "Fibroblast",
    "Endothelial",
    "Macrophage",
    "DC",
    "Mast",
    "CD8_T",
    "CD4_T",
    "NK",
    "B_cell",
    "Plasma",
)


def _resolve_lineages(ref_df: pd.DataFrame, lineages: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if lineages is not None:
        return tuple(lineages)
    present = tuple(ln for ln in CANONICAL_TME_LINEAGES if f"CPM_{ln}" in ref_df.columns)
    if present:
        return present
    return tuple(c[4:] for c in ref_df.columns if c.startswith("CPM_"))


def infer_compartment_fractions(
    ref_df: pd.DataFrame,
    lineages: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Infer compartment transcript mass fractions f_k directly from ref_df.

    Uses the exact row-normalized mass-action identity: for every gene g expressed
    across compartments, r_{g,k} = MolShare_{g,k} / CPM_{g,k} = f_k / Z_g, so
    r_{g,k} / sum_j r_{g,j} == f_k identically independent of Z_g. Falls back to
    uniform prior 1 / K if MolShare columns are unavailable.
    """
    lins = _resolve_lineages(ref_df, lineages)
    if all(f"CPM_{ln}" in ref_df.columns and f"MolShare_{ln}" in ref_df.columns for ln in lins):
        cpm_mat = np.column_stack([
            pd.to_numeric(ref_df[f"CPM_{ln}"], errors="coerce").to_numpy(dtype=np.float64)
            for ln in lins
        ])
        ms_mat = np.column_stack([
            pd.to_numeric(ref_df[f"MolShare_{ln}"], errors="coerce").to_numpy(dtype=np.float64)
            for ln in lins
        ])
        valid = np.all(np.isfinite(cpm_mat) & np.isfinite(ms_mat) & (cpm_mat > 0.05) & (ms_mat > 0.0), axis=1)
        if valid.sum() >= 3:
            r = ms_mat[valid] / cpm_mat[valid]
            row_sum = r.sum(axis=1, keepdims=True)
            ok = (row_sum[:, 0] > 0) & np.all(np.isfinite(r), axis=1)
            if ok.sum() >= 3:
                p_mat = r[ok] / row_sum[ok]
                med = np.median(p_mat, axis=0)
                if med.sum() > 0:
                    med = med / med.sum()
                    return {ln: float(med[i]) for i, ln in enumerate(lins)}
    k = float(max(len(lins), 1))
    return {ln: 1.0 / k for ln in lins}


def compute_mass_action_posterior(
    ref_df: pd.DataFrame,
    parent_lineage: str,
    *,
    compartment_fractions: Optional[Mapping[str, float]] = None,
    lineages: Optional[Sequence[str]] = None,
    depmap_col: str = "DepMapTrain_q90_log2TPM",
    pseudocount_cpm: float = 0.5,
    detection_scale_cpm: float = 1.0,
) -> pd.Series:
    """Compute closed-form zero-threshold mass-action posterior weights w_g(p) in [0, 1].

    Parameters
    ----------
    ref_df : pd.DataFrame
        Gene-indexed (or containing a ``gene`` column) reference table with ``CPM_{k}``
        columns and optional ``DepMapTrain_q90_log2TPM`` (or ``DepMapTrain_med_log2TPM``).
    parent_lineage : str
        Named parent compartment (must appear in ``lineages``).
    compartment_fractions : Mapping[str, float], optional
        Expected bulk transcript fractions f_k across compartments. If omitted, inferred
        automatically from ``MolShare_{k}`` / ``CPM_{k}`` in ``ref_df``.
    lineages : Sequence[str], optional
        Ordered compartment names (auto-detected from ``CPM_*`` columns if omitted).
    depmap_col : str
        Log2(TPM+1) pure-carcinoma column used to form the conservative malignant upper
        envelope ``max(CPM_epithelial, 2**depmap_log2 - 1)``.
    pseudocount_cpm : float
        Small additive pseudocount (default 0.5 CPM) to regularize unexpressed genes.
    detection_scale_cpm : float
        Smooth Michaelis-Menten detection factor ``CPM_p / (CPM_p + detection_scale_cpm)``
        so genes unexpressed in the parent shrink continuously to 0.
    """
    df = ref_df.set_index("gene") if "gene" in ref_df.columns else ref_df
    lins = _resolve_lineages(df, lineages)
    if parent_lineage not in lins:
        raise ValueError(f"Unknown parent_lineage '{parent_lineage}'; expected one of {list(lins)}")

    f_map = (
        {ln: float(compartment_fractions[ln]) for ln in lins}
        if compartment_fractions is not None
        else infer_compartment_fractions(df, lineages=lins)
    )
    if any(not np.isfinite(v) or v < 0 for v in f_map.values()):
        raise ValueError("Compartment fractions must be finite and nonnegative")
    if not np.isfinite(pseudocount_cpm) or pseudocount_cpm < 0:
        raise ValueError("pseudocount_cpm must be finite and nonnegative")
    if not np.isfinite(detection_scale_cpm) or detection_scale_cpm < 0:
        raise ValueError("detection_scale_cpm must be finite and nonnegative")
    f_tot = sum(f_map.values())
    if f_tot <= 0:
        raise ValueError("compartment_fractions must sum to a positive value.")
    f_map = {ln: v / f_tot for ln, v in f_map.items()}

    if "CPM_epithelial" in df.columns:
        epi_sc = pd.to_numeric(df["CPM_epithelial"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if depmap_col in df.columns:
            dm_log = pd.to_numeric(df[depmap_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            dm_lin = np.maximum(np.power(2.0, dm_log) - 1.0, 0.0)
            epi_rate = np.maximum(epi_sc, dm_lin)
        else:
            epi_rate = epi_sc
    else:
        epi_rate = np.zeros(len(df), dtype=np.float64)

    eps = float(pseudocount_cpm)
    denom = f_map["epithelial"] * (epi_rate + eps) if "epithelial" in f_map else np.zeros(len(df), dtype=np.float64)
    for ln in lins:
        if ln == "epithelial":
            continue
        cpm_k = pd.to_numeric(df[f"CPM_{ln}"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        denom = denom + f_map[ln] * (cpm_k + eps)

    cpm_p = pd.to_numeric(df[f"CPM_{parent_lineage}"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    if parent_lineage == "epithelial":
        num = f_map["epithelial"] * (epi_rate + eps)
    else:
        num = f_map[parent_lineage] * (cpm_p + eps)

    p_det = np.divide(cpm_p, cpm_p + detection_scale_cpm,
                      out=np.zeros_like(cpm_p), where=cpm_p > 0)
    w = np.clip((num / np.maximum(denom, 1e-12)) * p_det, 0.0, 1.0)
    return pd.Series(w, index=df.index.astype(str), name=f"w_{parent_lineage}")


def score_probabilistic_signature(
    expr_df: pd.DataFrame,
    genes: Sequence[str],
    posterior_weights: pd.Series,
    *,
    gamma: float = 2.0,
) -> Tuple[pd.Series, Dict[str, float]]:
    """Compute zero-threshold posterior-weighted signature score across samples.

    For each available signature gene g, computes across-sample z-scores z_{g,t} and
    combines them with normalized weights ``w_g**gamma / sum(w_g**gamma)``.

    Returns ``(scores_series, diagnostics_dict)`` where diagnostics include
    ``n_genes_used``, ``mean_posterior_weight`` (E[w]), ``weighted_expected_fidelity``,
    and ``effective_n_genes`` (inverse Simpson index of normalized weights).
    """
    avail = [g for g in genes if g in expr_df.index]
    if len(avail) == 0:
        empty = pd.Series(np.nan, index=expr_df.columns, dtype=np.float64)
        return empty, {
            "n_genes_used": 0,
            "mean_posterior_weight": float("nan"),
            "weighted_expected_fidelity": float("nan"),
            "effective_n_genes": 0.0,
        }

    sub = expr_df.loc[avail].to_numpy(dtype=np.float64)
    w_raw = np.nan_to_num(
        np.array([float(posterior_weights.get(g, 0.0)) for g in avail], dtype=np.float64),
        nan=0.0,
    )
    w_raw = np.clip(w_raw, 0.0, 1.0)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    w_pow = np.power(w_raw, float(gamma))
    if w_pow.sum() <= 1e-12:
        # Keep v1.3.0 scores, but disclose unsupported uniform weighting.
        import warnings
        warnings.warn("No usable posterior mass. Returning the unweighted mean.",
                      RuntimeWarning, stacklevel=2)
        w_norm = np.ones_like(w_pow) / float(len(w_pow))
    else:
        w_norm = w_pow / w_pow.sum()

    mu = sub.mean(axis=1, keepdims=True)
    sd = sub.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    z = (sub - mu) / sd
    scores = (w_norm[:, None] * z).sum(axis=0)

    eff_n = float(1.0 / np.maximum(np.sum(w_norm ** 2), 1e-12))
    diag = {
        "n_genes_used": int(len(avail)),
        "mean_posterior_weight": float(np.mean(w_raw)),
        "weighted_expected_fidelity": float(np.sum(w_norm * w_raw)),
        "effective_n_genes": eff_n,
    }
    return pd.Series(scores, index=expr_df.columns, dtype=np.float64), diag


def score_probabilistic_catalog(
    expr_df: pd.DataFrame,
    sig_genes: Mapping[str, Sequence[str]],
    sig_parents: Mapping[str, str],
    ref_df: pd.DataFrame,
    *,
    gamma: float = 2.0,
    min_expected_fidelity: float = 0.0,
    compartment_fractions: Optional[Mapping[str, float]] = None,
    depmap_col: str = "DepMapTrain_q90_log2TPM",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score an entire catalog of signatures using zero-threshold posterior weighting.

    Returns ``(scores_df, summary_df)`` where ``scores_df`` has shape
    ``(n_signatures, n_samples)`` and ``summary_df`` records per-signature diagnostics
    including ``mean_posterior_weight``, ``weighted_expected_fidelity``,
    ``effective_n_genes``, and ``passes_fidelity_gate``.
    """
    post_cache: Dict[str, pd.Series] = {}
    score_rows: Dict[str, pd.Series] = {}
    summary_rows = []

    for sid, genes in sig_genes.items():
        par = sig_parents.get(sid, "")
        if par not in post_cache:
            post_cache[par] = compute_mass_action_posterior(
                ref_df,
                par,
                compartment_fractions=compartment_fractions,
                depmap_col=depmap_col,
            )
        sc, diag = score_probabilistic_signature(expr_df, genes, post_cache[par], gamma=gamma)
        passes = bool(
            np.isfinite(diag["weighted_expected_fidelity"])
            and diag["weighted_expected_fidelity"] >= float(min_expected_fidelity)
            and diag["n_genes_used"] >= 1
        )
        score_rows[sid] = sc
        summary_rows.append(
            {
                "sig_id": sid,
                "named_parent": par,
                "n_raw": len(genes),
                "gamma": float(gamma),
                **diag,
                "passes_fidelity_gate": passes,
            }
        )

    scores_df = pd.DataFrame.from_dict(score_rows, orient="index")
    summary_df = pd.DataFrame(summary_rows)
    return scores_df, summary_df


@lru_cache(maxsize=1)
def load_fine12_sibling_posteriors() -> pd.DataFrame:
    """Load the bundled multi-cancer Fine-12 within-compartment sibling posterior table.

    Built from 45 primary human solid tumors across 3 independent organs (Wu 2021 Breast
    GSE176078 n=26, Kim 2020 LUAD GSE131907 n=11, Chen 2024 Bladder GSE267718 n=8)
    covering 25,097 genes and all 10 multi-sibling fine sublineages.
    """
    data_file = resources.files("echoaudit.data").joinpath("gene_fine12_sibling_posteriors.tsv.gz")
    with resources.as_file(data_file) as path:
        df = pd.read_table(path)
    return df.set_index("gene")


def compute_hierarchical_fine12_posterior(
    ref_df: pd.DataFrame,
    fine_sublineage: str,
    *,
    sibling_df: Optional[pd.DataFrame] = None,
    compartment_fractions: Optional[Mapping[str, float]] = None,
    lineages: Optional[Sequence[str]] = None,
    depmap_col: str = "DepMapTrain_q90_log2TPM",
    pseudocount_cpm: float = 0.5,
    detection_scale_cpm: float = 1.0,
) -> pd.Series:
    """Compute hierarchical factorized Fine-12 posterior weights w_g^{hier}(s) in [0, 1].

    Applies the exact probability chain rule:
        P(Z_g = s | bulk) = P(Z_g in C(s) | bulk) * P(Z_g = s | Z_g in C(s))

    where P(Z_g in C(s) | bulk) is computed from the pan-cancer broad-compartment
    mass-action reference (suppressing malignant and cross-compartment leakage) and
    P(Z_g = s | Z_g in C(s)) is the within-compartment sibling conditional probability
    (resolving CD8/CD4/NK, Endothelial/Fibroblast, Macrophage/DC/Mast, and B_cell/Plasma
    sibling hijacking without sacrificing broad-compartment specificity).
    """
    if fine_sublineage not in FINE12_TO_BROAD:
        raise ValueError(
            f"Unknown fine_sublineage '{fine_sublineage}'; expected one of {sorted(FINE12_TO_BROAD)}"
        )
    broad_parent = FINE12_TO_BROAD[fine_sublineage]
    w_broad = compute_mass_action_posterior(
        ref_df,
        broad_parent,
        compartment_fractions=compartment_fractions,
        lineages=lineages,
        depmap_col=depmap_col,
        pseudocount_cpm=pseudocount_cpm,
        detection_scale_cpm=detection_scale_cpm,
    )
    if fine_sublineage not in FINE12_MULTI_SIBLING:
        return w_broad.rename(f"w_hier_{fine_sublineage}")

    sib_tbl = load_fine12_sibling_posteriors() if sibling_df is None else (
        sibling_df.set_index("gene") if "gene" in sibling_df.columns else sibling_df
    )
    col = f"P_sib_{fine_sublineage}"
    if col not in sib_tbl.columns:
        raise ValueError(f"Sibling posterior column '{col}' missing from sibling_df.")

    # Genes absent from the Fine-12 sibling table default neutrally to 1/n_siblings
    n_sibs = sum(1 for k, v in FINE12_TO_BROAD.items() if v == broad_parent)
    p_sib = sib_tbl[col].reindex(w_broad.index).fillna(1.0 / max(n_sibs, 1)).to_numpy(dtype=np.float64)
    w_hier = np.clip(w_broad.to_numpy(dtype=np.float64) * np.clip(p_sib, 0.0, 1.0), 0.0, 1.0)
    return pd.Series(w_hier, index=w_broad.index, name=f"w_hier_{fine_sublineage}")


def score_hierarchical_fine12_signature(
    expr_df: pd.DataFrame,
    genes: Sequence[str],
    fine_sublineage: str,
    ref_df: pd.DataFrame,
    *,
    gamma: float = 2.0,
    sibling_df: Optional[pd.DataFrame] = None,
    compartment_fractions: Optional[Mapping[str, float]] = None,
    depmap_col: str = "DepMapTrain_q90_log2TPM",
) -> Tuple[pd.Series, Dict[str, float]]:
    """Score a signature using Hierarchical Factorized Fine-12 Bayesian posterior weights."""
    w_hier = compute_hierarchical_fine12_posterior(
        ref_df,
        fine_sublineage,
        sibling_df=sibling_df,
        compartment_fractions=compartment_fractions,
        depmap_col=depmap_col,
    )
    return score_probabilistic_signature(expr_df, genes, w_hier, gamma=gamma)
