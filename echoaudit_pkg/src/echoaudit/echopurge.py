"""EchoPurge source-fidelity signature purification, substate collapse audit, and Floor-Aware NMF QC."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EchoPurgeThresholds:
    """Deterministic source-fidelity thresholds for EchoPurge."""

    depmap_med_max: float = 1.0
    depmap_q90_max: float = 3.0
    use_dna_cn_filter: bool = False
    cis_dna_cn_rho_max: float = 0.35
    sc_sym_ratio_min: float = 2.0
    sc_parent_cpm_min: float = 2.0
    mol_share_min: float = 0.25
    mol_share_min_neutrophil: float = 0.15
    max_min_surviving_genes: int = 4
    retained_clean_frac: float = 0.75
    collapse_overlap_cutoff: float = 0.75
    expr_floor_log2: float = 1.0
    expr_floor_cohort_frac: float = 0.10
    state_med_expr_min: float = 0.75
    min_pct_markers_expressed: float = 50.0
    z_cutoff: float = 1.65
    anchor_gate_q75_min: float = 1.0
    deconv_gate_q75_min: float = 0.025
    deconv_gate_q75_min_neutrophil: float = 0.010


def echopurge_signature(
    genes: Iterable[str],
    named_parent: str,
    reference_df: pd.DataFrame,
    thresholds: EchoPurgeThresholds = EchoPurgeThresholds(),
    strict: bool = True,
) -> Tuple[str, List[str], Dict[str, int]]:
    """Purify a single non-epithelial signature using cancer-cell-line and single-cell specificity gates.

    In strict mode (default), missing reference columns raise ValueError and NaN reference values
    fail closed (`dropped_missing_ref`) rather than silently defaulting to zero or one.
    The DNA copy-number gate is optional (`use_dna_cn_filter=False` by default) because ablation
    showed DepMap expression plus single-cell molecular share captures the same filtered genes,
    leaving DNA-CN as a diagnostic axis for Grade D classification.

    Returns
    -------
    status : str
        One of "EXEMPT_EPITHELIAL_NATIVE", "RETAINED_CLEAN", "RESCUED_PURIFIED",
        or "FLAGGED_UNRESCUABLE".
    kept_genes : List[str]
        Purified gene list (empty if flagged unrescuable).
    drop_counts : Dict[str, int]
        Per-axis gene drop counts for transparent provenance.
    """
    unique_genes = list(dict.fromkeys(str(g) for g in genes))
    n_raw = len(unique_genes)
    if named_parent == "epithelial":
        return "EXEMPT_EPITHELIAL_NATIVE", unique_genes, {
            "dropped_depmap_expr": 0,
            "dropped_cis_dnacn": 0,
            "dropped_sc_specificity": 0,
            "dropped_missing_ref": 0,
        }

    if "gene" in reference_df.columns:
        reference_df = reference_df.set_index("gene")
    r_col = f"R_{named_parent}"
    cpm_col = f"CPM_{named_parent}"
    mol_col = f"MolShare_{named_parent}"
    if r_col not in reference_df.columns or cpm_col not in reference_df.columns:
        raise ValueError(f"reference_df missing required lineage columns '{r_col}' and/or '{cpm_col}'")

    has_mol = mol_col in reference_df.columns
    if strict and (not has_mol):
        raise ValueError(f"reference_df missing required molecular-share column '{mol_col}' (strict=True)")

    dm_med_col = "DepMapTrain_med_log2TPM" if "DepMapTrain_med_log2TPM" in reference_df.columns else "DepMap899_med_log2TPM"
    dm_q90_col = "DepMapTrain_q90_log2TPM" if "DepMapTrain_q90_log2TPM" in reference_df.columns else "DepMap899_q90_log2TPM"
    cn_col = "DepMapTrain_cis_DNACN_rho" if "DepMapTrain_cis_DNACN_rho" in reference_df.columns else "DepMap1301_cis_DNACN_rho"

    has_dm_med = dm_med_col in reference_df.columns
    has_dm_q90 = dm_q90_col in reference_df.columns
    has_cn = cn_col in reference_df.columns
    if strict and (not (has_dm_med and has_dm_q90)):
        raise ValueError(
            f"reference_df missing required DepMap expression columns ('{dm_med_col}', '{dm_q90_col}') (strict=True)"
        )
    if strict and thresholds.use_dna_cn_filter and (not has_cn):
        raise ValueError(f"reference_df missing DNA-CN column '{cn_col}' with use_dna_cn_filter=True")

    mol_min = thresholds.mol_share_min_neutrophil if named_parent == "Neutrophil" else thresholds.mol_share_min

    kept: List[str] = []
    drops = {
        "dropped_depmap_expr": 0,
        "dropped_cis_dnacn": 0,
        "dropped_sc_specificity": 0,
        "dropped_missing_ref": 0,
    }
    ref_index = reference_df.index

    for g in unique_genes:
        if g not in ref_index:
            drops["dropped_missing_ref"] += 1
            continue
        row = reference_df.loc[g]
        dm_m = float(row[dm_med_col]) if has_dm_med else float("nan")
        dm_9 = float(row[dm_q90_col]) if has_dm_q90 else float("nan")
        cn_r = float(row[cn_col]) if has_cn else float("nan")
        sc_r = float(row[r_col])
        sc_c = float(row[cpm_col])
        sc_m = float(row[mol_col]) if has_mol else float("nan")

        if strict and (
            (not np.isfinite(dm_m))
            or (not np.isfinite(dm_9))
            or (not np.isfinite(sc_r))
            or (not np.isfinite(sc_c))
            or (not np.isfinite(sc_m))
        ):
            drops["dropped_missing_ref"] += 1
            continue

        if (np.isfinite(dm_m) and dm_m >= thresholds.depmap_med_max) or (
            np.isfinite(dm_9) and dm_9 >= thresholds.depmap_q90_max
        ):
            drops["dropped_depmap_expr"] += 1
            continue
        if thresholds.use_dna_cn_filter and np.isfinite(cn_r) and cn_r >= thresholds.cis_dna_cn_rho_max:
            drops["dropped_cis_dnacn"] += 1
            continue

        mol_ok = (np.isfinite(sc_m) and sc_m >= mol_min) if has_mol else (not strict)
        if (
            np.isfinite(sc_r)
            and np.isfinite(sc_c)
            and sc_r >= thresholds.sc_sym_ratio_min
            and sc_c >= thresholds.sc_parent_cpm_min
            and mol_ok
        ):
            kept.append(g)
        else:
            drops["dropped_sc_specificity"] += 1

    min_keep = min(thresholds.max_min_surviving_genes, max(2, n_raw))
    if len(kept) >= min_keep:
        frac = len(kept) / max(n_raw, 1)
        status = "RETAINED_CLEAN" if frac >= thresholds.retained_clean_frac else "RESCUED_PURIFIED"
        return status, kept, drops
    return "FLAGGED_UNRESCUABLE", [], drops


def flag_within_lineage_collapse(
    purified_map: Dict[str, Sequence[str]],
    sig_parents: Dict[str, str],
    sig_libraries: Optional[Dict[str, str]] = None,
    overlap_cutoff: float = 0.75,
) -> pd.DataFrame:
    """Detect within-lineage substate collapse after purification.

    Flags pairs of distinct signatures sharing the same library and broad parent lineage
    whose post-purification Szymkiewicz-Simpson overlap (`|A & B| / min(|A|, |B|)`) >= cutoff,
    warning users when fine substates have converged onto shared pan-lineage markers.
    """
    groups: Dict[Tuple[str, str], List[str]] = {}
    for sid, gl in purified_map.items():
        if not gl:
            continue
        lib = sig_libraries.get(sid, "default") if sig_libraries else "default"
        par = str(sig_parents.get(sid, "unknown"))
        groups.setdefault((lib, par), []).append(sid)

    rows = []
    for (lib, par), sids in sorted(groups.items()):
        sids = sorted(sids)
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                s1, s2 = sids[i], sids[j]
                g1, g2 = set(purified_map[s1]), set(purified_map[s2])
                inter = len(g1 & g2)
                ov = inter / max(min(len(g1), len(g2)), 1)
                jac = inter / max(len(g1 | g2), 1)
                if ov >= overlap_cutoff:
                    rows.append(
                        dict(
                            library=lib,
                            named_parent=par,
                            sig1=s1,
                            sig2=s2,
                            n_shared=inter,
                            szymkiewicz_simpson_overlap=round(ov, 3),
                            jaccard=round(jac, 3),
                            collapse_flag="WITHIN_LINEAGE_COLLAPSE_WARNING",
                        )
                    )
    return pd.DataFrame(rows)


def echopurge_signature_catalog(
    sig_genes: Dict[str, Sequence[str]],
    sig_parents: Dict[str, str],
    reference_df: pd.DataFrame,
    sig_libraries: Optional[Dict[str, str]] = None,
    thresholds: EchoPurgeThresholds = EchoPurgeThresholds(),
    strict: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, List[str]], pd.DataFrame]:
    """Run EchoPurge across a catalog and return (summary_df, purified_map, collapse_warnings_df)."""
    rows = []
    purified_map: Dict[str, List[str]] = {}
    for sid, glist in sig_genes.items():
        par = str(sig_parents[sid])
        status, kept, drops = echopurge_signature(glist, par, reference_df, thresholds=thresholds, strict=strict)
        purified_map[sid] = kept
        rows.append(
            dict(
                sig_id=sid,
                named_parent=par,
                EchoPurge_status=status,
                n_raw=len(set(glist)),
                n_purified=len(kept),
                **drops,
                purified_genes=",".join(kept),
            )
        )
    out_df = pd.DataFrame(rows)
    col_df = flag_within_lineage_collapse(
        purified_map, sig_parents, sig_libraries=sig_libraries, overlap_cutoff=thresholds.collapse_overlap_cutoff
    )
    collapsed_sids = set(col_df["sig1"]).union(set(col_df["sig2"])) if len(col_df) else set()
    out_df["within_lineage_collapse_warning"] = out_df["sig_id"].isin(collapsed_sids)
    return out_df, purified_map, col_df


def _scale_rows_standard(mat: np.ndarray) -> np.ndarray:
    means = mat.mean(axis=1, keepdims=True)
    stds = mat.std(axis=1, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mat - means) / stds
    z[~np.isfinite(z)] = 0.0
    return z


def scale_rows_floor_aware(
    raw_expr: np.ndarray,
    floor_log2: float = 1.0,
    min_cohort_frac: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Row-wise z-scoring with an absolute expression floor to prevent trace-noise spike amplification."""
    mat = np.asarray(raw_expr, dtype=np.float64)
    expr_pass = (mat >= floor_log2).mean(axis=1) >= min_cohort_frac
    scaled = np.zeros_like(mat, dtype=np.float64)
    if expr_pass.any():
        scaled[expr_pass] = _scale_rows_standard(mat[expr_pass])
    return scaled, expr_pass


def nmf_predict_kl(
    W_full: np.ndarray,
    scaled_data: np.ndarray,
    seed: int = 42,
    max_iter: int = 300,
    tol: float = 1e-5,
) -> np.ndarray:
    """Positive/negative split fixed-W Kullback-Leibler NMF projection with column sum-to-one normalization."""
    V_full = np.vstack([np.maximum(scaled_data, 0.0), np.maximum(-scaled_data, 0.0)])
    keep = V_full.var(axis=1, ddof=1) > 0.0
    n_states = W_full.shape[1]
    n_samples = scaled_data.shape[1]
    if keep.sum() < 2:
        return np.full((n_states, n_samples), 1.0 / n_states, dtype=np.float64)

    V = V_full[keep]
    W = W_full[keep]
    eps = np.finfo(np.float64).eps
    rng = np.random.default_rng(seed)
    H = rng.uniform(0.1, 1.0, size=(n_states, n_samples))
    W_col = W.sum(axis=0, keepdims=True).T + eps
    WT = W.T
    for it in range(1, max_iter + 1):
        H_new = H * ((WT @ (V / np.maximum(W @ H, eps))) / W_col)
        if it % 10 == 0:
            H_new = np.maximum(H_new, eps)
            rel = float(np.max(np.abs(H_new - H)) / (np.max(H) + eps))
            H = H_new
            if rel < tol:
                break
        else:
            H = H_new
    return H / (H.sum(axis=0, keepdims=True) + eps)


def _avg_marker_fc(scaled_data: np.ndarray, gene_state_idx: np.ndarray, assign_idx: np.ndarray, n_states: int) -> np.ndarray:
    scores = np.full(n_states, np.nan, dtype=np.float64)
    n_s = scaled_data.shape[1]
    for s in range(n_states):
        gm = gene_state_idx == s
        if gm.sum() < 2:
            continue
        im = assign_idx == s
        ni = int(im.sum())
        if ni == 0 or ni == n_s:
            continue
        sub = scaled_data[gm, :]
        scores[s] = float(np.nanmean(sub[:, im].mean(axis=1) - sub[:, ~im].mean(axis=1)))
    return scores


def floor_aware_nmf_recovery_qc(
    raw_expr: np.ndarray,
    W_full: np.ndarray,
    gene_state_idx: np.ndarray,
    state_names: Sequence[str],
    keep_gene_mask: Optional[np.ndarray] = None,
    use_floor_gate: bool = True,
    n_bootstraps: int = 30,
    thresholds: EchoPurgeThresholds = EchoPurgeThresholds(),
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Run Floor-Aware + EchoPurge-NMF recovery significance QC (uniform 30-bootstrap default)."""
    mat = np.asarray(raw_expr, dtype=np.float64)
    W_use = np.asarray(W_full, dtype=np.float64)
    g_idx = np.asarray(gene_state_idx, dtype=np.int64)
    n_states = len(state_names)

    if keep_gene_mask is not None:
        km = np.asarray(keep_gene_mask, dtype=bool)
        mat = mat[km]
        g_idx = g_idx[km]
        W_use = W_use[np.concatenate([km, km])]

    n_g, n_s = mat.shape
    if use_floor_gate:
        scaled, expr_pass = scale_rows_floor_aware(
            mat, floor_log2=thresholds.expr_floor_log2, min_cohort_frac=thresholds.expr_floor_cohort_frac
        )
    else:
        expr_pass = np.ones(n_g, dtype=bool)
        scaled = _scale_rows_standard(mat)

    if scaled.shape[0] < 4 or np.abs(scaled).sum() == 0.0:
        H_empty = np.full((n_states, n_s), 1.0 / n_states, dtype=np.float64)
        rows = [
            dict(
                state=st,
                n_markers_kept=int((g_idx == si).sum()),
                pct_markers_expressed=0.0,
                state_med_expr=0.0,
                Z=0.0,
                pass_qc=False,
            )
            for si, st in enumerate(state_names)
        ]
        return pd.DataFrame(rows), H_empty

    H = nmf_predict_kl(W_use, scaled, seed=seed, max_iter=300)
    ass = np.argmax(H, axis=0)
    ref_m = _avg_marker_fc(scaled, g_idx, ass, n_states)

    boots = np.full((n_bootstraps, n_states), np.nan, dtype=np.float64)
    for b in range(n_bootstraps):
        rb = np.random.default_rng(seed + 101 + b)
        rd = np.empty_like(scaled)
        for gi in range(n_g):
            rd[gi] = scaled[gi, rb.permutation(n_s)]
        Hb = nmf_predict_kl(W_use, rd, seed=seed + 1000 + b, max_iter=200)
        boots[b] = _avg_marker_fc(rd, g_idx, np.argmax(Hb, axis=0), n_states)

    with np.errstate(all="ignore"):
        zs = (ref_m - np.nanmean(boots, axis=0)) / np.nanstd(boots, axis=0, ddof=1)

    rows = []
    for si, st in enumerate(state_names):
        gm = g_idx == si
        n_mk = int(gm.sum())
        n_ex = int((gm & expr_pass).sum())
        pct_ex = 100.0 * n_ex / max(n_mk, 1)
        st_med = float(np.median(mat[gm].mean(axis=0))) if n_mk > 0 else 0.0
        z_val = float(zs[si]) if np.isfinite(zs[si]) else 0.0
        if use_floor_gate:
            passed = bool(
                (n_mk >= 4)
                and (pct_ex >= thresholds.min_pct_markers_expressed)
                and (st_med >= thresholds.state_med_expr_min)
                and np.isfinite(zs[si])
                and (zs[si] > thresholds.z_cutoff)
            )
        else:
            passed = bool(np.isfinite(zs[si]) and zs[si] > thresholds.z_cutoff)
        rows.append(
            dict(
                state=st,
                n_markers_kept=n_mk,
                pct_markers_expressed=round(pct_ex, 1),
                state_med_expr=round(st_med, 3),
                Z=round(z_val, 3),
                pass_qc=passed,
            )
        )
    return pd.DataFrame(rows), H


def lineage_presence_gate(
    cohort_anchor_expr: Optional[np.ndarray] = None,
    cohort_deconv_frac: Optional[np.ndarray] = None,
    named_parent: str = "T_NK",
    thresholds: EchoPurgeThresholds = EchoPurgeThresholds(),
) -> Tuple[bool, Dict[str, float]]:
    """Stage-1 parent-lineage presence gate for Dual-Gated EchoPurge-NMF.

    Checks whether the target parent compartment is measurably present in the target bulk
    cohort before attempting within-lineage cell-state recovery:
      - Gate 1a (anchor floor): 75th percentile across samples of the median expression across
        high-exclusivity parent-lineage anchors >= `anchor_gate_q75_min` (default 1.0 log2[CPM+1]).
      - Gate 1b (optional deconvolution proportion floor): 75th percentile of Stage-2
        deconvolution proportions (e.g. BayesPrism `theta_f`) >= `deconv_gate_q75_min`
        (0.025 for major compartments; 0.010 for Neutrophil).
    """
    if named_parent == "epithelial":
        return True, {"anchor_q75": float("nan"), "deconv_q75": float("nan")}

    passed = True
    metrics: Dict[str, float] = {"anchor_q75": float("nan"), "deconv_q75": float("nan")}

    if cohort_anchor_expr is not None:
        arr = np.asarray(cohort_anchor_expr, dtype=np.float64)
        sample_med = np.nanmedian(arr, axis=0) if arr.ndim == 2 else arr
        anc_q75 = float(np.nanquantile(sample_med, 0.75)) if sample_med.size else 0.0
        metrics["anchor_q75"] = round(anc_q75, 4)
        if not np.isfinite(anc_q75) or anc_q75 < thresholds.anchor_gate_q75_min:
            passed = False

    if cohort_deconv_frac is not None:
        frac = np.asarray(cohort_deconv_frac, dtype=np.float64).ravel()
        dec_q75 = float(np.nanquantile(frac, 0.75)) if frac.size else 0.0
        metrics["deconv_q75"] = round(dec_q75, 4)
        tau = (
            thresholds.deconv_gate_q75_min_neutrophil
            if named_parent == "Neutrophil"
            else thresholds.deconv_gate_q75_min
        )
        if not np.isfinite(dec_q75) or dec_q75 < tau:
            passed = False

    return passed, metrics


def dual_gated_nmf_recovery_qc(
    raw_expr: np.ndarray,
    W_full: np.ndarray,
    gene_state_idx: np.ndarray,
    state_names: Sequence[str],
    named_parent: str = "T_NK",
    keep_gene_mask: Optional[np.ndarray] = None,
    cohort_anchor_expr: Optional[np.ndarray] = None,
    cohort_deconv_frac: Optional[np.ndarray] = None,
    n_bootstraps: int = 30,
    thresholds: EchoPurgeThresholds = EchoPurgeThresholds(),
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Two-stage Dual-Gated EchoPurge-NMF recovery QC.

    Stage 1 verifies target parent-lineage presence via high-exclusivity lineage anchors
    (Gate 1a) and optional deconvolution proportions (Gate 1b).
    Stage 2 runs floor-aware 30-bootstrap EchoPurge-NMF on purified markers.
    """
    gate_ok, gate_metrics = lineage_presence_gate(
        cohort_anchor_expr=cohort_anchor_expr,
        cohort_deconv_frac=cohort_deconv_frac,
        named_parent=named_parent,
        thresholds=thresholds,
    )
    qc_df, H = floor_aware_nmf_recovery_qc(
        raw_expr=raw_expr,
        W_full=W_full,
        gene_state_idx=gene_state_idx,
        state_names=state_names,
        keep_gene_mask=keep_gene_mask,
        use_floor_gate=True,
        n_bootstraps=n_bootstraps,
        thresholds=thresholds,
        seed=seed,
    )
    qc_df["stage1_lineage_gate_pass"] = bool(gate_ok)
    qc_df["stage1_anchor_q75"] = gate_metrics["anchor_q75"]
    qc_df["stage1_deconv_q75"] = gate_metrics["deconv_q75"]
    qc_df["pass_qc"] = qc_df["pass_qc"] & bool(gate_ok)
    return qc_df, H
