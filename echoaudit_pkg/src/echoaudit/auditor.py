"""Four-axis EchoAudit deployment grading gate and cytogenetic amplicon screening."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .metrics import DEFAULT_LINEAGES, mass_action_margin_log2, mass_action_threshold


@dataclass(frozen=True)
class EchoAuditThresholds:
    """Deterministic thresholds for four-axis EchoAudit deployment grading."""

    scna_cis_rho_min: float = 0.35
    scna_depmap_tpm_min: float = 2.5
    cancer_leak_depmap_tpm_min: float = 1.5
    grade_a_shapley_min_pct: float = 30.0


def _flag(value, name):
    """Parse flags read from TSVs without relying on the truth of strings or NaN."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"true", "false", "0", "1"}:
            return token in {"true", "1"}
    raise ValueError(f"Expected a boolean for {name}, got {value!r}")


def grade_signature_row(
    named_parent: str,
    strict_cell_type: bool,
    cross_lineage_dominated: bool,
    parent_shapley_pct: float,
    parent_R: float,
    top_lineage: str = "unknown",
    top_shapley_pct: float = float("nan"),
    depmap_med_log2tpm: float = float("nan"),
    cis_dna_cn_rho: float = float("nan"),
    valid_lineages: Iterable[str] = DEFAULT_LINEAGES,
    thresholds: EchoAuditThresholds = EchoAuditThresholds(),
    strict: bool = True,
) -> Tuple[str, str]:
    """Assign a single signature to its deterministic EchoAudit deployment grade.

    Never silently coerces missing/NaN metrics to 0.0 in strict mode: rows lacking
    required single-cell attribution or non-epithelial pure-cancer expression metrics
    return `UNASSESSED_MISSING_METRICS`.

    Grades:
      - EXEMPT_FUNCTIONAL_OR_NONTME
      - UNASSESSED_MISSING_METRICS
      - GRADE_D_SCNA_DOSAGE_ARTIFACT
      - GRADE_C_CANCER_AUTONOMOUS_LEAK
      - GRADE_C_CROSS_LINEAGE_DOMINATED
      - GRADE_B_CAUTION_CONDITIONED
      - GRADE_A_BULK_READY
    """
    valid_set = set(valid_lineages)
    if (not _flag(strict_cell_type, "strict_cell_type")) or (named_parent not in valid_set):
        return (
            "EXEMPT_FUNCTIONAL_OR_NONTME",
            "Multi-compartment functional/ecosystem or non-TME tissue module (audited descriptively)",
        )

    dominated = _flag(cross_lineage_dominated, "cross_lineage_dominated")
    is_non_epi = named_parent != "epithelial"
    if not (np.isfinite(parent_shapley_pct) and np.isfinite(parent_R)):
        return (
            "UNASSESSED_MISSING_METRICS",
            "Missing required single-cell attribution metrics (parent_shapley_pct or parent_R is NaN)",
        )
    if strict and is_non_epi and (not np.isfinite(depmap_med_log2tpm)):
        return (
            "UNASSESSED_MISSING_METRICS",
            "Missing required pure-cancer expression metric (depmap_med_log2tpm is NaN)",
        )

    shap = float(parent_shapley_pct)
    par_R = float(parent_R)
    top_sh = float(top_shapley_pct) if np.isfinite(top_shapley_pct) else float("nan")
    dm_valid = bool(np.isfinite(depmap_med_log2tpm))
    cn_valid = bool(np.isfinite(cis_dna_cn_rho))
    dm_tpm = float(depmap_med_log2tpm) if dm_valid else float("nan")
    cn_rho = float(cis_dna_cn_rho) if cn_valid else float("nan")

    if is_non_epi and cn_valid and dm_valid and cn_rho >= thresholds.scna_cis_rho_min and dm_tpm >= thresholds.scna_depmap_tpm_min:
        return (
            "GRADE_D_SCNA_DOSAGE_ARTIFACT",
            f"Copy-number-associated cis rho={cn_rho:.2f} & DepMap={dm_tpm:.2f} log2(TPM+1)",
        )
    if dominated and is_non_epi and dm_valid and dm_tpm >= thresholds.cancer_leak_depmap_tpm_min:
        top_str = f"{top_sh:.1f}%" if np.isfinite(top_sh) else "NA"
        return (
            "GRADE_C_CANCER_AUTONOMOUS_LEAK",
            f"Non-parent dominated by {top_lineage} ({top_str}) + DepMap={dm_tpm:.2f} log2(TPM+1)",
        )
    if dominated:
        top_str = f"{top_sh:.1f}%" if np.isfinite(top_sh) else "NA"
        return (
            "GRADE_C_CROSS_LINEAGE_DOMINATED",
            f"Non-parent dominated by {top_lineage} ({top_str} vs parent {shap:.1f}%, R={par_R:.1f}x)",
        )
    if (is_non_epi and dm_valid and dm_tpm >= thresholds.cancer_leak_depmap_tpm_min) or (shap < thresholds.grade_a_shapley_min_pct):
        dm_str = f"{dm_tpm:.2f}" if dm_valid else "NA"
        return (
            "GRADE_B_CAUTION_CONDITIONED",
            f"Parent leads ({shap:.1f}%) with moderate background (DepMap={dm_str} or Shapley<{thresholds.grade_a_shapley_min_pct:.0f}%)",
        )
    dm_str = f"{dm_tpm:.2f}" if dm_valid else "NA"
    return (
        "GRADE_A_BULK_READY",
        f"Parent-dominated (Shapley={shap:.1f}%, R={par_R:.1f}x, DepMap={dm_str} log2(TPM+1))",
    )


def grade_signature_table(
    df: pd.DataFrame,
    thresholds: EchoAuditThresholds = EchoAuditThresholds(),
    strict: bool = True,
) -> pd.DataFrame:
    """Apply four-axis EchoAudit grading to a metrics DataFrame.

    Required columns: `named_parent`, `strict_cell_type`, `cross_lineage_dominated`
    (also accepts `cross_lineage_dominated_in_46t` or legacy `hijacked_in_46t`/`hijacked_in_sc`),
    `med_parent_shap_pct`, `med_parent_R`. Optional: `med_parent_f`, `top_med_lineage`,
    `top_med_shap_pct`, `DepMap_899_med_log2TPM`, `DepMap_med_cis_DNA_CN_rho`.
    """
    out = df.copy()
    dom_col = next(
        (
            c
            for c in (
                "cross_lineage_dominated",
                "cross_lineage_dominated_in_46t",
                "hijacked_in_46t",
                "hijacked_in_sc",
            )
            if c in out.columns
        ),
        None,
    )
    if dom_col is None:
        raise ValueError(
            "Input table must contain a cross-lineage dominance boolean column "
            "('cross_lineage_dominated' or 'cross_lineage_dominated_in_46t')."
        )

    if "med_parent_f" in out.columns:
        out["R_star_50pct"] = [mass_action_threshold(float(f)) for f in out["med_parent_f"]]
        out["molecular_majority_margin_log2"] = [
            mass_action_margin_log2(float(f), float(r))
            for f, r in zip(out["med_parent_f"], out["med_parent_R"])
        ]

    grades: List[str] = []
    reasons: List[str] = []
    for _, row in out.iterrows():
        g, rsn = grade_signature_row(
            named_parent=str(row["named_parent"]),
            strict_cell_type=row["strict_cell_type"],
            cross_lineage_dominated=row[dom_col],
            parent_shapley_pct=float(row.get("med_parent_shap_pct", np.nan)),
            parent_R=float(row.get("med_parent_R", np.nan)),
            top_lineage=str(row.get("top_med_lineage", "unknown")),
            top_shapley_pct=float(row.get("top_med_shap_pct", np.nan)),
            depmap_med_log2tpm=float(row.get("DepMap_899_med_log2TPM", np.nan)),
            cis_dna_cn_rho=float(row.get("DepMap_med_cis_DNA_CN_rho", np.nan)),
            thresholds=thresholds,
            strict=strict,
        )
        grades.append(g)
        reasons.append(rsn)

    out["EchoAudit_Grade"] = grades
    out["EchoAudit_Reason"] = reasons
    return out


def cytoband_enrichment_screen(
    genes: Iterable[str],
    gene_to_band: Dict[str, str],
    min_overlap: int = 3,
) -> pd.DataFrame:
    """One-sided Fisher exact test screening a signature for focal cytoband enrichment."""
    bg_genes = set(gene_to_band.keys())
    sig_genes = set(str(g) for g in genes) & bg_genes
    n_bg = len(bg_genes)
    n_sig = len(sig_genes)
    if n_sig == 0 or n_bg == 0:
        return pd.DataFrame(columns=["cytoband", "k_overlap", "n_sig", "n_band", "fold_enrichment", "fisher_p", "genes"])

    band_to_bg: Dict[str, int] = {}
    for b in gene_to_band.values():
        band_to_bg[b] = band_to_bg.get(b, 0) + 1

    band_to_sig: Dict[str, List[str]] = {}
    for g in sorted(sig_genes):
        b = gene_to_band[g]
        band_to_sig.setdefault(b, []).append(g)

    rows = []
    for band, hit_genes in band_to_sig.items():
        k = len(hit_genes)
        if k < min_overlap:
            continue
        m = band_to_bg[band]
        table = [[k, n_sig - k], [m - k, n_bg - m - (n_sig - k)]]
        _, pval = fisher_exact(table, alternative="greater")
        fe = (k / n_sig) / (m / n_bg)
        rows.append(
            dict(
                cytoband=band,
                k_overlap=k,
                n_sig=n_sig,
                n_band=m,
                fold_enrichment=round(float(fe), 2),
                fisher_p=float(pval),
                genes=",".join(hit_genes),
            )
        )
    if not rows:
        return pd.DataFrame(columns=["cytoband", "k_overlap", "n_sig", "n_band", "fold_enrichment", "fisher_p", "genes"])
    return pd.DataFrame(rows).sort_values("fisher_p").reset_index(drop=True)
