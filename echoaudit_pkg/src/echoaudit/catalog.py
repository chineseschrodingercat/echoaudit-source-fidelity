"""Searchable bundled catalog of 522 audited TME cell-state and ecosystem signatures."""
from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Optional

import pandas as pd


_GRADE_SHORTCUTS = {
    "A": ("GRADE_A_BULK_READY",),
    "B": ("GRADE_B_CAUTION_CONDITIONED",),
    "C": ("GRADE_C_CROSS_LINEAGE_DOMINATED", "GRADE_C_CANCER_AUTONOMOUS_LEAK"),
    "D": ("GRADE_D_SCNA_DOSAGE_ARTIFACT",),
    "EXEMPT": ("EXEMPT_FUNCTIONAL_OR_NONTME",),
}

DEFAULT_DISPLAY_COLS = [
    "sig_id",
    "library",
    "named_parent",
    "strict_cell_type",
    "n_genes",
    "med_parent_shap_pct",
    "med_parent_R",
    "DepMap_899_med_log2TPM",
    "DepMap_med_cis_DNA_CN_rho",
    "EchoAudit_Grade",
    "EchoAudit_Reason",
]


def _catalog_path() -> Path:
    ref = resources.files("echoaudit").joinpath("data/echoaudit_catalog_522.tsv.gz")
    return Path(str(ref))


def load_catalog() -> pd.DataFrame:
    """Load the full 522-signature EchoAudit graded reference catalog."""
    return pd.read_table(_catalog_path(), compression="gzip")


def lookup_signature(
    query: Optional[str] = None,
    *,
    library: Optional[str] = None,
    parent: Optional[str] = None,
    grade: Optional[str] = None,
    exact: bool = False,
) -> pd.DataFrame:
    """Search the bundled 522-signature EchoAudit catalog by name, library, parent lineage, or grade.

    Parameters
    ----------
    query : str, optional
        Case-insensitive substring (or exact match when ``exact=True``) matched against ``sig_id``.
    library : str, optional
        Case-insensitive substring matched against ``library``.
    parent : str, optional
        Case-insensitive exact match against ``named_parent`` (e.g., ``T_NK``, ``myeloid``, ``stroma``, ``B``, ``Neutrophil``, ``epithelial``).
    grade : str, optional
        Grade letter (``A``, ``B``, ``C``, ``D``, ``EXEMPT``) or full EchoAudit grade label.
    exact : bool, default False
        Require exact case-insensitive match for ``query``.
    """
    df = load_catalog()
    mask = pd.Series(True, index=df.index)

    if query is not None and str(query).strip():
        q = str(query).strip()
        if exact:
            mask &= df["sig_id"].astype(str).str.lower().eq(q.lower())
        else:
            mask &= df["sig_id"].astype(str).str.contains(q, case=False, regex=False, na=False)

    if library is not None and str(library).strip():
        mask &= df["library"].astype(str).str.contains(str(library).strip(), case=False, regex=False, na=False)

    if parent is not None and str(parent).strip():
        mask &= df["named_parent"].astype(str).str.lower().eq(str(parent).strip().lower())

    if grade is not None and str(grade).strip():
        g_norm = str(grade).strip().upper()
        if g_norm in _GRADE_SHORTCUTS:
            mask &= df["EchoAudit_Grade"].astype(str).isin(_GRADE_SHORTCUTS[g_norm])
        else:
            mask &= df["EchoAudit_Grade"].astype(str).str.upper().str.contains(g_norm, regex=False, na=False)

    return df.loc[mask].reset_index(drop=True)


def catalog_summary() -> pd.DataFrame:
    """Summarize Grade A-D counts and bulk failure rates per library across strict cell-type signatures."""
    df = load_catalog()
    strict = df[df["strict_cell_type"].astype(bool)].copy()
    fail_grades = {
        "GRADE_C_CROSS_LINEAGE_DOMINATED",
        "GRADE_C_CANCER_AUTONOMOUS_LEAK",
        "GRADE_D_SCNA_DOSAGE_ARTIFACT",
    }
    rows = []
    for lib, grp in strict.groupby("library", sort=True):
        n = len(grp)
        n_a = int((grp["EchoAudit_Grade"] == "GRADE_A_BULK_READY").sum())
        n_b = int((grp["EchoAudit_Grade"] == "GRADE_B_CAUTION_CONDITIONED").sum())
        n_fail = int(grp["EchoAudit_Grade"].isin(fail_grades).sum())
        rows.append(
            {
                "library": lib,
                "n_strict": n,
                "grade_A": n_a,
                "grade_B": n_b,
                "grade_CD_fail": n_fail,
                "fail_pct": round(100.0 * n_fail / max(n, 1), 1),
                "med_parent_shap_pct": round(float(grp["med_parent_shap_pct"].median()), 1),
            }
        )
    return pd.DataFrame(rows).sort_values(["fail_pct", "library"], ascending=[False, True]).reset_index(drop=True)
