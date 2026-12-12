"""I/O utilities for loading signature catalogs (TSV/GMT) and gene specificity references."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


def load_signatures_tsv(
    path: str | Path,
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Load a long-format TSV with columns `sig_id`, `gene`, and `named_parent`."""
    df = pd.read_table(path, dtype=str, keep_default_na=False)
    req = {"sig_id", "gene", "named_parent"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Signatures TSV missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("No signature entries")
    for col in sorted(req):
        df[col] = df[col].str.strip()
        if df[col].isna().any() or df[col].eq("").any():
            raise ValueError(f"Missing signature field: {col}")
    sig_genes: Dict[str, List[str]] = {}
    sig_parents: Dict[str, str] = {}
    for sid, grp in df.groupby("sig_id", sort=False):
        if grp["named_parent"].nunique() != 1:
            raise ValueError(f"Conflicting parents for signature {sid}")
        sig_genes[str(sid)] = grp["gene"].unique().tolist()
        sig_parents[str(sid)] = str(grp["named_parent"].iloc[0])
    return sig_genes, sig_parents


def load_reference_table(path: str | Path) -> pd.DataFrame:
    """Load a gene reference indexed by the gene column, or by the first column."""
    df = pd.read_table(path)
    key = "gene" if "gene" in df.columns else df.columns[0]
    genes = df[key].astype("string").str.strip()
    if df.empty or genes.isna().any() or genes.eq("").any():
        raise ValueError("Missing gene in reference table")
    if genes.duplicated().any():
        raise ValueError("Duplicate gene in reference table")
    df[key] = genes.astype(str)
    return df.set_index(key)
