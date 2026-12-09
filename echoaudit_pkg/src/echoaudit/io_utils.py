"""I/O utilities for loading signature catalogs (TSV/GMT) and gene specificity references."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


def load_signatures_tsv(path: str | Path) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Load a long-format TSV with columns `sig_id`, `gene`, and `named_parent`."""
    df = pd.read_table(path)
    req = {"sig_id", "gene", "named_parent"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Signatures TSV missing required columns: {sorted(missing)}")
    sig_genes: Dict[str, List[str]] = {}
    sig_parents: Dict[str, str] = {}
    for sid, grp in df.groupby("sig_id", sort=False):
        sig_genes[str(sid)] = grp["gene"].astype(str).dropna().unique().tolist()
        sig_parents[str(sid)] = str(grp["named_parent"].iloc[0])
    return sig_genes, sig_parents


def load_reference_table(path: str | Path) -> pd.DataFrame:
    """Load a EchoPurge multi-axis gene reference table (plain or gzipped TSV, indexed by `gene`)."""
    df = pd.read_table(path)
    if "gene" in df.columns:
        df = df.drop_duplicates("gene").set_index("gene")
    else:
        df = df.set_index(df.columns[0])
    return df
