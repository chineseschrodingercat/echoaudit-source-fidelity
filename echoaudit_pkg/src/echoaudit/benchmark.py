"""Three tests of what a gene signature can establish, run on physical RNA mixtures with known inputs.

The reference samples are the 96 RNA mixtures and 22 purified populations of the DREAM tumor
deconvolution challenge (GEO GSE199324; White et al., Nat. Commun. 15, 7362, 2024). Neutrophil,
mast-cell and plasma-cell RNA is absent from every mixture.

presence    Does the score separate mixtures that contain the parent lineage from purified
            populations that do not, at a cutoff set in those populations?
abundance   Does the score follow the known RNA share of the parent lineage?
sublineage  With the share of the parent held fixed, does the score follow a named sublineage?

Scores, cutoffs and correlations are computed as in the accompanying Analysis, so a published
signature scored here returns the values in its source tables.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata

TPM_FILE = "GSE199324_symbol_tpm.csv.gz"
SHARES_FILE = "dream_props_S7_S8_13ct.tsv"
REFERENCE_FILE = "dream_published_reference.tsv.gz"

POPULATIONS = ["breast", "CRC", "Fibroblasts", "Endothelial_cells", "Dendritic_cells", "Monocytes", "Macrophages", "NK_cells",
               "Tregs", "Naive_CD4_T_cells", "Memory_CD4_T_cells", "Memory_CD8_T_cells", "Naive_B_cells"]
GROUPS = {
    "epithelial": ["breast", "CRC"],
    "CD4": ["Naive_CD4_T_cells", "Memory_CD4_T_cells", "Tregs"],
    "T_NK": ["Naive_CD4_T_cells", "Memory_CD4_T_cells", "Tregs", "Memory_CD8_T_cells", "NK_cells"],
    "myeloid": ["Macrophages", "Monocytes", "Dendritic_cells"],
    "stroma": ["Fibroblasts", "Endothelial_cells"],
    "B": ["Naive_B_cells"],
}
PARENTS = ("T_NK", "myeloid", "stroma", "B")
ABSENT_LINEAGES = ("Neutrophil", "Mast", "Plasma")
# sublineage: (populations, group whose share is held fixed, parent lineage)
SUBLINEAGES = {
    "CD8_T": (["Memory_CD8_T_cells"], "T_NK", "T_NK"),
    "CD4_T": (GROUPS["CD4"], "T_NK", "T_NK"),
    "NK": (["NK_cells"], "T_NK", "T_NK"),
    "Treg": (["Tregs"], "CD4", "T_NK"),
    "Memory_CD4": (["Memory_CD4_T_cells"], "CD4", "T_NK"),
    "Naive_CD4": (["Naive_CD4_T_cells"], "CD4", "T_NK"),
    "Macrophage": (["Macrophages"], "myeloid", "myeloid"),
    "Monocyte": (["Monocytes"], "myeloid", "myeloid"),
    "DC": (["Dendritic_cells"], "myeloid", "myeloid"),
    "Fibroblast": (["Fibroblasts"], "stroma", "stroma"),
    "Endothelial": (["Endothelial_cells"], "stroma", "stroma"),
}
# Ten markers per parent lineage ranked in the frozen tumor reference; comparator for abundance.
ABUNDANCE_MARKERS = {
    "T_NK": ["CD8A", "CD3E", "CD8B", "GZMH", "CD3D", "CD3G", "GZMK", "KLRC2", "TRAT1", "CD2"],
    "myeloid": ["FLT3", "C1QB", "RNASE2", "C1QC", "VSTM1", "MARCO", "LGALS2", "PPBP", "FOLR2", "ACOD1"],
    "stroma": ["COL3A1", "POSTN", "LUM", "CCL11", "CCL21", "COL1A2", "ASPN", "CLDN5", "SFRP2", "FNDC1"],
    "B": ["MS4A1", "IGLL5", "CD79A", "VPREB3", "CR2", "TNFRSF13B", "FCRL5", "PAX5", "AICDA", "JCHAIN"],
}
# Ten markers per lineage used for sample-level detection; comparator for presence.
DETECTION_MARKERS = {
    "T_NK": ["CD3D", "CD3E", "CD2", "TRAC", "CD3G", "IL7R", "NKG7", "GNLY", "CD8A", "GZMA"],
    "myeloid": ["CD68", "CD14", "CSF1R", "LYZ", "C1QA", "C1QB", "TYROBP", "FCER1G", "AIF1", "MS4A6A"],
    "B": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "BLK", "CD22", "FCRL5", "PAX5", "IGKC"],
    "stroma": ["COL1A1", "COL1A2", "DCN", "LUM", "FAP", "PDGFRB", "PECAM1", "VWF", "CLDN5", "CDH5"],
    "Neutrophil": ["FCGR3B", "CXCR2", "CXCR1", "PROK2", "CMTM2", "ADGRG3", "MGAM", "GLT1D1", "TNFRSF10C", "CEACAM3"],
}
# Six markers per sublineage; comparator for sublineage composition.
SUBLINEAGE_MARKERS = {
    "CD8_T": ["CD8A", "CD8B", "CD3D", "CD3E", "CD3G", "CD2"],
    "CD4_T": ["CD4", "CD3D", "CD3E", "IL7R", "CD2", "TRAC"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1", "PRF1"],
    "Treg": ["FOXP3", "IL2RA", "CTLA4", "TIGIT", "IKZF2", "TNFRSF4"],
    "Macrophage": ["CD68", "C1QA", "C1QB", "C1QC", "CSF1R", "CD163"],
    "DC": ["CD1C", "FCER1A", "CLEC9A", "HLA-DRA", "CD74", "ITGAX"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA", "FAP"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5", "CDH5", "KDR", "ENG"],
}
# Purified populations whose names contain these strings are not used as blanks for the lineage.
_NOT_BLANK = {"T_NK": ("CD4", "CD8", "Treg", "NK"), "myeloid": ("Mono", "Macro", "Dendritic", "Neutro"), "B": ("B_cells",),
              "Neutrophil": ("Neutro",), "Mast": (), "Plasma": ()}
_BINS = [(0.0001, 0.02, "0-2%"), (0.02, 0.05, "2-5%"), (0.05, 0.10, "5-10%"), (0.10, 0.20, "10-20%"), (0.20, 1.0, ">=20%")]


@dataclass
class DreamData:
    """log2(TPM + 1) for all libraries, known RNA shares of the mixtures and the names of the purified libraries."""

    expr: pd.DataFrame
    shares: pd.DataFrame
    purified: List[str]

    @property
    def mixtures(self) -> List[str]:
        return list(self.shares.index)

    def cohorts(self) -> Dict[str, List[str]]:
        mix = sorted(self.mixtures)
        out = {"all_96": mix, "tumor_like_60": [s for s in mix if s.startswith("BM")], "random_36": [s for s in mix if s.startswith("RM")]}
        if "Cohort" in self.shares.columns:
            for label in ("A", "B"):
                out["panel_" + label] = self.shares.index[self.shares["Cohort"] == label].tolist()
        return {k: v for k, v in out.items() if len(v) >= 8}


def load_dream(dream_dir) -> DreamData:
    """Read the two files written by scripts/download/download_dream_gse199324.py."""
    d = Path(dream_dir)
    missing = [f for f in (TPM_FILE, SHARES_FILE) if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"{d} lacks {', '.join(missing)}. Run scripts/download/download_dream_gse199324.py first.")
    tpm = pd.read_csv(d / TPM_FILE, index_col=0)
    shares = pd.read_table(d / SHARES_FILE, index_col=0)
    absent = [p for p in POPULATIONS if p not in shares.columns]
    if absent:
        raise ValueError(f"{SHARES_FILE} lacks the columns {absent}")
    unknown = [s for s in shares.index if s not in tpm.columns]
    if unknown:
        raise ValueError(f"{len(unknown)} mixtures have shares but no expression profile, e.g. {unknown[:3]}")
    shares = shares.copy()
    for name, cols in GROUPS.items():
        shares[name] = shares[cols].sum(axis=1)
    for name in ABSENT_LINEAGES:
        shares[name] = 0.0
    purified = [c for c in tpm.columns if c not in shares.index]
    return DreamData(expr=np.log2(tpm.astype(float) + 1.0), shares=shares, purified=purified)


def _clean(genes: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for g in genes:
        g = str(g).strip()
        if g and g not in seen:
            seen.add(g)
            out.append(g)
    return out


def signature_score(data: DreamData, genes: Iterable[str], samples: List[str]) -> np.ndarray:
    """Mean of gene-wise z-scores of log2(TPM + 1), standardized within the given samples."""
    present = [g for g in _clean(genes) if g in data.expr.index]
    if len(present) < 2:
        return np.full(len(samples), np.nan)
    ex = data.expr.loc[present, samples]
    sd = ex.std(axis=1).replace(0, 1.0)
    return ex.sub(ex.mean(axis=1), axis=0).div(sd, axis=0).mean(axis=0).to_numpy(float)


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 6 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rankdata(x[m]), rankdata(y[m]))[0, 1])


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after removing the rank of z from the ranks of both."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 8:
        return float("nan")
    rx, ry, rz = (rankdata(v[m]).astype(float) for v in (x, y, z))
    rx -= rx.mean(); ry -= ry.mean(); rz -= rz.mean()
    if rx @ rx < 1e-12 or ry @ ry < 1e-12:
        return float("nan")
    sz = rz @ rz
    if sz >= 1e-12:
        rx = rx - (rx @ rz) / sz * rz
        ry = ry - (ry @ rz) / sz * rz
    den = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / den) if den >= 1e-12 else float("nan")


def auroc(positive, negative) -> float:
    positive, negative = np.asarray(positive, float), np.asarray(negative, float)
    if not len(positive) or not len(negative):
        return float("nan")
    ranks = rankdata(np.concatenate([positive, negative]))
    return float((ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def _blanks(data: DreamData, lineage: str) -> List[str]:
    if lineage == "stroma":
        return [c for c in data.purified if c not in ("Fibroblasts", "Endothelial_cells")]
    return [c for c in data.purified if not any(k in c for k in _NOT_BLANK[lineage])]


def presence_test(data: DreamData, genes: Iterable[str], parent: str) -> pd.DataFrame:
    """Cutoff at the 95th percentile of purified populations without the lineage, then calls in the mixtures.

    Rows give, for mixtures without the lineage and for each range of its true RNA share, the share of
    mixtures above the cutoff and the area under the ROC curve against the purified blanks.
    """
    if parent not in _NOT_BLANK and parent != "stroma":
        raise ValueError(f"presence is defined for {sorted(list(_NOT_BLANK) + ['stroma'])}, not {parent!r}")
    present = [g for g in _clean(genes) if g in data.expr.index]
    if len(present) < 2:
        raise ValueError("fewer than two of the genes are measured in the reference samples")
    stat = data.expr.loc[present].mean(axis=0)
    blanks = _blanks(data, parent)
    null = stat[blanks].to_numpy(float)
    cutoff = float(np.quantile(null, 0.95))
    mix = stat[data.mixtures].to_numpy(float)
    # shares are rounded so that mixtures designed at a bin edge (for example exactly 10%) are assigned by design, not by rounding error
    true = np.round(data.shares.loc[data.mixtures, parent].to_numpy(float), 9)
    rows = []

    def add(label, mask, with_auroc):
        if mask.sum() == 0:
            return
        rows.append(dict(true_share=label, n_blanks=len(null), n_mixtures=int(mask.sum()), cutoff=cutoff,
                         median_score=float(np.median(mix[mask])), share_above_cutoff=float(np.mean(mix[mask] > cutoff)),
                         auroc_vs_blanks=auroc(mix[mask], null) if with_auroc else float("nan")))

    add("absent", true <= 0, False)
    for lo, hi, label in _BINS:
        mask = (true >= lo) & (true < hi)
        if mask.sum() >= 3:
            add(label, mask, True)
    return pd.DataFrame(rows)


def abundance_test(data: DreamData, genes: Iterable[str], parent: str) -> pd.DataFrame:
    """Spearman correlation between the score and the known RNA share of the parent lineage."""
    if parent not in PARENTS:
        raise ValueError(f"abundance needs a parent with RNA in the mixtures: {PARENTS}")
    rows = []
    for cohort, samples in data.cohorts().items():
        y = data.shares.loc[samples, parent].to_numpy(float)
        rows.append(dict(cohort=cohort, n_mixtures=len(samples), rho_signature=spearman(signature_score(data, genes, samples), y),
                         rho_parent_markers=spearman(signature_score(data, ABUNDANCE_MARKERS[parent], samples), y)))
    return pd.DataFrame(rows)


def sublineage_test(data: DreamData, genes: Iterable[str], parent: str, sublineage: Optional[str] = None) -> pd.DataFrame:
    """Partial Spearman correlation between the score and a sublineage's share of its group, group share held fixed."""
    names = [sublineage] if sublineage else [k for k, v in SUBLINEAGES.items() if v[2] == parent]
    for name in names:
        if name not in SUBLINEAGES:
            raise ValueError(f"unknown sublineage {name!r}; choose from {sorted(SUBLINEAGES)}")
    rows = []
    for cohort, samples in data.cohorts().items():
        s_sig = signature_score(data, genes, samples)
        for name in names:
            pops, fixed, lineage = SUBLINEAGES[name]
            z = data.shares.loc[samples, fixed].to_numpy(float)
            ratio = data.shares.loc[samples, pops].sum(axis=1).to_numpy(float) / np.maximum(z, 1e-9)
            row = dict(cohort=cohort, sublineage=name, held_fixed=fixed, n_mixtures=len(samples), partial_rho_signature=partial_spearman(s_sig, ratio, z),
                       partial_rho_parent_markers=partial_spearman(signature_score(data, ABUNDANCE_MARKERS[lineage], samples), ratio, z),
                       partial_rho_sublineage_markers=float("nan"))
            if name in SUBLINEAGE_MARKERS:
                row["partial_rho_sublineage_markers"] = partial_spearman(signature_score(data, SUBLINEAGE_MARKERS[name], samples), ratio, z)
            rows.append(row)
    return pd.DataFrame(rows)


def published_reference() -> pd.DataFrame:
    """Values of the published signatures in all 96 mixtures (unweighted scores), for context."""
    with resources.as_file(resources.files("echoaudit") / "data" / REFERENCE_FILE) as path:
        return pd.read_table(path)


def _percentile(value: float, task: str, key: str) -> tuple:
    try:
        ref = published_reference()
    except (FileNotFoundError, ModuleNotFoundError):
        return float("nan"), float("nan"), 0
    vals = ref.loc[(ref["task"] == task) & (ref["key"] == key), "value"].dropna().to_numpy(float)
    if not len(vals) or not np.isfinite(value):
        return float("nan"), float("nan"), int(len(vals))
    return float(np.mean(vals < value) * 100.0), float(np.median(vals)), int(len(vals))


@dataclass
class ThreeTestReport:
    parent: str
    n_genes: int
    n_measured: int
    presence: pd.DataFrame
    presence_markers: pd.DataFrame
    abundance: pd.DataFrame
    sublineage: pd.DataFrame
    notes: List[str] = field(default_factory=list)

    def summary(self) -> List[str]:
        lines = [f"{self.n_measured} of {self.n_genes} genes measured; parent lineage {self.parent}"]
        if len(self.presence):
            absent = self.presence[self.presence.true_share == "absent"]
            if len(absent):
                r = absent.iloc[0]
                lines.append(f"presence: above the cutoff in {r.share_above_cutoff * r.n_mixtures:.0f} of {r.n_mixtures:.0f} mixtures without the lineage")
            for r in self.presence[self.presence.true_share != "absent"].itertuples():
                ref = self.presence_markers[self.presence_markers.true_share == r.true_share] if len(self.presence_markers) else []
                extra = f"; detection markers {ref.iloc[0].share_above_cutoff:.0%}" if len(ref) else ""
                lines.append(f"presence: {r.share_above_cutoff:.0%} of {r.n_mixtures} mixtures with {r.true_share} parent RNA above the cutoff{extra}")
        if len(self.abundance):
            r = self.abundance[self.abundance.cohort == "all_96"].iloc[0]
            pct, med, n = _percentile(r.rho_signature, "abundance", self.parent)
            context = f"; published sets: median {med:.2f}, this set above {pct:.0f}% of {n}" if n else ""
            lines.append(f"abundance: rho {r.rho_signature:.2f} in all 96 mixtures (ten parent markers {r.rho_parent_markers:.2f}{context})")
        for r in self.sublineage[self.sublineage.cohort == "all_96"].itertuples() if len(self.sublineage) else []:
            pct, med, n = _percentile(r.partial_rho_signature, "sublineage", r.sublineage)
            marker = "" if not np.isfinite(r.partial_rho_sublineage_markers) else f"six sublineage markers {r.partial_rho_sublineage_markers:.2f}; "
            context = f"; published sets: median {med:.2f}, this set above {pct:.0f}% of {n}" if n else ""
            lines.append(f"sublineage {r.sublineage}: partial rho {r.partial_rho_signature:.2f} with {r.held_fixed} share fixed "
                         f"({marker}ten parent markers {r.partial_rho_parent_markers:.2f}{context})")
        return lines + self.notes

    def to_frame(self) -> pd.DataFrame:
        parts = []
        for task, df in (("presence", self.presence), ("presence_detection_markers", self.presence_markers), ("abundance", self.abundance),
                         ("sublineage", self.sublineage)):
            if len(df):
                parts.append(df.assign(task=task))
        if not parts:
            return pd.DataFrame(columns=["task"])
        out = pd.concat(parts, ignore_index=True, sort=False)
        return out[["task"] + [c for c in out.columns if c != "task"]]


def run_three_tests(genes: Iterable[str], parent: str, dream_dir=None, sublineage: Optional[str] = None,
                    data: Optional[DreamData] = None) -> ThreeTestReport:
    """Run the presence, abundance and sublineage tests for one gene set."""
    genes = _clean(genes)
    if parent not in PARENTS + ABSENT_LINEAGES:
        raise ValueError(f"parent must be one of {PARENTS + ABSENT_LINEAGES}, not {parent!r}")
    if sublineage is not None and sublineage not in SUBLINEAGES:
        raise ValueError(f"unknown sublineage {sublineage!r}; choose from {sorted(SUBLINEAGES)}")
    if data is None:
        if dream_dir is None:
            raise ValueError("give dream_dir or data")
        data = load_dream(dream_dir)
    measured = [g for g in genes if g in data.expr.index]
    if len(measured) < 2:
        raise ValueError("fewer than two of the genes are measured in the reference samples")
    notes = []
    presence = presence_test(data, genes, parent)
    markers = pd.DataFrame()
    if parent in DETECTION_MARKERS and sum(g in data.expr.index for g in DETECTION_MARKERS[parent]) >= 2:
        markers = presence_test(data, DETECTION_MARKERS[parent], parent)
    if parent in ABSENT_LINEAGES:
        abundance, sub = pd.DataFrame(), pd.DataFrame()
        notes.append(f"abundance and sublineage: not tested, because no {parent} RNA entered any mixture")
    else:
        abundance = abundance_test(data, genes, parent)
        sub = sublineage_test(data, genes, parent, sublineage)
    return ThreeTestReport(parent=parent, n_genes=len(genes), n_measured=len(measured), presence=presence, presence_markers=markers,
                           abundance=abundance, sublineage=sub, notes=notes)
