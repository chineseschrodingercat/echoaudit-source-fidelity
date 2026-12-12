"""Curate cortex signatures and preserve marker provenance.

Resolve duplicate suffixes only for unmatched identifiers whose base
symbol is present in the reference."""

from __future__ import annotations

import re
import sys
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

D = ROOT / "temp" / "data" / "brain_dlpfc"
RAW = D / "signatures_raw"
OUT_CAT = D / "brain_signatures_curated.tsv"

VALID_7 = {"Excit", "Inhib", "Oligo", "Astro", "OPC", "Micro", "EndoMural"}


def _load_dlpfc_symbols() -> set[str]:
    npz_path = D / "dlpfc_snrna_pseudobulk_exact.npz"
    if not npz_path.exists():
        return set()
    npz = np.load(npz_path, allow_pickle=True)
    return {str(s) for s in npz["symbols"] if s and str(s) != "nan"}


def clean_genes(genes, strip_r_dup_suffix: bool = False, valid_symbols: set[str] | None = None):
    out = []
    seen = set()
    for g in genes:
        if pd.isna(g):
            continue
        s = str(g).strip()
        if not s or s.upper() in ("NA", "NAN", "NONE"):
            continue
        # Fix Seurat R make.unique() duplicate suffixes (e.g., GRM3.8 -> GRM3) strictly when
        # the raw token is absent from the target gene universe and the base symbol is valid.
        if (
            strip_r_dup_suffix
            and valid_symbols
            and (s not in valid_symbols)
            and re.search(r"\.\d+$", s)
        ):
            base = re.sub(r"\.\d+$", "", s)
            if base in valid_symbols:
                s = base
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def main():
    dlpfc_syms = _load_dlpfc_symbols()
    records = []

    def add_sig(
        sig_id,
        library,
        design_class,
        parent,
        citation,
        doi_or_pmid,
        genes,
        provenance,
        strip_r_dup=False,
    ):
        assert parent in VALID_7, f"Invalid parent: {parent}"
        gs = clean_genes(genes, strip_r_dup_suffix=strip_r_dup, valid_symbols=dlpfc_syms)
        if len(gs) < 5:
            return
        records.append(
            dict(
                sig_id=sig_id,
                library=library,
                design_class=design_class,
                named_parent=parent,
                n_genes=len(gs),
                citation=citation,
                doi_or_pmid=doi_or_pmid,
                provenance=provenance,
                genes=";".join(gs),
            )
        )

    # BRETIGEA / McKenzie et al. Sci. Rep. 2018 (default top-50 consensus human brain markers)
    br = pd.read_table(RAW / "bretigea_markers_human_brain.tsv")
    br_map = {"ast": "Astro", "end": "EndoMural", "mic": "Micro", "oli": "Oligo", "opc": "OPC"}
    for ck, par in br_map.items():
        sub = br[br["cell"] == ck]
        gs = sub["markers"].iloc[:50].tolist()
        add_sig(
            f"BRETIGEA2018::{par}_top50",
            "BRETIGEA (McKenzie 2018)",
            "CrossCellType_Panel",
            par,
            "McKenzie et al., Sci. Rep. 8, 8868 (2018)",
            "10.1038/s41598-018-27293-5",
            gs,
            f"BRETIGEA markers_df_human_brain cell='{ck}' top-50 official default",
        )

    # PanglaoDB / Franzen et al. Database 2019 (curated human brain markers)
    pg = pd.read_table(RAW / "PanglaoDB_markers.tsv.gz")
    pg_h = pg[pg["species"].astype(str).str.contains("Hs", na=False)]
    pg_map = [
        ("Astrocytes", "Astro"),
        ("Microglia", "Micro"),
        ("Oligodendrocytes", "Oligo"),
        ("Oligodendrocyte progenitor cells", "OPC"),
        ("Interneurons", "Inhib"),
        ("Pyramidal cells", "Excit"),
        ("Endothelial cells", "EndoMural"),
        ("Pericytes", "EndoMural"),
    ]
    for ct_name, par in pg_map:
        sub = pg_h[pg_h["cell type"] == ct_name]
        add_sig(
            f"PanglaoDB::{ct_name.replace(' ', '_')}",
            "PanglaoDB (Franzen 2019)",
            "CrossCellType_Panel",
            par,
            "Franzen et al., Database 2019, baz046 (2019)",
            "10.1093/database/baz046",
            sub["official gene symbol"].tolist(),
            f"PanglaoDB_markers_27_Mar_2020.tsv.gz Hs cell_type='{ct_name}'",
        )

    # MSigDB C8 Human Brain Single-Cell Atlases (Zhong 2018, Fan 2018, Descartes/Cao 2020)
    c8 = pd.read_table(D / "msigdb_c8_brain_raw.tsv.gz")
    c8_rules = [
        # Descartes / Cao Science 2020 (major cell types)
        (
            "DESCARTES_FETAL_CEREBRUM_ASTROCYTES",
            "Descartes (Cao 2020)",
            "CrossCellType_Panel",
            "Astro",
            "Cao et al., Science 370, eaba7721 (2020)",
            "PMID:33184181",
        ),
        (
            "DESCARTES_FETAL_CEREBRUM_EXCITATORY_NEURONS",
            "Descartes (Cao 2020)",
            "CrossCellType_Panel",
            "Excit",
            "Cao et al., Science 370, eaba7721 (2020)",
            "PMID:33184181",
        ),
        (
            "DESCARTES_FETAL_CEREBRUM_INHIBITORY_NEURONS",
            "Descartes (Cao 2020)",
            "CrossCellType_Panel",
            "Inhib",
            "Cao et al., Science 370, eaba7721 (2020)",
            "PMID:33184181",
        ),
        (
            "DESCARTES_FETAL_CEREBRUM_MICROGLIA",
            "Descartes (Cao 2020)",
            "CrossCellType_Panel",
            "Micro",
            "Cao et al., Science 370, eaba7721 (2020)",
            "PMID:33184181",
        ),
        (
            "DESCARTES_FETAL_CEREBRUM_OLIGODENDROCYTES",
            "Descartes (Cao 2020)",
            "CrossCellType_Panel",
            "Oligo",
            "Cao et al., Science 370, eaba7721 (2020)",
            "PMID:33184181",
        ),
        # Zhong Nature 2018 PFC major types
        (
            "ZHONG_PFC_MAJOR_TYPES_ASTROCYTES",
            "Zhong PFC (2018)",
            "CrossCellType_Panel",
            "Astro",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_MAJOR_TYPES_EXCITATORY_NEURON",
            "Zhong PFC (2018)",
            "CrossCellType_Panel",
            "Excit",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_MAJOR_TYPES_INTERNEURON",
            "Zhong PFC (2018)",
            "CrossCellType_Panel",
            "Inhib",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_MAJOR_TYPES_MICROGLIA",
            "Zhong PFC (2018)",
            "CrossCellType_Panel",
            "Micro",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_MAJOR_TYPES_OPC",
            "Zhong PFC (2018)",
            "CrossCellType_Panel",
            "OPC",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        # Zhong Nature 2018 PFC subclusters
        (
            "ZHONG_PFC_C1_ASTROCYTE",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Astro",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C2_ASCL1_POS_ASTROCYTE",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Astro",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C3_ASTROCYTE",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Astro",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C1_NEUROD1_POS_EXCITATORY_NEURON",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Excit",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C2_SOX5_BCL11B_POS_EXCITATORY_NEURON",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Excit",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C6_PLXNA4_POS_EXCITATORY_NEURON",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Excit",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C1_DLX5_POS_INTERNEURON",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C3_PROX1_CCK_POS_INTERNEURON",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C6_DLX5_GAD1_GAD2_POS_INTERNEURON",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C7_SST_LHX6_POS_PUTATIVE_MIGRATING_INTERNEURON",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C8_UNKNOWN_NEUROD2_POS_INTERNEURON",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C1_MICROGLIA",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Micro",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C3_MICROGLIA",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Micro",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C1_OPC",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "OPC",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C2_THY1_POS_OPC",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "OPC",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C3_HOPX_POS_OPC",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "OPC",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        (
            "ZHONG_PFC_C4_PTGDS_POS_OPC",
            "Zhong PFC Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "OPC",
            "Zhong et al., Nature 555, 524-528 (2018)",
            "PMID:29539641",
        ),
        # Fan Cell Res 2018 human cortex
        (
            "FAN_EMBRYONIC_CTX_BIG_GROUPS_BRAIN_ENDOTHELIAL",
            "Fan Cortex (2018)",
            "CrossCellType_Panel",
            "EndoMural",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_BIG_GROUPS_EXCITATORY_NEURON",
            "Fan Cortex (2018)",
            "CrossCellType_Panel",
            "Excit",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_BIG_GROUPS_INHIBITORY",
            "Fan Cortex (2018)",
            "CrossCellType_Panel",
            "Inhib",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_BIG_GROUPS_MICROGLIA",
            "Fan Cortex (2018)",
            "CrossCellType_Panel",
            "Micro",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_OLIG",
            "Fan Cortex (2018)",
            "CrossCellType_Panel",
            "Oligo",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_OPC",
            "Fan Cortex (2018)",
            "CrossCellType_Panel",
            "OPC",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_ASTROCYTE_1",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Astro",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_ASTROCYTE_2",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Astro",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_BRAIN_ENDOTHELIAL_1",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "EndoMural",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_BRAIN_ENDOTHELIAL_2",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "EndoMural",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_EX_1_EXCITATORY_NEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Excit",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_EX_2_EXCITATORY_NEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Excit",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_EX_4_EXCITATORY_NEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Excit",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_IN_1_INTERNEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_IN_2_INTERNEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_IN_3_INTERNEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_IN_4_INTERNEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_IN_5_INTERNEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_IN_6_INTERNEURON",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Inhib",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_MICROGLIA_1",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Micro",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_MICROGLIA_2",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Micro",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
        (
            "FAN_EMBRYONIC_CTX_MICROGLIA_3",
            "Fan Cortex Subclusters (2018)",
            "WithinLineage_StateAtlas",
            "Micro",
            "Fan et al., Cell Res. 28, 730-745 (2018)",
            "PMID:29867213",
        ),
    ]
    c8_map = c8.groupby("gs_name")["gene_symbol"].apply(list).to_dict()
    for gs_name, lib, dcls, par, cit, pmid in c8_rules:
        if gs_name in c8_map:
            add_sig(
                f"MSigDB_C8::{gs_name}",
                lib,
                dcls,
                par,
                cit,
                pmid,
                c8_map[gs_name],
                f"MSigDB C8 {gs_name}",
            )

    # Gerrits et al. Acta Neuropathol. 2021 (Table S2 broad clusters, Table S3 within-lineage subclusters, Table S7 AD1/AD2 DAM)
    wb = openpyxl.load_workbook(RAW / "Gerrits2021_MOESM2.xlsx", read_only=True, data_only=True)
    # Table S2: cols 0..6 = gene, p_val, avg_logFC, pct.1, pct.2, p_val_adj, cluster
    rows2 = list(wb["Table S2"].iter_rows(values_only=True))
    s2_recs = []
    for r in rows2[3:]:
        if r[0] and r[6]:
            try:
                fc = float(r[2])
                padj = float(r[5])
                if fc > 0 and padj < 0.05:
                    s2_recs.append((str(r[6]).strip(), str(r[0]).strip(), fc))
            except Exception:
                pass
    df_s2 = pd.DataFrame(s2_recs, columns=["cluster", "gene", "fc"])
    g21_s2_map = {
        "Microglia": "Micro",
        "Astrocytes": "Astro",
        "Oligodendrocytes": "Oligo",
        "Endothelial": "EndoMural",
        "Mural": "EndoMural",
        "Fibroblasts": "EndoMural",
    }
    for cl, par in g21_s2_map.items():
        sub = df_s2[df_s2["cluster"] == cl].sort_values("fc", ascending=False)
        gs = sub["gene"].iloc[:50].tolist()
        if len(gs) >= 10:
            add_sig(
                f"Gerrits2021_Broad::{cl}",
                "Gerrits Broad (2021)",
                "CrossCellType_Panel",
                par,
                "Gerrits et al., Acta Neuropathol. 141, 681-696 (2021)",
                "10.1007/s00401-021-02263-w",
                gs,
                f"Gerrits 2021 Table S2 cluster='{cl}' top-50 positive DEGs (padj<0.05; R duplicate suffixes resolved)",
                strip_r_dup=True,
            )

    # Table S3: within-lineage subclusters across parallel column blocks
    rows3 = list(wb["Table S3"].iter_rows(values_only=True))
    blk_hdr = [(i, str(v).strip()) for i, v in enumerate(rows3[3]) if v]
    blk_map = {
        "Microglia": "Micro",
        "Astrocytes": "Astro",
        "Endothelial cells": "EndoMural",
        "Fibroblasts": "EndoMural",
        "Mural cells": "EndoMural",
    }
    for col0, bname in blk_hdr:
        if bname not in blk_map:
            continue
        par = blk_map[bname]
        recs_b = []
        for r in rows3[5:]:
            if len(r) > col0 + 6 and r[col0] and r[col0 + 6] is not None:
                try:
                    fc = float(r[col0 + 2])
                    padj = float(r[col0 + 5])
                    if fc > 0 and padj < 0.05:
                        recs_b.append((str(r[col0 + 6]).strip(), str(r[col0]).strip(), fc))
                except Exception:
                    pass
        if not recs_b:
            continue
        dfb = pd.DataFrame(recs_b, columns=["sub", "gene", "fc"])
        for sub_id, grp in dfb.groupby("sub"):
            gs = grp.sort_values("fc", ascending=False)["gene"].iloc[:50].tolist()
            if len(gs) >= 10:
                add_sig(
                    f"Gerrits2021_Sub::{bname.replace(' ', '_')}_C{sub_id}",
                    "Gerrits Glial/Vasc States (2021)",
                    "WithinLineage_StateAtlas",
                    par,
                    "Gerrits et al., Acta Neuropathol. 141, 681-696 (2021)",
                    "10.1007/s00401-021-02263-w",
                    gs,
                    f"Gerrits 2021 Table S3 within-{bname} subcluster '{sub_id}' top-50 pos DEGs (padj<0.05; R duplicate suffixes resolved)",
                    strip_r_dup=True,
                )

    # Table S7: AD1 / AD2 (Subcluster 7) human disease-associated microglia vs homeostatic
    rows7 = list(wb["Table S7"].iter_rows(values_only=True))
    s7_hdr = [(i, str(v).strip()) for i, v in enumerate(rows7[2]) if v]
    for col0, lbl in s7_hdr:
        tag = lbl.replace(" ", "_").replace("/", "_")
        recs7 = []
        for r in rows7[4:]:
            if len(r) > col0 + 5 and r[col0]:
                try:
                    fc = float(r[col0 + 2])
                    padj = float(r[col0 + 5])
                    if fc > 0 and padj < 0.05:
                        recs7.append((str(r[col0]).strip(), fc))
                except Exception:
                    pass
        gs = [g for g, _ in sorted(recs7, key=lambda x: -x[1])[:50]]
        if len(gs) >= 10:
            add_sig(
                f"Gerrits2021_DAM::{tag}",
                "Gerrits Glial/Vasc States (2021)",
                "WithinLineage_StateAtlas",
                "Micro",
                "Gerrits et al., Acta Neuropathol. 141, 681-696 (2021)",
                "10.1007/s00401-021-02263-w",
                gs,
                f"Gerrits 2021 Table S7 '{lbl}' top-50 up DEGs (padj<0.05; R duplicate suffixes resolved)",
                strip_r_dup=True,
            )
    wb.close()

    # Green et al. Nature 2024 (437-brain human DLPFC snRNA-seq cell-state atlas, Table S2 DEGs)
    g24 = pd.read_excel(RAW / "Green2024_MOESM4.xlsx", sheet_name="DEGs")
    g24_pos = g24[
        (pd.to_numeric(g24["avg_log2FC"], errors="coerce") > 0)
        & (pd.to_numeric(g24["p_val_adj"], errors="coerce") < 0.05)
    ].copy()

    def map_green_parent(ct, st):
        ct = str(ct).strip().lower()
        st = str(st).strip()
        if ct == "astrocytes":
            return "Astro"
        if ct == "excitatory":
            return "Excit"
        if ct == "inhibitory":
            return "Inhib"
        if ct == "vascular niche":
            return "EndoMural"
        if ct == "microglia":
            # Exclude peripheral Macrophages/Monocytes; keep strictly Mic.1-Mic.16
            return "Micro" if st.startswith("Mic.") else None
        if ct == "oligodendroglia":
            if st.startswith("OPC") or st == "COP":
                return "OPC"
            if st.startswith("Oli") or st == "MFOL":
                return "Oligo"
        return None

    for (ct, st), grp in g24_pos.groupby(["cell.type", "state"]):
        par = map_green_parent(ct, st)
        if par is None:
            continue
        gs = grp.sort_values("avg_log2FC", ascending=False)["gene"].iloc[:50].tolist()
        if len(gs) >= 10:
            add_sig(
                f"Green2024::{st}",
                "Green DLPFC Atlas (Nature 2024)",
                "WithinLineage_StateAtlas",
                par,
                "Green et al., Nature 633, 408-417 (2024)",
                "10.1038/s41586-024-07871-6",
                gs,
                f"Green 2024 Table S2 DEGs cell.type='{ct}', state='{st}' top-50 pos DEGs (padj<0.05)",
            )

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_CAT, sep="\t", index=False)
    print(f"\n[SAVED] {OUT_CAT} -> {len(df_out)} verbatim published human brain signatures")
    print("\nBy Library & Design Class:")
    print(df_out.groupby(["design_class", "library"]).size().to_string())
    print("\nBy Named Parent Compartment (7 DLPFC lineages):")
    print(df_out["named_parent"].value_counts().to_string())
    print("\nGene count summary:", df_out["n_genes"].describe().round(1).to_dict())


if __name__ == "__main__":
    main()
