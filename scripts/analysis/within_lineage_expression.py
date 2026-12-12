"""Measure within-lineage expression and parent rank of Carcinoma EcoTyper
cell-state markers across 46 human primary tumors (scRNA-seq pseudobulks).
"""

from pathlib import Path
import gzip
import io
import re
import time
import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csc_matrix

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
ECO_DIR = DATA / "signatures" / "ecotyper_all12"
SC_DIR = DATA / "sc_4cancer"
VHD_DIR = DATA / "spatial_visium_hd"
CAT_PATH = ROOT / "results" / "pilot_scan" / "catalog_all_sigs.tsv"
OUT_DIR = ROOT / "results" / "verifications"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VHD_SAMPLES = {"P1CRC": "GSM8594567", "P2CRC": "GSM8594568", "P5CRC": "GSM8594569"}

# Fine 13-cell-type mapping in intact FFPE Visium hd 8 um singlets (exact DeconvolutionLabel1)
VHD_FINE = {
    "Epithelial": {
        "Tumor I",
        "Tumor II",
        "Tumor III",
        "Tumor IV",
        "Tumor V",
        "Epithelial",
        "Enterocyte",
        "Goblet",
        "Tuft",
    },
    "Neuroendocrine": {"Neuroendocrine"},
    "Fibroblast": {
        "CAF",
        "Fibroblast",
        "Myofibroblast",
        "Proliferating Fibroblast",
        "Vascular Fibroblast",
    },
    "Endothelial": {"Endothelial", "Lymphatic Endothelial"},
    "Macrophage": {"Macrophage", "Proliferating Macrophages"},
    "DC": {"cDC I", "mRegDC", "pDC"},
    "Mast": {"Mast"},
    "Neutrophil": {"Neutrophil"},
    "CD8_T": {"CD8 T cell"},
    "CD4_T": {"CD4 T cell", "Treg"},
    "NK": {"NK"},
    "B_cell": {"Mature B", "Memory B", "B cell"},
    "Plasma": {"Plasma"},
}

ECO_CT_TO_FINE = {
    "Epithelial.cells": "Epithelial",
    "Fibroblasts": "Fibroblast",
    "Endothelial.cells": "Endothelial",
    "Monocytes.and.Macrophages": "Macrophage",
    "Dendritic.cells": "DC",
    "Mast.cells": "Mast",
    "PMNs": "Neutrophil",
    "CD8.T.cells": "CD8_T",
    "CD4.T.cells": "CD4_T",
    "NK.cells": "NK",
    "B.cells": "B_cell",
    "PCs": "Plasma",
}

ECO_CT_TO_BROAD = {
    "Epithelial.cells": "epithelial",
    "Fibroblasts": "stroma",
    "Endothelial.cells": "stroma",
    "Monocytes.and.Macrophages": "myeloid",
    "Dendritic.cells": "myeloid",
    "Mast.cells": "myeloid",
    "PMNs": "Neutrophil",
    "CD8.T.cells": "T_NK",
    "CD4.T.cells": "T_NK",
    "NK.cells": "T_NK",
    "B.cells": "B",
    "PCs": "B",
}

# Clean canonical single-cell markers for fine gating of 8 Bladder 10x tumors (strict singlet gates)
BLADDER_FINE_GATES = {
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5", "CDH5"],
    "Macrophage": ["CD68", "C1QA", "C1QB", "CD14", "CD163", "CSF1R"],
    "DC": ["CD1C", "FCER1A", "CLEC9A", "LAMP3", "CCR7"],
    "Mast": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2"],
    "Neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"],
    "CD8_T": ["CD3D", "CD3E", "CD8A", "CD8B"],
    "CD4_T": ["CD3D", "CD3E", "CD4", "IL7R", "FOXP3"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1"],
    "B_cell": ["MS4A1", "CD79A", "CD79B", "CD19"],
    "Plasma": ["MZB1", "JCHAIN", "SDC1", "IGHG1", "IGKC"],
}

# Representative gene-level systematic panels (named cell type vs suspected cross-lineage dominance source)
FLAGSHIP_PANELS = [
    (
        "CE1_Mac_S06_vs_Fibro",
        "Monocytes.and.Macrophages_S06",
        "Macrophage",
        "Fibroblast",
        [
            "AEBP1",
            "CDH11",
            "FNDC1",
            "MMP14",
            "COL6A1",
            "BGN",
            "FBLN2",
            "FKBP10",
            "P3H1",
            "COL1A1",
            "LUM",
        ],
    ),
    (
        "CE1_DC_S08_vs_Fibro",
        "Dendritic.cells_S08",
        "DC",
        "Fibroblast",
        ["AXL", "GPR1", "INHBA", "LUM", "MMP13", "PDPN", "RUNX2", "POSTN", "FAP"],
    ),
    (
        "CE1_Mast_S05_vs_Fibro",
        "Mast.cells_S05",
        "Mast",
        "Fibroblast",
        ["CCL11", "CHRD", "NTM", "OMD", "PRND", "TGFB3", "TMEM119", "TNN"],
    ),
    (
        "CE1_NK_S03_vs_Fibro",
        "NK.cells_S03",
        "NK",
        "Fibroblast",
        ["C1R", "C1S", "EFEMP1", "SERPING1", "HAS1", "PRG4", "NNMT", "COL1A2", "DCN"],
    ),
    (
        "CE6_DC_S05_vs_Endo",
        "Dendritic.cells_S05",
        "DC",
        "Endothelial",
        ["CLDN5", "CAV1", "AQP1", "S1PR1", "GNG11", "DLC1", "FMO2", "NDNF", "PECAM1"],
    ),
    (
        "CE6_PMN_S02_vs_Endo",
        "PMNs_S02",
        "Neutrophil",
        "Endothelial",
        ["CLDN5", "AQP1", "CAV1", "RAMP2", "CALCRL", "HBA1", "HBA2"],
    ),
    (
        "CE3_CD8T_S02_vs_Mac",
        "CD8.T.cells_S02",
        "CD8_T",
        "Macrophage",
        ["C1QA", "C1QB", "C1QC", "FCGR1A", "FCER1G", "CD86", "LAIR1", "LILRB1", "CD8A", "GZMB"],
    ),
    (
        "CE5_PC_S03_vs_NeuroEndo",
        "PCs_S03",
        "Plasma",
        "Neuroendocrine",
        ["ASCL1", "DLL3", "INSM2", "SYT6", "NPTX1", "SCN3A", "KCNH7", "SLC18A1", "PENK", "MZB1"],
    ),
    (
        "CE7_PC_S06_vs_Epi",
        "PCs_S06",
        "Plasma",
        "Epithelial",
        ["METTL1", "OS9", "TSPAN31", "CDK4", "YEATS4", "MARCH9", "MCCC1", "BRMS1L", "KATNBL1"],
    ),
    (
        "CE8_Fibro_S05_vs_Epi",
        "Fibroblasts_S05",
        "Fibroblast",
        "Epithelial",
        ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "ESRP1"],
    ),
    (
        "Wu2024_HLADR_CD74_Neut_vs_MacEpi",
        "WuCell2024::HLA-DR+CD74+_top20",
        "Neutrophil",
        "Macrophage",
        [
            "HLA-DRA",
            "HLA-DRB1",
            "HLA-DPA1",
            "HLA-DPB1",
            "CD74",
            "HLA-DQA1",
            "CSF3R",
            "FCGR3B",
            "CXCR2",
        ],
    ),
    (
        "Wu2024_VEGFA_SPP1_Neut_vs_EpiMac",
        "WuCell2024::VEGFA+SPP1+_top20",
        "Neutrophil",
        "Epithelial",
        ["VEGFA", "SPP1", "LDHA", "ENO1", "HILPDA", "BNIP3", "CSF3R", "FCGR3B", "CXCR2"],
    ),
    (
        "CTRL_Clean_States",
        "POSITIVE_CONTROLS",
        "Fibroblast",
        "Macrophage",
        [
            "COL1A1",
            "COL1A2",
            "FAP",
            "POSTN",
            "C1QA",
            "CD68",
            "CD8A",
            "CD3D",
            "MS4A1",
            "MZB1",
            "CLDN5",
            "VWF",
            "CSF3R",
            "FCGR3B",
        ],
    ),
]


def load_ecotyper_states():
    ecotypes = pd.read_table(ECO_DIR / "ecotypes.txt")
    eco_map = ecotypes.set_index("ID")["Ecotype"].to_dict()
    states = {}
    state_meta = []
    for f in sorted(ECO_DIR.glob("*__gene_info.txt")):
        ct = f.name.split("__")[0]
        df = pd.read_table(f)
        for st, grp in df.groupby("State"):
            sid = f"{ct}_{st}"
            gs = sorted(set(grp["Gene"].astype(str)))
            states[sid] = gs
            state_meta.append(
                dict(
                    ID=sid,
                    CellType=ct,
                    State=st,
                    Ecotype=eco_map.get(sid, "Unassigned_CE"),
                    NamedFine=ECO_CT_TO_FINE[ct],
                    NamedBroad=ECO_CT_TO_BROAD[ct],
                    n_genes=len(gs),
                )
            )
    return states, pd.DataFrame(state_meta)


def run_platform_a_visium_hd(states: dict, state_meta: pd.DataFrame, all_audit_genes: set):
    """Exact fine-cell-type expression (mean CPM & % positive singlets) across 810,099 FFPE singlets."""
    t0 = time.time()
    print("Colorectal Visium HD sections")
    fine_names = list(VHD_FINE.keys())

    # Accumulate across all 3 CRC sections (and also store per-section for median robustness)
    sec_stats = {}
    gene_list_sorted = sorted(all_audit_genes)

    for patient, gsm in VHD_SAMPLES.items():
        tp = time.time()
        h5_path = VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5"
        meta_path = VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz"
        with gzip.open(meta_path, "rb") as fh:
            meta = pd.read_parquet(io.BytesIO(fh.read()))

        with h5py.File(h5_path, "r") as f:
            m = f["matrix"]
            features = m["features/name"].asstr()[:]
            feat_map = {}
            for idx_f, fname in enumerate(features):
                feat_map.setdefault(fname, []).append(idx_f)

            # Map each requested gene to feature index (first hit or hyphen fallback)
            g_to_fidx = {}
            for g in gene_list_sorted:
                if g in feat_map:
                    g_to_fidx[g] = feat_map[g][0]
                elif g.replace(".", "-") in feat_map:
                    g_to_fidx[g] = feat_map[g.replace(".", "-")][0]

            sel_genes = sorted(g_to_fidx.keys())
            sel_fidx = np.array([g_to_fidx[g] for g in sel_genes], dtype=np.int64)

            barcodes = m["barcodes"].asstr()[:]
            indptr = m["indptr"][:].astype(np.int64)
            n_bins = len(barcodes)

            tissue = meta.loc[meta.tissue.astype(int).eq(1)].set_index("barcode").loc[barcodes]
            singlet = (
                tissue.DeconvolutionClass.fillna("unclassified")
                .astype(str)
                .eq("singlet")
                .to_numpy()
            )
            label = tissue.DeconvolutionLabel1.fillna("unclassified").astype(str)
            fine_masks = {
                c: (singlet & label.isin(lset)).to_numpy() for c, lset in VHD_FINE.items()
            }

            n_g = len(sel_genes)
            umi_sum = {c: np.zeros(n_g, dtype=np.int64) for c in fine_names}
            pos_cnt = {c: np.zeros(n_g, dtype=np.int64) for c in fine_names}
            lib_sum = {c: 0 for c in fine_names}
            cell_cnt = {c: int(fine_masks[c].sum()) for c in fine_names}

            for start in range(0, n_bins, 16384):
                stop = min(start + 16384, n_bins)
                sl = slice(indptr[start], indptr[stop])
                sp = csc_matrix(
                    (m["data"][sl], m["indices"][sl], indptr[start : stop + 1] - indptr[start]),
                    shape=(len(features), stop - start),
                )
                sub = sp[sel_fidx, :].toarray()  # (n_g, chunk)
                lib = np.asarray(sp.sum(axis=0)).ravel()
                for c in fine_names:
                    cm = fine_masks[c][start:stop]
                    if cm.any():
                        sub_c = sub[:, cm]
                        umi_sum[c] += sub_c.sum(axis=1)
                        pos_cnt[c] += (sub_c > 0).sum(axis=1)
                        lib_sum[c] += int(lib[cm].sum())

        sec_stats[patient] = (sel_genes, umi_sum, pos_cnt, lib_sum, cell_cnt)
        print(
            f"  [{patient}] done in {time.time() - tp:.1f}s | fine counts: Mac={cell_cnt['Macrophage']}, DC={cell_cnt['DC']}, Mast={cell_cnt['Mast']}, Neut={cell_cnt['Neutrophil']}, CD8={cell_cnt['CD8_T']}, Plasma={cell_cnt['Plasma']}, Fibro={cell_cnt['Fibroblast']}, Endo={cell_cnt['Endothelial']}, NeuroEndo={cell_cnt['Neuroendocrine']}"
        )

    # Pool exact UMI counts & positive singlet counts across all 3 intact CRC sections
    common_genes = sorted(set.intersection(*(set(sec_stats[p][0]) for p in VHD_SAMPLES)))
    pool_umi = {c: np.zeros(len(common_genes), dtype=np.int64) for c in fine_names}
    pool_pos = {c: np.zeros(len(common_genes), dtype=np.int64) for c in fine_names}
    pool_lib = {c: 0 for c in fine_names}
    pool_nc = {c: 0 for c in fine_names}
    for p in VHD_SAMPLES:
        sg, us, pc, ls, cc = sec_stats[p]
        idx_map = pd.Index(sg).get_indexer(common_genes)
        for c in fine_names:
            pool_umi[c] += us[c][idx_map]
            pool_pos[c] += pc[c][idx_map]
            pool_lib[c] += ls[c]
            pool_nc[c] += cc[c]

    cpm_df = pd.DataFrame(
        {c: (pool_umi[c] / max(pool_lib[c], 1) * 1e6) for c in fine_names}, index=common_genes
    )
    pct_pos_df = pd.DataFrame(
        {c: (100.0 * pool_pos[c] / max(pool_nc[c], 1)) for c in fine_names}, index=common_genes
    )
    print(f"  Pooled Visium HD singlets ({time.time() - t0:.1f}s): {pool_nc}")
    return cpm_df, pct_pos_df, pool_nc


def run_platform_b_bladder_sc(all_audit_genes: set):
    """Strict singlet-gated dissociated 10x single-cell RNA-seq across 8 pretreatment Bladder tumors."""
    t0 = time.time()
    print("\nDissociated bladder tumors")
    bl_dir = SC_DIR / "bladder_pre"
    fine_names = list(BLADDER_FINE_GATES.keys())
    all_gate_genes = sorted(set(sum(BLADDER_FINE_GATES.values(), [])))

    # Accumulate across all 8 tumors on common gene set
    per_tumor = []
    for mat_path in sorted(bl_dir.glob("GSM*_Patient*Tumor_matrix.mtx.gz")):
        ap = str(mat_path).replace("matrix.mtx.gz", "")
        gs = pd.read_csv(ap + "genes.tsv.gz", sep="\t", header=None)
        with gzip.open(mat_path, "rb") as fh:
            counts = mmread(fh).tocsr()
        if gs.shape[1] > 2:
            good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
            counts = counts[good]
            gs = gs[good]
        genes = gs.iloc[:, 1].astype(str).to_numpy()
        # Keep first occurrence of each gene symbol
        _, first_idx = np.unique(genes, return_index=True)
        first_idx = np.sort(first_idx)
        counts = counts[first_idx]
        genes = genes[first_idx]
        g_idx = pd.Index(genes)

        # Gate individual cells strictly (must express >=2 canonical markers of a single lineage,
        # Except CD8_T/CD4_T which share CD3D/CD3E -> disambiguate cleanly)
        n_cells = counts.shape[1]

        # Helper: check positive expression of gene list
        def expr_count(glist):
            hits = [g_idx.get_loc(g) for g in glist if g in g_idx]
            if not hits:
                return np.zeros(n_cells, dtype=np.int32)
            return np.asarray((counts[hits, :] > 0).sum(axis=0)).ravel()

        # Broad non-overlapping primary lineage gates first (prevent any doublet contamination)
        g_epi = expr_count(["EPCAM", "KRT8", "KRT18", "KRT19"]) >= 2
        g_fib = expr_count(["COL1A1", "COL1A2", "DCN", "LUM"]) >= 2
        g_end = expr_count(["PECAM1", "VWF", "CLDN5", "CDH5"]) >= 2
        g_mac = expr_count(["CD68", "C1QA", "C1QB", "CD14", "CD163", "CSF1R"]) >= 2
        g_dc = (
            (expr_count(["CD1C", "FCER1A", "CLEC9A", "LAMP3"]) >= 1)
            & (expr_count(["HLA-DRA", "HLA-DPB1", "CD74"]) >= 2)
            & (~g_mac)
        )
        g_mast = expr_count(["TPSAB1", "TPSB2", "CPA3", "KIT"]) >= 2
        g_neut = expr_count(["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"]) >= 2
        g_t_core = expr_count(["CD3D", "CD3E"]) >= 1
        g_cd8 = g_t_core & (expr_count(["CD8A", "CD8B"]) >= 1) & (expr_count(["CD4"]) == 0)
        g_cd4 = (
            g_t_core
            & (expr_count(["CD4", "IL7R", "FOXP3"]) >= 1)
            & (expr_count(["CD8A", "CD8B"]) == 0)
        )
        g_nk = (~g_t_core) & (expr_count(["NKG7", "GNLY", "KLRD1", "KLRF1"]) >= 2)
        g_b = (expr_count(["MS4A1", "CD79A", "CD79B"]) >= 2) & (expr_count(["MZB1", "SDC1"]) == 0)
        g_pc = expr_count(["MZB1", "JCHAIN", "SDC1", "IGHG1", "IGKC"]) >= 2

        # Strict mutual-exclusion singlet check across major compartments (zero cross-lineage doublets)
        comp_flags = np.column_stack(
            [
                g_epi,
                g_fib,
                g_end,
                (g_mac | g_dc | g_mast | g_neut),
                (g_cd8 | g_cd4 | g_nk),
                (g_b | g_pc),
            ]
        )
        is_pure_singlet = comp_flags.sum(axis=1) == 1

        fine_masks = {
            "Epithelial": is_pure_singlet & g_epi,
            "Fibroblast": is_pure_singlet & g_fib,
            "Endothelial": is_pure_singlet & g_end,
            "Macrophage": is_pure_singlet & g_mac & (~g_mast) & (~g_neut),
            "DC": is_pure_singlet & g_dc & (~g_mast) & (~g_neut),
            "Mast": is_pure_singlet & g_mast & (~g_mac),
            "Neutrophil": is_pure_singlet & g_neut & (~g_mac),
            "CD8_T": is_pure_singlet & g_cd8,
            "CD4_T": is_pure_singlet & g_cd4,
            "NK": is_pure_singlet & g_nk,
            "B_cell": is_pure_singlet & g_b,
            "Plasma": is_pure_singlet & g_pc & (~g_b),
        }

        lib = np.asarray(counts.sum(axis=0)).ravel()
        avail_audit = sorted(g for g in all_audit_genes if g in g_idx)
        a_pos = g_idx.get_indexer(avail_audit)
        sub_c = counts[a_pos, :]  # Csr

        t_umi, t_pos, t_lib, t_nc = {}, {}, {}, {}
        for c, mask in fine_masks.items():
            t_nc[c] = int(mask.sum())
            if mask.any():
                sc_m = sub_c[:, mask]
                t_umi[c] = np.asarray(sc_m.sum(axis=1)).ravel().astype(np.int64)
                t_pos[c] = np.asarray((sc_m > 0).sum(axis=1)).ravel().astype(np.int64)
                t_lib[c] = int(lib[mask].sum())
            else:
                t_umi[c] = np.zeros(len(avail_audit), dtype=np.int64)
                t_pos[c] = np.zeros(len(avail_audit), dtype=np.int64)
                t_lib[c] = 0
        per_tumor.append((avail_audit, t_umi, t_pos, t_lib, t_nc))

    common_g = sorted(set.intersection(*(set(x[0]) for x in per_tumor)))
    pool_umi = {c: np.zeros(len(common_g), dtype=np.int64) for c in fine_names}
    pool_pos = {c: np.zeros(len(common_g), dtype=np.int64) for c in fine_names}
    pool_lib = {c: 0 for c in fine_names}
    pool_nc = {c: 0 for c in fine_names}
    for ag, tu, tp, tl, tnc in per_tumor:
        idx = pd.Index(ag).get_indexer(common_g)
        for c in fine_names:
            pool_umi[c] += tu[c][idx]
            pool_pos[c] += tp[c][idx]
            pool_lib[c] += tl[c]
            pool_nc[c] += tnc[c]

    cpm_df = pd.DataFrame(
        {c: pool_umi[c] / max(pool_lib[c], 1) * 1e6 for c in fine_names}, index=common_g
    )
    pct_pos_df = pd.DataFrame(
        {c: 100.0 * pool_pos[c] / max(pool_nc[c], 1) for c in fine_names}, index=common_g
    )
    print(f"  Pooled 8 Bladder scRNA-seq pure singlet cells ({time.time() - t0:.1f}s): {pool_nc}")
    return cpm_df, pct_pos_df, pool_nc


def run_platform_c_4cancer_46tumors():
    """Broad 7-lineage exact CPM across 11 Pelka CRC + 5 Zilionis NSCLC + 22 Melanoma (local files)."""
    print("\nPseudobulk expression across four cancers")
    npz = np.load(SC_DIR / "lineage_profiles.npz", allow_pickle=True)
    genes = pd.Index(npz["genes"].astype(str))
    keys = pd.DataFrame(npz["keys"], columns=["cohort", "patient", "tissue", "lineage"])
    counts = npz["counts"]
    cells = npz["cells"]

    cohort_cpms = {}
    for co in ["CRC", "NSCLC"]:
        sub = keys[(keys["cohort"] == co) & (keys["tissue"] == "tumor")]
        lin_cpm = {}
        lin_cells = {}
        for lin, grp in sub.groupby("lineage"):
            tot_c = counts[grp.index].sum(axis=0).astype(np.float64)
            tot_lib = tot_c.sum()
            lin_cpm[lin] = tot_c / max(tot_lib, 1.0) * 1e6
            lin_cells[lin] = int(cells[grp.index].sum())
        cohort_cpms[co] = pd.DataFrame(lin_cpm, index=genes)
        print(f"  [{co}] pooled cells per lineage: {lin_cells}")

    # Melanoma 22 pretreatment
    mel = pd.read_table(SC_DIR / "melanoma_BT_lineage_pseudobulk.tsv.gz", index_col=0)
    mel_map = {
        "Neutrophil": "Neutrophil",
        "Myeloid": "myeloid",
        "Malignant": "epithelial",
        "T/NK": "T_NK",
        "B/plasma": "B",
        "Stromal": "stroma",
        "Endothelial": "stroma",
    }
    mel_sums = {v: np.zeros(len(mel), dtype=np.float64) for v in set(mel_map.values())}
    for col in mel.columns:
        _, l0 = col.split("__", 1)
        if l0 in mel_map:
            mel_sums[mel_map[l0]] += mel[col].to_numpy(dtype=np.float64)
    cohort_cpms["Melanoma"] = pd.DataFrame(
        {k: v / max(v.sum(), 1.0) * 1e6 for k, v in mel_sums.items()}, index=mel.index.astype(str)
    )
    return cohort_cpms


def main():
    t0 = time.time()
    states, state_meta = load_ecotyper_states()
    # Add Wu 2024 top20 signatures to audit genes
    cat = pd.read_table(CAT_PATH)
    extra_sigs = {
        s: g["gene"].astype(str).tolist()
        for s, g in cat[
            cat["sig_id"].isin(["WuCell2024::HLA-DR+CD74+_top20", "WuCell2024::VEGFA+SPP1+_top20"])
        ].groupby("sig_id")
    }

    all_genes = set()
    for gl in states.values():
        all_genes.update(gl)
    for gl in extra_sigs.values():
        all_genes.update(gl)
    for _, _, _, _, gl in FLAGSHIP_PANELS:
        all_genes.update(gl)

    vhd_cpm, vhd_pct, vhd_nc = run_platform_a_visium_hd(states, state_meta, all_genes)
    bl_cpm, bl_pct, bl_nc = run_platform_b_bladder_sc(all_genes)
    c4_cpms = run_platform_c_4cancer_46tumors()

    # all 69 EcoTyper states: Within-Named-Cell-Type Expression Audit

    fine_cols_vhd = list(vhd_cpm.columns)
    fine_cols_bl = list(bl_cpm.columns)
    st_rows = []
    for _, r in state_meta.iterrows():
        sid = r["ID"]
        named_f = r["NamedFine"]
        named_b = r["NamedBroad"]
        glist = states[sid]

        # Platform A (Visium hd 8um fine singlets)
        vh_hits = [g for g in glist if g in vhd_cpm.index]
        vh_sub_cpm = vhd_cpm.loc[vh_hits]
        vh_sub_pct = vhd_pct.loc[vh_hits]
        vh_named_cpm = float(vh_sub_cpm[named_f].mean())
        vh_named_pct = float(vh_sub_pct[named_f].mean())
        vh_named_med_pct = float(vh_sub_pct[named_f].median())
        vh_means = vh_sub_cpm.mean(axis=0)
        vh_top_ct = str(vh_means.idxmax())
        vh_top_cpm = float(vh_means.max())
        vh_named_vs_top_ratio = vh_named_cpm / max(vh_top_cpm, 1e-6)

        # Platform B (Bladder 10x single-cell RNA-seq pure singlets)
        bl_hits = [g for g in glist if g in bl_cpm.index]
        bl_sub_cpm = bl_cpm.loc[bl_hits]
        bl_sub_pct = bl_pct.loc[bl_hits]
        bl_named_cpm = float(bl_sub_cpm[named_f].mean())
        bl_named_pct = float(bl_sub_pct[named_f].mean())
        bl_named_med_pct = float(bl_sub_pct[named_f].median())
        bl_means = bl_sub_cpm.mean(axis=0)
        bl_top_ct = str(bl_means.idxmax())
        bl_top_cpm = float(bl_means.max())
        bl_named_vs_top_ratio = bl_named_cpm / max(bl_top_cpm, 1e-6)

        # Platform C (Pelka CRC + Zilionis NSCLC broad lineage CPM ratio: NamedBroad vs TopBroad)
        crc_hits = [g for g in glist if g in c4_cpms["CRC"].index]
        crc_m = c4_cpms["CRC"].loc[crc_hits].mean(axis=0)
        crc_top_b = str(crc_m.idxmax())
        crc_ratio = float(crc_m[named_b] / max(crc_m.max(), 1e-6))

        nsclc_hits = [g for g in glist if g in c4_cpms["NSCLC"].index]
        nsclc_m = c4_cpms["NSCLC"].loc[nsclc_hits].mean(axis=0)
        nsclc_top_b = str(nsclc_m.idxmax())
        nsclc_ratio = float(nsclc_m[named_b] / max(nsclc_m.max(), 1e-6))

        st_rows.append(
            dict(
                ID=sid,
                Ecotype=r["Ecotype"],
                NamedFine=named_f,
                n_genes=r["n_genes"],
                VHD_named_mean_CPM=round(vh_named_cpm, 1),
                VHD_named_med_pctPos=round(vh_named_med_pct, 2),
                VHD_top_fineCT=vh_top_ct,
                VHD_top_mean_CPM=round(vh_top_cpm, 1),
                VHD_named_to_top_ratio=round(vh_named_vs_top_ratio, 3),
                BladderSC_named_mean_CPM=round(bl_named_cpm, 1),
                BladderSC_named_med_pctPos=round(bl_named_med_pct, 2),
                BladderSC_top_fineCT=bl_top_ct,
                BladderSC_top_mean_CPM=round(bl_top_cpm, 1),
                BladderSC_named_to_top_ratio=round(bl_named_vs_top_ratio, 3),
                PelkaCRC_top_broad=crc_top_b,
                PelkaCRC_named_to_top=round(crc_ratio, 3),
                ZilionisNSCLC_top_broad=nsclc_top_b,
                ZilionisNSCLC_named_to_top=round(nsclc_ratio, 3),
            )
        )

    df_st = pd.DataFrame(st_rows).sort_values(
        ["BladderSC_named_to_top_ratio", "VHD_named_to_top_ratio"]
    )
    df_st.to_csv(OUT_DIR / "v4_all69_ecotyper_within_lineage_expression.tsv", sep="\t", index=False)

    # representative gene-by-gene systematic table (Named Fine CT vs True Source CT)

    gene_rows = []
    for panel_name, sig_ref, named_ct, source_ct, glist in FLAGSHIP_PANELS:
        for g in glist:
            rec = dict(
                Panel=panel_name, RefState=sig_ref, Gene=g, NamedCT=named_ct, SourceCT=source_ct
            )
            # Visium hd fine
            if g in vhd_cpm.index:
                rec["VHD_Named_pctPos"] = round(float(vhd_pct.loc[g, named_ct]), 2)
                rec["VHD_Source_pctPos"] = round(float(vhd_pct.loc[g, source_ct]), 2)
                rec["VHD_Named_CPM"] = round(float(vhd_cpm.loc[g, named_ct]), 1)
                rec["VHD_Source_CPM"] = round(float(vhd_cpm.loc[g, source_ct]), 1)
                rec["VHD_Source_over_Named_FC"] = round(
                    float((vhd_cpm.loc[g, source_ct] + 0.1) / (vhd_cpm.loc[g, named_ct] + 0.1)), 1
                )
            # Bladder 10x single-cell (note Neuroendocrine not in Bladder gates -> fallback Epithelial)
            bl_src = source_ct if source_ct in bl_cpm.columns else "Epithelial"
            if g in bl_cpm.index and named_ct in bl_cpm.columns:
                rec["BladderSC_Named_pctPos"] = round(float(bl_pct.loc[g, named_ct]), 2)
                rec["BladderSC_Source_pctPos"] = round(float(bl_pct.loc[g, bl_src]), 2)
                rec["BladderSC_Named_CPM"] = round(float(bl_cpm.loc[g, named_ct]), 1)
                rec["BladderSC_Source_CPM"] = round(float(bl_cpm.loc[g, bl_src]), 1)
                rec["BladderSC_Source_over_Named_FC"] = round(
                    float((bl_cpm.loc[g, bl_src] + 0.1) / (bl_cpm.loc[g, named_ct] + 0.1)), 1
                )
            # Pelka CRC + Zilionis NSCLC broad
            b_named = {
                "Macrophage": "myeloid",
                "DC": "myeloid",
                "Mast": "myeloid",
                "Neutrophil": "Neutrophil",
                "CD8_T": "T_NK",
                "CD4_T": "T_NK",
                "NK": "T_NK",
                "B_cell": "B",
                "Plasma": "B",
                "Fibroblast": "stroma",
                "Endothelial": "stroma",
                "Epithelial": "epithelial",
            }[named_ct]
            b_src = {
                "Macrophage": "myeloid",
                "Fibroblast": "stroma",
                "Endothelial": "stroma",
                "Epithelial": "epithelial",
                "Neuroendocrine": "epithelial",
            }[source_ct]
            if g in c4_cpms["CRC"].index:
                rec["PelkaCRC_Named_CPM"] = round(float(c4_cpms["CRC"].loc[g, b_named]), 1)
                rec["PelkaCRC_Source_CPM"] = round(float(c4_cpms["CRC"].loc[g, b_src]), 1)
                rec["ZilionisNSCLC_Named_CPM"] = round(float(c4_cpms["NSCLC"].loc[g, b_named]), 1)
                rec["ZilionisNSCLC_Source_CPM"] = round(float(c4_cpms["NSCLC"].loc[g, b_src]), 1)
            gene_rows.append(rec)

    df_fg = pd.DataFrame(gene_rows)
    df_fg.to_csv(OUT_DIR / "v4_flagship_gene_level_within_lineage.tsv", sep="\t", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 22)
    pd.set_option("display.max_rows", 120)

    print("\nFine-lineage expression for 69 EcoTyper states")
    n_vhd_match = int((df_st["VHD_top_fineCT"] == df_st["NamedFine"]).sum())
    n_bl_match = int((df_st["BladderSC_top_fineCT"] == df_st["NamedFine"]).sum())
    n_bl_lt20pct = int((df_st["BladderSC_named_to_top_ratio"] < 0.20).sum())
    n_vhd_lt20pct = int((df_st["VHD_named_to_top_ratio"] < 0.20).sum())
    print(
        f"  Visium HD 8um (13 fine CTs): Named CT is #1 highest-expressing CT for ONLY {n_vhd_match}/69 ({100 * n_vhd_match / 69:.1f}%) states; {n_vhd_lt20pct}/69 have Named/Top CPM ratio < 0.20!"
    )
    print(
        f"  Bladder 10x scRNA-seq (12 fine CTs): Named CT is #1 highest-expressing CT for ONLY {n_bl_match}/69 ({100 * n_bl_match / 69:.1f}%) states; {n_bl_lt20pct}/69 have Named/Top CPM ratio < 0.20!"
    )
    show_st = [
        "ID",
        "Ecotype",
        "NamedFine",
        "VHD_top_fineCT",
        "VHD_named_to_top_ratio",
        "VHD_named_med_pctPos",
        "BladderSC_top_fineCT",
        "BladderSC_named_to_top_ratio",
        "BladderSC_named_med_pctPos",
        "PelkaCRC_top_broad",
        "PelkaCRC_named_to_top",
        "ZilionisNSCLC_top_broad",
        "ZilionisNSCLC_named_to_top",
    ]
    print(df_st[show_st].to_string(index=False))

    print("\nIndividual genes in the named population")
    show_g = [
        "Panel",
        "Gene",
        "NamedCT",
        "SourceCT",
        "BladderSC_Named_pctPos",
        "BladderSC_Source_pctPos",
        "BladderSC_Named_CPM",
        "BladderSC_Source_CPM",
        "BladderSC_Source_over_Named_FC",
        "VHD_Named_pctPos",
        "VHD_Source_pctPos",
        "VHD_Named_CPM",
        "VHD_Source_CPM",
        "PelkaCRC_Named_CPM",
        "PelkaCRC_Source_CPM",
        "ZilionisNSCLC_Named_CPM",
        "ZilionisNSCLC_Source_CPM",
    ]
    print(df_fg[show_g].to_string(index=False))
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
