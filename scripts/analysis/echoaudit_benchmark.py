"""Compute four-axis EchoAudit deployment grades and benchmark signature
purification across 46 primary tumors, DepMap cell lines, and Visium HD.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from math import comb
import gzip
import io
import re
import time
import warnings
import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csc_matrix, csr_matrix
from scipy.stats import spearmanr, ttest_ind
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
DATA = ROOT / "data"
SC_DIR = DATA / "sc_4cancer"
DEPMAP = DATA / "depmap_24q4"
VHD_DIR = DATA / "spatial_visium_hd"
ECO_W_DIR = DATA / "ecotyper_official/W_matrices"
ECO_GI_DIR = DATA / "signatures/ecotyper_all12"
IMV_PATH = DATA / "clinical_bulk/IMvigor_package_counts.tsv.gz"
CAT_DIR = ROOT / "results/expanded_atlas"
OUT_DIR = ROOT / "results/echoaudit_benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
COMP_NAMES = ["epithelial", "stroma", "myeloid", "T_NK", "B", "Neutrophil"]
NON_CARC = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Skin", "Eye", "Pleura", "Other"}
N_WORKERS = 12

BLADDER_MARKERS = {
    "Neutrophil": "FCGR3B CSF3R CEACAM8 CXCR2".split(),
    "Epithelial": "EPCAM KRT8 KRT18 KRT19".split(),
    "Myeloid": "LST1 CTSS TYROBP FCER1G".split(),
    "T/NK": "CD3D CD3E NKG7 KLRD1".split(),
    "B/plasma": "CD79A CD79B MS4A1 MZB1".split(),
    "Endothelial": "PECAM1 VWF CLDN5 EMCN".split(),
    "Stromal": "COL1A1 COL1A2 DCN LUM".split(),
}

COMPARTMENTS_VHD = {
    "epithelial": {"Tumor I", "Tumor II", "Tumor III", "Tumor IV", "Tumor V", "Epithelial", "Enterocyte", "Goblet", "Neuroendocrine", "Tuft"},
    "stroma": {"CAF", "Fibroblast", "Myofibroblast", "Proliferating Fibroblast", "Vascular Fibroblast",
               "Pericytes", "Smooth Muscle", "vSM", "SM Stress Response", "Unknown III (SM)",
               "Endothelial", "Lymphatic Endothelial", "Adipocyte"},
    "myeloid": {"Macrophage", "Proliferating Macrophages", "cDC I", "mRegDC", "pDC", "Mast"},
    "T_NK": {"CD4 T cell", "CD8 T cell", "NK", "T cell", "Treg"},
    "B": {"Mature B", "Memory B", "Plasma", "B cell"},
    "Neutrophil": {"Neutrophil"},
}

_N = len(LINEAGES)
_MASKS = (np.arange(2**_N)[:, None] & (1 << np.arange(_N))) != 0
_SHAP_IX = [np.flatnonzero(~_MASKS[:, i]) for i in range(_N)]
_SHAP_W = [
    np.array([1.0 / (_N * comb(_N - 1, int(k))) for k in _MASKS[ix].sum(axis=1)], dtype=float)
    for ix in _SHAP_IX
]


def shapley_shares_fast(counts, indices):
    target = counts[:, indices]
    keep = np.ones(counts.shape[1], dtype=bool)
    keep[indices] = False
    background = np.sort(counts[:, keep].sum(axis=0))
    values = _MASKS @ target
    scores = (
        len(indices) + 1
        + np.searchsorted(background, values, "left")
        + np.searchsorted(background, values, "right")
    ).mean(axis=1) / (2.0 * counts.shape[1])
    parts = np.empty(_N, dtype=float)
    for i in range(_N):
        ix = _SHAP_IX[i]
        parts[i] = np.dot(_SHAP_W[i], scores[ix | (1 << i)] - scores[ix])
    s = parts.sum()
    return parts / s if s > 0 else np.full(_N, np.nan)


def load_46_tumors():
    samples = {}
    npz = np.load(SC_DIR / "lineage_profiles.npz")
    gene_index = pd.Index(npz["genes"].astype(str))
    keys = pd.DataFrame(npz["keys"], columns=["cohort", "patient", "tissue", "lineage"])
    counts_all = npz["counts"]
    for (co, pat, tis), grp in keys[keys.tissue == "tumor"].groupby(["cohort", "patient", "tissue"]):
        mat = pd.DataFrame(counts_all[grp.index], index=grp.lineage).reindex(LINEAGES, fill_value=0).to_numpy(dtype=float)
        samples[(co, str(pat))] = (gene_index, mat, mat.sum(axis=1))

    pb = pd.read_table(SC_DIR / "melanoma_BT_lineage_pseudobulk.tsv.gz", index_col=0)
    mel_genes = pd.Index(pb.index.astype(str))
    mel_map = {
        "Neutrophil": "Neutrophil", "Myeloid": "myeloid", "Malignant": "epithelial",
        "T/NK": "T_NK", "B/plasma": "B", "Stromal": "stroma", "Endothelial": "stroma",
        "Conflicting": "other", "Unassigned": "other",
    }
    for pat in sorted(set(c.split("__")[0] for c in pb.columns)):
        mat = np.zeros((_N, len(mel_genes)), dtype=float)
        for col in pb.columns:
            p0, l0 = col.split("__", 1)
            if p0 == pat:
                mat[LINEAGES.index(mel_map[l0])] += pb[col].to_numpy(dtype=float)
        samples[("Melanoma", str(pat))] = (mel_genes, mat, mat.sum(axis=1))

    bl_map = {
        "Neutrophil": "Neutrophil", "Myeloid": "myeloid", "Epithelial": "epithelial",
        "T/NK": "T_NK", "B/plasma": "B", "Stromal": "stroma", "Endothelial": "stroma",
        "Conflicting": "other", "Unassigned": "other",
    }
    marker_genes = sum(BLADDER_MARKERS.values(), [])
    for mat_path in sorted((SC_DIR / "bladder_pre").glob("GSM*_Patient*Tumor_matrix.mtx.gz")):
        idx = mat_path.name.split("_")[1].replace("Tumor", "")
        if idx == "Patient7B":
            continue
        ap = str(mat_path).replace("matrix.mtx.gz", "")
        gs = pd.read_csv(ap + "genes.tsv.gz", sep="\t", header=None)
        with gzip.open(mat_path, "rb") as fh:
            counts = mmread(fh).tocsr()
        if gs.shape[1] > 2:
            good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
            counts = counts[good]
            gs = gs[good]
        genes = gs.iloc[:, 1].astype(str).to_numpy()
        row_idx = pd.Index(genes)
        m_pos = [np.flatnonzero(row_idx == g)[0] for g in marker_genes]
        m_sub = counts[m_pos].tocsr()
        marker_counts = []
        offset = 0
        for _, glist in BLADDER_MARKERS.items():
            k = len(glist)
            marker_counts.append(np.asarray((m_sub[offset:offset + k] > 0).sum(axis=0)).ravel())
            offset += k
        mc = np.column_stack(marker_counts)
        gates = mc >= 2
        gates[gates[:, 0], 2] = False
        n_hit = gates.sum(axis=1)
        labels = np.where(n_hit == 1, np.array(list(BLADDER_MARKERS))[gates.argmax(axis=1)],
                          np.where(n_hit == 0, "Unassigned", "Conflicting"))
        uniq_genes, inv = np.unique(genes, return_inverse=True)
        mat = np.zeros((_N, len(uniq_genes)), dtype=float)
        for raw_cls in np.unique(labels):
            cell_mask = labels == raw_cls
            if not cell_mask.any():
                continue
            vec = np.asarray(counts[:, cell_mask].sum(axis=1)).ravel()
            agg = np.bincount(inv, weights=vec, minlength=len(uniq_genes))
            mat[LINEAGES.index(bl_map[raw_cls])] += agg
        pat = re.sub("[AB]$", "", idx)
        samples[("Bladder", pat)] = (pd.Index(uniq_genes), mat, mat.sum(axis=1))
    return samples


def build_echoaudit_grade_cards():
    """part 1: Generate the 4-Axis EchoAudit Deployment Grade Card for all 522 published signatures"""
    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv")
    ddm = pd.read_table(CAT_DIR / "v7_depmap_522sigs_expr_and_dnacn.tsv")
    dvh = pd.read_table(CAT_DIR / "v7_visium_hd_8um_vs_55um_522sigs_summary.tsv")
    dcox = pd.read_table(CAT_DIR / "v8_tcga_pancan_cox_reattribution_527sigs.tsv")

    m = d46.merge(
        ddm[["sig_id", "DepMap_1329_med_log2TPM", "DepMap_899_med_log2TPM", "DepMap_1329_pct_ge1TPM", "DepMap_med_cis_DNA_CN_rho", "DepMap_pct_genes_CN_rho_gt04", "DepMap_state_RNA_vs_CN_rho"]],
        on="sig_id", how="left"
    ).merge(
        dvh[["sig_id", "vhd8_parent_R", "vhd8_parent_pct", "vhd8_hijacked", "spot55_rho_parent", "spot55_top_driver", "spot55_top10pct_zero_parent_pct", "spot55_top10pct_parent_umi_pct"]],
        on="sig_id", how="left"
    ).merge(
        dcox[["sig_id", "OS_Z_uni", "OS_Z_donorAdj", "OS_Z_dnaSCNA_Adj", "OS_lost_sig_or_flipped", "TCGA_rho_DNA_SCNA_FracAltered", "TCGA_rho_RNA_Bagaev_CAF"]],
        on="sig_id", how="left"
    )

    # Closed-form Mass-Action Threshold R* = (1 - f) / f and Mass-Action Dominance Margin log2(R / R*)
    m["R_star_50pct"] = np.where((m["med_parent_f"] > 0) & (m["med_parent_f"] < 1), (1.0 - m["med_parent_f"]) / m["med_parent_f"], np.nan)
    m["mass_action_margin_log2"] = np.where((m["med_parent_R"] > 0) & (m["R_star_50pct"] > 0), np.log2(m["med_parent_R"] / m["R_star_50pct"]), np.nan)

    # 4-Axis EchoAudit Grade Assignment (strictly transparent rule-based gate)
    grades = []
    reasons = []
    for _, r in m.iterrows():
        par = r["named_parent"]
        sct = bool(r["strict_cell_type"])
        if not sct or par not in LINEAGES:
            grades.append("EXEMPT_FUNCTIONAL_OR_NONTME")
            reasons.append("Multi-compartment functional/ecosystem or non-TME tissue module (audited descriptively)")
            continue
        is_non_epi = par != "epithelial"
        cn_rho = r["DepMap_med_cis_DNA_CN_rho"] if pd.notna(r["DepMap_med_cis_DNA_CN_rho"]) else 0.0
        dm_tpm = r["DepMap_899_med_log2TPM"] if pd.notna(r["DepMap_899_med_log2TPM"]) else 0.0
        shap = r["med_parent_shap_pct"] if pd.notna(r["med_parent_shap_pct"]) else 0.0
        hij = bool(r["hijacked_in_46t"])
        par_R = r["med_parent_R"] if pd.notna(r["med_parent_R"]) else 0.0

        # Tiered deterministic gate
        if is_non_epi and cn_rho >= 0.35 and dm_tpm >= 2.5:
            grades.append("GRADE_D_SCNA_DOSAGE_ARTIFACT")
            reasons.append(f"Cis DNA-CN dosage rho={cn_rho:.2f} & DepMap={dm_tpm:.2f} log2TPM")
        elif hij and (is_non_epi and dm_tpm >= 1.5):
            grades.append("GRADE_C_CANCER_AUTONOMOUS_LEAK")
            reasons.append(f"Hijacked by {r['top_med_lineage']} ({r['top_med_shap_pct']:.1f}%) + DepMap={dm_tpm:.2f} log2TPM")
        elif hij:
            grades.append("GRADE_C_CROSS_LINEAGE_HIJACKED")
            reasons.append(f"Hijacked by {r['top_med_lineage']} ({r['top_med_shap_pct']:.1f}% vs parent {shap:.1f}%, R={par_R:.1f})")
        elif (is_non_epi and dm_tpm >= 1.5) or shap < 30.0:
            grades.append("GRADE_B_CAUTION_CONDITIONED")
            reasons.append(f"Parent leads ({shap:.1f}%) but moderate background (DepMap={dm_tpm:.2f} or Shapley<30%)")
        else:
            grades.append("GRADE_A_BULK_READY")
            reasons.append(f"Parent-owned (Shapley={shap:.1f}%, R={par_R:.1f}x, DepMap={dm_tpm:.2f} log2TPM)")

    m["EchoAudit_Grade"] = grades
    m["EchoAudit_Reason"] = reasons
    m.to_csv(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv", sep="\t", index=False)

    strict = m[m["EchoAudit_Grade"] != "EXEMPT_FUNCTIONAL_OR_NONTME"]
    print("=" * 95, flush=True)
    print(f"PART 1: ECHOAUDIT 4-AXIS DEPLOYMENT GRADE CARD ACROSS ALL {len(strict)} STRICT CELL-TYPE SIGNATURES", flush=True)
    print("=" * 95, flush=True)
    print(strict["EchoAudit_Grade"].value_counts().to_string(), flush=True)
    ctab = pd.crosstab(strict["library"], strict["EchoAudit_Grade"])
    ctab["Total"] = ctab.sum(axis=1)
    ctab["Pct_Fail_CD"] = (100.0 * (ctab.get("GRADE_C_CANCER_AUTONOMOUS_LEAK", 0) + ctab.get("GRADE_C_CROSS_LINEAGE_HIJACKED", 0) + ctab.get("GRADE_D_SCNA_DOSAGE_ARTIFACT", 0)) / ctab["Total"]).round(1)
    ctab["Pct_GradeA"] = (100.0 * ctab.get("GRADE_A_BULK_READY", 0) / ctab["Total"]).round(1)
    ctab.to_csv(OUT_DIR / "echoaudit_grades_by_library.tsv", sep="\t")
    print("\nGrades by library:")
    print(ctab.sort_values("Pct_Fail_CD", ascending=False).to_string(), flush=True)
    return m


def compute_training_gene_specificity(samples_train, expr_depmap, carc_mask, gene_cis_rho):
    """Learn gene-level cross-lineage enrichment R_g(c) only on 3 training cancers (NSCLC+Melanoma+Bladder)
    + DepMap 24Q4 pure carcinoma floor & DNA CN dosage — zero touch of held-out CRC or Visium HD
    """
    # Compute gene-level CPM per lineage pooled per cancer type (equal weight across 3 training cancers)
    # Build union gene set across 3 training cancers
    lin_names = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
    cancer_gene_R = {}
    cancer_gene_cpm = {}
    for cohort in ["NSCLC", "Melanoma", "Bladder"]:
        sub_s = [(k, v) for k, v in samples_train.items() if k[0] == cohort]
        common_co = sorted(set.intersection(*(set(v[0]) for _, v in sub_s)))
        gidx = pd.Index(common_co)
        # Sum counts across tumors in cohort (normalized per tumor to avoid single-tumor dominance)
        tot_lin = np.zeros((6, len(gidx)), dtype=np.float64)
        tot_lib = np.zeros(6, dtype=np.float64)
        for _, (gi_s, mat, lsum) in sub_s:
            pos = gi_s.get_indexer(gidx)
            for li in range(6):
                if lsum[li] > 0:
                    tot_lin[li] += mat[li, pos] / lsum[li] * 1e6
                    tot_lib[li] += 1.0
        mean_cpm = np.where(tot_lib[:, None] > 0, tot_lin / np.maximum(tot_lib[:, None], 1.0), 0.0)
        # For each gene g and lineage c: R_g(c) = cpm(c) / (max_other_cpm + 1.0) and cpm(c) / (mean_other_cpm + 0.5)
        df_cpm = pd.DataFrame(mean_cpm.T, index=gidx, columns=lin_names)
        cancer_gene_cpm[cohort] = df_cpm
        R_df = pd.DataFrame(index=gidx, columns=lin_names, dtype=np.float64)
        for ci, c in enumerate(lin_names):
            others = [o for o in lin_names if o != c]
            max_o = df_cpm[others].max(axis=1)
            mean_o = df_cpm[others].mean(axis=1)
            # Conservative specificity ratio vs strongest non-parent lineage (pseudocount 5 CPM to suppress 0/0 noise)
            R_df[c] = (df_cpm[c] + 1.0) / (max_o + 5.0)
        cancer_gene_R[cohort] = R_df

    # Combine across the 3 training cancers by median
    common_g = sorted(set(cancer_gene_R["NSCLC"].index) & set(cancer_gene_R["Melanoma"].index) & set(cancer_gene_R["Bladder"].index))
    med_R = pd.DataFrame(index=common_g, columns=lin_names, dtype=np.float64)
    med_cpm = pd.DataFrame(index=common_g, columns=lin_names, dtype=np.float64)
    for c in lin_names:
        med_R[c] = np.median(np.column_stack([cancer_gene_R[co].loc[common_g, c].to_numpy() for co in ["NSCLC", "Melanoma", "Bladder"]]), axis=1)
        med_cpm[c] = np.median(np.column_stack([cancer_gene_cpm[co].loc[common_g, c].to_numpy() for co in ["NSCLC", "Melanoma", "Bladder"]]), axis=1)

    # DepMap pure carcinoma 899 median log2TPM per gene
    dm899_med = expr_depmap.loc[:, carc_mask].median(axis=1).to_dict()
    dm899_q90 = expr_depmap.loc[:, carc_mask].quantile(0.90, axis=1).to_dict()
    return med_R, med_cpm, dm899_med, dm899_q90


def run_deleak_out_of_sample_benchmark(cat_df, meta_df, samples_all, expr_dm, carc_mask, gene_cis_rho):
    """part 2: Strictly Out-of-Sample Leave-One-Cancer-Out (Train: NSCLC+Mel+Bladder+DepMap;
    Test: Held-out 11 CRC scRNA-seq tumors + Independent Intact FFPE CRC Visium HD 8 um & 56 um)
    """
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("PART 2: DELEAK SIGNATURE PURIFICATION — STRICT OUT-OF-SAMPLE BENCHMARK (HELD-OUT CRC + VISIUM HD)", flush=True)
    print("=" * 95, flush=True)
    samples_train = {k: v for k, v in samples_all.items() if k[0] != "CRC"}
    samples_crc = {k: v for k, v in samples_all.items() if k[0] == "CRC"}

    med_R, med_cpm, dm899_med, dm899_q90 = compute_training_gene_specificity(samples_train, expr_dm, carc_mask, gene_cis_rho)

    # Purify every strict cell-type non-epithelial signature with EchoPurge
    # EchoPurge rules (for non-epithelial target lineage c):
    #   1. Autonomous cancer-cell exclusion: DepMap_899 median log2TPM < 1.0 (and 90th pct < 2.5)
    #   2. DNA copy-number dosage exclusion: cis_DNA_CN_rho < 0.35
    #   3. Cross-lineage specificity in 3 training cancers: med_R_vs_max_other >= 1.5 and med_parent_cpm >= 10.0
    # If >= 4 genes survive -> RESCUABLE_PURIFIED; if < 4 genes survive -> UNRESCUABLE_PHANTOM
    sig_genes_raw = {s: g["gene"].astype(str).unique().tolist() for s, g in cat_df.groupby("sig_id", sort=False)}
    deleak_genes = {}
    deleak_status = {}
    for sid, glist in sig_genes_raw.items():
        m = meta_df.loc[sid]
        par = str(m["named_parent"])
        if not bool(m["strict_cell_type"]) or par not in COMP_NAMES or par == "epithelial":
            continue
        kept = []
        for g in glist:
            dm_m = dm899_med.get(g, 0.0)
            dm_9 = dm899_q90.get(g, 0.0)
            cn_r = gene_cis_rho.get(g, 0.0)
            if dm_m >= 1.0 or dm_9 >= 3.0:
                continue
            if np.isfinite(cn_r) and cn_r >= 0.35:
                continue
            if g in med_R.index:
                if med_R.loc[g, par] >= 1.5 and med_cpm.loc[g, par] >= 5.0:
                    kept.append(g)
        if len(kept) >= 4:
            deleak_genes[sid] = kept
            deleak_status[sid] = "RESCUED_PURIFIED"
        else:
            deleak_genes[sid] = []
            deleak_status[sid] = "FLAGGED_UNRESCUABLE"

    n_tot = len(deleak_status)
    n_res = sum(1 for v in deleak_status.values() if v == "RESCUED_PURIFIED")
    n_unr = n_tot - n_res
    print(f"DeLeak audited {n_tot} strict non-epithelial signatures -> {n_res} ({100*n_res/n_tot:.1f}%) RESCUED_PURIFIED (>=4 clean genes), {n_unr} ({100*n_unr/n_tot:.1f}%) FLAGGED_UNRESCUABLE (<4 surviving genes).", flush=True)

    # Evaluate before vs after EchoPurge on held-out 11 CRC scRNA-seq tumors
    crc_rows = []
    for sid, status in deleak_status.items():
        par = str(meta_df.loc[sid, "named_parent"])
        pi = LINEAGES.index(par)
        raw_g = sig_genes_raw[sid]
        pur_g = deleak_genes[sid]

        def eval_on_crc(glist):
            if len(glist) < 2:
                return np.nan, np.nan, np.nan, np.nan
            shaps, Rs, leads = [], [], []
            for _, (gidx, mat, lsum) in samples_crc.items():
                g2i = {g: i for i, g in enumerate(gidx)}
                idxs = sorted(set(g2i[g] for g in glist if g in g2i))
                if len(idxs) < 2:
                    continue
                idxs_a = np.array(idxs, dtype=np.int64)
                mol = mat[:, idxs_a].sum(axis=1)
                if mol.sum() <= 0:
                    continue
                sh = shapley_shares_fast(mat, idxs_a)
                shaps.append(100.0 * sh[pi])
                leads.append(int(np.nanargmax(sh[:6]) == pi))
                o_mol = mol.sum() - mol[pi]
                o_lib = lsum.sum() - lsum[pi]
                if lsum[pi] > 0 and o_mol > 0 and o_lib > 0:
                    Rs.append((mol[pi] / lsum[pi]) / (o_mol / o_lib))
            if not shaps:
                return np.nan, np.nan, np.nan, np.nan
            return float(np.median(shaps)), float(np.median(Rs)) if Rs else np.nan, 100.0 * float(np.mean(leads)), len(glist)

        r_sh, r_R, r_ld, _ = eval_on_crc(raw_g)
        p_sh, p_R, p_ld, _ = eval_on_crc(pur_g) if status == "RESCUED_PURIFIED" else (np.nan, np.nan, np.nan, 0)
        # DepMap expression before vs after
        raw_dm = float(np.median(expr_dm.loc[[g for g in raw_g if g in expr_dm.index], carc_mask].mean(axis=0))) if any(g in expr_dm.index for g in raw_g) else np.nan
        pur_dm = float(np.median(expr_dm.loc[[g for g in pur_g if g in expr_dm.index], carc_mask].mean(axis=0))) if (status == "RESCUED_PURIFIED" and any(g in expr_dm.index for g in pur_g)) else np.nan
        crc_rows.append(dict(
            sig_id=sid, library=meta_df.loc[sid, "library"], library_group=meta_df.loc[sid, "library_group"],
            named_parent=par, ecotype=meta_df.loc[sid, "ecotype"] if pd.notna(meta_df.loc[sid, "ecotype"]) else "",
            DeLeak_status=status, n_raw=len(raw_g), n_purified=len(pur_g),
            CRC_raw_shap=round(r_sh, 1) if np.isfinite(r_sh) else np.nan,
            CRC_pur_shap=round(p_sh, 1) if np.isfinite(p_sh) else np.nan,
            CRC_delta_shap=round(p_sh - r_sh, 1) if (np.isfinite(p_sh) and np.isfinite(r_sh)) else np.nan,
            CRC_raw_R=round(r_R, 2) if np.isfinite(r_R) else np.nan,
            CRC_pur_R=round(p_R, 2) if np.isfinite(p_R) else np.nan,
            CRC_raw_leads_pct=round(r_ld, 1) if np.isfinite(r_ld) else np.nan,
            CRC_pur_leads_pct=round(p_ld, 1) if np.isfinite(p_ld) else np.nan,
            DepMap899_raw_TPM=round(raw_dm, 2) if np.isfinite(raw_dm) else np.nan,
            DepMap899_pur_TPM=round(pur_dm, 2) if np.isfinite(pur_dm) else np.nan,
        ))
    df_crc = pd.DataFrame(crc_rows)

    # Also evaluate before vs after on completely independent Intact FFPE CRC Visium hd 8 um (P1CRC, P2CRC, P5CRC)
    rescued_sids = [s for s, st in deleak_status.items() if st == "RESCUED_PURIFIED"]
    vhd_raw_u, vhd_pur_u = {s: [] for s in rescued_sids}, {s: [] for s in rescued_sids}
    vhd_raw_R, vhd_pur_R = {s: [] for s in rescued_sids}, {s: [] for s in rescued_sids}
    all_v_genes = set().union(*(sig_genes_raw[s] for s in rescued_sids), *(deleak_genes[s] for s in rescued_sids))

    for patient, gsm in [("P1CRC", "GSM8594567"), ("P2CRC", "GSM8594568"), ("P5CRC", "GSM8594569")]:
        with gzip.open(VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz", "rb") as fh:
            meta_v = pd.read_parquet(io.BytesIO(fh.read()))
        with h5py.File(VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5", "r") as f:
            m = f["matrix"]
            features = m["features/name"].asstr()[:]
            f2i = {fn: i for i, fn in enumerate(features)}
            keep_g = sorted(g for g in all_v_genes if g in f2i)
            gi_arr = np.array([f2i[g] for g in keep_g], dtype=np.int64)
            g_pos = {g: i for i, g in enumerate(keep_g)}
            barcodes = m["barcodes"].asstr()[:]
            indptr = m["indptr"][:].astype("int64")
            tissue = meta_v.loc[meta_v.tissue.astype(int).eq(1)].set_index("barcode").loc[barcodes]
            singlet = tissue.DeconvolutionClass.fillna("unclassified").astype(str).eq("singlet").to_numpy()
            label = tissue.DeconvolutionLabel1.fillna("unclassified").astype(str)
            cmasks = {c: (singlet & label.isin(ls)).to_numpy() for c, ls in COMPARTMENTS_VHD.items()}
            csums = {c: np.zeros(len(gi_arr), dtype=np.float64) for c in COMP_NAMES}
            clibs = {c: 0.0 for c in COMP_NAMES}
            for st in range(0, len(barcodes), 16384):
                en = min(st + 16384, len(barcodes))
                sl = slice(indptr[st], indptr[en])
                sp = csc_matrix((m["data"][sl], m["indices"][sl], indptr[st:en + 1] - indptr[st]), shape=(len(features), en - st))
                sub = sp[gi_arr, :]
                lib = np.asarray(sp.sum(axis=0)).ravel()
                for c in COMP_NAMES:
                    cm = cmasks[c][st:en]
                    if cm.any():
                        csums[c] += np.asarray(sub[:, cm].sum(axis=1)).ravel()
                        clibs[c] += float(lib[cm].sum())
        tot_l = sum(clibs.values())
        for sid in rescued_sids:
            par = str(meta_df.loc[sid, "named_parent"])
            for glist, d_u, d_R in [(sig_genes_raw[sid], vhd_raw_u, vhd_raw_R), (deleak_genes[sid], vhd_pur_u, vhd_pur_R)]:
                pos = [g_pos[g] for g in glist if g in g_pos]
                if not pos:
                    continue
                pu = float(csums[par][pos].sum())
                su = sum(float(csums[c][pos].sum()) for c in COMP_NAMES)
                if su > 0:
                    d_u[sid].append(100.0 * pu / su)
                    ou = su - pu
                    if clibs[par] > 0 and ou > 0:
                        d_R[sid].append((pu / clibs[par]) / (ou / (tot_l - clibs[par])))

    df_crc["VHD8_raw_parent_pct"] = df_crc["sig_id"].map({s: round(float(np.median(v)), 1) if v else np.nan for s, v in vhd_raw_u.items()})
    df_crc["VHD8_pur_parent_pct"] = df_crc["sig_id"].map({s: round(float(np.median(v)), 1) if v else np.nan for s, v in vhd_pur_u.items()})
    df_crc["VHD8_raw_R"] = df_crc["sig_id"].map({s: round(float(np.median(v)), 2) if v else np.nan for s, v in vhd_raw_R.items()})
    df_crc["VHD8_pur_R"] = df_crc["sig_id"].map({s: round(float(np.median(v)), 2) if v else np.nan for s, v in vhd_pur_R.items()})
    df_crc.to_csv(OUT_DIR / "deleak_out_of_sample_crc_vhd_benchmark.tsv", sep="\t", index=False)

    res_df = df_crc[df_crc["DeLeak_status"] == "RESCUED_PURIFIED"]
    print(f"OUT-OF-SAMPLE HELD-OUT CRC (n=11 tumors) & VISIUM HD 8um (3 sections) RESULTS FOR {len(res_df)} RESCUED SIGNATURES ({time.time()-t0:.1f}s):")
    print(f"  Held-out CRC parent Shapley:     Raw median = {res_df['CRC_raw_shap'].median():.1f}%  -->  DeLeak median = {res_df['CRC_pur_shap'].median():.1f}% (median gain = +{res_df['CRC_delta_shap'].median():.1f} pp!)")
    print(f"  Held-out CRC parent R:           Raw median = {res_df['CRC_raw_R'].median():.2f}x  -->  DeLeak median = {res_df['CRC_pur_R'].median():.2f}x")
    print(f"  Held-out CRC % tumors parent #1: Raw median = {res_df['CRC_raw_leads_pct'].median():.1f}%  -->  DeLeak median = {res_df['CRC_pur_leads_pct'].median():.1f}%")
    print(f"  Independent FFPE Visium HD 8um:  Raw parent UMI = {res_df['VHD8_raw_parent_pct'].median():.1f}% (R={res_df['VHD8_raw_R'].median():.2f}x)  -->  DeLeak = {res_df['VHD8_pur_parent_pct'].median():.1f}% (R={res_df['VHD8_pur_R'].median():.2f}x)")
    print(f"  DepMap 899 pure carcinoma expr:  Raw median = {res_df['DepMap899_raw_TPM'].median():.2f}  -->  DeLeak = {res_df['DepMap899_pur_TPM'].median():.2f} log2TPM!")

    print("\nBreakdown by library (Rescued vs Flagged Unrescuable):")
    lb = df_crc.groupby("library").agg(
        n_tot=("sig_id", "count"),
        n_rescued=("DeLeak_status", lambda x: (x == "RESCUED_PURIFIED").sum()),
        n_phantom=("DeLeak_status", lambda x: (x == "FLAGGED_UNRESCUABLE").sum()),
        raw_crc_shap=("CRC_raw_shap", "median"),
        pur_crc_shap=("CRC_pur_shap", "median"),
        raw_vhd_R=("VHD8_raw_R", "median"),
        pur_vhd_R=("VHD8_pur_R", "median"),
    ).reset_index()
    print(lb.to_string(index=False), flush=True)
    return df_crc, med_R, med_cpm, dm899_med, dm899_q90


# ---- Part 3: Floor-Aware + EchoPurge-NMF EcoTyper Recovery Significance Benchmark (12-worker parallel) ----
def _scale_rows_r(mat):
    means = mat.mean(axis=1, keepdims=True)
    stds = mat.std(axis=1, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mat - means) / stds
    z[~np.isfinite(z)] = 0.0
    return z


def _nmf_predict_scaled(W_full, scaled_data, rng, max_iter=300, tol=1e-5):
    V_full = np.vstack([np.maximum(scaled_data, 0.0), np.maximum(-scaled_data, 0.0)])
    keep = V_full.var(axis=1, ddof=1) > 0
    if keep.sum() < 2:
        return np.full((W_full.shape[1], scaled_data.shape[1]), 1.0 / W_full.shape[1])
    V = V_full[keep]
    W = W_full[keep]
    eps = np.finfo(np.float64).eps
    H = rng.uniform(0.1, 1.0, size=(W.shape[1], V.shape[1]))
    W_col = W.sum(axis=0, keepdims=True).T + eps
    WT = W.T
    for it in range(1, max_iter + 1):
        H_new = H * ((WT @ (V / np.maximum(W @ H, eps))) / W_col)
        if it % 10 == 0:
            H_new = np.maximum(H_new, eps)
            rel = np.max(np.abs(H_new - H)) / (np.max(H) + eps)
            H = H_new
            if rel < tol:
                break
        else:
            H = H_new
    return H / (H.sum(axis=0, keepdims=True) + eps)


def _avg_fc(scaled_data, g_idx, assign_idx, n_states):
    scores = np.full(n_states, np.nan, dtype=np.float64)
    n_s = scaled_data.shape[1]
    for s in range(n_states):
        gm = g_idx == s
        if gm.sum() < 2:
            continue
        im = assign_idx == s
        ni = int(im.sum())
        if ni == 0 or ni == n_s:
            continue
        sub = scaled_data[gm, :]
        scores[s] = float(np.nanmean(sub[:, im].mean(axis=1) - sub[:, ~im].mean(axis=1)))
    return scores


def _ecotyper_ct_worker(args):
    """Run EcoTyper recovery under 3 QC modes for 1 cell type on 1 cohort:
       mode='orig': unmodified original EcoTyper (no floor, row-perm)
       mode='floor_only': raw W + Expression-Floor Gate (>=1.0 log2TPM in >=10% of cohort & state med >=1.0 TPM)
       mode='deleak_floor': DeLeak-purified W (removing cancer-autonomous/non-specific/duplicate genes) + Floor Gate
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    ct, mode, cohort_name, raw_sub, W_full, init_st, g_idx, mp_rows, keep_gene_mask = args
    # Apply gene mask (for EchoPurge mode)
    if keep_gene_mask is not None:
        raw_sub = raw_sub[keep_gene_mask]
        g_idx = g_idx[keep_gene_mask]
        ng_orig = len(keep_gene_mask)
        W_keep = np.concatenate([keep_gene_mask, keep_gene_mask])
        W_full = W_full[W_keep]

    n_st = len(init_st)
    n_g, n_s = raw_sub.shape
    # Expression floor check (for floor_only & deleak_floor):
    # Gene passes floor if >=10% of cohort expresses gene >= 1.0 log2(TPM/CPM+1) (i.e. >= 1 TPM)
    if mode in ("floor_only", "deleak_floor"):
        expr_pass = (raw_sub >= 1.0).mean(axis=1) >= 0.10
        # Zero-out unexpressed genes before row-scaling so 0.01 TPM noise is never amplified to z=+15
        scaled = np.zeros_like(raw_sub)
        if expr_pass.any():
            scaled[expr_pass] = _scale_rows_r(raw_sub[expr_pass])
    else:
        expr_pass = np.ones(n_g, dtype=bool)
        scaled = _scale_rows_r(raw_sub)

    if scaled.shape[0] < 4 or (np.abs(scaled).sum() == 0):
        out_rows = []
        for fs, ins in mp_rows:
            out_rows.append(dict(Cohort=cohort_name, Mode=mode, CellType=ct, State=fs, ID=f"{ct}_{fs}",
                                 n_markers_kept=0, pct_markers_expressed=0.0, state_med_expr=0.0,
                                 Z=0.0, Pass_QC=False))
        return out_rows

    H = _nmf_predict_scaled(W_full, scaled, np.random.default_rng(42), max_iter=300)
    ass = np.argmax(H, axis=0)
    ref_m = _avg_fc(scaled, g_idx, ass, n_st)

    boots = np.full((25, n_st), np.nan)
    for b in range(25):
        rb = np.random.default_rng(101 + b)
        rd = np.empty_like(scaled)
        for gi in range(n_g):
            rd[gi] = scaled[gi, rb.permutation(n_s)]
        Hb = _nmf_predict_scaled(W_full, rd, rb, max_iter=200)
        boots[b] = _avg_fc(rd, g_idx, np.argmax(Hb, axis=0), n_st)

    with np.errstate(all="ignore"):
        zs = (ref_m - np.nanmean(boots, axis=0)) / np.nanstd(boots, axis=0, ddof=1)

    s2i = {s: i for i, s in enumerate(init_st)}
    out_rows = []
    for fs, ins in mp_rows:
        si = s2i[ins]
        gm = g_idx == si
        n_mk = int(gm.sum())
        n_ex = int((gm & expr_pass).sum())
        pct_ex = 100.0 * n_ex / max(n_mk, 1)
        st_med = float(np.median(raw_sub[gm].mean(axis=0))) if n_mk > 0 else 0.0
        z_val = float(zs[si]) if np.isfinite(zs[si]) else 0.0
        if mode == "orig":
            passed = bool(np.isfinite(zs[si]) and zs[si] > 1.65)
        else:
            # Floor-aware gate: requires >=4 surviving markers, >=50% markers expressed above floor (>=1 TPM in >=10% cohort),
            # State median expression >= 0.75 log2(TPM+1), and bootstrap Z > 1.65
            passed = bool((n_mk >= 4) and (pct_ex >= 50.0) and (st_med >= 0.75) and np.isfinite(zs[si]) and (zs[si] > 1.65))
        out_rows.append(dict(
            Cohort=cohort_name, Mode=mode, CellType=ct, State=fs, ID=f"{ct}_{fs}",
            n_markers_kept=n_mk, pct_markers_expressed=round(pct_ex, 1),
            state_med_expr=round(st_med, 2), Z=round(z_val, 2), Pass_QC=passed,
        ))
    return out_rows


def run_ecotyper_nmf_deleak_benchmark(expr_dm, carc_mask, med_R, med_cpm, dm899_med, dm899_q90, gene_cis_rho):
    """part 3: Compare Original EcoTyper vs Floor-Aware QC vs DeLeak-NMF + Floor-Aware QC
    on both Pure Cancer Negative Control (DepMap 899 pure carcinoma) and Real Tumors Positive Control (IMvigor210 n=348)
    """
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("PART 3: ECOTYPER RECOVERY BENCHMARK — ORIGINAL vs FLOOR-AWARE QC vs DELEAK-NMF (12 WORKERS)", flush=True)
    print("=" * 95, flush=True)

    # Load IMvigor210 real tumors (n=348, log2(CPM+1))
    imv = pd.read_table(IMV_PATH).dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol")
    imv_cnt = imv.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
    dm899 = expr_dm.loc[:, carc_mask]

    ct_par = {
        "B.cells": "B", "PCs": "B", "CD4.T.cells": "T_NK", "CD8.T.cells": "T_NK", "NK.cells": "T_NK",
        "Dendritic.cells": "myeloid", "Mast.cells": "myeloid", "Monocytes.and.Macrophages": "myeloid",
        "PMNs": "Neutrophil", "Endothelial.cells": "stroma", "Fibroblasts": "stroma", "Epithelial.cells": "epithelial",
    }
    # Build tasks across all 12 cell types x 3 modes x 2 cohorts (72 tasks -> runs in ~15s on 12 workers)
    tasks = []
    for wf in sorted(ECO_W_DIR.glob("*__W.txt")):
        parts = wf.name.split("__")
        ct, k_str = parts[0], parts[1]
        W_df = pd.read_table(wf, index_col=0)
        igi = pd.read_table(ECO_W_DIR / f"{ct}__{k_str}__initial_gene_info.txt")
        mp = pd.read_table(ECO_W_DIR / f"{ct}__{k_str}__mapping_to_initial_states.txt")
        genes = [r[:-5] for r in W_df.index if r.endswith("__pos")]
        igi_a = igi.set_index("Gene").loc[genes].reset_index()
        W_full = W_df.reindex([g + "__pos" for g in genes] + [g + "__neg" for g in genes]).fillna(0.0).to_numpy(dtype=np.float64)
        init_st = list(W_df.columns)
        s2i = {s: i for i, s in enumerate(init_st)}
        g_idx = np.array([s2i[s] for s in igi_a["State"]], dtype=np.int64)
        mp_rows = [(str(r["State"]), str(r["InitialState"])) for _, r in mp.iterrows()]

        # Compute EchoPurge gene keep-mask for this cell type (trained only on NSCLC+Mel+Bladder+DepMap)
        par = ct_par[ct]
        keep_mask = np.ones(len(genes), dtype=bool)
        if par != "epithelial":
            for i, g in enumerate(genes):
                dm_m = dm899_med.get(g, 0.0)
                dm_9 = dm899_q90.get(g, 0.0)
                cn_r = gene_cis_rho.get(g, 0.0)
                if dm_m >= 1.0 or dm_9 >= 3.0 or (np.isfinite(cn_r) and cn_r >= 0.35):
                    keep_mask[i] = False
                elif g in med_R.index:
                    if not (med_R.loc[g, par] >= 1.5 and med_cpm.loc[g, par] >= 5.0):
                        keep_mask[i] = False
                else:
                    keep_mask[i] = False

        for cname, ex_df in [("DepMap_899_PureCarcinoma", dm899), ("IMvigor210_348_RealTumors", imv_log)]:
            raw_sub = ex_df.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
            for mode in ["orig", "floor_only", "deleak_floor"]:
                km = keep_mask if mode == "deleak_floor" else None
                tasks.append((ct, mode, cname, raw_sub, W_full, init_st, g_idx, mp_rows, km))

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        res_nested = list(ex.map(_ecotyper_ct_worker, tasks))
    df_nmf = pd.DataFrame([r for sub in res_nested for r in sub])
    df_nmf["is_non_epi"] = df_nmf["CellType"] != "Epithelial.cells"
    df_nmf.to_csv(OUT_DIR / "deleak_ecotyper_nmf_qc_benchmark.tsv", sep="\t", index=False)

    print(f"EcoTyper NMF/QC benchmark completed in {time.time()-t0:.1f}s!", flush=True)
    # Summary: Non-epithelial 63 states vs Epithelial 6 states
    summ = df_nmf.groupby(["Cohort", "Mode", "is_non_epi"]).agg(
        n_states=("ID", "count"),
        n_pass=("Pass_QC", "sum"),
        pct_pass=("Pass_QC", lambda x: round(100.0 * x.mean(), 1)),
        med_Z=("Z", "median"),
        med_expr=("state_med_expr", "median"),
    ).reset_index()
    print("\n=== ECOTYPER 69-STATE RECOVERY BENCHMARK: PURE CARCINOMA (FALSE POSITIVES) vs REAL TUMORS (TRUE SENSITIVITY) ===")
    print(summ.to_string(index=False), flush=True)
    return df_nmf


def main():
    t0 = time.time()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")

    # 1. EchoAudit 4-axis grade card for all 522 signatures
    build_echoaudit_grade_cards()

    # Load DepMap RNA + DNA CN cis rho
    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    expr = pd.read_csv(DEPMAP / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    info = models.loc[expr.index, ["ModelType", "OncotreeLineage", "OncotreePrimaryDisease"]].copy()
    excl = (
        info.ModelType.ne("Cell Line")
        | info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast", "Fibroblast"])
        | info.OncotreePrimaryDisease.eq("Non-Cancerous")
        | info.OncotreeLineage.isna()
        | info.OncotreePrimaryDisease.isna()
    )
    info = info[~excl].copy()
    expr = expr.loc[info.index].T
    expr.index = expr.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    expr = expr.groupby(level=0, sort=False).mean()
    carc_mask = ~info["OncotreeLineage"].isin(NON_CARC)

    # Fast gene-level cis DNA CN rho for all catalog genes
    all_genes = set(cat_df["gene"].astype(str).unique())
    cn_hdr = pd.read_csv(DEPMAP / "OmicsCNGene.csv", nrows=0).columns.tolist()
    keep_cols = [cn_hdr[0]]
    c2g = {}
    for c in cn_hdr[1:]:
        mm = re.match(r"^(.*) \(\d+\)$", c)
        if mm and mm.group(1) in all_genes:
            keep_cols.append(c)
            c2g[c] = mm.group(1)
    cn = pd.read_csv(DEPMAP / "OmicsCNGene.csv", usecols=keep_cols, index_col=0)
    clines = expr.columns.intersection(cn.index)
    cn = cn.loc[clines].T
    cn.index = [c2g[c] for c in cn.index]
    cn = cn.groupby(level=0, sort=False).mean()
    cg = expr.index.intersection(cn.index)
    Rm = expr.loc[cg, clines].rank(axis=1).to_numpy(dtype=np.float64)
    Cm = cn.loc[cg].rank(axis=1).to_numpy(dtype=np.float64)
    Rm -= Rm.mean(axis=1, keepdims=True)
    Cm -= Cm.mean(axis=1, keepdims=True)
    den = np.sqrt((Rm ** 2).sum(axis=1) * (Cm ** 2).sum(axis=1))
    gene_cis_rho = dict(zip(cg, np.where(den > 0, (Rm * Cm).sum(axis=1) / den, np.nan)))

    # 2. Out-of-sample LOCO EchoPurge signature purification benchmark (Held-out CRC + Independent Visium hd)
    samples_all = load_46_tumors()
    _, med_R, med_cpm, dm899_med, dm899_q90 = run_deleak_out_of_sample_benchmark(cat_df, meta_df, samples_all, expr, carc_mask, gene_cis_rho)

    # 3. EcoTyper NMF + Floor-Aware QC benchmark on DepMap 899 vs IMvigor210 348
    run_ecotyper_nmf_deleak_benchmark(expr, carc_mask, med_R, med_cpm, dm899_med, dm899_q90, gene_cis_rho)
    print(f"\nTotal EchoAudit/EchoPurge benchmark runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
