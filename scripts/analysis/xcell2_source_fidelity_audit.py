"""Calculate xCell reference scores before and after spillover compensation."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, DATA, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parent))

EXP_DIR = DATA / "deconvolution_tools" / "xcell2_exported"
OUT = RESULTS / "v6_2_final"
OUT.mkdir(parents=True, exist_ok=True)

from echoaudit_benchmark import (
    DATA,
    DEPMAP,
    NON_CARC,
    LINEAGES,
    shapley_shares_fast,
    load_46_tumors,
)
from echopurge_loco_ablation import load_depmap_split

# A priori broad-compartment mapping matching manuscript 6-compartment schema
CT_MAP_PANCANCER = {
    "B cell": "B",
    "plasmablast": "B",
    "CD4-positive, alpha-beta T cell": "T_NK",
    "CD8-positive, alpha-beta T cell": "T_NK",
    "Exhausted CD8+ T cells": "T_NK",
    "effector memory CD4-positive, alpha-beta T cell": "T_NK",
    "effector memory CD8-positive, alpha-beta T cell": "T_NK",
    "naive thymus-derived CD4-positive, alpha-beta T cell": "T_NK",
    "naive thymus-derived CD8-positive, alpha-beta T cell": "T_NK",
    "natural killer cell": "T_NK",
    "regulatory T cell": "T_NK",
    "Cancer Associated Fibroblasts": "stroma",
    "endothelial cell": "stroma",
    "fibroblast": "stroma",
    "smooth muscle cell": "stroma",
    "conventional dendritic cell": "myeloid",
    "dendritic cell": "myeloid",
    "macrophage": "myeloid",
    "mast cell": "myeloid",
    "monocyte": "myeloid",
    "plasmacytoid dendritic cell, human": "myeloid",
    "epithelial cell": "epithelial",
    "malignant cell": "epithelial",
    "glial cell": "EXEMPT",
    "oligodendrocyte": "EXEMPT",
}

CT_MAP_TMECOMP = {
    "B cell": "B",
    "Non plasma B cell": "B",
    "plasma cell": "B",
    "CD4-positive, alpha-beta T cell": "T_NK",
    "CD8-positive, alpha-beta T cell": "T_NK",
    "CD8+ T cell PD1 high": "T_NK",
    "CD8+ T cell PD1 low": "T_NK",
    "T cell": "T_NK",
    "T follicular helper cell": "T_NK",
    "T-helper 1 cell": "T_NK",
    "T-helper 2 cell": "T_NK",
    "T-helper 17 cell": "T_NK",
    "gamma-delta T cell": "T_NK",
    "helper T cell": "T_NK",
    "natural killer cell": "T_NK",
    "regulatory T cell": "T_NK",
    "endothelial cell": "stroma",
    "fibroblast": "stroma",
    "alternatively activated macrophage": "myeloid",
    "inflammatory macrophage": "myeloid",
    "macrophage": "myeloid",
    "monocyte": "myeloid",
    "myeloid cell": "myeloid",
    "neutrophil": "Neutrophil",
    "malignant cell": "epithelial",
}

CT_MAP_BP = {
    "naive B cell": "B",
    "memory B cell": "B",
    "class switched memory B cell": "B",
    "plasma cell": "B",
    "CD4-positive, alpha-beta T cell": "T_NK",
    "regulatory T cell": "T_NK",
    "central memory CD4-positive, alpha-beta T cell": "T_NK",
    "effector memory CD4-positive, alpha-beta T cell": "T_NK",
    "CD8-positive, alpha-beta T cell": "T_NK",
    "central memory CD8-positive, alpha-beta T cell": "T_NK",
    "effector memory CD8-positive, alpha-beta T cell": "T_NK",
    "natural killer cell": "T_NK",
    "monocyte": "myeloid",
    "macrophage": "myeloid",
    "inflammatory macrophage": "myeloid",
    "alternatively activated macrophage": "myeloid",
    "dendritic cell": "myeloid",
    "eosinophil": "myeloid",
    "neutrophil": "Neutrophil",
    "endothelial cell": "stroma",
    "microvascular endothelial cell": "stroma",
    "fibroblast": "stroma",
    "pericyte": "stroma",
    "smooth muscle cell": "stroma",
    "epithelial cell": "epithelial",
}


def load_xcell2_ref(ref_name):
    sig_df = pd.read_table(EXP_DIR / f"{ref_name}_signatures.tsv")
    genes_used = [
        line.strip()
        for line in open(EXP_DIR / f"{ref_name}_genes_used.txt", encoding="utf-8")
        if line.strip()
    ]
    params = pd.read_table(EXP_DIR / f"{ref_name}_params.tsv").set_index("celltype")
    spill = pd.read_table(EXP_DIR / f"{ref_name}_spill_mat.tsv", index_col=0)
    # Build subsig dict: ct -> list of gene arrays
    ct_subsigs = {}
    for (ct, sn), grp in sig_df.groupby(["celltype", "subsig"], sort=False):
        ct_subsigs.setdefault(ct, []).append(grp["gene"].astype(str).tolist())
    # Also build core signature per CT (genes appearing in >=25% of sub-sigs, or union)
    ct_core = {}
    ct_union = {}
    for ct, slist in ct_subsigs.items():
        n_s = len(slist)
        freq = {}
        for gs in slist:
            for g in set(gs):
                freq[g] = freq.get(g, 0) + 1
        union_g = sorted(freq.keys())
        core_g = [
            g
            for g, c in sorted(freq.items(), key=lambda x: (-x[1], x[0]))
            if c >= max(2, int(0.25 * n_s))
        ]
        if len(core_g) < 10:
            core_g = [g for g, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:50]]
        ct_union[ct] = union_g
        ct_core[ct] = core_g
    return dict(
        name=ref_name,
        subsigs=ct_subsigs,
        core=ct_core,
        union=ct_union,
        genes_used=genes_used,
        params=params,
        spill=spill,
    )


def run_xcell2_analysis(mix_df, ref_obj, spillover=True, spillover_alpha=0.5):
    """Exact line-for-line port of AlmogAngel/xCell2 R/xCell2Analysis.R:
      1. Intersect mix rows with ref_obj['genes_used']
      2. Column-wise ascending average ranks (singscore::rankGenes tiesMethod='average')
      3. Per-subsig singscore::simpleScore(centerScore=FALSE): (mean(rank[sig]) - (m+1)/2) / (N - m)
      4. Average across sub-signatures per cell type -> raw_df
      5. Linear transform: ((res^(1/b)) / a) * m, then subtract min across cohort
      6. Spillover correction via NNLS: spillMat = spill * alpha, diag=1, min ||spillMat @ s - x||^2 s.t. s>=0
    Returns (raw_df, transformed_df, corrected_df).
    """
    shared = [g for g in ref_obj["genes_used"] if g in mix_df.index]
    N = len(shared)
    X = mix_df.loc[shared].to_numpy(dtype=np.float64)  # (N, S)
    S = X.shape[1]
    g2i = {g: i for i, g in enumerate(shared)}

    # Column-wise average ranks 1..N
    R = np.empty_like(X, dtype=np.float64)
    for j in range(S):
        R[:, j] = rankdata(X[:, j], method="average")

    cts = list(ref_obj["subsigs"].keys())
    raw = np.zeros((len(cts), S), dtype=np.float64)
    for ci, ct in enumerate(cts):
        s_scores = []
        for gs in ref_obj["subsigs"][ct]:
            idxs = [g2i[g] for g in gs if g in g2i]
            m = len(idxs)
            if m == 0 or m >= N:
                continue
            mean_r = R[idxs, :].mean(axis=0)
            sc = (mean_r - 0.5 * (m + 1.0)) / float(N - m)
            s_scores.append(sc)
        if s_scores:
            raw[ci] = np.mean(s_scores, axis=0)

    raw_df = pd.DataFrame(raw, index=cts, columns=mix_df.columns)

    # Linear transformation + cohort min-shift (exact lines 234-250 of xCell2Analysis.R)
    trans = np.zeros_like(raw)
    params = ref_obj["params"]
    for ci, ct in enumerate(cts):
        if ct not in params.index:
            trans[ci] = raw[ci]
            continue
        a = float(params.loc[ct, "a"])
        b = float(params.loc[ct, "b"])
        m = float(params.loc[ct, "m"])
        v = np.maximum(raw[ci], 0.0)
        v = (np.power(v, 1.0 / b) / a) * m
        v = v - np.min(v)
        trans[ci] = np.round(v, 5)
    trans_df = pd.DataFrame(trans, index=cts, columns=mix_df.columns)

    if not spillover:
        return raw_df, trans_df, trans_df.copy()

    spill = ref_obj["spill"]
    rows = [ct for ct in cts if ct in spill.index and ct in spill.columns]
    K_mat = spill.loc[rows, rows].to_numpy(dtype=np.float64) * float(spillover_alpha)
    np.fill_diagonal(K_mat, 1.0)
    T_sub = trans_df.loc[rows].to_numpy(dtype=np.float64)
    corr = np.zeros_like(T_sub)
    for j in range(S):
        sol, _ = nnls(K_mat, T_sub[:, j])
        corr[:, j] = np.maximum(sol, 0.0)
    corr_df = pd.DataFrame(corr, index=rows, columns=mix_df.columns)
    return raw_df, trans_df, corr_df


def audit_ref_gene_sets(
    ref_obj,
    ct_map,
    samples_46,
    expr_dm,
    dm_carc899_ids,
    gene_cis_rho_all,
    unseen54_cache,
    xenium_df_map=None,
):
    """Run exact EchoAudit 4-axis gene-set source-fidelity audit on each xCell 2.0 cell type
    (evaluating BOTH core consensus gene sets [>=25% subsig freq] and full union gene sets).
    """
    rows = []
    # Pre-index 46 tumors
    s46_list = []
    for k, (gi, mat, lsum) in sorted(samples_46.items()):
        s46_list.append((k[0], k[1], gi, {g: i for i, g in enumerate(gi)}, mat, lsum))

    dm899 = expr_dm.loc[:, dm_carc899_ids]
    dm899_med = dm899.median(axis=1).to_dict()

    for ct, par in ct_map.items():
        if ct not in ref_obj["subsigs"]:
            continue
        for set_type, glist in [
            ("Core_25pct", ref_obj["core"][ct]),
            ("Union_All", ref_obj["union"][ct]),
        ]:
            if par == "EXEMPT":
                continue
            pi = LINEAGES.index(par)
            shaps, Rs, mols, leads = [], [], [], []
            for co, pat, gi, g2i, mat, lsum in s46_list:
                idxs = sorted(set(g2i[g] for g in glist if g in g2i))
                if len(idxs) < 2 or lsum[pi] <= 0:
                    continue
                ia = np.array(idxs, dtype=np.int64)
                sh = shapley_shares_fast(mat, ia)
                shaps.append(100.0 * sh[pi])
                leads.append(int(np.argmax(sh) == pi))
                # molecular share & R
                mol_p = mat[pi, ia].sum()
                mol_o = mat[:, ia].sum() - mol_p
                tot_o = lsum.sum() - lsum[pi]
                if mol_p + mol_o > 0 and tot_o > 0:
                    mols.append(100.0 * mol_p / (mol_p + mol_o))
                    cpm_p = mol_p / lsum[pi] * 1e6
                    cpm_o = mol_o / tot_o * 1e6
                    Rs.append((cpm_p + 0.5) / (cpm_o + 0.5))
            # DepMap 899 pure carcinoma expression & cis DNA-CN
            dm_vals = [dm899_med[g] for g in glist if g in dm899_med]
            dm_med = float(np.median(dm_vals)) if dm_vals else np.nan
            cn_vals = [
                gene_cis_rho_all[g]
                for g in glist
                if g in gene_cis_rho_all and np.isfinite(gene_cis_rho_all[g])
            ]
            cn_med = float(np.median(cn_vals)) if cn_vals else np.nan

            med_sh = float(np.median(shaps)) if shaps else np.nan
            med_R = float(np.median(Rs)) if Rs else np.nan
            med_mol = float(np.median(mols)) if mols else np.nan
            lead_pct = float(100.0 * np.mean(leads)) if leads else np.nan
            # Non-parent dominated? Check median Shapley of every compartment
            comp_sh = {ln: [] for ln in LINEAGES}
            for co, pat, gi, g2i, mat, lsum in s46_list:
                idxs = sorted(set(g2i[g] for g in glist if g in g2i))
                if len(idxs) < 2 or lsum[pi] <= 0:
                    continue
                sh = shapley_shares_fast(mat, np.array(idxs, dtype=np.int64))
                for li, ln in enumerate(LINEAGES):
                    comp_sh[ln].append(100.0 * sh[li])
            med_by_c = {ln: float(np.median(v)) for ln, v in comp_sh.items() if v}
            top_c = max(med_by_c, key=med_by_c.get) if med_by_c else "NA"
            dom = top_c != par

            # Deterministic EchoAudit Grade
            if np.isfinite(cn_med) and cn_med >= 0.35:
                grade = "D"
            elif dom and (par != "epithelial") and np.isfinite(dm_med) and dm_med >= 1.5:
                grade = "C_cancer"
            elif dom:
                grade = "C_cross"
            elif (par != "epithelial") and (
                (med_sh < 40.0) or (med_R < 10.0) or (np.isfinite(dm_med) and dm_med >= 1.0)
            ):
                grade = "B"
            else:
                grade = "A"

            rows.append(
                dict(
                    Ref=ref_obj["name"],
                    SetType=set_type,
                    CellType=ct,
                    NamedParent=par,
                    N_Genes=len(glist),
                    Med_Shapley_pct=round(med_sh, 1),
                    Top_Shapley_Comp=top_c,
                    Top_Comp_Shapley_pct=round(med_by_c.get(top_c, np.nan), 1),
                    CrossLineage_Dom=dom,
                    Parent_Lead_Tumors_pct=round(lead_pct, 1),
                    Med_R=round(med_R, 2),
                    Med_MolShare_pct=round(med_mol, 1),
                    DepMap899_Med_log2TPM=round(dm_med, 2),
                    Cis_DNACN_Med_rho=round(cn_med, 3),
                    EchoAudit_Grade=grade,
                )
            )
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    print("xCell 2.0 source assessment")

    refs = {
        "PanCancer": (load_xcell2_ref("PanCancer"), CT_MAP_PANCANCER),
        "TMECompendium": (load_xcell2_ref("TMECompendium"), CT_MAP_TMECOMP),
        "BlueprintEncode": (load_xcell2_ref("BlueprintEncode"), CT_MAP_BP),
    }

    # Collect universe of genes
    all_genes = set()
    for r_obj, _ in refs.values():
        all_genes.update(r_obj["genes_used"])
        for gs in r_obj["union"].values():
            all_genes.update(gs)

    samples_46 = load_46_tumors()
    expr_dm, dm_train_ids, dm_test_ids, _, gene_cis_rho_all = load_depmap_split(all_genes, seed=42)
    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    carc899_ids = [
        c
        for c in expr_dm.columns
        if c in models.index and models.loc[c, "OncotreeLineage"] not in NON_CARC
    ]

    # Four-Axis EchoAudit Source-Fidelity Grading of xCell 2.0 Gene Sets
    print("\nReference grades", flush=True)
    audit_dfs = []
    for rname, (robj, cmap) in refs.items():
        df_a = audit_ref_gene_sets(
            robj, cmap, samples_46, expr_dm, carc899_ids, gene_cis_rho_all, None
        )
        audit_dfs.append(df_a)
    df_audit = pd.concat(audit_dfs, ignore_index=True)
    df_audit.to_csv(OUT / "xcell2_4axis_source_fidelity_audit.tsv", sep="\t", index=False)

    for stype in ["Core_25pct", "Union_All"]:
        print(f"\nSUMMARY BY REFERENCE ({stype}, Non-Epithelial Strict TME Cell Types)")
        sub = df_audit[(df_audit["SetType"] == stype) & (df_audit["NamedParent"] != "epithelial")]
        for rname, grp in sub.groupby("Ref", sort=False):
            n = len(grp)
            n_fail = int(grp["CrossLineage_Dom"].sum())
            n_A = int((grp["EchoAudit_Grade"] == "A").sum())
            n_B = int((grp["EchoAudit_Grade"] == "B").sum())
            n_C = int(grp["EchoAudit_Grade"].str.startswith("C").sum())
            n_D = int((grp["EchoAudit_Grade"] == "D").sum())
            print(
                f"  {rname:16s} (n={n:2d}): Fail(C/D)={n_fail}/{n} ({100 * n_fail / n:4.1f}%) | "
                f"Grades A={n_A} B={n_B} C={n_C} D={n_D} | "
                f"Med Shapley={grp['Med_Shapley_pct'].median():.1f}% | Med R={grp['Med_R'].median():.2f}x | "
                f"DepMap899 med={grp['DepMap899_Med_log2TPM'].median():.2f}"
            )

    print("\nPanCancer and TME estimates by cell type")
    sub_show = df_audit[
        (df_audit["SetType"] == "Core_25pct")
        & (df_audit["Ref"].isin(["PanCancer", "TMECompendium"]))
    ]
    print(
        sub_show[
            [
                "Ref",
                "CellType",
                "NamedParent",
                "N_Genes",
                "Med_Shapley_pct",
                "Top_Shapley_Comp",
                "Med_R",
                "DepMap899_Med_log2TPM",
                "EchoAudit_Grade",
            ]
        ].to_string(index=False)
    )

    # Exact xCell2Analysis Algorithm Benchmark across Real Cohorts & Negative Controls
    print("\nScores and spillover correction", flush=True)

    # 2A: 46 Discovery Primary Tumors (bulk pseudobulk TPM/CPM)
    common_46 = sorted(set.intersection(*(set(v[0]) for v in samples_46.values())))
    gidx_46 = pd.Index(common_46)
    all_keys = sorted(samples_46.keys())
    cols_46 = [f"{k[0]}::{k[1]}" for k in all_keys]
    bulk46_cpm = np.zeros((len(common_46), len(all_keys)), dtype=np.float64)
    true_frac46 = {ln: np.zeros(len(all_keys)) for ln in LINEAGES[:6]}
    for ti, k in enumerate(all_keys):
        gi, mat, lsum = samples_46[k]
        m_sub = mat[:, gi.get_indexer(gidx_46)]
        b = m_sub.sum(axis=0)
        bulk46_cpm[:, ti] = b / max(b.sum(), 1.0) * 1e6
        tot6 = lsum[:6].sum()
        for li, ln in enumerate(LINEAGES[:6]):
            true_frac46[ln][ti] = lsum[li] / max(tot6, 1.0)
    mix46_df = pd.DataFrame(bulk46_cpm, index=common_46, columns=cols_46)

    # 2B: Wu 2021 Breast 24 real Matched Bulk RNA-seq (zero pseudobulk!)
    wu_bulk_path = (
        DATA / "unseen_scrna" / "wu_breast_gse176078" / "wu_breast_24_real_bulk_tpm.tsv.gz"
    )
    wu_frac_path = DATA / "unseen_scrna" / "wu_breast_gse176078" / "wu_breast_26_sc_fractions.tsv"
    # Check actual local path for Wu 24 real bulk
    wu_files = (
        list(ROOT.rglob("*Wu*bulk*"))
        + list(ROOT.rglob("*wu*bulk*"))
        + list(ROOT.rglob("*GSE176078*"))
    )
    print("Local Wu24 files found:", [str(p.relative_to(ROOT)) for p in wu_files[:10]], flush=True)

    # 2C: IMvigor210 (n=348, CD8 IHC n=284)
    imv_raw = (
        pd.read_table(DATA / "clinical_bulk" / "IMvigor_package_counts.tsv.gz")
        .dropna(subset=["symbol"])
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    imv_cnt = imv_raw.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_cpm = imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6
    imv_clin = pd.read_table(DATA / "clinical_bulk" / "imvigor_cds_clinical.tsv")
    id_col = [
        c
        for c in imv_clin.columns
        if "sample" in c.lower() or "id" in c.lower() or c == imv_clin.columns[0]
    ][0]
    imv_clin = imv_clin.set_index(id_col)
    imm_col = [c for c in imv_clin.columns if "phenotype" in c.lower() or "immune" in c.lower()][0]

    # 2D: Zero-TME Negative Controls: DepMap 899 pure carcinoma (TPM) + Lee 2018 28 passaged PDOs + 8 parental bladder tumors
    dm899_tpm = np.maximum(np.power(2.0, expr_dm.loc[:, carc899_ids]) - 1.0, 0.0)
    pdo_df = pd.read_table(
        DATA / "pdo_real_bulk" / "Lee2018_GSE103990_normcounts.txt.gz", index_col=0
    )
    # Identify passaged PDOs vs parental tumors (same logic as pdo_real_bulk_negative_control.py)
    pdo_cols = [
        c
        for c in pdo_df.columns
        if "P" in str(c) and not str(c).endswith("P0") and "T" not in str(c).split("_")[-1]
    ]
    par_cols = [
        c
        for c in pdo_df.columns
        if str(c).endswith("Tumor") or "primary" in str(c).lower() or "_T" in str(c)
    ]
    print(
        f"PDO table shape: {pdo_df.shape}, sample cols preview: {list(pdo_df.columns[:12])}",
        flush=True,
    )

    # Run xCell2Analysis on 46 primary tumors, IMvigor210, DepMap 899, and PDO+Parental combined
    bench_46_rows = []
    ihc_rows = []
    neg_rows = []
    for rname, (robj, cmap) in refs.items():
        # 46 tumors
        raw46, tr46, cor46 = run_xcell2_analysis(
            mix46_df, robj, spillover=True, spillover_alpha=0.5
        )
        for ct, par in cmap.items():
            if par in ("EXEMPT", "epithelial") or ct not in cor46.index:
                continue
            y_par = true_frac46[par]
            y_epi = true_frac46["epithelial"]
            for mode_lbl, df_m in [("xCell2_RawSingscore", raw46), ("xCell2_FullSpillover", cor46)]:
                v = df_m.loc[ct].to_numpy(dtype=np.float64)
                r_par = float(spearmanr(v, y_par).statistic) if np.std(v) > 1e-9 else np.nan
                r_epi = float(spearmanr(v, y_epi).statistic) if np.std(v) > 1e-9 else np.nan
                bench_46_rows.append(
                    dict(
                        Ref=rname,
                        Mode=mode_lbl,
                        CellType=ct,
                        NamedParent=par,
                        Parent_Frac_rho=round(r_par, 4),
                        Epi_Leak_rho=round(r_epi, 4),
                        Abs_Epi_Leak=round(abs(r_epi), 4),
                    )
                )

        # IMvigor210 CD8 IHC
        raw_imv, _, cor_imv = run_xcell2_analysis(
            imv_cpm, robj, spillover=True, spillover_alpha=0.5
        )
        common_imv = [c for c in imv_cpm.columns if c in imv_clin.index]
        phen = imv_clin.loc[common_imv, imm_col].astype(str)
        m_ivd = phen.isin(["inflamed", "desert"])
        y_ivd = (phen[m_ivd] == "inflamed").astype(int).to_numpy()
        s_ivd = phen[m_ivd].index.tolist()
        m_ivn = phen.isin(["inflamed", "excluded", "desert"])
        y_ivn = (phen[m_ivn] == "inflamed").astype(int).to_numpy()
        s_ivn = phen[m_ivn].index.tolist()
        for ct in cor_imv.index:
            if (
                "cd8" in ct.lower()
                or "t cell" in ct.lower()
                or "exhausted" in ct.lower()
                or "killer" in ct.lower()
            ):
                for mode_lbl, df_m in [
                    ("xCell2_RawSingscore", raw_imv),
                    ("xCell2_FullSpillover", cor_imv),
                ]:
                    auc_d = roc_auc_score(y_ivd, df_m.loc[ct, s_ivd].to_numpy())
                    auc_n = roc_auc_score(y_ivn, df_m.loc[ct, s_ivn].to_numpy())
                    ihc_rows.append(
                        dict(
                            Ref=rname,
                            Mode=mode_lbl,
                            CellType=ct,
                            CD8_IHC_InfVsDes_AUROC=round(float(auc_d), 4),
                            CD8_IHC_InfVsNonInf_AUROC=round(float(auc_n), 4),
                        )
                    )

        # DepMap 899 zero-TME negative control (evaluate BOTH DepMap-only AND DepMap+IMvigor210 pooled so min-shift is fair!)
        raw_dm, tr_dm, cor_dm = run_xcell2_analysis(
            dm899_tpm, robj, spillover=True, spillover_alpha=0.5
        )
        # Also pooled DepMap(100) + IMvigor210(100) so min-shift has true positive & negative dynamic range
        comb_genes = dm899_tpm.index.intersection(imv_cpm.index)
        dm100_c = list(dm899_tpm.columns[:100])
        imv100_c = list(imv_cpm.columns[:100])
        comb_df = pd.concat(
            [dm899_tpm.loc[comb_genes, dm100_c], imv_cpm.loc[comb_genes, imv100_c]], axis=1
        )
        _, _, cor_comb = run_xcell2_analysis(comb_df, robj, spillover=True, spillover_alpha=0.5)
        for ct, par in cmap.items():
            if par in ("EXEMPT", "epithelial") or ct not in cor_dm.index:
                continue
            v_dm_only = cor_dm.loc[ct].to_numpy()
            v_dm_pool = cor_comb.loc[ct, dm100_c].to_numpy()
            v_imv_pool = cor_comb.loc[ct, imv100_c].to_numpy()
            neg_rows.append(
                dict(
                    Ref=rname,
                    CellType=ct,
                    NamedParent=par,
                    DepMap899_RawSingscore_Med=round(float(raw_dm.loc[ct].median()), 4),
                    DepMap899_Alone_Full_Med=round(float(np.median(v_dm_only)), 4),
                    DepMap899_Alone_Pct_GT005=round(100.0 * float((v_dm_only > 0.05).mean()), 1),
                    Pooled_DepMap100_Med=round(float(np.median(v_dm_pool)), 4),
                    Pooled_IMvigor100_Med=round(float(np.median(v_imv_pool)), 4),
                    Pooled_AUROC_IMv_vs_DepMap=round(
                        float(
                            roc_auc_score(
                                np.r_[np.zeros(len(dm100_c)), np.ones(len(imv100_c))],
                                np.r_[v_dm_pool, v_imv_pool],
                            )
                        ),
                        4,
                    ),
                )
            )

    df_b46 = pd.DataFrame(bench_46_rows)
    df_ihc = pd.DataFrame(ihc_rows)
    df_neg = pd.DataFrame(neg_rows)
    df_b46.to_csv(OUT / "xcell2_46tumors_parent_and_leakage.tsv", sep="\t", index=False)
    df_ihc.to_csv(OUT / "xcell2_imvigor210_cd8_ihc.tsv", sep="\t", index=False)
    df_neg.to_csv(OUT / "xcell2_depmap_negative_control.tsv", sep="\t", index=False)

    print("\nParent fractions across biopsies")
    print(
        df_b46.groupby(["Ref", "Mode"])[["Parent_Frac_rho", "Abs_Epi_Leak"]]
        .median()
        .round(3)
        .to_string()
    )

    print("\nCD8 immunohistochemistry in IMvigor210")
    cd8_sub = df_ihc[df_ihc["CellType"].str.lower().str.contains("cd8")]
    print(
        cd8_sub.sort_values(
            ["Ref", "Mode", "CD8_IHC_InfVsDes_AUROC"], ascending=[True, True, False]
        ).to_string(index=False)
    )

    print("\nDepMap cell lines as negative controls")
    print(
        df_neg.groupby("Ref")[
            [
                "DepMap899_RawSingscore_Med",
                "DepMap899_Alone_Full_Med",
                "DepMap899_Alone_Pct_GT005",
                "Pooled_DepMap100_Med",
                "Pooled_IMvigor100_Med",
                "Pooled_AUROC_IMv_vs_DepMap",
            ]
        ]
        .median()
        .round(3)
        .to_string()
    )

    print(f"\nDONE EXP2 PART 1-2 in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
