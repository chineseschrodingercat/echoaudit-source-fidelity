"""Compare RNA scores with lineage protein panels in seven CPTAC cohorts.

For each signature, remove its genes from the protein panel before scoring.
The output retains per-cohort coverage and results for both weight exponents."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import io, sys, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split, build_training_reference
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig
from state_titration_and_residual_baseline import (
    PROLIF_GENES,
    EPI_RNA_GENES,
    zscore_sig_matrix,
    ols_residual,
)

CPTAC_DIR = ROOT / "temp" / "data" / "cptac"
TEMP_RES = ROOT / "temp" / "results"
TEMP_RES.mkdir(parents=True, exist_ok=True)
T_NM = (
    (ROOT / "manuscript_NM" / "tables")
    if (ROOT / "manuscript_NM" / "tables").exists()
    else (ROOT / "manuscript" / "tables")
)

# Canonical mass-spec detectable lineage & proliferation protein panels (excluding genes in S per signature!)
PROT_ANCHORS = {
    "T_NK": [
        "CD3D",
        "CD3E",
        "CD3G",
        "CD8A",
        "CD2",
        "LCK",
        "ZAP70",
        "GZMA",
        "GZMK",
        "NKG7",
        "PTPRC",
        "CORO1A",
        "CD247",
        "PRF1",
    ],
    "myeloid": [
        "CD68",
        "CD163",
        "CSF1R",
        "C1QA",
        "C1QB",
        "C1QC",
        "LYZ",
        "AIF1",
        "MRC1",
        "ITGAM",
        "MS4A6A",
        "TYROBP",
        "FCER1G",
        "CD14",
    ],
    "B": [
        "MS4A1",
        "CD79A",
        "CD79B",
        "MZB1",
        "JCHAIN",
        "IGHG1",
        "IGHG2",
        "IGHG3",
        "IGHG4",
        "IGKC",
        "IGLC2",
        "IGHM",
        "IGHA1",
        "CD19",
        "BLK",
        "BANK1",
        "TNFRSF17",
        "DERL3",
        "POU2AF1",
        "PIM2",
    ],
    "stroma": [
        "COL1A1",
        "COL1A2",
        "COL3A1",
        "COL6A3",
        "FAP",
        "POSTN",
        "DCN",
        "LUM",
        "FN1",
        "PECAM1",
        "VWF",
        "CDH5",
        "THY1",
        "BGN",
    ],
    "Neutrophil": [
        "MPO",
        "ELANE",
        "CTSG",
        "PRTN3",
        "AZU1",
        "S100A8",
        "S100A9",
        "S100A12",
        "LCN2",
        "MMP9",
        "CSF3R",
        "FCGR3B",
        "CAMP",
        "LTF",
    ],
    "epithelial": [
        "EPCAM",
        "KRT8",
        "KRT18",
        "KRT19",
        "CDH1",
        "TACSTD2",
        "KRT7",
        "CLDN4",
        "CLDN7",
        "ESRP1",
        "MUC1",
    ],
    "prolif": [
        "MKI67",
        "TOP2A",
        "CDK1",
        "CCNB1",
        "PCNA",
        "MCM2",
        "MCM4",
        "MCM6",
        "MCM7",
        "RFC4",
        "BIRC5",
        "AURKA",
        "TYMS",
        "KPNA2",
    ],
}

COHORT_SPECS = [
    (
        "BRCA",
        "brca_cptac_2020.tar.gz",
        "data_mrna_seq_fpkm.txt",
        "data_protein_quantification.txt",
        "Unseen",
    ),
    (
        "LUAD",
        "luad_cptac_2020.tar.gz",
        "data_mrna_seq_rpkm.txt",
        "data_protein_quantification.txt",
        "NSCLC",
    ),
    (
        "LUSC",
        "lusc_cptac_2021.tar.gz",
        "data_mrna_seq_fpkm.txt",
        "data_protein_quantification.txt",
        "NSCLC",
    ),
    (
        "COAD",
        "coad_cptac_2019.tar.gz",
        "data_mrna_seq_v2_rsem.txt",
        "data_protein_quantification.txt",
        "CRC",
    ),
    (
        "UCEC",
        "ucec_cptac_2020.tar.gz",
        "data_mrna_seq_rsem.txt",
        "data_protein_quantification.txt",
        "Unseen",
    ),
    (
        "PAAD",
        "paad_cptac_2021.tar.gz",
        "data_mrna_seq_v2_rsem.txt",
        "data_protein_quantification.txt",
        "Unseen",
    ),
    (
        "GBM",
        "gbm_cptac_2021.tar.gz",
        "data_mrna_seq_fpkm.txt",
        "data_protein_quantification.txt",
        "CNS_OOD",
    ),
]


def _read_tar_table(tar: tarfile.TarFile, suffix: str) -> pd.DataFrame:
    matches = [m for m in tar.getmembers() if m.name.endswith("/" + suffix) or m.name == suffix]
    if not matches:
        # fallback substring match
        matches = [
            m
            for m in tar.getmembers()
            if suffix.replace(".txt", "") in m.name
            and "zscores" not in m.name
            and "meta_" not in m.name
            and m.name.endswith(".txt")
        ]
    m = matches[0]
    raw = tar.extractfile(m).read()
    # Skip comment lines starting with '#'
    df = pd.read_table(io.BytesIO(raw), comment="#", low_memory=False)
    return df


def _clean_gene_matrix(df: pd.DataFrame, is_protein: bool = False) -> pd.DataFrame:
    # Find gene symbol column
    sym_col = None
    for cand in ["Hugo_Symbol", "Composite.Element.REF", "ENTITY_STABLE_ID", "Gene", "Symbol"]:
        if cand in df.columns:
            sym_col = cand
            break
    if sym_col is None:
        sym_col = df.columns[0]
    syms = df[sym_col].astype(str).str.split("|").str[0].str.strip()
    drop_cols = [c for c in [sym_col, "Entrez_Gene_Id", "Description", "NAME"] if c in df.columns]
    val_df = df.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce")
    val_df.index = syms
    val_df = val_df[(val_df.index != "") & (val_df.index != "nan") & val_df.index.notna()]
    # Collapse duplicate gene symbols by mean (prot) or sum/mean (RNA)
    val_df = val_df.groupby(val_df.index).mean()
    # For RNA: check if already log-scaled (negative values or max < 30); if linear (>=0 and max > 50), log2(x+1)
    if not is_protein:
        arr = val_df.to_numpy(dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        if len(fin) and np.nanmin(fin) >= -0.01 and np.nanpercentile(fin, 99) > 30.0:
            val_df = np.log2(val_df.clip(lower=0.0) + 1.0)
    return val_df


def load_cptac_cohort(name, tar_fn, rna_fn, prot_fn):
    with tarfile.open(CPTAC_DIR / tar_fn, "r:gz") as tar:
        df_rna_raw = _read_tar_table(tar, rna_fn)
        df_prot_raw = _read_tar_table(tar, prot_fn)
        try:
            df_samp = _read_tar_table(tar, "data_clinical_sample.txt")
        except Exception:
            df_samp = None
    rna = _clean_gene_matrix(df_rna_raw, is_protein=False)
    prot = _clean_gene_matrix(df_prot_raw, is_protein=True)

    # Restrict to primary tumor samples if clinical sample table specifies normal/tumor
    common = sorted(set(rna.columns) & set(prot.columns))
    if df_samp is not None and "SAMPLE_ID" in df_samp.columns:
        st_col = next(
            (
                c
                for c in df_samp.columns
                if "SAMPLE_TYPE" in c.upper() or "TISSUE_TYPE" in c.upper()
            ),
            None,
        )
        if st_col is not None:
            s_sub = df_samp.set_index("SAMPLE_ID")[st_col].astype(str).str.lower()
            tumor_ids = [
                s
                for s in common
                if (s not in s_sub.index)
                or ("normal" not in s_sub.loc[s] and "nat" not in s_sub.loc[s])
            ]
            if len(tumor_ids) >= 30:
                common = tumor_ids
    rna = rna[common]
    prot = prot[common]
    # Keep proteins quantified in >=50% of paired samples
    prot = prot[prot.notna().mean(axis=1) >= 0.50]
    rna = rna[rna.notna().mean(axis=1) >= 0.50]
    return rna, prot


def compute_prot_anchor(prot_df: pd.DataFrame, anchor_genes, exclude_set):
    avail = [g for g in anchor_genes if (g in prot_df.index) and (g not in exclude_set)]
    if len(avail) < 2:
        return None, 0
    sub = prot_df.loc[avail].to_numpy(dtype=np.float64)
    # z-score ignoring NaN per protein, then nanmean across proteins
    mu = np.nanmean(sub, axis=1, keepdims=True)
    sd = np.nanstd(sub, axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    z = (sub - mu) / sd
    return np.nanmean(z, axis=0), len(avail)


def safe_spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 15:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def main():
    t0 = time.time()
    print("CPTAC protein comparisons")

    # Load catalog & build training-only training references (Full 4-cancer, CRC-held-out, NSCLC-held-out)
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    s6_path = T_NM / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    s6 = pd.read_table(s6_path).set_index("sig_id")
    strict_sids = s6[
        s6["strict_cell_type"].astype(bool) & (s6["named_parent"] != "epithelial")
    ].index.tolist()
    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )

    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values()))
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)

    refs = {}
    for holdout_tag, excl in [
        ("Unseen", None),
        ("CNS_OOD", None),
        ("CRC", "CRC"),
        ("NSCLC", "NSCLC"),
    ]:
        if holdout_tag in refs:
            continue
        tr = {k: v for k, v in samples_all.items() if (excl is None or k[0] != excl)}
        ref_df, post, _ = build_training_posterior_table(
            tr, expr_dm, dm_train_ids, gene_cis_rho_train
        )
        refs[holdout_tag] = (ref_df, post["q90Env"])
    refs["CNS_OOD"] = refs["Unseen"]

    def purify_genes(raw_g, par, ref_df):
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        kept = []
        for g in raw_g:
            if g not in ref_df.index:
                continue
            r = ref_df.loc[g]
            if (
                (r["DepMapTrain_med_log2TPM"] < 1.0)
                and (r["DepMapTrain_q90_log2TPM"] < 3.0)
                and (r[f"R_{par}"] >= 2.0)
                and (r[f"CPM_{par}"] >= 2.0)
                and (r[f"MolShare_{par}"] >= mol_thr)
            ):
                kept.append(g)
        min_k = min(4, max(2, len(raw_g)))
        return kept if len(kept) >= min_k else []

    # Load all 7 CPTAC cohorts and audit
    rows = []
    cohort_stats = []
    for cname, tar_fn, rna_fn, prot_fn, hold_tag in COHORT_SPECS:
        tc = time.time()
        rna, prot = load_cptac_cohort(cname, tar_fn, rna_fn, prot_fn)
        n_s = rna.shape[1]
        # Check how many canonical proteins exist per compartment in this cohort
        prot_cov = {k: sum(g in prot.index for g in gs) for k, gs in PROT_ANCHORS.items()}
        cohort_stats.append((cname, n_s, rna.shape[0], prot.shape[0], prot_cov))
        print(
            f"  Loaded CPTAC-{cname:4s}: n={n_s:3d} paired tumors | RNA={rna.shape[0]:5d} genes, Prot={prot.shape[0]:5d} proteins | ProtAnchors={prot_cov} ({time.time() - tc:.1f}s)",
            flush=True,
        )

        # Build RNA purity + proliferation covariates for OLS residual baseline
        rna_mat = rna.fillna(0.0).to_numpy(dtype=np.float64)
        g2i = {g: i for i, g in enumerate(rna.index)}
        epi_idx = [g2i[g] for g in EPI_RNA_GENES if g in g2i]
        pro_idx = [g2i[g] for g in PROLIF_GENES if g in g2i]
        x_epi = zscore_sig_matrix(rna_mat, epi_idx) if len(epi_idx) >= 2 else np.zeros(n_s)
        x_pro = zscore_sig_matrix(rna_mat, pro_idx) if len(pro_idx) >= 2 else np.zeros(n_s)
        X_cov = np.column_stack([x_epi, x_pro])

        ref_df, post_map = refs[hold_tag]
        is_cns = cname == "GBM"

        for sid in strict_sids:
            par = str(s6.loc[sid, "named_parent"])
            grd = str(s6.loc[sid, "EchoAudit_Grade"])
            grd_short = (
                "Grade_A"
                if grd.startswith("GRADE_A")
                else (
                    "Grade_B"
                    if grd.startswith("GRADE_B")
                    else ("Grade_D" if grd.startswith("GRADE_D") else "Grade_C")
                )
            )
            was_dom = bool(s6.loc[sid, "cross_lineage_dominated_in_46t"])

            raw_g = sig_genes_raw.get(
                sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
            )
            avail_raw = [g for g in raw_g if g in g2i]
            if len(avail_raw) < 2:
                continue

            # Disjoint orthogonal mass-spec protein anchors
            excl = set(raw_g)
            p_par, n_par_p = compute_prot_anchor(prot, PROT_ANCHORS[par], excl)
            p_pro, _ = compute_prot_anchor(prot, PROT_ANCHORS["prolif"], excl)
            p_epi, _ = compute_prot_anchor(prot, PROT_ANCHORS["epithelial"], excl)
            if p_par is None:
                continue

            # Precompute all 6 compartment protein anchors for rank-1 protein attribution check
            p_all = {}
            for ln in ["T_NK", "myeloid", "B", "stroma", "Neutrophil", "epithelial"]:
                pv, _ = compute_prot_anchor(prot, PROT_ANCHORS[ln], excl)
                if pv is not None:
                    p_all[ln] = pv

            # 1) Raw RNA score
            idx_raw = [g2i[g] for g in avail_raw]
            s_raw = zscore_sig_matrix(rna_mat, idx_raw)
            # 2) Purity+Prolif OLS residual
            s_res = ols_residual(s_raw, X_cov)
            # 3) Hard EchoAudit purify
            pur_g = purify_genes(raw_g, par, ref_df)
            avail_pur = [g for g in pur_g if g in g2i]
            surv_hard = len(avail_pur) >= min(4, max(2, len(raw_g)))
            s_hard = zscore_sig_matrix(rna_mat, [g2i[g] for g in avail_pur]) if surv_hard else None
            # 4) Zero-threshold EchoAudit-Prob (q90Env, gamma=2 & 3)
            ws = post_map[par]
            wv = np.nan_to_num(
                np.array([float(ws.get(g, 0.0)) for g in avail_raw], dtype=np.float64), nan=0.0
            )
            s_p2 = weighted_zscore_sig(rna_mat, idx_raw, np.power(wv, 2.0))
            s_p3 = weighted_zscore_sig(rna_mat, idx_raw, np.power(wv, 3.0))

            def _eval(sc):
                if sc is None:
                    return np.nan, np.nan, np.nan, np.nan, np.nan
                r_p = safe_spearman(sc, p_par)
                # Preserve exact SIGNED Spearman rho for proliferation and epithelial proteins (never abs()!)
                r_pr = safe_spearman(sc, p_pro) if p_pro is not None else np.nan
                r_pr_abs = abs(r_pr) if np.isfinite(r_pr) else np.nan
                r_ep = safe_spearman(sc, p_epi) if p_epi is not None else np.nan
                # Protein rank-1 check: is named parent protein highest among all available compartments?
                r_map = {ln: safe_spearman(sc, pv) for ln, pv in p_all.items()}
                r_map = {k: v for k, v in r_map.items() if np.isfinite(v)}
                rk1 = (
                    float(max(r_map, key=r_map.get) == par)
                    if (par in r_map and len(r_map) >= 4)
                    else np.nan
                )
                return r_p, r_pr, r_pr_abs, r_ep, rk1

            rp_r, rpr_r, rpr_abs_r, rep_r, rk_r = _eval(s_raw)
            rp_o, rpr_o, _, rep_o, rk_o = _eval(s_res)
            rp_h, rpr_h, _, rep_h, rk_h = _eval(s_hard)
            rp_2, rpr_2, _, rep_2, rk_2 = _eval(s_p2)
            rp_3, rpr_3, _, rep_3, rk_3 = _eval(s_p3)

            rows.append(
                dict(
                    cohort=cname,
                    is_cns=is_cns,
                    sig_id=sid,
                    parent=par,
                    grade=grd_short,
                    was_dom=was_dom,
                    survived_hard=surv_hard,
                    n_prot_anchor=n_par_p,
                    protPar_Raw=rp_r,
                    protProlif_Raw=rpr_r,
                    protProlif_Abs_Raw=rpr_abs_r,
                    protEpi_Raw=rep_r,
                    protRk1_Raw=rk_r,
                    protPar_Resid=rp_o,
                    protProlif_Resid=rpr_o,
                    protRk1_Resid=rk_o,
                    protPar_Hard=rp_h,
                    protProlif_Hard=rpr_h,
                    protRk1_Hard=rk_h,
                    protPar_Prob2=rp_2,
                    protProlif_Prob2=rpr_2,
                    protRk1_Prob2=rk_2,
                    protPar_Prob3=rp_3,
                    protProlif_Prob3=rpr_3,
                    protRk1_Prob3=rk_3,
                )
            )

    df = pd.DataFrame(rows)
    df.to_csv(TEMP_RES / "c1_cptac_7cohorts_proteomics_long.tsv", sep="\t", index=False)
    df.to_csv(
        T_NM / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv",
        sep="\t",
        index=False,
    )
    tot_n = sum(x[1] for x in cohort_stats)
    carc_n = sum(x[1] for x in cohort_stats if x[0] != "GBM")
    print(
        f"\nTotal paired RNA + Mass-Spec Proteomics tumors: {tot_n} across 7 cancers ({carc_n} across 6 solid carcinomas + {tot_n - carc_n} CNS GBM)"
    )

    carc = df[~df["is_cns"]].copy()
    gbm = df[df["is_cns"]].copy()

    print("\nProtein agreement by source grade")
    g_sig = (
        carc.groupby(["sig_id", "grade", "parent"])
        .agg(
            protPar=("protPar_Raw", "median"),
            protProlif=("protProlif_Raw", "median"),
            protRk1=("protRk1_Raw", "mean"),
        )
        .reset_index()
    )
    for gr in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        sub = g_sig[g_sig["grade"] == gr]
        print(
            f"  {gr:8s} (n={len(sub):3d}): Named-Parent Prot rho={sub.protPar.median():.3f} | Prot Rank-1={100 * sub.protRk1.mean():5.1f}% | Mal.Prolif Prot |rho|={sub.protProlif.median():.3f}"
        )

    print("\nAgreement after changing the score")
    for lbl, sub in [
        ("Surviving matched (hard)", carc[carc["survived_hard"]]),
        ("Prev-dominated surviving", carc[carc["survived_hard"] & carc["was_dom"]]),
        ("ALL strict sigs (100% cov)", carc),
        ("ALL prev-dominated (100% cov)", carc[carc["was_dom"]]),
    ]:
        gs = sub.groupby("sig_id").median(numeric_only=True)
        print(f"  [{lbl:29s} | n={len(gs):3d} sigs]")
        for tag, col_p, col_r, col_pr in [
            ("Raw", "protPar_Raw", "protRk1_Raw", "protProlif_Raw"),
            ("Purity+Prolif Resid", "protPar_Resid", "protRk1_Resid", "protProlif_Resid"),
            ("EchoAudit Hard", "protPar_Hard", "protRk1_Hard", "protProlif_Hard"),
            ("EchoAudit-Prob(g2)", "protPar_Prob2", "protRk1_Prob2", "protProlif_Prob2"),
            ("EchoAudit-Prob(g3)", "protPar_Prob3", "protRk1_Prob3", "protProlif_Prob3"),
        ]:
            if gs[col_p].notna().sum() == 0:
                continue
            print(
                f"    {tag:20s}: ParentProt rho={gs[col_p].median():.3f} | ProtRank1={100 * gs[col_r].mean():5.1f}% | ProlifProt |rho|={gs[col_pr].median():.3f}"
            )

    print("\nProtein agreement by lineage")
    for par in ["T_NK", "myeloid", "B", "stroma", "Neutrophil"]:
        sub_s = (
            carc[(carc["parent"] == par) & carc["survived_hard"]]
            .groupby("sig_id")
            .median(numeric_only=True)
        )
        sub_a = carc[carc["parent"] == par].groupby("sig_id").median(numeric_only=True)
        print(
            f"  {par:11s} [Surv n={len(sub_s):2d}]: Raw={sub_s.protPar_Raw.median():.3f} -> Resid={sub_s.protPar_Resid.median():.3f} | Hard={sub_s.protPar_Hard.median():.3f} | Prob3={sub_s.protPar_Prob3.median():.3f}  ||  [ALL n={len(sub_a):3d}]: Raw={sub_a.protPar_Raw.median():.3f} -> Prob3={sub_a.protPar_Prob3.median():.3f}"
        )

    print("\nResults by cancer type")
    for cname, _, _, _, _ in COHORT_SPECS:
        sub_c = df[(df["cohort"] == cname) & df["survived_hard"]]
        sub_d = df[(df["cohort"] == cname) & df["survived_hard"] & df["was_dom"]]
        print(
            f"  CPTAC-{cname:4s} [All surv n={len(sub_c):3d}]: Raw={sub_c.protPar_Raw.median():.3f} -> Resid={sub_c.protPar_Resid.median():.3f} | Hard={sub_c.protPar_Hard.median():.3f} | Prob3={sub_c.protPar_Prob3.median():.3f}  ||  [Dom n={len(sub_d):2d}]: Raw={sub_d.protPar_Raw.median():.3f} -> Hard={sub_d.protPar_Hard.median():.3f} | Prob3={sub_d.protPar_Prob3.median():.3f}"
        )

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
