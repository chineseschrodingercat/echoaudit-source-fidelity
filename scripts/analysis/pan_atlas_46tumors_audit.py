"""Compute multi-lineage Shapley ownership, parent enrichment ratios, and
DepMap pure-cancer expression across 522 published signatures and official TIDE.
"""

from pathlib import Path
from math import comb
import gzip
import re
import time
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr, pearsonr


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
SC_DIR = DATA / "sc_4cancer"
DEPMAP = DATA / "depmap_24q4"
TIDE_DIR = DATA / "signatures/classic_bulk_immune/tide_2018/tidepy/data"
XCELL_K = DATA / "signatures/exported_from_r/xcell_spillover_K.tsv"
CAT_DIR = ROOT / "results/expanded_atlas"
CAT_DIR.mkdir(parents=True, exist_ok=True)

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
NON_CARC = {
    "Soft Tissue",
    "Bone",
    "CNS/Brain",
    "Peripheral Nervous System",
    "Skin",
    "Eye",
    "Pleura",
    "Other",
}
MESENCHYMAL = {"Soft Tissue", "Bone", "Skin", "CNS/Brain", "Peripheral Nervous System"}
CARC_EPI = {
    "Lung",
    "Bowel",
    "Breast",
    "Ovary/Fallopian Tube",
    "Pancreas",
    "Esophagus/Stomach",
    "Head and Neck",
    "Kidney",
    "Liver",
    "Bladder/Urinary Tract",
    "Uterus",
    "Biliary Tract",
    "Prostate",
    "Cervix",
    "Thyroid",
}

BLADDER_MARKERS = {
    "Neutrophil": "FCGR3B CSF3R CEACAM8 CXCR2".split(),
    "Epithelial": "EPCAM KRT8 KRT18 KRT19".split(),
    "Myeloid": "LST1 CTSS TYROBP FCER1G".split(),
    "T/NK": "CD3D CD3E NKG7 KLRD1".split(),
    "B/plasma": "CD79A CD79B MS4A1 MZB1".split(),
    "Endothelial": "PECAM1 VWF CLDN5 EMCN".split(),
    "Stromal": "COL1A1 COL1A2 DCN LUM".split(),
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
        len(indices)
        + 1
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
    # CRC (11) & NSCLC (5)
    npz = np.load(SC_DIR / "lineage_profiles.npz")
    gene_index = pd.Index(npz["genes"].astype(str))
    keys = pd.DataFrame(npz["keys"], columns=["cohort", "patient", "tissue", "lineage"])
    counts_all = npz["counts"]
    for (co, pat, tis), grp in keys[keys.tissue == "tumor"].groupby(
        ["cohort", "patient", "tissue"]
    ):
        mat = (
            pd.DataFrame(counts_all[grp.index], index=grp.lineage)
            .reindex(LINEAGES, fill_value=0)
            .to_numpy(dtype=float)
        )
        samples[(co, str(pat))] = (gene_index, mat, mat.sum(axis=1))

    # Melanoma pretreatment (22)
    pb = pd.read_table(SC_DIR / "melanoma_BT_lineage_pseudobulk.tsv.gz", index_col=0)
    mel_genes = pd.Index(pb.index.astype(str))
    mel_map = {
        "Neutrophil": "Neutrophil",
        "Myeloid": "myeloid",
        "Malignant": "epithelial",
        "T/NK": "T_NK",
        "B/plasma": "B",
        "Stromal": "stroma",
        "Endothelial": "stroma",
        "Conflicting": "other",
        "Unassigned": "other",
    }
    for pat in sorted(set(c.split("__")[0] for c in pb.columns)):
        mat = np.zeros((_N, len(mel_genes)), dtype=float)
        for col in pb.columns:
            p0, l0 = col.split("__", 1)
            if p0 == pat:
                mat[LINEAGES.index(mel_map[l0])] += pb[col].to_numpy(dtype=float)
        samples[("Melanoma", str(pat))] = (mel_genes, mat, mat.sum(axis=1))

    # Bladder pretreatment (8)
    bl_map = {
        "Neutrophil": "Neutrophil",
        "Myeloid": "myeloid",
        "Epithelial": "epithelial",
        "T/NK": "T_NK",
        "B/plasma": "B",
        "Stromal": "stroma",
        "Endothelial": "stroma",
        "Conflicting": "other",
        "Unassigned": "other",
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
            marker_counts.append(np.asarray((m_sub[offset : offset + k] > 0).sum(axis=0)).ravel())
            offset += k
        mc = np.column_stack(marker_counts)
        gates = mc >= 2
        gates[gates[:, 0], 2] = False
        n_hit = gates.sum(axis=1)
        labels = np.where(
            n_hit == 1,
            np.array(list(BLADDER_MARKERS))[gates.argmax(axis=1)],
            np.where(n_hit == 0, "Unassigned", "Conflicting"),
        )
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

    assert len(samples) == 46, f"Expected 46 tumors, got {len(samples)}"
    return samples


def run_module_c1_46tumors(cat_df, meta_df, samples):
    t0 = time.time()
    print("Source shares and enrichment for 46 biopsies", flush=True)
    sig_genes = {s: g["gene"].astype(str).tolist() for s, g in cat_df.groupby("sig_id", sort=False)}

    # Pre-index genes per unique gene-index object (3 distinct gene spaces: CRC/NSCLC, Melanoma, Bladder)
    per_tumor_rows = []
    for (cohort, pat), (gidx, mat, lib_sums) in samples.items():
        g2i = {g: i for i, g in enumerate(gidx)}
        tot_lib = lib_sums.sum()
        f_vec = lib_sums / tot_lib if tot_lib > 0 else np.zeros(_N)

        for sid, glist in sig_genes.items():
            idxs = [g2i[g] for g in glist if g in g2i]
            if len(idxs) < 2:
                idxs = [g2i.get(g) if g in g2i else g2i.get(g.replace(".", "-")) for g in glist]
                idxs = [x for x in idxs if x is not None]
            if len(idxs) < 2:
                continue
            idxs_arr = np.array(sorted(set(idxs)), dtype=np.int64)
            mol_by_lin = mat[:, idxs_arr].sum(axis=1)
            mol_tot = mol_by_lin.sum()
            if mol_tot <= 0:
                continue
            mol_shares = mol_by_lin / mol_tot
            shap = shapley_shares_fast(mat, idxs_arr)

            par = meta_df.loc[sid, "named_parent"]
            if par in LINEAGES:
                pi = LINEAGES.index(par)
                par_f = float(f_vec[pi])
                par_mol = float(mol_shares[pi])
                par_shap = float(shap[pi])
                o_mol = mol_tot - mol_by_lin[pi]
                o_lib = tot_lib - lib_sums[pi]
                par_R = (
                    float((mol_by_lin[pi] / lib_sums[pi]) / (o_mol / o_lib))
                    if (lib_sums[pi] > 0 and o_mol > 0 and o_lib > 0)
                    else np.nan
                )
            else:
                par_f, par_mol, par_shap, par_R = np.nan, np.nan, np.nan, np.nan

            # Top compartment by Shapley (among the 6 named lineages, excluding 'other')
            top_i = int(np.nanargmax(shap[:6]))
            per_tumor_rows.append(
                dict(
                    cohort=cohort,
                    patient=pat,
                    sig_id=sid,
                    n_genes_avail=len(idxs_arr),
                    named_parent=par,
                    par_f=par_f,
                    par_R=par_R,
                    par_mol=par_mol,
                    par_shap=par_shap,
                    top_lin=LINEAGES[top_i],
                    top_shap=float(shap[top_i]),
                    parent_leads=(LINEAGES[top_i] == par) if par in LINEAGES else np.nan,
                    shap_Neut=float(shap[0]),
                    shap_myeloid=float(shap[1]),
                    shap_epi=float(shap[2]),
                    shap_TNK=float(shap[3]),
                    shap_B=float(shap[4]),
                    shap_stroma=float(shap[5]),
                    mol_epi=float(mol_shares[2]),
                    mol_stroma=float(mol_shares[5]),
                    mol_myeloid=float(mol_shares[1]),
                    mol_TNK=float(mol_shares[3]),
                    mol_B=float(mol_shares[4]),
                    mol_Neut=float(mol_shares[0]),
                )
            )

    df_pt = pd.DataFrame(per_tumor_rows)
    df_pt.to_csv(
        CAT_DIR / "v7_46tumors_522sigs_per_tumor.tsv.gz", sep="\t", index=False, compression="gzip"
    )

    # Aggregate summary per signature
    sum_rows = []
    for sid, grp in df_pt.groupby("sig_id", sort=False):
        m = meta_df.loc[sid]
        par = m["named_parent"]
        lin_shaps = {
            "Neutrophil": grp["shap_Neut"].median(),
            "myeloid": grp["shap_myeloid"].median(),
            "epithelial": grp["shap_epi"].median(),
            "T_NK": grp["shap_TNK"].median(),
            "B": grp["shap_B"].median(),
            "stroma": grp["shap_stroma"].median(),
        }
        top_lin_med = max(lin_shaps, key=lin_shaps.get)
        # Top dominant non-parent lineage (highest non-parent lineage)
        non_par = {k: v for k, v in lin_shaps.items() if k != par}
        top_hij = max(non_par, key=non_par.get)
        # Per-cancer parent shap
        by_c = grp.groupby("cohort")["par_shap"].median().to_dict()
        sum_rows.append(
            dict(
                sig_id=sid,
                library=m["library"],
                library_group=m["library_group"],
                sub_group=m["sub_group"],
                named_parent=par,
                strict_cell_type=bool(m["strict_cell_type"]),
                fairness_tag=m["fairness_tag"],
                original_scoring_method=m["original_scoring_method"],
                ecotype=m["ecotype"] if pd.notna(m["ecotype"]) else "",
                n_genes=int(m["n_genes"]),
                n_tumors=len(grp),
                med_genes_avail=round(float(grp["n_genes_avail"].median()), 1),
                med_parent_f=round(float(grp["par_f"].median()), 4)
                if grp["par_f"].notna().any()
                else np.nan,
                med_parent_R=round(float(grp["par_R"].median()), 2)
                if grp["par_R"].notna().any()
                else np.nan,
                med_parent_mol_pct=round(100.0 * float(grp["par_mol"].median()), 1)
                if grp["par_mol"].notna().any()
                else np.nan,
                med_parent_shap_pct=round(100.0 * float(grp["par_shap"].median()), 1)
                if grp["par_shap"].notna().any()
                else np.nan,
                pct_parent_leads=round(100.0 * float(grp["parent_leads"].mean()), 1)
                if grp["parent_leads"].notna().any()
                else np.nan,
                top_med_lineage=top_lin_med,
                top_med_shap_pct=round(100.0 * lin_shaps[top_lin_med], 1),
                top_hijacker=top_hij,
                med_hijacker_shap_pct=round(100.0 * lin_shaps[top_hij], 1),
                hijacked_in_46t=(top_lin_med != par) if par in LINEAGES else False,
                med_epi_shap_pct=round(100.0 * lin_shaps["epithelial"], 1),
                med_stroma_shap_pct=round(100.0 * lin_shaps["stroma"], 1),
                med_myeloid_shap_pct=round(100.0 * lin_shaps["myeloid"], 1),
                med_TNK_shap_pct=round(100.0 * lin_shaps["T_NK"], 1),
                med_B_shap_pct=round(100.0 * lin_shaps["B"], 1),
                med_Neut_shap_pct=round(100.0 * lin_shaps["Neutrophil"], 1),
                crc_par_shap=round(100.0 * by_c.get("CRC", np.nan), 1),
                nsclc_par_shap=round(100.0 * by_c.get("NSCLC", np.nan), 1),
                mel_par_shap=round(100.0 * by_c.get("Melanoma", np.nan), 1),
                blad_par_shap=round(100.0 * by_c.get("Bladder", np.nan), 1),
            )
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(CAT_DIR / "v7_46tumors_522sigs_summary.tsv", sep="\t", index=False)
    print(
        f"Module C1 completed in {time.time() - t0:.1f}s ({len(df_sum)} signatures audited across 46 tumors).",
        flush=True,
    )

    # Library-level summary (strict cell-type signatures only)
    strict = df_sum[df_sum["strict_cell_type"] & df_sum["named_parent"].isin(LINEAGES)].copy()
    print(f"\n46-TUMOR SOURCE FIDELITY BY LIBRARY (STRICT CELL-TYPE SIGNATURES, n={len(strict)})")
    lib_stat = (
        strict.groupby(["library_group", "library"])
        .agg(
            n_ct_sigs=("sig_id", "count"),
            n_hijacked=("hijacked_in_46t", "sum"),
            pct_hijacked=("hijacked_in_46t", lambda x: round(100.0 * x.mean(), 1)),
            med_parent_shap=("med_parent_shap_pct", "median"),
            med_parent_R=("med_parent_R", "median"),
            med_epi_shap=("med_epi_shap_pct", "median"),
            med_stroma_shap=("med_stroma_shap_pct", "median"),
        )
        .reset_index()
    )
    print(lib_stat.to_string(index=False), flush=True)
    return df_sum


def run_module_c2_depmap_and_dnacn(cat_df, meta_df):
    t0 = time.time()
    print("\n" + "=" * 90, flush=True)
    print("DepMap expression and copy number", flush=True)
    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    expr = pd.read_csv(DEPMAP / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    info = models.loc[
        expr.index, ["CellLineName", "ModelType", "OncotreeLineage", "OncotreePrimaryDisease"]
    ].copy()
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
    epi_mask = info["OncotreeLineage"].isin(CARC_EPI)
    mes_mask = info["OncotreeLineage"].isin(MESENCHYMAL)

    # Load only needed genes from OmicsCNGene.csv for fast gene-level cis DNA CN dosage
    all_cat_genes = set(cat_df["gene"].astype(str).unique())
    cn_hdr = pd.read_csv(DEPMAP / "OmicsCNGene.csv", nrows=0).columns.tolist()
    id_col = cn_hdr[0]
    keep_cols = [id_col]
    col_to_gene = {}
    for c in cn_hdr[1:]:
        m = re.match(r"^(.*) \(\d+\)$", c)
        if m and m.group(1) in all_cat_genes:
            keep_cols.append(c)
            col_to_gene[c] = m.group(1)
    cn = pd.read_csv(DEPMAP / "OmicsCNGene.csv", usecols=keep_cols, index_col=0)
    common_lines = expr.columns.intersection(cn.index)
    cn = cn.loc[common_lines].T
    cn.index = [col_to_gene[c] for c in cn.index]
    cn = cn.groupby(level=0, sort=False).mean()
    expr_c = expr.loc[:, common_lines]
    common_genes = expr_c.index.intersection(cn.index)
    print(
        f"DepMap matched RNA+DNA-CN: {len(common_lines)} solid cancer lines, {len(common_genes)} catalog genes.",
        flush=True,
    )

    # Fast vectorized rank-Spearman for cis RNA <-> DNA-CN for every gene in common_genes
    R_mat = expr_c.loc[common_genes].rank(axis=1).to_numpy(dtype=np.float64)
    C_mat = cn.loc[common_genes].rank(axis=1).to_numpy(dtype=np.float64)
    R_mat -= R_mat.mean(axis=1, keepdims=True)
    C_mat -= C_mat.mean(axis=1, keepdims=True)
    num = (R_mat * C_mat).sum(axis=1)
    den = np.sqrt((R_mat**2).sum(axis=1) * (C_mat**2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        cis_rho_arr = np.where(den > 0, num / den, np.nan)
    gene_cis_rho = dict(zip(common_genes, cis_rho_arr))

    rows = []
    for sid, grp in cat_df.groupby("sig_id", sort=False):
        gs = grp["gene"].astype(str).unique().tolist()
        avail = [g for g in gs if g in expr.index]
        if len(avail) < 2:
            continue
        sub = expr.loc[avail]
        line_means = sub.mean(axis=0)
        med_1329 = float(np.median(line_means))
        med_899 = float(np.median(line_means[carc_mask]))
        pct_ge1 = float(np.median((sub >= 1.0).mean(axis=0)) * 100.0)
        pct_ge1_899 = float(np.median((sub.loc[:, carc_mask] >= 1.0).mean(axis=0)) * 100.0)
        epi_minus_mes = float(np.median(line_means[epi_mask]) - np.median(line_means[mes_mask]))

        cn_avail = [g for g in avail if g in gene_cis_rho and np.isfinite(gene_cis_rho[g])]
        if len(cn_avail) >= 2:
            rhos = np.array([gene_cis_rho[g] for g in cn_avail])
            med_cis = float(np.median(rhos))
            pct_gt04 = float(100.0 * (rhos > 0.40).mean())
            st_r = float(
                spearmanr(
                    expr_c.loc[cn_avail].mean(axis=0), cn.loc[cn_avail].mean(axis=0)
                ).statistic
            )
        else:
            med_cis, pct_gt04, st_r = np.nan, np.nan, np.nan

        m = meta_df.loc[sid]
        rows.append(
            dict(
                sig_id=sid,
                library=m["library"],
                library_group=m["library_group"],
                named_parent=m["named_parent"],
                strict_cell_type=bool(m["strict_cell_type"]),
                ecotype=m["ecotype"] if pd.notna(m["ecotype"]) else "",
                n_genes=len(gs),
                n_in_DepMap=len(avail),
                DepMap_1329_med_log2TPM=round(med_1329, 2),
                DepMap_899_med_log2TPM=round(med_899, 2),
                DepMap_1329_pct_ge1TPM=round(pct_ge1, 1),
                DepMap_899_pct_ge1TPM=round(pct_ge1_899, 1),
                DepMap_epi_minus_mes=round(epi_minus_mes, 2),
                DepMap_med_cis_DNA_CN_rho=round(med_cis, 3) if np.isfinite(med_cis) else np.nan,
                DepMap_pct_genes_CN_rho_gt04=round(pct_gt04, 1)
                if np.isfinite(pct_gt04)
                else np.nan,
                DepMap_state_RNA_vs_CN_rho=round(st_r, 3) if np.isfinite(st_r) else np.nan,
            )
        )
    df_dm = pd.DataFrame(rows)
    df_dm.to_csv(CAT_DIR / "v7_depmap_522sigs_expr_and_dnacn.tsv", sep="\t", index=False)
    print(f"Module C2 completed in {time.time() - t0:.1f}s.", flush=True)

    print("\nTwenty non-epithelial signatures with the strongest copy-number association")
    non_epi = df_dm[df_dm["named_parent"] != "epithelial"].sort_values(
        "DepMap_med_cis_DNA_CN_rho", ascending=False
    )
    print(
        non_epi[
            [
                "sig_id",
                "library",
                "named_parent",
                "ecotype",
                "DepMap_1329_med_log2TPM",
                "DepMap_med_cis_DNA_CN_rho",
                "DepMap_pct_genes_CN_rho_gt04",
                "DepMap_state_RNA_vs_CN_rho",
            ]
        ]
        .head(20)
        .to_string(index=False),
        flush=True,
    )
    return expr, info, df_dm


def run_module_c3_tide_and_xcell(expr_depmap, info_depmap, samples, df_46t):
    t0 = time.time()
    print("\n" + "=" * 90, flush=True)
    print("TIDE scores and the xCell spillover matrix", flush=True)
    tide_db = pd.read_pickle(TIDE_DIR / "model.pkl")
    gene_ref = pd.read_pickle(TIDE_DIR / "Gene_Ref.pkl")
    sym2ent = gene_ref["Symbol"].dropna().to_dict()
    ent2sym = {int(v): k for k, v in sym2ent.items()}

    excl_mod = tide_db["tide"]["Exclusion"]  # Cols: MDSC, CAF, TAM
    dysf_mod = tide_db["tide"]["Dysfunction"]  # Cols: Dysfunction, Exclusion
    sd_mel = tide_db["tide"]["SD"].loc["SKCM.RNASeq"]

    def score_tide_verbatim(expr_sym_df):
        """Exact unmodified tidepy/model.py::tide_pred on mean-centered log2 expression."""
        e = expr_sym_df.copy()
        e.index = [sym2ent.get(str(g).upper(), np.nan) for g in e.index]
        e = e[pd.notna(e.index)].copy()
        e.index = e.index.astype(np.int64)
        e = e.groupby(level=0).mean()
        # Mean-center each gene across samples exactly per tidepy/pred.py line 30
        e_norm = e.sub(e.mean(axis=1), axis=0)
        corr_d = dysf_mod.apply(lambda v: e_norm.corrwith(v)).divide(sd_mel)
        corr_e = excl_mod.apply(lambda v: e_norm.corrwith(v))
        set_ctl = [925, 926, 3001, 3002, 5551]
        ctl_flag = e_norm.reindex(set_ctl).min(axis=0) > 0
        res = pd.concat([corr_d, corr_e], axis=1)
        res["CTL.flag"] = ctl_flag
        res["TIDE"] = np.where(ctl_flag, res["Dysfunction"], res["Exclusion"])
        res["Responder"] = res["TIDE"] < 0
        return res

    # Inspect top positive genes in official TIDE MDSC, CAF, TAM reference vectors
    tide_top_rows = []
    for col in ["MDSC", "CAF", "TAM M2"]:
        v = excl_mod[col].dropna().sort_values(ascending=False)
        top25 = [ent2sym.get(int(eid), str(eid)) for eid in v.index[:25]]
        avail_dm = [g for g in top25 if g in expr_depmap.index]
        dm_med = float(np.median(expr_depmap.loc[avail_dm].mean(axis=0))) if avail_dm else np.nan
        dm_pct1 = (
            float(np.median((expr_depmap.loc[avail_dm] >= 1.0).mean(axis=0)) * 100.0)
            if avail_dm
            else np.nan
        )
        tide_top_rows.append(
            dict(
                TIDE_profile=col,
                n_genes_in_vector=len(v),
                top25_DepMap_med_log2TPM=round(dm_med, 2),
                top25_DepMap_pct_ge1TPM=round(dm_pct1, 1),
                top15_genes=", ".join(top25[:15]),
            )
        )
    print("\nTIDE Official Exclusion Reference Vectors (top positive genes & DepMap expression):")
    print(pd.DataFrame(tide_top_rows).to_string(index=False), flush=True)

    # Run official TIDE on DepMap 1,329 solid cancer & 899 pure carcinoma (zero TME)
    tide_dm = score_tide_verbatim(expr_depmap)
    carc_mask = ~info_depmap["OncotreeLineage"].isin(NON_CARC)
    tide_carc = score_tide_verbatim(expr_depmap.loc[:, carc_mask])

    # Check what drives TIDE MDSC/CAF/TAM inside pure cancer cells (Proliferation MKI67/TOP2A, EMT vim/CDH1, MHC-I/IFNG)
    prolif = expr_depmap.reindex(["MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "MCM2"]).mean(axis=0)
    emt_mes = expr_depmap.reindex(["VIM", "FN1", "ZEB1", "SNAI2", "COL1A1", "ACTA2"]).mean(axis=0)
    epi_m = expr_depmap.reindex(["EPCAM", "CDH1", "KRT8", "KRT18", "KRT19"]).mean(axis=0)

    dm_audit_rows = []
    for cohort_nm, tdf, ex_sub in [
        ("DepMap_1329_SolidCancer", tide_dm, expr_depmap),
        ("DepMap_899_PureCarcinoma", tide_carc, expr_depmap.loc[:, carc_mask]),
    ]:
        p_s = prolif.loc[tdf.index]
        m_s = emt_mes.loc[tdf.index]
        ep_s = epi_m.loc[tdf.index]
        for col in ["MDSC", "CAF", "TAM M2", "Exclusion", "Dysfunction", "TIDE"]:
            dm_audit_rows.append(
                dict(
                    Cohort=cohort_nm,
                    TIDE_score=col,
                    mean=round(float(tdf[col].mean()), 3),
                    sd=round(float(tdf[col].std()), 3),
                    q10=round(float(tdf[col].quantile(0.10)), 3),
                    q90=round(float(tdf[col].quantile(0.90)), 3),
                    rho_cancer_Proliferation=round(float(spearmanr(tdf[col], p_s).statistic), 3),
                    rho_cancer_EMT_VIM_FN1=round(float(spearmanr(tdf[col], m_s).statistic), 3),
                    rho_cancer_Epithelial_EPCAM=round(
                        float(spearmanr(tdf[col], ep_s).statistic), 3
                    ),
                )
            )
        print(
            f"\n  [{cohort_nm}] CTL.flag=True: {tdf['CTL.flag'].mean() * 100:.1f}% | Predicted 'Responder' (TIDE<0): {tdf['Responder'].mean() * 100:.1f}%",
            flush=True,
        )

    # Run official TIDE on 46-tumor pseudobulk & correlate with true scRNA-seq lineage fractions
    # Build common-gene 46-tumor log2(CPM+1) matrix
    common_46g = None
    for _, (gidx, _, _) in samples.items():
        common_46g = set(gidx) if common_46g is None else (common_46g & set(gidx))
    common_46g = sorted(common_46g)
    pb_cols = {}
    lin_fracs = {}
    for (co, pat), (gidx, mat, lib_sums) in samples.items():
        sid = f"{co}__{pat}"
        s = pd.Series(mat.sum(axis=0), index=gidx).loc[common_46g]
        cpm = 1e6 * s / max(s.sum(), 1.0)
        pb_cols[sid] = np.log2(cpm + 1.0)
        lin_fracs[sid] = lib_sums / max(lib_sums.sum(), 1.0)
    pb_df = pd.DataFrame(pb_cols)
    lf_df = pd.DataFrame(lin_fracs, index=LINEAGES).T
    tide_46 = score_tide_verbatim(pb_df)

    t46_rows = []
    for col in ["MDSC", "CAF", "TAM M2", "Exclusion", "Dysfunction", "TIDE"]:
        row = dict(Cohort="46_Tumors_Pseudobulk", TIDE_score=col)
        for lin in ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]:
            row[f"rho_true_{lin}"] = round(float(spearmanr(tide_46[col], lf_df[lin]).statistic), 3)
        t46_rows.append(row)

    df_tide_dm = pd.DataFrame(dm_audit_rows)
    df_tide_46 = pd.DataFrame(t46_rows)
    df_tide_dm.to_csv(CAT_DIR / "v7_tide_official_depmap_audit.tsv", sep="\t", index=False)
    df_tide_46.to_csv(CAT_DIR / "v7_tide_official_46tumors_audit.tsv", sep="\t", index=False)

    print("\nTIDE scores in cancer cell lines")
    print(df_tide_dm.to_string(index=False), flush=True)
    print("\nTIDE scores and annotated lineage fractions")
    print(df_tide_46.to_string(index=False), flush=True)

    # xCell 64x64 spillover matrix K audit
    K = pd.read_table(XCELL_K, index_col=0)
    # Off-diagonal max spillover per cell type & comparison with our 46-tumor raw signature cross-lineage dominance
    xc_rows = []
    xc_46 = df_46t[df_46t["library"] == "xCell_2017_64"].set_index("sig_id")
    for ct in K.index:
        off = K.loc[ct].drop(ct)
        top_spill_ct = off.idxmax()
        sid = f"xCell::{ct}"
        r46 = xc_46.loc[sid] if sid in xc_46.index else None
        xc_rows.append(
            dict(
                xCell_CT=ct,
                named_parent=r46["named_parent"] if r46 is not None else "NA",
                K_max_offdiag_spill=round(float(off.max()), 3),
                K_top_spill_partner=top_spill_ct,
                K_sum_offdiag=round(float(off.sum()), 3),
                sc46_med_parent_shap_pct=r46["med_parent_shap_pct"] if r46 is not None else np.nan,
                sc46_top_med_lineage=r46["top_med_lineage"] if r46 is not None else "NA",
                sc46_hijacked=r46["hijacked_in_46t"] if r46 is not None else np.nan,
            )
        )
    df_xk = pd.DataFrame(xc_rows)
    df_xk.to_csv(CAT_DIR / "v7_xcell_spillover_vs_46tumors.tsv", sep="\t", index=False)
    tme_xk = df_xk[df_xk["named_parent"].isin(LINEAGES)]
    print(f"\nxCell 46 TME CELL TYPES: SPILLOVER K vs 46-TUMOR SOURCE FIDELITY")
    print(
        f"xCell TME CTs (n={len(tme_xk)}): hijacked raw sigs={int(tme_xk['sc46_hijacked'].sum())}/{len(tme_xk)} ({100 * tme_xk['sc46_hijacked'].mean():.1f}%) | median parent Shapley={tme_xk['sc46_med_parent_shap_pct'].median():.1f}%"
    )
    print(
        f"NOTE: xCell K has no epithelial spillover entry for almost all immune CTs -> median K[ct, Epithelial]={K.loc[tme_xk['xCell_CT'], 'Epithelial cells'].median():.4f}, max={K.loc[tme_xk['xCell_CT'], 'Epithelial cells'].max():.4f}!",
        flush=True,
    )
    print(f"Module C3 completed in {time.time() - t0:.1f}s.", flush=True)


def main():
    t0 = time.time()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    samples = load_46_tumors()
    df_46t = run_module_c1_46tumors(cat_df, meta_df, samples)
    expr_dm, info_dm, _ = run_module_c2_depmap_and_dnacn(cat_df, meta_df)
    run_module_c3_tide_and_xcell(expr_dm, info_dm, samples, df_46t)
    print(f"\nTotal V7a runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
