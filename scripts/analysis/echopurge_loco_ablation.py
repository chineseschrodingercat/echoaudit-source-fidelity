"""Run leave-one-cancer-out (4-fold LOCO) cross-validation, 6-way filter
ablation, held-out DepMap NMF QC, and fine sublineage fidelity checks.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import re
import time
import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csc_matrix
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import (
    ROOT,
    DATA,
    SC_DIR,
    DEPMAP,
    VHD_DIR,
    ECO_W_DIR,
    IMV_PATH,
    CAT_DIR,
    OUT_DIR,
    LINEAGES,
    COMP_NAMES,
    NON_CARC,
    COMPARTMENTS_VHD,
    shapley_shares_fast,
    load_46_tumors,
    _scale_rows_r,
    _nmf_predict_scaled,
    _avg_fc,
)
from tcga_nonparent_cox import (
    TCGA_DIR,
    THOR_PATH,
    HEME_EXCL,
    DONOR_ANCHORS,
    prepare_strata_index,
    fast_strat_cox_breslow,
    score_signatures,
)

N_WORKERS = 12
IMV_CLIN_PATH = DATA / "clinical_bulk/imvigor_cds_clinical.tsv"
VER_DIR = ROOT / "results/verifications"
_G = {}


def _init_cox(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    _G.update(payload)


def _cox_worker(task):
    key, x, par = task
    if not np.isfinite(x).all() or np.std(x) < 1e-6:
        return key, np.nan, np.nan, np.nan, np.nan
    X_anc = _G["X_anc"]
    anc_lins = _G["anc_lins"]
    keep = [i for i, ln in enumerate(anc_lins) if ln != par]
    _, z_uni = fast_strat_cox_breslow(_G["st_os"], x[:, None])
    _, z_np = fast_strat_cox_breslow(_G["st_os"], np.column_stack([x, X_anc[:, keep]]))
    dss_v = _G["dss_v"]
    _, z_dss_uni = fast_strat_cox_breslow(_G["st_dss"], x[dss_v, None])
    _, z_dss_np = fast_strat_cox_breslow(
        _G["st_dss"], np.column_stack([x[dss_v], X_anc[dss_v][:, keep]])
    )
    return key, round(z_uni, 2), round(z_np, 2), round(z_dss_uni, 2), round(z_dss_np, 2)


def load_depmap_split(all_genes, seed=42):
    """Load DepMap 24Q4 solid cancer RNA + DNA CN and create deterministic 50/50 split of 899 pure carcinoma."""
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
    carc_ids = info.index[~info["OncotreeLineage"].isin(NON_CARC)].to_numpy()
    # Stratified 50/50 split by OncotreeLineage for strictly out-of-sample DepMap testing
    rng = np.random.default_rng(seed)
    train_ids, test_ids = [], []
    for lin, grp in info.loc[carc_ids].groupby("OncotreeLineage", sort=True):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        mid = len(idx) // 2
        train_ids.extend(idx[:mid])
        test_ids.extend(idx[mid:])
    train_ids = pd.Index(sorted(train_ids))
    test_ids = pd.Index(sorted(test_ids))

    # Gene-level cis DNA-CN rho computed strictly on DepMap training solid lines (excluding held-out 449 carcinoma test lines)
    cn_hdr = pd.read_csv(DEPMAP / "OmicsCNGene.csv", nrows=0).columns.tolist()
    keep_cols = [cn_hdr[0]]
    c2g = {}
    for c in cn_hdr[1:]:
        mm = re.match(r"^(.*) \(\d+\)$", c)
        if mm and mm.group(1) in all_genes:
            keep_cols.append(c)
            c2g[c] = mm.group(1)
    cn = pd.read_csv(DEPMAP / "OmicsCNGene.csv", usecols=keep_cols, index_col=0)
    train_solid = expr.columns.difference(test_ids).intersection(cn.index)
    cn_tr = cn.loc[train_solid].T
    cn_tr.index = [c2g[c] for c in cn_tr.index]
    cn_tr = cn_tr.groupby(level=0, sort=False).mean()
    cg = expr.index.intersection(cn_tr.index)
    Rm = expr.loc[cg, train_solid].rank(axis=1).to_numpy(dtype=np.float64)
    Cm = cn_tr.loc[cg].rank(axis=1).to_numpy(dtype=np.float64)
    Rm -= Rm.mean(axis=1, keepdims=True)
    Cm -= Cm.mean(axis=1, keepdims=True)
    den = np.sqrt((Rm**2).sum(axis=1) * (Cm**2).sum(axis=1))
    gene_cis_rho_train = dict(zip(cg, np.where(den > 0, (Rm * Cm).sum(axis=1) / den, np.nan)))

    # Also compute full 1,301 cis CN for diagnostic evaluation
    all_cn_lines = expr.columns.intersection(cn.index)
    cn_all = cn.loc[all_cn_lines].T
    cn_all.index = [c2g[c] for c in cn_all.index]
    cn_all = cn_all.groupby(level=0, sort=False).mean()
    Ra = expr.loc[cg, all_cn_lines].rank(axis=1).to_numpy(dtype=np.float64)
    Ca = cn_all.loc[cg].rank(axis=1).to_numpy(dtype=np.float64)
    Ra -= Ra.mean(axis=1, keepdims=True)
    Ca -= Ca.mean(axis=1, keepdims=True)
    dena = np.sqrt((Ra**2).sum(axis=1) * (Ca**2).sum(axis=1))
    gene_cis_rho_all = dict(zip(cg, np.where(dena > 0, (Ra * Ca).sum(axis=1) / dena, np.nan)))

    print(
        f"DepMap 899 pure carcinoma split: train={len(train_ids)}, held-out test={len(test_ids)} (DNA-CN train lines={len(train_solid)})",
        flush=True,
    )
    return expr, train_ids, test_ids, gene_cis_rho_train, gene_cis_rho_all


def build_training_reference(samples_train, expr_dm, dm_train_ids, gene_cis_rho_train):
    """Build physics-grounded EchoPurge reference strictly from training scRNA cohorts + DepMap train split.
    Key fixes:
      1. Exclude contaminated Pozniak Melanoma n=5 Neutrophil cluster (CD163=560-866 CPM > Myeloid) from
         Neutrophil CPM/max_other specificity estimation while retaining Melanoma for all other 5 lineages
      2. Require gene presence in >=2 training cohorts (not strict 3-way intersection -> preserves CXCR1, ELANE, PRTN3).
      3. Symmetric pseudocount R_sym(c) = (CPM_c + 0.5) / (max_{c'!=c} CPM_{c'} + 0.5) and
         expected bulk Mass-Action Molecular Share MolShare_g(c) = f_c*CPM_c / sum_k f_k*CPM_k
    """
    lin_names = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
    cohorts = sorted(set(k[0] for k in samples_train.keys()))

    # Compute mean CPM per cohort per lineage + cohort median typical lineage library fractions f_c
    cohort_cpm = {}
    cohort_f = []
    gene_cohort_count = {}

    for co in cohorts:
        sub_s = [(k, v) for k, v in samples_train.items() if k[0] == co]
        common_co = sorted(set.intersection(*(set(v[0]) for _, v in sub_s)))
        gidx = pd.Index(common_co)
        for g in common_co:
            gene_cohort_count[g] = gene_cohort_count.get(g, 0) + 1

        tot_lin = np.zeros((6, len(gidx)), dtype=np.float64)
        tot_n = np.zeros(6, dtype=np.float64)
        f_list = []
        for _, (gi_s, mat, lsum) in sub_s:
            pos = gi_s.get_indexer(gidx)
            tot6 = lsum[:6].sum()
            if tot6 > 0:
                f_list.append(lsum[:6] / tot6)
            for li in range(6):
                # Exclude Pozniak Melanoma contaminated Neutrophil cluster (only 5 tumors, CD163 > Myeloid)
                if co == "Melanoma" and lin_names[li] == "Neutrophil":
                    continue
                if lsum[li] > 0:
                    tot_lin[li] += mat[li, pos] / lsum[li] * 1e6
                    tot_n[li] += 1.0
        mean_cpm = np.full((6, len(gidx)), np.nan, dtype=np.float64)
        for li in range(6):
            if tot_n[li] > 0:
                mean_cpm[li] = tot_lin[li] / tot_n[li]
        cohort_cpm[co] = pd.DataFrame(mean_cpm.T, index=gidx, columns=lin_names)
        if f_list:
            cohort_f.append(np.median(np.vstack(f_list), axis=0))

    # Typical tumor compartment library fractions learned strictly from training cancers
    f_typ = np.median(np.vstack(cohort_f), axis=0)
    f_typ = f_typ / f_typ.sum()
    f_typ_map = dict(zip(lin_names, f_typ))

    # Keep genes observed in >=2 training cohorts (or >=1 if only 2 cohorts)
    min_co = min(2, len(cohorts))
    kept_genes = sorted(g for g, cnt in gene_cohort_count.items() if cnt >= min_co)

    # Aggregate median CPM across available cohorts per gene & lineage
    med_cpm = pd.DataFrame(index=kept_genes, columns=lin_names, dtype=np.float64)
    med_R = pd.DataFrame(index=kept_genes, columns=lin_names, dtype=np.float64)
    med_mol = pd.DataFrame(index=kept_genes, columns=lin_names, dtype=np.float64)

    for c in lin_names:
        others = [o for o in lin_names if o != c]
        cpm_stack, R_stack, mol_stack = [], [], []
        for co in cohorts:
            df_c = cohort_cpm[co].reindex(kept_genes)
            vc = df_c[c].to_numpy(dtype=np.float64)
            # For max_other in Melanoma, ignore NaN Neutrophil column naturally via nanmax
            vo_max = np.nanmax(df_c[others].to_numpy(dtype=np.float64), axis=1)
            R_co = (vc + 0.5) / (vo_max + 0.5)
            # Expected bulk molecular share using typical training lineage fractions
            mat6 = np.nan_to_num(df_c[lin_names].to_numpy(dtype=np.float64), nan=0.0)
            weighted = mat6 * f_typ[None, :]
            tot_w = weighted.sum(axis=1)
            ci = lin_names.index(c)
            mol_co = np.where((tot_w > 0) & np.isfinite(vc), weighted[:, ci] / tot_w, np.nan)
            cpm_stack.append(vc)
            R_stack.append(R_co)
            mol_stack.append(mol_co)
        med_cpm[c] = np.nanmedian(np.column_stack(cpm_stack), axis=1)
        med_R[c] = np.nanmedian(np.column_stack(R_stack), axis=1)
        med_mol[c] = np.nanmedian(np.column_stack(mol_stack), axis=1)

    dm_tr = expr_dm.loc[:, dm_train_ids]
    dm_med = dm_tr.median(axis=1).to_dict()
    dm_q90 = dm_tr.quantile(0.90, axis=1).to_dict()

    ref_df = (
        med_R.add_prefix("R_")
        .join(med_cpm.add_prefix("CPM_"))
        .join(med_mol.add_prefix("MolShare_"))
    )
    ref_df["DepMapTrain_med_log2TPM"] = [dm_med.get(g, np.nan) for g in ref_df.index]
    ref_df["DepMapTrain_q90_log2TPM"] = [dm_q90.get(g, np.nan) for g in ref_df.index]
    ref_df["DepMapTrain_cis_DNACN_rho"] = [gene_cis_rho_train.get(g, np.nan) for g in ref_df.index]
    ref_df.index.name = "gene"
    return ref_df, f_typ_map


def echopurge_filter(glist, par, ref_df, mode="M4b_Full_EchoPurge"):
    """Apply physics-grounded EchoPurge filtering with adaptive length preservation & Grade-A protection.
    Modes:
      - M0_Raw
      - M1_DepMapExprOnly
      - _DepMapExpr_DNACN
      - _scRNA_MassActionOnly
      - a_DepMapExpr_scRNA_NoCN
      - b_Full_EchoPurge
    """
    uniq = list(dict.fromkeys(str(g) for g in glist))
    n_raw = len(uniq)
    if mode == "M0_Raw":
        return "RAW", uniq
    # Adaptive minimum surviving genes: preserves ultra-pure 2-3 gene panels (e.g., CD8A/CD8B, Th1, Treg)
    min_keep = min(4, max(2, n_raw))
    r_col, cpm_col, mol_col = f"R_{par}", f"CPM_{par}", f"MolShare_{par}"
    # Mass-action molecular share threshold scales naturally with rareness (0.15 for ultra-rare Neutrophil f~0.003 -> ~50x; 0.25 for others)
    mol_min = 0.15 if par == "Neutrophil" else 0.25

    ref_idx = ref_df.index
    kept = []
    for g in uniq:
        if g not in ref_idx:
            # Do not silently drop valid DepMap-clean rare genes absent from scRNA intersection if mode is DepMap-only
            continue
        row = ref_df.loc[g]
        dm_m = float(row["DepMapTrain_med_log2TPM"])
        dm_9 = float(row["DepMapTrain_q90_log2TPM"])
        cn_r = float(row["DepMapTrain_cis_DNACN_rho"])
        sc_r = float(row[r_col])
        sc_c = float(row[cpm_col])
        sc_m = float(row[mol_col])

        pass_dm = (not (np.isfinite(dm_m) and dm_m >= 1.0)) and (
            not (np.isfinite(dm_9) and dm_9 >= 3.0)
        )
        pass_cn = not (np.isfinite(cn_r) and cn_r >= 0.35)
        pass_sc = (
            np.isfinite(sc_r)
            and np.isfinite(sc_c)
            and np.isfinite(sc_m)
            and (sc_r >= 2.0)
            and (sc_c >= 2.0)
            and (sc_m >= mol_min)
        )

        ok = False
        if mode == "M1_DepMapExprOnly":
            ok = pass_dm
        elif mode == "M2_DepMapExpr_DNACN":
            ok = pass_dm and pass_cn
        elif mode == "M3_scRNA_MassActionOnly":
            ok = pass_sc
        elif mode == "M4a_DepMapExpr_scRNA_NoCN":
            ok = pass_dm and pass_sc
        elif mode == "M4b_Full_EchoPurge":
            ok = pass_dm and pass_cn and pass_sc
        if ok:
            kept.append(g)

    if len(kept) >= min_keep:
        frac = len(kept) / max(n_raw, 1)
        status = "RETAINED_CLEAN" if frac >= 0.75 else "RESCUED_PURIFIED"
        return status, kept
    return "FLAGGED_UNRESCUABLE", []


def eval_on_cohort_samples(glist, par, cohort_samples):
    if len(glist) < 2:
        return np.nan, np.nan, np.nan
    pi = LINEAGES.index(par)
    shaps, Rs, leads = [], [], []
    for gidx, g2i, mat, lsum in cohort_samples:
        idxs = sorted(set(g2i[g] for g in glist if g in g2i))
        if len(idxs) < 2:
            continue
        ia = np.array(idxs, dtype=np.int64)
        mol = mat[:, ia].sum(axis=1)
        if mol.sum() <= 0 or lsum[pi] <= 0:
            continue
        sh = shapley_shares_fast(mat, ia)
        shaps.append(100.0 * sh[pi])
        leads.append(int(np.nanargmax(sh[:6]) == pi))
        o_mol = mol.sum() - mol[pi]
        o_lib = lsum.sum() - lsum[pi]
        if o_mol > 0 and o_lib > 0:
            Rs.append((mol[pi] / lsum[pi]) / (o_mol / o_lib))
    if not shaps:
        return np.nan, np.nan, np.nan
    return (
        float(np.median(shaps)),
        float(np.median(Rs)) if Rs else np.nan,
        100.0 * float(np.mean(leads)),
    )


def run_4fold_loco_and_6way_ablation(
    cat_df,
    meta_df,
    grade_df,
    samples_all,
    expr_dm,
    dm_train_ids,
    dm_test_ids,
    gene_cis_rho_train,
    gene_cis_rho_all,
):
    t0 = time.time()
    print("Four cancer holdouts and component comparisons", flush=True)

    sig_genes_raw = {
        s: g["gene"].astype(str).unique().tolist() for s, g in cat_df.groupby("sig_id", sort=False)
    }
    target_sids = [
        sid
        for sid in sig_genes_raw
        if bool(meta_df.loc[sid, "strict_cell_type"])
        and str(meta_df.loc[sid, "named_parent"]) in COMP_NAMES
        and str(meta_df.loc[sid, "named_parent"]) != "epithelial"
    ]
    grade_map = grade_df.set_index("sig_id")["EchoAudit_Grade"].to_dict()

    # Pre-index all 4 cancer cohorts
    co_indexed = {}
    for co in ["CRC", "NSCLC", "Melanoma", "Bladder"]:
        co_indexed[co] = [
            (gidx, {g: i for i, g in enumerate(gidx)}, mat, lsum)
            for k, (gidx, mat, lsum) in samples_all.items()
            if k[0] == co
        ]

    dm_test_mat = expr_dm.loc[:, dm_test_ids]

    # Full 4-Fold LOCO CV
    fold_summary = []
    crc_ref_df = None
    crc_pur_map = {}
    crc_status_map = {}
    crc_per_sig_rows = []

    for held_out in ["CRC", "NSCLC", "Melanoma", "Bladder"]:
        tr_samples = {k: v for k, v in samples_all.items() if k[0] != held_out}
        ref_df, _ = build_training_reference(tr_samples, expr_dm, dm_train_ids, gene_cis_rho_train)
        if held_out == "CRC":
            crc_ref_df = ref_df.copy()
            ref_df.to_csv(
                OUT_DIR / "echopurge_reference_table_loco_v12.tsv.gz", sep="\t", compression="gzip"
            )

        raw_shaps, pur_shaps, delta_shaps, raw_Rs, pur_Rs, raw_lds, pur_lds = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        n_clean, n_resc, n_phan = 0, 0, 0
        ga_tot, ga_kept = 0, 0

        for sid in target_sids:
            par = str(meta_df.loc[sid, "named_parent"])
            gl_raw = sig_genes_raw[sid]
            st, gl_pur = echopurge_filter(gl_raw, par, ref_df, mode="M4b_Full_EchoPurge")
            is_ga = grade_map.get(sid) == "GRADE_A_BULK_READY"
            if is_ga:
                ga_tot += 1
                if st != "FLAGGED_UNRESCUABLE":
                    ga_kept += 1
            if st == "RETAINED_CLEAN":
                n_clean += 1
            elif st == "RESCUED_PURIFIED":
                n_resc += 1
            else:
                n_phan += 1

            # Skip Melanoma Neutrophil evaluation inside held-out Melanoma fold (contaminated cluster)
            if held_out == "Melanoma" and par == "Neutrophil":
                continue

            r_sh, r_R, r_ld = eval_on_cohort_samples(gl_raw, par, co_indexed[held_out])
            p_sh, p_R, p_ld = (
                eval_on_cohort_samples(gl_pur, par, co_indexed[held_out])
                if gl_pur
                else (np.nan, np.nan, np.nan)
            )

            if held_out == "CRC":
                crc_pur_map[sid] = gl_pur
                crc_status_map[sid] = st
                r_dm = (
                    float(
                        np.median(
                            dm_test_mat.loc[[g for g in gl_raw if g in dm_test_mat.index]].mean(
                                axis=0
                            )
                        )
                    )
                    if any(g in dm_test_mat.index for g in gl_raw)
                    else np.nan
                )
                p_dm = (
                    float(
                        np.median(
                            dm_test_mat.loc[[g for g in gl_pur if g in dm_test_mat.index]].mean(
                                axis=0
                            )
                        )
                    )
                    if (gl_pur and any(g in dm_test_mat.index for g in gl_pur))
                    else np.nan
                )
                crc_per_sig_rows.append(
                    dict(
                        sig_id=sid,
                        library=meta_df.loc[sid, "library"],
                        library_group=meta_df.loc[sid, "library_group"],
                        named_parent=par,
                        ecotype=meta_df.loc[sid, "ecotype"]
                        if pd.notna(meta_df.loc[sid, "ecotype"])
                        else "",
                        EchoAudit_Grade=grade_map.get(sid, ""),
                        EchoPurge_status=st,
                        n_raw=len(gl_raw),
                        n_purified=len(gl_pur),
                        CRC_raw_shap=round(r_sh, 1) if np.isfinite(r_sh) else np.nan,
                        CRC_pur_shap=round(p_sh, 1) if np.isfinite(p_sh) else np.nan,
                        CRC_delta_shap=round(p_sh - r_sh, 1)
                        if (np.isfinite(p_sh) and np.isfinite(r_sh))
                        else np.nan,
                        CRC_raw_R=round(r_R, 2) if np.isfinite(r_R) else np.nan,
                        CRC_pur_R=round(p_R, 2) if np.isfinite(p_R) else np.nan,
                        CRC_raw_leads_pct=round(r_ld, 1) if np.isfinite(r_ld) else np.nan,
                        CRC_pur_leads_pct=round(p_ld, 1) if np.isfinite(p_ld) else np.nan,
                        DepMapTest449_raw_TPM=round(r_dm, 2) if np.isfinite(r_dm) else np.nan,
                        DepMapTest449_pur_TPM=round(p_dm, 2) if np.isfinite(p_dm) else np.nan,
                        purified_genes=",".join(gl_pur),
                    )
                )

            if gl_pur and np.isfinite(r_sh) and np.isfinite(p_sh):
                raw_shaps.append(r_sh)
                pur_shaps.append(p_sh)
                delta_shaps.append(p_sh - r_sh)
                if np.isfinite(r_R) and np.isfinite(p_R):
                    raw_Rs.append(r_R)
                    pur_Rs.append(p_R)
                raw_lds.append(r_ld)
                pur_lds.append(p_ld)

        fold_summary.append(
            dict(
                HeldOut_Cancer=held_out,
                N_Test_Tumors=len(co_indexed[held_out]),
                N_Retained_Clean=n_clean,
                N_Rescued_Purified=n_resc,
                N_Surviving=n_clean + n_resc,
                Pct_Surviving=round(100.0 * (n_clean + n_resc) / len(target_sids), 1),
                N_Phantom=n_phan,
                Pct_Phantom=round(100.0 * n_phan / len(target_sids), 1),
                GradeA_Retention_N=f"{ga_kept}/{ga_tot}",
                GradeA_Retention_Pct=round(100.0 * ga_kept / max(ga_tot, 1), 1),
                Raw_Med_Shapley_pct=round(float(np.median(raw_shaps)), 1),
                Pur_Med_Shapley_pct=round(float(np.median(pur_shaps)), 1),
                Med_Paired_Gain_pp=round(float(np.median(delta_shaps)), 1),
                Raw_Med_R=round(float(np.median(raw_Rs)), 2),
                Pur_Med_R=round(float(np.median(pur_Rs)), 2),
                Raw_Med_ParentRank1_pct=round(float(np.median(raw_lds)), 1),
                Pur_Med_ParentRank1_pct=round(float(np.median(pur_lds)), 1),
            )
        )

    df_4fold = pd.DataFrame(fold_summary)
    df_4fold.to_csv(OUT_DIR / "v11_echopurge_4fold_loco_cv.tsv", sep="\t", index=False)
    print("\nCancer holdout results")
    print(df_4fold.to_string(index=False), flush=True)

    # Independent FFPE Visium hd 8 um evaluation + 6-Way Ablation on CRC fold
    all_v_genes = set().union(*(sig_genes_raw[s] for s in target_sids))
    vhd_sections = []
    for patient, gsm in [("P1CRC", "GSM8594567"), ("P2CRC", "GSM8594568"), ("P5CRC", "GSM8594569")]:
        with gzip.open(VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz", "rb") as fh:
            meta_v = pd.read_parquet(io.BytesIO(fh.read()))
        with h5py.File(VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5", "r") as f:
            mg = f["matrix"]
            features = mg["features/name"].asstr()[:]
            f2i = {fn: i for i, fn in enumerate(features)}
            keep_g = sorted(g for g in all_v_genes if g in f2i)
            gi_arr = np.array([f2i[g] for g in keep_g], dtype=np.int64)
            g_pos = {g: i for i, g in enumerate(keep_g)}
            barcodes = mg["barcodes"].asstr()[:]
            indptr = mg["indptr"][:].astype("int64")
            tissue = meta_v.loc[meta_v.tissue.astype(int).eq(1)].set_index("barcode").loc[barcodes]
            singlet = (
                tissue.DeconvolutionClass.fillna("unclassified")
                .astype(str)
                .eq("singlet")
                .to_numpy()
            )
            label = tissue.DeconvolutionLabel1.fillna("unclassified").astype(str)
            cmasks = {
                c: (singlet & label.isin(ls)).to_numpy() for c, ls in COMPARTMENTS_VHD.items()
            }
            csums = {c: np.zeros(len(gi_arr), dtype=np.float64) for c in COMP_NAMES}
            clibs = {c: 0.0 for c in COMP_NAMES}
            for st_i in range(0, len(barcodes), 16384):
                en = min(st_i + 16384, len(barcodes))
                sl = slice(indptr[st_i], indptr[en])
                sp = csc_matrix(
                    (mg["data"][sl], mg["indices"][sl], indptr[st_i : en + 1] - indptr[st_i]),
                    shape=(len(features), en - st_i),
                )
                sub = sp[gi_arr, :]
                lib = np.asarray(sp.sum(axis=0)).ravel()
                for c in COMP_NAMES:
                    cm = cmasks[c][st_i:en]
                    if cm.any():
                        csums[c] += np.asarray(sub[:, cm].sum(axis=1)).ravel()
                        clibs[c] += float(lib[cm].sum())
        vhd_sections.append((g_pos, csums, clibs, sum(clibs.values())))

    def eval_vhd8(glist, par):
        if not glist:
            return np.nan, np.nan
        vu, vR = [], []
        for g_pos, csums, clibs, tot_l in vhd_sections:
            pos = [g_pos[g] for g in glist if g in g_pos]
            if not pos:
                continue
            pu = float(csums[par][pos].sum())
            su = sum(float(csums[c][pos].sum()) for c in COMP_NAMES)
            if su > 0:
                vu.append(100.0 * pu / su)
                ou = su - pu
                if clibs[par] > 0 and ou > 0:
                    vR.append((pu / clibs[par]) / (ou / (tot_l - clibs[par])))
        return (float(np.median(vu)) if vu else np.nan), (float(np.median(vR)) if vR else np.nan)

    df_crc = pd.DataFrame(crc_per_sig_rows)
    v_ru, v_rR, v_pu, v_pR = [], [], [], []
    for _, r in df_crc.iterrows():
        sid, par = r["sig_id"], r["named_parent"]
        ru, rR = eval_vhd8(sig_genes_raw[sid], par)
        pu, pR = eval_vhd8(crc_pur_map[sid], par)
        v_ru.append(round(ru, 1) if np.isfinite(ru) else np.nan)
        v_rR.append(round(rR, 2) if np.isfinite(rR) else np.nan)
        v_pu.append(round(pu, 1) if np.isfinite(pu) else np.nan)
        v_pR.append(round(pR, 2) if np.isfinite(pR) else np.nan)
    df_crc["VHD8_raw_parent_pct"] = v_ru
    df_crc["VHD8_raw_R"] = v_rR
    df_crc["VHD8_pur_parent_pct"] = v_pu
    df_crc["VHD8_pur_R"] = v_pR
    df_crc.to_csv(
        OUT_DIR / "v11_echopurge_out_of_sample_crc_vhd_benchmark.tsv", sep="\t", index=False
    )

    # Check Grade A positive controls specifically
    ga_df = df_crc[df_crc["EchoAudit_Grade"] == "GRADE_A_BULK_READY"]
    print(f"\nGRADE-A POSITIVE CONTROL CHECK (n={len(ga_df)} non-epi Grade A)")
    print(ga_df["EchoPurge_status"].value_counts().to_string())
    surv_df = df_crc[df_crc["EchoPurge_status"] != "FLAGGED_UNRESCUABLE"]
    print(
        f"CRC Fold Surviving ({len(surv_df)}/{len(df_crc)} = {100 * len(surv_df) / len(df_crc):.1f}%): "
        f"CRC Shapley {surv_df['CRC_raw_shap'].median():.1f}% -> {surv_df['CRC_pur_shap'].median():.1f}% (med paired gain +{surv_df['CRC_delta_shap'].median():.1f} pp), "
        f"CRC R {surv_df['CRC_raw_R'].median():.2f}x -> {surv_df['CRC_pur_R'].median():.2f}x, "
        f"VHD8 R {surv_df['VHD8_raw_R'].median():.2f}x -> {surv_df['VHD8_pur_R'].median():.2f}x, "
        f"DepMap449 held-out {surv_df['DepMapTest449_raw_TPM'].median():.2f} -> {surv_df['DepMapTest449_pur_TPM'].median():.2f}",
        flush=True,
    )

    # 6-Way Component Ablation (including a without DNA-CN)
    modes6 = [
        "M0_Raw",
        "M1_DepMapExprOnly",
        "M2_DepMapExpr_DNACN",
        "M3_scRNA_MassActionOnly",
        "M4a_DepMapExpr_scRNA_NoCN",
        "M4b_Full_EchoPurge",
    ]
    abl_rows = []
    surv_common = set(surv_df["sig_id"])
    ce7_ids = {
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Monocytes/Macrophages S08",
        "EcoTyper::Plasma cells S06",
        "EcoTyper::Fibroblasts S04",
    }

    per_mode_eval = {}
    for md in modes6:
        recs = []
        for sid in target_sids:
            par = str(meta_df.loc[sid, "named_parent"])
            st, gl = echopurge_filter(sig_genes_raw[sid], par, crc_ref_df, mode=md)
            surv = st != "FLAGGED_UNRESCUABLE"
            if surv:
                csh, cR, cld = eval_on_cohort_samples(gl, par, co_indexed["CRC"])
                vu, vR = eval_vhd8(gl, par)
                dm_g = [g for g in gl if g in dm_test_mat.index]
                dmv = float(np.median(dm_test_mat.loc[dm_g].mean(axis=0))) if dm_g else np.nan
                cn_vals = [
                    gene_cis_rho_all[g]
                    for g in gl
                    if g in gene_cis_rho_all and np.isfinite(gene_cis_rho_all[g])
                ]
                cnv = float(np.median(cn_vals)) if cn_vals else np.nan
            else:
                csh = cR = cld = vu = vR = dmv = cnv = np.nan
            recs.append(
                dict(
                    sig_id=sid,
                    surv=surv,
                    is_ga=(grade_map.get(sid) == "GRADE_A_BULK_READY"),
                    is_ce7=(sid in ce7_ids),
                    n_genes=len(gl),
                    crc_shap=csh,
                    crc_R=cR,
                    crc_ld=cld,
                    vhd8_umi=vu,
                    vhd8_R=vR,
                    dm449=dmv,
                    cn_rho=cnv,
                )
            )
        per_mode_eval[md] = pd.DataFrame(recs)

    for scope_nm, fn in [
        ("All_Surviving_Per_Mode", lambda d: d[d["surv"]]),
        ("Common_Matched_Surviving", lambda d: d[d["sig_id"].isin(surv_common)]),
    ]:
        for md in modes6:
            d0 = per_mode_eval[md]
            sub = fn(d0)
            ga_sub = d0[d0["is_ga"]]
            abl_rows.append(
                dict(
                    Scope=scope_nm,
                    Mode=md,
                    N_Surviving=int(d0["surv"].sum()),
                    Pct_Surviving=round(100.0 * d0["surv"].mean(), 1),
                    GradeA_Retained_pct=round(100.0 * ga_sub["surv"].mean(), 1),
                    CE7_Phantoms_Surviving=int((d0["is_ce7"] & d0["surv"]).sum()),
                    Med_Genes=round(sub["n_genes"].median(), 1),
                    CRC_Med_Shapley_pct=round(sub["crc_shap"].median(), 1),
                    CRC_Med_R=round(sub["crc_R"].median(), 2),
                    CRC_Pct_Parent_Rank1=round(sub["crc_ld"].median(), 1),
                    VHD8_Med_UMI_pct=round(sub["vhd8_umi"].median(), 1),
                    VHD8_Med_R=round(sub["vhd8_R"].median(), 2),
                    DepMap449_HeldOut_log2TPM=round(sub["dm449"].median(), 2),
                    DepMap1301_Med_CisCN_rho=round(sub["cn_rho"].median(), 3),
                )
            )
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(OUT_DIR / "v11_echopurge_6way_ablation.tsv", sep="\t", index=False)
    print("\nSix model variants")
    print(df_abl.to_string(index=False), flush=True)
    print(f"Part 1 & 2 completed in {time.time() - t0:.1f}s", flush=True)
    return (
        df_crc,
        crc_ref_df,
        {s: crc_pur_map[s] for s in sorted(surv_common)},
        {s: sig_genes_raw[s] for s in sorted(surv_common)},
    )


def _nmf_worker_30boot(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    ct, mode, cohort_name, raw_sub, W_full, init_st, g_idx, mp_rows, keep_gene_mask = args
    if keep_gene_mask is not None:
        raw_sub = raw_sub[keep_gene_mask]
        g_idx = g_idx[keep_gene_mask]
        W_full = W_full[np.concatenate([keep_gene_mask, keep_gene_mask])]

    n_st = len(init_st)
    n_g, n_s = raw_sub.shape
    if mode in ("floor_only", "echopurge_floor"):
        expr_pass = (raw_sub >= 1.0).mean(axis=1) >= 0.10
        scaled = np.zeros_like(raw_sub)
        if expr_pass.any():
            scaled[expr_pass] = _scale_rows_r(raw_sub[expr_pass])
    else:
        expr_pass = np.ones(n_g, dtype=bool)
        scaled = _scale_rows_r(raw_sub)

    if scaled.shape[0] < 4 or (np.abs(scaled).sum() == 0):
        return [
            dict(
                Cohort=cohort_name,
                Mode=mode,
                CellType=ct,
                State=fs,
                ID=f"{ct}_{fs}",
                n_markers_kept=0,
                pct_markers_expressed=0.0,
                state_med_expr=0.0,
                Z=0.0,
                Pass_QC=False,
            )
            for fs, _ in mp_rows
        ]

    H = _nmf_predict_scaled(W_full, scaled, np.random.default_rng(42), max_iter=300)
    ass = np.argmax(H, axis=0)
    ref_m = _avg_fc(scaled, g_idx, ass, n_st)

    # Uniform 30-bootstrap (exact match with original EcoTyper)
    boots = np.full((30, n_st), np.nan)
    for b in range(30):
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
            passed = bool(
                (n_mk >= 4)
                and (pct_ex >= 50.0)
                and (st_med >= 0.75)
                and np.isfinite(zs[si])
                and (zs[si] > 1.65)
            )
        out_rows.append(
            dict(
                Cohort=cohort_name,
                Mode=mode,
                CellType=ct,
                State=fs,
                ID=f"{ct}_{fs}",
                n_markers_kept=n_mk,
                pct_markers_expressed=round(pct_ex, 1),
                state_med_expr=round(st_med, 2),
                Z=round(z_val, 2),
                Pass_QC=passed,
            )
        )
    return out_rows


def run_heldout_depmap449_nmf_benchmark(expr_dm, dm_test_ids, crc_ref_df):
    """part 3: strictly out-OF-SAMPLE Held-Out DepMap (n=449) vs IMvigor210 (n=348) EcoTyper 69-State QC (30-bootstrap)."""
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("Held-out DepMap cell lines", flush=True)

    imv = (
        pd.read_table(IMV_PATH)
        .dropna(subset=["symbol"])
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    imv_cnt = imv.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
    dm449 = expr_dm.loc[:, dm_test_ids]

    # Exact 69 published Carcinoma states from Table S4A (strict denominator)
    t4a = pd.read_excel(DATA / "signatures/ecotyper_cell2021_tableS4.xlsx", sheet_name=0)
    # Match against v1 exact 69 IDs
    v1_df = pd.read_table(VER_DIR / "v1_ecotyper_recovery_significance_depmap.tsv")
    # Exact 69 published Carcinoma states in Luca et al. Cell 2021 Table S4A
    # (excludes the 2 unpublished GitHub W states Endothelial.cells_S03 & Fibroblasts_S07)
    pub69_ids = set(v1_df["ID"]) - {"Endothelial.cells_S03", "Fibroblasts_S07"}
    assert len(pub69_ids) == 69, f"Expected 69 published states, got {len(pub69_ids)}"
    print(
        f"Exact published Carcinoma states enforced: {len(pub69_ids)} (non-epi={sum(not x.startswith('Epithelial') for x in pub69_ids)}, epi={sum(x.startswith('Epithelial') for x in pub69_ids)})",
        flush=True,
    )

    ct_par = {
        "B.cells": "B",
        "PCs": "B",
        "CD4.T.cells": "T_NK",
        "CD8.T.cells": "T_NK",
        "NK.cells": "T_NK",
        "Dendritic.cells": "myeloid",
        "Mast.cells": "myeloid",
        "Monocytes.and.Macrophages": "myeloid",
        "PMNs": "Neutrophil",
        "Endothelial.cells": "stroma",
        "Fibroblasts": "stroma",
        "Epithelial.cells": "epithelial",
    }

    tasks = []
    for wf in sorted(ECO_W_DIR.glob("*__W.txt")):
        ct, k_str = wf.name.split("__")[:2]
        W_df = pd.read_table(wf, index_col=0)
        igi = pd.read_table(ECO_W_DIR / f"{ct}__{k_str}__initial_gene_info.txt")
        mp = pd.read_table(ECO_W_DIR / f"{ct}__{k_str}__mapping_to_initial_states.txt")
        genes = [r[:-5] for r in W_df.index if r.endswith("__pos")]
        igi_a = igi.set_index("Gene").loc[genes].reset_index()
        W_full = (
            W_df.reindex([g + "__pos" for g in genes] + [g + "__neg" for g in genes])
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        init_st = list(W_df.columns)
        s2i = {s: i for i, s in enumerate(init_st)}
        g_idx = np.array([s2i[s] for s in igi_a["State"]], dtype=np.int64)
        mp_rows = [
            (str(r["State"]), str(r["InitialState"]))
            for _, r in mp.iterrows()
            if f"{ct}_{r['State']}" in pub69_ids
        ]

        par = ct_par[ct]
        keep_mask = np.ones(len(genes), dtype=bool)
        if par != "epithelial":
            _, kept_set = echopurge_filter(genes, par, crc_ref_df, mode="M4b_Full_EchoPurge")
            # Re-evaluate gene-by-gene for W matrix mask
            r_col, cpm_col, mol_col = f"R_{par}", f"CPM_{par}", f"MolShare_{par}"
            mol_min = 0.15 if par == "Neutrophil" else 0.25
            for i, g in enumerate(genes):
                if g not in crc_ref_df.index:
                    keep_mask[i] = False
                    continue
                row = crc_ref_df.loc[g]
                dm_m, dm_9, cn_r = (
                    float(row["DepMapTrain_med_log2TPM"]),
                    float(row["DepMapTrain_q90_log2TPM"]),
                    float(row["DepMapTrain_cis_DNACN_rho"]),
                )
                sc_r, sc_c, sc_m = float(row[r_col]), float(row[cpm_col]), float(row[mol_col])
                ok = (
                    (not (np.isfinite(dm_m) and dm_m >= 1.0))
                    and (not (np.isfinite(dm_9) and dm_9 >= 3.0))
                    and (not (np.isfinite(cn_r) and cn_r >= 0.35))
                    and np.isfinite(sc_r)
                    and np.isfinite(sc_c)
                    and np.isfinite(sc_m)
                    and (sc_r >= 2.0)
                    and (sc_c >= 2.0)
                    and (sc_m >= mol_min)
                )
                keep_mask[i] = ok

        for cname, ex_df in [
            ("DepMap_449_HeldOutCarcinoma", dm449),
            ("IMvigor210_348_RealTumors", imv_log),
        ]:
            raw_sub = ex_df.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
            for mode in ["orig", "floor_only", "echopurge_floor"]:
                km = keep_mask if mode == "echopurge_floor" else None
                tasks.append((ct, mode, cname, raw_sub, W_full, init_st, g_idx, mp_rows, km))

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        res_nested = list(ex.map(_nmf_worker_30boot, tasks))
    df_nmf = pd.DataFrame([r for sub in res_nested for r in sub])
    df_nmf["is_non_epi"] = df_nmf["CellType"] != "Epithelial.cells"
    df_nmf.to_csv(OUT_DIR / "v11_echopurge_ecotyper69_heldout449_nmf_qc.tsv", sep="\t", index=False)

    summ = (
        df_nmf.groupby(["Cohort", "Mode", "is_non_epi"])
        .agg(
            n_states=("ID", "count"),
            n_pass=("Pass_QC", "sum"),
            pct_pass=("Pass_QC", lambda x: round(100.0 * x.mean(), 1)),
            n_ge4_markers=("n_markers_kept", lambda x: int((x >= 4).sum())),
        )
        .reset_index()
    )
    print(f"Strict 69-state 30-bootstrap NMF QC completed in {time.time() - t0:.1f}s:")
    print(summ.to_string(index=False), flush=True)
    return df_nmf


def run_within_lineage_substate_audit(surv_pur, surv_raw, meta_df):
    """part 4: Within-Lineage Fine Substate Resolution & Collapse Audit (Attack #6).
    Inside pure parent-lineage single cells of independent Visium HD 8 um (13 fine cell types),
    measure fine-substate discrimination (e.g., CD8 T vs CD4 T vs NK inside T_NK; Plasma vs B inside B;
    CAF vs Endothelial vs Smooth Muscle inside stroma; Macrophage vs cDC vs pDC vs Mast inside myeloid)
    before vs after EchoPurge + pairwise within-library gene-overlap collapse flag
    """
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("Substate resolution and panel overlap", flush=True)

    # Compute within-library same-parent pairwise gene redundancy (Jaccard & Szymkiewicz-Simpson overlap)
    collapse_rows = []
    by_lib_par = {}
    for sid in surv_pur:
        key = (str(meta_df.loc[sid, "library"]), str(meta_df.loc[sid, "named_parent"]))
        by_lib_par.setdefault(key, []).append(sid)

    for (lib, par), sids in sorted(by_lib_par.items()):
        if len(sids) < 2:
            continue
        raw_j, pur_j, pur_ov = [], [], []
        n_high_ov = 0
        n_pairs = 0
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                s1, s2 = sids[i], sids[j]
                r1, r2 = set(surv_raw[s1]), set(surv_raw[s2])
                p1, p2 = set(surv_pur[s1]), set(surv_pur[s2])
                raw_j.append(len(r1 & r2) / max(len(r1 | r2), 1))
                pj = len(p1 & p2) / max(len(p1 | p2), 1)
                ov = len(p1 & p2) / max(min(len(p1), len(p2)), 1)
                pur_j.append(pj)
                pur_ov.append(ov)
                if ov >= 0.75:
                    n_high_ov += 1
                n_pairs += 1
        collapse_rows.append(
            dict(
                library=lib,
                named_parent=par,
                n_states=len(sids),
                n_pairs=n_pairs,
                raw_med_jaccard=round(float(np.median(raw_j)), 3),
                pur_med_jaccard=round(float(np.median(pur_j)), 3),
                pur_med_overlap=round(float(np.median(pur_ov)), 3),
                pct_pairs_collapse_ge75=round(100.0 * n_high_ov / max(n_pairs, 1), 1),
            )
        )
    df_col = pd.DataFrame(collapse_rows)
    df_col.to_csv(OUT_DIR / "v11_within_lineage_substate_collapse.tsv", sep="\t", index=False)

    # Fine sub-celltype enrichment inside pure parent singlets on Visium hd 8 um (3 sections pooled)
    # Map explicit fine sub-lineages to test whether EchoPurge preserves CD8 vs CD4 vs NK, Plasma vs B, Endothelial vs CAF, Mast vs Mac vs DC
    fine_groups = {
        "CD8_T": ("T_NK", {"CD8 T cell"}),
        "CD4_T": ("T_NK", {"CD4 T cell", "Treg"}),
        "NK": ("T_NK", {"NK"}),
        "Plasma": ("B", {"Plasma"}),
        "B_cell": ("B", {"Mature B", "Memory B", "B cell"}),
        "Macrophage": ("myeloid", {"Macrophage", "Proliferating Macrophages"}),
        "DC": ("myeloid", {"cDC I", "mRegDC", "pDC"}),
        "Mast": ("myeloid", {"Mast"}),
        "CAF_Fibro": (
            "stroma",
            {
                "CAF",
                "Fibroblast",
                "Myofibroblast",
                "Proliferating Fibroblast",
                "Vascular Fibroblast",
            },
        ),
        "Endothelial": ("stroma", {"Endothelial", "Lymphatic Endothelial"}),
        "SmoothMuscle": ("stroma", {"Smooth Muscle", "vSM", "Pericytes"}),
    }

    def infer_fine_target(sid, par):
        sl = sid.lower()
        if par == "T_NK":
            if "cd8" in sl or "cytotoxic" in sl:
                return "CD8_T"
            if "cd4" in sl or "treg" in sl or "th1" in sl or "th2" in sl or "tfh" in sl:
                return "CD4_T"
            if "nk" in sl or "tank" in sl:
                return "NK"
        elif par == "B":
            if "plasma" in sl or "pc_" in sl or "pcs" in sl or "pc " in sl or "early-pc" in sl:
                return "Plasma"
            return "B_cell"
        elif par == "myeloid":
            if "mast" in sl:
                return "Mast"
            if "dc" in sl or "dendritic" in sl:
                return "DC"
            if "mac" in sl or "monoc" in sl or "tam" in sl:
                return "Macrophage"
        elif par == "stroma":
            if "endo" in sl or "ec_" in sl or "ec10" in sl or "goveia" in sl:
                return "Endothelial"
            if "smooth" in sl or "pericyte" in sl:
                return "SmoothMuscle"
            if "caf" in sl or "fibro" in sl:
                return "CAF_Fibro"
        return None

    fine_sids = [
        (sid, infer_fine_target(sid, str(meta_df.loc[sid, "named_parent"]))) for sid in surv_pur
    ]
    fine_sids = [(s, f) for s, f in fine_sids if f is not None]
    all_g = set().union(*(surv_raw[s] for s, _ in fine_sids), *(surv_pur[s] for s, _ in fine_sids))

    # Pool exact UMI counts per fine cell type across all 3 intact Visium hd 8 um sections
    fine_names = list(fine_groups.keys())
    pooled_cpm = {fn: {} for fn in fine_names}
    tot_counts = {fn: None for fn in fine_names}
    tot_libs = {fn: 0.0 for fn in fine_names}
    common_genes_v = None

    for patient, gsm in [("P1CRC", "GSM8594567"), ("P2CRC", "GSM8594568"), ("P5CRC", "GSM8594569")]:
        with gzip.open(VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz", "rb") as fh:
            meta_v = pd.read_parquet(io.BytesIO(fh.read()))
        with h5py.File(VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5", "r") as f:
            mg = f["matrix"]
            features = mg["features/name"].asstr()[:]
            f2i = {fn: i for i, fn in enumerate(features)}
            if common_genes_v is None:
                common_genes_v = sorted(g for g in all_g if g in f2i)
                for fn in fine_names:
                    tot_counts[fn] = np.zeros(len(common_genes_v), dtype=np.float64)
            gi_arr = np.array([f2i[g] for g in common_genes_v], dtype=np.int64)
            barcodes = mg["barcodes"].asstr()[:]
            indptr = mg["indptr"][:].astype("int64")
            tissue = meta_v.loc[meta_v.tissue.astype(int).eq(1)].set_index("barcode").loc[barcodes]
            singlet = (
                tissue.DeconvolutionClass.fillna("unclassified")
                .astype(str)
                .eq("singlet")
                .to_numpy()
            )
            label = tissue.DeconvolutionLabel1.fillna("unclassified").astype(str)
            fmasks = {
                fn: (singlet & label.isin(lset)).to_numpy() for fn, (_, lset) in fine_groups.items()
            }
            for st_i in range(0, len(barcodes), 16384):
                en = min(st_i + 16384, len(barcodes))
                sl = slice(indptr[st_i], indptr[en])
                sp = csc_matrix(
                    (mg["data"][sl], mg["indices"][sl], indptr[st_i : en + 1] - indptr[st_i]),
                    shape=(len(features), en - st_i),
                )
                sub = sp[gi_arr, :]
                lib = np.asarray(sp.sum(axis=0)).ravel()
                for fn in fine_names:
                    fm = fmasks[fn][st_i:en]
                    if fm.any():
                        tot_counts[fn] += np.asarray(sub[:, fm].sum(axis=1)).ravel()
                        tot_libs[fn] += float(lib[fm].sum())

    g2i_v = {g: i for i, g in enumerate(common_genes_v)}
    # For each fine-targeted signature, compute within-parent fine-substate fold enrichment (target fine CT CPM / sibling fine CTs in same parent lineage)
    sub_rows = []
    for sid, fine_t in fine_sids:
        par = fine_groups[fine_t][0]
        siblings = [fn for fn, (p0, _) in fine_groups.items() if p0 == par and fn != fine_t]

        def within_par_ratio(glist):
            pos = [g2i_v[g] for g in glist if g in g2i_v]
            if not pos or tot_libs[fine_t] <= 0:
                return np.nan, False
            t_cpm = tot_counts[fine_t][pos].sum() / tot_libs[fine_t] * 1e6
            sib_cpms = [
                tot_counts[sb][pos].sum() / tot_libs[sb] * 1e6
                for sb in siblings
                if tot_libs[sb] > 0
            ]
            if not sib_cpms:
                return np.nan, False
            sib_mean = float(np.mean(sib_cpms))
            sib_max = float(np.max(sib_cpms))
            return float((t_cpm + 1.0) / (sib_mean + 1.0)), bool(t_cpm >= sib_max)

        r_rat, r_top = within_par_ratio(surv_raw[sid])
        p_rat, p_top = within_par_ratio(surv_pur[sid])
        sub_rows.append(
            dict(
                sig_id=sid,
                library=meta_df.loc[sid, "library"],
                broad_parent=par,
                fine_target=fine_t,
                n_raw=len(surv_raw[sid]),
                n_pur=len(surv_pur[sid]),
                raw_within_parent_FE=round(r_rat, 2) if np.isfinite(r_rat) else np.nan,
                pur_within_parent_FE=round(p_rat, 2) if np.isfinite(p_rat) else np.nan,
                raw_fine_ranks_1=r_top,
                pur_fine_ranks_1=p_top,
            )
        )
    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(OUT_DIR / "v11_within_lineage_substate_fidelity.tsv", sep="\t", index=False)
    print(
        f"Within-parent fine substate fidelity across {len(df_sub)} fine-annotated surviving signatures ({time.time() - t0:.1f}s):"
    )
    print(
        f"  Fine substate ranks #1 inside parent lineage: Raw = {100 * df_sub['raw_fine_ranks_1'].mean():.1f}% ({df_sub['raw_fine_ranks_1'].sum()}/{len(df_sub)}) --> EchoPurge = {100 * df_sub['pur_fine_ranks_1'].mean():.1f}% ({df_sub['pur_fine_ranks_1'].sum()}/{len(df_sub)})"
    )
    print(
        f"  Within-parent fold enrichment (target vs sibling): Raw med = {df_sub['raw_within_parent_FE'].median():.2f}x --> EchoPurge med = {df_sub['pur_within_parent_FE'].median():.2f}x"
    )
    print(
        "\nWithin-library pairwise gene collapse summary (libraries with >=2 same-parent states):"
    )
    print(
        df_col.sort_values("pct_pairs_collapse_ge75", ascending=False)
        .head(15)
        .to_string(index=False),
        flush=True,
    )
    return df_sub, df_col


def run_imvigor210_clinical_and_tcga_v12(surv_pur, surv_raw, meta_df, cat_df):
    """part 5: IMvigor210 Clinical Anti-PD-L1 Response (CR/PR vs SD/PD AUROC + TMB-adjusted OS, n=348)
    and TCGA Pan-Cancer (n=9,384) + Visium 56um Impact of EchoPurge
    """
    t0 = time.time()
    print("\n" + "=" * 95, flush=True)
    print("IMvigor210 response and survival", flush=True)

    # IMvigor210 expression & clinical response
    imv = (
        pd.read_table(IMV_PATH)
        .dropna(subset=["symbol"])
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    imv_cnt = imv.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
    clin = pd.read_table(IMV_CLIN_PATH).set_index("sample")
    common_s = imv_log.columns.intersection(clin.index)
    imv_log = imv_log.loc[:, common_s]
    clin = clin.loc[common_s].copy()

    all_cat_genes = {
        s: g["gene"].astype(str).unique().tolist() for s, g in cat_df.groupby("sig_id", sort=False)
    }
    # Score all 522 raw signatures + surviving EchoPurge signatures on IMvigor210
    sc_dict = {f"CAT||{s}": gl for s, gl in all_cat_genes.items()}
    for sid in surv_pur:
        sc_dict[f"PUR||{sid}"] = surv_pur[sid]
    imv_sc = score_signatures(imv_log, sc_dict)

    # Evaluate CR/PR vs SD/PD AUROC, Mann-Whitney P, and Cox OS (univariate + TMB-adjusted + non-parent adjusted)
    resp_mask = clin["binaryResponse"].isin(["CR/PR", "SD/PD"]).to_numpy()
    y_resp = (clin.loc[resp_mask, "binaryResponse"] == "CR/PR").astype(int).to_numpy()
    os_mask = (clin["os"].notna() & clin["censOS"].notna() & (clin["os"] > 0)).to_numpy()
    st_imv = prepare_strata_index(
        clin.loc[os_mask, "os"].to_numpy(dtype=np.float64),
        clin.loc[os_mask, "censOS"].to_numpy(dtype=np.int32),
        np.zeros(int(os_mask.sum()), dtype=int),
    )
    tmb_ok = os_mask & clin["FMOne mutation burden per MB"].notna().to_numpy()
    tmb_v = np.log1p(clin.loc[tmb_ok, "FMOne mutation burden per MB"].to_numpy(dtype=np.float64))
    tmb_z = (tmb_v - tmb_v.mean()) / tmb_v.std(ddof=1)
    st_tmb = prepare_strata_index(
        clin.loc[tmb_ok, "os"].to_numpy(dtype=np.float64),
        clin.loc[tmb_ok, "censOS"].to_numpy(dtype=np.int32),
        np.zeros(int(tmb_ok.sum()), dtype=int),
    )
    caf_imv = imv_sc.loc["CAT||Bagaev::CAF"].to_numpy(dtype=np.float64)
    pro_imv = imv_sc.loc["CAT||Bagaev::Proliferation_rate"].to_numpy(dtype=np.float64)

    imv_rows = []
    for sid in sorted(all_cat_genes.keys()):
        x = imv_sc.loc[f"CAT||{sid}"].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all() or np.std(x) < 1e-6:
            continue
        auc_r = float(roc_auc_score(y_resp, x[resp_mask]))
        _, p_r = mannwhitneyu(x[resp_mask][y_resp == 1], x[resp_mask][y_resp == 0])
        _, _, z_os = None, None, fast_strat_cox_breslow(st_imv, x[os_mask, None])[1]
        z_tmb = fast_strat_cox_breslow(st_tmb, np.column_stack([x[tmb_ok], tmb_z]))[1]
        z_caf_pro = fast_strat_cox_breslow(
            st_imv, np.column_stack([x[os_mask], caf_imv[os_mask], pro_imv[os_mask]])
        )[1]

        pur_auc = pur_z = pur_tmb = np.nan
        if sid in surv_pur:
            xp = imv_sc.loc[f"PUR||{sid}"].to_numpy(dtype=np.float64)
            if np.isfinite(xp).all() and np.std(xp) > 1e-6:
                pur_auc = float(roc_auc_score(y_resp, xp[resp_mask]))
                pur_z = fast_strat_cox_breslow(st_imv, xp[os_mask, None])[1]
                pur_tmb = fast_strat_cox_breslow(st_tmb, np.column_stack([xp[tmb_ok], tmb_z]))[1]
        imv_rows.append(
            dict(
                sig_id=sid,
                library=meta_df.loc[sid, "library"],
                named_parent=meta_df.loc[sid, "named_parent"],
                ecotype=meta_df.loc[sid, "ecotype"]
                if pd.notna(meta_df.loc[sid, "ecotype"])
                else "",
                IMv_raw_AUROC=round(auc_r, 3),
                IMv_raw_resp_P=float(f"{p_r:.3e}"),
                IMv_raw_OS_Z=round(z_os, 2),
                IMv_raw_OS_Z_tmbAdj=round(z_tmb, 2),
                IMv_raw_OS_Z_cafProAdj=round(z_caf_pro, 2),
                IMv_pur_AUROC=round(pur_auc, 3) if np.isfinite(pur_auc) else np.nan,
                IMv_pur_OS_Z=round(pur_z, 2) if np.isfinite(pur_z) else np.nan,
                IMv_pur_OS_Z_tmbAdj=round(pur_tmb, 2) if np.isfinite(pur_tmb) else np.nan,
            )
        )
    df_imv = pd.DataFrame(imv_rows)
    df_imv.to_csv(
        OUT_DIR / "v11_imvigor210_clinical_response_and_survival.tsv", sep="\t", index=False
    )
    print(
        f"IMvigor210 clinical response (n={resp_mask.sum()} evaluable, {y_resp.sum()} CR/PR) & OS (n={os_mask.sum()}) done in {time.time() - t0:.1f}s!"
    )
    chk = [
        "Bagaev::T_cells",
        "Bagaev::CAF",
        "Danaher2017::CD8_T_cells",
        "EcoTyper::CD8 T cells S03",
        "EcoTyper::Fibroblasts S03",
        "EcoTyper::Monocytes/Macrophages S06",
        "EcoTyper::Dendritic cells S08",
        "EcoTyper::Mast cells S05",
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Monocytes/Macrophages S08",
        "EcoTyper::Plasma cells S06",
        "YangCell2024::c20_early-PC_RGS13",
        "YangCell2024::c05_classical-Bm_GPR183",
        "xCell::Plasma cells",
        "TangCell2023::CD56dimCD16hi-c6-DNAJB1_top50",
        "WuCell2024::HLA-DR+CD74+_top20",
    ]
    print(
        df_imv[df_imv["sig_id"].isin(chk)][
            [
                "sig_id",
                "IMv_raw_AUROC",
                "IMv_pur_AUROC",
                "IMv_raw_OS_Z",
                "IMv_pur_OS_Z",
                "IMv_raw_OS_Z_cafProAdj",
            ]
        ].to_string(index=False),
        flush=True,
    )

    # TCGA Pan-Cancer (n=9,384) & Visium hd 56 um (32,808 tiles) Raw vs EchoPurge
    t1 = time.time()
    surv = pd.read_table(TCGA_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp.tsv")
    surv = (
        surv[
            surv["sample"].astype(str).str.endswith("-01")
            & surv["OS"].notna()
            & surv["OS.time"].notna()
            & (surv["OS.time"] > 0)
        ]
        .drop_duplicates("_PATIENT", keep="first")
        .set_index("sample")
    )
    with gzip.open(
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz", "rt"
    ) as f:
        hdr = f.readline().strip().split("\t")
    ms = [c for c in hdr[1:] if c in surv.index]
    tcga = pd.read_table(
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
        usecols=[hdr[0]] + ms,
        index_col=0,
        dtype={c: np.float32 for c in ms},
    )
    tcga = tcga[~tcga.index.duplicated(keep="first")]
    surv_m = surv.loc[tcga.columns].copy()
    sm = ~surv_m["cancer type abbreviation"].isin(HEME_EXCL)
    tcga_s, surv_s = tcga.loc[:, sm], surv_m.loc[sm].copy()

    sc_t = {anc_nm: all_cat_genes[anc_nm] for anc_nm, _ in DONOR_ANCHORS}
    for sid in surv_raw:
        sc_t[f"RAW||{sid}"] = surv_raw[sid]
        sc_t[f"PUR||{sid}"] = surv_pur[sid]
    sc_df = score_signatures(tcga_s, sc_t)
    anc_names = [a[0] for a in DONOR_ANCHORS]
    anc_lins = [a[1] for a in DONOR_ANCHORS]
    X_anc = np.column_stack([sc_df.loc[nm].to_numpy(dtype=np.float64) for nm in anc_names])

    t_os = surv_s["OS.time"].to_numpy(dtype=np.float64)
    e_os = surv_s["OS"].to_numpy(dtype=np.int32)
    st_arr = surv_s["cancer type abbreviation"].astype(str).to_numpy()
    dss_v = (
        surv_s["DSS"].notna() & surv_s["DSS.time"].notna() & (surv_s["DSS.time"] > 0)
    ).to_numpy()

    payload = dict(
        X_anc=X_anc,
        anc_lins=anc_lins,
        dss_v=dss_v,
        st_os=prepare_strata_index(t_os, e_os, st_arr),
        st_dss=prepare_strata_index(
            surv_s.loc[dss_v, "DSS.time"].to_numpy(dtype=np.float64),
            surv_s.loc[dss_v, "DSS"].to_numpy(dtype=np.int32),
            st_arr[dss_v],
        ),
    )
    tasks = []
    for sid in surv_raw:
        par = str(meta_df.loc[sid, "named_parent"])
        tasks.append((f"RAW||{sid}", sc_df.loc[f"RAW||{sid}"].to_numpy(dtype=np.float64), par))
        tasks.append((f"PUR||{sid}", sc_df.loc[f"PUR||{sid}"].to_numpy(dtype=np.float64), par))
    with ProcessPoolExecutor(
        max_workers=N_WORKERS, initializer=_init_cox, initargs=(payload,)
    ) as ex:
        cox_res = dict((r[0], r[1:]) for r in ex.map(_cox_worker, tasks, chunksize=16))

    # Visium hd 56 um (32,808 tiles)
    all_v_genes = set().union(*surv_raw.values(), *surv_pur.values())
    sids_sorted = sorted(surv_raw)
    v56 = {
        s: {
            k: []
            for k in [
                "raw_zero_pct",
                "pur_zero_pct",
                "raw_umi_pct",
                "pur_umi_pct",
                "raw_rho_par",
                "pur_rho_par",
                "raw_rho_hij",
                "pur_rho_hij",
            ]
        }
        for s in sids_sorted
    }

    for patient, gsm in [("P1CRC", "GSM8594567"), ("P2CRC", "GSM8594568"), ("P5CRC", "GSM8594569")]:
        with gzip.open(VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz", "rb") as fh:
            meta_v = pd.read_parquet(io.BytesIO(fh.read()))
        with h5py.File(VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5", "r") as f:
            mg = f["matrix"]
            features = mg["features/name"].asstr()[:]
            f2i = {fn: i for i, fn in enumerate(features)}
            keep_g = sorted(g for g in all_v_genes if g in f2i)
            gi_arr = np.array([f2i[g] for g in keep_g], dtype=np.int64)
            g_pos = {g: i for i, g in enumerate(keep_g)}
            barcodes = mg["barcodes"].asstr()[:]
            indptr = mg["indptr"][:].astype("int64")
            tissue = meta_v.loc[meta_v.tissue.astype(int).eq(1)].set_index("barcode").loc[barcodes]
            rows = np.array([int(b.split("_")[2]) for b in barcodes], dtype=np.int32)
            cols = np.array([int(b.split("_")[3].split("-")[0]) for b in barcodes], dtype=np.int32)
            tile_keys = (rows // 7) * 100000 + (cols // 7)
            uniq_tiles, tile_inv, tile_cnts = np.unique(
                tile_keys, return_inverse=True, return_counts=True
            )
            valid_ids = np.flatnonzero(tile_cnts >= 20)
            n_tiles = len(valid_ids)
            o2n = np.full(len(uniq_tiles), -1, dtype=np.int32)
            o2n[valid_ids] = np.arange(n_tiles, dtype=np.int32)
            bin_tile = o2n[tile_inv]
            singlet = (
                tissue.DeconvolutionClass.fillna("unclassified")
                .astype(str)
                .eq("singlet")
                .to_numpy()
            )
            label = tissue.DeconvolutionLabel1.fillna("unclassified").astype(str)
            cmasks = {
                c: (singlet & label.isin(ls)).to_numpy() for c, ls in COMPARTMENTS_VHD.items()
            }

            tile_gene = np.zeros((n_tiles, len(gi_arr)), dtype=np.float32)
            tile_lib = np.zeros(n_tiles, dtype=np.float64)
            tile_comp_cnt = np.zeros((n_tiles, len(COMP_NAMES)), dtype=np.int32)
            tile_comp_gene = {
                c: np.zeros((n_tiles, len(gi_arr)), dtype=np.float32) for c in COMP_NAMES
            }

            for st_i in range(0, len(barcodes), 16384):
                en = min(st_i + 16384, len(barcodes))
                bt = bin_tile[st_i:en]
                ok = bt >= 0
                if not ok.any():
                    continue
                sl = slice(indptr[st_i], indptr[en])
                sp = csc_matrix(
                    (mg["data"][sl], mg["indices"][sl], indptr[st_i : en + 1] - indptr[st_i]),
                    shape=(len(features), en - st_i),
                )
                lib = np.asarray(sp.sum(axis=0)).ravel()
                sub = sp[gi_arr, :].tocsr()[:, ok]
                bt_ok = bt[ok]
                np.add.at(tile_lib, bt_ok, lib[ok])
                coo = sub.tocoo()
                np.add.at(tile_gene, (bt_ok[coo.col], coo.row), coo.data)
                for ci, c in enumerate(COMP_NAMES):
                    cm = cmasks[c][st_i:en][ok]
                    if cm.any():
                        np.add.at(tile_comp_cnt[:, ci], bt_ok[cm], 1)
                        sub_c = sub[:, cm].tocoo()
                        bt_c = bt_ok[cm]
                        np.add.at(tile_comp_gene[c], (bt_c[sub_c.col], sub_c.row), sub_c.data)

        cp10k = np.log1p(tile_gene / np.maximum(tile_lib[:, None], 1.0) * 1e4).astype(np.float64)
        mu = cp10k.mean(axis=0, keepdims=True)
        sd = cp10k.std(axis=0, ddof=1, keepdims=True)
        sd[sd == 0] = 1.0
        z_tile = (cp10k - mu) / sd
        comp_frac = tile_comp_cnt / np.maximum(tile_comp_cnt.sum(axis=1, keepdims=True), 1.0)
        tot_sing_gene = sum(tile_comp_gene.values())
        top10_n = max(1, int(round(0.10 * n_tiles)))

        for sid in sids_sorted:
            par = str(meta_df.loc[sid, "named_parent"])
            pi = COMP_NAMES.index(par)
            for tag, glist in [("raw", surv_raw[sid]), ("pur", surv_pur[sid])]:
                pos = [g_pos[g] for g in glist if g in g_pos]
                if len(pos) < 2:
                    continue
                sc = z_tile[:, pos].mean(axis=1)
                top_ix = np.argpartition(sc, -top10_n)[-top10_n:]
                v56[sid][f"{tag}_zero_pct"].append(
                    100.0 * float((tile_comp_cnt[top_ix, pi] == 0).mean())
                )
                pu = float(tile_comp_gene[par][top_ix][:, pos].sum())
                su = float(tot_sing_gene[top_ix][:, pos].sum())
                v56[sid][f"{tag}_umi_pct"].append(100.0 * pu / su if su > 0 else np.nan)
                rhos = [
                    float(spearmanr(sc, comp_frac[:, ci]).statistic)
                    for ci in range(len(COMP_NAMES))
                ]
                v56[sid][f"{tag}_rho_par"].append(rhos[pi])
                v56[sid][f"{tag}_rho_hij"].append(
                    max(rhos[ci] for ci in range(len(COMP_NAMES)) if ci != pi)
                )

    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv").set_index("sig_id")
    out_rows = []
    for sid in sids_sorted:
        par = str(meta_df.loc[sid, "named_parent"])
        par_idx = [i for i, ln in enumerate(anc_lins) if ln == par]
        r_v = sc_df.loc[f"RAW||{sid}"].to_numpy(dtype=np.float64)
        p_v = sc_df.loc[f"PUR||{sid}"].to_numpy(dtype=np.float64)
        r_par = (
            float(max(spearmanr(r_v, X_anc[:, i]).statistic for i in par_idx))
            if par_idx
            else np.nan
        )
        p_par = (
            float(max(spearmanr(p_v, X_anc[:, i]).statistic for i in par_idx))
            if par_idx
            else np.nan
        )
        rz_u, rz_np, rd_u, rd_np = cox_res[f"RAW||{sid}"]
        pz_u, pz_np, pd_u, pd_np = cox_res[f"PUR||{sid}"]
        row = dict(
            sig_id=sid,
            library=meta_df.loc[sid, "library"],
            named_parent=par,
            was_hijacked_46t=bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False,
            n_raw=len(surv_raw[sid]),
            n_pur=len(surv_pur[sid]),
            TCGA_raw_par_rho=round(r_par, 3),
            TCGA_pur_par_rho=round(p_par, 3),
            TCGA_raw_OS_Z_uni=rz_u,
            TCGA_raw_OS_Z_np=rz_np,
            TCGA_pur_OS_Z_uni=pz_u,
            TCGA_pur_OS_Z_np=pz_np,
            TCGA_raw_DSS_Z_uni=rd_u,
            TCGA_pur_DSS_Z_uni=pd_u,
        )
        for k in [
            "raw_zero_pct",
            "pur_zero_pct",
            "raw_umi_pct",
            "pur_umi_pct",
            "raw_rho_par",
            "pur_rho_par",
            "raw_rho_hij",
            "pur_rho_hij",
        ]:
            row[f"VHD56_{k}"] = (
                round(float(np.nanmedian(v56[sid][k])), 2) if v56[sid][k] else np.nan
            )
        out_rows.append(row)

    df_tv = pd.DataFrame(out_rows)
    df_tv.to_csv(OUT_DIR / "v11_echopurge_tcga_and_visium56_impact.tsv", sep="\t", index=False)
    hij = df_tv[df_tv["was_hijacked_46t"]]
    print(
        f"\nTCGA & Visium 56um Summary (n={len(df_tv)} surviving, n={len(hij)} previously cross-lineage dominated; {time.time() - t1:.1f}s)"
    )
    print(
        f"  [TCGA All n={len(df_tv)}] Parent anchor rho: {df_tv['TCGA_raw_par_rho'].median():.3f} -> {df_tv['TCGA_pur_par_rho'].median():.3f}"
    )
    print(
        f"  [TCGA Hijacked n={len(hij)}] Parent anchor rho: {hij['TCGA_raw_par_rho'].median():.3f} -> {hij['TCGA_pur_par_rho'].median():.3f}"
    )
    print(
        f"  [Visium 56um Hijacked n={len(hij)}] Parent UMI: {hij['VHD56_raw_umi_pct'].median():.1f}% -> {hij['VHD56_pur_umi_pct'].median():.1f}%; rho_par: {hij['VHD56_raw_rho_par'].median():.3f} -> {hij['VHD56_pur_rho_par'].median():.3f}; rho_hij: {hij['VHD56_raw_rho_hij'].median():.3f} -> {hij['VHD56_pur_rho_hij'].median():.3f}"
    )
    # Check previously degraded Macrophage controls
    for s_chk in [
        "EcoTyper::Monocytes/Macrophages S03",
        "SalcherS5::Macrophage",
        "Bagaev::Macrophages",
        "Danaher2017::CD8_T_cells",
        "Bagaev::Neutrophil_signature",
    ]:
        sub = df_tv[df_tv["sig_id"] == s_chk]
        if len(sub):
            r = sub.iloc[0]
            print(
                f"  [Sanity Check] {s_chk}: n={r['n_raw']}->{r['n_pur']}, TCGA par={r['TCGA_raw_par_rho']}->{r['TCGA_pur_par_rho']}, VHD56 UMI={r['VHD56_raw_umi_pct']}%->{r['VHD56_pur_umi_pct']}%"
            )
        else:
            print(f"  [Sanity Check] {s_chk}: NOT IN SURVIVING")


def main():
    t0 = time.time()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    grade_df = pd.read_table(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv")
    all_genes = set(cat_df["gene"].astype(str).unique())

    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, gene_cis_rho_all = load_depmap_split(
        all_genes
    )
    samples_all = load_46_tumors()
    df_crc, crc_ref_df, surv_pur, surv_raw = run_4fold_loco_and_6way_ablation(
        cat_df,
        meta_df,
        grade_df,
        samples_all,
        expr_dm,
        dm_train_ids,
        dm_test_ids,
        gene_cis_rho_train,
        gene_cis_rho_all,
    )
    run_heldout_depmap449_nmf_benchmark(expr_dm, dm_test_ids, crc_ref_df)
    run_within_lineage_substate_audit(surv_pur, surv_raw, meta_df)
    run_imvigor210_clinical_and_tcga_v12(surv_pur, surv_raw, meta_df, cat_df)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
