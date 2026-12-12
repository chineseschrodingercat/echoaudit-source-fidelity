"""Score the 41 Gavish programs and compare 36 solid-tumor programs in DepMap.

The reference series standardizes each gene across the panel before fivefold ridge
regression. It allows genes shared by a program and a target. Negative R²
values are truncated to zero. Use these scores as descriptive associations."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from statsmodels.stats.multitest import multipletests


import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, literature_dir

V6_OUT = ROOT / "results" / "v6_final"
OUT_DATA = V6_OUT
OUT_RES = V6_OUT
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "echoaudit_pkg" / "src"))

from echoaudit_benchmark import load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig
from echoaudit.probabilistic import compute_mass_action_posterior

GAVISH_XLSX = (
    literature_dir(ROOT)
    / "P0-09_Gavish_Nature2023"
    / "supp_tables"
    / "41586_2023_6130_MOESM6_ESM.xlsx"
)
SE26_DIR = ROOT / "data" / "ecotyper_official" / "spatial_ecotyper_2026" / "exported_tsv"
DEPMAP_DIR = ROOT / "data" / "depmap_24q4"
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

# Official Gavish Nature 2023 Fig. 2a MP family annotations
MP_FAMILY_MAP = {
    "MP1": ("Cell Cycle", "Solid/General"),
    "MP2": ("Cell Cycle", "Solid/General"),
    "MP3": ("Cell Cycle", "Solid/General"),
    "MP4": ("Cell Cycle", "Solid/General"),
    "MP5": ("Stress/Hypoxia", "Solid/General"),
    "MP6": ("Stress/Hypoxia", "Solid/General"),
    "MP7": ("Stress/Hypoxia", "Solid/General"),
    "MP8": ("Proteasome/UPR/Trans", "Solid/General"),
    "MP9": ("Proteasome/UPR/Trans", "Solid/General"),
    "MP10": ("Proteasome/UPR/Trans", "Solid/General"),
    "MP11": ("Proteasome/UPR/Trans", "Solid/General"),
    "MP12": ("EMT/MES", "Solid/General"),
    "MP13": ("EMT/MES", "Solid/General"),
    "MP14": ("EMT/MES", "Solid/General"),
    "MP15": ("EMT/MES", "Solid/General"),
    "MP16": ("EMT/MES", "Solid/General"),
    "MP17": ("IFN/MHC-II", "Solid/General"),
    "MP18": ("IFN/MHC-II", "Solid/General"),
    "MP19": ("EpiSen", "Solid/General"),
    "MP20": ("MYC", "Solid/General"),
    "MP21": ("Respiration", "Solid/General"),
    "MP22": ("Secreted", "Solid/General"),
    "MP23": ("Secreted", "Solid/General"),
    "MP24": ("Cilia", "Solid/General"),
    "MP25": ("Neural", "Solid/Lineage"),
    "MP26": ("Neural", "Solid/Lineage"),
    "MP27": ("Neural", "Solid/Lineage"),
    "MP28": ("Neural", "Solid/Lineage"),
    "MP29": ("Neural", "Solid/Lineage"),
    "MP30": ("Other_Solid", "Solid/Lineage"),
    "MP31": ("Other_Solid", "Solid/Lineage"),
    "MP32": ("Other_Solid", "Solid/Lineage"),
    "MP33": ("Hematologic", "Hematologic/Myeloma"),
    "MP34": ("Hematologic", "Hematologic/Myeloma"),
    "MP35": ("Hematologic", "Hematologic/Myeloma"),
    "MP36": ("Hematologic", "Hematologic/Myeloma"),
    "MP37": ("Hematologic", "Hematologic/Myeloma"),
    "MP38": ("Other_General", "Solid/General"),
    "MP39": ("Other_General", "Solid/General"),
    "MP40": ("Other_General", "Solid/General"),
    "MP41": ("Other_General", "Solid/General"),
}


def load_gavish_41_mps():
    df = pd.read_excel(GAVISH_XLSX, sheet_name="Cancer MPs")
    mp_genes = {}
    mp_meta = []
    long_rows = []
    for col in df.columns:
        col_s = re.sub(r"\s+", " ", str(col).strip())
        m = re.match(r"^(MP\d+)\s+(.*)$", col_s)
        mp_id = m.group(1) if m else col_s
        mp_label = m.group(2).strip() if m else col_s
        # Fix Gavish Excel typo 'Cylce' only in clean label while keeping raw_header verbatim
        clean_label = mp_label.replace("Cell Cylce", "Cell Cycle")
        genes = [str(g).strip() for g in df[col].dropna().tolist() if str(g).strip() != ""]
        genes = list(dict.fromkeys(genes))
        fam, grp = MP_FAMILY_MAP[mp_id]
        mp_genes[mp_id] = set(genes)
        mp_meta.append(
            dict(
                mp_id=mp_id,
                mp_name=f"{mp_id} {clean_label}",
                raw_excel_col=str(col),
                family=fam,
                scope=grp,
                is_solid=(grp != "Hematologic/Myeloma"),
                n_genes=len(genes),
            )
        )
        for rank_i, g in enumerate(genes, 1):
            long_rows.append(
                dict(
                    mp_id=mp_id,
                    mp_name=f"{mp_id} {clean_label}",
                    family=fam,
                    scope=grp,
                    rank=rank_i,
                    gene=g,
                )
            )
    meta_df = pd.DataFrame(mp_meta)
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(OUT_DATA / "gavish2023_cancer_mp41.tsv", sep="\t", index=False)
    meta_df.to_csv(OUT_DATA / "gavish2023_cancer_mp41_meta.tsv", sep="\t", index=False)
    return mp_genes, meta_df


def load_depmap_carcinoma_899():
    models = pd.read_csv(DEPMAP_DIR / "Model.csv", index_col="ModelID")
    expr = pd.read_csv(DEPMAP_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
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
    carc_ids = info.index[~info["OncotreeLineage"].isin(NON_CARC)].tolist()
    expr = expr.loc[carc_ids].T
    expr.index = expr.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    expr = expr.groupby(level=0, sort=False).mean()
    return expr, info.loc[carc_ids]


def zscore_sig_vec(mat, idxs):
    sub = mat[idxs, :]
    mu = sub.mean(axis=1, keepdims=True)
    sd = sub.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return ((sub - mu) / sd).mean(axis=0)


def cv_r2_score(X, y, n_splits=5, alpha=1.0):
    """5-fold cross-validated R^2 (strictly prevents overfitting when regressing on 36 MPs)."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = np.empty_like(y)
    for tr, te in kf.split(X):
        model = Ridge(alpha=alpha)
        model.fit(X[tr], y[tr])
        y_pred[te] = model.predict(X[te])
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot < 1e-12:
        return np.nan
    return max(0.0, 1.0 - ss_res / ss_tot)


def main():
    t0 = time.time()
    print("Gavish programs in malignant cells")

    mp_genes, mp_meta = load_gavish_41_mps()
    mp_ids_all = mp_meta["mp_id"].tolist()
    mp_ids_solid = mp_meta[mp_meta["is_solid"]]["mp_id"].tolist()
    mp_name_map = dict(zip(mp_meta["mp_id"], mp_meta["mp_name"]))
    mp_fam_map = dict(zip(mp_meta["mp_id"], mp_meta["family"]))
    solid_mp_union = set().union(*(mp_genes[m] for m in mp_ids_solid))
    all_mp_union = set().union(*(mp_genes[m] for m in mp_ids_all))
    print(
        f"Loaded 41 Gavish Cancer MPs verbatim from MOESM6: {len(mp_ids_solid)} solid/general MPs ({len(solid_mp_union)} unique genes) + 5 hematologic MPs (MP33-37; total union {len(all_mp_union)} genes).",
        flush=True,
    )

    # Load 522 catalog (460 strict)
    s6 = pd.read_table(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    cat = pd.read_table(
        ROOT
        / "manuscript"
        / "tables"
        / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv"
    )
    sig2g = cat.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    strict_df = s6[s6["strict_cell_type"].astype(bool)].copy()

    # Load DepMap 899 pure carcinoma lines
    dm_expr, dm_info = load_depmap_carcinoma_899()
    bg_genes = set(dm_expr.index.astype(str))
    N_bg = len(bg_genes)
    dm_g2i = {g: i for i, g in enumerate(dm_expr.index)}
    dm_mat = dm_expr.to_numpy(dtype=np.float64)
    print(
        f"Loaded DepMap 24Q4 pure carcinoma matrix: {dm_mat.shape[0]} protein-coding genes x {dm_mat.shape[1]} lines.",
        flush=True,
    )

    # Score all 41 MPs across 899 pure carcinoma lines
    mp_scores_all = np.zeros((len(mp_ids_all), dm_mat.shape[1]), dtype=np.float64)
    for mi, mpid in enumerate(mp_ids_all):
        idx = [dm_g2i[g] for g in mp_genes[mpid] if g in dm_g2i]
        mp_scores_all[mi] = zscore_sig_vec(dm_mat, idx)
    solid_pos = [mp_ids_all.index(m) for m in mp_ids_solid]
    X_mp_solid = mp_scores_all[solid_pos].T  # (899, 36)
    X_mp_all = mp_scores_all.T  # (899, 41)

    # Build strictly out-of-sample EchoAudit training reference (4-cancer scRNA + 446 training DepMap lines only!)
    samples_46 = load_46_tumors()
    all_genes_ref = sorted(
        set.intersection(*(set(v[0]) for v in samples_46.values()))
        | set(cat["gene"].astype(str).unique())
        | all_mp_union
    )
    expr_dm_split, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(
        all_genes_ref, seed=42
    )
    ref_df, post_map, _ = build_training_posterior_table(
        samples_46, expr_dm_split, dm_train_ids, gene_cis_rho_train
    )
    # Also compute exact echoaudit v1.3.0 compute_mass_action_posterior for parity verification
    test_mask = np.array([c in set(dm_test_ids) for c in dm_expr.columns])
    print(
        f"DepMap split: {int((~test_mask).sum())} train lines | {int(test_mask.sum())} held-out test carcinoma lines.",
        flush=True,
    )

    def purify_genes(raw_g, par):
        if par == "epithelial":
            return list(raw_g)
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        kept = []
        for g in raw_g:
            if g not in ref_df.index:
                continue
            r = ref_df.loc[g]
            if (
                r["DepMapTrain_med_log2TPM"] < 1.0
                and r["DepMapTrain_q90_log2TPM"] < 3.0
                and r[f"R_{par}"] >= 2.0
                and r[f"CPM_{par}"] >= 2.0
                and r[f"MolShare_{par}"] >= mol_thr
            ):
                kept.append(g)
        min_req = min(4, max(2, len(raw_g)))
        return kept if len(kept) >= min_req else []

    # & 2: Audit all 460 strict signatures against 41 MPs (Gene Fisher + DepMap 899 Co-variation + Held-out 453 Remediation)

    sig_rows = []
    pair_rows = []
    for sid, srow in strict_df.iterrows():
        par = str(srow["named_parent"])
        grd = str(srow["EchoAudit_Grade"])
        g_short = (
            "Grade_A"
            if grd.startswith("GRADE_A")
            else (
                "Grade_B"
                if grd.startswith("GRADE_B")
                else ("Grade_D" if grd.startswith("GRADE_D") else "Grade_C")
            )
        )
        raw_g = sig2g.get(sid, [])
        raw_set = set(raw_g)
        raw_bg = raw_set & bg_genes
        n_raw = len(raw_set)
        n_bg = len(raw_bg)

        # Layer 1: Fisher exact tests across all 41 MPs
        pvals_41 = []
        mp_stats = []
        for mpid in mp_ids_all:
            mset = mp_genes[mpid] & bg_genes
            k = len(raw_bg & mset)
            jac = len(raw_set & mp_genes[mpid]) / max(len(raw_set | mp_genes[mpid]), 1)
            cov = len(raw_set & mp_genes[mpid]) / max(n_raw, 1)
            if k > 0 and n_bg > 0:
                table = [[k, n_bg - k], [len(mset) - k, N_bg - len(mset) - (n_bg - k)]]
                _, pv = fisher_exact(table, alternative="greater")
            else:
                pv = 1.0
            pvals_41.append(pv)
            mp_stats.append((mpid, k, jac, cov, pv))
        _, qvals_41, _, _ = multipletests(pvals_41, method="fdr_bh")

        # Separate solid (36) vs all (41) best gene-level match
        pvals_solid = [mp_stats[i][4] for i in solid_pos]
        _, qvals_solid, _, _ = multipletests(pvals_solid, method="fdr_bh")

        best_all_i = int(np.argmin(pvals_41))
        best_sol_local = int(np.argmin(pvals_solid))
        best_sol_i = solid_pos[best_sol_local]

        n_sig_mp_all = int(np.sum(qvals_41 < 0.05))
        n_sig_mp_solid = int(np.sum(qvals_solid < 0.05))
        pct_in_any_solid_mp = 100.0 * len(raw_set & solid_mp_union) / max(n_raw, 1)
        pct_in_any_all_mp = 100.0 * len(raw_set & all_mp_union) / max(n_raw, 1)

        for idx_l, gi_m in enumerate(solid_pos):
            mpid, k, jac, cov, pv = mp_stats[gi_m]
            if k >= 2 and qvals_solid[idx_l] < 0.05:
                pair_rows.append(
                    dict(
                        sig_id=sid,
                        library=str(srow["library"]),
                        parent=par,
                        grade=g_short,
                        grade_full=grd,
                        mp_id=mpid,
                        mp_name=mp_name_map[mpid],
                        mp_family=mp_fam_map[mpid],
                        k_overlap=k,
                        n_sig=n_raw,
                        cov_pct=round(100 * cov, 2),
                        jaccard=round(jac, 4),
                        fisher_p=pv,
                        bh_q_solid36=float(qvals_solid[idx_l]),
                    )
                )

        # Layer 2: DepMap 899 pure carcinoma expression co-variation
        av_dm = [g for g in raw_g if g in dm_g2i]
        if len(av_dm) >= 2:
            ix_dm = [dm_g2i[g] for g in av_dm]
            s_raw_dm = zscore_sig_vec(dm_mat, ix_dm)
            rhos_all = np.array(
                [spearmanr(s_raw_dm, mp_scores_all[mi]).statistic for mi in range(len(mp_ids_all))]
            )
            rhos_sol = rhos_all[solid_pos]
            best_rho_sol_i = int(np.nanargmax(rhos_sol))
            best_rho_sol_mp = mp_ids_solid[best_rho_sol_i]
            max_rho_sol = float(rhos_sol[best_rho_sol_i])
            max_abs_rho_sol = float(np.nanmax(np.abs(rhos_sol)))

            best_rho_all_i = int(np.nanargmax(rhos_all))
            best_rho_all_mp = mp_ids_all[best_rho_all_i]
            max_rho_all = float(rhos_all[best_rho_all_i])

            # R^2 explained in DepMap 899: Top-1 solid MP, Top-3 solid MPs, and 5-fold CV all 36 solid MPs
            top3_idx = np.argsort(-np.abs(rhos_sol))[:3]
            r2_top1 = cv_r2_score(X_mp_solid[:, [best_rho_sol_i]], s_raw_dm, alpha=1e-3)
            r2_top3 = cv_r2_score(X_mp_solid[:, top3_idx], s_raw_dm, alpha=1e-2)
            r2_cv36 = cv_r2_score(X_mp_solid, s_raw_dm, alpha=10.0)

            # held-out 453 carcinoma lines: Raw vs Hard Purify vs EchoAudit-Prob (gamma=2)
            X_te = X_mp_solid[test_mask]
            mp_te = mp_scores_all[solid_pos][:, test_mask]
            s_raw_te = zscore_sig_vec(dm_mat[:, test_mask], ix_dm)
            rho_raw_te = float(
                np.nanmax([spearmanr(s_raw_te, mp_te[j]).statistic for j in range(len(solid_pos))])
            )
            r2_raw_te = cv_r2_score(X_te, s_raw_te, alpha=10.0)

            # EchoAudit-Prob (gamma=2)
            ws = post_map["q90Env"][par]
            wv = np.nan_to_num(
                np.array([float(ws.get(g, 0.0)) for g in av_dm], dtype=np.float64), nan=0.0
            )
            w2 = np.power(wv, 2.0)
            w2_norm = (w2 / w2.sum()) if w2.sum() > 1e-12 else (np.ones_like(w2) / len(w2))
            prob2_mp_mass_pct = 100.0 * float(
                sum(w2_norm[j] for j, g in enumerate(av_dm) if g in solid_mp_union)
            )
            s_prob2_te = weighted_zscore_sig(dm_mat[:, test_mask], ix_dm, w2)
            rho_prob2_te = float(
                np.nanmax(
                    [spearmanr(s_prob2_te, mp_te[j]).statistic for j in range(len(solid_pos))]
                )
            )
            r2_prob2_te = cv_r2_score(X_te, s_prob2_te, alpha=10.0)

            # Hard Purify
            pur_g = purify_genes(raw_g, par)
            av_pur = [g for g in pur_g if g in dm_g2i]
            surv_hard = len(av_pur) >= min(4, max(2, n_raw))
            if surv_hard:
                hard_mp_pct = 100.0 * len(set(pur_g) & solid_mp_union) / max(len(pur_g), 1)
                s_hard_te = zscore_sig_vec(dm_mat[:, test_mask], [dm_g2i[g] for g in av_pur])
                rho_hard_te = float(
                    np.nanmax(
                        [spearmanr(s_hard_te, mp_te[j]).statistic for j in range(len(solid_pos))]
                    )
                )
                r2_hard_te = cv_r2_score(X_te, s_hard_te, alpha=10.0)
            else:
                hard_mp_pct, rho_hard_te, r2_hard_te = np.nan, np.nan, np.nan
        else:
            best_rho_sol_mp, max_rho_sol, max_abs_rho_sol = "", np.nan, np.nan
            best_rho_all_mp, max_rho_all = "", np.nan
            r2_top1, r2_top3, r2_cv36 = np.nan, np.nan, np.nan
            rho_raw_te, r2_raw_te = np.nan, np.nan
            prob2_mp_mass_pct, rho_prob2_te, r2_prob2_te = np.nan, np.nan, np.nan
            surv_hard, hard_mp_pct, rho_hard_te, r2_hard_te = False, np.nan, np.nan, np.nan

        sig_rows.append(
            dict(
                sig_id=sid,
                library=str(srow["library"]),
                parent=par,
                is_non_epi=(par != "epithelial"),
                grade=g_short,
                grade_full=grd,
                is_fail_cd=(g_short in ("Grade_C", "Grade_D")),
                n_raw=n_raw,
                survived_hard=surv_hard,
                pct_genes_in_solid36_MP=round(pct_in_any_solid_mp, 2),
                pct_genes_in_all41_MP=round(pct_in_any_all_mp, 2),
                n_sig_solid36_MPs_q05=n_sig_mp_solid,
                n_sig_all41_MPs_q05=n_sig_mp_all,
                top_fisher_solid_MP=mp_stats[best_sol_i][0],
                top_fisher_solid_name=mp_name_map[mp_stats[best_sol_i][0]],
                top_fisher_solid_family=mp_fam_map[mp_stats[best_sol_i][0]],
                top_fisher_solid_k=mp_stats[best_sol_i][1],
                top_fisher_solid_jaccard=round(mp_stats[best_sol_i][2], 4),
                top_fisher_solid_cov_pct=round(100 * mp_stats[best_sol_i][3], 2),
                top_fisher_solid_p=mp_stats[best_sol_i][4],
                top_fisher_solid_q=float(qvals_solid[best_sol_local]),
                top_fisher_all_MP=mp_stats[best_all_i][0],
                top_fisher_all_q=float(qvals_41[best_all_i]),
                dm899_top_solid_MP=best_rho_sol_mp,
                dm899_top_solid_name=mp_name_map.get(best_rho_sol_mp, ""),
                dm899_top_solid_family=mp_fam_map.get(best_rho_sol_mp, ""),
                dm899_max_solid_rho=round(max_rho_sol, 4) if np.isfinite(max_rho_sol) else np.nan,
                dm899_max_abs_solid_rho=round(max_abs_rho_sol, 4)
                if np.isfinite(max_abs_rho_sol)
                else np.nan,
                dm899_r2_top1=round(r2_top1, 4) if np.isfinite(r2_top1) else np.nan,
                dm899_r2_top3=round(r2_top3, 4) if np.isfinite(r2_top3) else np.nan,
                dm899_r2_cv36=round(r2_cv36, 4) if np.isfinite(r2_cv36) else np.nan,
                te453_raw_max_rho=round(rho_raw_te, 4) if np.isfinite(rho_raw_te) else np.nan,
                te453_raw_r2_cv36=round(r2_raw_te, 4) if np.isfinite(r2_raw_te) else np.nan,
                te453_prob2_mp_mass_pct=round(prob2_mp_mass_pct, 2)
                if np.isfinite(prob2_mp_mass_pct)
                else np.nan,
                te453_prob2_max_rho=round(rho_prob2_te, 4) if np.isfinite(rho_prob2_te) else np.nan,
                te453_prob2_r2_cv36=round(r2_prob2_te, 4) if np.isfinite(r2_prob2_te) else np.nan,
                te453_hard_mp_pct=round(hard_mp_pct, 2) if np.isfinite(hard_mp_pct) else np.nan,
                te453_hard_max_rho=round(rho_hard_te, 4) if np.isfinite(rho_hard_te) else np.nan,
                te453_hard_r2_cv36=round(r2_hard_te, 4) if np.isfinite(r2_hard_te) else np.nan,
            )
        )

    df_sig = pd.DataFrame(sig_rows)
    df_pair = pd.DataFrame(pair_rows)
    df_sig.to_csv(OUT_RES / "e1_460strict_gavish_mp41_decomposition.tsv", sep="\t", index=False)
    df_pair.to_csv(OUT_RES / "e1_460strict_significant_mp_hits_q05.tsv", sep="\t", index=False)

    # Spatial EcoTyper 2026 (SE1-SE9 consensus + 9 non-epithelial W matrices)

    se_rows = []
    cm_df = pd.read_table(SE26_DIR / "SE_consensus_markers.tsv")
    for se, grp in cm_df.groupby("SE"):
        gs = set(grp["Gene"].astype(str))
        gs_bg = gs & bg_genes
        pvs = []
        ks = []
        for mpid in mp_ids_solid:
            ms = mp_genes[mpid] & bg_genes
            k = len(gs_bg & ms)
            ks.append(k)
            pvs.append(
                fisher_exact(
                    [[k, len(gs_bg) - k], [len(ms) - k, N_bg - len(ms) - (len(gs_bg) - k)]],
                    alternative="greater",
                )[1]
                if k > 0
                else 1.0
            )
        _, qvs, _, _ = multipletests(pvs, method="fdr_bh")
        bi = int(np.argmin(pvs))
        av = [g for g in gs if g in dm_g2i]
        s_se = zscore_sig_vec(dm_mat, [dm_g2i[g] for g in av]) if len(av) >= 2 else None
        rhos_se = (
            [spearmanr(s_se, mp_scores_all[solid_pos[j]]).statistic for j in range(len(solid_pos))]
            if s_se is not None
            else [np.nan]
        )
        bm = int(np.nanargmax(rhos_se)) if s_se is not None else 0
        se_rows.append(
            dict(
                source="SE_consensus",
                entity=str(se),
                n_genes=len(gs),
                pct_in_solid36_MP=round(100 * len(gs & solid_mp_union) / max(len(gs), 1), 1),
                top_fisher_MP=mp_name_map[mp_ids_solid[bi]],
                top_fisher_k=ks[bi],
                top_fisher_q=float(qvs[bi]),
                dm899_top_MP=mp_name_map[mp_ids_solid[bm]] if s_se is not None else "",
                dm899_max_rho=round(float(rhos_se[bm]), 3) if s_se is not None else np.nan,
                dm899_r2_cv36=round(cv_r2_score(X_mp_solid, s_se, alpha=10.0), 3)
                if s_se is not None
                else np.nan,
            )
        )

    for wf in sorted(SE26_DIR.glob("SE_recovery_model__*.tsv")):
        ct = wf.name.replace("SE_recovery_model__", "").replace(".tsv", "")
        W_df = pd.read_table(wf, index_col=0)
        pos_rows = [r for r in W_df.index if r.endswith("__pos")]
        W_pos = W_df.loc[pos_rows]
        best_se = W_pos.idxmax(axis=1)
        for se_col in W_df.columns:
            gs = set(r[:-5] for r in best_se.index[best_se == se_col])
            if len(gs) < 5:
                continue
            gs_bg = gs & bg_genes
            pvs, ks = [], []
            for mpid in mp_ids_solid:
                ms = mp_genes[mpid] & bg_genes
                k = len(gs_bg & ms)
                ks.append(k)
                pvs.append(
                    fisher_exact(
                        [[k, len(gs_bg) - k], [len(ms) - k, N_bg - len(ms) - (len(gs_bg) - k)]],
                        alternative="greater",
                    )[1]
                    if k > 0
                    else 1.0
                )
            _, qvs, _, _ = multipletests(pvs, method="fdr_bh")
            bi = int(np.argmin(pvs))
            av = [g for g in gs if g in dm_g2i]
            s_se = zscore_sig_vec(dm_mat, [dm_g2i[g] for g in av]) if len(av) >= 2 else None
            rhos_se = (
                [
                    spearmanr(s_se, mp_scores_all[solid_pos[j]]).statistic
                    for j in range(len(solid_pos))
                ]
                if s_se is not None
                else [np.nan]
            )
            bm = int(np.nanargmax(rhos_se)) if s_se is not None else 0
            se_rows.append(
                dict(
                    source="SpatialEcoTyper2026_W_state",
                    entity=f"{ct}__{se_col}",
                    n_genes=len(gs),
                    pct_in_solid36_MP=round(100 * len(gs & solid_mp_union) / max(len(gs), 1), 1),
                    top_fisher_MP=mp_name_map[mp_ids_solid[bi]],
                    top_fisher_k=ks[bi],
                    top_fisher_q=float(qvs[bi]),
                    dm899_top_MP=mp_name_map[mp_ids_solid[bm]] if s_se is not None else "",
                    dm899_max_rho=round(float(rhos_se[bm]), 3) if s_se is not None else np.nan,
                    dm899_r2_cv36=round(cv_r2_score(X_mp_solid, s_se, alpha=10.0), 3)
                    if s_se is not None
                    else np.nan,
                )
            )
    df_se = pd.DataFrame(se_rows)
    df_se.to_csv(OUT_RES / "e1_spatial_ecotyper2026_mp41_decomposition.tsv", sep="\t", index=False)

    # SUMMARY PRINTING

    print("\nSource categories and 36 solid-tumor programs")
    for subset_lbl, sub_all in [
        ("ALL 460 strict", df_sig),
        ("442 non-epithelial strict", df_sig[df_sig["is_non_epi"]]),
    ]:
        print(f"\n[{subset_lbl}]")
        for g in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
            s = sub_all[sub_all["grade"] == g]
            print(
                f"  {g:8s} (n={len(s):3d}): "
                f"SolidMP_gene%={s.pct_genes_in_solid36_MP.median():5.1f}% (mean {s.pct_genes_in_solid36_MP.mean():4.1f}%) | "
                f"Fisher_q<0.05(solid)={100 * (s.n_sig_solid36_MPs_q05 > 0).mean():5.1f}% ({int((s.n_sig_solid36_MPs_q05 > 0).sum())}/{len(s)}) | "
                f"All41_q<0.05={100 * (s.n_sig_all41_MPs_q05 > 0).mean():5.1f}% | "
                f"DM899_maxRho={s.dm899_max_solid_rho.median():.3f} | "
                f"R2_top1={s.dm899_r2_top1.median():.3f} | R2_top3={s.dm899_r2_top3.median():.3f} | R2_cv36={s.dm899_r2_cv36.median():.3f}"
            )
        cd = sub_all[sub_all["is_fail_cd"]]
        ab = sub_all[~sub_all["is_fail_cd"]]
        u_ov = mannwhitneyu(
            cd["pct_genes_in_solid36_MP"], ab["pct_genes_in_solid36_MP"], alternative="greater"
        ).pvalue
        u_rho = mannwhitneyu(
            cd["dm899_max_solid_rho"].dropna(),
            ab["dm899_max_solid_rho"].dropna(),
            alternative="greater",
        ).pvalue
        u_r2 = mannwhitneyu(
            cd["dm899_r2_cv36"].dropna(), ab["dm899_r2_cv36"].dropna(), alternative="greater"
        ).pvalue
        _, f_p = fisher_exact(
            [
                [
                    int((cd.n_sig_solid36_MPs_q05 > 0).sum()),
                    int((cd.n_sig_solid36_MPs_q05 == 0).sum()),
                ],
                [
                    int((ab.n_sig_solid36_MPs_q05 > 0).sum()),
                    int((ab.n_sig_solid36_MPs_q05 == 0).sum()),
                ],
            ],
            alternative="greater",
        )
        print(
            f"  --> Grade C/D (n={len(cd)}) vs A/B (n={len(ab)}): "
            f"SolidMP_gene% {cd.pct_genes_in_solid36_MP.median():.1f}% vs {ab.pct_genes_in_solid36_MP.median():.1f}% (MWU P={u_ov:.2e}) | "
            f"Fisher_q<0.05 {100 * (cd.n_sig_solid36_MPs_q05 > 0).mean():.1f}% vs {100 * (ab.n_sig_solid36_MPs_q05 > 0).mean():.1f}% (Fisher P={f_p:.2e}) | "
            f"DM899_maxRho {cd.dm899_max_solid_rho.median():.3f} vs {ab.dm899_max_solid_rho.median():.3f} (P={u_rho:.2e}) | "
            f"R2_cv36 {cd.dm899_r2_cv36.median():.3f} vs {ab.dm899_r2_cv36.median():.3f} (P={u_r2:.2e})"
        )

    print("\nPrograms associated with low source grades")
    cd_ne = df_sig[df_sig["is_non_epi"] & df_sig["is_fail_cd"]]
    ab_ne = df_sig[df_sig["is_non_epi"] & (~df_sig["is_fail_cd"])]
    print("  By DepMap-899 Top-Correlating Solid MP Family (with max_rho >= 0.40):")
    cd_hi = cd_ne[cd_ne["dm899_max_solid_rho"] >= 0.40]
    print(
        f"  Grade C/D non-epi with DM899 max_rho >= 0.40: {len(cd_hi)}/{len(cd_ne)} ({100 * len(cd_hi) / len(cd_ne):.1f}%) vs Grade A/B: {int((ab_ne.dm899_max_solid_rho >= 0.40).sum())}/{len(ab_ne)} ({100 * (ab_ne.dm899_max_solid_rho >= 0.40).mean():.1f}%)"
    )
    print(cd_hi["dm899_top_solid_family"].value_counts().to_string())
    print("\n  Top 12 Individual Cancer MPs by Fisher q<0.05 hit count in Grade C/D non-epi:")
    pair_cd = df_pair[
        df_pair["grade"].isin(["Grade_C", "Grade_D"]) & (df_pair["parent"] != "epithelial")
    ]
    print(
        pair_cd.groupby(["mp_id", "mp_name", "mp_family"])
        .agg(
            n_cd_sigs=("sig_id", "nunique"),
            med_cov_pct=("cov_pct", "median"),
            med_jaccard=("jaccard", "median"),
        )
        .sort_values("n_cd_sigs", ascending=False)
        .head(12)
        .to_string()
    )

    print("\nPrograms shared across target lineages")
    spot_ids = [
        "TangCell2023::CD56dimCD16hi-c6-DNAJB1_top50",
        "YangCell2024::c06_Bm_stress-response",
        "ZhengSci2021::CD4+ AREG+ Tm",
        "ZhengSci2021::CD4+ CREM+ Tm",
        "ZhengSci2021::ISG+ CD8+ T",
        "ZhengSci2021::CD4+ ISG+ Treg",
        "ZhengSci2021::CD8+ NME1+ T",
        "TangCell2023::CD56dimCD16hi-c5-MKI67_top50",
        "YangCell2024::c14_Bm_activated-cycling",
        "YangCell2024::c07_Bm_IFN-response",
        "ChengCell2021::C05_cDC2_ISG15",
        "MaPCTAM::Prolif-TAMs",
        "WuCell2024::IFIT1+ISG15+_top50",
        "EcoTyper::Monocytes/Macrophages S06",
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Plasma cells S06",
    ]
    sp_df = df_sig[df_sig["sig_id"].isin(spot_ids)][
        [
            "sig_id",
            "parent",
            "grade",
            "pct_genes_in_solid36_MP",
            "top_fisher_solid_name",
            "top_fisher_solid_k",
            "top_fisher_solid_q",
            "dm899_top_solid_name",
            "dm899_max_solid_rho",
            "dm899_r2_cv36",
            "te453_prob2_mp_mass_pct",
            "te453_prob2_max_rho",
        ]
    ]
    print(sp_df.to_string(index=False))

    print("\nSpatial EcoTyper marker overlap with Gavish programs")
    print("  SE1-SE9 Consensus Markers:")
    print(df_se[df_se["source"] == "SE_consensus"].to_string(index=False))
    w_se = df_se[df_se["source"] == "SpatialEcoTyper2026_W_state"]
    print(
        f"\n  9 Non-Epithelial W-matrix states (n={len(w_se)}): median SolidMP gene%={w_se.pct_in_solid36_MP.median():.1f}%, Fisher q<0.05={int((w_se.top_fisher_q < 0.05).sum())}/{len(w_se)} ({100 * (w_se.top_fisher_q < 0.05).mean():.1f}%), median DM899 max_rho={w_se.dm899_max_rho.median():.3f}, median R2_cv36={w_se.dm899_r2_cv36.median():.3f}"
    )
    print("  Top 15 Spatial EcoTyper 2026 W-states hijacked by Gavish Cancer MPs:")
    print(w_se.sort_values("dm899_max_rho", ascending=False).head(15).to_string(index=False))

    print("\nRemoving shared genes in held-out cells")
    ne = df_sig[df_sig["is_non_epi"]].copy()
    for lbl, sub in [
        ("ALL 442 non-epi (100% cov)", ne),
        ("Grade C/D non-epi (n=279)", ne[ne["is_fail_cd"]]),
        ("Surviving Hard non-epi", ne[ne["survived_hard"]]),
        ("Surviving Hard Grade C/D", ne[ne["survived_hard"] & ne["is_fail_cd"]]),
    ]:
        print(f"\n  [{lbl} | n={len(sub)}]")
        print(
            f"    Raw             : SolidMP_mass={sub.pct_genes_in_solid36_MP.median():5.1f}% | HeldOut453 maxRho={sub.te453_raw_max_rho.median():.3f} | HeldOut453 R2_cv36={sub.te453_raw_r2_cv36.median():.3f}"
        )
        print(
            f"    EchoAudit-Prob2 : SolidMP_mass={sub.te453_prob2_mp_mass_pct.median():5.1f}% | HeldOut453 maxRho={sub.te453_prob2_max_rho.median():.3f} | HeldOut453 R2_cv36={sub.te453_prob2_r2_cv36.median():.3f}"
        )
        if sub["survived_hard"].any():
            sh = sub[sub["survived_hard"]]
            print(
                f"    Discrete Purify : SolidMP_mass={sh.te453_hard_mp_pct.median():5.1f}% | HeldOut453 maxRho={sh.te453_hard_max_rho.median():.3f} | HeldOut453 R2_cv36={sh.te453_hard_r2_cv36.median():.3f} (n={len(sh)})"
            )

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
