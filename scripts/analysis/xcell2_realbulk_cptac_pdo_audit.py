"""Compare xCell scores in matched bulk, protein and organoid measurements."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import io, sys, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, DATA, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = RESULTS / "v6_2_final"
OUT.mkdir(parents=True, exist_ok=True)

from xcell2_source_fidelity_audit import (
    load_xcell2_ref,
    run_xcell2_analysis,
    CT_MAP_PANCANCER,
    CT_MAP_TMECOMP,
    CT_MAP_BP,
)
from pdo_real_bulk_negative_control import load_lee2018_pdo
from cptac_7cohorts_proteomics import (
    CPTAC_DIR,
    PROT_ANCHORS,
    COHORT_SPECS,
    _read_tar_table,
    _clean_gene_matrix,
)
from echoaudit_benchmark import load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig

SC_UNSEEN = (
    DATA / "scrna_unseen"
    if (DATA / "scrna_unseen").exists()
    else (ROOT / "temp" / "data" / "scrna_unseen")
)
LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
L6_IDX = {k: i for i, k in enumerate(LIN6)}


def zscore_rows(mat):
    mu = mat.mean(axis=1, keepdims=True)
    sd = mat.std(axis=1, ddof=1, keepdims=True)
    return np.where(sd > 1e-12, (mat - mu) / sd, 0.0)


def main():
    t0 = time.time()
    refs = {
        "PanCancer": (load_xcell2_ref("PanCancer"), CT_MAP_PANCANCER),
        "TMECompendium": (load_xcell2_ref("TMECompendium"), CT_MAP_TMECOMP),
        "BlueprintEncode": (load_xcell2_ref("BlueprintEncode"), CT_MAP_BP),
    }

    # Build frozen EchoAudit-Prob (gamma=2) 4-cancer training posterior table
    all_genes = set()
    for r_obj, _ in refs.values():
        all_genes.update(r_obj["genes_used"])
        for gs in r_obj["union"].values():
            all_genes.update(gs)
    samples_46 = load_46_tumors()
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)
    _, post_full_d, _ = build_training_posterior_table(
        samples_46, expr_dm, dm_train_ids, gene_cis_rho_train
    )
    _, post_no_nsclc_d, _ = build_training_posterior_table(
        {k: v for k, v in samples_46.items() if k[0] != "NSCLC"},
        expr_dm,
        dm_train_ids,
        gene_cis_rho_train,
    )
    _, post_no_crc_d, _ = build_training_posterior_table(
        {k: v for k, v in samples_46.items() if k[0] != "CRC"},
        expr_dm,
        dm_train_ids,
        gene_cis_rho_train,
    )
    post_full = post_full_d["q90Env"]
    post_no_nsclc = post_no_nsclc_d["q90Env"]
    post_no_crc = post_no_crc_d["q90Env"]

    # Wu 2021 Breast 24 real Matched Bulk RNA-seq

    npz = np.load(SC_UNSEEN / "unseen54_cache.npz", allow_pickle=True)
    keys6 = [tuple(str(k).split("|", 1)) for k in npz["keys6"]]
    mat6 = npz["mat6"].astype(np.float64)
    b_idxs = [i for i, k in enumerate(keys6) if k[0] == "Breast"]
    b_pats = [keys6[i][1] for i in b_idxs]
    b_libs = mat6[b_idxs].sum(axis=2)
    b_fracs = b_libs / np.maximum(b_libs.sum(axis=1, keepdims=True), 1.0)

    b_bulk_df = pd.read_table(SC_UNSEEN / "GSE176078_BRCA_bulk_clean.tsv.gz", index_col=0)
    b_common = [p for p in b_pats if p in b_bulk_df.columns]
    b_pos = [b_pats.index(p) for p in b_common]
    b_cpm = b_bulk_df[b_common].div(b_bulk_df[b_common].sum(axis=0).replace(0, 1.0), axis=1) * 1e6
    b_log = np.log2(b_cpm + 1.0)
    bg2i = {g: i for i, g in enumerate(b_log.index)}
    b_log_mat = b_log.to_numpy(dtype=np.float64)

    wu_rows = []
    for rname, (robj, cmap) in refs.items():
        raw_b, _, cor_b = run_xcell2_analysis(b_cpm, robj, spillover=True, spillover_alpha=0.5)
        for ct, par in cmap.items():
            if par in ("EXEMPT", "epithelial", "Neutrophil") or ct not in cor_b.index:
                continue
            gt_f = b_fracs[b_pos, L6_IDX[par]]
            gt_e = b_fracs[b_pos, L6_IDX["epithelial"]]
            r_raw = float(spearmanr(raw_b.loc[ct].to_numpy(), gt_f).statistic)
            r_cor = (
                float(spearmanr(cor_b.loc[ct].to_numpy(), gt_f).statistic)
                if np.std(cor_b.loc[ct]) > 1e-9
                else np.nan
            )
            e_cor = (
                float(spearmanr(cor_b.loc[ct].to_numpy(), gt_e).statistic)
                if np.std(cor_b.loc[ct]) > 1e-9
                else np.nan
            )
            # EchoAudit-Prob (gamma=2) on Core_25pct & Union_All gene sets
            core_g = [g for g in robj["core"][ct] if g in bg2i]
            ws = post_full[par]
            wv = np.nan_to_num(np.array([float(ws.get(g, 0.0)) for g in core_g]), nan=0.0)
            s_p2 = weighted_zscore_sig(b_log_mat, [bg2i[g] for g in core_g], np.power(wv, 2.0))
            r_p2 = float(spearmanr(s_p2, gt_f).statistic)
            wu_rows.append(
                dict(
                    Ref=rname,
                    CellType=ct,
                    NamedParent=par,
                    xCell2_Raw_rho=round(r_raw, 4),
                    xCell2_Full_rho=round(r_cor, 4),
                    xCell2_Full_EpiLeak=round(e_cor, 4),
                    EchoAuditProb2_Core_rho=round(r_p2, 4),
                )
            )
    df_wu = pd.DataFrame(wu_rows)
    df_wu.to_csv(OUT / "xcell2_wu24_real_bulk.tsv", sep="\t", index=False)
    print("\nMatched breast bulk profiles")
    print(
        df_wu.groupby("Ref")[["xCell2_Raw_rho", "xCell2_Full_rho", "EchoAuditProb2_Core_rho"]]
        .median()
        .round(3)
        .to_string()
    )
    print("\nSpotlights on Wu24 real bulk (failing/edge xCell2 fine states):")
    spot_wu = df_wu[
        df_wu["CellType"]
        .str.lower()
        .str.contains("plasmablast|naive thymus-derived cd8|follicular|mast|b cell|exhausted")
    ]
    print(spot_wu.to_string(index=False))

    # Lee 2018 Real-Bulk Bladder PDOs (n=28 passaged PDOs vs n=8 parental tumors)

    meta_pdo, cpm_pdo, log_pdo = load_lee2018_pdo()
    pdo_pass = [
        s for s in meta_pdo[meta_pdo["is_passaged_pdo"]]["sample_id"] if s in cpm_pdo.columns
    ]
    par_tum = [s for s in meta_pdo[~meta_pdo["is_pdo"]]["sample_id"] if s in cpm_pdo.columns]
    pdo_comb = cpm_pdo[pdo_pass + par_tum]
    y_pdo_tum = np.r_[np.zeros(len(pdo_pass)), np.ones(len(par_tum))]

    pdo_rows = []
    for rname, (robj, cmap) in refs.items():
        raw_p, _, cor_p = run_xcell2_analysis(pdo_comb, robj, spillover=True, spillover_alpha=0.5)
        for ct, par in cmap.items():
            if par in ("EXEMPT", "epithelial") or ct not in cor_p.index:
                continue
            v_pdo = cor_p.loc[ct, pdo_pass].to_numpy()
            v_tum = cor_p.loc[ct, par_tum].to_numpy()
            auc_pt = (
                roc_auc_score(y_pdo_tum, np.r_[v_pdo, v_tum])
                if np.std(np.r_[v_pdo, v_tum]) > 1e-12
                else 0.5
            )
            pdo_rows.append(
                dict(
                    Ref=rname,
                    CellType=ct,
                    NamedParent=par,
                    PDO28_Full_Med=round(float(np.median(v_pdo)), 5),
                    Parental8_Full_Med=round(float(np.median(v_tum)), 5),
                    AUROC_Parental_vs_PDO=round(float(auc_pt), 4),
                )
            )
    df_pdo = pd.DataFrame(pdo_rows)
    df_pdo.to_csv(OUT / "xcell2_lee2018_pdo_control.tsv", sep="\t", index=False)
    print("\nBladder organoid profiles")
    print(
        df_pdo.groupby("Ref")[["PDO28_Full_Med", "Parental8_Full_Med", "AUROC_Parental_vs_PDO"]]
        .median()
        .round(4)
        .to_string()
    )
    bad_pdo = df_pdo[df_pdo["AUROC_Parental_vs_PDO"] < 0.70]
    print(
        f"xCell 2.0 cell types failing Parental-vs-PDO separation (AUROC < 0.70): n={len(bad_pdo)}/{len(df_pdo)}"
    )
    print(bad_pdo.sort_values("AUROC_Parental_vs_PDO").to_string(index=False))

    # CPTAC 7 Paired RNA + Mass-Spec Proteomics Cohorts (n=770, 0% overlap)

    cptac_rows = []
    for cname, tgz_name, rna_fn, prot_fn, hold_tag in COHORT_SPECS:
        tpath = CPTAC_DIR / tgz_name
        if not tpath.exists():
            continue
        with tarfile.open(tpath, "r:gz") as tar:
            r_df = _clean_gene_matrix(_read_tar_table(tar, rna_fn), is_protein=False)
            p_df = _clean_gene_matrix(_read_tar_table(tar, prot_fn), is_protein=True)
        common_s = sorted(r_df.columns.intersection(p_df.columns))
        r_sub = r_df[common_s].fillna(0.0)
        # Ensure linear scale for xCell2 (if log-like, keep monotonic — singscore is strictly rank-invariant!)
        # For EchoAudit-Prob z-score, log2(x+1) if linear
        r_log = np.log2(np.maximum(r_sub, 0.0) + 1.0) if r_sub.to_numpy().max() > 50 else r_sub
        p_sub = p_df[common_s]
        # Z-score proteins per gene across cohort
        p_z = p_sub.sub(p_sub.mean(axis=1), axis=0).div(
            p_sub.std(axis=1, ddof=1).replace(0, np.nan), axis=0
        )
        rg2i = {g: i for i, g in enumerate(r_log.index)}
        r_log_mat = r_log.to_numpy(dtype=np.float64)
        post_use = (
            post_no_crc
            if hold_tag == "CRC"
            else (post_no_nsclc if hold_tag == "NSCLC" else post_full)
        )

        for rname, (robj, cmap) in refs.items():
            raw_c, _, cor_c = run_xcell2_analysis(r_sub, robj, spillover=True, spillover_alpha=0.5)
            for ct, par in cmap.items():
                if par in ("EXEMPT", "epithelial") or ct not in cor_c.index:
                    continue
                # Strict 0% gene-protein overlap: exclude ALL genes in robj['core'][ct] (and union) from protein anchors
                core_set = set(robj["core"][ct])
                p_anc = [g for g in PROT_ANCHORS[par] if g in p_z.index and g not in core_set]
                if len(p_anc) < 2:
                    continue
                prot_score = p_z.loc[p_anc].mean(axis=0).to_numpy(dtype=np.float64)
                valid = np.isfinite(prot_score)
                if valid.sum() < 20:
                    continue
                r_raw = float(
                    spearmanr(raw_c.loc[ct].to_numpy()[valid], prot_score[valid]).statistic
                )
                v_cor = cor_c.loc[ct].to_numpy()[valid]
                r_cor = (
                    float(spearmanr(v_cor, prot_score[valid]).statistic)
                    if np.std(v_cor) > 1e-9
                    else np.nan
                )
                # EchoAudit-Prob (gamma=2) on Core_25pct
                cg = [g for g in robj["core"][ct] if g in rg2i]
                wv = np.nan_to_num(
                    np.array([float(post_use[par].get(g, 0.0)) for g in cg]), nan=0.0
                )
                s_p2 = weighted_zscore_sig(r_log_mat, [rg2i[g] for g in cg], np.power(wv, 2.0))
                r_p2 = float(spearmanr(s_p2[valid], prot_score[valid]).statistic)
                cptac_rows.append(
                    dict(
                        Cohort=cname,
                        Domain="OOD_GBM" if cname == "GBM" else "CPTAC6_Carc",
                        Ref=rname,
                        CellType=ct,
                        NamedParent=par,
                        xCell2_Raw_ProtRho=round(r_raw, 4),
                        xCell2_Full_ProtRho=round(r_cor, 4),
                        EchoAuditProb2_Core_ProtRho=round(r_p2, 4),
                    )
                )
    df_cp = pd.DataFrame(cptac_rows)
    df_cp.to_csv(OUT / "xcell2_cptac7_proteomics.tsv", sep="\t", index=False)
    print("\nProteomic agreement in seven CPTAC cohorts")
    print(
        df_cp.groupby(["Domain", "Ref"])[
            ["xCell2_Raw_ProtRho", "xCell2_Full_ProtRho", "EchoAuditProb2_Core_ProtRho"]
        ]
        .median()
        .round(3)
        .to_string()
    )
    print("\nCPTAC6 spotlights on failing/edge xCell2 fine states (median across 6 carcinomas):")
    c6 = (
        df_cp[df_cp["Domain"] == "CPTAC6_Carc"]
        .groupby(["Ref", "CellType", "NamedParent"])[
            ["xCell2_Raw_ProtRho", "xCell2_Full_ProtRho", "EchoAuditProb2_Core_ProtRho"]
        ]
        .median()
        .reset_index()
    )
    print(
        c6[c6["xCell2_Full_ProtRho"] < 0.35]
        .sort_values("xCell2_Full_ProtRho")
        .round(3)
        .to_string(index=False)
    )

    print(f"\nDONE EXP2B in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
