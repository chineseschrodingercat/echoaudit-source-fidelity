"""Compare weighted and filtered signatures in held-out tumors and bladder mixtures."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split, build_training_reference
from bayesprism_native_and_controls import LIN6, V2_DIR
from fixed_truth_baselines_spatial_cox import IMV_PATH, IMV_CLIN_PATH, partial_spearman
from state_titration_and_residual_baseline import zscore_sig_matrix

V2_DIR.mkdir(parents=True, exist_ok=True)


def build_training_posterior_table(tr_samples, expr_dm, dm_train_ids, gene_cis_rho_train):
    """Build strictly out-of-sample gene posterior probabilities w_g(par) using ONLY training cancers + 446 DepMap."""
    ref_df, _ = build_training_reference(tr_samples, expr_dm, dm_train_ids, gene_cis_rho_train)
    # Estimate exact mean compartment transcript fraction f_k across the training tumors (zero free params!)
    fracs = {ln: [] for ln in LIN6}
    for k, (gi, mat, _) in tr_samples.items():
        libs = mat[:6, :].sum(axis=1)
        tot = max(libs.sum(), 1.0)
        for li, ln in enumerate(LIN6):
            fracs[ln].append(libs[li] / tot)
    f_mean = {ln: float(np.mean(fracs[ln])) for ln in LIN6}
    f_tot = sum(f_mean.values())
    f_mean = {ln: v / f_tot for ln, v in f_mean.items()}

    # Convert training DepMap log2(TPM+1) median & q90 to linear TPM (same physical scale as CPM!)
    dm_med_lin = np.maximum(np.power(2.0, ref_df["DepMapTrain_med_log2TPM"].to_numpy()) - 1.0, 0.0)
    dm_q90_lin = np.maximum(np.power(2.0, ref_df["DepMapTrain_q90_log2TPM"].to_numpy()) - 1.0, 0.0)

    # Conservative malignant epithelial transcript rate: max(scRNA epithelial CPM, DepMap pure carcinoma linear TPM)
    # Test both median-envelope and q90-envelope
    epi_sc = ref_df["CPM_epithelial"].to_numpy()
    epi_env_med = np.maximum(epi_sc, dm_med_lin)
    epi_env_q90 = np.maximum(epi_sc, dm_q90_lin)

    # Tiny pseudocount (0.5 CPM) prevents 0/0 for unexpressed genes
    eps = 0.5
    post = {}
    for env_name, epi_rate in [("medEnv", epi_env_med), ("q90Env", epi_env_q90)]:
        denom = f_mean["epithelial"] * (epi_rate + eps)
        for ln in LIN6:
            if ln == "epithelial":
                continue
            denom = denom + f_mean[ln] * (ref_df[f"CPM_{ln}"].to_numpy() + eps)
        d_par = {}
        for ln in LIN6:
            if ln == "epithelial":
                num = f_mean["epithelial"] * (epi_rate + eps)
            else:
                num = f_mean[ln] * (ref_df[f"CPM_{ln}"].to_numpy() + eps)
            # Zero out genes barely expressed in parent (< 0.5 CPM) via smooth detection probability CPM/(CPM+1)
            p_det = ref_df[f"CPM_{ln}"].to_numpy() / (ref_df[f"CPM_{ln}"].to_numpy() + 1.0)
            w = np.clip((num / np.maximum(denom, 1e-12)) * p_det, 0.0, 1.0)
            d_par[ln] = pd.Series(w, index=ref_df.index)
        post[env_name] = d_par
    return ref_df, post, f_mean


def weighted_zscore_sig(log_mat, idxs, weights, mask=None):
    sub = log_mat[idxs, :] if mask is None else log_mat[idxs, :][:, mask]
    w = np.asarray(weights, dtype=np.float64)
    if w.sum() <= 1e-12:
        w = np.ones_like(w)
    w = w / w.sum()
    mu = sub.mean(axis=1, keepdims=True)
    sd = sub.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    z = (sub - mu) / sd
    return (w[:, None] * z).sum(axis=0)


def main():
    t0 = time.time()
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv").set_index("sig_id")
    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )

    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values()))
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(
        all_genes, seed=42
    )

    all_keys = sorted(samples_all.keys())
    cohorts = sorted(set(k[0] for k in all_keys))
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    gidx = pd.Index(common_g)
    g2i = {g: i for i, g in enumerate(common_g)}
    n_t = len(all_keys)
    tum_co = np.array([k[0] for k in all_keys])

    bulk_log = np.zeros((len(common_g), n_t), dtype=np.float64)
    pure_log = {ln: np.zeros((len(common_g), n_t), dtype=np.float64) for ln in LIN6}
    lin_frac = {ln: np.zeros(n_t, dtype=np.float64) for ln in LIN6}
    lin_pres = {ln: np.zeros(n_t, dtype=bool) for ln in LIN6}
    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        m6 = mat[:6, gi_s.get_indexer(gidx)]
        tb = m6.sum(axis=0)
        bulk_log[:, ti] = np.log2(tb / max(tb.sum(), 1.0) * 1e6 + 1.0)
        libs = m6.sum(axis=1)
        tot_l = max(libs.sum(), 1.0)
        for li, ln in enumerate(LIN6):
            lin_frac[ln][ti] = libs[li] / tot_l
            lin_pres[ln][ti] = bool(libs[li] >= 500.0)
            if libs[li] > 0:
                pure_log[ln][:, ti] = np.log2(m6[li] / libs[li] * 1e6 + 1.0)

    # Build strict 4-fold LOCO training posteriors
    fold_post = {}
    fold_ref = {}
    for co in cohorts:
        tr_s = {k: v for k, v in samples_all.items() if k[0] != co}
        ref_f, post_f, f_m = build_training_posterior_table(
            tr_s, expr_dm, dm_train_ids, gene_cis_rho_train
        )
        fold_ref[co] = ref_f
        fold_post[co] = post_f
        print(
            f"  Fold {co:10s} training f_mean: "
            + ", ".join(f"{k}={v:.3f}" for k, v in f_m.items()),
            flush=True,
        )

    # Evaluate on:
    # (A) Exact matched n=192 surviving LOCO signatures
    # (B) ALL non-epithelial strict cell-type signatures (up to ~438) to test coverage + fidelity
    base_per = pd.read_table(V2_DIR / "echopurge_outerfold_per_signature.tsv")
    matched_set = set(base_per[base_per["surv_all_folds"]]["sig_id"].unique())
    strict_nonepi = [
        sid
        for sid in meta_df.index
        if str(meta_df.loc[sid, "named_parent"]) in ("T_NK", "myeloid", "B", "stroma", "Neutrophil")
        and bool(meta_df.loc[sid, "strict_cell_type"])
    ]

    variants = [
        ("Raw_Uniform", None, 0.0),
        ("Hard_EchoAudit", "HARD", 0.0),
        ("Prob_medEnv_g1", "medEnv", 1.0),
        ("Prob_medEnv_g2", "medEnv", 2.0),
        ("Prob_q90Env_g1", "q90Env", 1.0),
        ("Prob_q90Env_g2", "q90Env", 2.0),
        ("Prob_q90Env_g3", "q90Env", 3.0),
    ]

    rows = []
    for sid in strict_nonepi:
        par = str(meta_df.loc[sid, "named_parent"])
        raw_g = sig_genes_raw.get(sid, [])
        raw_avail = [g for g in raw_g if g in g2i]
        if len(raw_avail) < 2:
            continue
        raw_i = [g2i[g] for g in raw_avail]
        was_hij = bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False
        in_192 = sid in matched_set
        mask_all = lin_pres[par]

        for vname, env_k, gamma in variants:
            w_fix, w_part, w_fpar, w_fepi, w_wbar = [], [], [], [], []
            for co in cohorts:
                cm = mask_all & (tum_co == co)
                if cm.sum() < 4:
                    continue
                tf = zscore_sig_matrix(pure_log[par], raw_i, cm)
                if vname == "Raw_Uniform":
                    sb = zscore_sig_matrix(bulk_log, raw_i, cm)
                    wbar = np.nan
                elif vname == "Hard_EchoAudit":
                    rf = fold_ref[co]
                    mol_thr = 0.15 if par == "Neutrophil" else 0.25
                    pg = [
                        g
                        for g in raw_avail
                        if g in rf.index
                        and rf.loc[g, "DepMapTrain_med_log2TPM"] < 1.0
                        and rf.loc[g, "DepMapTrain_q90_log2TPM"] < 3.0
                        and rf.loc[g, f"R_{par}"] >= 2.0
                        and rf.loc[g, f"CPM_{par}"] >= 2.0
                        and rf.loc[g, f"MolShare_{par}"] >= mol_thr
                    ]
                    min_req = min(4, max(2, len(raw_g)))
                    if len(pg) < min_req:
                        continue
                    sb = zscore_sig_matrix(bulk_log, [g2i[g] for g in pg], cm)
                    wbar = 1.0
                else:
                    ws = fold_post[co][env_k][par]
                    wv = np.array([float(ws.get(g, 0.0)) for g in raw_avail], dtype=np.float64)
                    if wv.sum() < 1e-6:
                        continue
                    w_eff = np.power(wv, gamma)
                    # Weighted expected fidelity = sum(w_eff * wv) / sum(w_eff)
                    wbar = float(np.dot(w_eff, wv) / max(w_eff.sum(), 1e-12))
                    sb = weighted_zscore_sig(bulk_log, raw_i, w_eff, cm)
                w_fix.append(float(spearmanr(sb, tf).statistic))
                w_part.append(float(partial_spearman(sb, tf, lin_frac[par][cm])))
                w_fpar.append(float(spearmanr(sb, lin_frac[par][cm]).statistic))
                w_fepi.append(abs(float(spearmanr(sb, lin_frac["epithelial"][cm]).statistic)))
                w_wbar.append(wbar)
            if not w_fix:
                continue
            rows.append(
                dict(
                    sig_id=sid,
                    Method=vname,
                    in_192=in_192,
                    was_hij=was_hij,
                    ParentFrac=float(np.nanmedian(w_fpar)),
                    FixedOrig=float(np.nanmedian(w_fix)),
                    Partial=float(np.nanmedian(w_part)),
                    AbsEpi=float(np.nanmedian(w_fepi)),
                    MeanPostW=float(np.nanmedian(w_wbar)),
                )
            )

    df_loco = pd.DataFrame(rows)
    df_loco.to_csv(V2_DIR / "v18_prob_weighting_loco_460.tsv", sep="\t", index=False)
    print("\nMatched panels by cancer holdout")
    print(
        df_loco[df_loco["in_192"]]
        .groupby("Method")
        .agg(
            n=("sig_id", "count"),
            ParentFrac=("ParentFrac", "median"),
            FixedOrig=("FixedOrig", "median"),
            Partial=("Partial", "median"),
            AbsEpi=("AbsEpi", "median"),
            ExpPostW=("MeanPostW", "median"),
        )
        .round(3)
        .to_string()
    )

    print("\nMatched panels with a non-parent leading source")
    print(
        df_loco[df_loco["in_192"] & df_loco["was_hij"]]
        .groupby("Method")
        .agg(
            n=("sig_id", "count"),
            ParentFrac=("ParentFrac", "median"),
            FixedOrig=("FixedOrig", "median"),
            Partial=("Partial", "median"),
            AbsEpi=("AbsEpi", "median"),
        )
        .round(3)
        .to_string()
    )

    print("\nAll graded non-epithelial panels")
    # Also test filtering by expected posterior fidelity >= 0.25 or >= 0.50 (single probabilistic quality gate!)
    print(
        df_loco.groupby("Method")
        .agg(
            n=("sig_id", "count"),
            ParentFrac=("ParentFrac", "median"),
            FixedOrig=("FixedOrig", "median"),
            Partial=("Partial", "median"),
            AbsEpi=("AbsEpi", "median"),
        )
        .round(3)
        .to_string()
    )
    for gate in [0.15, 0.25, 0.35, 0.50]:
        sub_g = df_loco[(df_loco["Method"] == "Prob_q90Env_g2") & (df_loco["MeanPostW"] >= gate)]
        print(
            f"  Prob_q90Env_g2 gated (E[w] >= {gate:.2f}): n={len(sub_g):3d} | ParentFrac={sub_g.ParentFrac.median():.3f} | FixedOrig={sub_g.FixedOrig.median():.3f} | Partial={sub_g.Partial.median():.3f} | AbsEpi={sub_g.AbsEpi.median():.3f}"
        )

    # IMvigor210 CD8 IHC (n=28 surviving AND ALL n=40 CD8-specific signatures!)

    print("\nCD8 immunohistochemistry in IMvigor210", flush=True)
    imv = (
        pd.read_table(IMV_PATH)
        .dropna(subset=["symbol"])
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    imv_cnt = imv.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
    clin = pd.read_table(IMV_CLIN_PATH).set_index("sample")
    common_imv = [s for s in imv_log.columns if s in clin.index]
    imv_log = imv_log.loc[:, common_imv]
    clin = clin.loc[common_imv].copy()
    imv_g2i = {g: i for i, g in enumerate(imv_log.index)}
    imv_mat = imv_log.to_numpy(dtype=np.float64)

    phen = clin["Immune phenotype"].astype(str).str.lower()
    m_ivd = phen.isin(["inflamed", "desert"]).to_numpy()
    y_ivd = (phen[m_ivd] == "inflamed").astype(int).to_numpy()
    m_ivn = phen.isin(["inflamed", "excluded", "desert"]).to_numpy()
    y_ivn = (phen[m_ivn] == "inflamed").astype(int).to_numpy()
    bor_col = (
        "binaryResponse"
        if "binaryResponse" in clin.columns
        else [c for c in clin.columns if "resp" in c.lower()][0]
    )
    bor_s = clin[bor_col].astype(str)
    m_bor = bor_s.isin(["CR/PR", "SD/PD"]).to_numpy()
    y_bor = (bor_s[m_bor] == "CR/PR").astype(int).to_numpy()

    v15_imv = pd.read_table(V2_DIR / "v15_imvigor210_disaggregated_ihc3class_bor_tmbos.tsv")
    cd8_all = v15_imv[v15_imv["fine_sublineage"] == "T_CD8"].copy()

    # bladder-held-out posterior (zero urothelial training data!)
    post_no_bl = fold_post["Bladder"]
    ref_no_bl = fold_ref["Bladder"]

    imv_rows = []
    for _, row in cd8_all.iterrows():
        sid = row["sig_id"]
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        avail = [g for g in raw_g if g in imv_g2i]
        if len(avail) < 2:
            continue
        idxs = [imv_g2i[g] for g in avail]
        surv = bool(row["survived_EchoPurge"])
        dom = bool(row["cross_lineage_dominated"])
        s_raw = zscore_sig_matrix(imv_mat, idxs)
        rec = dict(
            sig_id=sid,
            survived_hard=surv,
            was_dom=dom,
            IvD_Raw=float(roc_auc_score(y_ivd, s_raw[m_ivd])),
            IvD_Hard=float(row["IHC_InfVsDes_Pur"])
            if pd.notna(row["IHC_InfVsDes_Pur"])
            else np.nan,
            IvN_Raw=float(roc_auc_score(y_ivn, s_raw[m_ivn])),
            IvN_Hard=float(row["IHC_InfVsNonInf_Pur"])
            if pd.notna(row["IHC_InfVsNonInf_Pur"])
            else np.nan,
            BOR_Raw=float(roc_auc_score(y_bor, s_raw[m_bor])),
            BOR_Hard=float(row["BOR_AUROC_Pur"]) if pd.notna(row["BOR_AUROC_Pur"]) else np.nan,
        )
        for env_k in ["medEnv", "q90Env"]:
            ws = post_no_bl[env_k]["T_NK"]
            wv = np.nan_to_num(
                np.array([float(ws.get(g, 0.0)) for g in avail], dtype=np.float64), nan=0.0
            )
            for g_exp in [1.0, 2.0, 3.0]:
                we = np.power(wv, g_exp)
                sp = weighted_zscore_sig(imv_mat, idxs, we)
                tag = f"{env_k}_g{int(g_exp)}"
                rec[f"IvD_{tag}"] = float(roc_auc_score(y_ivd, sp[m_ivd]))
                rec[f"IvN_{tag}"] = float(roc_auc_score(y_ivn, sp[m_ivn]))
                rec[f"BOR_{tag}"] = float(roc_auc_score(y_bor, sp[m_bor]))
        imv_rows.append(rec)

    df_imv = pd.DataFrame(imv_rows)
    df_imv.to_csv(V2_DIR / "v18_prob_weighting_imvigor210_cd8.tsv", sep="\t", index=False)
    for lbl, sub in [
        ("Surviving hard CD8 (n=28)", df_imv[df_imv["survived_hard"]]),
        ("Prev-dominated hard CD8 (n=7)", df_imv[df_imv["survived_hard"] & df_imv["was_dom"]]),
        ("ALL CD8-specific incl. dropped (n=40)", df_imv),
        ("ALL prev-dominated CD8 (n=19)", df_imv[df_imv["was_dom"]]),
    ]:
        print(
            f"  {lbl:38s} (n={len(sub):2d}): Raw={sub.IvD_Raw.median():.3f} | Hard={sub.IvD_Hard.median():.3f} | "
            f"q90_g1={sub.IvD_q90Env_g1.median():.3f} | q90_g2={sub.IvD_q90Env_g2.median():.3f} | q90_g3={sub.IvD_q90Env_g3.median():.3f} | "
            f"med_g2={sub.IvD_medEnv_g2.median():.3f}  [BOR: Raw={sub.BOR_Raw.median():.3f}, q90_g2={sub.BOR_q90Env_g2.median():.3f}]"
        )

    print(f"\nCompleted in {time.time() - t0:.1f}s")


def run_noncircular_titration():
    import gzip
    from scipy.io import mmread
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from state_titration_and_residual_baseline import (
        BLADDER_DIR,
        FINE12,
        PROLIF_GENES,
        EPI_RNA_GENES,
        GENERIC_PARENT_MARKERS,
    )

    FIXED_FRACS = {
        "Epithelial": 0.60,
        "Fibroblast": 0.10,
        "Endothelial": 0.05,
        "Macrophage": 0.08,
        "DC": 0.015,
        "Mast": 0.005,
        "Neutrophil": 0.01,
        "CD8_T": 0.05,
        "CD4_T": 0.035,
        "NK": 0.015,
        "B_cell": 0.02,
        "Plasma": 0.02,
    }
    t0 = time.time()
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )
    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values()))
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)

    # bladder-held-out posterior (zero bladder training samples!)
    tr_no_bl = {k: v for k, v in samples_all.items() if k[0] != "Bladder"}
    bl_ref_df, bl_post, _ = build_training_posterior_table(
        tr_no_bl, expr_dm, dm_train_ids, gene_cis_rho_train
    )

    pat_raw, gene_sets = [], []
    for mp in sorted(BLADDER_DIR.glob("GSM*_Patient*Tumor_matrix.mtx.gz")):
        pat = mp.name.split("_")[1]
        ap = str(mp).replace("matrix.mtx.gz", "")
        gs = pd.read_csv(ap + "genes.tsv.gz", sep="\t", header=None)
        with gzip.open(mp, "rb") as fh:
            counts = mmread(fh).tocsr()
        if gs.shape[1] > 2:
            good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
            counts = counts[good]
            gs = gs[good]
        genes = gs.iloc[:, 1].astype(str).to_numpy()
        _, fi = np.unique(genes, return_index=True)
        fi = np.sort(fi)
        counts = counts[fi]
        genes = genes[fi]
        gi = pd.Index(genes)
        nc = counts.shape[1]

        def ec(gl):
            h = [gi.get_loc(g) for g in gl if g in gi]
            return np.asarray((counts[h, :] > 0).sum(axis=0)).ravel() if h else np.zeros(nc, int)

        g_epi = ec(["EPCAM", "KRT8", "KRT18", "KRT19"]) >= 2
        g_fib = ec(["COL1A1", "COL1A2", "DCN", "LUM"]) >= 2
        g_end = ec(["PECAM1", "VWF", "CLDN5", "CDH5"]) >= 2
        g_mac = ec(["CD68", "C1QA", "C1QB", "CD14", "CD163", "CSF1R"]) >= 2
        g_dc = (
            (ec(["CD1C", "FCER1A", "CLEC9A", "LAMP3"]) >= 1)
            & (ec(["HLA-DRA", "HLA-DPB1", "CD74"]) >= 2)
            & (~g_mac)
        )
        g_mast = ec(["TPSAB1", "TPSB2", "CPA3", "KIT"]) >= 2
        g_neut = ec(["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"]) >= 2
        g_tc = ec(["CD3D", "CD3E"]) >= 1
        g_cd8 = g_tc & (ec(["CD8A", "CD8B"]) >= 1) & (ec(["CD4"]) == 0)
        g_cd4 = g_tc & (ec(["CD4", "IL7R", "FOXP3"]) >= 1) & (ec(["CD8A", "CD8B"]) == 0)
        g_nk = (~g_tc) & (ec(["NKG7", "GNLY", "KLRD1", "KLRF1"]) >= 2)
        g_b = (ec(["MS4A1", "CD79A", "CD79B"]) >= 2) & (ec(["MZB1", "SDC1"]) == 0)
        g_pc = ec(["MZB1", "JCHAIN", "SDC1", "IGHG1", "IGKC"]) >= 2
        comp = np.column_stack(
            [
                g_epi,
                g_fib,
                g_end,
                (g_mac | g_dc | g_mast | g_neut),
                (g_cd8 | g_cd4 | g_nk),
                (g_b | g_pc),
            ]
        )
        pure = comp.sum(axis=1) == 1
        fm = {
            "Epithelial": pure & g_epi,
            "Fibroblast": pure & g_fib,
            "Endothelial": pure & g_end,
            "Macrophage": pure & g_mac & (~g_mast) & (~g_neut),
            "DC": pure & g_dc & (~g_mast) & (~g_neut),
            "Mast": pure & g_mast & (~g_mac),
            "Neutrophil": pure & g_neut & (~g_mac),
            "CD8_T": pure & g_cd8,
            "CD4_T": pure & g_cd4,
            "NK": pure & g_nk,
            "B_cell": pure & g_b,
            "Plasma": pure & g_pc & (~g_b),
        }
        pat_raw.append((pat, gi, counts, fm))
        gene_sets.append(set(genes))

    cat_genes = set(cat_df["gene"].astype(str).unique())
    ref_genes = set(bl_ref_df.index.astype(str))
    extra_genes = set(PROLIF_GENES + EPI_RNA_GENES)
    for gl in GENERIC_PARENT_MARKERS.values():
        extra_genes.update(gl)
    univ_genes = sorted(set.intersection(*gene_sets) & (cat_genes | ref_genes | extra_genes))
    gi_u = pd.Index(univ_genes)
    g2i = {g: i for i, g in enumerate(univ_genes)}
    G = len(univ_genes)

    fine_cells_norm = {fn: [] for fn in FINE12}
    epi_patient_profs, epi_prolif_cells, epi_quiesc_cells = [], [], []
    prolif_idx = [g2i[g] for g in PROLIF_GENES if g in g2i]
    for pat, gi, counts, fm in pat_raw:
        pos = gi.get_indexer(gi_u)
        sub_c = counts[pos, :].tocsc()
        cell_libs = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
        for fn in FINE12:
            idx_c = np.flatnonzero(fm[fn])
            if len(idx_c) == 0:
                continue
            mat_f = sub_c[:, idx_c].toarray().astype(np.float64)
            libs_f = np.maximum(cell_libs[idx_c], 1.0)
            if fn == "Epithelial":
                ep_sum = mat_f.sum(axis=1)
                epi_patient_profs.append(ep_sum / max(ep_sum.sum(), 1.0))
                p_sc = np.log2((mat_f / libs_f[None, :])[prolif_idx, :] * 1e4 + 1.0).mean(axis=0)
                q75, q25 = np.quantile(p_sc, [0.75, 0.25])
                if (p_sc >= q75).any():
                    epi_prolif_cells.append(mat_f[:, p_sc >= q75].sum(axis=1))
                if (p_sc <= q25).any():
                    epi_quiesc_cells.append(mat_f[:, p_sc <= q25].sum(axis=1))
            else:
                fine_cells_norm[fn].append(mat_f)

    fine_pool, fine_mean_prof = {}, {}
    for fn in FINE12:
        if fn == "Epithelial" or not fine_cells_norm[fn]:
            continue
        m = np.hstack(fine_cells_norm[fn])
        fine_pool[fn] = m
        s = m.sum(axis=1)
        fine_mean_prof[fn] = s / max(s.sum(), 1.0)
    epi_prolif_prof = np.sum(epi_prolif_cells, axis=0)
    epi_prolif_prof /= max(epi_prolif_prof.sum(), 1.0)
    epi_quiesc_prof = np.sum(epi_quiesc_cells, axis=0)
    epi_quiesc_prof /= max(epi_quiesc_prof.sum(), 1.0)

    n_pats = len(epi_patient_profs)
    p_grid = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    N_SAMP = len(p_grid) * n_pats
    sample_p_state = np.repeat(p_grid, n_pats)
    pat_cyc_w = np.linspace(0.0, 0.70, n_pats)
    sample_epi_profs = np.zeros((G, N_SAMP), dtype=np.float64)
    for si in range(N_SAMP):
        pi = si % n_pats
        w = pat_cyc_w[pi]
        prof = 0.50 * epi_patient_profs[pi] + 0.50 * (
            w * epi_prolif_prof + (1.0 - w) * epi_quiesc_prof
        )
        sample_epi_profs[:, si] = prof / max(prof.sum(), 1.0)
    mal_prolif_true = np.array(
        [np.log2(sample_epi_profs[prolif_idx, si] * 1e6 + 1.0).mean() for si in range(N_SAMP)]
    )
    other_bg_prof = {}
    for ft in FIXED_FRACS:
        if ft == "Epithelial":
            continue
        bg = np.zeros(G, dtype=np.float64)
        for ft2, fr in FIXED_FRACS.items():
            if ft2 not in ("Epithelial", ft):
                bg += fr * fine_mean_prof[ft2]
        other_bg_prof[ft] = bg

    # Shared unsupervised clusters (fast check; 0% gene overlap exact per signature!)
    fine_log, fine_hvg, fine_X, unsup_sh = {}, {}, {}, {}
    for ft, mat in fine_pool.items():
        if mat.shape[1] < 250:
            continue
        libs = np.maximum(mat.sum(axis=0), 1.0)
        ln = np.log2(mat / libs[None, :] * 1e4 + 1.0)
        fine_log[ft] = ln
        gen_set = set(GENERIC_PARENT_MARKERS.get(ft, []))
        var = ln.var(axis=1)
        er = (mat > 0).mean(axis=1)
        cand = np.array(
            [ix for ix in np.where((er >= 0.03) & (er <= 0.95))[0] if univ_genes[ix] not in gen_set]
        )
        hvgs = cand[np.argsort(var[cand])[::-1][:1500]]
        fine_hvg[ft] = hvgs
        X = ln[hvgs, :].T
        gen_i = [g2i[g] for g in GENERIC_PARENT_MARKERS[ft] if g in g2i]
        cov_c = np.column_stack([np.ones(mat.shape[1]), np.log1p(libs), ln[gen_i, :].mean(axis=0)])
        coef, _, _, _ = np.linalg.lstsq(cov_c, X, rcond=None)
        Xr = X - cov_c @ coef
        Xr -= Xr.mean(axis=0, keepdims=True)
        sd = Xr.std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        Xr /= sd
        fine_X[ft] = Xr
        Z = TruncatedSVD(n_components=12, random_state=42).fit_transform(Xr)
        labs = KMeans(n_clusters=4, n_init=20, random_state=42).fit_predict(Z)
        cp = {}
        for cid in range(4):
            cm = labs == cid
            if cm.sum() >= 20:
                sm = mat[:, cm]
                p = (sm / np.maximum(sm.sum(axis=0, keepdims=True), 1.0)).mean(axis=1)
                cp[cid] = p / max(p.sum(), 1.0)
        unsup_sh[ft] = (labs, cp)

    v17 = pd.read_table(V2_DIR / "v17_noncircular_unsup_state_titration_per_sig.tsv")
    rows = []
    for _, prow in v17.iterrows():
        sid, ft, par, dom = (
            prow["sig_id"],
            prow["Fine_CellType"],
            prow["Broad_Parent"],
            bool(prow["was_dominated"]),
        )
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        raw_av = [g for g in raw_g if g in g2i]
        raw_i = [g2i[g] for g in raw_av]
        hvg_list = fine_hvg[ft]
        raw_set = set(raw_i)
        km = np.array([ix not in raw_set for ix in hvg_list])
        if km.all():
            labs, c_profs = unsup_sh[ft]
        else:
            Zd = TruncatedSVD(n_components=12, random_state=42).fit_transform(fine_X[ft][:, km])
            labs = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Zd)
            c_profs = {}
            for cid in range(4):
                cm = labs == cid
                if cm.sum() >= 20:
                    sm = fine_pool[ft][:, cm]
                    p = (sm / np.maximum(sm.sum(axis=0, keepdims=True), 1.0)).mean(axis=1)
                    c_profs[cid] = p / max(p.sum(), 1.0)
        cs = fine_log[ft][raw_i, :].mean(axis=0)
        cm_m = {cid: float(cs[labs == cid].mean()) for cid in c_profs}
        hi_p, lo_p = c_profs[max(cm_m, key=cm_m.get)], c_profs[min(cm_m, key=cm_m.get)]

        ft_f = FIXED_FRACS[ft]
        ft_mix = hi_p[:, None] * sample_p_state[None, :] + lo_p[:, None] * (
            1.0 - sample_p_state[None, :]
        )
        bf = (
            FIXED_FRACS["Epithelial"] * sample_epi_profs
            + ft_f * ft_mix
            + other_bg_prof[ft][:, None]
        )
        bf /= np.maximum(bf.sum(axis=0, keepdims=True), 1e-12)
        bl = np.log2(bf * 1e6 + 1.0)

        f_mult = np.tile(np.linspace(0.4, 2.0, n_pats), len(p_grid))
        ft_fv = ft_f * f_mult
        epi_fv = FIXED_FRACS["Epithelial"] - (ft_fv - ft_f)
        bv = (
            epi_fv[None, :] * sample_epi_profs
            + ft_fv[None, :] * ft_mix
            + other_bg_prof[ft][:, None]
        )
        bv /= np.maximum(bv.sum(axis=0, keepdims=True), 1e-12)
        bvl = np.log2(bv * 1e6 + 1.0)

        ws = bl_post["q90Env"][par]
        wv = np.nan_to_num(
            np.array([float(ws.get(g, 0.0)) for g in raw_av], dtype=np.float64), nan=0.0
        )
        rec = dict(
            sig_id=sid,
            was_dom=dom,
            Hard_fix=prow["rho_state_EchoAuditPurify"],
            Hard_part=prow["varF_partial_rho_Purify"],
            Hard_mal=prow["abs_rho_MalProlif_Purify"],
        )
        for g_exp in [2.0, 3.0]:
            we = np.power(wv, g_exp)
            sp = weighted_zscore_sig(bl, raw_i, we)
            spv = weighted_zscore_sig(bvl, raw_i, we)
            tag = f"Prob_g{int(g_exp)}"
            rec[f"{tag}_fix"] = float(spearmanr(sp, sample_p_state).statistic)
            rec[f"{tag}_part"] = float(partial_spearman(spv, sample_p_state, ft_fv))
            rec[f"{tag}_mal"] = abs(float(spearmanr(sp, mal_prolif_true).statistic))
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(V2_DIR / "v18_prob_noncircular_titration.tsv", sep="\t", index=False)
    print(
        f"B2 PROB WEIGHTING ON NON-CIRCULAR BLADDER TITRATION (n={len(df)}, {time.time() - t0:.1f}s)"
    )
    for lbl, sub in [("All surviving (n=157)", df), ("Prev dominated (n=58)", df[df["was_dom"]])]:
        print(
            f"  {lbl:24s}: Fixed [Hard={sub.Hard_fix.median():.3f}, Prob_g2={sub.Prob_g2_fix.median():.3f}, Prob_g3={sub.Prob_g3_fix.median():.3f}] | "
            f"Partial [Hard={sub.Hard_part.median():.3f}, Prob_g2={sub.Prob_g2_part.median():.3f}, Prob_g3={sub.Prob_g3_part.median():.3f}] | "
            f"MalLeak [Hard={sub.Hard_mal.median():.3f}, Prob_g2={sub.Prob_g2_mal.median():.3f}, Prob_g3={sub.Prob_g3_mal.median():.3f}]"
        )


if __name__ == "__main__":
    main()
    run_noncircular_titration()
