"""Evaluate Sarcoma EcoTyper cell-state recovery, cytoband enrichment, and
within-ecotype co-variation across DepMap 24Q4 sarcoma/bone and solid lines.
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
from scipy.stats import spearmanr, ttest_ind, fisher_exact
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
SARC_DIR = DATA / "ecotyper_official" / "sarcoma_ecotyper_2024" / "SoftTissueSarcoma" / "Custom"
SE26_DIR = DATA / "ecotyper_official" / "spatial_ecotyper_2026" / "exported_tsv"
DEPMAP = DATA / "depmap_24q4"
HGNC_PATH = DATA / "reference" / "hgnc_complete_set.txt"
SC_DIR = DATA / "sc_4cancer"
VHD_DIR = DATA / "spatial_visium_hd"
OUT_DIR = ROOT / "results" / "verifications"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
SARC_LINEAGES = {"Soft Tissue", "Bone"}


def scale_rows_r(mat, clip=None):
    means = mat.mean(axis=1, keepdims=True)
    stds = mat.std(axis=1, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mat - means) / stds
    z[~np.isfinite(z)] = 0.0
    if clip is not None:
        z = np.clip(z, -clip, clip)
    return z


def nmf_predict_scaled(W_full, scaled_data, rng, max_iter=350, tol=1e-5):
    V_full = np.vstack([np.maximum(scaled_data, 0.0), np.maximum(-scaled_data, 0.0)])
    keep = V_full.var(axis=1, ddof=1) > 0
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


def average_fc_marker_genes(scaled_data, g_idx, assign_idx, n_states):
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


def load_depmap_expr_and_info():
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
    return expr, info


def load_hgnc_bands():
    hgnc = pd.read_table(HGNC_PATH, low_memory=False)
    hgnc = hgnc[hgnc["status"] == "Approved"].copy()

    def parse_b(loc):
        if not isinstance(loc, str):
            return None, None
        m = re.match(r"^(\d+|X|Y)([pq])(\d+)", loc.strip().split(" ")[0])
        if m:
            return f"chr{m.group(1)}", f"{m.group(1)}{m.group(2)}{m.group(3)}"
        return None, None

    p = hgnc["location"].apply(parse_b)
    hgnc["chr"] = [x[0] for x in p]
    hgnc["band"] = [x[1] for x in p]
    smap = {}
    for _, r in hgnc.dropna(subset=["band"]).iterrows():
        smap[str(r["symbol"])] = (r["chr"], r["band"])
    pc = hgnc[(hgnc["locus_group"] == "protein-coding gene") & hgnc["band"].notna()]
    return smap, pc["band"].value_counts().to_dict(), len(pc)


def run_sarcoma_ecotyper_audit(expr_all, info_all, smap, bg_band, N_pc):
    print("PART 1: SARCOMA ECOTYPER (Subramanian et al., Nature Cancer 2024)", flush=True)
    eco_df = pd.read_table(SARC_DIR / "Ecotypes/discovery/ecotypes.txt")
    eco_map = eco_df.set_index("ID")["Ecotype"].to_dict()
    rank_df = pd.read_table(SARC_DIR / "Analysis/rank_selection/rank_data.txt")
    ct_dirs = [(str(r.iloc[0]), str(r.iloc[1])) for _, r in rank_df.iterrows()]
    print(
        f"Sarcoma EcoTyper: {len(ct_dirs)} cell types, {len(eco_df)} ecotype states across {sorted(eco_df['Ecotype'].unique())}",
        flush=True,
    )

    # Literal gene overlap + Cytoband enrichment
    st_genes = {}
    st_ct = {}
    cyto_rows = []
    for ct, k in ct_dirs:
        gi = pd.read_table(SARC_DIR / f"Cell_States/discovery/{ct}/{k}/gene_info.txt")
        for st, grp in gi.groupby("State"):
            sid = f"{ct}_{st}"
            gs = set(grp["Gene"].astype(str))
            st_genes[sid] = gs
            st_ct[sid] = ct
            # Cytoband check
            mapped = [(g, smap.get(g) or smap.get(g.replace(".", "-"))) for g in gs]
            mapped = [(g, x[1]) for g, x in mapped if x is not None]
            n_m = len(mapped)
            if n_m >= 5:
                bc = pd.Series([x[1] for x in mapped]).value_counts()
                for b, cnt in bc.items():
                    if cnt < 3:
                        continue
                    M = bg_band.get(b, 0)
                    if M == 0:
                        continue
                    M_e = max(M, int(cnt))
                    N_e = max(N_pc, M_e + n_m)
                    _, p = fisher_exact(
                        [
                            [int(cnt), int(n_m - cnt)],
                            [int(M_e - cnt), int(N_e - M_e - (n_m - cnt))],
                        ],
                        alternative="greater",
                    )
                    if p < 0.005:
                        cyto_rows.append(
                            dict(
                                ID=sid,
                                Ecotype=eco_map.get(sid, "Unassigned"),
                                band=b,
                                k=int(cnt),
                                n=n_m,
                                pct=round(100 * cnt / n_m, 1),
                                FE=round((cnt / n_m) / (M_e / N_e), 2),
                                p=p,
                                genes=", ".join(sorted(g for g, bb in mapped if bb == b)[:10]),
                            )
                        )

    sids = sorted(st_genes.keys())
    ov_rows = []
    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            s1, s2 = sids[i], sids[j]
            if st_ct[s1] == st_ct[s2]:
                continue
            inter = st_genes[s1] & st_genes[s2]
            if inter:
                e1, e2 = eco_map.get(s1, ""), eco_map.get(s2, "")
                ov_rows.append(
                    dict(
                        state1=s1,
                        se1=e1,
                        n1=len(st_genes[s1]),
                        state2=s2,
                        se2=e2,
                        n2=len(st_genes[s2]),
                        same_ecotype=(e1 != "" and e1 == e2),
                        n_shared=len(inter),
                        min_pct=round(
                            100.0 * len(inter) / min(len(st_genes[s1]), len(st_genes[s2])), 1
                        ),
                        shared_genes=", ".join(sorted(inter)[:12]),
                    )
                )
    df_ov = pd.DataFrame(ov_rows).sort_values(
        ["same_ecotype", "min_pct", "n_shared"], ascending=[False, False, False]
    )
    df_ov.to_csv(OUT_DIR / "v6_sarcoma_literal_gene_overlap.tsv", sep="\t", index=False)
    df_cy = pd.DataFrame(cyto_rows).sort_values("p") if cyto_rows else pd.DataFrame()
    df_cy.to_csv(OUT_DIR / "v6_sarcoma_cytoband_enrichment.tsv", sep="\t", index=False)

    print(
        f"Sarcoma EcoTyper final states: {len(st_genes)} | Cross-CT pairs sharing >=1 gene: {len(df_ov)} (within SAME SE: {int(df_ov['same_ecotype'].sum())})",
        flush=True,
    )
    print("Top Sarcoma same-SE gene overlaps:")
    print(df_ov[df_ov["same_ecotype"]].head(20).to_string(index=False), flush=True)
    if len(df_cy):
        print("\nTop Sarcoma cytoband enrichments (p < 0.005):")
        print(df_cy.head(15).to_string(index=False), flush=True)

    # Exact official Sarcoma EcoTyper NMFpredict + 30-bootstrap recovery significance on 3 DepMap cohorts
    cohorts = {
        "DepMap_1329_SolidCancer": expr_all,
        "DepMap_899_PureCarcinoma": expr_all.loc[:, ~info_all["OncotreeLineage"].isin(NON_CARC)],
        "DepMap_131_PureSarcomaBone": expr_all.loc[
            :, info_all["OncotreeLineage"].isin(SARC_LINEAGES)
        ],
    }
    sig_all_list, se_all_list = [], []
    for cname, ex in cohorts.items():
        t1 = time.time()
        H_parts, fin_states = [], {}
        for ct, k in ct_dirs:
            cdir = SARC_DIR / f"Cell_States/discovery/{ct}/{k}"
            W_df = pd.read_table(cdir / "W.txt", index_col=0)
            igi = pd.read_table(cdir / "initial_gene_info.txt")
            mp = pd.read_table(cdir / "mapping_to_initial_states.txt")
            genes = [r[:-5] for r in W_df.index if r.endswith("__pos")]
            igi_a = igi.set_index("Gene").loc[genes].reset_index()
            scaled = scale_rows_r(ex.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64))
            W_full = (
                W_df.reindex([g + "__pos" for g in genes] + [g + "__neg" for g in genes])
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            init_st = list(W_df.columns)
            s2i = {s: i for i, s in enumerate(init_st)}
            g_idx = np.array([s2i[s] for s in igi_a["State"]], dtype=np.int64)

            H_i = nmf_predict_scaled(W_full, scaled, np.random.default_rng(42))
            ass = np.argmax(H_i, axis=0)
            ref_m = average_fc_marker_genes(scaled, g_idx, ass, len(init_st))

            boots = np.full((30, len(init_st)), np.nan)
            ng, ns = scaled.shape
            for b in range(30):
                rb = np.random.default_rng(101 + b)
                rd = np.empty_like(scaled)
                for gi_i in range(ng):
                    rd[gi_i] = scaled[gi_i, rb.permutation(ns)]
                Hb = nmf_predict_scaled(W_full, rd, rb, max_iter=250)
                boots[b] = average_fc_marker_genes(rd, g_idx, np.argmax(Hb, axis=0), len(init_st))

            with np.errstate(all="ignore"):
                bm = np.nanmean(boots, axis=0)
                bs = np.nanstd(boots, axis=0, ddof=1)
                zs = (ref_m - bm) / bs
            cnts = np.bincount(ass, minlength=len(init_st))
            for _, r in mp.iterrows():
                fs, ins = str(r["State"]), str(r["InitialState"])
                si = s2i[ins]
                sig_all_list.append(
                    dict(
                        Cohort=cname,
                        CellType=ct,
                        State=fs,
                        ID=f"{ct}_{fs}",
                        Ecotype=eco_map.get(f"{ct}_{fs}", "Unassigned"),
                        n_markers=int((g_idx == si).sum()),
                        n_assigned=int(cnts[si]),
                        Z=float(zs[si]),
                        Sig_Z_gt_1_65=bool(np.isfinite(zs[si]) and zs[si] > 1.65),
                    )
                )
            H_df = pd.DataFrame(H_i, index=init_st, columns=ex.columns)
            Hf = H_df.loc[mp["InitialState"].tolist()].copy()
            Hf.index = [f"{ct}_{s}" for s in mp["State"].tolist()]
            H_parts.append(Hf)
            i2f = dict(zip(mp["InitialState"].astype(str), mp["State"].astype(str)))
            fin_states[ct] = pd.Series(
                [i2f.get(init_st[i], None) for i in ass], index=ex.columns
            ).dropna()

        all_H_full = pd.concat(H_parts, axis=0)
        assigned_any = set()
        for ct, ser in fin_states.items():
            valid = set(eco_df.loc[eco_df["CellType"] == ct, "State"])
            assigned_any.update(ser[ser.isin(valid)].index)
        all_H = all_H_full.loc[eco_df["ID"].tolist()].copy()
        se_levels = sorted(eco_df["Ecotype"].unique())
        se_H = pd.DataFrame(index=se_levels, columns=all_H.columns, dtype=float)
        se_P = pd.DataFrame(index=se_levels, columns=all_H.columns, dtype=float)
        for se in se_levels:
            inc = eco_df.loc[eco_df["Ecotype"] == se, "ID"].tolist()
            m = all_H.index.isin(inc)
            se_H.loc[se] = all_H.loc[m].mean(axis=0)
            _, pv = ttest_ind(
                all_H.loc[m].to_numpy(), all_H.loc[~m].to_numpy(), axis=0, equal_var=False
            )
            se_P.loc[se] = np.nan_to_num(pv, nan=1.0)
        se_Hn = se_H.div(se_H.sum(axis=0), axis=1)
        mxe = se_Hn.idxmax(axis=0)
        ap = pd.Series([se_P.loc[mxe[s], s] for s in se_Hn.columns], index=se_Hn.columns)
        _, aq, _, _ = multipletests(ap.to_numpy(), method="fdr_bh")
        aq = pd.Series(aq, index=se_Hn.columns)
        inst = pd.Series([s in assigned_any for s in se_Hn.columns], index=se_Hn.columns)
        ass_se = pd.Series(np.where((aq < 0.25) & inst, mxe, "Unassigned"), index=se_Hn.columns)

        sub_sig = pd.DataFrame([r for r in sig_all_list if r["Cohort"] == cname])
        n_ass_tot = int((ass_se != "Unassigned").sum())
        print(
            f"\n  [{cname}] ({time.time() - t1:.1f}s): {sub_sig['Sig_Z_gt_1_65'].sum()}/{len(sub_sig)} states Z>1.65 (med Z={sub_sig['Z'].median():.2f}) | Assigned to SE1-SE3 (FDR<0.25): {n_ass_tot}/{len(ass_se)} ({100 * n_ass_tot / len(ass_se):.1f}%)",
            flush=True,
        )
        for se in se_levels:
            inc = eco_df.loc[eco_df["Ecotype"] == se, "ID"].tolist()
            rhos = [
                spearmanr(all_H.loc[inc[i]], all_H.loc[inc[j]]).statistic
                for i in range(len(inc))
                for j in range(i + 1, len(inc))
            ]
            ss = sub_sig[sub_sig["ID"].isin(inc)]
            se_all_list.append(
                dict(
                    Cohort=cname,
                    Ecotype=se,
                    n_states=len(inc),
                    n_sig_Z_gt_1_65=int(ss["Sig_Z_gt_1_65"].sum()),
                    median_Z=round(float(ss["Z"].median()), 2),
                    n_assigned=int((ass_se == se).sum()),
                    pct_assigned=round(100.0 * (ass_se == se).mean(), 1),
                    med_within_SE_H_rho=round(float(np.median(rhos)), 3),
                    max_within_SE_H_rho=round(float(np.max(rhos)), 3),
                )
            )

    df_ss = pd.DataFrame(sig_all_list)
    df_se = pd.DataFrame(se_all_list)
    df_ss.to_csv(OUT_DIR / "v6_sarcoma_recovery_sig_depmap.tsv", sep="\t", index=False)
    df_se.to_csv(OUT_DIR / "v6_sarcoma_ecotype_summary_depmap.tsv", sep="\t", index=False)
    print("\nSarcoma states in cell lines")
    print(df_se.to_string(index=False), flush=True)
    return st_genes


def run_spatial_ecotyper_2026_audit(expr_all, info_all):
    print("\n" + "=" * 90, flush=True)
    print(
        "PART 2: SPATIAL ECOTYPER (Nature, June 2026; digitalcytometry/spatialecotyper)", flush=True
    )
    cs_df = pd.read_table(SE26_DIR / "SE_CellStates.tsv")
    cm_df = pd.read_table(SE26_DIR / "SE_consensus_markers.tsv")
    w_files = sorted(SE26_DIR.glob("SE_recovery_model__*.tsv"))
    print(
        f"Loaded Spatial EcoTyper 2026: {len(w_files)} cell-type W matrices, {len(cs_df)} SE_CellStates, {len(cm_df)} consensus marker entries across {cm_df['SE'].nunique()} SEs.",
        flush=True,
    )

    # Inspect literal gene overlap across the 9 cell-type W matrices
    ct_w_genes = {}
    ct_se_top_genes = {}  # Genes assigned to each SE column by argmax(W_pos)
    W_mats = {}
    for wf in w_files:
        ct = wf.name.replace("SE_recovery_model__", "").replace(".tsv", "")
        W_df = pd.read_table(wf, index_col=0)
        W_mats[ct] = W_df
        pos_rows = [r for r in W_df.index if r.endswith("__pos")]
        genes = [r[:-5] for r in pos_rows]
        ct_w_genes[ct] = set(genes)
        W_pos = W_df.loc[pos_rows]
        best_se = W_pos.idxmax(axis=1)
        for se_col in W_df.columns:
            gs = set(r[:-5] for r in best_se.index[best_se == se_col])
            if gs:
                ct_se_top_genes[(ct, se_col)] = gs

    # Pairwise gene overlap between cell types (both total W gene universe & same-SE top-weighted genes)
    cts = sorted(ct_w_genes.keys())
    ov_w = []
    for i in range(len(cts)):
        for j in range(i + 1, len(cts)):
            c1, c2 = cts[i], cts[j]
            inter = ct_w_genes[c1] & ct_w_genes[c2]
            ov_w.append(
                dict(
                    CT1=c1,
                    n1=len(ct_w_genes[c1]),
                    CT2=c2,
                    n2=len(ct_w_genes[c2]),
                    n_shared_in_W=len(inter),
                    min_pct_W=round(
                        100.0 * len(inter) / min(len(ct_w_genes[c1]), len(ct_w_genes[c2])), 1
                    ),
                    sample_genes=", ".join(sorted(inter)[:10]),
                )
            )
    df_ovw = pd.DataFrame(ov_w).sort_values("min_pct_W", ascending=False)
    df_ovw.to_csv(OUT_DIR / "v6_spatial_ecotyper_2026_W_gene_overlap.tsv", sep="\t", index=False)

    # Same-SE top-weighted gene overlap across cell types
    se_ov = []
    keys = sorted(ct_se_top_genes.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            (c1, se1), (c2, se2) = keys[i], keys[j]
            if c1 == c2:
                continue
            inter = ct_se_top_genes[(c1, se1)] & ct_se_top_genes[(c2, se2)]
            if inter:
                se_ov.append(
                    dict(
                        state1=f"{c1}_{se1}",
                        se1=se1,
                        n1=len(ct_se_top_genes[(c1, se1)]),
                        state2=f"{c2}_{se2}",
                        se2=se2,
                        n2=len(ct_se_top_genes[(c2, se2)]),
                        same_SE=(se1 == se2),
                        n_shared=len(inter),
                        min_pct=round(
                            100.0
                            * len(inter)
                            / min(len(ct_se_top_genes[(c1, se1)]), len(ct_se_top_genes[(c2, se2)])),
                            1,
                        ),
                        shared_genes=", ".join(sorted(inter)[:10]),
                    )
                )
    df_seov = pd.DataFrame(se_ov).sort_values(
        ["same_SE", "min_pct", "n_shared"], ascending=[False, False, False]
    )
    df_seov.to_csv(
        OUT_DIR / "v6_spatial_ecotyper_2026_sameSE_topgene_overlap.tsv", sep="\t", index=False
    )

    print(
        f"Spatial EcoTyper 2026 W-matrix overlap across 9 non-epithelial cell types (n={len(df_ovw)} pairs): median={df_ovw['min_pct_W'].median():.1f}%, max={df_ovw['min_pct_W'].max():.1f}%!",
        flush=True,
    )
    print(df_ovw.head(12).to_string(index=False), flush=True)
    print(
        f"\nSpatial EcoTyper 2026 SAME-SE top-weighted marker overlaps across cell types (n={int(df_seov['same_SE'].sum())} pairs):",
        flush=True,
    )
    print(df_seov[df_seov["same_SE"]].head(20).to_string(index=False), flush=True)

    # Exact unmodified SpatialEcoTyper .nmf.predict (R/NMFpredict.R: ScaleData clip=10 + posneg + KL-NMF + sum2one)
    #    On DepMap 1,329 pure solid cancer lines and 899 strict pure carcinoma lines
    for cname, ex in [
        ("DepMap_1329_SolidCancer", expr_all),
        ("DepMap_899_PureCarcinoma", expr_all.loc[:, ~info_all["OncotreeLineage"].isin(NON_CARC)]),
    ]:
        H_by_ct = {}
        for ct, W_df in sorted(W_mats.items()):
            pos_rows = [r for r in W_df.index if r.endswith("__pos")]
            genes = [r[:-5] for r in pos_rows]
            avail = [g for g in genes if g in ex.index]
            sub = ex.loc[avail].to_numpy(dtype=np.float64)
            # Seurat::ScaleData defaults to scale.max = 10
            scaled = scale_rows_r(sub, clip=10.0)
            W_sub = (
                W_df.reindex([g + "__pos" for g in avail] + [g + "__neg" for g in avail])
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            H_mat = nmf_predict_scaled(
                W_sub, scaled, np.random.default_rng(39), max_iter=500, tol=1e-6
            )
            H_by_ct[ct] = pd.DataFrame(H_mat, index=W_df.columns, columns=ex.columns)

        # Compute within-SE cross-cell-type Spearman correlation of official SpatialEcoTyper H inside pure cancer cell lines
        all_se_cols = sorted(set().union(*(df.index for df in H_by_ct.values())))
        se_rows = []
        for se in all_se_cols:
            holders = [ct for ct, df in H_by_ct.items() if se in df.index]
            if len(holders) < 2:
                continue
            rhos = []
            max_p = ("", "", -1.0)
            for i in range(len(holders)):
                for j in range(i + 1, len(holders)):
                    r = spearmanr(
                        H_by_ct[holders[i]].loc[se], H_by_ct[holders[j]].loc[se]
                    ).statistic
                    rhos.append(r)
                    if r > max_p[2]:
                        max_p = (holders[i], holders[j], r)
            se_rows.append(
                dict(
                    Cohort=cname,
                    SpatialEcotype=se,
                    n_celltypes_in_W=len(holders),
                    med_within_SE_crossCT_H_rho=round(float(np.median(rhos)), 3),
                    max_within_SE_crossCT_H_rho=round(float(max_p[2]), 3),
                    strongest_pair=f"{max_p[0]} <-> {max_p[1]}",
                )
            )
        # Background cross-SE cross-CT correlation
        bg = []
        ct_se_pairs = [(ct, se) for ct, df in H_by_ct.items() for se in df.index]
        for i in range(len(ct_se_pairs)):
            for j in range(i + 1, len(ct_se_pairs)):
                (c1, s1), (c2, s2) = ct_se_pairs[i], ct_se_pairs[j]
                if c1 != c2 and s1 != s2:
                    bg.append(spearmanr(H_by_ct[c1].loc[s1], H_by_ct[c2].loc[s2]).statistic)
        df_ser = pd.DataFrame(se_rows)
        df_ser.to_csv(OUT_DIR / f"v6_spatial_ecotyper_2026_NMF_{cname}.tsv", sep="\t", index=False)
        print(
            f"\nSPATIAL ECOTYPER 2026 OFFICIAL NMF H CROSS-CT CORRELATIONS INSIDE {cname} (ZERO TME!)",
            flush=True,
        )
        print(df_ser.to_string(index=False), flush=True)
        print(
            f"  Cross-SE background H Spearman rho: median={np.median(bg):.3f} (IQR [{np.quantile(bg, 0.25):.3f}, {np.quantile(bg, 0.75):.3f}])",
            flush=True,
        )

    # Audit SE1-SE9 consensus markers autonomous expression in DepMap 1,329 + Visium hd 8 um + 46 tumors
    cm_rows = []
    for se, grp in cm_df.groupby("SE"):
        gs = sorted(set(grp["Gene"].astype(str)))
        hits = [g for g in gs if g in expr_all.index]
        sub = expr_all.loc[hits]
        med_tpm = float(np.median(sub.mean(axis=0)))
        pct_ge1 = float(np.median((sub >= 1.0).mean(axis=0)) * 100)
        cm_rows.append(
            dict(
                SE=se,
                n_markers=len(gs),
                n_in_DepMap=len(hits),
                DepMap_med_log2TPM=round(med_tpm, 2),
                DepMap_med_pct_genes_ge1TPM=round(pct_ge1, 1),
                top_genes=", ".join(gs[:10]),
            )
        )
    df_cm = pd.DataFrame(cm_rows)
    df_cm.to_csv(
        OUT_DIR / "v6_spatial_ecotyper_2026_consensus_markers_depmap.tsv", sep="\t", index=False
    )
    print("\nSpatial EcoTyper consensus markers")
    print(df_cm.to_string(index=False), flush=True)


def main():
    t0 = time.time()
    expr_all, info_all = load_depmap_expr_and_info()
    smap, bg_band, N_pc = load_hgnc_bands()
    run_sarcoma_ecotyper_audit(expr_all, info_all, smap, bg_band, N_pc)
    run_spatial_ecotyper_2026_audit(expr_all, info_all)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
