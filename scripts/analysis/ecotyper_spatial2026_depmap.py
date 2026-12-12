"""Audit Spatial EcoTyper (2026) recovery weight matrices, marker overlap,
cytoband enrichment, and DepMap 24Q4 projection behavior.
"""

from pathlib import Path
import re
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, fisher_exact

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
SE26_DIR = DATA / "ecotyper_official" / "spatial_ecotyper_2026" / "exported_tsv"
DEPMAP = DATA / "depmap_24q4"
HGNC_PATH = DATA / "reference" / "hgnc_complete_set.txt"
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


def scale_rows_r(mat, clip=10.0):
    means = mat.mean(axis=1, keepdims=True)
    stds = mat.std(axis=1, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mat - means) / stds
    z[~np.isfinite(z)] = 0.0
    if clip is not None:
        z = np.clip(z, -clip, clip)
    return z


def nmf_predict_scaled(W_full, scaled_data, rng, max_iter=500, tol=1e-6):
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


def load_depmap():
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
    smap = {
        str(r["symbol"]): (r["chr"], r["band"]) for _, r in hgnc.dropna(subset=["band"]).iterrows()
    }
    pc = hgnc[(hgnc["locus_group"] == "protein-coding gene") & hgnc["band"].notna()]
    return smap, pc["band"].value_counts().to_dict(), len(pc)


def main():
    t0 = time.time()
    expr_all, info_all = load_depmap()
    smap, bg_band, N_pc = load_hgnc_bands()

    cm_df = pd.read_table(SE26_DIR / "SE_consensus_markers.tsv")
    w_files = sorted(SE26_DIR.glob("SE_recovery_model__*.tsv"))
    print(
        f"Loaded Spatial EcoTyper 2026: {len(w_files)} non-epithelial cell-type W matrices, {len(cm_df)} consensus marker entries across {cm_df['SE'].nunique()} SEs.",
        flush=True,
    )

    # Inspect W matrices, gene universes, and same-SE top-weighted genes
    ct_w_genes = {}
    ct_se_top_genes = {}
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
        print(
            f"  W[{ct}]: {len(genes)} genes x {len(W_df.columns)} states ({list(W_df.columns)})",
            flush=True,
        )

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
                        shared_genes=", ".join(sorted(inter)[:12]),
                    )
                )
    df_seov = pd.DataFrame(se_ov).sort_values(
        ["same_SE", "min_pct", "n_shared"], ascending=[False, False, False]
    )
    df_seov.to_csv(
        OUT_DIR / "v6_spatial_ecotyper_2026_sameSE_topgene_overlap.tsv", sep="\t", index=False
    )

    print(
        f"\nSpatial EcoTyper 2026 W-matrix overlap across 9 non-epithelial cell types (n={len(df_ovw)} pairs): median={df_ovw['min_pct_W'].median():.1f}%, max={df_ovw['min_pct_W'].max():.1f}%!",
        flush=True,
    )
    print(df_ovw.head(15).to_string(index=False), flush=True)
    print(
        f"\nSpatial EcoTyper 2026 SAME-SE top-weighted marker overlaps across cell types (n={int(df_seov['same_SE'].sum())} pairs):",
        flush=True,
    )
    print(df_seov[df_seov["same_SE"]].head(25).to_string(index=False), flush=True)

    # Cytoband enrichment check on Spatial EcoTyper 2026 W-matrix states & SE1-SE9 consensus markers
    cy_rows = []
    for (ct, se), gs in sorted(ct_se_top_genes.items()):
        mapped = [(g, smap.get(g) or smap.get(g.replace(".", "-"))) for g in gs]
        mapped = [(g, x[1]) for g, x in mapped if x is not None]
        n_m = len(mapped)
        if n_m < 5:
            continue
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
                [[int(cnt), int(n_m - cnt)], [int(M_e - cnt), int(N_e - M_e - (n_m - cnt))]],
                alternative="greater",
            )
            if p < 0.001:
                cy_rows.append(
                    dict(
                        ID=f"{ct}_{se}",
                        SE=se,
                        band=b,
                        k=int(cnt),
                        n=n_m,
                        pct=round(100 * cnt / n_m, 1),
                        FE=round((cnt / n_m) / (M_e / N_e), 2),
                        p=p,
                        genes=", ".join(sorted(g for g, bb in mapped if bb == b)[:10]),
                    )
                )
    df_cy = pd.DataFrame(cy_rows).sort_values("p") if cy_rows else pd.DataFrame()
    df_cy.to_csv(
        OUT_DIR / "v6_spatial_ecotyper_2026_cytoband_enrichment.tsv", sep="\t", index=False
    )
    if len(df_cy):
        print(f"\nTop Spatial EcoTyper 2026 cytoband enrichments (p < 0.001, n={len(df_cy)}):")
        print(df_cy.head(15).to_string(index=False), flush=True)

    # unmodified SpatialEcoTyper .nmf.predict (Seurat::ScaleData clip=10 + posneg + KL-NMF + sum2one)
    #    On DepMap 1,329 pure solid cancer & 899 strict pure carcinoma lines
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

    # Audit SE1-SE9 consensus markers autonomous expression in DepMap 1,329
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
                top_genes=", ".join(gs[:12]),
            )
        )
    df_cm = pd.DataFrame(cm_rows)
    df_cm.to_csv(
        OUT_DIR / "v6_spatial_ecotyper_2026_consensus_markers_depmap.tsv", sep="\t", index=False
    )
    print("\nSpatial EcoTyper consensus markers in cancer cell lines")
    print(df_cm.to_string(index=False), flush=True)
    print(f"\nTotal V6b Spatial EcoTyper 2026 runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
