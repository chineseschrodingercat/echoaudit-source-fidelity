"""Evaluate Lymphoma EcoTyper cell-state recovery, ecotype assignment, and
within-ecotype co-variation on DepMap 24Q4 pure B-cell lymphoma lines.
"""

from pathlib import Path
import json
import time
import urllib.request
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind, fisher_exact
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
LYMPH_DIR = DATA / "ecotyper_official" / "lymphoma"
LYMPH_DIR.mkdir(parents=True, exist_ok=True)
DEPMAP_DIR = DATA / "depmap_24q4"
TREE_PATH = DATA / "ecotyper_official" / "EcoTyper_tree.json"
OUT_DIR = ROOT / "results" / "verifications"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_lymphoma_official():
    tree = json.loads(TREE_PATH.read_text(encoding="utf-8"))
    rev = tree["sha"]
    eco_out = LYMPH_DIR / "ecotypes.txt"
    if not eco_out.exists():
        url = f"https://raw.githubusercontent.com/digitalcytometry/ecotyper/{rev}/EcoTyper/Lymphoma/Lymphoma_Fractions/Ecotypes/discovery/ecotypes.txt"
        eco_out.write_bytes(
            urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30).read()
        )

    lymph_dirs = sorted(
        set(
            "/".join(t["path"].split("/")[:-1])
            for t in tree["tree"]
            if t["path"].startswith("EcoTyper/Lymphoma/Lymphoma_Fractions/Cell_States/discovery/")
            and t["path"].endswith("/W.txt")
        )
    )
    ct_info = []
    for d in lymph_dirs:
        ct = d.split("/")[-2]
        k = d.split("/")[-1]
        ct_info.append((ct, k))
        for fn in [
            "W.txt",
            "gene_info.txt",
            "initial_gene_info.txt",
            "mapping_to_initial_states.txt",
        ]:
            out_p = LYMPH_DIR / f"{ct}__k{k}__{fn}"
            if not out_p.exists():
                url = f"https://raw.githubusercontent.com/digitalcytometry/ecotyper/{rev}/{d}/{fn}"
                out_p.write_bytes(
                    urllib.request.urlopen(
                        urllib.request.Request(url, headers=HEADERS), timeout=30
                    ).read()
                )
    print(
        f"Cached all {len(ct_info)} Lymphoma EcoTyper cell types + ecotypes.txt at commit {rev[:8]}."
    )
    return ct_info


def scale_rows_r(mat: np.ndarray) -> np.ndarray:
    means = mat.mean(axis=1, keepdims=True)
    stds = mat.std(axis=1, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mat - means) / stds
    z[~np.isfinite(z)] = 0.0
    return z


def nmf_predict_from_scaled(W_full, scaled_data, rng, max_iter=1000, tol=1e-6):
    V_full = np.vstack([np.maximum(scaled_data, 0.0), np.maximum(-scaled_data, 0.0)])
    keep = V_full.var(axis=1, ddof=1) > 0
    V = V_full[keep]
    W = W_full[keep]
    eps = np.finfo(np.float64).eps
    k, n = W.shape[1], V.shape[1]
    H = rng.uniform(0.1, 1.0, size=(k, n))
    W_col_sum = W.sum(axis=0, keepdims=True).T + eps
    WT = W.T
    prev_assign = None
    stable = 0
    for it in range(1, max_iter + 1):
        WH = np.maximum(W @ H, eps)
        H_new = H * ((WT @ (V / WH)) / W_col_sum)
        if it % 10 == 0:
            H_new = np.maximum(H_new, eps)
            rel = np.max(np.abs(H_new - H)) / (np.max(H) + eps)
            H = H_new
            cur = np.argmax(H, axis=0)
            stable = (
                stable + 1 if (prev_assign is not None and np.array_equal(cur, prev_assign)) else 0
            )
            prev_assign = cur
            if rel < tol or (stable >= 40 and rel < 1e-4):
                break
        else:
            H = H_new
    return H / (H.sum(axis=0, keepdims=True) + eps)


def average_fc_marker_genes(scaled_data, gene_state_idx, sample_assign_idx, n_states):
    scores = np.full(n_states, np.nan, dtype=np.float64)
    n_samples = scaled_data.shape[1]
    for s in range(n_states):
        g_mask = gene_state_idx == s
        if g_mask.sum() < 2:
            continue
        in_mask = sample_assign_idx == s
        n_in = int(in_mask.sum())
        if n_in == 0 or n_in == n_samples:
            continue
        sub = scaled_data[g_mask, :]
        scores[s] = float(np.nanmean(sub[:, in_mask].mean(axis=1) - sub[:, ~in_mask].mean(axis=1)))
    return scores


def run_lymphoma_recovery(ct_info, ecotypes_df, expr_df, cohort_name, n_bootstraps=30):
    t0 = time.time()
    print(
        f"\n{'=' * 80}\nRunning OFFICIAL Lymphoma EcoTyper recovery ({n_bootstraps} bootstraps) on: {cohort_name} (n={expr_df.shape[1]})\n{'=' * 80}"
    )
    sig_parts = []
    H_parts = []
    fin_states = {}
    for ct, k in ct_info:
        W_df = pd.read_table(LYMPH_DIR / f"{ct}__k{k}__W.txt", index_col=0)
        igi = pd.read_table(LYMPH_DIR / f"{ct}__k{k}__initial_gene_info.txt")
        mp = pd.read_table(LYMPH_DIR / f"{ct}__k{k}__mapping_to_initial_states.txt")

        genes = [r[:-5] for r in W_df.index if r.endswith("__pos")]
        igi_aligned = igi.set_index("Gene").loc[genes].reset_index()
        sub = expr_df.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
        scaled_data = scale_rows_r(sub)

        w_order = [g + "__pos" for g in genes] + [g + "__neg" for g in genes]
        W_full = W_df.reindex(w_order).fillna(0.0).to_numpy(dtype=np.float64)
        init_states = list(W_df.columns)
        s2i = {s: i for i, s in enumerate(init_states)}
        n_states = len(init_states)
        g_idx = np.array([s2i[s] for s in igi_aligned["State"]], dtype=np.int64)

        H_init = nmf_predict_from_scaled(W_full, scaled_data, np.random.default_rng(42))
        assign_idx = np.argmax(H_init, axis=0)
        ref_avg = average_fc_marker_genes(scaled_data, g_idx, assign_idx, n_states)

        boot_avgs = np.full((n_bootstraps, n_states), np.nan)
        n_g, n_s = scaled_data.shape
        for b in range(n_bootstraps):
            rng_b = np.random.default_rng(101 + b)
            rand_d = np.empty_like(scaled_data)
            for gi in range(n_g):
                rand_d[gi] = scaled_data[gi, rng_b.permutation(n_s)]
            Hb = nmf_predict_from_scaled(W_full, rand_d, rng_b, max_iter=600)
            boot_avgs[b] = average_fc_marker_genes(rand_d, g_idx, np.argmax(Hb, axis=0), n_states)

        with np.errstate(all="ignore"):
            bm = np.nanmean(boot_avgs, axis=0)
            bs = np.nanstd(boot_avgs, axis=0, ddof=1)
            zs = (ref_avg - bm) / bs

        counts = np.bincount(assign_idx, minlength=n_states)
        for _, row in mp.iterrows():
            fs, ins = str(row["State"]), str(row["InitialState"])
            si = s2i[ins]
            sig_parts.append(
                dict(
                    Cohort=cohort_name,
                    CellType=ct,
                    State=fs,
                    ID=f"{ct}_{fs}",
                    n_markers=int((g_idx == si).sum()),
                    n_assigned=int(counts[si]),
                    Z=float(zs[si]),
                    Sig_Z_gt_1_65=bool(np.isfinite(zs[si]) and zs[si] > 1.65),
                )
            )

        H_init_df = pd.DataFrame(H_init, index=init_states, columns=expr_df.columns)
        H_fin = H_init_df.loc[mp["InitialState"].tolist()].copy()
        H_fin.index = [f"{ct}_{s}" for s in mp["State"].tolist()]
        H_parts.append(H_fin)
        init_to_fin = dict(zip(mp["InitialState"].astype(str), mp["State"].astype(str)))
        fin_states[ct] = pd.Series(
            [init_to_fin.get(init_states[i], None) for i in assign_idx], index=expr_df.columns
        ).dropna()

    sig_df = pd.DataFrame(sig_parts).merge(ecotypes_df[["ID", "Ecotype"]], on="ID", how="left")
    sig_df["Ecotype"] = sig_df["Ecotype"].fillna("Unassigned_LE")
    all_H_full = pd.concat(H_parts, axis=0)

    # Ecotype recovery (exact ecotypes_recovery.R)
    assigned_any = set()
    for ct, ser in fin_states.items():
        valid = set(ecotypes_df.loc[ecotypes_df["CellType"] == ct, "State"])
        assigned_any.update(ser[ser.isin(valid)].index)

    all_H = all_H_full.loc[ecotypes_df["ID"].tolist()].copy()
    le_levels = sorted(ecotypes_df["Ecotype"].unique(), key=lambda x: int(x.replace("LE", "")))
    le_H = pd.DataFrame(index=le_levels, columns=all_H.columns, dtype=float)
    le_P = pd.DataFrame(index=le_levels, columns=all_H.columns, dtype=float)
    for le in le_levels:
        inc = ecotypes_df.loc[ecotypes_df["Ecotype"] == le, "ID"].tolist()
        mask = all_H.index.isin(inc)
        le_H.loc[le] = all_H.loc[mask].mean(axis=0)
        _, pvals = ttest_ind(
            all_H.loc[mask].to_numpy(), all_H.loc[~mask].to_numpy(), axis=0, equal_var=False
        )
        le_P.loc[le] = np.nan_to_num(pvals, nan=1.0)
    le_H_norm = le_H.div(le_H.sum(axis=0), axis=1)
    max_le = le_H_norm.idxmax(axis=0)
    ap = pd.Series([le_P.loc[max_le[s], s] for s in le_H_norm.columns], index=le_H_norm.columns)
    _, aq, _, _ = multipletests(ap.to_numpy(), method="fdr_bh")
    aq = pd.Series(aq, index=le_H_norm.columns)
    in_st = pd.Series([s in assigned_any for s in le_H_norm.columns], index=le_H_norm.columns)
    assigned_le = pd.Series(
        np.where((aq < 0.25) & in_st, max_le, "Unassigned"), index=le_H_norm.columns
    )

    le_rows = []
    for le in le_levels:
        inc = ecotypes_df.loc[ecotypes_df["Ecotype"] == le, "ID"].tolist()
        rhos = [
            spearmanr(all_H.loc[inc[i]], all_H.loc[inc[j]]).statistic
            for i in range(len(inc))
            for j in range(i + 1, len(inc))
        ]
        sub_s = sig_df[sig_df["ID"].isin(inc)]
        non_b = sub_s[sub_s["CellType"] != "B.cells"]
        le_rows.append(
            dict(
                Cohort=cohort_name,
                Ecotype=le,
                n_states=len(inc),
                n_sig_Z_gt_1_65=int(sub_s["Sig_Z_gt_1_65"].sum()),
                n_nonB_states=len(non_b),
                n_nonB_sig=int(non_b["Sig_Z_gt_1_65"].sum()),
                median_Z=round(float(sub_s["Z"].median()), 2),
                n_assigned=int((assigned_le == le).sum()),
                pct_assigned=round(100.0 * (assigned_le == le).mean(), 1),
                med_within_LE_H_rho=round(float(np.median(rhos)), 3) if rhos else np.nan,
                max_within_LE_H_rho=round(float(np.max(rhos)), 3) if rhos else np.nan,
            )
        )
    # Background cross-LE H correlation
    le_map = ecotypes_df.set_index("ID")["Ecotype"].to_dict()
    ids = ecotypes_df["ID"].tolist()
    bg_rhos = [
        spearmanr(all_H.loc[ids[i]], all_H.loc[ids[j]]).statistic
        for i in range(len(ids))
        for j in range(i + 1, len(ids))
        if le_map[ids[i]] != le_map[ids[j]]
    ]

    n_tot_st = len(sig_df)
    n_nonb_st = int((sig_df["CellType"] != "B.cells").sum())
    n_nonb_sig = int(((sig_df["CellType"] != "B.cells") & sig_df["Sig_Z_gt_1_65"]).sum())
    n_ass = int((assigned_le != "Unassigned").sum())
    print(f"DONE [{cohort_name}] in {time.time() - t0:.1f}s:")
    print(
        f"  ALL {n_tot_st} Lymphoma states Z>1.65:        {sig_df['Sig_Z_gt_1_65'].sum()}/{n_tot_st} ({100 * sig_df['Sig_Z_gt_1_65'].mean():.1f}%) | median Z={sig_df['Z'].median():.2f}"
    )
    print(
        f"  {n_nonb_st} NON-B-CELL states Z>1.65:       {n_nonb_sig}/{n_nonb_st} ({100 * n_nonb_sig / n_nonb_st:.1f}%) | median Z={sig_df.loc[sig_df['CellType'] != 'B.cells', 'Z'].median():.2f}"
    )
    print(
        f"  Pure cell lines assigned to LE1-LE9:    {n_ass}/{len(assigned_le)} ({100 * n_ass / len(assigned_le):.1f}%)"
    )
    print(f"  Cross-LE background official H rho:     median={np.median(bg_rhos):.3f}")
    return sig_df, pd.DataFrame(le_rows), assigned_le


def main():
    t0 = time.time()
    ct_info = fetch_lymphoma_official()
    ecotypes_df = pd.read_table(LYMPH_DIR / "ecotypes.txt")
    print(
        f"Lymphoma ecotypes.txt: {len(ecotypes_df)} states across {ecotypes_df['Ecotype'].nunique()} ecotypes: {sorted(ecotypes_df['Ecotype'].unique())}"
    )

    # exact literal cross-cell-type gene overlap in lymphoma EcoTyper

    eco_map = ecotypes_df.set_index("ID")["Ecotype"].to_dict()
    state_genes = {}
    state_ct = {}
    all_gene_rows = []
    for ct, k in ct_info:
        gi = pd.read_table(LYMPH_DIR / f"{ct}__k{k}__gene_info.txt")
        for st, grp in gi.groupby("State"):
            sid = f"{ct}_{st}"
            gs = set(grp["Gene"].astype(str))
            state_genes[sid] = gs
            state_ct[sid] = ct
            for g in gs:
                all_gene_rows.append(
                    dict(ID=sid, CellType=ct, State=st, Ecotype=eco_map.get(sid, ""), Gene=g)
                )

    print(
        f"Total final Lymphoma EcoTyper cell states: {len(state_genes)} across {len(ct_info)} cell types."
    )
    sids = sorted(state_genes.keys())
    ov_rows = []
    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            s1, s2 = sids[i], sids[j]
            if state_ct[s1] == state_ct[s2]:
                continue
            inter = state_genes[s1] & state_genes[s2]
            if inter:
                le1, le2 = eco_map.get(s1, ""), eco_map.get(s2, "")
                same_le = le1 != "" and le1 == le2
                ov_rows.append(
                    dict(
                        state1=s1,
                        le1=le1,
                        n1=len(state_genes[s1]),
                        state2=s2,
                        le2=le2,
                        n2=len(state_genes[s2]),
                        same_ecotype=same_le,
                        n_shared=len(inter),
                        min_pct=round(
                            100.0 * len(inter) / min(len(state_genes[s1]), len(state_genes[s2])), 1
                        ),
                        shared_genes=", ".join(sorted(inter)[:12]),
                    )
                )
    df_ov = pd.DataFrame(ov_rows).sort_values(
        ["same_ecotype", "min_pct", "n_shared"], ascending=[False, False, False]
    )
    df_ov.to_csv(OUT_DIR / "v3_lymphoma_literal_gene_overlap.tsv", sep="\t", index=False)

    print(f"\nPART 1: LYMPHOMA ECOTYPER LITERAL CROSS-CELL-TYPE GENE OVERLAP")
    print(f"Total cross-cell-type state pairs sharing >=1 exact gene: {len(df_ov)}")
    print(f"  Within SAME Lymphoma Ecotype (LE1-LE9): {int(df_ov['same_ecotype'].sum())}")
    print(
        f"  Pairs sharing >=20% of smaller state within SAME LE: {int(((df_ov['same_ecotype']) & (df_ov['min_pct'] >= 20)).sum())}"
    )
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.max_rows", 80)
    print(df_ov[df_ov["same_ecotype"]].head(35).to_string(index=False))

    # official lymphoma EcoTyper on pure DepMap cancer cell lines

    models = pd.read_csv(DEPMAP_DIR / "Model.csv", index_col="ModelID")
    expr_raw = pd.read_csv(
        DEPMAP_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0
    )
    info = models.loc[
        expr_raw.index,
        [
            "CellLineName",
            "ModelType",
            "OncotreeLineage",
            "OncotreePrimaryDisease",
            "OncotreeSubtype",
        ],
    ].copy()

    # Cohort A: Pure Mature B-Cell Neoplasms (incl. DLBCL, Burkitt, Follicular, mcl, Myeloma — zero T/NK/Macrophage/Fibro/Endo/DC/Neut)
    b_mask = (info["ModelType"] == "Cell Line") & (
        info["OncotreePrimaryDisease"] == "Mature B-Cell Neoplasms"
    )
    # Also check specifically DLBCL + B-cell Lymphoma (excluding Plasma Cell Myeloma if present)
    print("\nMature B-Cell Neoplasms subtypes in DepMap 24Q4:")
    print(info.loc[b_mask, "OncotreeSubtype"].value_counts().to_string())

    # Cohort B: Pure Solid Cancer Cell Lines (n=1,329 — zero B cells, zero T cells, zero Lymphoma TME)
    solid_excl = (
        info.ModelType.ne("Cell Line")
        | info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast", "Fibroblast"])
        | info.OncotreePrimaryDisease.eq("Non-Cancerous")
        | info.OncotreeLineage.isna()
        | info.OncotreePrimaryDisease.isna()
    )
    solid_mask = ~solid_excl

    # Format expression matrix once
    expr_all = expr_raw.T
    expr_all.index = expr_all.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    expr_all = expr_all.groupby(level=0, sort=False).mean()

    expr_b = expr_all.loc[:, info.index[b_mask]]
    expr_solid = expr_all.loc[:, info.index[solid_mask]]

    sig_b, le_b, assign_b = run_lymphoma_recovery(
        ct_info,
        ecotypes_df,
        expr_b,
        f"DepMap_{expr_b.shape[1]}_PureMatureBCellNeoplasms",
        n_bootstraps=30,
    )
    sig_s, le_s, assign_s = run_lymphoma_recovery(
        ct_info,
        ecotypes_df,
        expr_solid,
        f"DepMap_{expr_solid.shape[1]}_PureSolidCancer",
        n_bootstraps=30,
    )

    pd.concat([sig_b, sig_s], ignore_index=True).to_csv(
        OUT_DIR / "v3_lymphoma_recovery_significance_depmap.tsv", sep="\t", index=False
    )
    le_both = pd.concat([le_b, le_s], ignore_index=True)
    le_both.to_csv(OUT_DIR / "v3_lymphoma_ecotype_summary_depmap.tsv", sep="\t", index=False)

    print("\nLymphoma ecotypes in cell lines")
    print(le_both.to_string(index=False))

    print("\nNon-B states with Z above 1.65")
    non_b_b = sig_b[sig_b["CellType"] != "B.cells"].sort_values("Z", ascending=False)
    print(non_b_b.head(30).round(2).to_string(index=False))

    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
