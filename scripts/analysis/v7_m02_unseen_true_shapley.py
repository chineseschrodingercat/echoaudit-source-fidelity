"""Compute fixed-background Shapley shares using six external compartments.

The per-cohort and pooled tables take medians over different tumor sets."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pan_atlas_46tumors_audit import load_46_tumors

OUT = ROOT / "results" / "v7_audit"
OUT.mkdir(parents=True, exist_ok=True)
T = ROOT / "manuscript" / "tables"

LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
L6_IDX = {ln: i for i, ln in enumerate(LIN6)}

# Precompute 6-compartment Shapley coalition masks (2^6 = 64)
_N6 = 6
_MASKS6 = (np.arange(2**_N6)[:, None] & (1 << np.arange(_N6))) != 0
_SHAP_IX6 = [np.flatnonzero(~_MASKS6[:, i]) for i in range(_N6)]
_SHAP_W6 = [
    np.array([1.0 / (_N6 * comb(_N6 - 1, int(k))) for k in _MASKS6[ix].sum(axis=1)], dtype=float)
    for ix in _SHAP_IX6
]


def shapley_shares_6(
    counts_6xG: np.ndarray, indices: np.ndarray, bulk_sorted: np.ndarray | None = None
) -> np.ndarray:
    """Exact 64-coalition Shapley attribution over UCell Mann-Whitney ranks (6 compartments).
    Uses fixed background sorted gene counts (all non-signature genes summed across all 6 compartments),
    matching pan_atlas_46tumors_audit.shapley_shares_fast identically.
    """
    target = counts_6xG[:, indices]
    keep = np.ones(counts_6xG.shape[1], dtype=bool)
    keep[indices] = False
    background = np.sort(counts_6xG[:, keep].sum(axis=0))
    values = _MASKS6 @ target  # (64, k_genes)
    scores = (
        len(indices)
        + 1
        + np.searchsorted(background, values, "left")
        + np.searchsorted(background, values, "right")
    ).mean(axis=1) / (2.0 * counts_6xG.shape[1])
    parts = np.empty(_N6, dtype=float)
    for i in range(_N6):
        ix = _SHAP_IX6[i]
        parts[i] = np.dot(_SHAP_W6[i], scores[ix | (1 << i)] - scores[ix])
    s = parts.sum()
    return parts / s if s > 0 else np.full(_N6, np.nan)


def eval_unseen54_shapley(mat6, keys6, g2i_u, sig_meta_df, sig2g, label):
    t0 = time.time()
    cohorts = sorted(set(k[0] for k in keys6))
    coh_idx = {c: [i for i, k in enumerate(keys6) if k[0] == c] for c in cohorts}
    # Precompute per-tumor compartment library totals
    comp_libs = mat6.sum(axis=2)  # (54, 6)
    fracs = comp_libs / np.maximum(comp_libs.sum(axis=1, keepdims=True), 1.0)

    # Pre-filter valid signatures
    sig_entries = []
    for _, row in sig_meta_df.iterrows():
        sid = row["sig_id"]
        par = str(row["named_parent"])
        if par not in L6_IDX or par == "Neutrophil":
            continue
        raw_g = sig2g.get(sid, sig2g.get(sid.replace("PublishedBench::", "Paper1Ref::"), []))
        ix = np.array(sorted(set(g2i_u[g] for g in raw_g if g in g2i_u)), dtype=np.int64)
        if len(ix) < 2:
            continue
        sig_entries.append((sid, par, L6_IDX[par], str(row["EchoAudit_Grade"]), ix))

    # Compute per-tumor Shapley & UMI shares for all 54 tumors x sig_entries
    # Cache per-tumor total counts for fast background construction
    n_t = mat6.shape[0]
    bulk_all = mat6.sum(axis=1)  # (54, G)
    n_sigs = len(sig_entries)
    print(
        f"[{label}] Computing exact 64-coalition Shapley for {n_sigs} signatures x {n_t} unseen tumors...",
        flush=True,
    )

    # Store arrays: (n_sigs, n_t, 6) for shapley and umi_share
    shap_arr = np.full((n_sigs, n_t, 6), np.nan, dtype=np.float64)
    umi_arr = np.full((n_sigs, n_t, 6), np.nan, dtype=np.float64)

    for ti in range(n_t):
        c_mat = mat6[ti]  # (6, G)
        b_vec = bulk_all[ti]  # (G,)
        # Sort full bulk vector once per tumor; we can fast-remove target indices using exact sort
        order = np.argsort(b_vec, kind="mergesort")
        b_sorted = b_vec[order]
        inv_rank = np.empty_like(order)
        inv_rank[order] = np.arange(len(b_vec))
        G = len(b_vec)

        for si, (sid, par, pk, grd, ix) in enumerate(sig_entries):
            m_sub = c_mat[:, ix]  # (6, k)
            u_by_c = m_sub.sum(axis=1)
            u_tot = u_by_c.sum()
            if u_tot <= 0:
                continue
            umi_arr[si, ti] = u_by_c / u_tot

            # Remove target positions from b_sorted in O(G) via boolean mask on sorted order
            rm = np.ones(G, dtype=bool)
            rm[inv_rank[ix]] = False
            bg = b_sorted[rm]
            vals = _MASKS6 @ m_sub
            scores = (
                len(ix) + 1 + np.searchsorted(bg, vals, "left") + np.searchsorted(bg, vals, "right")
            ).mean(axis=1) / (2.0 * G)
            parts = np.empty(_N6, dtype=float)
            for i in range(_N6):
                ix6 = _SHAP_IX6[i]
                parts[i] = np.dot(_SHAP_W6[i], scores[ix6 | (1 << i)] - scores[ix6])
            s_sum = parts.sum()
            if s_sum > 0:
                shap_arr[si, ti] = parts / s_sum

    print(f"  Completed in {time.time() - t0:.1f}s", flush=True)

    # Aggregate both (A) per (cohort, sig_id) and (B) per unique signature across all 54 tumors
    coh_rows = []
    uniq_rows = []
    for si, (sid, par, pk, grd, ix) in enumerate(sig_entries):
        # Per-cohort aggregation (matching unseen54 valid-tumor mask: fracs[:, pk] > 1e-4 & >=6 tumors)
        for coh in cohorts:
            t_idxs = [
                ti
                for ti in coh_idx[coh]
                if fracs[ti, pk] > 1e-4 and np.isfinite(shap_arr[si, ti, pk])
            ]
            if len(t_idxs) < 6:
                continue
            sh_c = shap_arr[si, t_idxs]  # (Nt, 6)
            um_c = umi_arr[si, t_idxs]  # (Nt, 6)
            med_sh = np.nanmedian(sh_c, axis=0)
            med_um = np.nanmedian(um_c, axis=0)
            coh_rows.append(
                dict(
                    dataset=label,
                    cohort=coh,
                    sig_id=sid,
                    parent=par,
                    grade=grd,
                    n_tumors=len(t_idxs),
                    med_mol_share=float(med_um[pk]),
                    umi_gt50=bool(med_um[pk] > 0.50),
                    umi_rk1=bool(int(np.argmax(med_um)) == pk),
                    med_shap_pct=round(100.0 * float(med_sh[pk]), 2),
                    shap_top_lin=LIN6[int(np.argmax(med_sh))],
                    shap_rk1=bool(int(np.argmax(med_sh)) == pk),
                    pct_tumors_shap_rk1=round(
                        100.0 * float(np.mean(np.argmax(sh_c, axis=1) == pk)), 1
                    ),
                )
            )

        # Unique-signature aggregation across all valid unseen tumors (pooled 54 tumors)
        t_all = [
            ti for ti in range(n_t) if fracs[ti, pk] > 1e-4 and np.isfinite(shap_arr[si, ti, pk])
        ]
        if len(t_all) >= 6:
            sh_a = shap_arr[si, t_all]
            um_a = umi_arr[si, t_all]
            med_sh = np.nanmedian(sh_a, axis=0)
            med_um = np.nanmedian(um_a, axis=0)
            uniq_rows.append(
                dict(
                    dataset=label,
                    sig_id=sid,
                    parent=par,
                    grade=grd,
                    n_tumors=len(t_all),
                    med_mol_share=float(med_um[pk]),
                    umi_gt50=bool(med_um[pk] > 0.50),
                    umi_rk1=bool(int(np.argmax(med_um)) == pk),
                    med_shap_pct=round(100.0 * float(med_sh[pk]), 2),
                    shap_top_lin=LIN6[int(np.argmax(med_sh))],
                    shap_rk1=bool(int(np.argmax(med_sh)) == pk),
                    pct_tumors_shap_rk1=round(
                        100.0 * float(np.mean(np.argmax(sh_a, axis=1) == pk)), 1
                    ),
                )
            )

    df_coh = pd.DataFrame(coh_rows)
    df_uniq = pd.DataFrame(uniq_rows)

    for lvl, d in [("Cohort x Sig", df_coh), ("Unique Sig (54t pooled)", df_uniq)]:
        ov = d[d["umi_gt50"]]
        un = d[~d["umi_gt50"]]
        print(f"\n  [{label} | {lvl}] total={len(d)}")
        print(
            f"    S_mol > 50% -> True Shapley Rank-1 precision: {int(ov['shap_rk1'].sum())}/{len(ov)} ({100 * ov['shap_rk1'].mean():.1f}%)"
        )
        print(
            f"    S_mol <= 50% -> True Shapley Rank-1 (plurality zone): {int(un['shap_rk1'].sum())}/{len(un)} ({100 * un['shap_rk1'].mean():.1f}%)"
        )
        print(
            f"    S_mol > 50% -> UMI Rank-1 (tautological check): {int(ov['umi_rk1'].sum())}/{len(ov)} ({100 * ov['umi_rk1'].mean():.1f}%)"
        )
        ct = pd.crosstab(
            d["shap_rk1"], d["umi_rk1"], rownames=["Shapley_Rk1"], colnames=["UMI_Rk1"]
        )
        print("    Cross-tab Shapley_Rk1 vs UMI_Rk1:")
        print(ct.to_string())

    return df_coh, df_uniq


def reconcile_discovery_46_same_universe(s6_strict, sig2g):
    """Same-universe (6-compartment, exact same genes & tumors) comparison of UMI vs Shapley on 46 discovery tumors."""
    t0 = time.time()
    samples = load_46_tumors()
    keys = sorted(samples.keys())
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples.values())))
    g2i = {g: i for i, g in enumerate(common_g)}
    mat6_46 = np.zeros((len(keys), 6, len(common_g)), dtype=np.float64)
    for ti, k in enumerate(keys):
        gi_s, mat, _ = samples[k]
        mat6_46[ti] = mat[:6, gi_s.get_indexer(common_g)]

    bulk_all = mat6_46.sum(axis=1)
    entries = []
    for _, row in s6_strict.iterrows():
        sid = row["sig_id"]
        par = str(row["named_parent"])
        if par not in L6_IDX:
            continue
        raw_g = sig2g.get(sid, sig2g.get(sid.replace("PublishedBench::", "Paper1Ref::"), []))
        ix = np.array(sorted(set(g2i[g] for g in raw_g if g in g2i)), dtype=np.int64)
        if len(ix) < 2:
            continue
        entries.append(
            (
                sid,
                par,
                L6_IDX[par],
                str(row["EchoAudit_Grade"]),
                bool(row["cross_lineage_dominated_in_46t"]),
                ix,
            )
        )

    shap_arr = np.full((len(entries), len(keys), 6), np.nan)
    umi_arr = np.full((len(entries), len(keys), 6), np.nan)
    for ti in range(len(keys)):
        c_mat = mat6_46[ti]
        b_vec = bulk_all[ti]
        order = np.argsort(b_vec, kind="mergesort")
        b_sorted = b_vec[order]
        inv_rank = np.empty_like(order)
        inv_rank[order] = np.arange(len(b_vec))
        G = len(b_vec)
        for si, (sid, par, pk, grd, orig_dom, ix) in enumerate(entries):
            m_sub = c_mat[:, ix]
            u_by_c = m_sub.sum(axis=1)
            u_tot = u_by_c.sum()
            if u_tot <= 0:
                continue
            umi_arr[si, ti] = u_by_c / u_tot
            rm = np.ones(G, dtype=bool)
            rm[inv_rank[ix]] = False
            bg = b_sorted[rm]
            vals = _MASKS6 @ m_sub
            scores = (
                len(ix) + 1 + np.searchsorted(bg, vals, "left") + np.searchsorted(bg, vals, "right")
            ).mean(axis=1) / (2.0 * G)
            parts = np.empty(_N6, dtype=float)
            for i in range(_N6):
                ix6 = _SHAP_IX6[i]
                parts[i] = np.dot(_SHAP_W6[i], scores[ix6 | (1 << i)] - scores[ix6])
            s_sum = parts.sum()
            if s_sum > 0:
                shap_arr[si, ti] = parts / s_sum

    rows = []
    for si, (sid, par, pk, grd, orig_dom, ix) in enumerate(entries):
        med_sh = np.nanmedian(shap_arr[si], axis=0)
        med_um = np.nanmedian(umi_arr[si], axis=0)
        rows.append(
            dict(
                sig_id=sid,
                parent=par,
                grade=grd,
                orig_7comp_shap_fail=orig_dom,
                same6_mol_share=float(med_um[pk]),
                same6_umi_gt50=bool(med_um[pk] > 0.50),
                same6_umi_fail=bool(int(np.argmax(med_um)) != pk),
                same6_shap_pct=round(100.0 * float(med_sh[pk]), 2),
                same6_shap_fail=bool(int(np.argmax(med_sh)) != pk),
            )
        )
    df = pd.DataFrame(rows)
    print(
        f"\nDiscovery 46 Tumors Same-Universe (6-Compartment, G={len(common_g)}) Reconciliation ({time.time() - t0:.1f}s)"
    )
    print(
        f"  n={len(df)} | orig 7-comp Shapley fail={df.orig_7comp_shap_fail.sum()} ({100 * df.orig_7comp_shap_fail.mean():.1f}%) | "
        f"same6 Shapley fail={df.same6_shap_fail.sum()} ({100 * df.same6_shap_fail.mean():.1f}%) | "
        f"same6 UMI fail={df.same6_umi_fail.sum()} ({100 * df.same6_umi_fail.mean():.1f}%)"
    )
    ov = df[df["same6_umi_gt50"]]
    print(
        f"  same6 S_mol > 50% -> same6 Shapley Rank-1: {(~ov.same6_shap_fail).sum()}/{len(ov)} ({100 * (~ov.same6_shap_fail).mean():.1f}%)"
    )
    print(
        f"  same6 S_mol > 50% -> orig 7-comp Shapley Rank-1: {(~ov.orig_7comp_shap_fail).sum()}/{len(ov)} ({100 * (~ov.orig_7comp_shap_fail).mean():.1f}%)"
    )
    print(
        pd.crosstab(
            df["same6_shap_fail"],
            df["same6_umi_fail"],
            rownames=["same6_Shap_Fail"],
            colnames=["same6_UMI_Fail"],
        ).to_string()
    )
    return df


def main():
    npz = np.load(ROOT / "temp" / "data" / "scrna_unseen" / "unseen54_cache.npz", allow_pickle=True)
    u_genes = [str(g) for g in npz["genes"]]
    keys6 = [tuple(str(k).split("|", 1)) for k in npz["keys6"]]
    mat6 = npz["mat6"].astype(np.float64)
    g2i_u = {g: i for i, g in enumerate(u_genes)}

    # Catalog 460 strict signatures
    s6 = pd.read_table(
        T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    )
    st6 = s6[s6["strict_cell_type"]].copy()
    cat_df = pd.read_table(ROOT / "results" / "expanded_atlas" / "master_catalog_expanded.tsv")
    sig2g_cat = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )

    df_cat_coh, df_cat_uniq = eval_unseen54_shapley(
        mat6, keys6, g2i_u, st6, sig2g_cat, "Catalog_460"
    )
    df_cat_coh.to_csv(
        OUT / "v7_m02_unseen54_catalog_true_shapley_per_cohort.tsv", sep="\t", index=False
    )
    df_cat_uniq.to_csv(
        OUT / "v7_m02_unseen54_catalog_true_shapley_unique.tsv", sep="\t", index=False
    )

    # Held-out 13-study 124 strict signatures
    s12b = pd.read_table(T / "Supplementary_Table_S12b_HeldOut_140Sigs_Frozen_GradeCard.tsv")
    st12 = s12b[s12b["strict_cell_type"]].copy()
    hl_g = pd.read_table(T / "Supplementary_Table_S12i_HeldOut_140Sigs_Verbatim_Genes.tsv")
    sig2g_hl = hl_g.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()

    df_hl_coh, df_hl_uniq = eval_unseen54_shapley(
        mat6, keys6, g2i_u, st12, sig2g_hl, "HeldOut_13Papers"
    )
    df_hl_coh.to_csv(
        OUT / "v7_m02_unseen54_heldout_true_shapley_per_cohort.tsv", sep="\t", index=False
    )
    df_hl_uniq.to_csv(
        OUT / "v7_m02_unseen54_heldout_true_shapley_unique.tsv", sep="\t", index=False
    )

    # Same-universe discovery 46 tumors reconciliation
    df_d46 = reconcile_discovery_46_same_universe(st6, sig2g_cat)
    df_d46.to_csv(OUT / "v7_m02_discovery46_same6_reconciliation.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
