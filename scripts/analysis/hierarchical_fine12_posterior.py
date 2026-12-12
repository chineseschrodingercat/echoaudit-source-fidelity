"""Estimate sibling weights on two organs and evaluate them on the third.

Run unseen54_zeroshot_and_realbulk.py first to create the target mapping."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig
from unseen54_zeroshot_and_realbulk import (
    FINE12,
    F12_IDX,
    FINE_TO_BROAD,
    load_bladder_fine12,
    safe_spearman,
)


def main():
    t0 = time.time()
    SC_DIR = ROOT / "temp" / "data" / "scrna_unseen"
    npz = np.load(SC_DIR / "unseen54_cache.npz", allow_pickle=True)
    u_genes = [str(g) for g in npz["genes"]]
    keys12 = [tuple(str(k).split("|", 1)) for k in npz["keys12"]]
    mat12 = npz["mat12"].astype(np.float64)
    g2i = {g: i for i, g in enumerate(u_genes)}

    samples_46 = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )
    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_46.values()))
        | set(u_genes)
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)

    _, post_full, _ = build_training_posterior_table(
        samples_46, expr_dm, dm_train_ids, gene_cis_rho_train
    )
    _, post_no_nsclc, _ = build_training_posterior_table(
        {k: v for k, v in samples_46.items() if k[0] != "NSCLC"},
        expr_dm,
        dm_train_ids,
        gene_cis_rho_train,
    )
    _, post_no_bl, _ = build_training_posterior_table(
        {k: v for k, v in samples_46.items() if k[0] != "Bladder"},
        expr_dm,
        dm_train_ids,
        gene_cis_rho_train,
    )

    bl_f12 = load_bladder_fine12(u_genes)
    f12_cohorts = {"Breast": [], "LUAD_Ext": [], "Bladder": []}
    for i, (coh, pat) in enumerate(keys12):
        f12_cohorts[coh].append(mat12[i])
    for (_, pat), m12_b in sorted(bl_f12.items()):
        f12_cohorts["Bladder"].append(m12_b)
    for c in f12_cohorts:
        f12_cohorts[c] = np.stack(f12_cohorts[c], axis=0)

    df12_prev = pd.read_table(
        ROOT / "temp" / "results" / "c3b_multicancer_fine12_sibling_audit.tsv"
    )
    fine_sigs = df12_prev[["sig_id", "fine_type", "broad_parent", "grade"]].drop_duplicates(
        "sig_id"
    )

    def build_sib_conditional(train_cohs):
        mats = np.concatenate([f12_cohorts[c] for c in train_cohs], axis=0)
        libs = mats.sum(axis=2)
        tot = np.maximum(libs.sum(axis=1, keepdims=True), 1.0)
        f12 = (libs / tot).mean(axis=0)
        cpm12 = np.zeros((12, len(u_genes)), dtype=np.float64)
        for k in range(12):
            ok = libs[:, k] > 100.0
            if ok.any():
                cpm12[k] = (mats[ok, k, :] / libs[ok, k : k + 1] * 1e6).mean(axis=0)
        eps = 0.5
        w_sib = {}
        for k, fn in enumerate(FINE12):
            bpar = FINE_TO_BROAD[fn]
            members = [F12_IDX[fn2] for fn2 in FINE12 if FINE_TO_BROAD[fn2] == bpar]
            denom = sum(f12[m] * (cpm12[m] + eps) for m in members)
            w_sib[fn] = np.clip((f12[k] * (cpm12[k] + eps)) / np.maximum(denom, 1e-12), 0.0, 1.0)
        return w_sib

    rows = []
    for test_coh in ["Breast", "LUAD_Ext", "Bladder"]:
        train_cohs = [c for c in ["Breast", "LUAD_Ext", "Bladder"] if c != test_coh]
        w_sib_map = build_sib_conditional(train_cohs)
        c6_post = (
            post_no_nsclc["q90Env"]
            if test_coh == "LUAD_Ext"
            else (post_no_bl["q90Env"] if test_coh == "Bladder" else post_full["q90Env"])
        )
        tm = f12_cohorts[test_coh]
        t_libs = tm.sum(axis=2)
        t_fracs = t_libs / np.maximum(t_libs.sum(axis=1, keepdims=True), 1.0)
        t_bulk = tm.sum(axis=1)
        t_bulk_log = np.log2(
            t_bulk / np.maximum(t_bulk.sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0
        ).T
        t_cpm12 = np.zeros((12, len(u_genes)), dtype=np.float64)
        for k in range(12):
            ok = t_libs[:, k] > 100.0
            if ok.any():
                t_cpm12[k] = (tm[ok, k, :] / t_libs[ok, k : k + 1] * 1e6).mean(axis=0)
        t_umi12 = tm.sum(axis=0)

        for _, frow in fine_sigs.iterrows():
            sid, ft, bpar, grd = (
                frow["sig_id"],
                frow["fine_type"],
                frow["broad_parent"],
                frow["grade"],
            )
            fk = F12_IDX[ft]
            valid_t = t_libs[:, fk] > 100.0
            if valid_t.sum() < 6:
                continue
            raw_g = sig_genes_raw.get(
                sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
            )
            av_g = [g for g in raw_g if g in g2i]
            if len(av_g) < 2:
                continue
            ix = [g2i[g] for g in av_g]
            sib_ks = [F12_IDX[fn2] for fn2 in FINE12 if FINE_TO_BROAD[fn2] == bpar and fn2 != ft]

            def eval_w(w):
                w = w / max(w.sum(), 1e-12)
                u_k = (t_umi12[:, ix] * w[None, :]).sum(axis=1)
                tot_u = max(u_k.sum(), 1e-12)
                fs = float(u_k[fk] / tot_u)
                tk = int(np.argmax(u_k))
                fk1 = float(tk == fk)
                bk1 = float(FINE_TO_BROAD[FINE12[tk]] == bpar)
                sh = float(bk1 == 1.0 and fk1 == 0.0)
                ft_c = float((w * t_cpm12[fk, ix]).sum())
                sb_c = float(max((w * t_cpm12[sk, ix]).sum() for sk in sib_ks))
                rs = (ft_c + 0.5) / (sb_c + 0.5)
                rf = safe_spearman(
                    weighted_zscore_sig(t_bulk_log[:, valid_t], ix, w), t_fracs[valid_t, fk]
                )
                return fs, fk1, bk1, sh, rs, rf

            w_raw = np.ones(len(ix))
            p_b = np.nan_to_num(np.array([float(c6_post[bpar].get(g, 0.0)) for g in av_g]), nan=0.0)
            p_s = w_sib_map[ft][ix]
            w_c6 = np.power(p_b, 3.0)
            w_h = np.power(p_b * p_s, 3.0)
            if w_c6.sum() <= 1e-12:
                w_c6 = w_raw
            if w_h.sum() <= 1e-12:
                w_h = w_c6

            r0 = eval_w(w_raw)
            r6 = eval_w(w_c6)
            rh = eval_w(w_h)
            rows.append(
                dict(
                    organ=test_coh,
                    sig_id=sid,
                    fine_type=ft,
                    broad_parent=bpar,
                    grade=grd,
                    fs0=r0[0],
                    fk0=r0[1],
                    bk0=r0[2],
                    sh0=r0[3],
                    rs0=r0[4],
                    rf0=r0[5],
                    fs6=r6[0],
                    fk6=r6[1],
                    bk6=r6[2],
                    sh6=r6[3],
                    rs6=r6[4],
                    rf6=r6[5],
                    fsh=rh[0],
                    fkh=rh[1],
                    bkh=rh[2],
                    shh=rh[3],
                    rsh=rh[4],
                    rfh=rh[5],
                )
            )

    df = pd.DataFrame(rows)
    df.to_csv(
        ROOT / "temp" / "results" / "c3b_hierarchical_fine12_audit.tsv", sep="\t", index=False
    )

    for lbl, sub in [
        ("ALL 357 Fine-12 sigs (1041 organ-sig tests)", df),
        (
            "Grade A+B broad-passing (409 organ-sig tests)",
            df[df["grade"].isin(["Grade_A", "Grade_B"])],
        ),
    ]:
        print(f"\n{lbl}")
        for m, sfx in [
            ("Raw", "0"),
            ("Coarse-6 EchoAudit-Prob", "6"),
            ("Hier-Fine12 Prob (P_broad * P_sib)", "h"),
        ]:
            pb = sub[sub[f"bk{sfx}"] == 1.0]
            print(
                f"  {m:35s}: FineShare={100 * sub[f'fs{sfx}'].median():4.1f}% | "
                f"FineRk1={100 * sub[f'fk{sfx}'].mean():4.1f}% | BroadRk1={100 * sub[f'bk{sfx}'].mean():4.1f}% | "
                f"SibHijack|Broad={100 * pb[f'sh{sfx}'].mean():4.1f}% ({int(pb[f'sh{sfx}'].sum())}/{len(pb)}) | "
                f"R_sib={sub[f'rs{sfx}'].median():4.2f}x | FineFrac rho={sub[f'rf{sfx}'].median():.3f}"
            )

    print("\nChanges by fine cell type")
    for ft, s in df.groupby("fine_type"):
        print(
            f"  {ft:12s} (n={len(s):3d}): FineRk1 {100 * s.fk0.mean():4.1f}% -> C6 {100 * s.fk6.mean():4.1f}% -> H12 {100 * s.fkh.mean():4.1f}% | "
            f"BroadRk1 C6 {100 * s.bk6.mean():4.1f}% -> H12 {100 * s.bkh.mean():4.1f}% | "
            f"R_sib {s.rs0.median():4.2f}x -> C6 {s.rs6.median():4.2f}x -> H12 {s.rsh.median():6.2f}x | "
            f"FineShare {100 * s.fs0.median():4.1f}% -> C6 {100 * s.fs6.median():4.1f}% -> H12 {100 * s.fsh.median():4.1f}%"
        )

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
