"""Coarsen Xenium sections after excluding the marker genes used for gating."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from probabilistic_source_weighting import build_training_posterior_table
from xenium5k_4cancers_spatial import SLIDES, XEN_DIR, COMP6, load_xenium_slide
from v7_m06_xenium_same_slide_resolution import aggregate_cells_to_grid

T = ROOT / "manuscript" / "tables"
OUT = ROOT / "results" / "v8_audit"
OUT.mkdir(parents=True, exist_ok=True)

# Original 103 gating markers (for exact comparison) + expanded epithelial markers for breast check
GATING_PANELS_ORIG = {
    "epithelial": [
        "EPCAM",
        "KRT8",
        "KRT18",
        "KRT19",
        "KRT7",
        "CDH1",
        "TACSTD2",
        "MUC1",
        "KLK3",
        "FOXA1",
        "PAX8",
        "NKX2-1",
        "GATA3",
    ],
    "stroma": [
        "COL1A1",
        "COL1A2",
        "COL3A1",
        "DCN",
        "LUM",
        "FAP",
        "POSTN",
        "PDGFRA",
        "PDGFRB",
        "ACTA2",
        "THY1",
        "PECAM1",
        "VWF",
        "CLDN5",
        "CDH5",
        "KDR",
        "ENG",
        "ERG",
        "ACKR1",
        "PROX1",
    ],
    "myeloid": [
        "CD68",
        "C1QA",
        "C1QB",
        "C1QC",
        "CD14",
        "CD163",
        "CSF1R",
        "LYZ",
        "AIF1",
        "MRC1",
        "MARCO",
        "APOE",
        "CD1C",
        "FCER1A",
        "CLEC9A",
        "LAMP3",
        "CLEC10A",
        "CCR7",
        "LILRA4",
        "IRF8",
        "CPA3",
        "KIT",
        "MS4A2",
        "TPSAB1",
        "TPSB2",
        "GATA2",
        "HPGDS",
    ],
    "T_NK": [
        "CD3D",
        "CD3E",
        "CD3G",
        "CD2",
        "TRAC",
        "CD8A",
        "CD8B",
        "CD4",
        "IL7R",
        "FOXP3",
        "NKG7",
        "GNLY",
        "KLRD1",
        "KLRF1",
        "NCAM1",
        "KLRB1",
        "PRF1",
        "GZMB",
    ],
    "B": [
        "MS4A1",
        "CD79A",
        "CD79B",
        "CD19",
        "BANK1",
        "PAX5",
        "BLK",
        "MZB1",
        "JCHAIN",
        "SDC1",
        "TNFRSF17",
        "DERL3",
        "XBP1",
        "SLAMF7",
        "IGKC",
        "IGHG1",
    ],
    "Neutrophil": [
        "FCGR3B",
        "CSF3R",
        "CXCR2",
        "CEACAM8",
        "S100A8",
        "S100A9",
        "G0S2",
        "PROK2",
        "FPR1",
    ],
}

# Compact, strictly orthogonal core gating panel (6-8 markers/lineage; maximizes non-gating gene retention!)
GATING_PANELS_COMPACT = {
    "epithelial": [
        "EPCAM",
        "KRT8",
        "KRT18",
        "KRT19",
        "KRT7",
        "CDH1",
        "ERBB2",
        "ESR1",
        "KRT5",
        "KRT14",
        "CLDN4",
        "KLK3",
        "PAX8",
        "NKX2-1",
    ],
    "stroma": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "PECAM1", "VWF", "CLDN5", "CDH5"],
    "myeloid": ["CD68", "C1QA", "C1QB", "C1QC", "CSF1R", "CD163", "LYZ", "AIF1", "TPSAB1", "CPA3"],
    "T_NK": ["CD3D", "CD3E", "CD3G", "TRAC", "CD8A", "CD8B", "NKG7", "GNLY"],
    "B": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "SDC1", "IGKC", "IGHG1"],
    "Neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "CEACAM8", "S100A8", "S100A9"],
}


def classify_cells_from_panel(genes, mat_csr, panel_dict, min_genes=2, dom_ratio=3.0):
    gi = {g: i for i, g in enumerate(genes)}
    nc = mat_csr.shape[1]
    u_cols, g_cols = [], []
    for comp in COMP6:
        idx = [gi[g] for g in panel_dict[comp] if g in gi]
        if not idx:
            u_cols.append(np.zeros(nc, dtype=np.float64))
            g_cols.append(np.zeros(nc, dtype=np.int32))
        else:
            sub = mat_csr[idx, :]
            u_cols.append(np.asarray(sub.sum(axis=0)).ravel().astype(np.float64))
            g_cols.append(np.asarray((sub > 0).sum(axis=0)).ravel().astype(np.int32))
    u_broad = np.column_stack(u_cols)
    g_broad = np.column_stack(g_cols)
    part = np.partition(u_broad, -2, axis=1)
    top_u = part[:, -1]
    sec_u = part[:, -2]
    top_i = np.argmax(u_broad, axis=1)
    top_g = g_broad[np.arange(nc), top_i]
    is_singlet = (top_g >= min_genes) & (top_u >= dom_ratio * np.maximum(sec_u, 0.5))
    return np.where(is_singlet, top_i, -1)


def short_grade(x: str) -> str:
    s = str(x)
    if s.startswith("GRADE_A"):
        return "Grade_A"
    if s.startswith("GRADE_B"):
        return "Grade_B"
    if "CANCER_AUTONOMOUS" in s:
        return "Grade_C_Canc"
    if s.startswith("GRADE_C"):
        return "Grade_C_Cross"
    if s.startswith("GRADE_D"):
        return "Grade_D"
    return "EXEMPT"


def main():
    t0 = time.time()
    print("Xenium scores without gating genes")

    s6 = pd.read_table(
        T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    sig2g = cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    st_nonepi = s6[
        s6["strict_cell_type"].astype(bool) & (s6["named_parent"] != "epithelial")
    ].copy()
    st_nonepi["grade_s"] = st_nonepi["EchoAudit_Grade"].map(short_grade)

    samples_all = load_46_tumors()
    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values()))
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)
    refs = {}
    for tag, excl in [("Unseen", None), ("NSCLC", "NSCLC")]:
        tr = {k: v for k, v in samples_all.items() if (excl is None or k[0] != excl)}
        ref_df, post, _ = build_training_posterior_table(
            tr, expr_dm, dm_train_ids, gene_cis_rho_train
        )
        refs[tag] = post["q90Env"]

    gating_orig_set = set().union(*GATING_PANELS_ORIG.values())
    gating_comp_set = set().union(*GATING_PANELS_COMPACT.values())
    print(
        f"Original gating markers: {len(gating_orig_set)} | Compact breast-augmented gating markers: {len(gating_comp_set)}"
    )

    comp_idx = {c: i for i, c in enumerate(COMP6)}
    meta_rows = []
    sc_rows = []
    scale_rows = []

    for sname, h5_fn, pq_fn, hold_tag in SLIDES:
        ts = time.time()
        genes, mat_csr, cells_df = load_xenium_slide(XEN_DIR / h5_fn, XEN_DIR / pq_fn, min_tx=30)
        g2i = {g: i for i, g in enumerate(genes)}
        n_cells = mat_csr.shape[1]

        # Diagnose Breast epithelial markers present in 5K panel
        if "Breast" in sname:
            b_check = [
                "EPCAM",
                "KRT8",
                "KRT18",
                "KRT19",
                "KRT7",
                "CDH1",
                "GATA3",
                "ESR1",
                "ERBB2",
                "KRT5",
                "KRT14",
                "CLDN4",
                "FOXA1",
                "MUC1",
                "TACSTD2",
            ]
            b_pres = [g for g in b_check if g in g2i]
            b_nz = {g: round(100.0 * float((mat_csr[g2i[g], :] > 0).mean()), 1) for g in b_pres}
            print(f"  [Breast epithelial marker detection % cells]: {b_nz}")

        # Run TWO clean classification schemes:
        #   (A) Orig103_3x (identical to v7) — evaluated with strict 0% overlap (excl all 103 gating genes)
        #   (B) Compact56_2x (compact markers incl. ERBB2/ESR1/KRT5/KRT14/CLDN4, >=2x dominance ratio)
        #       — evaluated with strict 0% overlap (excl all 56 gating genes)
        configs = [
            ("Orig103_3x_ZeroOverlap", GATING_PANELS_ORIG, gating_orig_set, 3.0),
            ("Compact56_2x_ZeroOverlap", GATING_PANELS_COMPACT, gating_comp_set, 2.0),
        ]

        post_map = refs[hold_tag]

        for cfg_name, pdict, excl_set, dratio in configs:
            broad_sc = classify_cells_from_panel(
                genes, mat_csr, pdict, min_genes=2, dom_ratio=dratio
            )
            n_cls = int((broad_sc >= 0).sum())
            pct_cls = 100.0 * n_cls / n_cells
            cc = {COMP6[k]: int((broad_sc == k).sum()) for k in range(6)}
            meta_rows.append(
                dict(
                    config=cfg_name,
                    slide=sname,
                    n_cells=n_cells,
                    n_classified=n_cls,
                    pct_classified=round(pct_cls, 1),
                    **cc,
                )
            )
            print(
                f"  [{sname} | {cfg_name}] classified={n_cls:,}/{n_cells:,} ({pct_cls:.1f}%) | epi={cc['epithelial']:,} str={cc['stroma']:,} mye={cc['myeloid']:,} tnk={cc['T_NK']:,} b={cc['B']:,} neu={cc['Neutrophil']:,}",
                flush=True,
            )

            # Evaluate SingleCell -> 16 -> 32 -> 56 um with strict 0% gating-marker overlap
            for scale_label, bin_um in [
                ("SingleCell", 0.0),
                ("16um", 16.0),
                ("32um", 32.0),
                ("56um", 56.0),
            ]:
                if bin_um == 0.0:
                    unit_mat = mat_csr
                    broad_u = broad_sc
                else:
                    unit_mat, _, _ = aggregate_cells_to_grid(mat_csr, cells_df, bin_um)
                    broad_u = classify_cells_from_panel(
                        genes, unit_mat, pdict, min_genes=2, dom_ratio=dratio
                    )

                comp_umi = np.zeros((7, len(genes)), dtype=np.float64)
                for k in range(6):
                    ci = np.flatnonzero(broad_u == k)
                    if len(ci):
                        comp_umi[k] = np.asarray(unit_mat[:, ci].sum(axis=1)).ravel()
                ci_u = np.flatnonzero(broad_u == -1)
                if len(ci_u):
                    comp_umi[6] = np.asarray(unit_mat[:, ci_u].sum(axis=1)).ravel()

                libs6 = comp_umi[:6].sum(axis=1)
                cpm6 = np.divide(comp_umi[:6], np.maximum(libs6[:, None], 1.0)) * 1e6

                for sid, row in st_nonepi.iterrows():
                    par = str(row["named_parent"])
                    pk = comp_idx[par]
                    grd = row["grade_s"]
                    gs = sig2g.get(sid, [])
                    # strict 0% OVERLAP: exclude EVERY gating marker
                    gs_nc = [g for g in gs if (g in g2i) and (g not in excl_set)]
                    if len(gs_nc) < 2:
                        continue
                    ix = [g2i[g] for g in gs_nc]
                    u_c = comp_umi[:, ix].sum(axis=1)
                    P = float(u_c[pk])
                    O = float(u_c[:6].sum() - P)
                    U = float(u_c[6])
                    tot = P + O + U
                    if (P + O) <= 0 or tot <= 0:
                        continue
                    cond = 100.0 * P / (P + O)
                    lo = 100.0 * P / tot
                    hi = 100.0 * (P + U) / tot

                    scale_rows.append(
                        dict(
                            config=cfg_name,
                            slide=sname,
                            scale=scale_label,
                            sig_id=sid,
                            parent=par,
                            grade=grd,
                            n_genes_noncirc=len(gs_nc),
                            Cond_pct=cond,
                            Lo_pct=lo,
                            Hi_pct=hi,
                        )
                    )

                    if scale_label == "SingleCell":
                        par_cpm = float(cpm6[pk, ix].mean())
                        other_lib = float(libs6.sum() - libs6[pk])
                        other_cpm = float(O / max(other_lib, 1.0) * 1e6 / len(ix))
                        R_raw = (par_cpm + 0.05) / (other_cpm + 0.05)

                        # EchoAudit-Prob (gamma=2) on strict 0% OVERLAP genes
                        ws = post_map[par]
                        wv = np.power(
                            np.nan_to_num(
                                np.array([float(ws.get(g, 0.0)) for g in gs_nc]), nan=0.0
                            ),
                            2.0,
                        )
                        if wv.sum() > 1e-12:
                            wn = wv / wv.sum()
                            P_p = float((wn * comp_umi[pk, ix]).sum())
                            O_p = float(
                                (wn * (comp_umi[:6, ix].sum(axis=0) - comp_umi[pk, ix])).sum()
                            )
                            U_p = float((wn * comp_umi[6, ix]).sum())
                            cond_p = 100.0 * P_p / max(P_p + O_p, 1e-12)
                            lo_p = 100.0 * P_p / max(P_p + O_p + U_p, 1e-12)
                        else:
                            cond_p, lo_p = cond, lo

                        sc_rows.append(
                            dict(
                                config=cfg_name,
                                slide=sname,
                                sig_id=sid,
                                parent=par,
                                grade=grd,
                                n_genes_noncirc=len(gs_nc),
                                Cond_Raw=cond,
                                Lo_Raw=lo,
                                Hi_Raw=hi,
                                R_Raw=R_raw,
                                Cond_Prob2=cond_p,
                                Lo_Prob2=lo_p,
                            )
                        )
        print(f"  Finished {sname} in {time.time() - ts:.1f}s", flush=True)

    df_meta = pd.DataFrame(meta_rows)
    df_sc = pd.DataFrame(sc_rows)
    df_scale = pd.DataFrame(scale_rows)

    # Per-signature median across 4 slides, then median by grade
    sc_sig = (
        df_sc.groupby(["config", "sig_id", "parent", "grade"])[
            ["Cond_Raw", "Lo_Raw", "Hi_Raw", "R_Raw", "Cond_Prob2", "Lo_Prob2", "n_genes_noncirc"]
        ]
        .median()
        .reset_index()
    )
    sc_sum = (
        sc_sig.groupby(["config", "grade"])
        .agg(
            n_sigs=("sig_id", "count"),
            med_genes_nc=("n_genes_noncirc", "median"),
            Cond_Raw=("Cond_Raw", "median"),
            Lo_Raw=("Lo_Raw", "median"),
            Hi_Raw=("Hi_Raw", "median"),
            R_Raw=("R_Raw", "median"),
            Cond_Prob2=("Cond_Prob2", "median"),
            Lo_Prob2=("Lo_Prob2", "median"),
        )
        .reset_index()
    )

    scale_sig = (
        df_scale.groupby(["config", "scale", "sig_id", "grade"])[["Cond_pct", "Lo_pct", "Hi_pct"]]
        .median()
        .reset_index()
    )
    scale_sum = (
        scale_sig.groupby(["config", "scale", "grade"])
        .agg(
            n_sigs=("sig_id", "count"),
            Cond_pct=("Cond_pct", "median"),
            Lo_pct=("Lo_pct", "median"),
            Hi_pct=("Hi_pct", "median"),
        )
        .reset_index()
    )

    df_meta.to_csv(OUT / "xenium5k_noncirc_metadata.tsv", sep="\t", index=False)
    sc_sig.to_csv(
        T / "Supplementary_Table_S7i_Xenium5K_NonCircular_ZeroOverlap_Audit.tsv",
        sep="\t",
        index=False,
    )
    scale_sum.to_csv(
        T / "Supplementary_Table_S7j_Xenium5K_NonCircular_Resolution_Coarsening.tsv",
        sep="\t",
        index=False,
    )

    print("\nSingle-cell scores by grade")
    print(sc_sum.round(2).to_string(index=False))
    print("\nResolution changes within each section")
    print(
        scale_sum[scale_sum["grade"].isin(["Grade_A", "Grade_B", "Grade_D"])]
        .sort_values(["config", "grade", "scale"])
        .round(2)
        .to_string(index=False)
    )
    print(f"\nTotal elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
