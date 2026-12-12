"""Aggregate four Xenium sections at matched bin sizes and tabulate gate coverage."""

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


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from echoaudit_benchmark import CAT_DIR
from xenium5k_4cancers_spatial import (
    SLIDES,
    XEN_DIR,
    COMP6,
    DISJOINT_ANCHORS,
    load_xenium_slide,
    classify_xenium_cells,
)

OUT = ROOT / "results" / "v7_audit"
OUT.mkdir(parents=True, exist_ok=True)
T = ROOT / "manuscript" / "tables"


def aggregate_cells_to_grid(mat_csr, cells_df, bin_um: float):
    """Aggregate cell-by-gene counts into non-overlapping bin_um x bin_um square tiles
    anchored at (min(x_centroid), min(y_centroid)). Returns (G x N_bins csr, bin_ids per cell)."""
    x = cells_df["x_centroid"].to_numpy(dtype=np.float64)
    y = cells_df["y_centroid"].to_numpy(dtype=np.float64)
    bx = np.floor((x - x.min()) / bin_um).astype(np.int64)
    by = np.floor((y - y.min()) / bin_um).astype(np.int64)
    keys = bx * (by.max() + 2) + by
    uniq_k, inv = np.unique(keys, return_inverse=True)
    n_cells = len(x)
    n_bins = len(uniq_k)
    # Indicator matrix (n_cells x n_bins)
    M = csr_matrix(
        (np.ones(n_cells, dtype=np.float64), (np.arange(n_cells), inv)), shape=(n_cells, n_bins)
    )
    # mat_csr is (G x n_cells) -> (G x n_bins)
    bin_mat = (mat_csr @ M).tocsr()
    return bin_mat, inv, n_bins


def main():
    t0 = time.time()
    print("Within-section comparison of bin sizes")

    s6 = pd.read_table(
        T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    sig2g = cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    st_nonepi = s6[
        s6["strict_cell_type"].astype(bool) & (s6["named_parent"] != "epithelial")
    ].copy()

    def short_g(x):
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

    st_nonepi["grade_s"] = st_nonepi["EchoAudit_Grade"].map(short_g)
    comp_idx = {c: i for i, c in enumerate(COMP6)}

    scale_rows = []
    miss_rows = []
    meta_rows = []

    for sname, h5_fn, pq_fn, _ in SLIDES:
        ts = time.time()
        genes, mat_csr, cells_df = load_xenium_slide(XEN_DIR / h5_fn, XEN_DIR / pq_fn, min_tx=30)
        g2i = {g: i for i, g in enumerate(genes)}
        broad_sc, _ = classify_xenium_cells(genes, mat_csr)
        n_cells = mat_csr.shape[1]

        # Build signature index list once per slide
        sig_ix = []
        for sid, row in st_nonepi.iterrows():
            par = str(row["named_parent"])
            gs = sig2g.get(sid, sig2g.get(sid.replace("PublishedBench::", "Paper1Ref::"), []))
            ix = [g2i[g] for g in gs if g in g2i]
            if len(ix) >= 2:
                sig_ix.append((sid, par, comp_idx[par], row["grade_s"], ix))

        # Evaluate SingleCell, 16 um, 32 um, 56 um on the exact SAME slide
        for scale_label, bin_um in [
            ("SingleCell", 0.0),
            ("16um", 16.0),
            ("32um", 32.0),
            ("56um", 56.0),
        ]:
            if bin_um == 0.0:
                unit_mat = mat_csr
                broad_u = broad_sc
                n_units = n_cells
                med_cells_per_unit = 1.0
            else:
                unit_mat, inv, n_units = aggregate_cells_to_grid(mat_csr, cells_df, bin_um)
                broad_u, _ = classify_xenium_cells(genes, unit_mat)
                counts_per_bin = np.bincount(inv, minlength=n_units)
                med_cells_per_unit = float(np.median(counts_per_bin))

                # At 56 um, also check zero-disjoint-anchor false-negative rate against ground-truth single cells
                if bin_um == 56.0:
                    for lin_name, anc_genes in DISJOINT_ANCHORS.items():
                        pk = comp_idx[lin_name]
                        a_ix = [g2i[g] for g in anc_genes if g in g2i]
                        anc_umi_bin = (
                            np.asarray(unit_mat[a_ix, :].sum(axis=0)).ravel()
                            if a_ix
                            else np.zeros(n_units)
                        )
                        zero_anc = anc_umi_bin == 0
                        # Ground-truth classified single cells of lineage pk per bin
                        has_gt_cell = (
                            np.bincount(
                                inv, weights=(broad_sc == pk).astype(float), minlength=n_units
                            )
                            > 0
                        )
                        zero_both = zero_anc & (~has_gt_cell)
                        miss_in_zero_anc = (
                            float(has_gt_cell[zero_anc].mean()) if zero_anc.any() else np.nan
                        )
                        miss_rows.append(
                            dict(
                                slide=sname,
                                lineage=lin_name,
                                n_bins_56um=n_units,
                                n_zero_anchor_bins=int(zero_anc.sum()),
                                n_zero_anchor_AND_zero_gt_cell=int(zero_both.sum()),
                                n_zero_anchor_WITH_gt_cell=int((zero_anc & has_gt_cell).sum()),
                                pct_zero_anchor_bins_with_gt_cell=round(100.0 * miss_in_zero_anc, 2)
                                if np.isfinite(miss_in_zero_anc)
                                else np.nan,
                            )
                        )

            # Compartment total transcript matrix (7 x G: 6 compartments + unclassified)
            comp_umi = np.zeros((7, len(genes)), dtype=np.float64)
            for k in range(6):
                ci = np.flatnonzero(broad_u == k)
                if len(ci):
                    comp_umi[k] = np.asarray(unit_mat[:, ci].sum(axis=1)).ravel()
            ci_u = np.flatnonzero(broad_u == -1)
            if len(ci_u):
                comp_umi[6] = np.asarray(unit_mat[:, ci_u].sum(axis=1)).ravel()

            pct_classified_units = 100.0 * float((broad_u >= 0).mean())
            pct_classified_tx = 100.0 * float(comp_umi[:6].sum() / max(comp_umi.sum(), 1.0))
            meta_rows.append(
                dict(
                    slide=sname,
                    scale=scale_label,
                    bin_um=bin_um,
                    n_units=n_units,
                    med_cells_per_unit=med_cells_per_unit,
                    pct_units_classified=round(pct_classified_units, 1),
                    pct_transcripts_classified=round(pct_classified_tx, 1),
                )
            )

            for sid, par, pk, grd, ix in sig_ix:
                u_c = comp_umi[:, ix].sum(axis=1)  # (7,)
                P = u_c[pk]
                O = u_c[:6].sum() - P
                U = u_c[6]
                tot = P + O + U
                if (P + O) <= 0 or tot <= 0:
                    continue
                scale_rows.append(
                    dict(
                        slide=sname,
                        scale=scale_label,
                        sig_id=sid,
                        parent=par,
                        grade=grd,
                        Cond_pct=round(100.0 * P / (P + O), 2),
                        Lo_pct=round(100.0 * P / tot, 2),
                        Hi_pct=round(100.0 * (P + U) / tot, 2),
                    )
                )

        print(f"  Finished {sname} ({n_cells:,} cells) in {time.time() - ts:.1f}s", flush=True)

    df_sc = pd.DataFrame(scale_rows)
    df_meta = pd.DataFrame(meta_rows)
    df_miss = pd.DataFrame(miss_rows)

    df_sc.to_csv(OUT / "v7_m06_xenium_same_slide_resolution_per_sig.tsv", sep="\t", index=False)
    df_meta.to_csv(OUT / "v7_m06_xenium_same_slide_resolution_meta.tsv", sep="\t", index=False)
    df_miss.to_csv(OUT / "v7_m06_xenium_56um_zero_anchor_missrate.tsv", sep="\t", index=False)

    # Summary: first median across 4 slides per (scale, grade, sig_id), then median across sigs
    per_sig = (
        df_sc.groupby(["scale", "grade", "sig_id"])[["Cond_pct", "Lo_pct", "Hi_pct"]]
        .median()
        .reset_index()
    )
    summary = (
        per_sig.groupby(["scale", "grade"])[["Cond_pct", "Lo_pct", "Hi_pct"]].median().reset_index()
    )
    summary.to_csv(OUT / "v7_m06_xenium_same_slide_resolution_summary.tsv", sep="\t", index=False)

    print(f"\nM06 SAME-SLIDE RESOLUTION METADATA ({time.time() - t0:.1f}s)")
    print(df_meta.to_string(index=False))
    print("\nSummary by resolution")
    print(
        summary.pivot(index="grade", columns="scale", values="Cond_pct")[
            ["SingleCell", "16um", "32um", "56um"]
        ].to_string()
    )
    print("\nUnconditional Lower Bound [Lo_pct]:")
    print(
        summary.pivot(index="grade", columns="scale", values="Lo_pct")[
            ["SingleCell", "16um", "32um", "56um"]
        ].to_string()
    )
    print("\nUnconditional Upper Bound [Hi_pct]:")
    print(
        summary.pivot(index="grade", columns="scale", values="Hi_pct")[
            ["SingleCell", "16um", "32um", "56um"]
        ].to_string()
    )
    print("\nMisses in 56 µm bins without disjoint markers")
    print(
        df_miss.groupby("lineage")[
            [
                "n_zero_anchor_bins",
                "n_zero_anchor_WITH_gt_cell",
                "pct_zero_anchor_bins_with_gt_cell",
            ]
        ]
        .median()
        .to_string()
    )


if __name__ == "__main__":
    main()
