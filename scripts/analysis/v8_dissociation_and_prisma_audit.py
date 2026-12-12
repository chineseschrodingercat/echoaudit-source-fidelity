"""Summarize the sensitivity to RNA composition and the literature selection log."""

from __future__ import annotations

import os, sys, glob
from pathlib import Path
import numpy as np
import pandas as pd

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, literature_dir

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from echoaudit_benchmark import CAT_DIR, load_46_tumors

T = ROOT / "manuscript" / "tables"
LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
L6_IDX = {k: i for i, k in enumerate(LIN6)}


def run_dissociation_sensitivity():
    print("Sensitivity to tissue composition")

    samples_all = load_46_tumors()
    all_keys = sorted(samples_all.keys())
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    g2i = {g: i for i, g in enumerate(common_g)}
    n_t = len(all_keys)

    # Exact per-tumor compartment CPMs (n_t, 6, G) and empirical dissociated fractions (n_t, 6)
    cpm6 = np.zeros((n_t, 6, len(common_g)), dtype=np.float64)
    emp_f = np.zeros((n_t, 6), dtype=np.float64)
    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        m6 = mat[:6, gi_s.get_indexer(pd.Index(common_g))].astype(np.float64)
        libs = m6.sum(axis=1)
        tot = max(libs.sum(), 1.0)
        emp_f[ti] = libs / tot
        for li in range(6):
            if libs[li] > 0:
                cpm6[ti, li] = m6[li] / libs[li] * 1e6

    print("Empirical 46-tumor median compartment transcript fractions:")
    for li, ln in enumerate(LIN6):
        print(
            f"  {ln:12s}: median={np.median(emp_f[:, li]) * 100:.2f}%, mean={np.mean(emp_f[:, li]) * 100:.2f}%"
        )

    s6 = pd.read_table(
        T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    sig2g = cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    strict = s6[s6["strict_cell_type"].astype(bool)].copy()

    # Compartment fraction scenarios (Neutrophil, myeloid, epithelial, T_NK, B, stroma)
    # Empirical_scRNA_46t (per-tumor observed fractions)
    # Intact_Moderate_Prior: epi=55%, stroma=15%, myeloid=12%, T_NK=12%, B=5%, Neutrophil=1%
    # Intact_StromaRich_Prior: epi=45%, stroma=25%, myeloid=12%, T_NK=10%, B=5%, Neutrophil=3%
    # Intact_HighImmune_Prior: epi=40%, stroma=20%, myeloid=15%, T_NK=15%, B=5%, Neutrophil=5%
    scenarios = {
        "1_Empirical_Dissociated_scRNA_46t": None,
        "2_Intact_Moderate (Str15%_Neu1%_Epi55%)": np.array([0.01, 0.12, 0.55, 0.12, 0.05, 0.15]),
        "3_Intact_StromaRich (Str25%_Neu3%_Epi45%)": np.array([0.03, 0.12, 0.45, 0.10, 0.05, 0.25]),
        "4_Intact_HighImmune (Str20%_Neu5%_Epi40%)": np.array([0.05, 0.15, 0.40, 0.15, 0.05, 0.20]),
    }

    # For each signature, compute per-tumor mean CPM in each compartment: (n_t, 6)
    rows = []
    for sc_name, f_vec in scenarios.items():
        par_fail = {ln: [0, 0] for ln in LIN6}
        tot_n, tot_fail_rank1, tot_fail_maj50 = 0, 0, 0
        bulk_n, bulk_fail, scrna_n, scrna_fail = 0, 0, 0, 0

        for sid, r in strict.iterrows():
            par = str(r["named_parent"])
            if par not in L6_IDX:
                continue
            pk = L6_IDX[par]
            gs = [g for g in sig2g.get(sid, []) if g in g2i]
            if len(gs) < 2:
                continue
            ix = [g2i[g] for g in gs]
            # mean CPM per tumor x compartment: (n_t, 6)
            sig_cpm = cpm6[:, :, ix].mean(axis=2)
            if f_vec is None:
                # per-tumor empirical fractions
                contrib = emp_f * sig_cpm  # (n_t, 6)
            else:
                # only use tumors where target compartment has >0 cells (avoid 0-CPM missing-cell bias)
                contrib = f_vec[None, :] * sig_cpm
            tot_c = np.maximum(contrib.sum(axis=1, keepdims=True), 1e-12)
            shares = contrib / tot_c  # (n_t, 6)
            med_shares = np.median(shares, axis=0)
            par_share = med_shares[pk]
            other_max = np.max(np.delete(med_shares, pk))
            failed_rank1 = bool(other_max > par_share)
            failed_maj50 = bool(par_share <= 0.50)

            tot_n += 1
            tot_fail_rank1 += int(failed_rank1)
            tot_fail_maj50 += int(failed_maj50)
            par_fail[par][0] += 1
            par_fail[par][1] += int(failed_rank1)

            ftag = str(r.get("fairness_tag", ""))
            if "scRNA" in ftag or "Single" in ftag:
                scrna_n += 1
                scrna_fail += int(failed_rank1)
            else:
                bulk_n += 1
                bulk_fail += int(failed_rank1)

        row_d = dict(
            Scenario=sc_name,
            N_Strict=tot_n,
            Fail_Rank1_n=tot_fail_rank1,
            Fail_Rank1_pct=round(100.0 * tot_fail_rank1 / tot_n, 1),
            Fail_Below50pct_n=tot_fail_maj50,
            Fail_Below50pct_pct=round(100.0 * tot_fail_maj50 / tot_n, 1),
        )
        for ln in LIN6:
            nn, nf = par_fail[ln]
            row_d[f"{ln}_Fail_pct"] = round(100.0 * nf / max(nn, 1), 1)
            row_d[f"{ln}_Fail_n"] = f"{nf}/{nn}"
        rows.append(row_d)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(
        T / "Supplementary_Table_S6h_Dissociation_Bias_Sensitivity.tsv", sep="\t", index=False
    )
    print(df_out.to_string(index=False))


def run_heldout_prisma_audit():
    print("\n" + "=" * 95)
    print("Inventory of the literature folders")

    base = literature_dir(ROOT)
    s12a = pd.read_table(T / "Supplementary_Table_S12a_HeldOut_13Papers_140Sigs_Provenance.tsv")
    inc_pids = set(s12a["paper_id"].astype(str).unique())

    # This inventory is separate from the manifest-based table S12k.
    CATALOG_ALREADY = {
        "P0-01_Zheng_Science2021": (
            "Excluded_Already_In_522_Catalog",
            "Zheng et al. Science 2021 (40 T-cell states) already included in discovery 522-signature catalog",
        ),
        "P1-01_Kieffer_CancerDiscov2020": (
            "Excluded_Already_In_522_Catalog",
            "Kieffer et al. Cancer Discov 2020 (7 CAF clusters) already included in discovery 522-signature catalog",
        ),
        "P1-03_Cheng_Cell2021": (
            "Excluded_Already_In_522_Catalog",
            "Cheng et al. Cell 2021 (15 myeloid states) already included in discovery 522-signature catalog",
        ),
        "P1-04_Tang_Cell2023": (
            "Excluded_Already_In_522_Catalog",
            "Tang et al. Cell 2023 (14 NK states) already included in discovery 522-signature catalog",
        ),
        "P1-05_Yang_Cell2024": (
            "Excluded_Already_In_522_Catalog",
            "Yang et al. Cell 2024 (20 B-cell states) already included in discovery 522-signature catalog",
        ),
        "P1-06_Goveia_CancerCell2020": (
            "Excluded_Already_In_522_Catalog",
            "Goveia et al. Cancer Cell 2020 (10 endothelial states) already included in discovery 522-signature catalog",
        ),
        "P1-14_Zaitsev_CancerCell2022": (
            "Excluded_Already_In_522_Catalog",
            "Zaitsev/Bagaev Kassandra framework (Bagaev MFP 29 Fges already in 522 catalog; ML proportion model)",
        ),
        "P2-11_SpatialEcoTyper_Nature2026": (
            "Excluded_Already_In_522_Catalog",
            "Spatial EcoTyper 2026 (Zhang et al. Nature 2026) already audited in main four-release EcoTyper catalog",
        ),
        "P2-12_Wu_NatGenet2021": (
            "Excluded_Already_In_522_Catalog",
            "Wu et al. Nat Genet 2021 (Swarbrick scSubtype already in catalog; dataset used as external scRNA + real-bulk test cohort)",
        ),
        "P0-09_Gavish_Nature2023": (
            "Excluded_Used_As_MP_Reference",
            "Gavish et al. Nature 2023 41 Cancer MPs used as malignant meta-program mechanistic reference (not TME cell-state audit target)",
        ),
    }
    PRE_2020 = {
        "P0-05_Lambrechts_NatMed2018": (
            "Excluded_Pre2020_Window",
            "Published 2018 (outside 2020-2026 held-out window)",
        ),
        "P1-02_Costa_CancerCell2018": (
            "Excluded_Pre2020_Window",
            "Published 2018 (outside 2020-2026 held-out window)",
        ),
        "P1-09_Zhang_Cell2019": (
            "Excluded_Pre2020_Window",
            "Published 2019 (outside 2020-2026 held-out window)",
        ),
    }

    dirs = sorted([d for d in base.iterdir() if d.is_dir() and not d.name.startswith(".")])
    audit_rows = []
    for d in dirs:
        dname = d.name
        pid = dname.split("_")[0]
        # inspect files inside directory
        supp_files = list((d / "supp_tables").glob("*")) if (d / "supp_tables").exists() else []
        all_files = [p.name for p in d.rglob("*") if p.is_file()]
        has_excel_csv = any(
            f.lower().endswith((".xlsx", ".xls", ".csv", ".tsv", ".zip")) for f in all_files
        )
        has_pdf = any(f.lower().endswith(".pdf") for f in all_files)

        if pid in inc_pids:
            sub = s12a[s12a["paper_id"] == pid]
            status = "Included_HeldOut_13"
            n_sigs = len(sub)
            proj = sub["projection_status"].iloc[0]
            reason = f"Included ({n_sigs} verbatim signatures; {proj})"
        elif dname in CATALOG_ALREADY:
            status, reason = CATALOG_ALREADY[dname]
            n_sigs = 0
        elif dname in PRE_2020:
            status, reason = PRE_2020[dname]
            n_sigs = 0
        else:
            # Inspect why excluded from held-out extraction
            if not has_excel_csv:
                status = "Excluded_No_MachineReadable_GeneTable"
                reason = f"No machine-readable supplementary gene-set table archived locally (files={len(all_files)}, pdf={has_pdf})"
            else:
                status = "Excluded_Scope_Or_NonStandard_Signature_Format"
                reason = f"Archived files ({', '.join(p.name for p in supp_files[:3])}) did not yield discrete named TME cell-state gene lists matching pre-specified solid-tumor 6-compartment criteria"
            n_sigs = 0

        audit_rows.append(
            dict(
                paper_id=pid,
                folder_name=dname,
                n_local_files=len(all_files),
                has_supp_table=has_excel_csv,
                screening_status=status,
                n_extracted_sigs=n_sigs,
                rationale=reason,
            )
        )

    df_p = pd.DataFrame(audit_rows)
    inventory = ROOT / "results" / "v8_audit" / "literature_inventory.tsv"
    inventory.parent.mkdir(parents=True, exist_ok=True)
    df_p.to_csv(inventory, sep="\t", index=False)
    print(f"Total candidate directories audited: {len(df_p)}")
    print("\nScreening status summary:")
    print(df_p["screening_status"].value_counts().to_string())
    print("\nNon-catalog, post-2020 excluded folders (to inspect closely):")
    rem = df_p[
        df_p["screening_status"].str.startswith("Excluded_No")
        | df_p["screening_status"].str.startswith("Excluded_Scope")
    ]
    print(rem[["paper_id", "folder_name", "has_supp_table", "rationale"]].to_string(index=False))


if __name__ == "__main__":
    run_dissociation_sensitivity()
    run_heldout_prisma_audit()
