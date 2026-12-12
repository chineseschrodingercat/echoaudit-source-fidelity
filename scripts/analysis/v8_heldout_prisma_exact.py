"""Rebuild the study register in S12k from the local manifest and S12a."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, literature_dir

T = ROOT / "manuscript" / "tables"
CATALOG_OR_REF = {
    "P0-01": (
        "Excluded_Already_In_522_Catalog",
        "Zheng et al. Science 2021 (40 T-cell states) already included in 522-signature discovery catalog",
    ),
    "P0-09": (
        "Excluded_Used_As_MP_Reference",
        "Gavish et al. Nature 2023 41 Cancer MPs used as malignant meta-program mechanistic reference",
    ),
    "P1-01": (
        "Excluded_Already_In_522_Catalog",
        "Kieffer et al. Cancer Discov. 2020 (7 CAF clusters) already included in 522-signature discovery catalog",
    ),
    "P1-03": (
        "Excluded_Already_In_522_Catalog",
        "Cheng et al. Cell 2021 (15 myeloid states) already included in 522-signature discovery catalog",
    ),
    "P1-04": (
        "Excluded_Already_In_522_Catalog",
        "Tang et al. Cell 2023 (14 NK states) already included in 522-signature discovery catalog",
    ),
    "P1-05": (
        "Excluded_Already_In_522_Catalog",
        "Yang et al. Cell 2024 (20 B-cell states) already included in 522-signature discovery catalog",
    ),
    "P1-06": (
        "Excluded_Already_In_522_Catalog",
        "Goveia et al. Cancer Cell 2020 (10 endothelial states) already included in 522-signature discovery catalog",
    ),
    "P1-14": (
        "Excluded_Already_In_522_Catalog",
        "Zaitsev et al. Cancer Cell 2022 (Kassandra ML model; Bagaev MFP 29 Fges already in 522 catalog)",
    ),
    "P2-11": (
        "Excluded_Already_In_522_Catalog",
        "Spatial EcoTyper (Zhang et al. Nature 2026) already audited in primary four-release EcoTyper catalog",
    ),
    "P2-12": (
        "Excluded_Already_In_522_Catalog",
        "Wu et al. Nat. Genet. 2021 (scSubtype in catalog; cohort used as external scRNA + real-bulk validation)",
    ),
}
PRE_2020 = {
    "P0-05": (
        "Excluded_Pre2020_Window",
        "Lambrechts et al. Nat. Med. 2018: published prior to 2020-2026 held-out window",
    ),
    "P1-02": (
        "Excluded_Pre2020_Window",
        "Costa et al. Cancer Cell 2018: published prior to 2020-2026 held-out window",
    ),
    "P1-09": (
        "Excluded_Pre2020_Window",
        "Zhang et al. Cell 2019: published prior to 2020-2026 held-out window",
    ),
}
SPECIAL_EXCL = {
    "P0-06": (
        "Excluded_No_Standalone_Scoring_Table",
        "Wu et al. Cancer Discov. 2022: no standalone Visium signature scoring workbook deposited in publisher supplements",
    ),
    "P2-09": (
        "Excluded_Murine_Model_Scope",
        "Wang et al. Nature 2023: murine Cd300ld KO/WT PMN-MDSC model study (outside human solid-tumor 6-compartment criteria)",
    ),
    "P2-05": (
        "Excluded_No_Standalone_GeneTable",
        "Zhang et al. Cancer Cell 2025: signature table embedded only as multi-page PDF without standalone spreadsheet",
    ),
}


def main():
    MAN = pd.read_csv(literature_dir(ROOT) / "MANIFEST.csv")
    S12A = pd.read_table(T / "Supplementary_Table_S12a_HeldOut_13Papers_140Sigs_Provenance.tsv")
    inc_counts = S12A.groupby("paper_id").size().to_dict()
    inc_proj = S12A.groupby("paper_id")["projection_status"].first().to_dict()

    if not MAN.id.is_unique or not set(inc_counts).issubset(MAN.id):
        raise ValueError("S12a and the study manifest disagree")
    rows = []
    for _, r in MAN.iterrows():
        pid = str(r["id"])
        doi = str(r["doi"])
        label = str(r["label"])
        ps = str(r["pdf_status"])
        ss = str(r["supp_status"])
        if pid in inc_counts:
            status = "Included_HeldOut_13"
            n_sigs = int(inc_counts[pid])
            reason = f"Included: {n_sigs} verbatim signatures extracted ({inc_proj[pid]})"
        elif pid in CATALOG_OR_REF:
            status, reason = CATALOG_OR_REF[pid]
            n_sigs = 0
        elif pid in PRE_2020:
            status, reason = PRE_2020[pid]
            n_sigs = 0
        elif ps == "BLOCKED":
            status = "Excluded_FullText_Paywalled_Methods_Unverifiable"
            reason = f"Publisher Version-of-Record PDF inaccessible ({label}); bulk/spatial projection status could not be pre-verified from Methods"
            n_sigs = 0
        elif pid in SPECIAL_EXCL:
            status, reason = SPECIAL_EXCL[pid]
            n_sigs = 0
        elif ss in ("PARTIAL", "NONE_PUBLISHED", "BLOCKED"):
            status = "Excluded_Incomplete_Or_Absent_Signature_Table"
            reason = f"Publisher supplement status={ss} ({label}); complete standalone discrete cell-state gene-set table unavailable"
            n_sigs = 0
        else:
            status = "Excluded_Other"
            reason = f"Excluded ({label}; pdf={ps}, supp={ss})"
            n_sigs = 0

        rows.append(
            dict(
                paper_id=pid,
                study_label=label,
                doi=doi,
                pdf_status=ps,
                supp_status=ss,
                screening_status=status,
                n_extracted_sigs=n_sigs,
                exclusion_or_inclusion_rationale=reason,
            )
        )

    df = pd.DataFrame(rows)
    out_p = (
        ROOT
        / "results"
        / "v8_audit"
        / "Supplementary_Table_S12k_HeldOut_39to13_Screening_Audit.tsv"
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, sep="\t", index=False)
    print(f"Saved {len(df)} candidate studies to {out_p.name}")
    print("\nPRISMA Screening Flow Summary:")
    print(df["screening_status"].value_counts().to_string())
    print("\nTotal included signatures:", int(df["n_extracted_sigs"].sum()))


if __name__ == "__main__":
    main()
