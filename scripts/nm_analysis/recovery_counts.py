"""Tabulate recovery with separate denominators for gating and missing Z scores."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_table(folder, label):
    (path,) = Path(folder).glob(f"Supplementary_Table_{label}_*.tsv")
    return pd.read_table(path)


def dream_counts(rows):
    """Keep missing Z in the candidate denominator and report evaluability separately."""
    data = rows.loc[rows.in_69_catalog & rows.CellType.ne("Epithelial.cells")].copy()
    if data.duplicated(["cohort", "sig_id"]).any():
        raise ValueError("Duplicate cohort-state pair in S14b")
    finite = np.isfinite(data.Z_official)
    data["passed"] = finite & data.Z_official.gt(1.65)
    if not data.passed.equals(data.pass_official):
        raise ValueError("S14b pass flag disagrees with Z > 1.65")
    results = []
    for (cohort, absent), group in data.groupby(["cohort", "physically_absent"]):
        for gate in (False, True):
            eligible = group.loc[group.echoaudit_eligible_AB] if gate else group
            results.append(
                {
                    "cohort": cohort,
                    "omitted": absent,
                    "gated": gate,
                    "candidates": len(group),
                    "eligible": len(eligible),
                    "finite": int(np.isfinite(eligible.Z_official).sum()),
                    "passed": int(eligible.passed.sum()),
                }
            )
    return pd.DataFrame(results).set_index(["cohort", "omitted", "gated"])


def control_counts(folder):
    """Use the control cohorts displayed in Fig. 2b, retaining all candidate states."""
    atlas = load_table(folder, "S3a")
    summary = load_table(folder, "S3e")
    pdo = load_table(folder, "S3k")
    original = summary.loc[summary.Method.eq("1_Original_EcoTyper")].set_index("Cohort")
    if not original.index.is_unique:
        raise ValueError("S3e must contain one row per original control cohort")

    def pair(cohort):
        r = original.loc[cohort]
        return int(r.N_Pass), int(r.N_Total63)

    def count_pass(mask):
        return int(mask.sum()), len(mask)

    b_cells = atlas.Cohort.eq("DepMap_108_PureMatureBCellNeoplasms")
    sarcoma = atlas.Cohort.eq("DepMap_131_PureSarcomaBone")
    carcinoma = atlas.Atlas.eq("Carcinoma_2021")
    return {
        "noise": count_pass(atlas.loc[carcinoma, "Z_GaussianNull"].gt(1.65)),
        "intact": pair("Real46_IntactPrimaryTumors"),
        "organoid": count_pass(pdo.loc[pdo.Cohort.eq("PDO_Passaged_n28"), "Orig_Pass"]),
        "sarcoma": count_pass(atlas.loc[sarcoma, "Z"].gt(1.65)),
        "pdx": pair("PDX_InVivo_GSE183187_n93"),
        "ablated": pair("Real46_TargetLineageAblated"),
        "lymphoma": count_pass(atlas.loc[b_cells & atlas.CellType.ne("B.cells"), "Z"].gt(1.65)),
        "carcinoma": pair("DepMap_PureCarc_n899"),
    }


if __name__ == "__main__":
    tables = Path(__file__).resolve().parents[2] / "manuscript" / "tables"
    print(dream_counts(load_table(tables, "S14b")).to_string())
    print(control_counts(tables))
