"""Regenerate count, paired filtering and variance summaries from the submission TSV files."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(folder):
    def load(ref):
        return pd.read_table(next(folder.glob("Supplementary_Table_" + ref + "_*")))

    def export(t, name):
        t.to_csv(
            folder / ("Supplementary_Table_" + name + ".tsv"),
            sep="\t",
            index=False,
            float_format="%.10g",
        )

    x = (
        load("S9i")
        .groupby(["is_cns", "sig_id", "grade", "was_dom"], as_index=False)[
            ["protPar_Raw", "protPar_Prob2"]
        ]
        .median()
    )
    rows = []
    for cns, g in x.groupby("is_cns"):
        for label, d in [
            ("all", g),
            ("C_D", g[g.grade.isin(["Grade_C", "Grade_D"])]),
            *list(g.groupby("grade")),
        ]:
            assert d[["protPar_Raw", "protPar_Prob2"]].notna().all().all()
            rows.append(
                [
                    "GBM" if cns else "CPTAC6",
                    label,
                    len(d),
                    d.protPar_Raw.median(),
                    d.protPar_Prob2.median(),
                ]
            )
    export(
        pd.DataFrame(rows, columns=["cohort", "group", "signatures", "raw", "weighted"]),
        "S15p_protein_by_grade",
    )
    u = load("S12b").query("paper_label=='Caronni_Nature2023'").copy()
    u["screened"] = u.sig_id.str.startswith("CaronniNat2023::MNPfilt_")
    u["pair"] = u.sig_id.str.replace(r".*::(?:MNPfilt|scRaw)_", "", regex=True)
    k = u.pivot(index="pair", columns="screened", values="cross_lineage_dominated")
    k.columns = ["raw_failure", "filtered_failure"]
    j = u.pivot(index="pair", columns="screened", values="med_parent_shap_pct")
    j.columns = ["raw_parent_pct", "filtered_parent_pct"]
    data = k.join(j).reset_index()
    data["matched"] = data[["raw_failure", "filtered_failure"]].notna().all(axis=1)
    assert data.matched.sum() == 4
    export(data, "S15q_Caronni_pairs")
    rows = []
    for nm, d in load("S15a").groupby("cohort"):
        for grade, q in [("all", d), *list(d.groupby("EchoAudit_Grade"))]:
            a = q.withinCancer_R2_par
            b = q.withinCancer_R2_nonpar
            j = q.withinCancer_R2_joint
            v = (b + j - a) * 0.5
            rows.append(
                [
                    nm,
                    grade,
                    len(q),
                    q.mean_Shapley_fail.sum(),
                    (v > j * 0.5).sum(),
                    (v > 0.5).sum(),
                    j.median(),
                ]
            )
    export(
        pd.DataFrame(
            rows,
            columns=[
                "cohort",
                "grade",
                "n",
                "fixed_rank_fail",
                "nonparent_over_half_explained",
                "nonparent_over_half_total",
                "median_joint_R2",
            ],
        ),
        "S15r_variance_denominators",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
