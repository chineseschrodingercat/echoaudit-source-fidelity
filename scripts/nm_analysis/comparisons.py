"""Tabulate directions in both DREAM panels and assess alternative screening groups."""

from pathlib import Path
import itertools, sys
import pandas as pd
import numpy as np
from recovery_counts import load_table


def tab(key):
    return load_table(Path(__file__).resolve().parents[2] / "manuscript/tables", key)


def compare(e):
    e.mkdir(parents=True, exist_ok=False)
    d = tab("S14j").query("has_fine_marker and cohort.str.startswith('Cohort')", engine="python")
    g = tab("S6e").set_index("sig_id")
    cnt = []
    for method in ["C6", "F12"]:
        for k in [0, 0.05, 0.10]:
            T = np.array(
                [
                    np.select(
                        [(d[x + "_Prob_" + method] > k), (d[x + "_Prob_" + method] < -k)],
                        ["+", "-"],
                        "0",
                    )
                    for x in ["delta_abundance", "delta_sublineage"]
                ]
            )
            d["direction"] = np.char.add(T[0], T[1])
            u = d.pivot(index="sig_id", columns="cohort", values="direction")
            z = u.join(g, how="left", validate="1:1").join(
                d.query("cohort=='CohortA_48'").set_index("sig_id").fine_target
            )

            for a, b in itertools.product(
                ["++", "+-", "-+", "--", "0+", "0-", "+0", "-0", "00"], repeat=2
            ):
                h = z[(z.CohortA_48 == a) & (z.CohortB_48 == b)]
                if len(h):
                    cnt.append(
                        [
                            method,
                            k,
                            a,
                            b,
                            len(h),
                            h.library.nunique(),
                            h.fine_target.nunique(),
                            h.cluster_AvgLink_J10.nunique(),
                            h.cluster_ConnComp_J10.nunique(),
                            int(h.in_disjoint_J05.sum()),
                        ]
                    )

    pd.DataFrame(
        cnt,
        columns="method margin panel_A panel_B n libraries targets J10_avg_clusters J10_connected in_disjoint".split(),
    ).to_csv(e / "joint_directions.csv", index=False)
    cf = tab("S12l").query("strict_cell_type").copy()
    cf["all_fail"] = cf.catalog_cross_lineage_dominated.astype(bool)
    cf["cross_lineage_dominated"] = cf.cross_lineage_dominated.astype(bool)
    cf["dupe"] = cf.sig_id.isin(tab("S12a").query("same_set_in_catalog").sig_id)
    cf["screened"] = cf.sig_id.str.startswith(
        (
            "CaronniNat2023::MNPfilt",
            "DominguezCD2020::",
            "NalioRamosCell2022::",
            "BillSci2023::S2_BulkDom_",
        )
    )
    assert cf.screened.sum() == 32
    rows = []
    for harmonized in [0, 1]:
        for novel in [0, 1]:
            for only_projection in [0, 1]:
                h = cf.copy()
                if novel:
                    h = h[~h.dupe]
                if only_projection:
                    h = h[h.paper_label != "Mulder_Immunity2021"]
                for name, sel in [
                    ("published", h.screened),
                    ("without_Nalio", h.screened & (h.paper_label != "NalioRamos_Cell2022")),
                    (
                        "only_Bill_and_Caronni",
                        h.screened & h.paper_label.str.contains("Bill|Caronni"),
                    ),
                ]:
                    f = h.all_fail if harmonized else h.cross_lineage_dominated
                    rows.append(
                        [
                            harmonized,
                            novel,
                            only_projection,
                            name,
                            h[sel].paper_label.nunique(),
                            h[~sel].paper_label.nunique(),
                            len(h[sel]),
                            f[sel].sum(),
                            len(h[~sel]),
                            f[~sel].sum(),
                        ]
                    )
    z = pd.DataFrame(
        rows,
        columns="harmonized novel_gene_set_only projection_only rule n_sources_1 n_sources_0 n_screened fail_screened n_other fail_other".split(),
    )
    z.to_csv(e / "external_rules.csv", index=False)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
