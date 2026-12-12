"""Compare changes on the same signatures. No extra input data are needed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from recovery_counts import load_table

ROOT = Path(__file__).resolve().parents[2]


def compare_endpoints(abundance, sublineage):
    """Pair parent abundance and sublineage tracking by recipe panel and signature."""
    ids = ["cohort", "sig_id"]
    x = sublineage.merge(
        abundance,
        on=ids,
        how="left",
        validate="one_to_one",
        suffixes=("", "_broad"),
        indicator=True,
    )
    if (x["_merge"] != "both").any() or x.parent.ne(x.parent_broad).any():
        raise ValueError("Missing or inconsistent parent measurement")
    if not x.grade.equals(x.grade_broad):
        raise ValueError("Inconsistent signature grade across tasks")
    x["has_fine_marker"] = x.part_FineGeneric6.notna()
    for name in ("Prob_C6", "Prob_F12"):
        x[f"delta_abundance_{name}"] = x[f"rho_{name}"] - x.rho_Raw
        x[f"delta_sublineage_{name}"] = x[f"part_{name}"] - x.part_Raw
    return x.drop(columns=["_merge", "parent_broad", "grade_broad", "is_dom_broad"])


def direction_counts(pairs, margin=0.0):
    """Include both directions of a tradeoff and entries within the supplied margin."""
    if margin < 0 or not np.isfinite(margin):
        raise ValueError("Use a finite nonnegative margin")
    rows = []
    for cohort, sub in pairs.loc[pairs.has_fine_marker].groupby("cohort"):
        for name in ("Prob_C6", "Prob_F12"):
            x = sub[f"delta_abundance_{name}"]
            y = sub[f"delta_sublineage_{name}"]
            valid = np.isfinite(x) & np.isfinite(y)
            rows.append(
                {
                    "cohort": cohort,
                    "method": name,
                    "margin": margin,
                    "paired": valid.sum(),
                    "unavailable": (~valid).sum(),
                    "both_up": (valid & x.gt(margin) & y.gt(margin)).sum(),
                    "abundance_up_sublineage_down": (valid & x.gt(margin) & y.lt(-margin)).sum(),
                    "abundance_down_sublineage_up": (valid & x.lt(-margin) & y.gt(margin)).sum(),
                    "both_down": (valid & x.lt(-margin) & y.lt(-margin)).sum(),
                    "within_margin": (valid & (x.abs().le(margin) | y.abs().le(margin))).sum(),
                }
            )
    return pd.DataFrame.from_records(rows)


def sibling_errors(frame):
    """Tabulate sibling errors under the original and common broad-rank criteria."""
    if frame.duplicated(["organ", "sig_id"]).any():
        raise ValueError("Duplicate organ and signature in S10o")
    fields = ["bk6_g2", "bkh_g2", "sh6_g2", "shh_g2"]
    if not frame[fields].isin([0, 1]).all().all():
        raise ValueError("Expected binary rank indicators in S10o")
    rows = []
    for organ, sub in [("all", frame), *frame.groupby("organ")]:
        initial = sub.bk6_g2.eq(1)
        hierarchical = sub.bkh_g2.eq(1)
        both = initial & hierarchical
        old, new = sub.sh6_g2.eq(1), sub.shh_g2.eq(1)
        if ((old & ~initial) | (new & ~hierarchical)).any():
            raise ValueError("Sibling flag without a leading parent")
        rows.append(
            dict(
                organ=organ,
                n=len(sub),
                signatures=sub.sig_id.nunique(),
                broad_eligible=initial.sum(),
                broad_error=old.sum(),
                fine_eligible=hierarchical.sum(),
                fine_error=new.sum(),
                common=both.sum(),
                common_broad_error=(both & old).sum(),
                common_fine_error=(both & new).sum(),
                corrected=(both & old & ~new).sum(),
                introduced=(both & ~old & new).sum(),
            )
        )
    return pd.DataFrame(rows)


def equal_cancer(catalog, per_tumor):
    """Honor both names of the clinical panel library when joining the older export."""
    t = per_tumor.copy()
    t["sig_id"] = t.sig_id.str.replace(r"^Paper1Ref::", "PublishedBench::", regex=True)
    c = catalog.loc[catalog.strict_cell_type].set_index("sig_id", verify_integrity=True)
    t = t.loc[t.sig_id.isin(c.index)]
    if t.duplicated(["cohort", "patient", "sig_id"]).any():
        raise ValueError("Duplicate signature for a biopsy after identifier mapping")
    fields = [
        "shap_Neut",
        "shap_myeloid",
        "shap_epi",
        "shap_TNK",
        "shap_B",
        "shap_stroma",
    ]
    parents = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
    panel = t.groupby(["sig_id", "cohort"])[fields].median()
    n = panel.groupby(level=0).size().reindex(c.index, fill_value=0)
    if not n.eq(4).all() or not np.isfinite(panel).all().all():
        raise ValueError("Equal weighting requires four finite cancer profiles per signature")
    if not t.named_parent.eq(t.sig_id.map(c.named_parent)).all():
        raise ValueError("Parent assignment differs between inputs")
    result = c[["named_parent"]].copy()
    result["n_cancers"] = n
    for label, matrix in (
        ("unw46", t.groupby("sig_id")[fields].median()),
        ("eq4", panel.groupby(level=0).mean()),
    ):
        m = matrix.reindex(c.index).rename(columns=dict(zip(fields, parents)))
        result["fail_" + label] = m.idxmax(axis=1).ne(c.named_parent)
        pat = m.columns.get_indexer(c.named_parent)
        if (pat < 0).any():
            raise ValueError("Unknown parent in S6")
        result["par_shap_" + label] = m.to_numpy()[np.arange(len(c)), pat]
    if not result.fail_unw46.equals(c.cross_lineage_dominated_in_46t):
        raise ValueError("Pooled ranking differs from S6")
    return result.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New output directory")
    parser.add_argument(
        "--per-tumor",
        type=Path,
        help="Optional local v7_46tumors_522sigs_per_tumor.tsv.gz",
    )
    args = parser.parse_args()
    tables = ROOT / "manuscript" / "tables"
    pairs = compare_endpoints(load_table(tables, "S14c"), load_table(tables, "S14e"))
    outputs = {
        "paired_correlations": pairs,
        "paired_changes": pd.concat([direction_counts(pairs, k) for k in (0.0, 0.05)]),
        "sibling_errors": sibling_errors(load_table(tables, "S10o")),
    }
    if args.per_tumor:
        outputs["equal_cancer_all"] = equal_cancer(
            load_table(tables, "S6"), pd.read_table(args.per_tumor)
        )
    args.directory.mkdir(parents=True, exist_ok=False)
    for stem, table in outputs.items():
        table.to_csv(args.directory / (stem + ".tsv"), sep="\t", index=False)
        print(f"{stem}: {len(table)} rows")


if __name__ == "__main__":
    main()
