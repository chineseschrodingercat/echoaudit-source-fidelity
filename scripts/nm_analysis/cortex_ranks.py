"""Summarize the two nuclear protocols and center global ranks within parent."""

from pathlib import Path
import sys
import pandas as pd
from recovery_counts import load_table


def compare(tables):
    nuclear = load_table(tables, "S13b").query("assay_group=='Nuclear_RealBulk'")
    if not nuclear.groupby("sig_id").size().eq(2).all():
        raise ValueError("Each entry must have both protocol rows")
    means = nuclear.groupby("sig_id").agg(
        microscopy=("RNAScope_Raw", "mean"),
        Ew=("E_w_Prob2", "mean"),
        micro_target=("rnascope_target", "first"),
    )
    data = load_table(tables, "S13a").set_index("sig_id").join(means, validate="one_to_one")
    # A common precision preserves mathematical ties after averaging protocols.
    data["microscopy"] = data.microscopy.round(12)
    values = data[
        ["microscopy", "Ew", "med_parent_R", "med_parent_MolShare", "med_parent_Shapley_pct"]
    ].rank()
    result = {"pooled": values.corr().microscopy}
    for column, group in [
        ("within_parent_global_ranks", "named_parent"),
        ("within_microscopy_target_global_ranks", "micro_target"),
    ]:
        residuals = values - values.groupby(data[group]).transform("mean")
        result[column] = residuals.corr().microscopy
    families = data.groupby(["named_parent", "micro_target", "Brain_Grade"]).microscopy.agg(
        ["size", "median"]
    )
    return pd.DataFrame(result).rename_axis("measure").reset_index(), families.reset_index()


if __name__ == "__main__":
    tables = Path(__file__).resolve().parents[2] / "manuscript/tables"
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    for frame, key in zip(compare(tables), ["S13e", "S13g"]):
        frame.to_csv(out / (key + ".tsv"), sep="\t", index=False)
