"""Paired and type-balanced summaries of all unordered four-by-four donor partitions.
Use the fold scores in f*.csv for train-first eligibility, and compare medians
of the four-decimal signature summaries when reproducing S10q.
The partitions reuse donors. None are independent replicates.
"""

from pathlib import Path
import pandas as pd


def main():
    import sys

    w = Path(__file__).resolve().parents[2]
    x = Path(sys.argv[1])
    out = x
    P = sorted(p.stem[1:] for p in x.glob("b[0-9]*.csv"))
    assert len(P) == 35
    f = pd.concat([pd.read_csv(x / f"f{k}.csv").assign(split=k) for k in P], ignore_index=True)
    b = pd.concat([pd.read_csv(x / f"b{k}.csv").assign(split=k) for k in P], ignore_index=True)
    man = pd.read_table(next((w / "manuscript/tables").glob("*_S10q_*")))
    pd.testing.assert_frame_equal(
        b[b.split == "0246"].drop(columns="split").reset_index(drop=True), man
    )
    assert f.drop_duplicates(["split", "sig_id", "fold"]).shape == f.shape
    for i, c in enumerate(["raw", "weighted", "generic"]):
        check = (
            f.groupby(["split", "sig_id"])[c]
            .mean()
            .to_frame()
            .join(b.set_index(["split", "sig_id"]))
        )
        assert (
            check[c] - check[["ds_Raw", "ds_Prob2", "ds_GenericParent"][i]]
        ).abs().max() <= 0.000051
    keep = (
        f[f.training_selected_pair_passes_support]
        .groupby(["split", "sig_id", "target", "dom"])
        .agg(
            n_folds_valid=("raw", "size"),
            heldout_pure_sep=("test_delta", "mean"),
            ds_Raw=("raw", "mean"),
            ds_Prob2=("weighted", "mean"),
            ds_GenericParent=("generic", "mean"),
        )
        .reset_index()
        .rename(columns={"target": "Fine_CellType", "dom": "was_dom"})
    )
    z = []
    for mode, df in [
        ("reported_pair_rule", b),
        ("training_first", keep),
        ("both_folds_training_first", keep[keep.n_folds_valid == 2]),
    ]:
        complete = set(df.sig_id.value_counts().loc[lambda x: x == 35].index)
        print(mode, df.sig_id.nunique(), len(complete))
        for filt, D in [("feasible", df), ("shared", df[df.sig_id.isin(complete)])]:
            for cohort, A in [("all", D), ("dominated", D[D.was_dom]), ("other", D[~D.was_dom])]:
                for k, T in A.groupby("split"):
                    T = T.dropna(subset=["ds_Raw", "ds_Prob2", "ds_GenericParent"]).copy()
                    T["diff"] = T.ds_Prob2 - T.ds_Raw
                    g = T.groupby("Fine_CellType")[
                        ["ds_Raw", "ds_Prob2", "ds_GenericParent", "diff"]
                    ].median()
                    q = f[f.split == k]
                    q = q[q.sig_id.isin(T.sig_id)]
                    if mode != "reported_pair_rule":
                        q = q[q.training_selected_pair_passes_support]
                    z.append(
                        [
                            mode,
                            filt,
                            cohort,
                            k,
                            len(T),
                            len(g),
                            T.ds_Raw.median(),
                            T.ds_Prob2.median(),
                            T.ds_GenericParent.median(),
                            T.ds_Prob2.median() - T.ds_Raw.median(),
                            T["diff"].median(),
                            (T["diff"] > 0).sum(),
                            (T["diff"] == 0).sum(),
                            g.ds_Prob2.median() - g.ds_Raw.median(),
                            g["diff"].median(),
                            (g["diff"] > 0).sum(),
                            (T.heldout_pure_sep < 0).sum(),
                            len(q),
                            (q.test_delta < 0).sum(),
                            (~q.training_selected_pair_passes_support).sum(),
                        ]
                    )
    d = pd.DataFrame(
        z,
        columns="mode set cohort split n types raw weighted generic difference_of_medians median_paired win tie type_balanced_diff type_balanced_paired types_win mean_reversals n_valid_folds fold_reversals support_changes_extrema".split(),
    )
    d["split"] = "p" + d.split
    d.to_csv(out / "partition_results.csv", index=False)
    print(
        d.query("mode=='reported_pair_rule' and set=='feasible' and split=='p0246'")
        .iloc[:, 2:]
        .to_string(index=False)
    )
    res = []
    for k, v in d.groupby(["mode", "set", "cohort"]):
        line = [*k, len(v), v.n.min(), v.n.max(), v.types.min(), v.types.max()]
        for name in [
            "raw",
            "weighted",
            "generic",
            "difference_of_medians",
            "median_paired",
            "type_balanced_diff",
            "type_balanced_paired",
        ]:
            y = v[name].dropna()
            line.extend([y.min(), y.median(), y.max(), int((y > 0).sum())])
        res.append(line)
    s = pd.DataFrame(
        res,
        columns="mode set cohort splits min_n max_n min_types max_types".split()
        + [
            i + "_" + j
            for i in [
                "raw",
                "weighted",
                "generic",
                "difference_of_medians",
                "median_paired",
                "type_balanced_diff",
                "type_balanced_paired",
            ]
            for j in ["min", "median", "max", "positive"]
        ],
    )
    s.to_csv(out / "partition_summary.csv", index=False)
    print(
        s.query("set=='feasible' or cohort=='dominated'")
        .iloc[:, [0, 1, 2, 4, 5, 6, 7, 9, 13, 20, 21, 22, 23, 25, 27, 29, 31, 33, 35]]
        .round(3)
        .to_string(index=False)
    )
    p = (
        b.assign(diff=b.ds_Prob2 - b.ds_Raw)
        .groupby(["split", "Fine_CellType", "was_dom"])
        .agg(
            n=("sig_id", "size"),
            raw=("ds_Raw", "median"),
            weighted=("ds_Prob2", "median"),
            median_pair=("diff", "median"),
        )
        .reset_index()
    )
    p["split"] = "p" + p.split
    p.to_csv(out / "partition_targets.csv", index=False)
    print(
        p[p.was_dom]
        .groupby("Fine_CellType")
        .median_pair.agg(["size", "median", lambda v: (v > 0).sum()])
    )


if __name__ == "__main__":
    main()
