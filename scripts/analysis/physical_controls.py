"""Independent physical controls from gene counts, GeoMx matrix, PaMIX RDS and original GEO metadata.
Requires Rscript for the PaMIX input. No calls to prediction algorithms or original score tables for scoring."""

from pathlib import Path
import numpy as np, pandas as pd, re, subprocess, csv, gzip, json, sys, hashlib, tempfile
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def main():
    p = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    a = Path(sys.argv[3])
    d = a / "input"
    m = a / "metadata"
    T = Path(__file__).resolve().parents[2] / "manuscript/tables"
    prev = Path(sys.argv[4]) / "derived"
    tab = lambda k: pd.read_table(next(T.glob("*_" + k + "_*")))
    Y = tab("S17a")
    X = pd.read_csv(p / "temp/data/dream_gse199324/GSE199324_symbol_counts.csv.gz", index_col=0)
    panels = json.loads((prev / "panels.json").read_text())
    mixtures = pd.read_table(
        p / "temp/data/dream_gse199324/dream_props_S7_S8_13ct.tsv", index_col=0
    )
    purified = [c for c in X if c not in mixtures.index]
    assert len(purified) == 22
    rds = d / "z14024478_PaMIX_Amat.rds"
    assert hashlib.md5(rds.read_bytes()).hexdigest() == "2be4fe648277dc81f6ba04c1c503cb6b"
    with tempfile.TemporaryDirectory() as tmp:
        fname = Path(tmp) / "input.tsv"
        subprocess.run(
            [
                "Rscript",
                "--vanilla",
                "-e",
                f"""write.table(readRDS('{rds.as_posix()}'),'{fname.as_posix()}',sep='\\t',quote=FALSE,col.names=NA)""",
            ],
            check=True,
        )
        recipe = pd.read_table(fname, index_col=0).T
    if (a / "derived/pancreas_props.tsv").is_file():
        pd.testing.assert_frame_equal(
            recipe, pd.read_table(a / "derived/pancreas_props.tsv", index_col=0).T
        )
    a1 = pd.read_table(d / "GSE281204_gene_counts_filtered.txt.gz", index_col=0)
    idx = pd.read_table(m / "GSE281204.tsv").set_index("sample id")
    assert set(idx.index) == set(a1.columns)
    assert set(recipe.index) == set(idx[idx["cell line"] == "In vitro mixture"].index)
    assert np.allclose(recipe.sum(axis=1), 1)
    p1 = pd.DataFrame(
        {
            "Neutrophil": recipe.Neutrophils,
            "T_NK": recipe["CD4 T cells"] + recipe["CD8 T cells"],
            "stroma": recipe.Fibroblasts + recipe.Endothelial,
            "B": recipe["B cells"],
            "myeloid": recipe.Macrophages,
        }
    )
    a2 = pd.read_csv(d / "GSE174746_HEK393-CCRF_mixture_raw_data.csv.gz", index_col=0).T
    with gzip.open(m / "GSE174746_series_matrix.txt.gz", "rt") as o:
        chars = [
            r[1:]
            for r in csv.reader(o, delimiter="\t")
            if r and r[0] == "!Sample_characteristics_ch1"
        ]
    meta = pd.DataFrame(
        [dict(s.split(": ", 1) for s in tt if ": " in s) for tt in zip(*chars)]
    ).set_index("sample_id")
    assert meta.index.is_unique and set(meta.index) == set(a2.columns)
    assert np.allclose(
        meta.mixprop.astype(float), meta.notes.str.extract(r"(\d+)%")[0].astype(float) / 100
    )
    p2 = (1 - meta.mixprop.astype(float)).rename("T_NK").round(8).to_frame()
    negkeys = {
        "Neutrophil": "Neutro",
        "T_NK": "CD4|CD8|Treg|NK",
        "myeloid": "Mono|Macro|Dendritic|Neutro",
        "B": "B_cells",
        "stroma": "Endothelial|Fibroblast",
    }

    def measures(y, v, cut):
        f = y > 0
        b = ~f
        tp = int((v[f] > cut).sum())
        tn = int((v[b] <= cut).sum())
        return [
            len(y),
            int(b.sum()),
            tn,
            int(f.sum()),
            tp,
            int(((v > max(v[b])) & f).sum()) if b.any() else None,
            spearmanr(y, v).statistic,
            roc_auc_score(f, v) if b.any() else None,
        ]

    rows = []
    vary = []
    replay = []
    for name, mat, truth, modes in [
        ("PaMIX", a1, p1, ["CPM", "rank", "commonCPM"]),
        ("GeoMx", a2, p2, ["rank"]),
    ]:
        common = sorted(set(X.index) & set(mat.index))
        for t in truth:
            y = truth[t]
            markers = [z for z in panels[t] if z in common]
            controls = [x for x in purified if not re.search(negkeys[t], x)]
            for mode in modes:

                def score(A):
                    if mode == "rank":
                        return A.loc[common].rank(pct=True).loc[markers].mean(0)
                    lib = A.loc[common].sum(0) if mode == "commonCPM" else A.sum(0)
                    return np.log2(1 + 1e6 * A.loc[markers] / lib).mean(0)

                u = score(X)[controls]
                v = score(mat)[y.index]
                cut = u.quantile(0.95)
                rows.append(
                    [
                        name,
                        t,
                        mode,
                        len(common),
                        len(markers),
                        len(u),
                        cut,
                        v.min(),
                        v.max(),
                        *measures(y, v, cut),
                    ]
                )
                r = Y[(Y.study == name) & (Y.target == t) & (Y.score == mode)].set_index("sample")
                if len(r):
                    assert set(r.index) == set(y.index)
                    assert (
                        np.allclose(r.value, v[r.index])
                        and np.allclose(r.truth, y[r.index])
                        and np.allclose(r.threshold, cut)
                    )
                    replay.append(
                        [
                            name,
                            t,
                            len(r),
                            abs(r.value - v[r.index]).max(),
                            abs(r.threshold - cut).max(),
                        ]
                    )
                    for ctrl in controls:
                        alt = u.drop(ctrl).quantile(0.95)
                        vary.append(
                            [
                                name,
                                t,
                                ctrl,
                                alt,
                                *measures(y, v, alt),
                                int((v[y == 0.01] > alt).sum()),
                            ]
                        )
                if name == "GeoMx":
                    print("cross validation local cutoff", flush=True)
                    for k, j in meta.groupby(meta.index.str.split("-").str[1]):
                        B = ~meta.index.isin(j.index)
                        calib = v[B]
                        c_y = y[B]
                        cut2 = (calib[c_y == 0].max() + calib[c_y > 0].min()) / 2
                        print(
                            k,
                            cut2,
                            (v.loc[j.index][y.loc[j.index] == 0.01] > cut2).sum(),
                            (v.loc[j.index][y.loc[j.index] == 0] <= cut2).sum(),
                        )
    base = "n n0 TN npos TP TP_at_all_blanks rho auc".split()
    f = pd.DataFrame(
        rows,
        columns="study target scale common markers controls cutoff min_score max_score".split()
        + base,
    )
    f.to_csv(out / "raw_physical.csv", index=False)
    q = pd.DataFrame(vary, columns=["study", "target", "drop", "cutoff", *base, "one_percent_tp"])
    q.to_csv(out / "threshold_loo.csv", index=False)
    pd.DataFrame(
        replay, columns=["study", "target", "rows", "max_value_error", "max_threshold_error"]
    ).to_csv(out / "raw_S17a_agreement.csv", index=False)
    print(f[f.scale == "CPM"].to_string(index=False))
    print(
        q.groupby(["study", "target"])[["cutoff", "TN", "TP", "one_percent_tp"]]
        .agg(["min", "max"])
        .to_string()
    )
    print(replay)


if __name__ == "__main__":
    main()
