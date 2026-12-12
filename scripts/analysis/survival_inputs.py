"""Build the score matrix and risk-set inputs for survival_check.R in a private output directory."""

from pathlib import Path
import pandas as pd, numpy as np, gzip, sys, os


def main():
    p = Path(sys.argv[1]).resolve()
    s = Path(__file__).resolve().parents[2]
    scratch = Path(sys.argv[2])
    scratch.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(s / "scripts/analysis"))
    os.environ["ECHOAUDIT_ROOT"] = str(p)
    from tcga_nonparent_cox import (
        HEME_EXCL,
        DONOR_ANCHORS,
        score_signatures,
        score_tide,
        THOR_PATH,
        TCGA_DIR,
    )

    def tab(id):
        return pd.read_table(next((s / "manuscript/tables").glob("*_" + id + "_*")))

    t = tab("S9a").set_index("sig_id")
    genes = {
        n: z.gene.astype(str).unique().tolist() for n, z in tab("S2b").groupby("sig_id", sort=False)
    }
    sv = pd.read_table(next(TCGA_DIR.glob("Survival*tsv")))
    sv = (
        sv[sv["sample"].str.endswith("-01") & sv.OS.notna() & (sv["OS.time"] > 0)]
        .drop_duplicates("_PATIENT")
        .set_index("sample")
    )
    name = next(TCGA_DIR.glob("EBPlus*.gz"))
    with gzip.open(name, "rt") as f:
        hdr = f.readline().strip().split("\t")
    cols = [
        c
        for c in hdr[1:]
        if c in sv.index and sv.loc[c, "cancer type abbreviation"] not in HEME_EXCL
    ]
    print("Duplicate eligible columns", len(cols) - len(set(cols)))
    cols = list(dict.fromkeys(cols))
    x = (
        pd.read_excel(THOR_PATH)
        .drop_duplicates("TCGA Participant Barcode")
        .set_index("TCGA Participant Barcode")
    )
    a = sv.loc[cols, "_PATIENT"].map
    ok = np.logical_and.reduce(
        [
            np.isfinite(a(x[c]).to_numpy(float))
            for c in ["Stromal Fraction", "Leukocyte Fraction", "Fraction Altered", "Proliferation"]
        ]
    )
    cols = np.array(cols)[ok].tolist()
    y = sv.loc[cols, ["OS.time", "OS", "cancer type abbreviation"]]
    print(len(cols), y.OS.sum(), y.iloc[:, 2].nunique(), flush=True)
    assert len(cols) == 8086 and y.OS.sum() == 2239
    expr = pd.read_table(
        name, index_col=0, usecols=[hdr[0]] + cols, dtype={c: np.float32 for c in cols}
    )
    expr = expr[~expr.index.duplicated()]
    assert list(expr.columns) == cols
    mat = pd.concat([score_signatures(expr, genes), score_tide(expr)]).loc[t.index].T
    mat = (mat - mat.mean()) / mat.std(ddof=1)
    assert np.isfinite(mat).all().all()
    print(mat.shape, flush=True)
    y.columns = ["time", "status", "cancer"]
    y.to_csv(scratch / "surv.tsv", sep="\t", index=False)
    mat.to_numpy(dtype="<f8").T.copy().tofile(scratch / "scores.bin")
    t.index.to_series().reset_index(drop=True).to_csv(
        scratch / "sids.txt", index=False, header=False
    )
    keep = [
        [mat.columns.get_loc(n) + 1 for n, l in DONOR_ANCHORS if l != q and n != sid]
        for sid, q in t.named_parent.items()
    ]
    pd.DataFrame(keep).fillna(0).astype(int).to_csv(
        scratch / "keep.tsv", sep="\t", index=False, header=False
    )


if __name__ == "__main__":
    main()
