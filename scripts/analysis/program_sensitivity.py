"""Independent sensitivity of Fig. 2c. Fold training standardization, target-gene ablation and blocked folds."""

import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import Ridge
from scipy.stats import mannwhitneyu


def main():
    root = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    os.environ["ECHOAUDIT_ROOT"] = str(root)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gavish_mp41_mechanistic_decomp import load_gavish_41_mps, load_depmap_carcinoma_899

    def tab(k):
        return pd.read_table(
            next((Path(__file__).resolve().parents[2] / "manuscript/tables").glob("*_" + k + "_*"))
        )

    D = (
        tab("S4h")
        .query("is_non_epi")
        .merge(
            tab("S6")[["sig_id", "cross_lineage_dominated_in_46t"]],
            on="sig_id",
            validate="one_to_one",
        )
    )
    G = tab("S2b").groupby("sig_id").gene.agg(set)
    A = tab("S15n")
    selected = set(
        A.loc[
            (A.design_class == "screened_group") & (A.scope == "catalog_22_libraries"),
            "library_or_study",
        ]
    )
    programs, meta = load_gavish_41_mps()
    X, info = load_depmap_carcinoma_899()
    assert X.shape[1] == 899 and len(selected) == 6 and len(D) == 442
    g2i = {g: j for j, g in enumerate(X.index)}
    P = [
        np.array([g2i[g] for g in sorted(programs[i]) if g in g2i])
        for i in meta[meta.is_solid].mp_id
    ]
    prog = set(np.concatenate(P))
    arr = X.to_numpy()
    idx = [np.array([g2i[g] for g in sorted(G[s]) if g in g2i]) for s in D.sig_id]
    print("coverage", min(map(len, idx)), len(prog), flush=True)

    def zscore(x, tr):
        mu = x[:, tr].mean(1)
        sd = x[:, tr].std(1)
        sd[sd < 1e-8] = 1.0
        return (x - mu[:, None]) / sd[:, None]

    def run(folds, local=False, ablate=False):
        original = zscore(arr, slice(None))
        n = len(idx)
        err = np.zeros(n)
        yy = np.zeros((n, 899))
        for tr, te in folds:
            z = zscore(arr, tr) if local else original
            base = np.array([z[pg].mean(0) for pg in P]).T
            for j, ii in enumerate(idx):
                y = z[ii].mean(0)
                if ablate:
                    S = set(ii)
                    xp = base.copy()
                    for k, pg in enumerate(P):
                        if not S.isdisjoint(pg):
                            ix = [g for g in pg if g not in S]
                            xp[:, k] = z[ix].mean(0) if ix else 0.0
                else:
                    xp = base
                ff = Ridge(alpha=10.0).fit(xp[tr], y[tr])
                yp = ff.predict(xp[te])
                err[j] += np.sum(np.square(y[te] - yp))
                yy[j, te] = y[te]
        return 1 - err / ((yy - yy.mean(1, keepdims=True)) ** 2).sum(1)

    kf = list(KFold(n_splits=5, shuffle=True, random_state=42).split(arr.T))
    gf = list(GroupKFold(n_splits=5).split(arr.T, groups=info.OncotreeLineage.to_numpy()))
    r = pd.DataFrame(
        {
            "sig_id": D.sig_id,
            "library": D.library,
            "parent": D.parent,
            "fail": D.cross_lineage_dominated_in_46t,
            "screened": D.library.isin(selected),
            "shared_genes": [len(set(i) & prog) for i in idx],
            "n": [len(i) for i in idx],
            "S4h": D.dm899_r2_cv36,
        }
    )
    for k, f, l, v in [
        ("unclipped", kf, False, False),
        ("fold_scaled", kf, True, False),
        ("disjoint", kf, True, True),
        ("disjoint_lineage_groups", gf, True, True),
    ]:
        r[k] = run(f, l, v)
        print(k, "negative", (r[k] < 0).sum(), flush=True)
    print(
        "matches to 3 decimals",
        (np.isclose(r.unclipped.clip(lower=0), r.S4h, atol=0.000501)).sum(),
        len(r),
        "overlap",
        (r.shared_genes > 0).sum(),
    )
    print(r.groupby("fail").median(numeric_only=True).T)
    print(r.groupby("screened").median(numeric_only=True).T)
    print(
        "original U tests",
        *[
            mannwhitneyu(*[a.S4h.values for _, a in r.groupby(k)]).pvalue
            for k in ["fail", "screened"]
        ],
    )
    r.to_csv(out / "Gavish_disjoint.csv", index=False)


if __name__ == "__main__":
    main()
