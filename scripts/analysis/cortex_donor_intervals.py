"""Paired donor bootstrap of the Fig. 5e protocol-mean contrast.
Scores and grades are held fixed. Multiplicity-weighted midranks equal ranking a
sample with duplicate blocks. The training-only scaling option excludes the whole donor.
"""

import numpy as np, pandas as pd, warnings
from pathlib import Path
import sys


def main():
    w = Path(__file__).resolve().parents[2]
    e = Path(sys.argv[1])
    a = np.load(e / "nuclear_scores.npz")

    def tab(k):
        return pd.read_table(next((w / "manuscript/tables").glob("*_" + k + "_*")))

    sv = tab("S13b").query("assay_group=='Nuclear_RealBulk'").set_index(["protocol", "sig_id"])
    sd = tab("S13a").set_index("sig_id").loc[a["ids"]]
    A = a["grades"] == "Grade_A"
    C = a["grades"] == "Grade_C"
    protos = ["polyA", "RiboZeroGold"]
    donors = np.unique(np.concatenate([a[u + "_donors"] for u in protos]))
    L = len(donors)
    print("n, protocols, donors", len(A), [(u, len(a[u + "_blocks"])) for u in protos], L)
    from itertools import combinations_with_replacement
    from math import factorial

    assert L == 9
    H = np.array(
        [np.bincount(i, minlength=L) for i in combinations_with_replacement(range(L), L)], dtype=int
    )
    mult = factorial(L) // np.prod(np.array([factorial(i) for i in range(L + 1)])[H], axis=1)
    assert mult.sum() == L**L and len(mult) == 24310
    H = np.vstack([np.ones((1, L), int), H])

    def compute(x, y, mx):
        # Remove pairs with missing measurements. Ties include repeated donor blocks.
        ok = np.isfinite(x) & np.isfinite(y)
        h = x.shape[1]
        m = len(mx)

        def kernel(x):
            return ((x[:, :, None] > x[:, None, :]) + 0.5 * (x[:, :, None] == x[:, None, :])) * ok[
                :, None, :
            ]

        kx, ky = kernel(x), kernel(y)
        rr = []
        for j in range(0, m, 160):
            weights = mx[j : j + 160, :]
            wts = ok[:, None, :] * weights[None, :, :]
            n = wts.sum(2)

            def centered(k):
                rx = (k @ weights.T).transpose(0, 2, 1)
                return rx - n[:, :, None] * 0.5

            rx = centered(kx)
            ry = centered(ky)
            xy = (rx * ry * wts).sum(2)
            den = np.sqrt((rx * rx * wts).sum(2) * (ry * ry * wts).sum(2))
            rr.append(np.divide(xy, den, out=np.full_like(xy, np.nan), where=(den > 0) & (n >= 5)))
        return np.concatenate(rr, axis=1).T

    def qnt(vals, w):
        good = np.isfinite(vals)
        order = np.argsort(vals[good])
        val = vals[good][order]
        cum = np.cumsum(w[good][order]) / np.sum(w[good])
        return [
            float(np.sum(w[good]) / np.sum(w)),
            *val[np.searchsorted(cum, [0.025, 0.5, 0.975])],
            float(np.sum(w[good] * (vals[good] <= 0)) / np.sum(w[good])),
        ]

    rows = []
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Mean of empty slice|All-NaN slice encountered",
            category=RuntimeWarning,
        )
        for mode in [0, 1]:
            co = []
            nr = []
            for proto in protos:
                X = a[f"{proto}_{mode}"]
                y = a[proto + "_y"]
                mx = H[:, np.searchsorted(donors, a[proto + "_donors"])]
                rr = compute(X[0], y, mx)
                co.append(rr)
            for kind in [
                "average_available",
                "require_both",
                "same_donor_draw_no_missing_any_signature",
                "averaged_scores_on_intersection",
            ]:
                if kind == "averaged_scores_on_intersection":
                    both = np.intersect1d(a["polyA_blocks"], a["RiboZeroGold_blocks"])
                    sub = [pd.Index(a[u + "_blocks"]).get_indexer(both) for u in protos]
                    y = a["polyA_y"][:, sub[0]]
                    mm = H[:, np.searchsorted(donors, a["polyA_donors"][sub[0]])]
                    xx = np.mean(
                        [a[u + "_" + str(mode)][0][:, ix] for u, ix in zip(protos, sub)], axis=0
                    )
                    combined = compute(xx, y, mm)
                elif kind == "average_available":
                    combined = np.nanmean(co, axis=0)
                else:
                    combined = np.mean(co, axis=0)
                delta = np.nanmedian(combined[:, A], axis=1) - np.nanmedian(combined[:, C], axis=1)
                if kind == "same_donor_draw_no_missing_any_signature":
                    delta[~np.isfinite(combined[:, A | C]).all(axis=1)] = np.nan
                rows.append([mode, kind, delta[0], *qnt(delta[1:], mult)])
                print(rows[-1], flush=True)
    out = pd.DataFrame(
        rows,
        columns="train_scaling pooling observed finite_probability lower median upper nonpositive_mass".split(),
    )
    out.to_csv(e / "DLPFC_enumerated.csv", index=False)


if __name__ == "__main__":
    main()
