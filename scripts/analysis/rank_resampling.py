"""Check fixed-background Shapley ranks, gene-key matching and denominators.
Loads cohort matrices via the public loader. Independent signed 128-by-7 transform.
Seeded bootstrap resamples tumors and/or entire libraries, not individual genes.
"""

import numpy as np, pandas as pd, sys
from pathlib import Path
import itertools, math

base = Path(__file__).resolve().parents[2]


def main():
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    sys.path[:0] = [str(base / "scripts/analysis"), str(base / "echoaudit_pkg/src")]
    from pan_atlas_46tumors_audit import load_46_tumors

    def tab(i):
        return pd.read_table(next((base / "manuscript/tables").glob("*_" + i + "_*")))

    M = load_46_tumors()
    G = sorted(set.intersection(*(set(g) for g, x, n in M.values())))
    print("shared", len(G), len(M), flush=True)
    layout = (
        pd.concat(
            [tab("S6").assign(origin="S6"), tab("S12b").assign(origin="S12b")], ignore_index=True
        )
        .query("strict_cell_type")
        .set_index("sig_id")
    )
    assert len(layout) == 584 and layout.index.is_unique
    gene = (
        pd.concat([tab("S2b"), tab("S12i")])
        .groupby("sig_id")
        .gene.agg(lambda v: list(dict.fromkeys(v)))
    )
    assert not layout.index.difference(gene.index).size
    keys = layout.index
    membership = np.array(list(itertools.product([0, 1], repeat=7)), dtype="float")
    coef = np.array(
        [
            [(1 if z else -1) / (7 * math.comb(6, int(row.sum() - z))) for z in row]
            for row in membership
        ]
    )
    assert np.linalg.norm(coef.sum(axis=0)) < 1e-10

    def contribution(x, g, bg):
        if len(g) < 2:
            return np.full(7, np.nan)
        a = x[:, g]
        mass = a.sum(0)
        if mass.sum() == 0:
            return np.full(7, np.nan)
        # Sum midrank increments against non-signature genes. The ranks within the panel have constant sum.
        v = membership @ a
        z = np.sort(mass)
        sc = (
            np.searchsorted(bg, v, side="right")
            + np.searchsorted(bg, v, side="left")
            - np.searchsorted(z, v, side="right")
            - np.searchsorted(z, v, side="left")
        ).mean(axis=1) / 2
        sh = (sc - sc[0]) @ coef
        assert sh.min() > -1e-6 and abs(sh.sum() - (sc[-1] - sc[0])) < 1e-6
        if sh.sum() <= 1e-10:
            return np.full(7, np.nan)
        return sh / sh.sum()

    policy = ["observed", "dash_fallback_each_gene", "shared_14796"]
    vals = np.full((len(policy), len(keys), len(M), 7), np.nan)
    sizes = np.full(vals.shape[:3], 0, dtype=np.int32)
    for ix, (k, (gi, counts, nt)) in enumerate(M.items()):
        assert gi.is_unique
        for shrink in [False, True]:
            x = counts if not shrink else counts[:, gi.get_indexer(G)]
            bg = np.sort(x.sum(axis=0))
            syms = G if shrink else gi
            idx = dict(zip(syms, range(len(syms))))
            saved = {}
            for row, key in enumerate(keys):
                gs = gene[key]
                for j in [2] if shrink else [0, 1]:
                    panel = gs
                    hit = [idx[g] for g in panel if g in idx]
                    if len(hit) < 2 or j == 1:
                        hit = [
                            idx[g] if g in idx else idx[g.replace(".", "-")]
                            for g in panel
                            if g in idx or g.replace(".", "-") in idx
                        ]
                    hit = tuple(sorted(set(hit)))
                    if hit not in saved:
                        saved[hit] = contribution(x, list(hit), bg)
                    vals[j, row, ix] = saved[hit]
                    sizes[j, row, ix] = len(hit)
        if ix % 8 == 0:
            print(ix, k, len(gi), flush=True)

    a = dict(
        data=vals,
        size=sizes,
        keys=np.asarray(keys, dtype=str),
        cancers=np.asarray([i[0] for i in M], dtype=str),
    )
    import warnings

    e = dest
    L = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
    cols = np.asarray(L[:6])
    k = a["keys"]
    v = a["data"]
    n = a["size"]
    c = a["cancers"]
    s = tab("S6").query("strict_cell_type").set_index("sig_id")
    x = tab("S12b").query("strict_cell_type").set_index("sig_id")
    assert np.array_equal(s.index, k[:460]) and np.array_equal(x.index, k[460:])
    P = pd.concat([s, x]).named_parent.to_numpy()
    M = len(P)

    def calc(z, par=P):
        med = np.nanmedian(z, axis=1)
        top = cols[np.nan_to_num(med[:, :6], nan=-1).argmax(1)]
        fin = np.isfinite(med[:, 0])
        t = med[np.arange(len(par)), [L.index(p) for p in par]]
        return fin, top, t, med

    z = v[0].copy()
    fin, top, t, mid = calc(z)
    raw = pd.concat([s, x])
    print(
        "ranking",
        len(raw),
        np.sum(raw.top_med_lineage == top),
        fin.sum(),
        np.nanmax(abs(raw.med_parent_shap_pct[:460].values - 100 * t[:460])),
        np.nanmax(abs(raw.med_parent_shap_pct[460:].values - 100 * t[460:])),
        flush=True,
    )
    print("mismatch", k[raw.top_med_lineage != top][:12])
    print("S6 n", np.sum(s.n_tumors != np.isfinite(z[:460, :, 0]).sum(1)))
    d = pd.DataFrame(
        {
            "sig_id": k,
            "source": np.where(np.arange(M) < 460, "S6", "S12b"),
            "parent": P,
            "library": s.library.reindex(k).fillna(x.paper_label.reindex(k)).values,
            "published_leader": raw.top_med_lineage.values,
            "recomputed_leader": top,
            "recomputed_pct": 100 * t,
            "n_used": np.isfinite(z[:, :, 0]).sum(1),
        }
    )
    for j, what in enumerate(["same_46", "dash_each", "shared_genes"]):
        f, y, u, m = calc(v[j])
        d[what + "_leader"] = np.where(f, y, "none")
        d[what + "_parent_share"] = u
        d[what + "_n"] = np.isfinite(v[j, :, :, 0]).sum(1)
        d[what + "_n_genes_median"] = np.median(n[j], axis=1)
        for label, sl in [("catalog", slice(None, 460)), ("external", slice(460, None))]:
            good = f[sl]
            def0 = P[sl]
            defined = d.same_46_leader.values[sl]
            print(
                label,
                what,
                "eval",
                good.sum(),
                "changed_n_genes",
                np.sum(np.any(n[j, sl] != n[0, sl], axis=1)),
                "leader change",
                np.sum((defined != y[sl]) & good),
                "fail",
                np.sum(good & (def0 != y[sl])),
                "binary change",
                np.sum(((defined != def0) != (y[sl] != def0)) & good),
                flush=True,
            )
    d.to_csv(e / "rank_check_584.csv", index=False)
    # Average available cancer-specific medians as in the original code, and report whether all four were available.
    g = np.unique(c)
    mat = v[0, :460, :, :6]
    ids = np.arange(460)
    pi = np.array([L.index(t) for t in P[:460]])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        bycohort = np.stack([np.nanmedian(mat[:, c == b, :], axis=1) for b in g], axis=1)
    eq = np.nanmean(bycohort, axis=1)
    u = np.nanmedian(mat, axis=1)
    un = cols[u.argmax(axis=1)]
    lead = cols[eq.argmax(axis=1)]
    out = pd.DataFrame(
        {
            "sig_id": k[:460],
            "parent": P[:460],
            "n_cancers": np.isfinite(bycohort[:, :, 0]).sum(1),
            "fail_unw46": un != P[:460],
            "fail_eq4": lead != P[:460],
            "par_shap_unw46": u[ids, pi],
            "par_shap_eq4": eq[ids, pi],
        }
    )
    published = tab("S6b").set_index("sig_id")
    derived = out.set_index("sig_id").loc[published.index]
    for key in ("fail_unw46", "fail_eq4", "par_shap_unw46", "par_shap_eq4"):
        np.testing.assert_allclose(published[key], derived[key], atol=1e-12)
    if (raw.top_med_lineage != top).any():
        raise ValueError("Unexpected leader in the shared tumor series")
    # Hierarchical sensitivity: stratify tumor resampling by observed cancer label; bootstrap 22 source libraries.
    ca = [np.flatnonzero(c == b) for b in g]
    libs = np.unique(s.library)
    G = s.library.to_numpy()[:, None] == libs
    ng = G.sum(axis=0)
    rng = np.random.default_rng(20261211)
    hist = []
    win = np.zeros(460)
    for i in range(2000):
        ii = np.concatenate([rng.choice(a, size=len(a), replace=True) for a in ca])
        med = np.nanmedian(mat[:, ii, :], axis=1)
        notpar = med.argmax(1) != pi
        win += notpar
        groups = rng.integers(0, len(libs), size=len(libs))
        hist.append(
            [
                notpar.mean(),
                ((un != P[:460]) @ G.astype(int))[groups].sum() / ng[groups].sum(),
                (notpar @ G.astype(int))[groups].sum() / ng[groups].sum(),
            ]
        )
    d0 = pd.DataFrame(hist, columns=["tumors", "libraries", "both"])
    print("boot", d0.quantile([0.025, 0.5, 0.975]).round(4))
    d0.to_csv(e / "catalog_bootstrap.csv", index=False)
    st = pd.DataFrame(
        {"sig_id": k[:460], "n_resamples": len(hist), "fail_proportion": win / len(hist)}
    )
    st.to_csv(e / "catalog_stability.csv", index=False)


if __name__ == "__main__":
    main()
