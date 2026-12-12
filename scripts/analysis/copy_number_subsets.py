"""Recompute within-cancer coupling with or without the discovery patients or tumor types."""

import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata


def main():
    p = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    t = Path(__file__).resolve().parents[2] / "manuscript/tables"
    tc = p / "data/tcga_pancan"

    def load(tag):
        return pd.read_csv(next(t.glob("*_" + tag + "_*")), sep="\t")

    def mat(tag):
        a = pd.read_csv(next(tc.glob("TCGA_PANCAN_" + tag + "*gz")), sep="\t", index_col=0)
        return a[~a.index.duplicated()]

    ref = load("S15g").set_index("sig_id")
    genes = load("S2b").groupby("sig_id").gene.agg(set)
    gistic = mat("Gistic")
    rna = mat("RNA")

    clin = pd.read_table(next(tc.glob("Survival*tsv"))).set_index("sample")[
        "cancer type abbreviation"
    ]
    overlap = {
        x.replace(".", "-")[:15]
        for x in pd.read_table(tc / "ecotyper_discovery_initial_state_assignment.txt").ID
    }
    people = {x[:12] for x in overlap}
    samps = [
        s
        for s in gistic
        if s in rna and s in clin and s.endswith("-01") and clin[s] not in {"LAML", "DLBC", "THYM"}
    ]
    ct = clin.loc[samps]
    ct = ct[ct.groupby(ct).transform("size") >= 50]
    inref = ct.index.isin(overlap)
    inpeople = ct.index.str[:12].isin(people)
    good = sorted(set(gistic.index) & set(rna.index))
    ids = {g: i for i, g in enumerate(good)}
    ix = [np.array([ids[g] for g in sorted(genes[x]) if g in ids]) for x in ref.index]
    assert sum(inref) == 5804 and len(ct) == 9234 and len(ix) == 69

    def spearman(a, b):
        a = rankdata(a, axis=1)
        b = rankdata(b, axis=1)
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))

    def z(a):
        sd = np.nanstd(a, axis=1, ddof=1, keepdims=True)
        return np.divide(
            a - np.nanmean(a, axis=1, keepdims=True),
            sd,
            out=np.full_like(a, np.nan),
            where=sd > 1e-12,
        )

    srows = []
    detail = []
    seed = np.random.default_rng(4112)

    def estimate(arm, cohort, minn=50):
        print(arm, len(cohort), cohort.nunique(), flush=True)
        rhos = []
        Ns = []
        K = []
        mix = []
        pergene = []
        for typ, keys in cohort.groupby(cohort, sort=True):
            n = len(keys)
            if n < minn:
                continue
            K.append(typ)
            Ns.append(n)
            r = z(rna.loc[good, keys.index].to_numpy(float))
            c = gistic.loc[good, keys.index].to_numpy(float)
            rs = np.array([np.nanmean(r[i], axis=0) for i in ix])
            cs = np.array([np.nanmean(c[i], axis=0) for i in ix])
            assert np.isfinite(rs).all() and np.isfinite(cs).all()
            rho = spearman(rs, cs)
            assert np.isfinite(rho).all()
            rhos.append(rho)
            for sid, val in zip(ref.index, rho):
                detail.append((arm, typ, n, sid, val))
            if arm in ("full", "no_discovery_people"):
                # Orthogonal diagnostic. Match CN to the other 68 states at fixed RNA.
                def scale(z):
                    a = rankdata(z, axis=1)
                    a -= a.mean(1, keepdims=True)
                    return a / np.linalg.norm(a, axis=1, keepdims=True)

                table = scale(rs) @ scale(cs).T
                mix.append(table)
                with np.errstate(invalid="ignore"):
                    pergene.append(spearman(r, c))
        a = np.array(rhos)
        med = np.median(a, axis=0)
        rank = rankdata(-med, method="min")
        if arm.startswith("full"):
            print("max error against S15g", abs(med - ref.TCGA_withinCancer_cisCN_med).max())
        if arm == "discovery":
            print("max error against S15g overlap", abs(med - ref.TCGA_Disc5804_cisCN_med).max())
        print(sum(Ns), len(K), K)
        loo = np.array(
            [
                rankdata(-np.median(np.delete(a, i, axis=0), axis=0), method="min")
                for i in range(len(a))
            ]
        )
        # Resample cancer types jointly. Stability frequencies, not p-values.
        boot = np.median(a[seed.integers(0, len(K), (5000, len(K)))], axis=1)
        ranks = rankdata(-boot, axis=1, method="min")
        ce7immune = (ref.Ecotype.eq("CE7") & ref.named_parent.ne("stroma")).values
        joint = np.mean((ranks[:, ce7immune] <= 3).all(axis=1))
        if mix:
            grid = np.median(np.array(mix), axis=0)
            m_rank = rankdata(-grid, axis=1, method="min").diagonal()
            pgn = np.nanmedian(np.array(pergene), axis=0)
            pg = np.array([np.nanmedian(pgn[i]) for i in ix])
            pg_rank = rankdata(-pg, method="min")
        for j, sid in enumerate(ref.index):
            vals = [
                arm,
                sid,
                ref.loc[sid, "Ecotype"],
                len(K),
                sum(Ns),
                len(ix[j]),
                med[j],
                int(rank[j]),
                (a[:, j] > 0).sum(),
                loo[:, j].min(),
                loo[:, j].max(),
                round(joint, 5),
                np.quantile(boot[:, j], 0.025),
                np.quantile(boot[:, j], 0.975),
            ]
            if mix:
                vals.extend([m_rank[j], np.delete(grid[j], j).max(), pg[j], pg_rank[j]])
            if vals[2] == "CE7":
                print(vals, flush=True)
            srows.append(vals)

    estimate("full", ct)
    estimate("discovery", ct[inref])
    estimate("no_discovery_samples", ct[~inref])
    estimate("no_discovery_people", ct[~inpeople])
    estimate("no_discovery_tumor_types", ct[~ct.isin(set(ct[inref]))])
    print("shared patients after removing discovery specimen", sum(~inref & inpeople))
    pd.DataFrame(
        srows,
        columns="arm state CE n_cancers n_tumors n_genes median_rho rank n_positive min_rank_delete1 max_rank_delete1 freq_3_immune_top3_resample_cancers rho025 rho975 matched_CN_rank_for_fixed_RNA best_unmatched_CN_rho median_genewise_rho genewise_rank".split(),
    ).to_csv(out / "CE7_stress.csv", index=False)
    pd.DataFrame(detail, columns=["arm", "type", "n", "state", "rho"]).to_csv(
        out / "CE7_by_type.csv", index=False
    )
    ct.groupby([ct, inref, inpeople]).size().to_csv(
        out / "CE7_cancer_input.csv", index_label=["TCGA", "discovery_sample", "discovery_patient"]
    )


if __name__ == "__main__":
    main()
