"""Evaluate the cortex catalog against nuclear, whole and cytoplasmic libraries.

The source grades use the fixed background. A second calculation reranks
the full genome. Expression weights omit the tested donor. Report microscopy
comparisons separately from the single-nucleus counts."""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

# Prefer installed echoaudit; fall back to local echoaudit_pkg/src cleanly
for _cand in (
    ROOT / "echoaudit_pkg" / "src",
    Path(__file__).resolve().parents[2] / "echoaudit_pkg" / "src",
):
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break

from echoaudit.metrics import exact_shapley_shares
from echoaudit.probabilistic import compute_mass_action_posterior, score_probabilistic_signature

D = ROOT / "temp" / "data" / "brain_dlpfc"
OUT_RES = ROOT / "results" / "v9_brain_dlpfc"
T_DIR = OUT_RES / "tables"

BRAIN7 = ["Excit", "Inhib", "Oligo", "Astro", "OPC", "Micro", "EndoMural"]
L7_IDX = {c: i for i, c in enumerate(BRAIN7)}
RNASCOPE_MAP = {
    "Excit": "Excit",
    "Inhib": "Inhib",
    "Astro": "Astro",
    "Micro": "Micro",
    "EndoMural": "EndoMural",
    "Oligo": "OligoOPC",
    "OPC": "OligoOPC",
}
PILOT_ROUND1 = {"Br2720_mid", "Br6432_ant", "Br6471_ant"}


def compute_exact_7comp_shapley_canonical(
    mat_7xG: np.ndarray, sig_gene_idxs: list[np.ndarray]
) -> np.ndarray:
    """Canonical monotonic fixed-background 2^7 UCell Shapley attribution via echoaudit.metrics.exact_shapley_shares.
    Matches the oncology 46-tumor and 54-unseen-tumor Shapley algorithm identically (non-signature genes held fixed
    at full-tissue totals; zero negative clipping; fail-closed NaN for empty gene sets).
    """
    L = mat_7xG.shape[0]
    out = np.full((len(sig_gene_idxs), L), np.nan, dtype=np.float64)
    for si, gidx in enumerate(sig_gene_idxs):
        if len(gidx) == 0:
            continue
        sh = exact_shapley_shares(mat_7xG, gidx)
        if np.all(np.isfinite(sh)):
            out[si] = 100.0 * sh
    return out


def compute_exact_7comp_shapley_rerank_sensitivity(
    mat_7xG: np.ndarray, sig_gene_idxs: list[np.ndarray]
) -> np.ndarray:
    """Sensitivity comparator: full-genome coalition re-ranking UCell Shapley (negative contributions clipped)."""
    L, G = mat_7xG.shape
    n_coal = 1 << L
    v_mat = np.zeros((len(sig_gene_idxs), n_coal), dtype=np.float64)
    for mask in range(1, n_coal):
        bits = [i for i in range(L) if (mask >> i) & 1]
        vec = mat_7xG[bits].sum(axis=0)
        rk = rankdata(vec, method="average")
        rk_norm = (rk - 0.5) / float(G)
        for si, gidx in enumerate(sig_gene_idxs):
            if len(gidx) > 0:
                v_mat[si, mask] = float(rk_norm[gidx].mean())

    fact = [1, 1, 2, 6, 24, 120, 720, 5040]
    shap = np.zeros((len(sig_gene_idxs), L), dtype=np.float64)
    for i in range(L):
        bit = 1 << i
        for mask in range(n_coal):
            if mask & bit:
                continue
            k = mask.bit_count()
            w = (fact[k] * fact[L - k - 1]) / float(fact[L])
            shap[:, i] += w * (v_mat[:, mask | bit] - v_mat[:, mask])

    pos = np.maximum(shap, 0.0)
    s_tot = pos.sum(axis=1, keepdims=True)
    out = np.full((len(sig_gene_idxs), L), np.nan, dtype=np.float64)
    for si, gidx in enumerate(sig_gene_idxs):
        if len(gidx) > 0 and s_tot[si, 0] > 1e-12:
            out[si] = 100.0 * pos[si] / s_tot[si, 0]
    return out


def build_brain_ref_table(
    sample_mats: dict[str, np.ndarray],
    train_samples: list[str],
    gene_names: list[str],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Build strictly out-of-donor brain compartment CPM & MolShare reference table (zero DepMap)."""
    G = len(gene_names)
    L = len(BRAIN7)
    cpm_list = np.zeros((len(train_samples), L, G), dtype=np.float64)
    frac_list = np.zeros((len(train_samples), L), dtype=np.float64)

    for si, smp in enumerate(train_samples):
        m = sample_mats[smp]
        libs = m.sum(axis=1)
        tot = float(libs.sum())
        frac_list[si] = libs / max(tot, 1.0)
        cpm_list[si] = (m / np.maximum(libs[:, None], 1.0)) * 1e6

    med_cpm = np.median(cpm_list, axis=0)
    med_f = np.median(frac_list, axis=0)
    med_f = med_f / med_f.sum()
    f_dict = {BRAIN7[k]: float(med_f[k]) for k in range(L)}

    mass = med_f[:, None] * med_cpm
    mass_tot = np.maximum(mass.sum(axis=0, keepdims=True), 1e-12)
    mol_share = mass / mass_tot

    data = {"gene": gene_names}
    for k, ln in enumerate(BRAIN7):
        data[f"CPM_{ln}"] = med_cpm[k]
        data[f"MolShare_{ln}"] = mol_share[k]
        oth_f = np.delete(med_f, k)
        oth_cpm = np.delete(med_cpm, k, axis=0)
        mu_oth = (oth_f[:, None] * oth_cpm).sum(axis=0) / max(float(oth_f.sum()), 1e-12)
        data[f"R_{ln}"] = (med_cpm[k] + 0.5) / (mu_oth + 0.5)

    return pd.DataFrame(data).set_index("gene"), f_dict


def get_brain_generic_parent_markers(ref_df: pd.DataFrame, top_n: int = 10) -> dict[str, list[str]]:
    out = {}
    for ln in BRAIN7:
        mol_thr = 0.25 if ln in ("Micro", "EndoMural", "OPC") else 0.40
        sub = ref_df[
            (ref_df[f"CPM_{ln}"] >= 5.0) & (ref_df[f"MolShare_{ln}"] >= mol_thr)
        ].sort_values(f"R_{ln}", ascending=False)
        if len(sub) < top_n:
            sub = ref_df[ref_df[f"CPM_{ln}"] >= 2.0].sort_values(f"R_{ln}", ascending=False)
        out[ln] = sub.index[:top_n].astype(str).tolist()
    return out


def grade_brain_signature(par_shap: float, top_comp: str, named_parent: str) -> str:
    if top_comp != named_parent:
        return "Grade_C"
    if par_shap >= 30.0:
        return "Grade_A"
    return "Grade_B"


def zscore_sig(expr_df: pd.DataFrame, genes: list[str]) -> pd.Series:
    avail = [g for g in genes if g in expr_df.index]
    if not avail:
        return pd.Series(np.nan, index=expr_df.columns, dtype=np.float64)
    sub = expr_df.loc[avail].to_numpy(dtype=np.float64)
    mu = sub.mean(axis=1, keepdims=True)
    sd = sub.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    z = (sub - mu) / sd
    return pd.Series(z.mean(axis=0), index=expr_df.columns, dtype=np.float64)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return float("nan")
    return float(spearmanr(x[m], y[m]).statistic)


def masked_row_spearman(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Fast NaN-safe per-row Spearman correlation across columns (C-vectorized on finite rows)."""
    n_rows = X.shape[0]
    out = np.full(n_rows, np.nan, dtype=np.float64)
    fin_row = np.all(np.isfinite(X) & np.isfinite(Y), axis=1)
    if np.any(fin_row) and X.shape[1] >= 5:
        xf = X[fin_row]
        yf = Y[fin_row]
        rx = rankdata(xf, axis=1)
        ry = rankdata(yf, axis=1)
        rx -= rx.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        den = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
        num = np.sum(rx * ry, axis=1)
        out[fin_row] = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), np.nan)
    for i in np.flatnonzero(~fin_row):
        xi = X[i]
        yi = Y[i]
        m = np.isfinite(xi) & np.isfinite(yi)
        if m.sum() >= 5:
            xm = xi[m]
            ym = yi[m]
            if np.std(xm) > 1e-12 and np.std(ym) > 1e-12:
                rx = rankdata(xm)
                ry = rankdata(ym)
                rx -= rx.mean()
                ry -= ry.mean()
                den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
                if den > 1e-12:
                    out[i] = float((rx * ry).sum() / den)
    return out


def main():
    T_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("Prefrontal cortex assays")

    # Load curated 215 published human brain signatures
    cat = pd.read_table(D / "brain_signatures_curated.tsv")
    sig_ids = cat["sig_id"].tolist()
    sig_genes_map = {r.sig_id: [g for g in str(r.genes).split(";") if g] for r in cat.itertuples()}
    n_sigs = len(sig_ids)
    print(
        f"Loaded {n_sigs} verbatim published human brain signatures across {cat['library'].nunique()} libraries."
    )

    # Load aggregated DLPFC snRNA-seq UMI matrix (36,601 genes x 151 Sample|CT groups)
    npz = np.load(D / "dlpfc_snrna_pseudobulk_exact.npz", allow_pickle=True)
    df_sn_tmp = pd.DataFrame(npz["umi_counts"], columns=[str(g) for g in npz["groups"]])
    df_sn_tmp["symbol"] = [str(s) for s in npz["symbols"]]
    df_sn_tmp = df_sn_tmp[
        df_sn_tmp["symbol"].notna() & (df_sn_tmp["symbol"] != "") & (df_sn_tmp["symbol"] != "nan")
    ]
    df_sn = df_sn_tmp.groupby("symbol", sort=True).sum()
    sn_genes = df_sn.index.tolist()
    sn_g2i = {g: i for i, g in enumerate(sn_genes)}

    meta = pd.read_table(D / "sce_cell_metadata.tsv.gz")
    samples_sn = sorted(meta["Sample"].unique())
    sample_to_donor = meta.groupby("Sample")["BrNum"].first().to_dict()
    donors_all = sorted(meta["BrNum"].unique())

    non_amb = meta[meta["cellType_broad_hc"].isin(BRAIN7)]
    nuc_counts = (
        non_amb.groupby(["Sample", "cellType_broad_hc"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=BRAIN7, fill_value=0)
    )
    np_df = nuc_counts.div(nuc_counts.sum(axis=1), axis=0)

    sample_mats = {}
    sample_tx_fracs = {}
    pb_cols = {}
    for smp in samples_sn:
        m = np.zeros((len(BRAIN7), len(sn_genes)), dtype=np.float64)
        for k, ct in enumerate(BRAIN7):
            col = f"{smp}|{ct}"
            if col in df_sn.columns:
                m[k] = df_sn[col].to_numpy(dtype=np.float64)
        sample_mats[smp] = m
        libs = m.sum(axis=1)
        sample_tx_fracs[smp] = {
            BRAIN7[k]: float(libs[k] / max(libs.sum(), 1.0)) for k in range(len(BRAIN7))
        }
        pb_cols[smp] = m.sum(axis=0)
    tx_df = pd.DataFrame(sample_tx_fracs).T
    pb_df = pd.DataFrame(pb_cols, index=sn_genes)
    pb_log = np.log2(pb_df.div(np.maximum(pb_df.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)

    print("\nCompartment abundances in 19 cortex blocks")
    for ct in BRAIN7:
        mf = float(tx_df[ct].median())
        mn = float(np_df[ct].median())
        req_R = (1.0 - mf) / max(mf, 1e-9)
        print(
            f"  {ct:10s} | median transcript f = {100 * mf:5.2f}% (req R > {req_R:5.1f}x) | median nucleus % = {100 * mn:5.2f}%"
        )

    # test (i) & (ii): Canonical fixed-background 2^7 Shapley (matching oncology identically!) + re-ranking sensitivity
    sig_gidxs = [
        np.array([sn_g2i[g] for g in sig_genes_map[sid] if g in sn_g2i], dtype=np.int64)
        for sid in sig_ids
    ]
    n_blks = len(samples_sn)
    shap_all = np.full((n_blks, n_sigs, len(BRAIN7)), np.nan, dtype=np.float64)
    shap_rerank_all = np.full((n_blks, n_sigs, len(BRAIN7)), np.nan, dtype=np.float64)
    smol_all = np.full((n_blks, n_sigs), np.nan, dtype=np.float64)
    f_all = np.full((n_blks, n_sigs), np.nan, dtype=np.float64)
    R_all = np.full((n_blks, n_sigs), np.nan, dtype=np.float64)
    rk1_shap_all = np.zeros((n_blks, n_sigs), dtype=bool)

    for bi, smp in enumerate(samples_sn):
        m = sample_mats[smp]
        shap_b = compute_exact_7comp_shapley_canonical(m, sig_gidxs)
        shap_all[bi] = shap_b
        shap_rerank_all[bi] = compute_exact_7comp_shapley_rerank_sensitivity(m, sig_gidxs)
        libs = m.sum(axis=1)
        tot_lib = float(libs.sum())
        cpm_b = (m / np.maximum(libs[:, None], 1.0)) * 1e6
        for si in range(n_sigs):
            par = cat.iloc[si]["named_parent"]
            pi = L7_IDX[par]
            gidx = sig_gidxs[si]
            if len(gidx) == 0 or not np.all(np.isfinite(shap_b[si])):
                continue
            rk1_shap_all[bi, si] = int(np.argmax(shap_b[si])) == pi
            comp_umi = m[:, gidx].sum(axis=1)
            smol_all[bi, si] = comp_umi[pi] / max(float(comp_umi.sum()), 1e-12)
            f_all[bi, si] = float(libs[pi] / max(tot_lib, 1.0))
            mu_p = float(cpm_b[pi, gidx].mean())
            mu_oth = (
                ((float(comp_umi.sum() - comp_umi[pi])) / max(float(tot_lib - libs[pi]), 1.0))
                * 1e6
                / max(len(gidx), 1)
            )
            R_all[bi, si] = mu_p / max(mu_oth, 1e-9)

    med_shap = np.nanmedian(shap_all, axis=0)
    med_shap_rr = np.nanmedian(shap_rerank_all, axis=0)
    s13a_rows = []
    for si, row in enumerate(cat.itertuples()):
        par = row.named_parent
        pi = L7_IDX[par]
        n_matched = len(sig_gidxs[si])
        if n_matched == 0 or not np.all(np.isfinite(med_shap[si])):
            s13a_rows.append(
                dict(
                    sig_id=row.sig_id,
                    library=row.library,
                    design_class=row.design_class,
                    named_parent=par,
                    n_genes=row.n_genes,
                    n_genes_in_snRNA=n_matched,
                    med_parent_Shapley_pct=np.nan,
                    top_Shapley_compartment="UNMAPPED",
                    top_Shapley_pct=np.nan,
                    Shapley_rank1=np.nan,
                    rerank_Shapley_rank1=np.nan,
                    med_parent_MolShare=np.nan,
                    med_parent_f=np.nan,
                    med_parent_R=np.nan,
                    passes_R_gt_1mf_over_f=False,
                    Brain_Grade="UNMAPPED",
                    citation=row.citation,
                    doi_or_pmid=row.doi_or_pmid,
                    provenance=row.provenance,
                )
            )
            continue
        top_i = int(np.argmax(med_shap[si]))
        top_comp = BRAIN7[top_i]
        par_shap = float(med_shap[si, pi])
        top_shap = float(med_shap[si, top_i])
        rr_rk1 = (
            bool(int(np.argmax(med_shap_rr[si])) == pi)
            if np.all(np.isfinite(med_shap_rr[si]))
            else False
        )
        grade = grade_brain_signature(par_shap, top_comp, par)
        med_smol = float(np.nanmedian(smol_all[:, si]))
        med_f = float(np.nanmedian(f_all[:, si]))
        med_R = float(np.nanmedian(R_all[:, si]))
        s13a_rows.append(
            dict(
                sig_id=row.sig_id,
                library=row.library,
                design_class=row.design_class,
                named_parent=par,
                n_genes=row.n_genes,
                n_genes_in_snRNA=n_matched,
                med_parent_Shapley_pct=round(par_shap, 2),
                top_Shapley_compartment=top_comp,
                top_Shapley_pct=round(top_shap, 2),
                Shapley_rank1=(top_comp == par),
                rerank_Shapley_rank1=rr_rk1,
                med_parent_MolShare=round(med_smol, 4),
                med_parent_f=round(med_f, 4),
                med_parent_R=round(med_R, 2),
                passes_R_gt_1mf_over_f=(med_smol > 0.50),
                Brain_Grade=grade,
                citation=row.citation,
                doi_or_pmid=row.doi_or_pmid,
                provenance=row.provenance,
            )
        )
    df_13a = pd.DataFrame(s13a_rows)

    gt50 = df_13a["med_parent_MolShare"] > 0.50
    gt50_non_exc = gt50 & (df_13a["named_parent"] != "Excit")
    pair_gt50 = np.isfinite(smol_all) & (smol_all > 0.50)
    print("\nMolecular majority in cortex")
    print(f"  Zero-matched signatures: {(df_13a['n_genes_in_snRNA'] == 0).sum()}/215")
    print(
        f"  All 7 compartments, S_mol > 0.50 (R > (1-f)/f) PPV: {int(df_13a.loc[gt50, 'Shapley_rank1'].sum())}/{int(gt50.sum())} = {100 * df_13a.loc[gt50, 'Shapley_rank1'].mean():.1f}%"
    )
    print(
        f"  Non-dominant compartments (f < 50%, R > (1-f)/f):   {int(df_13a.loc[gt50_non_exc, 'Shapley_rank1'].sum())}/{int(gt50_non_exc.sum())} = {100 * df_13a.loc[gt50_non_exc, 'Shapley_rank1'].mean():.1f}%"
    )
    print(
        f"  Block x Sig pairs S_mol > 0.50 PPV:                 {int(rk1_shap_all[pair_gt50].sum())}/{int(pair_gt50.sum())} = {100 * rk1_shap_all[pair_gt50].mean():.1f}%"
    )
    print(
        f"  Canonical Fixed-BG Fail rate: {(df_13a['Brain_Grade'] == 'Grade_C').sum()}/{len(df_13a)} ({100 * (df_13a['Brain_Grade'] == 'Grade_C').mean():.1f}%) | Re-rank sensitivity Fail rate: {(~df_13a['rerank_Shapley_rank1']).sum()}/{len(df_13a)} ({100 * (~df_13a['rerank_Shapley_rank1']).mean():.1f}%)"
    )

    # Also check round2-5 (non-pilot 16 blocks) grade agreement
    clean_idx = [samples_sn.index(s) for s in samples_sn if s not in PILOT_ROUND1]
    med_sh_clean = np.nanmedian(shap_all[clean_idx], axis=0)
    g_clean = [
        grade_brain_signature(
            float(med_sh_clean[si, L7_IDX[cat.iloc[si]["named_parent"]]]),
            BRAIN7[int(np.argmax(med_sh_clean[si]))],
            cat.iloc[si]["named_parent"],
        )
        for si in range(n_sigs)
    ]
    print(
        f"  Grade agreement all-19 blocks vs non-pilot 16 blocks: {100 * np.mean([a == b for a, b in zip(df_13a['Brain_Grade'], g_clean)]):.1f}% (fail rate: {100 * (df_13a['Brain_Grade'] == 'Grade_C').mean():.1f}% vs {100 * np.mean([g == 'Grade_C' for g in g_clean]):.1f}%)"
    )

    # Estimate weights from other donors. DepMap is omitted for cortex.
    rse_cd = pd.read_table(D / "rse_gene_coldata.tsv")
    rse_cnt = pd.read_table(D / "rse_gene_counts.tsv.gz")
    scols = [c for c in rse_cnt.columns if c not in ("ensembl_id", "symbol")]
    rse_cnt = rse_cnt[
        rse_cnt["symbol"].notna() & (rse_cnt["symbol"] != "") & (rse_cnt["symbol"] != "nan")
    ]
    rse_sym = rse_cnt.groupby("symbol", sort=True)[scols].sum()
    rse_log = np.log2(rse_sym.div(np.maximum(rse_sym.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)

    rnascope = pd.read_table(D / "RNAScope_prop.tsv")
    rna_p = rnascope[rnascope["cell_type"] != "Other"].pivot_table(
        index="Sample", columns="cell_type", values="prop", aggfunc="mean"
    )
    rna_p_hi = rnascope[
        (rnascope["cell_type"] != "Other") & (rnascope["Confidence"] == "High")
    ].pivot_table(index="Sample", columns="cell_type", values="prop", aggfunc="mean")

    paired_sn_blocks = sorted(set(rse_cd["Sample"]) & set(samples_sn))
    paired_if_blocks = sorted(set(rse_cd["Sample"]) & set(rna_p.index))
    donor_info = sorted(
        [
            (
                dn,
                sum(sample_to_donor[s] == dn for s in paired_sn_blocks),
                sum(sample_to_donor[s] == dn for s in paired_if_blocks),
            )
            for dn in donors_all
        ],
        key=lambda x: (-x[2], -x[1], x[0]),
    )
    fold1_donors = sorted([donor_info[i][0] for i in range(0, len(donor_info), 2)])
    fold2_donors = sorted([donor_info[i][0] for i in range(1, len(donor_info), 2)])

    lodo_weights, lodo_generic = {}, {}
    for dn in donors_all:
        tr_smps = [s for s in samples_sn if sample_to_donor[s] != dn]
        ref_tr, f_tr = build_brain_ref_table(sample_mats, tr_smps, sn_genes)
        lodo_weights[dn] = {
            par: compute_mass_action_posterior(
                ref_tr,
                par,
                compartment_fractions=f_tr,
                lineages=BRAIN7,
                pseudocount_cpm=0.5,
                detection_scale_cpm=1.0,
            )
            for par in BRAIN7
        }
        lodo_generic[dn] = get_brain_generic_parent_markers(ref_tr, top_n=10)

    fold_refs = {}
    for fname, test_dns in [("Fold1_Test", fold1_donors), ("Fold2_Test", fold2_donors)]:
        tr_smps = [s for s in samples_sn if sample_to_donor[s] not in test_dns]
        ref_tr, f_tr = build_brain_ref_table(sample_mats, tr_smps, sn_genes)
        w_map = {
            par: compute_mass_action_posterior(
                ref_tr,
                par,
                compartment_fractions=f_tr,
                lineages=BRAIN7,
                pseudocount_cpm=0.5,
                detection_scale_cpm=1.0,
            )
            for par in BRAIN7
        }
        tr_idx = [samples_sn.index(s) for s in tr_smps]
        med_sh_tr = np.median(shap_all[tr_idx], axis=0)
        g_map = {
            sid: grade_brain_signature(
                float(med_sh_tr[si, L7_IDX[cat.iloc[si]["named_parent"]]]),
                BRAIN7[int(np.argmax(med_sh_tr[si]))],
                cat.iloc[si]["named_parent"],
            )
            for si, sid in enumerate(sig_ids)
        }
        fold_refs[fname] = (
            test_dns,
            w_map,
            get_brain_generic_parent_markers(ref_tr, top_n=10),
            g_map,
        )

    agree_f12 = np.mean(
        [fold_refs["Fold1_Test"][3][s] == fold_refs["Fold2_Test"][3][s] for s in sig_ids]
    )
    print(f"  2-fold 5-vs-5 disjoint donor grade reproducibility: {100 * agree_f12:.1f}%")

    # Assay standardization uses every sample. Weight estimation and marker selection exclude each donor.
    def score_expr_lodo(expr_df: pd.DataFrame, heldout=False):
        smps = list(expr_df.columns)
        donors = [sample_to_donor[s] for s in smps]
        mu = expr_df.mean(axis=1)
        sd = expr_df.std(axis=1).replace(0, 1.0)
        z_mat = expr_df.sub(mu, axis=0).div(sd, axis=0)

        if heldout:
            for dn in set(donors):
                mask = np.array(donors) == dn
                base = expr_df.loc[:, ~mask]
                z_mat.loc[:, mask] = (
                    expr_df.loc[:, mask]
                    .sub(base.mean(axis=1), axis=0)
                    .div(base.std(axis=1).replace(0, 1.0), axis=0)
                )
        gen_scores = {}
        for par in BRAIN7:
            vals = []
            for smp, dn in zip(smps, donors):
                gt = [g for g in lodo_generic[dn][par] if g in z_mat.index]
                vals.append(float(z_mat.loc[gt, smp].mean()) if gt else np.nan)
            gen_scores[par] = pd.Series(vals, index=smps, dtype=np.float64)

        raw_s, prob_s, neff_m, ew_m = {}, {}, {}, {}
        for row in cat.itertuples():
            sid, par = row.sig_id, row.named_parent
            gs = [g for g in sig_genes_map[sid] if g in z_mat.index]
            if len(gs) < 2:
                raw_s[sid] = pd.Series(np.nan, index=smps)
                prob_s[sid] = pd.Series(np.nan, index=smps)
                neff_m[sid] = np.nan
                ew_m[sid] = np.nan
                continue
            raw_s[sid] = z_mat.loc[gs].mean(axis=0)
            p_vals, neffs, ews = [], [], []
            for smp, dn in zip(smps, donors):
                w_ser = lodo_weights[dn][par]
                wr = np.clip(
                    np.nan_to_num([float(w_ser.get(g, 0.0)) for g in gs], nan=0.0), 0.0, 1.0
                )
                wp = wr**2
                wn = wp / wp.sum() if wp.sum() > 1e-12 else np.ones_like(wp) / len(wp)
                p_vals.append(float(np.dot(wn, z_mat.loc[gs, smp].to_numpy(dtype=np.float64))))
                neffs.append(float(1.0 / np.maximum(np.sum(wn**2), 1e-12)))
                ews.append(float(np.mean(wr)))
            prob_s[sid] = pd.Series(p_vals, index=smps, dtype=np.float64)
            neff_m[sid] = float(np.median(neffs))
            ew_m[sid] = float(np.median(ews))
        return raw_s, prob_s, gen_scores, neff_m, ew_m

    def score_expr_2fold(expr_df: pd.DataFrame, target_props: pd.DataFrame, map_to_if: bool):
        fold_corrs = {sid: {"raw": [], "prob": [], "gen": []} for sid in sig_ids}
        for fname, (test_dns, w_map, gen_map, _) in fold_refs.items():
            smps = [
                s
                for s in expr_df.columns
                if sample_to_donor[s] in test_dns and s in target_props.index
            ]
            if len(smps) < 5:
                continue
            sub_e = expr_df[smps]
            gen_s = {par: zscore_sig(sub_e, gen_map[par]) for par in BRAIN7}
            for row in cat.itertuples():
                sid, par = row.sig_id, row.named_parent
                t_col = RNASCOPE_MAP[par] if map_to_if else par
                if t_col not in target_props.columns:
                    continue
                y = target_props.loc[smps, t_col].to_numpy(dtype=np.float64)
                sr = zscore_sig(sub_e, sig_genes_map[sid])
                sp, _ = score_probabilistic_signature(
                    sub_e, sig_genes_map[sid], w_map[par], gamma=2.0
                )
                fold_corrs[sid]["raw"].append(safe_spearman(sr.to_numpy(), y))
                fold_corrs[sid]["prob"].append(safe_spearman(sp.to_numpy(), y))
                fold_corrs[sid]["gen"].append(safe_spearman(gen_s[par].to_numpy(), y))
        return fold_corrs

    # Evaluate ALL 7 assay tables: snRNA_Pseudobulk + all 6 Real Bulk protocols in EH9625
    assay_specs = [("snRNA_Pseudobulk", "Pseudobulk", pb_log[samples_sn])]
    for proto, grp_lbl in [
        ("polyA_Nuc", "Nuclear_RealBulk"),
        ("RiboZeroGold_Nuc", "Nuclear_RealBulk"),
        ("polyA_Bulk", "WholeTissue_RealBulk"),
        ("RiboZeroGold_Bulk", "WholeTissue_RealBulk"),
        ("polyA_Cyto", "Cytoplasmic_RealBulk"),
        ("RiboZeroGold_Cyto", "Cytoplasmic_RealBulk"),
    ]:
        scd = rse_cd[
            (rse_cd["library_combo"] == proto) & (rse_cd["Sample"].isin(samples_sn))
        ].copy()
        ex = rse_log[scd["SAMPLE_ID"].tolist()].copy()
        ex.columns = scd["Sample"].tolist()
        assay_specs.append((proto, grp_lbl, ex))

    C = {}
    C["ids"] = np.asarray(sig_ids, dtype=str)
    C["grades"] = np.asarray(df_13a.set_index("sig_id").loc[sig_ids, "Brain_Grade"], dtype=str)
    parents = cat.set_index("sig_id").loc[sig_ids, "named_parent"].to_list()
    C["parent"] = np.asarray(parents, dtype=str)
    C["target"] = np.asarray([RNASCOPE_MAP[par] for par in parents], dtype=str)
    for proto, g, expr in assay_specs:
        if g != "Nuclear_RealBulk":
            continue
        lab = proto.split("_")[0]
        common = [a for a in expr.columns if a in rna_p.index]
        C[lab + "_donors"] = np.asarray([sample_to_donor[j] for j in common], dtype=str)
        C[lab + "_blocks"] = np.asarray(common, dtype=str)
        C[lab + "_y"] = np.array(
            [rna_p.loc[common, RNASCOPE_MAP[par]].values for par in parents], dtype=float
        )
        for heldout in [False, True]:
            raw, prob, gen, nf, ew = score_expr_lodo(expr, heldout=heldout)
            C[lab + "_" + str(int(heldout))] = np.array(
                [[D[sid].loc[common].values for sid in sig_ids] for D in [raw, prob]]
                + [[gen[par].loc[common].values for par in parents]],
                dtype=float,
            )
        print(
            lab,
            len(expr.columns),
            len(common),
            len(set(C[lab + "_donors"])),
            np.unique(np.isfinite(C[lab + "_y"]).sum(axis=1)),
            flush=True,
        )
    np.savez_compressed(OUT_RES / "nuclear_scores.npz", **C)

    s13b_rows = []
    cache = {}
    for proto, grp_lbl, expr_df in assay_specs:
        raw_s, prob_s, gen_s, neff_m, ew_m = score_expr_lodo(expr_df)
        cache[proto] = (expr_df, raw_s, prob_s, gen_s, neff_m, ew_m)
        smps_sn = [s for s in expr_df.columns if s in np_df.index]
        smps_if = [s for s in expr_df.columns if s in rna_p.index]
        smps_if_hi = [s for s in expr_df.columns if s in rna_p_hi.index]
        f2_sn = (
            score_expr_2fold(expr_df, np_df, False)
            if grp_lbl in ("Pseudobulk", "Nuclear_RealBulk", "WholeTissue_RealBulk")
            else None
        )
        f2_if = (
            score_expr_2fold(expr_df, rna_p, True)
            if grp_lbl in ("Nuclear_RealBulk", "WholeTissue_RealBulk")
            else None
        )

        for row in df_13a.itertuples():
            sid, par = row.sig_id, row.named_parent
            if_col = RNASCOPE_MAP[par]
            y_nuc = np_df.loc[smps_sn, par].to_numpy(dtype=np.float64)
            y_tx = tx_df.loc[smps_sn, par].to_numpy(dtype=np.float64)
            y_if = rna_p.loc[smps_if, if_col].to_numpy(dtype=np.float64)
            y_if_hi = (
                rna_p_hi.loc[smps_if_hi, if_col].to_numpy(dtype=np.float64)
                if if_col in rna_p_hi.columns
                else np.array([])
            )

            s13b_rows.append(
                dict(
                    protocol=proto,
                    assay_group=grp_lbl,
                    sig_id=sid,
                    library=row.library,
                    design_class=row.design_class,
                    named_parent=par,
                    rnascope_target=if_col,
                    Brain_Grade=row.Brain_Grade,
                    n_blocks_sn=len(smps_sn),
                    n_blocks_if=int(np.isfinite(y_if).sum()),
                    snRNA_nuc_Raw=safe_spearman(raw_s[sid].loc[smps_sn].to_numpy(), y_nuc),
                    snRNA_nuc_Prob2=safe_spearman(prob_s[sid].loc[smps_sn].to_numpy(), y_nuc),
                    snRNA_nuc_Generic=safe_spearman(gen_s[par].loc[smps_sn].to_numpy(), y_nuc),
                    snRNA_tx_Raw=safe_spearman(raw_s[sid].loc[smps_sn].to_numpy(), y_tx),
                    snRNA_tx_Prob2=safe_spearman(prob_s[sid].loc[smps_sn].to_numpy(), y_tx),
                    snRNA_tx_Generic=safe_spearman(gen_s[par].loc[smps_sn].to_numpy(), y_tx),
                    RNAScope_Raw=safe_spearman(raw_s[sid].loc[smps_if].to_numpy(), y_if),
                    RNAScope_Prob2=safe_spearman(prob_s[sid].loc[smps_if].to_numpy(), y_if),
                    RNAScope_Generic=safe_spearman(gen_s[par].loc[smps_if].to_numpy(), y_if),
                    RNAScopeHi_Raw=safe_spearman(raw_s[sid].loc[smps_if_hi].to_numpy(), y_if_hi)
                    if len(y_if_hi)
                    else np.nan,
                    RNAScopeHi_Prob2=safe_spearman(prob_s[sid].loc[smps_if_hi].to_numpy(), y_if_hi)
                    if len(y_if_hi)
                    else np.nan,
                    snRNA_nuc_Raw_2F=float(np.nanmean(f2_sn[sid]["raw"])) if f2_sn else np.nan,
                    snRNA_nuc_Prob2_2F=float(np.nanmean(f2_sn[sid]["prob"])) if f2_sn else np.nan,
                    RNAScope_Raw_2F=float(np.nanmean(f2_if[sid]["raw"])) if f2_if else np.nan,
                    RNAScope_Prob2_2F=float(np.nanmean(f2_if[sid]["prob"])) if f2_if else np.nan,
                    N_eff_Prob2=neff_m[sid],
                    E_w_Prob2=ew_m[sid],
                )
            )
    df_13b = pd.DataFrame(s13b_rows)

    # Print clean summary by Assay Group
    print("\nAssay comparisons with donor-excluded weights")
    grp_summaries = {}
    for agrp in ["Pseudobulk", "Nuclear_RealBulk", "WholeTissue_RealBulk", "Cytoplasmic_RealBulk"]:
        sub = (
            df_13b[df_13b["assay_group"] == agrp]
            .groupby(
                [
                    "sig_id",
                    "library",
                    "design_class",
                    "named_parent",
                    "rnascope_target",
                    "Brain_Grade",
                ],
                as_index=False,
            )
            .mean(numeric_only=True)
        )
        grp_summaries[agrp] = sub
        print(f"\n--- {agrp} ---")
        for g in ["Grade_A", "Grade_B", "Grade_C"]:
            sg = sub[sub["Brain_Grade"] == g]
            print(
                f"  {g} (n={len(sg):3d}) | snRNA_nuc: {sg.snRNA_nuc_Raw.median():+.3f}->{sg.snRNA_nuc_Prob2.median():+.3f} (Gen {sg.snRNA_nuc_Generic.median():+.3f})"
                f" | snRNA_tx: {sg.snRNA_tx_Raw.median():+.3f}->{sg.snRNA_tx_Prob2.median():+.3f}"
                f" | RNAScope/IF: {sg.RNAScope_Raw.median():+.3f}->{sg.RNAScope_Prob2.median():+.3f} (Gen {sg.RNAScope_Generic.median():+.3f})"
                f" | N_eff={sg.N_eff_Prob2.median():.1f}"
            )
        imp_sn = int((sub["snRNA_nuc_Prob2"] > sub["snRNA_nuc_Raw"]).sum())
        imp_if = int((sub["RNAScope_Prob2"] > sub["RNAScope_Raw"]).sum())
        imp_c_if = int(
            (
                sub[sub.Brain_Grade == "Grade_C"]["RNAScope_Prob2"]
                > sub[sub.Brain_Grade == "Grade_C"]["RNAScope_Raw"]
            ).sum()
        )
        print(
            f"  ALL_215     | snRNA_nuc: {sub.snRNA_nuc_Raw.median():+.3f}->{sub.snRNA_nuc_Prob2.median():+.3f} ({imp_sn}/215 up)"
            f" | RNAScope/IF: {sub.RNAScope_Raw.median():+.3f}->{sub.RNAScope_Prob2.median():+.3f} ({imp_if}/215 up; Grade C {imp_c_if}/{sub.Brain_Grade.eq('Grade_C').sum()} up)"
        )

    # NaN-SAFE DONOR-CLUSTERED PAIRED BOOTSTRAP (B = 1,000) & SIGNATURE-OVERLAP AvgLink J>=0.10 (B = 2,000)
    print("\nResampling by donor and by signature overlap", flush=True)
    rng = np.random.default_rng(42)
    g_arr = df_13a["Brain_Grade"].to_numpy()
    idx_A = np.where(g_arr == "Grade_A")[0]
    idx_C = np.where(g_arr == "Grade_C")[0]

    # Build Jaccard >= 0.10 clusters once
    gsets = [set(sig_genes_map[s]) for s in sig_ids]
    jmat = np.zeros((n_sigs, n_sigs), dtype=np.float64)
    for i in range(n_sigs):
        for j in range(i + 1, n_sigs):
            u = len(gsets[i] | gsets[j])
            jmat[i, j] = jmat[j, i] = (len(gsets[i] & gsets[j]) / u) if u else 0.0
    cl_ids = fcluster(
        linkage(squareform(1.0 - jmat, checks=False), method="average"),
        t=0.90,
        criterion="distance",
    )
    u_cls = sorted(set(cl_ids))
    cl_to_s = [np.where(cl_ids == c)[0] for c in u_cls]

    # This statistic pools scores on shared blocks. Fig. 5e averages protocol correlations.
    def build_pooled_mats(proto_list, target_df, map_if=False):
        common = sorted(
            set.intersection(*[set(cache[p][0].columns) for p in proto_list]) & set(target_df.index)
        )
        rm = np.zeros((n_sigs, len(common)), dtype=np.float64)
        pm = np.zeros((n_sigs, len(common)), dtype=np.float64)
        for si, sid in enumerate(sig_ids):
            rm[si] = np.mean([cache[p][1][sid].loc[common].to_numpy() for p in proto_list], axis=0)
            pm[si] = np.mean([cache[p][2][sid].loc[common].to_numpy() for p in proto_list], axis=0)
        ym = np.array(
            [
                target_df.loc[
                    common,
                    RNASCOPE_MAP[cat.iloc[si]["named_parent"]]
                    if map_if
                    else cat.iloc[si]["named_parent"],
                ].to_numpy(dtype=np.float64)
                for si in range(n_sigs)
            ]
        )
        return common, rm, pm, ym

    def run_donor_boot(label, blks, rm, pm, ym, B=1000):
        dns = [sample_to_donor[s] for s in blks]
        u_dns = sorted(set(dns))
        dn_to_b = [np.where(np.array(dns) == d)[0] for d in u_dns]
        n_d = len(u_dns)

        def eval_cols(cidx):
            rr = masked_row_spearman(rm[:, cidx], ym[:, cidx])
            rp = masked_row_spearman(pm[:, cidx], ym[:, cidx])
            return (
                float(np.nanmedian(rr[idx_A]) - np.nanmedian(rr[idx_C])),
                float(np.nanmedian(rp) - np.nanmedian(rr)),
                float(np.nanmedian(rp[idx_C]) - np.nanmedian(rr[idx_C])),
                float(np.nanmedian(rp[idx_A]) - np.nanmedian(rr[idx_A])),
            )

        obs = eval_cols(np.arange(len(blks)))
        boots = np.zeros((B, 4), dtype=np.float64)
        for b in range(B):
            pick = rng.integers(0, n_d, size=n_d)
            cidx = np.concatenate([dn_to_b[i] for i in pick])
            boots[b] = eval_cols(cidx)

        names = [
            "GradeA_minus_GradeC_Raw",
            "All215_Prob2_minus_Raw",
            "GradeC_Prob2_minus_Raw",
            "GradeA_Prob2_minus_Raw",
        ]
        rows_out = []
        for ci, nm in enumerate(names):
            vals = boots[:, ci]
            vals = vals[np.isfinite(vals)]
            lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
            pval = float(
                min(
                    1.0,
                    2.0
                    * min(
                        (np.sum(vals <= 0.0) + 1.0) / (len(vals) + 1.0),
                        (np.sum(vals >= 0.0) + 1.0) / (len(vals) + 1.0),
                    ),
                )
            )
            print(
                f"  {label:24s} | {nm:24s}: obs={obs[ci]:+.3f}, donor-CI [{lo:+.3f}, {hi:+.3f}], P={pval:.4f} (n_d={n_d}, n_b={len(blks)})",
                flush=True,
            )
            rows_out.append(
                dict(
                    Method="DonorCluster_Boot1000",
                    Endpoint=label,
                    Contrast=nm,
                    Observed_Delta=round(obs[ci], 4),
                    CI_lo=round(lo, 4),
                    CI_hi=round(hi, 4),
                    P_value=round(pval, 4),
                    N_Clusters=n_d,
                    N_Units=len(blks),
                )
            )
        return rows_out

    def run_sig_overlap_boot(label, df_sub, col_r, col_p, B=2000):
        ord_df = df_sub.set_index("sig_id").loc[sig_ids]
        vr = ord_df[col_r].to_numpy(dtype=np.float64)
        vp = ord_df[col_p].to_numpy(dtype=np.float64)
        obs_list = [
            ("GradeA_minus_GradeC_Raw", float(np.nanmedian(vr[idx_A]) - np.nanmedian(vr[idx_C]))),
            ("All215_Prob2_minus_Raw", float(np.nanmedian(vp) - np.nanmedian(vr))),
            ("GradeC_Prob2_minus_Raw", float(np.nanmedian(vp[idx_C]) - np.nanmedian(vr[idx_C]))),
            ("GradeA_Prob2_minus_Raw", float(np.nanmedian(vp[idx_A]) - np.nanmedian(vr[idx_A]))),
        ]
        boots = {nm: [] for nm, _ in obs_list}
        for _ in range(B):
            pick = rng.integers(0, len(u_cls), size=len(u_cls))
            s_idx = np.concatenate([cl_to_s[i] for i in pick])
            ga = g_arr[s_idx]
            vrs = vr[s_idx]
            vps = vp[s_idx]
            boots["All215_Prob2_minus_Raw"].append(float(np.nanmedian(vps) - np.nanmedian(vrs)))
            if (ga == "Grade_C").sum() >= 3:
                boots["GradeC_Prob2_minus_Raw"].append(
                    float(np.nanmedian(vps[ga == "Grade_C"]) - np.nanmedian(vrs[ga == "Grade_C"]))
                )
            if (ga == "Grade_A").sum() >= 3:
                boots["GradeA_Prob2_minus_Raw"].append(
                    float(np.nanmedian(vps[ga == "Grade_A"]) - np.nanmedian(vrs[ga == "Grade_A"]))
                )
                if (ga == "Grade_C").sum() >= 3:
                    boots["GradeA_minus_GradeC_Raw"].append(
                        float(
                            np.nanmedian(vrs[ga == "Grade_A"]) - np.nanmedian(vrs[ga == "Grade_C"])
                        )
                    )
        rows_out = []
        for nm, obs_v in obs_list:
            arr = np.array(boots[nm], dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
            pval = float(
                min(
                    1.0,
                    2.0
                    * min(
                        (np.sum(arr <= 0.0) + 1.0) / (len(arr) + 1.0),
                        (np.sum(arr >= 0.0) + 1.0) / (len(arr) + 1.0),
                    ),
                )
            )
            print(
                f"  {label:24s} | {nm:24s}: obs={obs_v:+.3f}, AvgJ10-CI [{lo:+.3f}, {hi:+.3f}], P={pval:.4f}"
            )
            rows_out.append(
                dict(
                    Method="SigOverlap_AvgJ10_Boot2000",
                    Endpoint=label,
                    Contrast=nm,
                    Observed_Delta=round(obs_v, 4),
                    CI_lo=round(lo, 4),
                    CI_hi=round(hi, 4),
                    P_value=round(pval, 4),
                    N_Clusters=len(u_cls),
                    N_Units=n_sigs,
                )
            )
        return rows_out

    boot_rows = []
    # Donor-clustered bootstraps across all 4 regimes
    for lbl, plist, tdf, m_if in [
        ("snRNA_PB_vs_NucProp", ["snRNA_Pseudobulk"], np_df, False),
        ("snRNA_PB_vs_TxFrac", ["snRNA_Pseudobulk"], tx_df, False),
        ("NuclearBulk_vs_IF", ["polyA_Nuc", "RiboZeroGold_Nuc"], rna_p, True),
        ("NuclearBulk_vs_snRNA", ["polyA_Nuc", "RiboZeroGold_Nuc"], np_df, False),
        ("RiboZeroNuc_vs_IF", ["RiboZeroGold_Nuc"], rna_p, True),
        ("WholeBulk_vs_IF", ["polyA_Bulk", "RiboZeroGold_Bulk"], rna_p, True),
        ("WholeBulk_vs_snRNA", ["polyA_Bulk", "RiboZeroGold_Bulk"], np_df, False),
    ]:
        blks, rm, pm, ym = build_pooled_mats(plist, tdf, map_if=m_if)
        boot_rows.extend(run_donor_boot(lbl, blks, rm, pm, ym, B=1000))

    print("")
    # Signature-overlap AvgJ10 bootstraps
    boot_rows.extend(
        run_sig_overlap_boot(
            "SigOv_snRNAPB_Nuc", grp_summaries["Pseudobulk"], "snRNA_nuc_Raw", "snRNA_nuc_Prob2"
        )
    )
    boot_rows.extend(
        run_sig_overlap_boot(
            "SigOv_snRNAPB_Tx", grp_summaries["Pseudobulk"], "snRNA_tx_Raw", "snRNA_tx_Prob2"
        )
    )
    boot_rows.extend(
        run_sig_overlap_boot(
            "SigOv_NuclearBulk_IF",
            grp_summaries["Nuclear_RealBulk"],
            "RNAScope_Raw",
            "RNAScope_Prob2",
        )
    )
    boot_rows.extend(
        run_sig_overlap_boot(
            "SigOv_NuclearBulk_snRNA",
            grp_summaries["Nuclear_RealBulk"],
            "snRNA_nuc_Raw",
            "snRNA_nuc_Prob2",
        )
    )
    boot_rows.extend(
        run_sig_overlap_boot(
            "SigOv_WholeBulk_IF",
            grp_summaries["WholeTissue_RealBulk"],
            "RNAScope_Raw",
            "RNAScope_Prob2",
        )
    )
    boot_rows.extend(
        run_sig_overlap_boot(
            "SigOv_WholeBulk_snRNA",
            grp_summaries["WholeTissue_RealBulk"],
            "snRNA_nuc_Raw",
            "snRNA_nuc_Prob2",
        )
    )

    # Save all 3 Supplementary Tables
    df_13a.to_csv(
        T_DIR / "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv",
        sep="\t",
        index=False,
    )
    df_13b.to_csv(
        T_DIR / "Supplementary_Table_S13b_Brain_DLPFC_RealBulk_snRNA_and_RNAScope_DonorCV.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(boot_rows).to_csv(
        T_DIR / "Supplementary_Table_S13c_Brain_DLPFC_Summary_and_DonorBootstrap_Stats.tsv",
        sep="\t",
        index=False,
    )
    for agrp, df_g in grp_summaries.items():
        df_g.to_csv(OUT_RES / f"brain_dlpfc_{agrp.lower()}_215sigs.tsv", sep="\t", index=False)
    print(f"\nSaved S13a–c in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
