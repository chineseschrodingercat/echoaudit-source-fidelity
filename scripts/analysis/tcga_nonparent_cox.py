"""Vectorized Breslow stratified Cox PH solver and non-parent donor-adjusted
survival re-attribution across TCGA pan-cancer cohorts.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip
import time
import numpy as np
import pandas as pd
from scipy.stats import norm


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
TCGA_DIR = DATA / "tcga_pancan"
THOR_PATH = (
    DATA / "signatures/classic_bulk_immune/thorsson_immunity2018/thorsson_immunity2018_mmc2.xlsx"
)
TIDE_DIR = DATA / "signatures/classic_bulk_immune/tide_2018/tidepy/data"
CAT_DIR = ROOT / "results/expanded_atlas"
HEME_EXCL = {"LAML", "DLBC", "THYM"}
N_WORKERS = 12

# Map each donor anchor to the broad lineage it represents
DONOR_ANCHORS = [
    ("Bagaev::CAF", "stroma"),
    ("Bagaev::Endothelium", "stroma"),
    ("Bagaev::Macrophages", "myeloid"),
    ("Bagaev::T_cells", "T_NK"),
    ("Bagaev::B_cells", "B"),
    ("Bagaev::Neutrophil_signature", "Neutrophil"),
    ("Bagaev::Proliferation_rate", "epithelial"),
]

_G = {}


def _init_w(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    _G.update(payload)


def prepare_strata_index(time_arr, status_arr, strata_arr):
    strata_info = []
    for st in np.unique(strata_arr):
        ix = np.flatnonzero(strata_arr == st)
        t, e = time_arr[ix], status_arr[ix]
        if e.sum() == 0:
            continue
        order = np.argsort(-t, kind="mergesort")
        ix_s, t_s, e_s = ix[order], t[order], e[order].astype(np.float64)
        change = np.r_[np.flatnonzero(t_s[1:] != t_s[:-1]), len(t_s) - 1]
        b_starts = np.r_[0, change[:-1] + 1]
        ev_c = np.add.reduceat(e_s, b_starts)
        nz = ev_c > 0
        strata_info.append((ix_s, b_starts[nz], change[nz], ev_c[nz], e_s))
    return strata_info


def fast_strat_cox_breslow(strata_info, X_full, max_iter=25, tol=1e-8):
    p = X_full.shape[1]
    beta = np.zeros(p, dtype=np.float64)
    for _ in range(max_iter):
        grad = np.zeros(p, dtype=np.float64)
        hess = np.zeros((p, p), dtype=np.float64)
        for ix_s, b_starts, b_ends, d_k, e_s in strata_info:
            Xs = X_full[ix_s]
            w = np.exp(np.clip(Xs @ beta, -30.0, 30.0))
            S0 = np.cumsum(w)[b_ends]
            S1 = np.cumsum(w[:, None] * Xs, axis=0)[b_ends]
            mx = S1 / S0[:, None]
            grad += (e_s @ Xs) - (d_k[:, None] * mx).sum(axis=0)
            XX = w[:, None, None] * (Xs[:, :, None] * Xs[:, None, :])
            S2 = np.cumsum(XX, axis=0)[b_ends]
            hess += np.tensordot(
                d_k, (S2 / S0[:, None, None]) - (mx[:, :, None] * mx[:, None, :]), axes=([0], [0])
            )
        try:
            step = np.linalg.solve(hess + 1e-12 * np.eye(p), grad)
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        ms = np.max(np.abs(step))
        if ms > 2.0:
            step *= 2.0 / ms
        beta += step
        if ms < tol:
            break
    try:
        se0 = float(np.sqrt(np.linalg.inv(hess)[0, 0]))
        z0 = float(beta[0]) / se0 if se0 > 0 else np.nan
        return float(beta[0]), z0
    except Exception:
        return np.nan, np.nan


def _worker(task):
    sid, x, par = task
    if not np.isfinite(x).all() or np.std(x) < 1e-6:
        return sid, np.nan, np.nan, np.nan
    X_anc = _G["X_anc"]
    anc_lins = _G["anc_lins"]
    anc_names = _G["anc_names"]
    # Keep strictly non-parent anchors (and exclude self if anchor)
    keep = [i for i, (nm, ln) in enumerate(zip(anc_names, anc_lins)) if (ln != par and nm != sid)]
    X_np = np.column_stack([x, X_anc[:, keep]])
    _, z_os_np = fast_strat_cox_breslow(_G["st_os"], X_np)
    dss_v = _G["dss_v"]
    _, z_dss_np = fast_strat_cox_breslow(_G["st_dss"], X_np[dss_v])
    # Also Non-Parent + DNA SCNA Fraction Altered
    dna_v = _G["dna_v"]
    X_np_scna = np.column_stack([x[dna_v], X_anc[dna_v][:, keep], _G["scna_z"][dna_v, None]])
    _, z_os_np_scna = fast_strat_cox_breslow(_G["st_dna"], X_np_scna)
    return sid, round(z_os_np, 2), round(z_dss_np, 2), round(z_os_np_scna, 2)


def score_signatures(expr_df, sig_genes):
    vals = expr_df.to_numpy(dtype=np.float32)
    mu = np.nanmean(vals, axis=1, keepdims=True)
    sd = np.nanstd(vals, axis=1, ddof=1, keepdims=True)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    zv = np.nan_to_num((vals - mu) / sd, nan=0.0)
    g2i = {g: i for i, g in enumerate(expr_df.index)}
    sids = list(sig_genes.keys())
    sc_mat = np.full((len(sids), expr_df.shape[1]), np.nan, dtype=np.float64)
    for si, sid in enumerate(sids):
        ix = [g2i[g] for g in sig_genes[sid] if g in g2i]
        if len(ix) < 2:
            ix = [
                x
                for x in (
                    g2i.get(g) if g in g2i else g2i.get(g.replace(".", "-")) for g in sig_genes[sid]
                )
                if x is not None
            ]
        if len(ix) >= 2:
            s = zv[ix, :].mean(axis=0, dtype=np.float64)
            sd_s = np.std(s, ddof=1)
            sc_mat[si] = (s - np.mean(s)) / sd_s if sd_s > 0 else 0.0
    return pd.DataFrame(sc_mat, index=sids, columns=expr_df.columns)


def score_tide(expr_df):
    tide_db = pd.read_pickle(TIDE_DIR / "model.pkl")
    gene_ref = pd.read_pickle(TIDE_DIR / "Gene_Ref.pkl")
    sym2ent = gene_ref["Symbol"].dropna().to_dict()
    e = expr_df.copy()
    e.index = [sym2ent.get(str(g).upper(), np.nan) for g in e.index]
    e = e[pd.notna(e.index)].copy()
    e.index = e.index.astype(np.int64)
    e = e.groupby(level=0).mean()
    e_norm = e.sub(e.mean(axis=1), axis=0)
    out = {}
    for col in ["MDSC", "CAF", "TAM M2"]:
        v = tide_db["tide"]["Exclusion"][col].dropna()
        cm = e_norm.index.intersection(v.index)
        X = np.nan_to_num(e_norm.loc[cm].to_numpy(dtype=np.float64), nan=0.0)
        y = v.loc[cm].to_numpy(dtype=np.float64)
        Xm, ym = X - X.mean(axis=0, keepdims=True), y - y.mean()
        den = np.sqrt((Xm**2).sum(axis=0) * (ym**2).sum())
        out[f"TIDE::{col}"] = pd.Series(
            np.where(den > 0, (ym @ Xm) / den, np.nan), index=e_norm.columns
        )
    sd_m = tide_db["tide"]["SD"].loc["SKCM.RNASeq"]
    for col in ["Dysfunction", "Exclusion"]:
        v = tide_db["tide"]["Dysfunction"][col].dropna()
        cm = e_norm.index.intersection(v.index)
        X = np.nan_to_num(e_norm.loc[cm].to_numpy(dtype=np.float64), nan=0.0)
        y = v.loc[cm].to_numpy(dtype=np.float64)
        Xm, ym = X - X.mean(axis=0, keepdims=True), y - y.mean()
        den = np.sqrt((Xm**2).sum(axis=0) * (ym**2).sum())
        out[f"TIDE::{col}"] = pd.Series(
            np.where(den > 0, (ym @ Xm) / den / float(sd_m[col]), np.nan), index=e_norm.columns
        )
    df_t = pd.DataFrame(out).T
    return df_t.apply(lambda r: (r - r.mean()) / r.std(ddof=1), axis=1)


def main():
    t0 = time.time()
    cat = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    sig_genes = {
        s: g["gene"].astype(str).unique().tolist() for s, g in cat.groupby("sig_id", sort=False)
    }
    v8 = pd.read_table(CAT_DIR / "v8_tcga_pancan_cox_reattribution_527sigs.tsv")

    surv = pd.read_table(TCGA_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp.tsv")
    surv = (
        surv[
            surv["sample"].astype(str).str.endswith("-01")
            & surv["OS"].notna()
            & surv["OS.time"].notna()
            & (surv["OS.time"] > 0)
        ]
        .drop_duplicates("_PATIENT", keep="first")
        .set_index("sample")
    )
    with gzip.open(
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz", "rt"
    ) as f:
        hdr = f.readline().strip().split("\t")
    ms = [c for c in hdr[1:] if c in surv.index]
    tcga = pd.read_table(
        TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
        usecols=[hdr[0]] + ms,
        index_col=0,
        dtype={c: np.float32 for c in ms},
    )
    tcga = tcga[~tcga.index.duplicated(keep="first")]
    surv_m = surv.loc[tcga.columns].copy()
    sm = ~surv_m["cancer type abbreviation"].isin(HEME_EXCL)
    tcga_s, surv_s = tcga.loc[:, sm], surv_m.loc[sm].copy()

    thor = (
        pd.read_excel(THOR_PATH)
        .drop_duplicates("TCGA Participant Barcode")
        .set_index("TCGA Participant Barcode")
    )
    scna = surv_s["_PATIENT"].map(thor["Fraction Altered"]).to_numpy(dtype=np.float64)
    dna_v = np.isfinite(scna)
    scna_z = np.where(dna_v, (scna - np.nanmean(scna)) / np.nanstd(scna, ddof=1), np.nan)

    all_mat = pd.concat([score_signatures(tcga_s, sig_genes), score_tide(tcga_s)], axis=0)
    anc_names = [a[0] for a in DONOR_ANCHORS]
    anc_lins = [a[1] for a in DONOR_ANCHORS]
    X_anc = np.column_stack([all_mat.loc[nm].to_numpy(dtype=np.float64) for nm in anc_names])

    t_os = surv_s["OS.time"].to_numpy(dtype=np.float64)
    e_os = surv_s["OS"].to_numpy(dtype=np.int32)
    st_arr = surv_s["cancer type abbreviation"].astype(str).to_numpy()
    dss_v = (
        surv_s["DSS"].notna() & surv_s["DSS.time"].notna() & (surv_s["DSS.time"] > 0)
    ).to_numpy()

    payload = dict(
        X_anc=X_anc,
        anc_names=anc_names,
        anc_lins=anc_lins,
        dss_v=dss_v,
        dna_v=dna_v,
        scna_z=scna_z,
        st_os=prepare_strata_index(t_os, e_os, st_arr),
        st_dss=prepare_strata_index(
            surv_s.loc[dss_v, "DSS.time"].to_numpy(dtype=np.float64),
            surv_s.loc[dss_v, "DSS"].to_numpy(dtype=np.int32),
            st_arr[dss_v],
        ),
        st_dna=prepare_strata_index(t_os[dna_v], e_os[dna_v], st_arr[dna_v]),
    )
    par_map = v8.set_index("sig_id")["named_parent"].to_dict()
    tasks = [
        (
            sid,
            all_mat.loc[sid].to_numpy(dtype=np.float64),
            str(par_map.get(sid, "multi_functional")),
        )
        for sid in all_mat.index
    ]
    tc = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_w, initargs=(payload,)) as ex:
        out = list(ex.map(_worker, tasks, chunksize=16))
    print(
        f"12-worker Strict Non-Parent Donor Cox (527 sigs x 3 models = 1,581 fits) done in {time.time() - tc:.2f}s!",
        flush=True,
    )

    df_np = pd.DataFrame(
        out,
        columns=["sig_id", "OS_Z_nonParentAdj", "DSS_Z_nonParentAdj", "OS_Z_nonParent_SCNA_Adj"],
    )
    v8m = v8.drop(
        columns=[
            "OS_Z_nonParentAdj",
            "DSS_Z_nonParentAdj",
            "OS_Z_nonParent_SCNA_Adj",
            "OS_lost_or_flip_nonParent",
        ],
        errors="ignore",
    ).merge(df_np, on="sig_id", how="left")
    v8m["OS_lost_or_flip_nonParent"] = v8m["OS_sig_uni"] & (
        (v8m["OS_Z_nonParentAdj"].abs() <= 1.96) | (v8m["OS_Z_uni"] * v8m["OS_Z_nonParentAdj"] < 0)
    )
    v8m.to_csv(CAT_DIR / "v8_tcga_pancan_cox_reattribution_527sigs.tsv", sep="\t", index=False)

    print("\nModels conditioned on other compartments")
    chk = [
        "Bagaev::T_cells",
        "Bagaev::B_cells",
        "Bagaev::CAF",
        "Danaher2017::CD8_T_cells",
        "Danaher2017::B_cells",
        "EcoTyper::CD8 T cells S03",
        "EcoTyper::B cells S01",
        "EcoTyper::Fibroblasts S03",
        "EcoTyper::Monocytes/Macrophages S06",
        "EcoTyper::Dendritic cells S08",
        "EcoTyper::Mast cells S05",
        "EcoTyper::NK cells S03",
        "EcoTyper::Neutrophils S03",
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Monocytes/Macrophages S08",
        "EcoTyper::Plasma cells S06",
        "WuCell2024::VEGFA+SPP1+_top20",
        "TangCell2023::CD56dimCD16hi-c6-DNAJB1_top50",
        "TIDE::MDSC",
        "TIDE::CAF",
        "TIDE::TAM M2",
    ]
    sub = v8m[v8m["sig_id"].isin(chk)].copy()
    sub["ord"] = sub["sig_id"].map({s: i for i, s in enumerate(chk)})
    print(
        sub.sort_values("ord")[
            [
                "sig_id",
                "named_parent",
                "ecotype",
                "OS_Z_uni",
                "OS_Z_nonParentAdj",
                "OS_Z_nonParent_SCNA_Adj",
                "DSS_Z_uni",
                "DSS_Z_nonParentAdj",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print(f"Total V8b runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
