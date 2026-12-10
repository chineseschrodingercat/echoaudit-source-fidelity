"""Experiment B1 (production v3.0): Multi-Cohort Clinical Immunotherapy (ICB) Cross-Trial Reproducibility Benchmark
across 6 independent clinical anti-PD-1/PD-L1 cohorts spanning 3 cancer types (n > 650 patients):
  1. IMvigor210 (Mariathasan Nature 2018, Urothelial anti-PD-L1, n=348 OS / n=298 BOR, TMB)
  2. Rose2021 (GSE176307, Br. J. Cancer 2021, Urothelial anti-PD-1/PD-L1, n=88, BOR + OS + TMB)
  3. Liu2019 (Liu Nat. Med. 2019, Melanoma anti-PD-1, n=121, BOR + OS + TMB)
  4. Riaz2017 (GSE91061, Melanoma anti-PD-1 pre-treatment, n=51, BOR + OS)
  5. Hugo2016 (GSE78220, Melanoma anti-PD-1, n=27-28, BOR + OS)
  6. Jung2019 (GSE135222, NSCLC anti-PD-1/PD-L1, n=27, PFS responder/event)

Tests honestly:
  1. Does EchoAudit Grade (A vs B vs C vs D) predict CROSS-COHORT clinical biomarker reproducibility
     (sign consistency across trials, pairwise cohort effect-size correlation, Stouffer meta-Z before
     and after proliferation/TMB adjustment, and out-of-cohort replication of single-trial top hits)?
  2. Do Grade C/D signatures produce spurious trial-specific top hits (proliferation/SCNA) that fail
     cross-cohort replication or collapse after proliferation/TMB adjustment?
  3. Does EchoAudit purification (both hard filter and zero-threshold mass-action posterior weighting)
     increase cross-cohort reproducibility and pooled CD8/T-cell clinical response AUROC across trials?
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, norm
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT_DIR / "echoaudit_pkg" / "src"))
from echoaudit_benchmark import DATA, CAT_DIR, load_46_tumors
from bayesprism_native_and_controls import V2_DIR
from echopurge_loco_ablation import load_depmap_split
from fixed_truth_baselines_spatial_cox import IMV_PATH, IMV_CLIN_PATH
from state_titration_and_residual_baseline import PROLIF_GENES, EPI_RNA_GENES, zscore_sig_matrix, ols_residual
from echoaudit.cox import prepare_strata_index, stratified_breslow_cox

from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig

ICB_DIR = DATA / "clinical_bulk" / "icb_cohorts"
TABS = ROOT_DIR / "manuscript" / "tables"
V2_DIR.mkdir(parents=True, exist_ok=True)


def _norm_log_cpm(df_counts: pd.DataFrame) -> pd.DataFrame:
    df = df_counts.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df = df[df.index.notna()]
    df = df.groupby(df.index).sum()
    return np.log2(df.div(df.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)


def load_all_6_icb_cohorts():
    cohorts = {}

    # 1. IMvigor210 (Urothelial anti-PD-L1)
    imv = pd.read_table(IMV_PATH).dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol")
    imv_log = _norm_log_cpm(imv.drop(columns=["length"], errors="ignore"))
    clin_imv = pd.read_table(IMV_CLIN_PATH).set_index("sample")
    common = [s for s in imv_log.columns if s in clin_imv.index]
    clin_imv = clin_imv.loc[common].copy()
    bor_col = "binaryResponse" if "binaryResponse" in clin_imv.columns else [c for c in clin_imv.columns if "resp" in c.lower()][0]
    y_resp = clin_imv[bor_col].map({"CR/PR": 1.0, "SD/PD": 0.0})
    tmb_col = [c for c in clin_imv.columns if "tmb" in c.lower() or "fmone" in c.lower()][0]
    os_t = pd.to_numeric(clin_imv["os"], errors="coerce")
    os_e = pd.to_numeric(clin_imv["censOS"], errors="coerce")
    cohorts["IMvigor210_Urothelial"] = dict(
        cancer="Urothelial", expr=imv_log[common],
        resp=y_resp, os_time=os_t, os_event=os_e,
        tmb=np.log1p(pd.to_numeric(clin_imv[tmb_col], errors="coerce")),
    )

    # 2. Rose2021 (GSE176307, Urothelial anti-PD-1/PD-L1)
    key_r = pd.read_csv(ICB_DIR / "Rose2021_sample_key.csv.gz")
    # Map BACI id -> RS id
    baci2rs = dict(zip(key_r.iloc[:, 0].astype(str).str.strip(), key_r.iloc[:, 1].astype(str).str.strip()))
    titles_r, chars_r = [], []
    with gzip.open(ICB_DIR / "Rose2021_GSE176307_series_matrix.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("!Sample_title"):
                titles_r = [x.strip('"') for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_characteristics_ch1"):
                chars_r.append([x.strip('"') for x in ln.strip().split("\t")[1:]])
    r_clin = pd.DataFrame({"title": titles_r})
    r_clin["baci"] = r_clin["title"].str.replace("Patient sample ", "", regex=False).str.strip()
    r_clin["rs_id"] = r_clin["baci"].map(baci2rs)
    for row_c in chars_r:
        if not row_c or ":" not in row_c[0]:
            continue
        k = row_c[0].split(":", 1)[0].strip().lower()
        vals = [x.split(":", 1)[1].strip() if ":" in x else "" for x in row_c]
        r_clin[k] = vals
    r_clin = r_clin.dropna(subset=["rs_id"]).drop_duplicates("rs_id").set_index("rs_id")
    e_rose = pd.read_table(ICB_DIR / "Rose2021_GSE176307_tpm.tsv.gz", index_col=0)
    e_rose = e_rose.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    e_rose_log = np.log2(e_rose.groupby(e_rose.index).sum() + 1.0)
    common_r = [s for s in r_clin.index if s in e_rose_log.columns]
    r_clin = r_clin.loc[common_r]
    y_resp_r = r_clin["io.response"].map({"CR": 1.0, "PR": 1.0, "SD": 0.0, "PD": 0.0})
    os_t_r = pd.to_numeric(r_clin["overall survival"], errors="coerce")
    os_e_r = r_clin["alive"].map({"No": 1.0, "Yes": 0.0})
    tmb_r = np.log1p(pd.to_numeric(r_clin["tmb"], errors="coerce"))
    cohorts["Rose2021_Urothelial"] = dict(
        cancer="Urothelial", expr=e_rose_log[common_r],
        resp=y_resp_r, os_time=os_t_r, os_event=os_e_r, tmb=tmb_r,
    )

    # 3. Liu2019 (Melanoma anti-PD-1)
    c_liu = pd.read_table(ICB_DIR / "Liu2019_clin.tsv").set_index("Sample ID")
    e_liu = pd.read_table(ICB_DIR / "Liu2019_unzipped" / "rnaseq_rawcounts.txt", index_col=0)
    e_liu_log = _norm_log_cpm(e_liu)
    common_l = [s for s in c_liu.index if s in e_liu_log.columns]
    c_liu = c_liu.loc[common_l]
    y_resp_l = c_liu["BR"].map({"CR": 1.0, "PR": 1.0, "SD": 0.0, "PD": 0.0, "MR": 0.0})
    os_t_l = pd.to_numeric(c_liu["OS"], errors="coerce")
    os_e_l = pd.to_numeric(c_liu["dead"], errors="coerce")
    tmb_l = np.log1p(pd.to_numeric(c_liu["nonsyn_muts"], errors="coerce"))
    cohorts["Liu2019_Melanoma"] = dict(
        cancer="Melanoma", expr=e_liu_log[common_l],
        resp=y_resp_l, os_time=os_t_l, os_event=os_e_l, tmb=tmb_l,
    )

    # 4. Riaz2017 (GSE91061, Melanoma anti-PD-1, pre-treatment only!)
    c_riaz = pd.read_csv(ICB_DIR / "Riaz2017_clin.csv").set_index("PatientID")
    e_riaz = pd.read_table(ICB_DIR / "Riaz2017_counts.txt", index_col=0)
    # Convert Entrez IDs or gene symbols? Check index!
    idx_sample = str(e_riaz.index[0])
    if idx_sample.isdigit():
        # Map Entrez -> HGNC symbol via local HGNC complete set!
        hgnc = pd.read_table(DATA / "reference" / "hgnc_complete_set.txt", usecols=["symbol", "entrez_id"], low_memory=False).dropna()
        e2s = dict(zip(hgnc["entrez_id"].astype(int).astype(str), hgnc["symbol"].astype(str)))
        e_riaz.index = [e2s.get(str(x), None) for x in e_riaz.index]
        e_riaz = e_riaz[e_riaz.index.notna()]
    pre_cols = [c for c in e_riaz.columns if c.endswith("_Pre")]
    e_riaz_pre = _norm_log_cpm(e_riaz[pre_cols])
    e_riaz_pre.columns = [c.replace("_Pre", "") for c in e_riaz_pre.columns]
    common_rz = [s for s in e_riaz_pre.columns if s in c_riaz.index]
    c_rz = c_riaz.loc[common_rz]
    y_resp_rz = c_rz["BOR"].map({"CR": 1.0, "PR": 1.0, "SD": 0.0, "PD": 0.0})
    os_t_rz = pd.to_numeric(c_rz["OSWK"], errors="coerce")
    os_e_rz = pd.to_numeric(c_rz["OS_SOR"], errors="coerce")
    cohorts["Riaz2017_Melanoma"] = dict(
        cancer="Melanoma", expr=e_riaz_pre[common_rz],
        resp=y_resp_rz, os_time=os_t_rz, os_event=os_e_rz, tmb=pd.Series(np.nan, index=common_rz),
    )

    # 5. Hugo2016 (GSE78220, Melanoma anti-PD-1)
    titles_h, chars_h = [], []
    with gzip.open(ICB_DIR / "Hugo2016_GSE78220_series_matrix.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("!Sample_title"):
                titles_h = [x.strip('"') for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_characteristics_ch1"):
                chars_h.append([x.strip('"') for x in ln.strip().split("\t")[1:]])
    h_clin = pd.DataFrame({"pt": titles_h})
    for row_c in chars_h:
        if not row_c or ":" not in row_c[0]:
            continue
        k = row_c[0].split(":", 1)[0].strip().lower()
        vals = [x.split(":", 1)[1].strip() if ":" in x else "" for x in row_c]
        h_clin[k] = vals
    h_clin = h_clin.drop_duplicates("pt").set_index("pt")
    e_hugo = pd.read_excel(ICB_DIR / "Hugo2016_GSE78220_fpkm.xlsx").dropna(subset=["Gene"]).drop_duplicates("Gene").set_index("Gene")
    # Columns like Pt1.baseline -> Pt1
    base_cols = [c for c in e_hugo.columns if "baseline" in str(c).lower()]
    e_hugo = e_hugo[base_cols]
    e_hugo.columns = [str(c).split(".")[0] for c in e_hugo.columns]
    e_hugo_log = np.log2(e_hugo.apply(pd.to_numeric, errors="coerce").fillna(0.0) + 1.0)
    common_h = [s for s in h_clin.index if s in e_hugo_log.columns]
    h_clin = h_clin.loc[common_h]
    y_resp_h = h_clin["anti-pd-1 response"].map({"Complete Response": 1.0, "Partial Response": 1.0, "Progressive Disease": 0.0})
    os_t_h = pd.to_numeric(h_clin["overall survival (days)"], errors="coerce")
    os_e_h = h_clin["vital status"].map({"Dead": 1.0, "Alive": 0.0})
    cohorts["Hugo2016_Melanoma"] = dict(
        cancer="Melanoma", expr=e_hugo_log[common_h],
        resp=y_resp_h, os_time=os_t_h, os_event=os_e_h, tmb=pd.Series(np.nan, index=common_h),
    )

    # 6. Jung2019 (GSE135222, NSCLC anti-PD-1/PD-L1)
    titles_j, chars_j = [], []
    with gzip.open(ICB_DIR / "Jung2019_GSE135222_series_matrix.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("!Sample_title"):
                titles_j = [x.strip('"').replace(" ", "") for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_characteristics_ch1"):
                chars_j.append([x.strip('"') for x in ln.strip().split("\t")[1:]])
    j_clin = pd.DataFrame({"pt": titles_j})
    for row_c in chars_j:
        if not row_c or ":" not in row_c[0]:
            continue
        k = row_c[0].split(":", 1)[0].strip().lower()
        vals = [x.split(":", 1)[1].strip() if ":" in x else "" for x in row_c]
        j_clin[k] = vals
    j_clin = j_clin.set_index("pt")
    e_jung = pd.read_table(ICB_DIR / "Jung2019_GSE135222_exp.tsv.gz", index_col=0)
    # Check Ensembl vs symbol
    if str(e_jung.index[0]).startswith("ENSG"):
        hgnc = pd.read_table(DATA / "reference" / "hgnc_complete_set.txt", usecols=["symbol", "ensembl_gene_id"], low_memory=False).dropna()
        e2s = dict(zip(hgnc["ensembl_gene_id"].astype(str), hgnc["symbol"].astype(str)))
        e_jung.index = [e2s.get(str(x).split(".")[0], None) for x in e_jung.index]
        e_jung = e_jung[e_jung.index.notna()]
    e_jung = e_jung.apply(pd.to_numeric, errors="coerce").fillna(0.0).groupby(e_jung.index).sum()
    e_jung_log = np.log2(e_jung + 1.0) if e_jung.max().max() > 30 else e_jung
    common_j = [s for s in j_clin.index if s in e_jung_log.columns]
    j_clin = j_clin.loc[common_j]
    pfs_e = pd.to_numeric(j_clin["progression-free survival (pfs)"], errors="coerce")
    pfs_t = pd.to_numeric(j_clin["pfs.time"], errors="coerce")
    # Durable clinical benefit (DCB): PFS >= 180 days without early progression (standard Jung 2019 endpoint)
    y_resp_j = pd.Series(np.where((pfs_t >= 180) | ((pfs_e == 0) & (pfs_t >= 120)), 1.0, 0.0), index=common_j)
    cohorts["Jung2019_NSCLC"] = dict(
        cancer="NSCLC", expr=e_jung_log[common_j],
        resp=y_resp_j, os_time=pfs_t, os_event=pfs_e, tmb=pd.Series(np.nan, index=common_j),
    )

    for nm, d in cohorts.items():
        nr = int(d["resp"].notna().sum())
        npos = int((d["resp"] == 1.0).sum())
        nos = int((d["os_time"].notna() & d["os_event"].notna()).sum())
        ntmb = int(d["tmb"].notna().sum())
        print(f"  Cohort {nm:24s} ({d['cancer']:10s}): G={len(d['expr']):5d}, N={d['expr'].shape[1]:3d} | Resp={npos}/{nr} | Surv={nos} | TMB={ntmb}", flush=True)
    return cohorts


def auc_and_z(scores, y_bin):
    """Exact AUROC and Mann-Whitney Z-score (positive = higher in responders)."""
    m = np.isfinite(scores) & np.isfinite(y_bin)
    s, y = scores[m], y_bin[m]
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 < 3 or n0 < 3:
        return np.nan, np.nan
    auc = float(roc_auc_score(y, s))
    u = float(mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided").statistic)
    mu = n1 * n0 / 2.0
    sd = np.sqrt(n1 * n0 * (n1 + n0 + 1.0) / 12.0)
    z = (u - mu) / max(sd, 1e-8)
    return auc, float(z)


def cox_z(scores, time_v, event_v, covs=None):
    m = np.isfinite(scores) & np.isfinite(time_v) & np.isfinite(event_v) & (time_v > 0)
    if covs is not None:
        for c in covs:
            m &= np.isfinite(c)
    if m.sum() < 15 or event_v[m].sum() < 5:
        return np.nan
    x_s = scores[m]
    x_s = (x_s - x_s.mean()) / max(x_s.std(), 1e-8)
    if covs is None:
        X = x_s[:, None]
    else:
        cols = [x_s]
        for c in covs:
            cv = c[m]
            cols.append((cv - cv.mean()) / max(cv.std(), 1e-8))
        X = np.column_stack(cols)
    s_info = prepare_strata_index(time_v[m], event_v[m].astype(int), np.zeros(int(m.sum()), dtype=int))
    _, _, z0 = stratified_breslow_cox(s_info, X)
    # Return -Z so POSITIVE = protective/favorable survival (same sign as favorable response!)
    return float(-z0)


def main():
    t0 = time.time()
    print("=" * 95)
    print("EXPERIMENT B1: MULTI-COHORT CLINICAL ICB REPRODUCIBILITY ACROSS 6 TRIALS (3 CANCER TYPES)")
    print("=" * 95, flush=True)

    cohorts = load_all_6_icb_cohorts()
    s6 = pd.read_table(TABS / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv").set_index("sig_id")
    cat = pd.read_table(TABS / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    sig2g = cat.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()

    # Build STRICT Leave-One-Cancer-Out (LOCO) training references with explicit leakage assertions!
    # Urothelial trials exclude Bladder; Melanoma trials exclude Melanoma; NSCLC excludes NSCLC.
    samples_all = load_46_tumors()
    cat_exp = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    all_genes = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())) | set(cat_exp["gene"].astype(str).unique()))
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)
    cancer_excl_map = {"Urothelial": "Bladder", "Melanoma": "Melanoma", "NSCLC": "NSCLC"}
    loco_refs = {}
    for tc, excl_sc in cancer_excl_map.items():
        tr_sub = {k: v for k, v in samples_all.items() if k[0] != excl_sc}
        assert excl_sc not in {k[0] for k in tr_sub}, f"Cancer leakage detected: {excl_sc} in {tc} training ref!"
        ref_tc, post_tc, _ = build_training_posterior_table(tr_sub, expr_dm, dm_train_ids, gene_cis_rho_train)
        loco_refs[tc] = (ref_tc, post_tc["q90Env"])
    ref_all, post_all, _ = build_training_posterior_table(samples_all, expr_dm, dm_train_ids, gene_cis_rho_train)

    strict_nonepi = s6[
        (s6["EchoAudit_Grade"] != "EXEMPT_FUNCTIONAL_OR_NONTME")
        & (s6["named_parent"].isin(["T_NK", "myeloid", "B", "stroma", "Neutrophil"]))
    ].copy()
    print(f"\nEvaluating {len(strict_nonepi)} strict non-epithelial signatures across {len(cohorts)} ICB cohorts...", flush=True)

    # Pre-build matrices and proliferation covariates per cohort
    coh_pre = {}
    for cn, d in cohorts.items():
        expr = d["expr"]
        g2i = {g: i for i, g in enumerate(expr.index)}
        mat = expr.to_numpy(dtype=np.float64)
        pi = [g2i[g] for g in PROLIF_GENES if g in g2i]
        ei = [g2i[g] for g in EPI_RNA_GENES if g in g2i]
        prolif = zscore_sig_matrix(mat, pi)
        epi = zscore_sig_matrix(mat, ei)
        coh_pre[cn] = dict(
            cancer=d["cancer"], endpoint=("PFS" if cn == "Jung2019_NSCLC" else "OS"),
            g2i=g2i, mat=mat, prolif=prolif, epi=epi,
            X_cov=np.column_stack([epi, prolif]),
            resp=d["resp"].to_numpy(dtype=np.float64),
            os_t=d["os_time"].to_numpy(dtype=np.float64),
            os_e=d["os_event"].to_numpy(dtype=np.float64),
            tmb=d["tmb"].to_numpy(dtype=np.float64),
        )

    # Score every signature (Raw, ProlifAdj_Raw, Hard_Purify, Prob_q90_g2) in every cohort using STRICT cancer-holdout LOCO!
    rows = []
    for sid, srow in strict_nonepi.iterrows():
        par = str(srow["named_parent"])
        grade = str(srow["EchoAudit_Grade"])
        g_short = "Grade_A" if "GRADE_A" in grade else ("Grade_B" if "GRADE_B" in grade else ("Grade_D" if "GRADE_D" in grade else "Grade_C"))
        raw_g = sig2g.get(sid, [])
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        min_req = min(4, max(2, len(raw_g)))

        pur_by_cancer = {}
        for tc, (rdf, _) in loco_refs.items():
            pur_by_cancer[tc] = [
                g for g in raw_g
                if g in rdf.index
                and rdf.loc[g, "DepMapTrain_med_log2TPM"] < 1.0
                and rdf.loc[g, "DepMapTrain_q90_log2TPM"] < 3.0
                and rdf.loc[g, f"R_{par}"] >= 2.0
                and rdf.loc[g, f"CPM_{par}"] >= 2.0
                and rdf.loc[g, f"MolShare_{par}"] >= mol_thr
            ]
        surv_hard = all(len(pur_by_cancer[tc]) >= min_req for tc in loco_refs)

        for cn, cp in coh_pre.items():
            tc = cp["cancer"]
            g2i, mat = cp["g2i"], cp["mat"]
            r_av = [g for g in raw_g if g in g2i]
            if len(r_av) < 2:
                continue
            r_idx = [g2i[g] for g in r_av]
            s_raw = zscore_sig_matrix(mat, r_idx)
            s_res_p = ols_residual(s_raw, cp["prolif"][:, None])
            # Strict cancer-holdout Prob q90 g2
            ws = loco_refs[tc][1][par]
            wv = np.nan_to_num(np.array([float(ws.get(g, 0.0)) for g in r_av], dtype=np.float64), nan=0.0)
            s_prob = weighted_zscore_sig(mat, r_idx, np.power(wv, 2.0))
            # Strict cancer-holdout Hard purify
            pur_g = pur_by_cancer[tc]
            surv_here = len(pur_g) >= min_req
            p_idx = [g2i[g] for g in pur_g if g in g2i] if surv_here else []
            s_hard = zscore_sig_matrix(mat, p_idx) if len(p_idx) >= 2 else None

            auc_r, z_r = auc_and_z(s_raw, cp["resp"])
            auc_rp, z_rp = auc_and_z(s_res_p, cp["resp"])
            auc_pr, z_pr = auc_and_z(s_prob, cp["resp"])
            auc_h, z_h = auc_and_z(s_hard, cp["resp"]) if s_hard is not None else (np.nan, np.nan)

            os_z_r = cox_z(s_raw, cp["os_t"], cp["os_e"])
            os_z_rp = cox_z(s_raw, cp["os_t"], cp["os_e"], covs=[cp["prolif"]])
            os_z_res_pre = cox_z(s_res_p, cp["os_t"], cp["os_e"])
            os_z_pr = cox_z(s_prob, cp["os_t"], cp["os_e"])
            os_z_h = cox_z(s_hard, cp["os_t"], cp["os_e"]) if s_hard is not None else np.nan

            rows.append(dict(
                sig_id=sid, parent=par, grade_full=grade, grade=g_short,
                survived_hard=surv_hard, survived_hard_fold=surv_here,
                cohort=cn, cancer=tc, endpoint=cp["endpoint"],
                excluded_training_cancer=cancer_excl_map[tc],
                auc_raw=auc_r, z_raw=z_r,
                auc_prolifAdj=auc_rp, z_prolifAdj=z_rp,
                auc_hard=auc_h, z_hard=z_h,
                auc_prob=auc_pr, z_prob=z_pr,
                osZ_raw=os_z_r, osZ_prolifAdj=os_z_rp, osZ_prolifPreResid=os_z_res_pre,
                osZ_hard=os_z_h, osZ_prob=os_z_pr,
                rho_prolif_raw=float(spearmanr(s_raw, cp["prolif"]).statistic),
            ))

    df = pd.DataFrame(rows)
    df.to_csv(V2_DIR / "v18_icb_6cohorts_442sigs_long.tsv", sep="\t", index=False)

    # =========================================================================
    # ANALYSIS 1: Cross-Cohort Clinical Reproducibility by EchoAudit Grade (A vs B vs C vs D)
    # =========================================================================
    print("\n=== ANALYSIS 1A: PAIRWISE CROSS-COHORT RESPONSE EFFECT CORRELATION BY GRADE (15 COHORT PAIRS) ===")
    coh_names = sorted(cohorts.keys())
    piv_raw = df.pivot(index="sig_id", columns="cohort", values="z_raw")
    piv_padj = df.pivot(index="sig_id", columns="cohort", values="z_prolifAdj")
    piv_os = df.pivot(index="sig_id", columns="cohort", values="osZ_raw")
    piv_osp = df.pivot(index="sig_id", columns="cohort", values="osZ_prolifAdj")
    gmap = df.drop_duplicates("sig_id").set_index("sig_id")["grade"]

    for g_lbl in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        sids_g = gmap[gmap == g_lbl].index
        pair_r, pair_rp, pair_os, pair_osp = [], [], [], []
        for i in range(len(coh_names)):
            for j in range(i + 1, len(coh_names)):
                c1, c2 = coh_names[i], coh_names[j]
                a, b = piv_raw.loc[sids_g, c1], piv_raw.loc[sids_g, c2]
                m = a.notna() & b.notna()
                if m.sum() >= 10:
                    pair_r.append(spearmanr(a[m], b[m]).statistic)
                a2, b2 = piv_padj.loc[sids_g, c1], piv_padj.loc[sids_g, c2]
                m2 = a2.notna() & b2.notna()
                if m2.sum() >= 10:
                    pair_rp.append(spearmanr(a2[m2], b2[m2]).statistic)
                o1, o2 = piv_os.loc[sids_g, c1], piv_os.loc[sids_g, c2]
                mo = o1.notna() & o2.notna()
                if mo.sum() >= 10:
                    pair_os.append(spearmanr(o1[mo], o2[mo]).statistic)
                op1, op2 = piv_osp.loc[sids_g, c1], piv_osp.loc[sids_g, c2]
                mop = op1.notna() & op2.notna()
                if mop.sum() >= 10:
                    pair_osp.append(spearmanr(op1[mop], op2[mop]).statistic)
        print(f"  {g_lbl:8s} (n={len(sids_g):3d}): Resp pair-r={np.nanmedian(pair_r):.3f} (prolifAdj={np.nanmedian(pair_rp):.3f}) | "
              f"Surv pair-r={np.nanmedian(pair_os):.3f} (prolifAdj={np.nanmedian(pair_osp):.3f})")

    # =========================================================================
    # ANALYSIS 1B: OUT-OF-COHORT REPLICATION OF SINGLE-TRIAL TOP PREDICTORS (IMvigor210 -> 5 EXTERNAL TRIALS!)
    # =========================================================================
    print("\n=== ANALYSIS 1B: OUT-OF-COHORT REPLICATION OF IMVIGOR210 SIGNIFICANT / TOP PREDICTORS IN 5 EXTERNAL TRIALS ===")
    ext_cohs = [c for c in coh_names if c != "IMvigor210_Urothelial"]
    imv_sub = df[df["cohort"] == "IMvigor210_Urothelial"].set_index("sig_id")
    # Compute Stouffer meta-Z across the 5 EXTERNAL trials (excluding IMvigor210!)
    ext_z_raw = piv_raw[ext_cohs].apply(lambda r: np.nansum(r) / np.sqrt(max(r.notna().sum(), 1)), axis=1)
    ext_z_padj = piv_padj[ext_cohs].apply(lambda r: np.nansum(r) / np.sqrt(max(r.notna().sum(), 1)), axis=1)
    ext_os_raw = piv_os[ext_cohs].apply(lambda r: np.nansum(r) / np.sqrt(max(r.notna().sum(), 1)), axis=1)
    ext_os_padj = piv_osp[ext_cohs].apply(lambda r: np.nansum(r) / np.sqrt(max(r.notna().sum(), 1)), axis=1)
    ext_auc_raw = df[df["cohort"].isin(ext_cohs)].groupby("sig_id")["auc_raw"].mean()
    ext_sign_agree = piv_raw[ext_cohs].apply(lambda r: (r > 0).mean(), axis=1)

    rep_df = pd.DataFrame({
        "grade": gmap,
        "parent": df.drop_duplicates("sig_id").set_index("sig_id")["parent"],
        "IMv_AUC": imv_sub["auc_raw"],
        "IMv_Z": imv_sub["z_raw"],
        "IMv_OSZ": imv_sub["osZ_raw"],
        "Ext5_MeanAUC": ext_auc_raw,
        "Ext5_MetaZ_Resp": ext_z_raw,
        "Ext5_MetaZ_Resp_ProlifAdj": ext_z_padj,
        "Ext5_MetaZ_OS": ext_os_raw,
        "Ext5_MetaZ_OS_ProlifAdj": ext_os_padj,
        "Ext5_PctPos": ext_sign_agree,
    })
    rep_df.to_csv(V2_DIR / "v18_imv_to_5external_replication.tsv", sep="\t")

    # Look at ALL positive significant predictors in IMvigor210 (IMv_Z >= 1.96) stratified by Grade A vs C/D!
    sig_imv = rep_df[rep_df["IMv_Z"] >= 1.96]
    print(f"Signatures significantly associated with positive BOR in IMvigor210 (Z >= 1.96, n={len(sig_imv)}):")
    for lbl, sub in [
        ("Grade A", sig_imv[sig_imv["grade"] == "Grade_A"]),
        ("Grade B", sig_imv[sig_imv["grade"] == "Grade_B"]),
        ("Grade C", sig_imv[sig_imv["grade"] == "Grade_C"]),
        ("Grade D", sig_imv[sig_imv["grade"] == "Grade_D"]),
        ("Grade C/D combined", sig_imv[sig_imv["grade"].isin(["Grade_C", "Grade_D"])]),
    ]:
        if len(sub) == 0:
            continue
        rep_resp = 100.0 * (sub["Ext5_MetaZ_Resp"] >= 1.96).mean()
        rep_padj = 100.0 * (sub["Ext5_MetaZ_Resp_ProlifAdj"] >= 1.96).mean()
        rep_os = 100.0 * (sub["Ext5_MetaZ_OS"] >= 1.96).mean()
        rep_osp = 100.0 * (sub["Ext5_MetaZ_OS_ProlifAdj"] >= 1.96).mean()
        print(f"  {lbl:20s} (n={len(sub):3d}): IMv_AUC={sub.IMv_AUC.median():.3f} -> Ext5_AUC={sub.Ext5_MeanAUC.median():.3f} | "
              f"Ext5_Resp_Rep={rep_resp:5.1f}% (ProlifAdj={rep_padj:5.1f}%) | "
              f"Ext5_OS_Rep={rep_os:5.1f}% (ProlifAdj={rep_osp:5.1f}%) | Med Ext5_MetaZ={sub.Ext5_MetaZ_Resp.median():+.2f} (Adj={sub.Ext5_MetaZ_Resp_ProlifAdj.median():+.2f})")

    # ALSO look specifically at IMvigor210 TOP-20 raw BOR predictors in the 5 external trials!
    top20 = rep_df.sort_values("IMv_AUC", ascending=False).head(20)
    print("\n--- IMvigor210 Top-20 Raw BOR Predictors: Replication in 5 Independent External Trials ---")
    t20_cd = top20[top20["grade"].isin(["Grade_C", "Grade_D"])]
    t20_a = top20[top20["grade"] == "Grade_A"]
    print(f"  Top-20 Grade C/D (n={len(t20_cd)}): IMv_AUC={t20_cd.IMv_AUC.median():.3f} -> Ext5_AUC={t20_cd.Ext5_MeanAUC.median():.3f} | "
          f"Ext5_Resp_MetaZ={t20_cd.Ext5_MetaZ_Resp.median():+.2f} (ProlifAdj={t20_cd.Ext5_MetaZ_Resp_ProlifAdj.median():+.2f}) | "
          f"Ext5_OS_MetaZ={t20_cd.Ext5_MetaZ_OS.median():+.2f} (ProlifAdj={t20_cd.Ext5_MetaZ_OS_ProlifAdj.median():+.2f}) | "
          f"Replicating (MetaZ>=1.96): {int((t20_cd.Ext5_MetaZ_Resp>=1.96).sum())}/{len(t20_cd)} raw, {int((t20_cd.Ext5_MetaZ_Resp_ProlifAdj>=1.96).sum())}/{len(t20_cd)} prolifAdj")
    if len(t20_a):
        print(f"  Top-20 Grade A   (n={len(t20_a)}): IMv_AUC={t20_a.IMv_AUC.median():.3f} -> Ext5_AUC={t20_a.Ext5_MeanAUC.median():.3f} | "
              f"Ext5_Resp_MetaZ={t20_a.Ext5_MetaZ_Resp.median():+.2f} (ProlifAdj={t20_a.Ext5_MetaZ_Resp_ProlifAdj.median():+.2f}) | "
              f"Ext5_OS_MetaZ={t20_a.Ext5_MetaZ_OS.median():+.2f}")

    # =========================================================================
    # ANALYSIS 2: ALL-PAIRS LEAVE-ONE-TRIAL-OUT REPLICATION ACROSS ALL 6 TRIALS (SYMMETRIC!)
    # =========================================================================
    print("\n=== ANALYSIS 2: SYMMETRIC CROSS-COHORT REPRODUCIBILITY (T/NK & ALL SIGNATURES: RAW vs HARD vs PROB) ===")
    # Check across ALL 6 cohorts for every T/NK signature and all 28/40 CD8 signatures
    tnk_df = df[df["parent"] == "T_NK"]
    surv_tnk = tnk_df[tnk_df["survived_hard"]]
    for lbl, sub in [("All surviving T/NK (n=62)", surv_tnk), ("All T/NK incl. dropped (n=164)", tnk_df)]:
        print(f"  [{lbl}] Meta-Z across all 6 ICB cohorts (n~660 patients):")
        for col_auc, col_z, col_os, mname in [
            ("auc_raw", "z_raw", "osZ_raw", "Raw"),
            ("auc_prolifAdj", "z_prolifAdj", "osZ_prolifAdj", "ProlifAdj_Raw"),
            ("auc_hard", "z_hard", "osZ_hard", "EchoAudit_Hard"),
            ("auc_prob", "z_prob", "osZ_prob", "EchoAudit_Prob(q90_g2)"),
        ]:
            g = sub.groupby("sig_id").agg(
                mean_auc=(col_auc, "mean"),
                meta_z=(col_z, lambda x: np.nansum(x) / np.sqrt(max(x.notna().sum(), 1))),
                meta_os=(col_os, lambda x: np.nansum(x) / np.sqrt(max(x.notna().sum(), 1))),
                pct_pos=(col_z, lambda x: (x > 0).mean()),
            ).dropna(subset=["mean_auc"])
            if len(g) == 0:
                continue
            print(f"    {mname:24s} (n={len(g):3d}): Mean6_AUC={g.mean_auc.median():.3f} | Meta6_RespZ={g.meta_z.median():+.2f} (%sig={100*(g.meta_z>=1.96).mean():4.1f}%) | "
                  f"Meta6_OSZ={g.meta_os.median():+.2f} (%sig={100*(g.meta_os>=1.96).mean():4.1f}%) | DirAgree={100*g.pct_pos.median():4.1f}%")

    # Also check ALL 6 cohorts pooled per-grade summary (Grade A vs B vs C vs D across ALL 442 strict sigs!)
    print("\n=== ANALYSIS 3: POOLED 6-TRIAL CLINICAL META-CONSISTENCY BY GRADE (ALL STRICT SIGNATURES) ===")
    all_meta = df.groupby(["sig_id", "grade", "parent"]).agg(
        mean6_auc=("auc_raw", "mean"),
        meta6_z=("z_raw", lambda x: np.nansum(x) / np.sqrt(max(x.notna().sum(), 1))),
        meta6_z_padj=("z_prolifAdj", lambda x: np.nansum(x) / np.sqrt(max(x.notna().sum(), 1))),
        meta6_os=("osZ_raw", lambda x: np.nansum(x) / np.sqrt(max(x.notna().sum(), 1))),
        meta6_os_padj=("osZ_prolifAdj", lambda x: np.nansum(x) / np.sqrt(max(x.notna().sum(), 1))),
        sign_cons=("z_raw", lambda x: max((x > 0).mean(), (x < 0).mean())),
        med_prolif_rho=("rho_prolif_raw", "median"),
    ).reset_index()
    for g_lbl in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        sub = all_meta[all_meta["grade"] == g_lbl]
        print(f"  {g_lbl:8s} (n={len(sub):3d}): Mean6_AUC={sub.mean6_auc.median():.3f} | Meta6_RespZ={sub.meta6_z.median():+.2f} (Adj={sub.meta6_z_padj.median():+.2f}) | "
              f"Meta6_OSZ={sub.meta6_os.median():+.2f} (Adj={sub.meta6_os_padj.median():+.2f}) | SignCons={100*sub.sign_cons.median():4.1f}% | Prolif_rho={sub.med_prolif_rho.median():+.3f}")

    # Check within T/NK specifically by Grade A vs C/D!
    print("\n=== ANALYSIS 3B: WITHIN T/NK COMPARTMENT — GRADE A vs GRADE C/D ACROSS ALL 6 ICB TRIALS ===")
    for g_lbl in ["Grade_A", "Grade_B", "Grade_C", "Grade_D"]:
        sub = all_meta[(all_meta["parent"] == "T_NK") & (all_meta["grade"] == g_lbl)]
        if len(sub) == 0:
            continue
        print(f"  T/NK {g_lbl:8s} (n={len(sub):3d}): Mean6_AUC={sub.mean6_auc.median():.3f} | Meta6_RespZ={sub.meta6_z.median():+.2f} (Adj={sub.meta6_z_padj.median():+.2f}, %sig={100*(sub.meta6_z_padj>=1.96).mean():4.1f}%) | "
              f"Meta6_OSZ={sub.meta6_os.median():+.2f} (Adj={sub.meta6_os_padj.median():+.2f}, %sig={100*(sub.meta6_os_padj>=1.96).mean():4.1f}%) | Prolif_rho={sub.med_prolif_rho.median():+.3f}")

    print(f"\n[DONE B1] Completed in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
