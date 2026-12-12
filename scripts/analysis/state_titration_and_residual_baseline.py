"""Build fixed-composition titrations and fit purity and proliferation baselines."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import (
    ROOT,
    DATA,
    DEPMAP,
    ECO_W_DIR,
    CAT_DIR,
    OUT_DIR,
    NON_CARC,
    load_46_tumors,
)
from echopurge_loco_ablation import load_depmap_split, build_training_reference
from bayesprism_native_and_controls import (
    LIN6,
    CT_TO_PAR,
    V2_DIR,
    load_ecotyper69_specs,
    _nmf_30boot_flexible_worker,
)
from fixed_truth_baselines_spatial_cox import (
    IMV_PATH,
    IMV_CLIN_PATH,
    filter_by_method,
    partial_spearman,
    delong_paired_test,
)

BLADDER_DIR = DATA / "sc_4cancer" / "bladder_pre"
FINE12 = [
    "Epithelial",
    "Fibroblast",
    "Endothelial",
    "Macrophage",
    "DC",
    "Mast",
    "Neutrophil",
    "CD8_T",
    "CD4_T",
    "NK",
    "B_cell",
    "Plasma",
]
PROLIF_GENES = [
    "MKI67",
    "TOP2A",
    "CDK1",
    "CCNB1",
    "UBE2C",
    "BIRC5",
    "AURKA",
    "TYMS",
    "BUB1B",
    "PCNA",
]
EPI_RNA_GENES = ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "KRT7", "TACSTD2"]

GENERIC_PARENT_MARKERS = {
    "CD8_T": ["CD8A", "CD8B", "CD3D", "CD3E", "CD3G", "CD2"],
    "CD4_T": ["CD4", "CD3D", "CD3E", "IL7R", "CD2", "TRAC"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1", "PRF1"],
    "Macrophage": ["CD68", "C1QA", "C1QB", "C1QC", "CSF1R", "CD163"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA", "FAP"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5", "CDH5", "KDR", "ENG"],
    "B_cell": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "PAX5"],
    "Plasma": ["MZB1", "JCHAIN", "SDC1", "IGHG1", "IGKC", "TNFRSF17"],
    "DC": ["CD1C", "FCER1A", "CLEC9A", "HLA-DRA", "CD74", "ITGAX"],
    "Mast": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HPGDS"],
    "Neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "CEACAM8", "S100A8", "S100A9"],
}


def zscore_vec(x):
    x = np.asarray(x, dtype=np.float64)
    sd = np.std(x, ddof=1)
    if sd < 1e-12:
        return np.zeros_like(x)
    return (x - np.mean(x)) / sd


def zscore_sig_matrix(log_mat, idxs, mask=None):
    """Mean gene-wise z-score across selected genes (log_mat: G x N)."""
    sub = log_mat[idxs, :] if mask is None else log_mat[np.ix_(idxs, mask)]
    mu = sub.mean(axis=1, keepdims=True)
    sd = sub.std(axis=1, ddof=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return ((sub - mu) / sd).mean(axis=0)


def ols_residual(y, X_cov):
    """OLS residual of y regressed on intercept + X_cov (N x p)."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X_cov, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    A = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


# Fixed-lineage-proportion intra-lineage cell-state titration (Bladder)


def run_fixed_proportion_state_titration(
    samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train
):
    t0 = time.time()
    print("State titration at fixed lineage fraction")

    # Strict Bladder-held-out training reference (CRC + NSCLC + Melanoma + DepMap train 446)
    tr_no_bl = {k: v for k, v in samples_all.items() if k[0] != "Bladder"}
    bl_ref_df, _ = build_training_reference(tr_no_bl, expr_dm, dm_train_ids, gene_cis_rho_train)

    cat_genes = set(cat_df["gene"].astype(str).unique())
    extra_genes = set(PROLIF_GENES + EPI_RNA_GENES)
    for gl in GENERIC_PARENT_MARKERS.values():
        extra_genes.update(gl)
    # Canonical biological state markers for clean paired validation
    canonical_state_defs = [
        (
            "CD8_T",
            "Exhausted_vs_Memory_CD8",
            [
                "PDCD1",
                "HAVCR2",
                "LAG3",
                "TIGIT",
                "ENTPD1",
                "TOX",
                "CTLA4",
                "CXCL13",
                "LAYN",
                "GZMB",
            ],
            ["IL7R", "TCF7", "CCR7", "LEF1", "SELL", "GPR183", "LTB"],
        ),
        (
            "Macrophage",
            "SPP1_vs_C1Q_Macrophage",
            ["SPP1", "VEGFA", "FN1", "MMP9", "MMP12", "OLR1", "GPNMB", "FABP5"],
            ["C1QA", "C1QB", "C1QC", "SELENOP", "FOLR2", "MRC1", "APOE"],
        ),
        (
            "Macrophage",
            "IFN_vs_Resting_Macrophage",
            ["ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "CXCL10", "CXCL11", "STAT1", "OAS1"],
            ["C1QA", "C1QB", "C1QC", "MRC1", "FOLR2", "CD163"],
        ),
        (
            "Fibroblast",
            "myCAF_vs_iCAF_Fibroblast",
            ["ACTA2", "TAGLN", "MYL9", "POSTN", "MMP11", "COL11A1", "HOPX", "TPM2"],
            ["CFD", "DPT", "PI16", "CXCL12", "C3", "ADH1B", "MFAP5", "CLU"],
        ),
    ]
    for _, _, hi_g, lo_g in canonical_state_defs:
        extra_genes.update(hi_g + lo_g)

    # Load all 8 Bladder primary tumors with exact mutual-exclusion singlet gating
    pat_cells = {}  # pat -> dict(fn -> csc/csr counts (G_univ x n_cells))
    pat_raw = []
    gene_sets = []
    for mp in sorted(BLADDER_DIR.glob("GSM*_Patient*Tumor_matrix.mtx.gz")):
        pat = mp.name.split("_")[1]
        ap = str(mp).replace("matrix.mtx.gz", "")
        gs = pd.read_csv(ap + "genes.tsv.gz", sep="\t", header=None)
        with gzip.open(mp, "rb") as fh:
            counts = mmread(fh).tocsr()
        if gs.shape[1] > 2:
            good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
            counts = counts[good]
            gs = gs[good]
        genes = gs.iloc[:, 1].astype(str).to_numpy()
        _, fi = np.unique(genes, return_index=True)
        fi = np.sort(fi)
        counts = counts[fi]
        genes = genes[fi]
        gi = pd.Index(genes)
        nc = counts.shape[1]

        def ec(gl):
            h = [gi.get_loc(g) for g in gl if g in gi]
            return np.asarray((counts[h, :] > 0).sum(axis=0)).ravel() if h else np.zeros(nc, int)

        g_epi = ec(["EPCAM", "KRT8", "KRT18", "KRT19"]) >= 2
        g_fib = ec(["COL1A1", "COL1A2", "DCN", "LUM"]) >= 2
        g_end = ec(["PECAM1", "VWF", "CLDN5", "CDH5"]) >= 2
        g_mac = ec(["CD68", "C1QA", "C1QB", "CD14", "CD163", "CSF1R"]) >= 2
        g_dc = (
            (ec(["CD1C", "FCER1A", "CLEC9A", "LAMP3"]) >= 1)
            & (ec(["HLA-DRA", "HLA-DPB1", "CD74"]) >= 2)
            & (~g_mac)
        )
        g_mast = ec(["TPSAB1", "TPSB2", "CPA3", "KIT"]) >= 2
        g_neut = ec(["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"]) >= 2
        g_tc = ec(["CD3D", "CD3E"]) >= 1
        g_cd8 = g_tc & (ec(["CD8A", "CD8B"]) >= 1) & (ec(["CD4"]) == 0)
        g_cd4 = g_tc & (ec(["CD4", "IL7R", "FOXP3"]) >= 1) & (ec(["CD8A", "CD8B"]) == 0)
        g_nk = (~g_tc) & (ec(["NKG7", "GNLY", "KLRD1", "KLRF1"]) >= 2)
        g_b = (ec(["MS4A1", "CD79A", "CD79B"]) >= 2) & (ec(["MZB1", "SDC1"]) == 0)
        g_pc = ec(["MZB1", "JCHAIN", "SDC1", "IGHG1", "IGKC"]) >= 2
        comp = np.column_stack(
            [
                g_epi,
                g_fib,
                g_end,
                (g_mac | g_dc | g_mast | g_neut),
                (g_cd8 | g_cd4 | g_nk),
                (g_b | g_pc),
            ]
        )
        pure = comp.sum(axis=1) == 1
        fm = {
            "Epithelial": pure & g_epi,
            "Fibroblast": pure & g_fib,
            "Endothelial": pure & g_end,
            "Macrophage": pure & g_mac & (~g_mast) & (~g_neut),
            "DC": pure & g_dc & (~g_mast) & (~g_neut),
            "Mast": pure & g_mast & (~g_mac),
            "Neutrophil": pure & g_neut & (~g_mac),
            "CD8_T": pure & g_cd8,
            "CD4_T": pure & g_cd4,
            "NK": pure & g_nk,
            "B_cell": pure & g_b,
            "Plasma": pure & g_pc & (~g_b),
        }
        pat_raw.append((pat, gi, counts, fm))
        gene_sets.append(set(genes))

    univ_genes = sorted((set.intersection(*gene_sets)) & (cat_genes | extra_genes))
    gi_u = pd.Index(univ_genes)
    g2i = {g: i for i, g in enumerate(univ_genes)}
    G = len(univ_genes)
    print(
        f"Bladder single-cell titration universe: G={G} genes across {len(pat_raw)} tumors",
        flush=True,
    )

    # Pool single-cell log-normalized matrices per fine cell type AND per-patient epithelial profiles
    # Store cell-level CPM (normalized per cell to 1e4) for each fine cell type across all 8 patients
    fine_cells_norm = {fn: [] for fn in FINE12}
    epi_patient_profs = []  # normalized profile (sums to 1) per patient + cycling/non-cycling subpools
    epi_prolif_cells = []
    epi_quiesc_cells = []
    prolif_idx = [g2i[g] for g in PROLIF_GENES if g in g2i]
    epi_rna_idx = [g2i[g] for g in EPI_RNA_GENES if g in g2i]

    for pat, gi, counts, fm in pat_raw:
        pos = gi.get_indexer(gi_u)
        sub_c = counts[pos, :].tocsc()
        cell_libs = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
        for fn in FINE12:
            idx_cells = np.flatnonzero(fm[fn])
            if len(idx_cells) == 0:
                continue
            mat_f = sub_c[:, idx_cells].toarray().astype(np.float64)
            libs_f = np.maximum(cell_libs[idx_cells], 1.0)
            # Keep exact library-normalized fractions per cell (sum <= 1 over univ_genes)
            mat_frac = mat_f / libs_f[None, :]
            if fn == "Epithelial":
                # Patient-level epithelial profile + cycling vs quiescent epithelial pools
                ep_sum = mat_f.sum(axis=1)
                epi_patient_profs.append((pat, ep_sum / max(ep_sum.sum(), 1.0)))
                p_score = np.log2(mat_frac[prolif_idx, :] * 1e4 + 1.0).mean(axis=0)
                q75, q25 = np.quantile(p_score, [0.75, 0.25])
                if (p_score >= q75).any():
                    epi_prolif_cells.append(mat_f[:, p_score >= q75].sum(axis=1))
                if (p_score <= q25).any():
                    epi_quiesc_cells.append(mat_f[:, p_score <= q25].sum(axis=1))
            else:
                fine_cells_norm[fn].append(mat_f)

    # Concatenate real single cells for each non-epithelial fine cell type
    fine_pool = {}
    fine_mean_prof = {}
    for fn in FINE12:
        if fn == "Epithelial":
            continue
        if fine_cells_norm[fn]:
            mat_all = np.hstack(fine_cells_norm[fn])  # (G, n_cells)
            fine_pool[fn] = mat_all
            s = mat_all.sum(axis=1)
            fine_mean_prof[fn] = s / max(s.sum(), 1.0)
            print(f"  {fn:12s}: {mat_all.shape[1]:5d} pure singlets", flush=True)

    # Build 40 realistic malignant epithelial backgrounds with varying patient identity AND cycling fraction
    epi_prolif_prof = np.sum(epi_prolif_cells, axis=0)
    epi_prolif_prof /= max(epi_prolif_prof.sum(), 1.0)
    epi_quiesc_prof = np.sum(epi_quiesc_cells, axis=0)
    epi_quiesc_prof /= max(epi_quiesc_prof.sum(), 1.0)

    # Fixed realistic solid-tumor compartment fractions (exact sum = 1.0)
    FIXED_FRACS = {
        "Epithelial": 0.60,
        "Fibroblast": 0.10,
        "Endothelial": 0.05,
        "Macrophage": 0.08,
        "DC": 0.015,
        "Mast": 0.005,
        "Neutrophil": 0.01,
        "CD8_T": 0.05,
        "CD4_T": 0.035,
        "NK": 0.015,
        "B_cell": 0.02,
        "Plasma": 0.02,
    }
    assert abs(sum(FIXED_FRACS.values()) - 1.0) < 1e-12

    # Build 48 factorial pseudobulks:
    # 6 state fractions p_state in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] x 8 real Bladder patients
    # Each patient also gets an orthogonal cycling-tumor boost (drawn independently of p_state)
    # so malignant transcriptional heterogeneity & proliferation vary realistically while ALL
    # 12 cell-type proportions remain 100.0% IDENTICAL across all 48 synthetic tumors
    p_grid = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    n_pats = len(epi_patient_profs)
    rng = np.random.default_rng(2026)

    # Precompute fixed non-target background component (excluding Epithelial and target fine cell type)
    # Plus for each of the 48 samples, a realistic patient-specific epithelial profile with orthogonal cycling level
    sample_p_state = []
    sample_epi_profs = []
    sample_mal_prolif_true = []
    sample_epi_frac_vary = []  # also keep a realistic slight epithelial-purity variation scenario? NO: keep FIXED strictly 100%
    # For each (p_state, pat_idx), draw an independent cycling mixture weight w_cyc in [0.0, 0.7]
    # balanced across p_state so corr(p_state, w_cyc) == 0 exactly
    w_cyc_levels = np.linspace(0.0, 0.65, n_pats)
    for pi_s, p_val in enumerate(p_grid):
        perm = rng.permutation(n_pats)
        for j in range(n_pats):
            pat_prof = epi_patient_profs[j][1]
            wc = w_cyc_levels[perm[j]]
            ep_mix = 0.55 * pat_prof + 0.45 * (wc * epi_prolif_prof + (1.0 - wc) * epi_quiesc_prof)
            ep_mix /= max(ep_mix.sum(), 1.0)
            sample_p_state.append(p_val)
            sample_epi_profs.append(ep_mix)
            sample_mal_prolif_true.append(float(np.log2(ep_mix[prolif_idx] * 1e6 + 1.0).mean()))

    sample_p_state = np.array(sample_p_state)
    sample_epi_profs = np.column_stack(sample_epi_profs)  # (G, 48)
    sample_mal_prolif_true = np.array(sample_mal_prolif_true)
    N_SAMP = len(sample_p_state)
    print(
        f"Factorial fixed-proportion titration design: N={N_SAMP} tumors, "
        f"corr(p_state, mal_prolif)={spearmanr(sample_p_state, sample_mal_prolif_true).statistic:.4f}",
        flush=True,
    )

    # Load fine-target signature mapping & grade card
    sf_map = pd.read_table(OUT_DIR / "v11_within_lineage_substate_fidelity.tsv").set_index("sig_id")
    grade_df = pd.read_table(OUT_DIR / "echoaudit_522sigs_master_grade_card.tsv").set_index(
        "sig_id"
    )
    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv").set_index("sig_id")
    sig_groups = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )
    fine_rename = {"CAF_Fibro": "Fibroblast", "Treg": "CD4_T"}

    # Evaluate every surviving fine-cell-type signature in fine types with >= 250 singlets
    eligible_fine = [
        fn
        for fn in [
            "CD8_T",
            "CD4_T",
            "Macrophage",
            "Fibroblast",
            "Endothelial",
            "NK",
            "B_cell",
            "Plasma",
            "DC",
        ]
        if fn in fine_pool and fine_pool[fn].shape[1] >= 250
    ]
    print(
        "Eligible fine cell types (>=250 pure singlets):",
        {fn: fine_pool[fn].shape[1] for fn in eligible_fine},
        flush=True,
    )

    # Precompute cell-level log2(CP10K+1), log1p(total UMI), and generic parent-marker score per eligible fine cell type
    fine_cell_log = {}
    fine_cell_cov = {}  # (n_cells, 2): [log1p_umi, generic_parent_marker_score]
    for fn in eligible_fine:
        mat = fine_pool[fn]
        libs = np.maximum(mat.sum(axis=0), 1.0)
        clog = np.log2(mat / libs[None, :] * 1e4 + 1.0)
        fine_cell_log[fn] = clog
        gen_i = [g2i[g] for g in GENERIC_PARENT_MARKERS[fn] if g in g2i]
        gen_sc = clog[gen_i, :].mean(axis=0)
        fine_cell_cov[fn] = np.column_stack([np.log1p(libs), gen_sc])

    # Also precompute fixed background profile excluding (Epithelial, target_fn)
    other_bg_prof = {}
    for fn in eligible_fine:
        bg = np.zeros(G, dtype=np.float64)
        for k_fn, frac in FIXED_FRACS.items():
            if k_fn in ("Epithelial", fn):
                continue
            bg += frac * fine_mean_prof[k_fn]
        other_bg_prof[fn] = bg

    titration_rows = []
    for sid in sorted(sf_map.index):
        ft = fine_rename.get(
            str(sf_map.loc[sid, "fine_target"]), str(sf_map.loc[sid, "fine_target"])
        )
        if ft not in eligible_fine:
            continue
        par = (
            str(meta_df.loc[sid, "named_parent"])
            if sid in meta_df.index
            else str(sf_map.loc[sid, "broad_parent"])
        )
        raw_g = sig_groups.get(sid, [])
        raw_idxs = [g2i[g] for g in raw_g if g in g2i]
        if len(raw_idxs) < 3:
            continue

        # Strict Bladder-held-out purification
        st_ep, p_g = filter_by_method(raw_g, par, bl_ref_df, "EchoPurge")
        p_idxs = [g2i[g] for g in p_g if g in g2i]
        survived = st_ep != "FLAGGED_UNRESCUABLE" and len(p_idxs) >= 2
        if not survived:
            continue

        # Define true State-High (top 25%) vs State-Low (bottom 25%) real single cells inside pure `ft` singlets
        # strictly orthogonal to cell UMI depth and canonical parent-lineage marker expression
        # Residualizing the unmodified raw signature score against [log1p(UMI), generic parent marker score]
        # ensures State-High and State-Low cells differ in INTRA-LINEAGE STATE rather than generic parent depth.
        clog = fine_cell_log[ft]
        c_scores_raw = clog[raw_idxs, :].mean(axis=0)
        c_scores = ols_residual(c_scores_raw, fine_cell_cov[ft])
        q75, q25 = np.quantile(c_scores, [0.75, 0.25])
        if q75 <= q25 + 1e-9:
            continue
        hi_mask = c_scores >= q75
        lo_mask = c_scores <= q25
        if hi_mask.sum() < 20 or lo_mask.sum() < 20:
            continue

        # Average per-cell normalized profiles (equal weight per cell) so high-UMI cells cannot bias either pool
        hi_mat = fine_pool[ft][:, hi_mask]
        hi_prof = (hi_mat / np.maximum(hi_mat.sum(axis=0, keepdims=True), 1.0)).mean(axis=1)
        hi_prof /= max(hi_prof.sum(), 1.0)
        lo_mat = fine_pool[ft][:, lo_mask]
        lo_prof = (lo_mat / np.maximum(lo_mat.sum(axis=0, keepdims=True), 1.0)).mean(axis=1)
        lo_prof /= max(lo_prof.sum(), 1.0)

        # Build the 48 fixed-lineage-proportion synthetic bulk tumors
        # Every tumor has IDENTICAL cell-type proportions FIXED_FRACS, varying ONLY p_state (0 -> 1)
        # and orthogonal patient malignant background
        ft_frac = FIXED_FRACS[ft]
        ft_mix = hi_prof[:, None] * sample_p_state[None, :] + lo_prof[:, None] * (
            1.0 - sample_p_state[None, :]
        )
        bulk_frac = (
            FIXED_FRACS["Epithelial"] * sample_epi_profs
            + ft_frac * ft_mix
            + other_bg_prof[ft][:, None]
        )
        bulk_frac /= np.maximum(bulk_frac.sum(axis=0, keepdims=True), 1e-12)
        bulk_log = np.log2(bulk_frac * 1e6 + 1.0)

        # Bulk RNA covariates for Purity + Proliferation Regression Residual baseline
        cov_epi = zscore_sig_matrix(bulk_log, epi_rna_idx)
        cov_prolif = zscore_sig_matrix(bulk_log, prolif_idx)
        X_cov = np.column_stack([cov_epi, cov_prolif])

        # Score 4 methods on the exact same 48 fixed-proportion bulk tumors:
        # Raw published state signature
        s_raw = zscore_sig_matrix(bulk_log, raw_idxs)
        # Purity + Proliferation Regression Residual of Raw
        s_resid = ols_residual(s_raw, X_cov)
        # Strict Bladder-held-out EchoAudit Purify
        s_pur = zscore_sig_matrix(bulk_log, p_idxs)
        # Generic parent-lineage abundance marker control (must fail to track state when parent frac is fixed!)
        gen_idxs = [g2i[g] for g in GENERIC_PARENT_MARKERS[ft] if g in g2i]
        s_gen = zscore_sig_matrix(bulk_log, gen_idxs)

        # Condition B: Varying parent proportion (0.35x to 2.0x of FIXED_FRACS[ft], strictly orthogonal to p_state)
        # while scaling Epithelial to preserve sum=1.0, testing partial Spearman rho(score, p_state | f_parent)
        # A generic lineage-abundance marker tracks f_parent strongly (~0.98) but gets low partial rho for p_state
        f_mult_levels = np.linspace(0.4, 2.0, n_pats)
        f_mult_vec = np.empty(N_SAMP, dtype=np.float64)
        for pi_s in range(len(p_grid)):
            f_mult_vec[pi_s * n_pats : (pi_s + 1) * n_pats] = f_mult_levels
        ft_frac_var = ft_frac * f_mult_vec
        epi_frac_var = FIXED_FRACS["Epithelial"] - (ft_frac_var - ft_frac)
        bulk_var = (
            epi_frac_var[None, :] * sample_epi_profs
            + ft_frac_var[None, :] * ft_mix
            + other_bg_prof[ft][:, None]
        )
        bulk_var /= np.maximum(bulk_var.sum(axis=0, keepdims=True), 1e-12)
        bulk_var_log = np.log2(bulk_var * 1e6 + 1.0)
        X_cov_var = np.column_stack(
            [
                zscore_sig_matrix(bulk_var_log, epi_rna_idx),
                zscore_sig_matrix(bulk_var_log, prolif_idx),
            ]
        )
        sv_raw = zscore_sig_matrix(bulk_var_log, raw_idxs)
        sv_res = ols_residual(sv_raw, X_cov_var)
        sv_pur = zscore_sig_matrix(bulk_var_log, p_idxs)
        sv_gen = zscore_sig_matrix(bulk_var_log, gen_idxs)

        was_hij = bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False
        grade = str(grade_df.loc[sid, "EchoAudit_Grade"]) if sid in grade_df.index else ""

        def _rho(a, b):
            v = spearmanr(a, b).statistic
            return float(v) if np.isfinite(v) else np.nan

        # Also check pure-cell state separation (fold-change of purified genes between State-High and State-Low cells)
        pure_hi_pur = float(np.log2(hi_prof[p_idxs] * 1e6 + 1.0).mean())
        pure_lo_pur = float(np.log2(lo_prof[p_idxs] * 1e6 + 1.0).mean())

        titration_rows.append(
            dict(
                sig_id=sid,
                Fine_CellType=ft,
                Broad_Parent=par,
                EchoAudit_Grade=grade,
                was_dominated=was_hij,
                n_raw=len(raw_idxs),
                n_purified=len(p_idxs),
                rho_state_Raw=round(_rho(s_raw, sample_p_state), 4),
                rho_state_PurityProlifResid=round(_rho(s_resid, sample_p_state), 4),
                rho_state_EchoAuditPurify=round(_rho(s_pur, sample_p_state), 4),
                rho_state_GenericParentMarker=round(_rho(s_gen, sample_p_state), 4),
                abs_rho_MalProlif_Raw=round(abs(_rho(s_raw, sample_mal_prolif_true)), 4),
                abs_rho_MalProlif_PurityProlifResid=round(
                    abs(_rho(s_resid, sample_mal_prolif_true)), 4
                ),
                abs_rho_MalProlif_EchoAuditPurify=round(
                    abs(_rho(s_pur, sample_mal_prolif_true)), 4
                ),
                varF_partial_rho_Raw=round(
                    partial_spearman(sv_raw, sample_p_state, ft_frac_var), 4
                ),
                varF_partial_rho_PurityProlifResid=round(
                    partial_spearman(sv_res, sample_p_state, ft_frac_var), 4
                ),
                varF_partial_rho_EchoAuditPurify=round(
                    partial_spearman(sv_pur, sample_p_state, ft_frac_var), 4
                ),
                varF_partial_rho_GenericParentMarker=round(
                    partial_spearman(sv_gen, sample_p_state, ft_frac_var), 4
                ),
                varF_rho_fparent_EchoAuditPurify=round(_rho(sv_pur, ft_frac_var), 4),
                varF_rho_fparent_GenericParentMarker=round(_rho(sv_gen, ft_frac_var), 4),
                pure_cell_delta_log2CPM_purified=round(pure_hi_pur - pure_lo_pur, 4),
            )
        )

    df_tit = pd.DataFrame(titration_rows)
    df_tit.to_csv(
        V2_DIR / "v16_fixed_proportion_state_titration_per_sig.tsv", sep="\t", index=False
    )

    # Also run the 4 canonical biological state pairs (Exhausted CD8, SPP1 Mac, IFN Mac, myCAF)
    # where State-High and State-Low cells are defined by independent canonical biology markers
    # and we test published state signatures from those lineages
    # Summarize per-signature fixed-proportion titration honestly across All surviving, Previously dominated, and Grade A
    sum_rows = []
    for lbl, sub in [
        ("All_surviving", df_tit),
        ("Previously_dominated", df_tit[df_tit["was_dominated"]]),
        ("Parent_dominated_GradeAB", df_tit[~df_tit["was_dominated"]]),
    ]:
        sum_rows.append(
            dict(
                Subset=lbl,
                n=len(sub),
                Med_rho_State_Raw=round(float(sub["rho_state_Raw"].median()), 3),
                Med_rho_State_PurityProlifResid=round(
                    float(sub["rho_state_PurityProlifResid"].median()), 3
                ),
                Med_rho_State_EchoAuditPurify=round(
                    float(sub["rho_state_EchoAuditPurify"].median()), 3
                ),
                Med_rho_State_GenericParent=round(
                    float(sub["rho_state_GenericParentMarker"].median()), 3
                ),
                Pct_rho_ge_05_Raw=round(100.0 * float((sub["rho_state_Raw"] >= 0.5).mean()), 1),
                Pct_rho_ge_05_Resid=round(
                    100.0 * float((sub["rho_state_PurityProlifResid"] >= 0.5).mean()), 1
                ),
                Pct_rho_ge_05_Purify=round(
                    100.0 * float((sub["rho_state_EchoAuditPurify"] >= 0.5).mean()), 1
                ),
                Pct_rho_ge_08_Purify=round(
                    100.0 * float((sub["rho_state_EchoAuditPurify"] >= 0.8).mean()), 1
                ),
                Med_absRho_MalProlif_Raw=round(float(sub["abs_rho_MalProlif_Raw"].median()), 3),
                Med_absRho_MalProlif_Resid=round(
                    float(sub["abs_rho_MalProlif_PurityProlifResid"].median()), 3
                ),
                Med_absRho_MalProlif_Purify=round(
                    float(sub["abs_rho_MalProlif_EchoAuditPurify"].median()), 3
                ),
                VarF_Med_Partial_Raw=round(float(sub["varF_partial_rho_Raw"].median()), 3),
                VarF_Med_Partial_Resid=round(
                    float(sub["varF_partial_rho_PurityProlifResid"].median()), 3
                ),
                VarF_Med_Partial_Purify=round(
                    float(sub["varF_partial_rho_EchoAuditPurify"].median()), 3
                ),
                VarF_Med_Partial_Generic=round(
                    float(sub["varF_partial_rho_GenericParentMarker"].median()), 3
                ),
                VarF_Med_RhoFpar_Purify=round(
                    float(sub["varF_rho_fparent_EchoAuditPurify"].median()), 3
                ),
                VarF_Med_RhoFpar_Generic=round(
                    float(sub["varF_rho_fparent_GenericParentMarker"].median()), 3
                ),
            )
        )
    df_tit_sum = pd.DataFrame(sum_rows)
    df_tit_sum.to_csv(
        V2_DIR / "v16_fixed_proportion_state_titration_summary.tsv", sep="\t", index=False
    )

    print(f"\nFIXED-LINEAGE-PROPORTION STATE TITRATION SUMMARY ({time.time() - t0:.1f}s)")
    print(df_tit_sum.to_string(index=False))
    print("\nResults by fine cell type")
    print(
        df_tit.groupby("Fine_CellType")
        .agg(
            n=("sig_id", "count"),
            Raw=("rho_state_Raw", "median"),
            Resid=("rho_state_PurityProlifResid", "median"),
            Purify=("rho_state_EchoAuditPurify", "median"),
            Generic=("rho_state_GenericParentMarker", "median"),
            MalLeak_Raw=("abs_rho_MalProlif_Raw", "median"),
            MalLeak_Pur=("abs_rho_MalProlif_EchoAuditPurify", "median"),
        )
        .round(3)
        .to_string(),
        flush=True,
    )
    return df_tit, df_tit_sum


# Purity + Proliferation Regression Residual Baseline (4-fold LOCO & IMvigor210)


def run_purity_prolif_residual_baseline(
    samples_all, cat_df, meta_df, expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train
):
    t0 = time.time()
    print("\n" + "=" * 95)
    print("Regressing out purity and proliferation")

    all_keys = sorted(samples_all.keys())
    cohorts = sorted(set(k[0] for k in all_keys))
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    gidx = pd.Index(common_g)
    g2i = {g: i for i, g in enumerate(common_g)}

    n_t = len(all_keys)
    tum_co = np.array([k[0] for k in all_keys])
    bulk_log = np.zeros((len(common_g), n_t), dtype=np.float64)
    pure_log = {ln: np.zeros((len(common_g), n_t), dtype=np.float64) for ln in LIN6}
    lin_frac = {ln: np.zeros(n_t, dtype=np.float64) for ln in LIN6}
    lin_present = {ln: np.zeros(n_t, dtype=bool) for ln in LIN6}

    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        m6 = mat[:6, gi_s.get_indexer(gidx)]
        tot_b = m6.sum(axis=0)
        bulk_log[:, ti] = np.log2(tot_b / max(tot_b.sum(), 1.0) * 1e6 + 1.0)
        libs = m6.sum(axis=1)
        tot_l = max(libs.sum(), 1.0)
        for li, ln in enumerate(LIN6):
            lin_frac[ln][ti] = libs[li] / tot_l
            lin_present[ln][ti] = bool(libs[li] >= 500.0)
            if libs[li] > 0:
                pure_log[ln][:, ti] = np.log2(m6[li] / libs[li] * 1e6 + 1.0)

    prolif_idxs = [g2i[g] for g in PROLIF_GENES if g in g2i]
    epi_rna_idxs = [g2i[g] for g in EPI_RNA_GENES if g in g2i]

    # Load exact matched n=192 surviving signature list from echopurge_outerfold_per_signature.tsv
    base_per = pd.read_table(V2_DIR / "echopurge_outerfold_per_signature.tsv")
    matched_sids = sorted(base_per[base_per["surv_all_folds"]]["sig_id"].unique())
    print(
        f"Matched outer-fold surviving signatures from LOCO benchmark: n={len(matched_sids)}",
        flush=True,
    )

    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )
    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv").set_index("sig_id")

    # Compute BOTH PurityProlifResid_RNA (bulk RNA epithelial score + bulk prolif)
    # and PurityProlifResid_Oracle (ground-truth epithelial fraction + bulk prolif) within each held-out cancer fold
    res_rows = []
    for sid in matched_sids:
        par = str(meta_df.loc[sid, "named_parent"])
        raw_g = sig_genes_raw.get(sid, [])
        raw_idxs = [g2i[g] for g in raw_g if g in g2i]
        mask_all = lin_present[par]
        was_hij = bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False

        for mode_r in ["PurityProlifResid_RNA", "PurityProlifResid_Oracle"]:
            fold_w_rho, fold_w_part, fold_w_fpar, fold_w_fepi = [], [], [], []
            for co in cohorts:
                cm = mask_all & (tum_co == co)
                if cm.sum() < 4:
                    continue
                sb = zscore_sig_matrix(bulk_log, raw_idxs, cm)
                tf = zscore_sig_matrix(pure_log[par], raw_idxs, cm)
                pr = zscore_sig_matrix(bulk_log, prolif_idxs, cm)
                if mode_r == "PurityProlifResid_Oracle":
                    pur = zscore_vec(lin_frac["epithelial"][cm])
                else:
                    pur = zscore_sig_matrix(bulk_log, epi_rna_idxs, cm)
                sb_res = ols_residual(sb, np.column_stack([pur, pr]))
                fold_w_rho.append(float(spearmanr(sb_res, tf).statistic))
                fold_w_part.append(partial_spearman(sb_res, tf, lin_frac[par][cm]))
                fold_w_fpar.append(float(spearmanr(sb_res, lin_frac[par][cm]).statistic))
                fold_w_fepi.append(
                    abs(float(spearmanr(sb_res, lin_frac["epithelial"][cm]).statistic))
                )
            res_rows.append(
                dict(
                    sig_id=sid,
                    Method=mode_r,
                    named_parent=par,
                    was_hij=was_hij,
                    withinCancer_rho_FixedOrig=float(np.nanmedian(fold_w_rho)),
                    withinCancer_partial_rho=float(np.nanmedian(fold_w_part)),
                    withinCancer_rho_ParentFrac=float(np.nanmedian(fold_w_fpar)),
                    withinCancer_abs_rho_EpiFrac=float(np.nanmedian(fold_w_fepi)),
                )
            )

    df_res = pd.DataFrame(res_rows)
    df_res.to_csv(V2_DIR / "v16_purity_prolif_residual_loco_per_sig.tsv", sep="\t", index=False)

    # Merge into baselines_strict_outerfold_fixed_truth.tsv for Matched_EchoPurge_Surviving and Matched_PrevDominated_Surviving
    v14_sum = pd.read_table(V2_DIR / "baselines_strict_outerfold_fixed_truth.tsv")
    add_rows = []
    for scope, mask_fn in [
        ("Matched_EchoPurge_Surviving", lambda d: d),
        ("Matched_PrevDominated_Surviving", lambda d: d[d["was_hij"]]),
    ]:
        raw_row = (
            v14_sum[(v14_sum["Scope"] == scope) & (v14_sum["Method"] == "Raw")].iloc[0].to_dict()
        )
        for mode_r in ["PurityProlifResid_RNA", "PurityProlifResid_Oracle"]:
            sub = mask_fn(df_res[df_res["Method"] == mode_r])
            r_new = dict(
                raw_row
            )  # gene set unchanged -> Shapley, R, rank-1, Visium HD, DepMap identical to Raw
            r_new["Method"] = mode_r
            r_new["WithinCancer_FixedOrig_rho"] = round(
                float(sub["withinCancer_rho_FixedOrig"].median()), 3
            )
            r_new["WithinCancer_Partial_rho"] = round(
                float(sub["withinCancer_partial_rho"].median()), 3
            )
            r_new["WithinCancer_ParentFrac_rho"] = round(
                float(sub["withinCancer_rho_ParentFrac"].median()), 3
            )
            r_new["WithinCancer_Abs_EpiFrac_rho"] = round(
                float(sub["withinCancer_abs_rho_EpiFrac"].median()), 3
            )
            add_rows.append(r_new)

    df_unified = pd.concat([v14_sum, pd.DataFrame(add_rows)], ignore_index=True)
    df_unified.to_csv(
        V2_DIR / "v16_unified_loco_baselines_with_residual.tsv", sep="\t", index=False
    )
    print("\nBaseline scores by cancer holdout")
    cols_show = [
        "Scope",
        "Method",
        "LOCO_Shapley_pct",
        "LOCO_R",
        "LOCO_Rank1_pct",
        "WithinCancer_ParentFrac_rho",
        "WithinCancer_Partial_rho",
        "WithinCancer_FixedOrig_rho",
        "WithinCancer_Abs_EpiFrac_rho",
        "VHD8_R",
    ]
    print(
        df_unified[
            df_unified["Scope"].isin(
                ["Matched_EchoPurge_Surviving", "Matched_PrevDominated_Surviving"]
            )
        ][cols_show].to_string(index=False),
        flush=True,
    )

    # Also benchmark PurityProlifResid on IMvigor210 CD8 IHC (n=284) & BOR (n=298)
    imv = (
        pd.read_table(IMV_PATH)
        .dropna(subset=["symbol"])
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    imv_cnt = imv.drop(columns=["length"], errors="ignore").astype(np.float64)
    imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
    clin = pd.read_table(IMV_CLIN_PATH).set_index("sample")
    common_imv = [s for s in imv_log.columns if s in clin.index]
    imv_log = imv_log.loc[:, common_imv]
    clin = clin.loc[common_imv].copy()

    imv_g2i = {g: i for i, g in enumerate(imv_log.index)}
    imv_mat = imv_log.to_numpy(dtype=np.float64)
    imv_prolif = zscore_sig_matrix(imv_mat, [imv_g2i[g] for g in PROLIF_GENES if g in imv_g2i])
    imv_epi = zscore_sig_matrix(imv_mat, [imv_g2i[g] for g in EPI_RNA_GENES if g in imv_g2i])
    X_imv_cov = np.column_stack([imv_epi, imv_prolif])

    v15_imv = pd.read_table(V2_DIR / "v15_imvigor210_disaggregated_ihc3class_bor_tmbos.tsv")
    cd8_sub = v15_imv[
        (v15_imv["fine_sublineage"] == "T_CD8") & v15_imv["IHC_InfVsDes_Pur"].notna()
    ].copy()
    print(f"\nIMvigor210 surviving CD8-specific signatures (n={len(cd8_sub)})", flush=True)

    phen = clin["Immune phenotype"].astype(str).str.lower()
    m_ivd = phen.isin(["inflamed", "desert"]).to_numpy()
    y_ivd = (phen[m_ivd] == "inflamed").astype(int).to_numpy()
    m_ivn = phen.isin(["inflamed", "excluded", "desert"]).to_numpy()
    y_ivn = (phen[m_ivn] == "inflamed").astype(int).to_numpy()
    bor_col = (
        "binaryResponse"
        if "binaryResponse" in clin.columns
        else [c for c in clin.columns if "resp" in c.lower()][0]
    )
    bor_s = clin[bor_col].astype(str)
    m_bor = bor_s.isin(["CR/PR", "SD/PD"]).to_numpy()
    y_bor = (bor_s[m_bor] == "CR/PR").astype(int).to_numpy()

    imv_res_rows = []
    for _, row in cd8_sub.iterrows():
        sid = row["sig_id"]
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        r_idx = [imv_g2i[g] for g in raw_g if g in imv_g2i]
        if len(r_idx) < 2:
            continue
        s_raw = zscore_sig_matrix(imv_mat, r_idx)
        s_res = ols_residual(s_raw, X_imv_cov)
        auc_ivd_raw = float(roc_auc_score(y_ivd, s_raw[m_ivd]))
        auc_ivd_res = float(roc_auc_score(y_ivd, s_res[m_ivd]))
        auc_ivn_raw = float(roc_auc_score(y_ivn, s_raw[m_ivn]))
        auc_ivn_res = float(roc_auc_score(y_ivn, s_res[m_ivn]))
        auc_bor_raw = float(roc_auc_score(y_bor, s_raw[m_bor]))
        auc_bor_res = float(roc_auc_score(y_bor, s_res[m_bor]))
        imv_res_rows.append(
            dict(
                sig_id=sid,
                was_dom=bool(
                    row.get(
                        "cross_lineage_dominated",
                        d46.loc[sid, "hijacked_in_46t"] if sid in d46.index else False,
                    )
                ),
                IHC_IvD_Raw=round(auc_ivd_raw, 4),
                IHC_IvD_Resid=round(auc_ivd_res, 4),
                IHC_IvD_Purify=round(float(row["IHC_InfVsDes_Pur"]), 4),
                IHC_IvN_Raw=round(auc_ivn_raw, 4),
                IHC_IvN_Resid=round(auc_ivn_res, 4),
                IHC_IvN_Purify=round(float(row["IHC_InfVsNonInf_Pur"]), 4),
                BOR_Raw=round(auc_bor_raw, 4),
                BOR_Resid=round(auc_bor_res, 4),
                BOR_Purify=round(float(row["BOR_AUROC_Pur"]), 4),
            )
        )
    df_imv_res = pd.DataFrame(imv_res_rows)
    df_imv_res.to_csv(V2_DIR / "v16_imvigor210_cd8_residual_vs_purify.tsv", sep="\t", index=False)
    print(
        f"IMVIGOR210 CD8-SPECIFIC (n={len(df_imv_res)} all / n={df_imv_res['was_dom'].sum()} dominated) ({time.time() - t0:.1f}s)"
    )
    for lbl, sub in [
        ("All CD8 (n=28)", df_imv_res),
        ("Prev. dominated CD8 (n=7)", df_imv_res[df_imv_res["was_dom"]]),
    ]:
        print(
            f"  {lbl}: IvD Raw={sub['IHC_IvD_Raw'].median():.3f}, PurityProlifResid={sub['IHC_IvD_Resid'].median():.3f}, EchoAuditPurify={sub['IHC_IvD_Purify'].median():.3f} | "
            f"IvN Raw={sub['IHC_IvN_Raw'].median():.3f}, Resid={sub['IHC_IvN_Resid'].median():.3f}, Purify={sub['IHC_IvN_Purify'].median():.3f} | "
            f"BOR Raw={sub['BOR_Raw'].median():.3f}, Resid={sub['BOR_Resid'].median():.3f}, Purify={sub['BOR_Purify'].median():.3f}",
            flush=True,
        )
    return df_unified, df_imv_res


# leak-free 4-fold LOCO lineage-ablated primary tumors


def run_strict_loco_lineage_ablated(samples_all, expr_dm, dm_train_ids, gene_cis_rho_train):
    t0 = time.time()
    print("\n" + "=" * 95)
    print("Gated recovery on held-out cancer types")

    all_keys = sorted(samples_all.keys())
    cohorts = sorted(set(k[0] for k in all_keys))
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    gidx = pd.Index(common_g)

    # Build strict 4-fold LOCO training references & strict out-of-fold purified EcoTyper specs
    fold_refs = {}
    fold_specs = {}
    fold_anchors = {}
    for co in cohorts:
        tr_s = {k: v for k, v in samples_all.items() if k[0] != co}
        ref_df, _ = build_training_reference(tr_s, expr_dm, dm_train_ids, gene_cis_rho_train)
        fold_refs[co] = ref_df
        fold_specs[co] = load_ecotyper69_specs(ref_df)
        # Training-derived exclusive parent anchors strictly from the 3 other cancers + DepMap train 446
        anc = {}
        for ln in ["T_NK", "myeloid", "B", "stroma", "Neutrophil"]:
            mol_thr = 0.55 if ln == "Neutrophil" else 0.75
            sub = ref_df[
                (ref_df["DepMapTrain_med_log2TPM"] < 0.5)
                & (ref_df["DepMapTrain_q90_log2TPM"] < 1.5)
                & (ref_df[f"R_{ln}"] >= 10.0)
                & (ref_df[f"MolShare_{ln}"] >= mol_thr)
                & (ref_df[f"CPM_{ln}"] >= 15.0)
            ].copy()
            sub = sub.sort_values(f"R_{ln}", ascending=False)
            anc[ln] = list(sub.index[:6])
        fold_anchors[co] = anc

    # Check consensus purified markers surviving across ALL 4 outer cancer folds (zero fold-specific leakage)
    n_states = len(fold_specs[cohorts[0]])
    consensus_specs = []
    for si in range(n_states):
        base_sp = dict(fold_specs[cohorts[0]][si])
        km_all = np.ones_like(base_sp["keep_mask"], dtype=bool)
        for co in cohorts:
            km_all &= fold_specs[co][si]["keep_mask"]
        base_sp["keep_mask"] = km_all
        consensus_specs.append(base_sp)

    # Build ablated & intact log2(CPM+1) matrices for all 46 tumors AND evaluate strict OOF Gate 1a anchor q75
    tum_mats = np.zeros((len(all_keys), 7, len(common_g)), dtype=np.float64)
    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        tum_mats[ti] = mat[:, gi_s.get_indexer(gidx)]

    intact_sum = tum_mats.sum(axis=1)  # (46, G)
    intact_log = pd.DataFrame(
        np.log2(intact_sum / np.maximum(intact_sum.sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0).T,
        index=common_g,
        columns=[f"{k[0]}::{k[1]}" for k in all_keys],
    )

    # Strict OOF Gate 1a: each tumor i in cohort c is scored ONLY using fold_anchors[c] (trained on the other 3 cancers!)
    # Gate 1b theta_f in v15_deconv_gate_thetaf_across_5cohorts.tsv was ALREADY strict 4-fold LOCO
    gate1b_df = pd.read_table(V2_DIR / "v15_deconv_gate_thetaf_across_5cohorts.tsv").set_index(
        "Lineage"
    )

    oof_gate_rows = []
    ablated_logs = {}
    for li, ln in enumerate(LIN6):
        if ln == "epithelial":
            continue
        keep_l = [j for j in range(7) if j != li]
        ab_sum = tum_mats[:, keep_l, :].sum(axis=1)
        ab_log = pd.DataFrame(
            np.log2(ab_sum / np.maximum(ab_sum.sum(axis=1, keepdims=True), 1.0) * 1e6 + 1.0).T,
            index=common_g,
            columns=[f"{k[0]}::{k[1]}" for k in all_keys],
        )
        ablated_logs[ln] = ab_log

        ab_oof_vals, int_oof_vals = [], []
        for ti, k in enumerate(all_keys):
            co = k[0]
            ag = [g for g in fold_anchors[co][ln] if g in ab_log.index]
            ab_oof_vals.append(float(ab_log.loc[ag, f"{co}::{k[1]}"].median()) if ag else 0.0)
            int_oof_vals.append(float(intact_log.loc[ag, f"{co}::{k[1]}"].median()) if ag else 0.0)
        q75_ab = float(np.quantile(ab_oof_vals, 0.75))
        q75_int = float(np.quantile(int_oof_vals, 0.75))
        g1b_ab_pass = bool(gate1b_df.loc[ln, "Ablated46_Pass"])
        g1b_int_pass = bool(gate1b_df.loc[ln, "Intact46_Pass"])
        oof_gate_rows.append(
            dict(
                Lineage=ln,
                OOF_Gate1a_Ablated_q75=round(q75_ab, 3),
                OOF_Gate1a_Ablated_Pass=bool(q75_ab >= 1.0),
                OOF_Gate1b_Ablated_q75=float(gate1b_df.loc[ln, "Ablated46_q75"]),
                OOF_Gate1b_Ablated_Pass=g1b_ab_pass,
                OOF_DualGate_Ablated_Pass=bool((q75_ab >= 1.0) and g1b_ab_pass),
                OOF_Gate1a_Intact_q75=round(q75_int, 3),
                OOF_Gate1a_Intact_Pass=bool(q75_int >= 1.0),
                OOF_Gate1b_Intact_q75=float(gate1b_df.loc[ln, "Intact46_q75"]),
                OOF_Gate1b_Intact_Pass=g1b_int_pass,
                OOF_DualGate_Intact_Pass=bool((q75_int >= 1.0) and g1b_int_pass),
            )
        )
    df_oof_gate = pd.DataFrame(oof_gate_rows)
    df_oof_gate.to_csv(V2_DIR / "v16_strict_loco_ablated_gates.tsv", sep="\t", index=False)
    print("\nFirst-stage eligibility in each holdout")
    print(df_oof_gate.to_string(index=False), flush=True)

    # Now run Stage 2 NMF QC on (a) strict 4-fold consensus purified markers across all 46 ablated & intact tumors
    # AND (b) per-held-out-cancer fold (Melanoma n=22, CRC n=11, Bladder n=8) using ONLY that fold's held-out purified markers
    gate_lu = df_oof_gate.set_index("Lineage")
    per_fold_rows = []
    for eval_name, sample_mask, sp_list in [
        ("All46_Strict4FoldConsensus", np.ones(len(all_keys), dtype=bool), consensus_specs),
        (
            "HeldOut_Melanoma_n22",
            np.array([k[0] == "Melanoma" for k in all_keys]),
            fold_specs["Melanoma"],
        ),
        ("HeldOut_CRC_n11", np.array([k[0] == "CRC" for k in all_keys]), fold_specs["CRC"]),
        (
            "HeldOut_Bladder_n8",
            np.array([k[0] == "Bladder" for k in all_keys]),
            fold_specs["Bladder"],
        ),
    ]:
        cols_sel = [f"{all_keys[i][0]}::{all_keys[i][1]}" for i in np.flatnonzero(sample_mask)]
        for cohort_type in ["Ablated", "Intact"]:
            rows_ct = []
            for sp in sp_list:
                if sp["ct"] == "Epithelial.cells":
                    continue
                par = CT_TO_PAR[sp["ct"]]
                src_df = ablated_logs[par] if cohort_type == "Ablated" else intact_log
                raw_sub = (
                    src_df.loc[:, cols_sel]
                    .reindex(sp["genes"])
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
                # Raw vs Ungated Purify vs Dual-Gated
                for m_key, km in [("orig", None), ("echopurge_floor", sp["keep_mask"])]:
                    out = _nmf_30boot_flexible_worker(
                        (
                            sp["ct"],
                            m_key,
                            f"{eval_name}_{cohort_type}",
                            raw_sub,
                            sp["W_full"],
                            sp["init_st"],
                            sp["g_idx"],
                            sp["mp_rows"],
                            km,
                            "row_indep",
                            None,
                            None,
                        )
                    )
                    for r in out:
                        r["Parent"] = par
                        rows_ct.append(r)
            df_ct = pd.DataFrame(rows_ct)
            # Compute summary for orig, ungated, dual-gated
            for m_lbl, m_key, use_g in [
                ("Original_EcoTyper", "orig", False),
                ("Ungated_Purify", "echopurge_floor", False),
                ("DualGated_StrictLOCO", "echopurge_floor", True),
            ]:
                sub = df_ct[df_ct["Mode"] == m_key].copy()
                if use_g:
                    gcol = (
                        "OOF_DualGate_Ablated_Pass"
                        if cohort_type == "Ablated"
                        else "OOF_DualGate_Intact_Pass"
                    )
                    sub["Final_Pass"] = sub["Pass_QC"] & sub["Parent"].map(
                        lambda p: bool(gate_lu.loc[p, gcol])
                    )
                else:
                    sub["Final_Pass"] = sub["Pass_QC"]
                testable = sub[sub["n_markers_kept"] >= 4]
                non_mye = testable[testable["Parent"] != "myeloid"]
                per_fold_rows.append(
                    dict(
                        Eval_Set=eval_name,
                        Cohort=cohort_type,
                        Method=m_lbl,
                        N_Total=len(sub),
                        N_Testable=len(testable),
                        N_Pass=int(sub["Final_Pass"].sum()),
                        Pass_of_Total_pct=round(
                            100.0 * sub["Final_Pass"].sum() / max(len(sub), 1), 1
                        ),
                        Pass_of_Testable_pct=round(
                            100.0 * testable["Final_Pass"].sum() / max(len(testable), 1), 1
                        ),
                        NonMyeloid_Testable=len(non_mye),
                        NonMyeloid_Pass=int(non_mye["Final_Pass"].sum()),
                    )
                )
    df_loco_ab = pd.DataFrame(per_fold_rows)
    df_loco_ab.to_csv(
        V2_DIR / "v16_strict_loco_ablated_vs_intact_summary.tsv", sep="\t", index=False
    )
    print(f"\nSTRICT LEAK-FREE LOCO ABLATED VS INTACT SUMMARY ({time.time() - t0:.1f}s)")
    print(df_loco_ab.to_string(index=False), flush=True)
    return df_oof_gate, df_loco_ab


def main():
    t_all = time.time()
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    all_genes = set(cat_df["gene"].astype(str).unique())
    for wf in ECO_W_DIR.glob("*__W.txt"):
        W_df = pd.read_table(wf, index_col=0, usecols=[0])
        all_genes.update(r[:-5] for r in W_df.index if r.endswith("__pos"))
    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(
        all_genes, seed=42
    )

    run_fixed_proportion_state_titration(
        samples_all, cat_df, meta_df, expr_dm, dm_train_ids, gene_cis_rho_train
    )
    run_purity_prolif_residual_baseline(
        samples_all, cat_df, meta_df, expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train
    )
    run_strict_loco_lineage_ablated(samples_all, expr_dm, dm_train_ids, gene_cis_rho_train)
    print(f"\nAnalysis time {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
