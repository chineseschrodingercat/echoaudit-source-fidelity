"""Self-contained synthetic demo for `echoaudit demo` verification."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .auditor import grade_signature_table
from .echopurge import echopurge_signature_catalog, floor_aware_nmf_recovery_qc
from .metrics import DEFAULT_LINEAGES, audit_signature_on_pseudobulk


def run_builtin_demo(seed: int = 42) -> dict:
    """Run an end-to-end demonstration of EchoAudit, EchoPurge, and Floor-Aware NMF QC.

    Tests four synthetic signatures:
      1. `Compact_CD8_2gene`: 2-gene T_NK panel (Grade A -> RETAINED_CLEAN, adaptive min_keep=2)
      2. `Clean_CD8_Control`: 8-gene T_NK-restricted signature (Grade A -> RETAINED_CLEAN)
      3. `Leaked_Mixed_Macrophage`: 6 myeloid + 12 stromal genes (Grade C -> RESCUED_PURIFIED)
      4. `SCNA_Linked_CD4`: 12 cancer-expressed DNA-CN-linked genes (Grade D -> FLAGGED_UNRESCUABLE)
    """
    rng = np.random.default_rng(seed)
    n_genes = 200
    genes = [f"G{i:03d}" for i in range(n_genes)]
    gidx = pd.Index(genes)

    samples = {}
    for t in range(20):
        libs = np.array([2000, 12000, 55000, 6000, 4000, 18000, 3000], dtype=np.float64) * rng.uniform(0.7, 1.3, size=7)
        rates = np.full((7, n_genes), 1.0, dtype=np.float64)
        rates[3, 0:10] = 250.0   # T_NK
        rates[1, 10:20] = 180.0  # myeloid
        rates[5, 20:36] = 220.0  # stroma
        rates[2, 36:56] = 160.0  # epithelial/cancer SCNA
        probs = rates / rates.sum(axis=1, keepdims=True)
        counts = np.vstack([rng.poisson(libs[i] * probs[i]) for i in range(7)]).astype(np.float64)
        samples[f"Tumor_{t:02d}"] = (gidx, counts)

    sigs = {
        "Compact_CD8_2gene": genes[0:2],
        "Clean_CD8_Control": genes[0:8],
        "Leaked_Mixed_Macrophage": genes[10:16] + genes[20:32],
        "SCNA_Linked_CD4": genes[36:48],
    }
    parents = {
        "Compact_CD8_2gene": "T_NK",
        "Clean_CD8_Control": "T_NK",
        "Leaked_Mixed_Macrophage": "myeloid",
        "SCNA_Linked_CD4": "T_NK",
    }

    ref_rows = []
    for i, g in enumerate(genes):
        row = {f"R_{c}": 0.2 for c in DEFAULT_LINEAGES[:6]}
        row.update({f"CPM_{c}": 2.0 for c in DEFAULT_LINEAGES[:6]})
        row.update({f"MolShare_{c}": 0.02 for c in DEFAULT_LINEAGES[:6]})
        dm_med, dm_q90, cn_r = 0.05, 0.2, 0.05
        if 0 <= i < 10:
            row["R_T_NK"], row["CPM_T_NK"], row["MolShare_T_NK"] = 45.0, 220.0, 0.85
        elif 10 <= i < 20:
            row["R_myeloid"], row["CPM_myeloid"], row["MolShare_myeloid"] = 35.0, 180.0, 0.80
        elif 20 <= i < 36:
            row["R_stroma"], row["CPM_stroma"], row["MolShare_stroma"] = 40.0, 210.0, 0.88
        elif 36 <= i < 56:
            row["R_epithelial"], row["CPM_epithelial"], row["MolShare_epithelial"] = 30.0, 190.0, 0.92
            dm_med, dm_q90, cn_r = 4.2, 5.8, 0.52
        row["DepMapTrain_med_log2TPM"] = dm_med
        row["DepMapTrain_q90_log2TPM"] = dm_q90
        row["DepMapTrain_cis_DNACN_rho"] = cn_r
        row["gene"] = g
        ref_rows.append(row)
    ref_df = pd.DataFrame(ref_rows).set_index("gene")

    audit_rows = []
    for sid, gl in sigs.items():
        m = audit_signature_on_pseudobulk(samples, gl, parents[sid])
        m["sig_id"] = sid
        m["named_parent"] = parents[sid]
        m["strict_cell_type"] = True
        m["DepMap_899_med_log2TPM"] = float(ref_df.loc[gl, "DepMapTrain_med_log2TPM"].median())
        m["DepMap_med_cis_DNA_CN_rho"] = float(ref_df.loc[gl, "DepMapTrain_cis_DNACN_rho"].median())
        audit_rows.append(m)
    grade_df = grade_signature_table(pd.DataFrame(audit_rows))

    purge_df, pur_map, col_df = echopurge_signature_catalog(sigs, parents, ref_df)
    post_shaps = {}
    for sid, pgenes in pur_map.items():
        post_shaps[sid] = audit_signature_on_pseudobulk(samples, pgenes, parents[sid])["med_parent_shap_pct"] if pgenes else np.nan
    purge_df["post_EchoPurge_parent_shap_pct"] = purge_df["sig_id"].map(post_shaps)

    n_g_nmf, n_samples = 16, 120
    pure_cancer = np.zeros((n_g_nmf, n_samples), dtype=np.float64)
    pure_cancer[0:8, 0:6] = rng.uniform(0.4, 0.85, size=(8, 6))
    lat = rng.normal(0.0, 1.0, size=n_samples)
    pure_cancer[8:16, :] = np.clip(4.0 + 1.2 * lat[None, :] + rng.normal(0.0, 0.2, size=(8, n_samples)), 0.0, 10.0)
    W_pos = np.zeros((n_g_nmf, 2), dtype=np.float64)
    W_pos[0:8, 0] = 1.0
    W_pos[8:16, 1] = 1.0
    W_neg = np.zeros((n_g_nmf, 2), dtype=np.float64)
    W_neg[8:16, 0] = 0.15
    W_neg[0:8, 1] = 0.15
    W_full = np.vstack([W_pos, W_neg])
    g_st = np.array([0] * 8 + [1] * 8, dtype=np.int64)
    orig_qc, _ = floor_aware_nmf_recovery_qc(pure_cancer, W_full, g_st, ["TraceNoise_Immune", "SCNA_CancerLeak"], use_floor_gate=False, n_bootstraps=15, seed=seed)
    floor_qc, _ = floor_aware_nmf_recovery_qc(pure_cancer, W_full, g_st, ["TraceNoise_Immune", "SCNA_CancerLeak"], use_floor_gate=True, n_bootstraps=15, seed=seed)

    return dict(
        grade_card=grade_df,
        echopurge_summary=purge_df,
        collapse_warnings=col_df,
        orig_nmf_qc=orig_qc,
        floor_nmf_qc=floor_qc,
    )
