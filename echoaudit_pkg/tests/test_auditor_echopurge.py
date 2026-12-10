"""Unit and integration tests for EchoAudit grading, missing-metric handling, EchoPurge purification & Floor-Aware NMF QC."""
import numpy as np
import pandas as pd
import pytest

from echoaudit.auditor import cytoband_enrichment_screen, grade_signature_row, grade_signature_table
from echoaudit.demo_data import run_builtin_demo
from echoaudit.echopurge import (
    EchoPurgeThresholds,
    dual_gated_nmf_recovery_qc,
    echopurge_signature,
    flag_within_lineage_collapse,
    lineage_presence_gate,
)


def test_grade_signature_row_all_tiers():
    g_ex, _ = grade_signature_row("multi_functional", False, True, 10.0, 1.0)
    assert g_ex == "EXEMPT_FUNCTIONAL_OR_NONTME"

    g_d, _ = grade_signature_row("T_NK", True, True, 8.0, 1.1, "epithelial", 45.0, depmap_med_log2tpm=3.8, cis_dna_cn_rho=0.45)
    assert g_d == "GRADE_D_SCNA_DOSAGE_ARTIFACT"

    g_cl, _ = grade_signature_row("myeloid", True, True, 12.0, 1.4, "epithelial", 40.0, depmap_med_log2tpm=2.8, cis_dna_cn_rho=0.12)
    assert g_cl == "GRADE_C_CANCER_AUTONOMOUS_LEAK"

    g_ch, _ = grade_signature_row("myeloid", True, True, 15.0, 2.0, "stroma", 55.0, depmap_med_log2tpm=0.4, cis_dna_cn_rho=0.05)
    assert g_ch == "GRADE_C_CROSS_LINEAGE_DOMINATED"

    g_b, _ = grade_signature_row("T_NK", True, False, 25.0, 8.0, "T_NK", 25.0, depmap_med_log2tpm=0.4, cis_dna_cn_rho=0.05)
    assert g_b == "GRADE_B_CAUTION_CONDITIONED"

    g_a, _ = grade_signature_row("T_NK", True, False, 52.0, 35.0, "T_NK", 52.0, depmap_med_log2tpm=0.1, cis_dna_cn_rho=0.05)
    assert g_a == "GRADE_A_BULK_READY"


def test_grade_missing_metrics_fails_closed():
    g_nan_sc, _ = grade_signature_row("T_NK", True, False, float("nan"), 10.0, depmap_med_log2tpm=0.1)
    assert g_nan_sc == "UNASSESSED_MISSING_METRICS"

    g_nan_dm, _ = grade_signature_row("T_NK", True, False, 50.0, 20.0, depmap_med_log2tpm=float("nan"), strict=True)
    assert g_nan_dm == "UNASSESSED_MISSING_METRICS"

    df = pd.DataFrame([
        dict(named_parent="T_NK", strict_cell_type=True, cross_lineage_dominated=False, med_parent_shap_pct=50.0, med_parent_R=20.0),
    ])
    graded = grade_signature_table(df, strict=True)
    assert graded.iloc[0]["EchoAudit_Grade"] == "UNASSESSED_MISSING_METRICS"


def test_echopurge_strict_missing_columns_and_nans():
    ref_missing_mol = pd.DataFrame(
        dict(gene=["G1", "G2"], R_T_NK=[5.0, 5.0], CPM_T_NK=[10.0, 10.0], DepMap899_med_log2TPM=[0.1, 0.1], DepMap899_q90_log2TPM=[0.5, 0.5])
    )
    with pytest.raises(ValueError, match="MolShare_T_NK"):
        echopurge_signature(["G1", "G2"], "T_NK", ref_missing_mol, strict=True)

    ref_nan_dm = pd.DataFrame(
        dict(
            gene=["G1", "G2", "G3", "G4", "G5"],
            R_T_NK=[5.0] * 5,
            CPM_T_NK=[10.0] * 5,
            MolShare_T_NK=[0.6] * 5,
            DepMap899_med_log2TPM=[0.1, np.nan, 0.1, 0.1, 0.1],
            DepMap899_q90_log2TPM=[0.5] * 5,
        )
    )
    status, kept, drops = echopurge_signature(["G1", "G2", "G3", "G4", "G5"], "T_NK", ref_nan_dm, strict=True)
    assert status == "RETAINED_CLEAN"
    assert kept == ["G1", "G3", "G4", "G5"]
    assert drops["dropped_missing_ref"] == 1


def test_cytoband_enrichment_screen_detects_amplicon():
    gene_to_band = {f"G{i}": f"chr{(i % 20) + 1}q11" for i in range(1000)}
    for i in range(10):
        gene_to_band[f"AMP{i}"] = "7q21"
    sig = [f"AMP{i}" for i in range(8)] + [f"G{i}" for i in range(12)]
    res = cytoband_enrichment_screen(sig, gene_to_band, min_overlap=3)
    assert len(res) >= 1
    assert res.iloc[0]["cytoband"] == "7q21"
    assert res.iloc[0]["fisher_p"] < 1e-10
    assert res.iloc[0]["fold_enrichment"] > 30.0


def test_within_lineage_collapse_flag():
    pur_map = {
        "Collapsed_T1": ["CD3D", "CD3E", "CD8A", "TRAC"],
        "Collapsed_T2": ["CD3D", "CD3E", "CD8A", "CD2"],
        "Distinct_Treg": ["FOXP3", "IL2RA", "CTLA4", "TNFRSF18"],
    }
    pars = {k: "T_NK" for k in pur_map}
    libs = {k: "TestLib" for k in pur_map}
    col = flag_within_lineage_collapse(pur_map, pars, sig_libraries=libs, overlap_cutoff=0.75)
    assert len(col) == 1
    assert set([col.iloc[0]["sig1"], col.iloc[0]["sig2"]]) == {"Collapsed_T1", "Collapsed_T2"}


def test_builtin_demo_end_to_end():
    res = run_builtin_demo(seed=42)
    grades = dict(zip(res["grade_card"]["sig_id"], res["grade_card"]["EchoAudit_Grade"]))
    assert grades["Compact_CD8_2gene"] == "GRADE_A_BULK_READY"
    assert grades["Clean_CD8_Control"] == "GRADE_A_BULK_READY"
    assert grades["Leaked_Mixed_Macrophage"] == "GRADE_C_CROSS_LINEAGE_DOMINATED"
    assert grades["SCNA_Linked_CD4"] == "GRADE_D_SCNA_DOSAGE_ARTIFACT"

    ep = res["echopurge_summary"].set_index("sig_id")
    gc = res["grade_card"].set_index("sig_id")
    # Compact 2-gene CD8 control is retained via adaptive min_keep
    assert ep.loc["Compact_CD8_2gene", "EchoPurge_status"] == "RETAINED_CLEAN"
    assert int(ep.loc["Compact_CD8_2gene", "n_purified"]) == 2
    assert ep.loc["Clean_CD8_Control", "EchoPurge_status"] == "RETAINED_CLEAN"
    assert ep.loc["Leaked_Mixed_Macrophage", "EchoPurge_status"] == "RESCUED_PURIFIED"
    assert ep.loc["Leaked_Mixed_Macrophage", "post_EchoPurge_parent_shap_pct"] > gc.loc["Leaked_Mixed_Macrophage", "med_parent_shap_pct"] + 25.0
    assert ep.loc["SCNA_Linked_CD4", "EchoPurge_status"] == "FLAGGED_UNRESCUABLE"

    # Floor-aware gate blocks the trace-noise immune false positive
    orig = res["orig_nmf_qc"].set_index("state")
    flr = res["floor_nmf_qc"].set_index("state")
    assert bool(orig.loc["TraceNoise_Immune", "pass_qc"]) is True
    assert bool(flr.loc["TraceNoise_Immune", "pass_qc"]) is False


def test_dual_gated_nmf_blocks_absent_lineage_and_preserves_intact():
    # Absent lineage (e.g., PDX EMT or ablated compartment): anchor q75 = 0.2 < 1.0
    ok_abs, met_abs = lineage_presence_gate(
        cohort_anchor_expr=np.full((5, 20), 0.2),
        cohort_deconv_frac=np.full(20, 0.005),
        named_parent="stroma",
    )
    assert ok_abs is False
    assert met_abs["anchor_q75"] < 1.0

    # Intact primary cohort: anchor q75 = 3.5 >= 1.0 and deconv q75 = 0.15 >= 0.025
    ok_int, met_int = lineage_presence_gate(
        cohort_anchor_expr=np.full((5, 20), 3.5),
        cohort_deconv_frac=np.full(20, 0.15),
        named_parent="stroma",
    )
    assert ok_int is True
    assert met_int["anchor_q75"] >= 1.0

    # End-to-end Dual-Gated NMF QC with strong synthetic signal blocked when Stage-1 gate fails
    rng = np.random.default_rng(7)
    n_g, n_s = 12, 24
    raw = np.zeros((n_g, n_s), dtype=np.float64)
    raw[:6, :12] = 4.0 + rng.normal(0, 0.2, (6, 12))
    raw[6:, 12:] = 4.0 + rng.normal(0, 0.2, (6, 12))
    raw = np.maximum(raw, 0.0)
    W = np.zeros((2 * n_g, 2), dtype=np.float64)
    W[:6, 0] = 1.0
    W[6:12, 1] = 1.0
    g_idx = np.array([0] * 6 + [1] * 6)
    qc_blocked, _ = dual_gated_nmf_recovery_qc(
        raw, W, g_idx, ["S01", "S02"], named_parent="stroma",
        cohort_anchor_expr=np.full((5, n_s), 0.15), n_bootstraps=10, seed=7,
    )
    assert not qc_blocked["pass_qc"].any()
    assert not qc_blocked["stage1_lineage_gate_pass"].any()

    qc_open, _ = dual_gated_nmf_recovery_qc(
        raw, W, g_idx, ["S01", "S02"], named_parent="stroma",
        cohort_anchor_expr=np.full((5, n_s), 3.5),
        cohort_deconv_frac=np.full(n_s, 0.15), n_bootstraps=10, seed=7,
    )
    assert qc_open["pass_qc"].all()
    assert qc_open["stage1_lineage_gate_pass"].all()


def test_m01_bundled_catalog_exact_grading_parity():
    """Regression test (M01): bundled 522-signature catalog matches grade_signature_table(strict=True) 100%."""
    from echoaudit.catalog import load_catalog

    cat = load_catalog()
    regraded = grade_signature_table(cat, strict=True)
    old_norm = cat["EchoAudit_Grade"].str.replace("HIJACKED", "DOMINATED", regex=False)
    assert (old_norm.values == regraded["EchoAudit_Grade"].values).all()
    # Explicit threshold boundary checks matching frozen EchoAuditThresholds (30%, 1.5, 2.5, 0.35)
    g_a_edge, _ = grade_signature_row("T_NK", True, False, 30.0, 3.5, "T_NK", 30.0, depmap_med_log2tpm=1.49, cis_dna_cn_rho=0.10)
    assert g_a_edge == "GRADE_A_BULK_READY"
    g_b_shap, _ = grade_signature_row("T_NK", True, False, 29.9, 25.0, "T_NK", 29.9, depmap_med_log2tpm=0.10, cis_dna_cn_rho=0.05)
    assert g_b_shap == "GRADE_B_CAUTION_CONDITIONED"
    g_b_dm, _ = grade_signature_row("T_NK", True, False, 55.0, 25.0, "T_NK", 55.0, depmap_med_log2tpm=1.50, cis_dna_cn_rho=0.05)
    assert g_b_dm == "GRADE_B_CAUTION_CONDITIONED"
    g_epi_a, _ = grade_signature_row("epithelial", True, False, 45.0, 8.0, "epithelial", 45.0, depmap_med_log2tpm=6.5, cis_dna_cn_rho=0.40)
    assert g_epi_a == "GRADE_A_BULK_READY"

