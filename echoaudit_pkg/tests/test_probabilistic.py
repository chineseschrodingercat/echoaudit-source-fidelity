"""Unit tests for zero-threshold mass-action posterior weighting (EchoAudit-Prob)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from echoaudit import (
    FINE12_MULTI_SIBLING,
    FINE12_TO_BROAD,
    compute_hierarchical_fine12_posterior,
    compute_mass_action_posterior,
    infer_compartment_fractions,
    load_fine12_sibling_posteriors,
    score_hierarchical_fine12_signature,
    score_probabilistic_catalog,
    score_probabilistic_signature,
)
from echoaudit.cli import main as cli_main


def _synthetic_ref() -> pd.DataFrame:
    # 5 genes: 2 pure T_NK, 2 ubiquitous/epithelial, 1 unexpressed
    f = {"Neutrophil": 0.02, "myeloid": 0.15, "epithelial": 0.60, "T_NK": 0.10, "B": 0.05, "stroma": 0.08}
    rows = [
        # Pure T/NK markers
        ("CD8A", 0.1, 0.5, 0.1, 180.0, 0.2, 0.1, 0.05, 0.2),
        ("CD3E", 0.1, 0.4, 0.05, 220.0, 0.3, 0.1, 0.02, 0.15),
        # Ubiquitous / proliferating genes expressed in cancer lines
        ("MKI67", 2.0, 12.0, 90.0, 35.0, 8.0, 6.0, 5.5, 7.2),
        ("TOP2A", 1.5, 10.0, 110.0, 30.0, 6.0, 5.0, 6.0, 7.8),
        # Unexpressed noise gene
        ("NOISE1", 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0),
    ]
    recs = []
    for g, c_n, c_m, c_e, c_t, c_b, c_s, dm_m, dm_q in rows:
        cpms = {"Neutrophil": c_n, "myeloid": c_m, "epithelial": c_e, "T_NK": c_t, "B": c_b, "stroma": c_s}
        tot = sum(f[k] * cpms[k] for k in f)
        rec = {"gene": g, "DepMapTrain_med_log2TPM": dm_m, "DepMapTrain_q90_log2TPM": dm_q}
        for k, v in cpms.items():
            rec[f"CPM_{k}"] = v
            rec[f"MolShare_{k}"] = (f[k] * v) / max(tot, 1e-12)
        recs.append(rec)
    return pd.DataFrame(recs)


def test_mass_action_posterior_separates_pure_vs_contaminated_genes():
    ref = _synthetic_ref()
    f_exact = {"Neutrophil": 0.02, "myeloid": 0.15, "epithelial": 0.60, "T_NK": 0.10, "B": 0.05, "stroma": 0.08}
    w = compute_mass_action_posterior(ref, "T_NK", compartment_fractions=f_exact)
    assert w["CD8A"] > 0.90
    assert w["CD3E"] > 0.90
    assert w["MKI67"] < 0.05
    assert w["TOP2A"] < 0.05
    assert w["NOISE1"] < 0.01


def test_infer_compartment_fractions_recovers_prior():
    ref = _synthetic_ref()
    # Repeat rows so >=10 expressed genes trigger empirical recovery
    big = pd.concat([ref.assign(gene=ref["gene"] + f"_{i}") for i in range(6)], ignore_index=True)
    f_est = infer_compartment_fractions(big)
    assert abs(f_est["epithelial"] - 0.60) < 0.02
    assert abs(f_est["T_NK"] - 0.10) < 0.02


def test_probabilistic_scoring_tracks_true_tcell_over_malignant_proliferation():
    rng = np.random.default_rng(7)
    n = 40
    t_true = rng.normal(0, 1, size=n)
    mal_prolif = rng.normal(0, 1, size=n)
    expr = pd.DataFrame(
        {
            "CD8A": t_true + rng.normal(0, 0.15, n),
            "CD3E": t_true + rng.normal(0, 0.15, n),
            "MKI67": mal_prolif + rng.normal(0, 0.1, n),
            "TOP2A": mal_prolif + rng.normal(0, 0.1, n),
            "NOISE1": rng.normal(0, 1, n),
        },
        index=[f"S{i}" for i in range(n)],
    ).T

    ref = _synthetic_ref()
    f_exact = {"Neutrophil": 0.02, "myeloid": 0.15, "epithelial": 0.60, "T_NK": 0.10, "B": 0.05, "stroma": 0.08}
    w = compute_mass_action_posterior(ref, "T_NK", compartment_fractions=f_exact)
    scores, diag = score_probabilistic_signature(expr, ["CD8A", "CD3E", "MKI67", "TOP2A", "NOISE1"], w, gamma=2.0)

    r_t = float(np.corrcoef(scores.to_numpy(), t_true)[0, 1])
    r_m = abs(float(np.corrcoef(scores.to_numpy(), mal_prolif)[0, 1]))
    assert r_t > 0.95
    assert r_m < 0.25
    assert diag["weighted_expected_fidelity"] > 0.90
    assert diag["n_genes_used"] == 5


def test_score_probabilistic_catalog_and_cli_weight(tmp_path):
    ref = _synthetic_ref()
    ref_p = tmp_path / "ref.tsv"
    ref.to_csv(ref_p, sep="\t", index=False)

    sig_df = pd.DataFrame(
        [
            {"sig_id": "Sig_Mix", "gene": g, "named_parent": "T_NK"}
            for g in ["CD8A", "CD3E", "MKI67", "TOP2A"]
        ]
        + [
            {"sig_id": "Sig_ProlifOnly", "gene": g, "named_parent": "T_NK"}
            for g in ["MKI67", "TOP2A"]
        ]
    )
    sig_p = tmp_path / "sigs.tsv"
    sig_df.to_csv(sig_p, sep="\t", index=False)

    expr = pd.DataFrame(
        np.random.default_rng(1).normal(size=(4, 12)),
        index=["CD8A", "CD3E", "MKI67", "TOP2A"],
        columns=[f"P{i}" for i in range(12)],
    )
    scores_df, summary_df = score_probabilistic_catalog(
        expr,
        {"Sig_Mix": ["CD8A", "CD3E", "MKI67", "TOP2A"], "Sig_ProlifOnly": ["MKI67", "TOP2A"]},
        {"Sig_Mix": "T_NK", "Sig_ProlifOnly": "T_NK"},
        ref,
        gamma=2.0,
        min_expected_fidelity=0.50,
    )
    assert scores_df.shape == (2, 12)
    smap = summary_df.set_index("sig_id")["passes_fidelity_gate"].to_dict()
    assert smap["Sig_Mix"] is True
    assert smap["Sig_ProlifOnly"] is False

    out_p = tmp_path / "weights.tsv"
    rc = cli_main(["weight", "--signatures", str(sig_p), "--reference", str(ref_p), "--out", str(out_p), "--gamma", "2"])
    assert rc == 0
    out = pd.read_table(out_p)
    assert set(["sig_id", "gene", "posterior_weight", "normalized_weight"]).issubset(out.columns)
    assert len(out) == 6


def test_bundled_fine12_sibling_posteriors_integrity_and_markers():
    sib = load_fine12_sibling_posteriors()
    assert len(sib) > 20000
    for fn in FINE12_MULTI_SIBLING:
        col = f"P_sib_{fn}"
        assert col in sib.columns
        assert sib[col].min() >= 0.0
        assert sib[col].max() <= 1.0

    # Sibling conditional probabilities within each broad compartment must sum to 1.0
    for group in [
        ["Fibroblast", "Endothelial"],
        ["Macrophage", "DC", "Mast"],
        ["CD8_T", "CD4_T", "NK"],
        ["B_cell", "Plasma"],
    ]:
        s_sum = sum(sib[f"P_sib_{fn}"] for fn in group)
        assert np.allclose(s_sum.to_numpy(), 1.0, atol=1e-3)

    # Canonical sublineage markers should dominate their exact fine sublineage
    assert sib.loc["PECAM1", "P_sib_Endothelial"] > 0.85
    assert sib.loc["COL1A1", "P_sib_Fibroblast"] > 0.90
    assert sib.loc["CD8A", "P_sib_CD8_T"] > 0.75
    assert sib.loc["CD8B", "P_sib_CD8_T"] > 0.75
    assert sib.loc["MS4A1", "P_sib_B_cell"] > 0.80
    assert sib.loc["TPSAB1", "P_sib_Mast"] > 0.90


def test_hierarchical_fine12_posterior_chain_rule_and_cli(tmp_path):
    f = {"Neutrophil": 0.02, "myeloid": 0.15, "epithelial": 0.60, "T_NK": 0.10, "B": 0.05, "stroma": 0.08}
    rows = [
        ("PECAM1", 0.1, 0.5, 0.1, 0.2, 0.1, 200.0, 0.05, 0.2),
        ("COL1A1", 0.1, 0.4, 0.1, 0.1, 0.1, 350.0, 0.05, 0.2),
        ("MKI67", 2.0, 12.0, 90.0, 35.0, 8.0, 6.0, 5.5, 7.2),
    ]
    recs = []
    for g, c_n, c_m, c_e, c_t, c_b, c_s, dm_m, dm_q in rows:
        cpms = {"Neutrophil": c_n, "myeloid": c_m, "epithelial": c_e, "T_NK": c_t, "B": c_b, "stroma": c_s}
        tot = sum(f[k] * cpms[k] for k in f)
        rec = {"gene": g, "DepMapTrain_med_log2TPM": dm_m, "DepMapTrain_q90_log2TPM": dm_q}
        for k, v in cpms.items():
            rec[f"CPM_{k}"] = v
            rec[f"MolShare_{k}"] = (f[k] * v) / max(tot, 1e-12)
        recs.append(rec)
    ref = pd.DataFrame(recs)

    w_broad = compute_mass_action_posterior(ref, "stroma", compartment_fractions=f)
    w_endo = compute_hierarchical_fine12_posterior(ref, "Endothelial", compartment_fractions=f)
    w_fib = compute_hierarchical_fine12_posterior(ref, "Fibroblast", compartment_fractions=f)

    # Exact chain rule: hierarchical posterior never exceeds broad posterior
    assert np.all(w_endo.to_numpy() <= w_broad.to_numpy() + 1e-9)
    assert np.all(w_fib.to_numpy() <= w_broad.to_numpy() + 1e-9)
    # Endothelial posterior keeps PECAM1 and suppresses Fibroblast-sibling COL1A1 + epithelial MKI67
    assert w_endo["PECAM1"] > 0.70
    assert w_endo["COL1A1"] < 0.10
    assert w_endo["MKI67"] < 0.05
    # Fibroblast posterior flips cleanly
    assert w_fib["COL1A1"] > 0.80
    assert w_fib["PECAM1"] < 0.15

    # Score convenience wrapper + CLI with Fine-12 parent label
    rng = np.random.default_rng(11)
    endo_true = rng.normal(0, 1, 30)
    fib_true = rng.normal(0, 1, 30)
    expr = pd.DataFrame(
        {"PECAM1": endo_true + rng.normal(0, 0.1, 30), "COL1A1": fib_true + rng.normal(0, 0.1, 30), "MKI67": rng.normal(0, 1, 30)},
        index=[f"T{i}" for i in range(30)],
    ).T
    sc, _ = score_hierarchical_fine12_signature(expr, ["PECAM1", "COL1A1", "MKI67"], "Endothelial", ref, compartment_fractions=f)
    assert float(np.corrcoef(sc.to_numpy(), endo_true)[0, 1]) > 0.95

    ref_p = tmp_path / "ref.tsv"
    ref.to_csv(ref_p, sep="\t", index=False)
    sig_p = tmp_path / "sigs_f12.tsv"
    pd.DataFrame([{"sig_id": "Endo_Sig", "gene": g, "named_parent": "Endothelial"} for g in ["PECAM1", "COL1A1", "MKI67"]]).to_csv(sig_p, sep="\t", index=False)
    out_p = tmp_path / "w_f12.tsv"
    rc = cli_main(["weight", "--signatures", str(sig_p), "--reference", str(ref_p), "--out", str(out_p), "--gamma", "3"])
    assert rc == 0
    out_df = pd.read_table(out_p).set_index("gene")
    assert out_df.loc["PECAM1", "normalized_weight"] > 0.95


def test_m03_regularized_weight_vs_physical_majority_counterexample():
    """Regression test (M03): regularized w_g(p) is strictly conservative relative to physical S_mol.

    Exact rational counterexample: f_p = 1/10, mu_p = 10, mu_k = 1 for all k != p,
    with no DepMap upper-envelope excess (DepMap q90 <= log2(1 + 1) = 1.0).
    Then R = 10 > (1 - f)/f = 9 and physical S_mol = 10/19 ~= 0.5263 > 0.5,
    whereas regularized w_g(p) = (1.05 / 2.40) * (10 / 11) = 35/88 ~= 0.3977 < 0.5.
    Removing regularization (eps=0, det_scale=0, no DepMap excess) recovers S_mol = 10/19 exactly.
    """
    from fractions import Fraction

    f = {"Neutrophil": 0.05, "myeloid": 0.15, "epithelial": 0.50, "T_NK": 0.10, "B": 0.10, "stroma": 0.10}
    ref = pd.DataFrame([
        {
            "gene": "G_BORDER",
            "CPM_Neutrophil": 1.0,
            "CPM_myeloid": 1.0,
            "CPM_epithelial": 1.0,
            "CPM_T_NK": 10.0,
            "CPM_B": 1.0,
            "CPM_stroma": 1.0,
            "DepMapTrain_q90_log2TPM": 1.0,  # linear TPM = 2^1 - 1 = 1.0 (no envelope excess)
        }
    ])
    s_mol_exact = Fraction(1, 10) * 10 / (Fraction(1, 10) * 10 + Fraction(9, 10) * 1)
    w_exact = (Fraction(1, 10) * Fraction(21, 2) / (Fraction(1, 10) * Fraction(21, 2) + Fraction(9, 10) * Fraction(3, 2))) * Fraction(10, 11)
    assert s_mol_exact == Fraction(10, 19)
    assert w_exact == Fraction(35, 88)
    assert s_mol_exact > Fraction(1, 2) > w_exact

    w_reg = compute_mass_action_posterior(
        ref, "T_NK", compartment_fractions=f, pseudocount_cpm=0.5, detection_scale_cpm=1.0
    )
    assert np.isclose(w_reg["G_BORDER"], float(w_exact), atol=1e-12)
    assert w_reg["G_BORDER"] < 0.5

    w_unreg = compute_mass_action_posterior(
        ref, "T_NK", compartment_fractions=f, pseudocount_cpm=0.0, detection_scale_cpm=0.0
    )
    assert np.isclose(w_unreg["G_BORDER"], float(s_mol_exact), atol=1e-12)
    assert w_unreg["G_BORDER"] > 0.5


def test_custom_non_oncology_tissue_without_epithelial_or_depmap():
    """Verify unmodified closed-form mass-action posterior works natively on non-oncology tissues."""
    f = {"Excit": 0.45, "Inhib": 0.15, "Oligo": 0.20, "Astro": 0.10, "OPC": 0.05, "Micro": 0.03, "EndoMural": 0.02}
    ref = pd.DataFrame([
        {"gene": "CX3CR1", "CPM_Excit": 0.1, "CPM_Inhib": 0.1, "CPM_Oligo": 0.2, "CPM_Astro": 0.3, "CPM_OPC": 0.2, "CPM_Micro": 250.0, "CPM_EndoMural": 0.2},
        {"gene": "ACTB", "CPM_Excit": 100.0, "CPM_Inhib": 100.0, "CPM_Oligo": 100.0, "CPM_Astro": 100.0, "CPM_OPC": 100.0, "CPM_Micro": 100.0, "CPM_EndoMural": 100.0},
    ])
    w = compute_mass_action_posterior(ref, "Micro", compartment_fractions=f)
    assert w["CX3CR1"] > 0.90
    assert w["ACTB"] < 0.05


