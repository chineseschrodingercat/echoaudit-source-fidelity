"""Machine-precision cross-verification of vectorized Breslow stratified Cox vs statsmodels.PHReg."""
import numpy as np
import pandas as pd
import pytest

from echoaudit.cox import non_parent_donor_cox_reattribution, prepare_strata_index, stratified_breslow_cox


def test_breslow_cox_matches_statsmodels_to_machine_precision():
    statsmodels = pytest.importorskip("statsmodels.duration.hazard_regression")
    rng = np.random.default_rng(2026)
    n = 400
    strata = rng.choice(["BRCA", "LUAD", "COAD", "SKCM"], size=n)
    X = rng.normal(0.0, 1.0, size=(n, 3))
    linpred = 0.45 * X[:, 0] - 0.30 * X[:, 1] + 0.20 * X[:, 2]
    # Generate tied survival times to exercise Breslow ties rigorously
    times = np.round(rng.exponential(scale=10.0 * np.exp(-linpred)), 1) + 0.1
    status = rng.binomial(1, 0.65, size=n)

    st_info = prepare_strata_index(times, status, strata)
    beta0, se0, z0 = stratified_breslow_cox(st_info, X)

    ph = statsmodels.PHReg(times, X, status=status, strata=strata, ties="breslow").fit()
    assert abs(beta0 - ph.params[0]) < 1e-11
    assert abs(se0 - ph.bse[0]) < 1e-10
    assert abs(z0 - ph.tvalues[0]) < 1e-9


def test_strict_non_parent_conditioning_preserves_true_parent_and_collapses_echo():
    rng = np.random.default_rng(99)
    n = 600
    strata = rng.choice(["C1", "C2", "C3"], size=n)
    true_t = rng.normal(0, 1, size=n)
    true_caf = rng.normal(0, 1, size=n)
    # Hazard driven ONLY by true T (-0.5) and true CAF (+0.6)
    times = rng.exponential(scale=100.0 * np.exp(-(-0.5 * true_t + 0.6 * true_caf))) + 1.0
    status = rng.binomial(1, 0.7, size=n)

    # True T-cell sig vs CAF-echo macrophage sig
    scores = pd.DataFrame(
        {
            "True_T_Sig": true_t + rng.normal(0, 0.15, size=n),
            "CAF_Echo_Mac_Sig": 0.95 * true_caf + rng.normal(0, 0.25, size=n),
        }
    ).T
    donors = pd.DataFrame({"Anchor_T": true_t, "Anchor_CAF": true_caf})
    res = non_parent_donor_cox_reattribution(
        scores_df=scores,
        sig_parents={"True_T_Sig": "T_NK", "CAF_Echo_Mac_Sig": "myeloid"},
        donor_anchors=donors,
        anchor_lineages={"Anchor_T": "T_NK", "Anchor_CAF": "stroma"},
        time_arr=times,
        status_arr=status,
        strata_arr=strata,
    ).set_index("sig_id")

    # True_T_Sig stays protective under non-parent adjustment (does not adjust on Anchor_T)
    assert res.loc["True_T_Sig", "Z_nonParentAdj"] < -5.0
    assert bool(res.loc["True_T_Sig", "lost_sig_or_flipped"]) is False
    # CAF_Echo_Mac_Sig attenuates once non-parent Anchor_CAF is conditioned out
    assert res.loc["CAF_Echo_Mac_Sig", "Z_uni"] > 5.0
    assert abs(res.loc["CAF_Echo_Mac_Sig", "Z_nonParentAdj"]) < 1.96
    assert bool(res.loc["CAF_Echo_Mac_Sig", "lost_sig_or_flipped"]) is True
