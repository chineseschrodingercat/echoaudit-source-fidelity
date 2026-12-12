"""Tests for the analysis scripts. Run from a source checkout."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "manuscript" / "tables"
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "scripts" / "nm_analysis"))

from ph_diagnostic import log_time_score_test
from recovery_counts import control_counts, dream_counts, load_table
from tcga_nonparent_cox import prepare_strata_index


def test_log_time_score_with_breslow_ties():
    # survival 3.8-12: cox.zph(coxph(Surv(t, y) ~ x, ties="breslow"), transform="log")
    times = np.array([1, 2, 2, 3, 5, 7, 8, 9, 11])
    status = np.array([1, 1, 1, 0, 1, 1, 0, 1, 0])
    scores = np.array([0, 3, 2, 4, 1, 0, 3, 5, 2])
    strata = prepare_strata_index(times, status, np.zeros(len(times)))
    z, p = log_time_score_test(strata, scores, times, -0.3034763659994483)
    assert z**2 == pytest.approx(0.4514408998779121, abs=1e-9)
    assert p == pytest.approx(0.5016514870832829, abs=1e-9)


def test_dream_candidates_and_evaluable_states():
    frame = load_table(TABLES, "S14b")
    summary = dream_counts(frame)
    assert summary.loc[("ALL_96", True, False)].tolist() == [15, 15, 15, 14]
    assert summary.loc[("ALL_96", False, False)].tolist() == [48, 48, 40, 38]
    assert summary.loc[("BM_60_TumorLike", True, False)].tolist() == [15, 15, 13, 10]
    assert summary.loc[("ALL_96", False, True)].tolist() == [48, 13, 10, 10]
    assert summary.loc[("ALL_96", True, True)].tolist() == [15, 3, 3, 3]


def test_plot_checks_conflicting_recovery_calls():
    frame = load_table(TABLES, "S14b")
    frame.loc[frame.physically_absent, "pass_official"] = False
    with pytest.raises(ValueError, match="pass flag"):
        dream_counts(frame)


def test_duplicate_state_is_not_an_additional_observation():
    frame = load_table(TABLES, "S14b")
    with pytest.raises(ValueError, match="Duplicate"):
        dream_counts(pd.concat([frame, frame[frame.physically_absent]]))


def test_control_series():
    assert control_counts(TABLES) == {
        "noise": (3, 69),
        "intact": (43, 63),
        "organoid": (27, 63),
        "sarcoma": (16, 23),
        "pdx": (49, 63),
        "ablated": (50, 63),
        "lymphoma": (37, 39),
        "carcinoma": (60, 63),
    }


def test_survival_denominator_excludes_models_without_a_grade():
    frame = load_table(TABLES, "S9a")
    use = frame.strict_cell_type & frame.named_parent.ne("epithelial") & frame.M0_OS_P.lt(0.05)
    for group, n, count in [
        (("GRADE_A", "GRADE_B"), 100, 13),
        (("GRADE_C", "GRADE_D"), 139, 55),
    ]:
        x = frame[use & frame.EchoAudit_Grade.str.startswith(group)]
        changed = x.M1_OS_P.ge(0.05) | (x.M0_beta * x.M1_beta < 0)
        assert (len(x), int(changed.sum())) == (n, count)
