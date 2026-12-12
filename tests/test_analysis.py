"""Regression tests for inputs reused across the released figures."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "manuscript/tables"
sys.path.insert(0, str(ROOT / "scripts/nm_analysis"))
from recovery_counts import load_table
from comparisons import compare
from cortex_ranks import compare as cortex_ranks
from task_pairs import compare_endpoints


def table(key):
    return load_table(TABLES, key)


def test_cortex():
    for results, key in zip(cortex_ranks(TABLES), ["S13e", "S13g"]):
        pd.testing.assert_frame_equal(results, table(key), check_dtype=False)


def test_repeated_sets_and_paired_directions(tmp_path):
    dest = tmp_path / "comparison"
    compare(dest)
    for key, stem in [("S14i", "joint_directions"), ("S12m", "external_rules")]:
        pd.testing.assert_frame_equal(
            table(key), pd.read_csv(dest / (stem + ".csv")), check_dtype=False
        )
    pairs = compare_endpoints(table("S14c"), table("S14e"))
    pd.testing.assert_frame_equal(pairs, table("S14j"), check_dtype=False)
    counts = table("S14i").query("method=='C6' and margin==0")
    assert counts.n.sum() == 274
    assert counts.query("panel_A=='+-' and panel_B=='+-'").n.item() == 57
    assert counts.query("panel_A=='++' and panel_B=='++'").n.item() == 100


def test_external_reference():
    reference = table("S12b")
    alternate = table("S12l")
    assert alternate.sig_id.equals(reference.sig_id)
    assert alternate.catalog_EchoAudit_Grade.equals(reference.EchoAudit_Grade)
    assert (alternate.EchoAudit_Grade != reference.EchoAudit_Grade).sum() >= 9
    assert (alternate.catalog_n_shapley.dropna() <= 46).all()
    assert reference.strict_cell_type.sum() == 124
    assert reference.cross_lineage_dominated.sum() == 47


def test_survival_groups_and_time():
    frame = table("S9a")
    assert frame.set_index("sig_id").loc["TIDE::TAM M2", "named_parent"] == "myeloid"
    assert frame.EchoAudit_Grade.eq("TIDE_MODEL").equals(frame.sig_id.str.startswith("TIDE::"))
    assert frame.PH_logtime_score_P.lt(0.05).sum() == 55
    assert frame.PH_FDR_log_M0.lt(0.05).sum() == 3
    assert not frame.columns.str.contains("PH_TimeInt").any()
    assert np.isfinite(frame.PH_logtime_score_Z).all()


def test_closed_plot_frame():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_details import finish

    fig, ax = plt.subplots()
    ax.set_ylim(5, -1)
    ax.spines["left"].set_bounds(0, 2)
    ax.spines["right"].set_visible(False)
    finish(fig)
    for side, spine in ax.spines.items():
        assert spine.get_visible() and spine.get_linewidth() == 1.05
        assert spine.get_edgecolor() == (0.0, 0.0, 0.0, 1.0)
        np.testing.assert_allclose(
            spine.get_bounds(), ax.get_ybound() if side in ("left", "right") else ax.get_xbound()
        )
    plt.close(fig)
