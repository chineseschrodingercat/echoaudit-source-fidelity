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


def test_restyled_plot_frames():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_details import FRAME_WIDTH, TYPE_LADDER, finish

    fig, (ax_open, ax_box, ax_none) = plt.subplots(1, 3)
    ax_open.set_xlim(0, 125)
    ax_open._xbounds = (0, 100)
    ax_box._frame = "box"
    ax_none._frame = "none"
    ax_open.set_title("panel", fontsize=6.8)
    finish(fig)

    for side in ("left", "bottom"):
        assert ax_open.spines[side].get_visible()
        assert ax_open.spines[side].get_linewidth() == FRAME_WIDTH == 0.6
        assert ax_open.spines[side].get_edgecolor() == (0.0, 0.0, 0.0, 1.0)
    for side in ("right", "top"):
        assert not ax_open.spines[side].get_visible()
    np.testing.assert_allclose(ax_open.spines["bottom"].get_bounds(), (0.0, 100.0))

    for spine in ax_box.spines.values():
        assert spine.get_visible() and spine.get_linewidth() == FRAME_WIDTH
    for spine in ax_none.spines.values():
        assert not spine.get_visible()
    assert ax_open.title.get_fontsize() in TYPE_LADDER
    plt.close(fig)
