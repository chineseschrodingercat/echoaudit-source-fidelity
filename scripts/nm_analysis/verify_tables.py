"""Consistency checks on the source tables for the v3.5 analysis. No downloads."""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from summary_tables import main as summaries


def verify(folder):
    def tab(label):
        (path,) = folder.glob("Supplementary_Table_" + label + "_*")
        return pd.read_table(path)

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for label in ["S9i", "S12b", "S15a"]:
            shutil.copy(next(folder.glob("*_" + label + "_*")), work)
        summaries(work)
        for label in ["S15p", "S15q", "S15r"]:
            pd.testing.assert_frame_equal(
                tab(label), pd.read_table(next(work.glob("*_" + label + "_*")))
            )
    assert tab("S12b").query("strict_cell_type").paper_label.nunique() == 12
    assert tab("S12b").paper_label.nunique() == 13
    assert "DepMap_Train446_med_log2TPM" in tab("S12b")
    sites = tab("S13d")
    assert list(sites.N_Fail) == [286, 168, 261, 140, 176, 41]
    assert list(sites.iloc[3, 6:8]) == [71.52, 91.74]
    pairs = tab("S15q").query("matched")
    assert len(pairs) == 4 and pairs.raw_failure.sum() == 1 and pairs.filtered_failure.sum() == 0
    assert all(pairs.filtered_parent_pct > pairs.raw_parent_pct)
    variance = tab("S15r").query("cohort.str.startswith('PanCancer') and grade=='all'").iloc[0]
    assert (
        variance.fixed_rank_fail,
        variance.nonparent_over_half_explained,
        variance.nonparent_over_half_total,
    ) == (286, 316, 287)
    assert list(tab("S15p").query("group in ['all','C_D']").signatures) == [
        440,
        284,
        428,
        275,
    ]
    omitted = tab("S14b").query("physically_absent and cohort=='ALL_96'")
    assert len(omitted) == 15 and omitted.pass_official.sum() == 14
    ce = tab("S15g").query("Ecotype=='CE7'")
    assert sorted(ce.TCGA_cisCN_rank) == [1, 2, 3, 14]
    per_cancer = tab("S15h").groupby("sig_id").n_tumors
    assert per_cancer.sum().eq(9234).all() and per_cancer.size().eq(28).all()
    for cohort, raw, wt, lead in [
        ("CohortA_48", 0.828, 0.741, 5),
        ("CohortB_48", 0.781, 0.766, 6),
        ("BM_60_TumorLike", None, None, 6),
    ]:
        if raw is not None:
            d = (
                tab("S14c")
                .query("cohort==@cohort")
                .groupby("parent")[["rho_Generic", "rho_Prob_C6"]]
                .median()
            )
            assert len(d) == 4 and np.allclose(d.median(), [raw, wt], atol=0.00051)
        d = tab("S14e").query("cohort==@cohort").dropna(subset=["part_FineGeneric6"])
        g = d.groupby("fine_target")[["part_FineGeneric6", "part_Raw", "part_Prob_F12"]].median()
        assert (
            len(d) == 274
            and len(g) == 7
            and (g.part_FineGeneric6 > g[["part_Raw", "part_Prob_F12"]].max(axis=1)).sum() == lead
        )
    sel = tab("S15i").query("Pair=='CE7_CD4S06_vs_PlasmaS06'")
    for mask, n in [("Zero_singlet", [8831, 9639]), ("Zero_anchor", [455, 34])]:
        assert list(sel[sel.Tile_Mask == mask].n_tiles) == n
    assert np.allclose(
        sel.query("Tile_Mask=='Zero_anchor'").Partial_Spearman_ctrl_logUMI,
        [0.1033, 0.4111],
    )
    gate = "Compact56_2x_ZeroOverlap"
    a = tab("S7j").query("config==@gate and grade=='Grade_A'").set_index("scale")
    b = tab("S15l").query("Config==@gate and Scale_um==56 and Min_Retained_Genes==5")
    assert np.allclose(a.loc[["SingleCell", "56um"], "Cond_pct"], [33.71, 15.18], atol=0.005)
    assert b.n_sigs.sum() == 394
    c = tab("S15m").query("Config==@gate and Scale=='SingleCell'")
    assert c.n_units.sum() == 1250282
    assert tab("S16aa").query("study=='External'").sort_values("fraction")["T"].tolist() == [
        0,
        0,
        0,
        8,
        36,
    ]
    assert len(tab("S16ab")) == 91 and tab("S16ac").rank_up_auc_down.sum() == 10
    assert tab("S16ad").set_index("rank_change").loc["up"].tolist() == [27, 0, 0]
    assert tab("S16ae").query("n_omitted==2 and auroc_delta>0").shape[0] == 3
    phys = tab("S17a").query("study=='PaMIX' and target=='T_NK'")
    assert len(phys) == 30 and (phys.truth > 0).all() and not (phys.value > phys.threshold).any()
    assert abs(phys.truth.corr(phys.value, method="spearman") - 0.80823) < 1e-5
    d = (
        tab("S17u")
        .query("study=='bulk327' and panel=='frozen_Parse'")
        .pivot(index="target", columns="rule", values="BA")
    )
    assert np.allclose(
        d.loc[["B", "M", "T"], ["frozen", "paired_lab", "factorial_lab"]],
        np.array([[27, 36, 39], [28, 36, 40], [33, 32, 37]]) / 48,
    )
    assert (tab("S17v").query("study=='Parse'").groupby("target").gene.nunique() == 20).all()
    assert len(tab("S2c")) == 877 and tab("S2c").set_id.nunique() == 866
    assert tab("S2c").query("strict").set_id.nunique() == 791
    assert tab("S6b").fail_eq4.sum() == 278 and len(tab("S6b")) == 460
    assert tab("S12a").query("strict_cell_type and same_set_in_catalog").shape[0] == 5
    assert tab("S12b").cross_lineage_dominated.sum() == 47
    assert tab("S15o").query("scope=='heldout'").n_fail.tolist()[:3] == [47, 3, 44]
    assert len(tab("S11g")) == 8
    assert tab("S9a").PH_logtime_score_P.lt(0.05).sum() == 55
    assert tab("S9a").PH_FDR_log_M0.lt(0.05).sum() == 3
    assert tab("S9a").EchoAudit_Grade.eq("TIDE_MODEL").sum() == 5
    assert tab("S10w").test_delta.lt(0).sum() == 77
    assert len(tab("S14j")) == 1385
    for group in ["S10s", "S12n"]:
        frame = tab(group).query("parent != 'epithelial' and umi_gt50")
        assert (frame.shap_rk1.sum(), len(frame)) == ((75, 77) if group == "S10s" else (41, 41))
    assert sorted(
        tab("S4k").query("arm=='no_discovery_people' and CE=='CE7'")["rank"].to_list()
    ) == [1, 2, 4, 39]
    assert tab("S17aa").groupby(["target", "rule"]).donor.nunique().eq(6).all()
    # Multi-method scoring benchmark checks (Analysis v4.0, S18a-S18h + S18c2)
    s18a = tab("S18a").set_index("method")
    assert len(s18a) == 17
    assert s18a.loc["source_weighted_z", "vs_zscore_both_up"] == 100
    assert s18a.loc["source_weighted_z", "vs_zscore_abund_up_sub_down"] == 57
    assert s18a.loc["fine12_weighted_z", "vs_zscore_both_up"] == 101
    assert s18a.loc["fine12_weighted_z", "vs_zscore_abund_up_sub_down"] == 39
    s18b = tab("S18b")
    assert len(s18b) == 274
    m60 = s18b["min_abund_all6_bothPanels"] >= 0.60
    assert int(m60.sum()) == 116 and int((m60 & (s18b["max_sub_all6_bothPanels"] <= 0)).sum()) == 13
    s18c = tab("S18c")
    ss_ab = s18c.query("method=='ssgsea' and direction=='A_to_B'").iloc[0]
    assert np.allclose([ss_ab.select_by_abund, ss_ab.select_by_share], [0.567884, 0.742071], atol=1e-5)
    assert len(tab("S18c2")) == 168
    s18d = tab("S18d")
    assert (s18d.query("parent != 'all'")["delta_AB_minus_CD"] > 0).sum() == 50
    s18e = tab("S18e")
    inter3 = s18e.query("dataset=='IFNb_Ext13' and method=='INTERSECTION_3M_sing_ssgsea_gsva'").iloc[0]
    assert (inter3.T_mono1_count, inter3.Parse_mono1_of24, inter3.HIRISA_mono1_of15) == (24, 21, 3)
    s18f = tab("S18f").query("study=='DREAM_internal'").set_index("method")
    assert s18f.loc["z_frozen", "neutrophil_FP_of96"] == 2 and s18f.loc["z_refit", "neutrophil_FP_of96"] == 22
    assert len(tab("S18g")) == 9
    s18h = tab("S18h")
    assert (s18h["status"] == "FAIL").sum() == 0 and (s18h["status"] == "PASS").sum() >= 50
    print(
        "Verified signature counts, cohort recovery, copy-number ranks, source labels, grades, gate, paired changes, calibration and multi-method S18 benchmarks."
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    local = root / "manuscript_NM/tables"
    verify(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else (local if local.exists() else root / "manuscript/tables")
    )
