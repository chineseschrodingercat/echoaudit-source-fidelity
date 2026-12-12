"""Tests for the presence, abundance and sublineage tests on a small synthetic stand-in for the DREAM mixtures."""
import os

import numpy as np
import pandas as pd
import pytest

from echoaudit import benchmark as bm
from echoaudit.cli import main as cli_main

PURIFIED = {"Breast": "breast", "CRC": "CRC", "Fibroblasts": "Fibroblasts", "Endothelial_cells": "Endothelial_cells",
            "Dendritic_cells_1": "Dendritic_cells", "Dendritic_cells_2": "Dendritic_cells", "Monocytes_1": "Monocytes", "Monocytes_2": "Monocytes",
            "Macrophages_1": "Macrophages", "Macrophages_2": "Macrophages", "NK_cells_1": "NK_cells", "NK_cells_2": "NK_cells", "Tregs": "Tregs",
            "Naive_CD4_T_cells_1": "Naive_CD4_T_cells", "Naive_CD4_T_cells_2": "Naive_CD4_T_cells", "Memory_CD4_T_cells_1": "Memory_CD4_T_cells",
            "Memory_CD4_T_cells_2": "Memory_CD4_T_cells", "Memory_CD8_T_cells_1": "Memory_CD8_T_cells", "Memory_CD8_T_cells_2": "Memory_CD8_T_cells",
            "Naive_CD8_T_cells_2": None, "Naive_B_cells_1": "Naive_B_cells", "Neutrophils_2": None}
T_POPS = ["NK_cells", "Tregs", "Naive_CD4_T_cells", "Memory_CD4_T_cells", "Memory_CD8_T_cells"]


@pytest.fixture(scope="module")
def dream_dir(tmp_path_factory):
    """96 mixtures of 13 populations and 22 purified libraries, each population with its own genes."""
    rng = np.random.default_rng(7)
    d = tmp_path_factory.mktemp("dream")
    pops = bm.POPULATIONS
    profiles = {}
    genes = [f"{p}_g{i}" for p in pops for i in range(6)] + [f"PANT_g{i}" for i in range(6)] + [f"NEUT_g{i}" for i in range(6)] + [f"HK_g{i}" for i in range(20)]
    for p in pops + ["Neutrophils", "Naive_CD8"]:
        v = pd.Series(1.0, index=genes)
        v[[g for g in genes if g.startswith("HK_")]] = 50.0
        v[[g for g in genes if g.startswith(p + "_g")]] = 400.0
        if p in T_POPS or p == "Naive_CD8":
            v[[g for g in genes if g.startswith("PANT_")]] = 300.0
        if p == "Neutrophils":
            v[[g for g in genes if g.startswith("NEUT_")]] = 500.0
        if p == "Monocytes":
            v[[g for g in genes if g.startswith("NEUT_g")][:3]] = 250.0   # three neutrophil genes are shared with monocytes
        profiles[p] = v
    names = [f"BM{i}" for i in range(1, 61)] + [f"RM{i}" for i in range(1, 37)]
    w = rng.dirichlet(np.r_[8.0, 8.0, np.ones(11)], size=96)
    w[:3, pops.index("Naive_B_cells")] = 0.0
    w = w / w.sum(axis=1, keepdims=True)
    shares = pd.DataFrame(w, index=names, columns=pops)
    shares["Cohort"] = ["A"] * 30 + ["B"] * 30 + ["A"] * 18 + ["B"] * 18
    shares.index.name = "Mixture"
    tpm = {}
    for n in names:
        mix = sum(shares.loc[n, p] * profiles[p] for p in pops)
        tpm[n] = mix * rng.lognormal(0.0, 0.05, len(genes))
    for lib, p in PURIFIED.items():
        base = profiles[p] if p else profiles["Neutrophils" if lib.startswith("Neutro") else "Naive_CD8"]
        tpm[lib] = base * rng.lognormal(0.0, 0.05, len(genes))
    pd.DataFrame(tpm, index=genes).to_csv(d / bm.TPM_FILE, compression="gzip")
    shares.to_csv(d / bm.SHARES_FILE, sep="\t")
    return d


def g(prefix, n=6):
    return [f"{prefix}_g{i}" for i in range(n)]


def test_load_and_groups(dream_dir):
    data = bm.load_dream(dream_dir)
    assert len(data.mixtures) == 96 and len(data.purified) == 22
    assert np.allclose(data.shares["T_NK"], data.shares[bm.GROUPS["T_NK"]].sum(axis=1))
    assert set(data.cohorts()) == {"all_96", "tumor_like_60", "random_36", "panel_A", "panel_B"}
    assert (data.shares["Neutrophil"] == 0).all()


def test_abundance_follows_parent_share(dream_dir):
    data = bm.load_dream(dream_dir)
    good = bm.abundance_test(data, g("PANT"), "T_NK").set_index("cohort")
    wrong = bm.abundance_test(data, g("breast"), "T_NK").set_index("cohort")
    assert good.loc["all_96", "rho_signature"] > 0.9
    assert wrong.loc["all_96", "rho_signature"] < 0.3


def test_sublineage_needs_sublineage_genes(dream_dir):
    data = bm.load_dream(dream_dir)
    treg = bm.sublineage_test(data, g("Tregs"), "T_NK", "Treg").set_index("cohort")
    pan = bm.sublineage_test(data, g("PANT"), "T_NK", "Treg").set_index("cohort")
    assert treg.loc["all_96", "partial_rho_signature"] > 0.8
    assert abs(pan.loc["all_96", "partial_rho_signature"]) < 0.4
    assert treg.loc["all_96", "held_fixed"] == "CD4"
    every = bm.sublineage_test(data, g("PANT"), "T_NK")
    assert set(every.sublineage) == {"CD8_T", "CD4_T", "NK", "Treg", "Memory_CD4", "Naive_CD4"}


def test_presence_calls_and_absent_lineage(dream_dir):
    data = bm.load_dream(dream_dir)
    b = bm.presence_test(data, g("Naive_B_cells"), "B").set_index("true_share")
    assert b.loc["absent", "n_mixtures"] == 3 and b.loc["absent", "share_above_cutoff"] == 0.0
    assert b.loc[b.index[-1], "share_above_cutoff"] == 1.0 and b.loc[b.index[-1], "auroc_vs_blanks"] == 1.0
    clean = bm.presence_test(data, g("NEUT")[3:], "Neutrophil").set_index("true_share")
    leaky = bm.presence_test(data, g("NEUT")[:3], "Neutrophil").set_index("true_share")
    # no neutrophil RNA in any mixture: a clean panel exceeds a 95th-percentile cutoff at about the nominal 5% rate
    assert clean.loc["absent", "n_mixtures"] == 96 and clean.loc["absent", "share_above_cutoff"] < 0.25
    # genes shared with monocytes raise the cutoff, because purified monocytes are among the blanks
    assert leaky.loc["absent", "cutoff"] > clean.loc["absent", "cutoff"] + 2
    assert len(clean) == 1 and list(clean.index) == ["absent"]


def test_statistics_match_definitions():
    rng = np.random.default_rng(1)
    x, z = rng.normal(size=60), rng.normal(size=60)
    y = x + rng.normal(size=60)
    from scipy.stats import spearmanr
    assert bm.spearman(x, y) == pytest.approx(spearmanr(x, y).statistic)
    assert bm.partial_spearman(x + 5 * z, y + 5 * z, z) < bm.spearman(x + 5 * z, y + 5 * z)
    assert bm.auroc([3, 4, 5], [0, 1, 2]) == 1.0 and bm.auroc([1, 1], [1, 1]) == 0.5
    assert np.isnan(bm.spearman(np.ones(10), np.arange(10)))


def test_report_and_inputs(dream_dir):
    report = bm.run_three_tests(g("PANT") + ["NOT_A_GENE"], "T_NK", dream_dir=dream_dir)
    assert report.n_genes == 7 and report.n_measured == 6
    text = "\n".join(report.summary())
    assert "presence:" in text and "abundance:" in text and "sublineage Treg:" in text
    assert set(report.to_frame().task) >= {"presence", "abundance", "sublineage"}
    absent = bm.run_three_tests(g("NEUT"), "Neutrophil", dream_dir=dream_dir)
    assert len(absent.abundance) == 0 and any("not tested" in n for n in absent.notes)
    with pytest.raises(ValueError):
        bm.run_three_tests(g("PANT"), "T_cells", dream_dir=dream_dir)
    with pytest.raises(ValueError):
        bm.run_three_tests(["NOT_A_GENE", "ALSO_NOT"], "T_NK", dream_dir=dream_dir)
    with pytest.raises(FileNotFoundError):
        bm.load_dream(os.path.join(str(dream_dir), "missing"))


def test_published_reference_is_bundled():
    ref = bm.published_reference()
    assert {"task", "key", "sig_id", "value"} <= set(ref.columns)
    assert (ref.task == "abundance").sum() == 390 and set(ref.key[ref.task == "abundance"]) == set(bm.PARENTS)


def test_cli_test_command(dream_dir, tmp_path, capsys):
    out = tmp_path / "report.tsv"
    rc = cli_main(["test", "--genes", ",".join(g("PANT")), "--parent", "T_NK", "--sublineage", "Treg", "--dream-dir", str(dream_dir), "--out", str(out)])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "abundance: rho" in printed and "sublineage Treg" in printed
    table = pd.read_table(out)
    assert {"presence", "abundance", "sublineage"} <= set(table.task)
    with pytest.raises(SystemExit):
        cli_main(["test", "--parent", "T_NK", "--dream-dir", str(dream_dir)])
