"""Regression checks for ambiguous labels and malformed source inputs."""

import numpy as np
import pandas as pd
import pytest

from echoaudit.auditor import grade_signature_table
from echoaudit.cli import main
from echoaudit.io_utils import load_reference_table, load_signatures_tsv
from echoaudit.metrics import exact_shapley_shares
from echoaudit.probabilistic import (
    compute_mass_action_posterior,
    score_probabilistic_signature,
)


def metrics():
    return pd.DataFrame(
        {
            "named_parent": ["B"],
            "strict_cell_type": ["true"],
            "cross_lineage_dominated": ["False"],
            "med_parent_shap_pct": [70.0],
            "med_parent_R": [8.0],
            "DepMap_899_med_log2TPM": [0.1],
        }
    )


def test_text_flags_are_parsed_as_booleans():
    row = metrics()
    assert grade_signature_table(row).EchoAudit_Grade.iloc[0].startswith("GRADE_A")
    row["strict_cell_type"] = "0"
    assert grade_signature_table(row).EchoAudit_Grade.iloc[0].startswith("EXEMPT")


@pytest.mark.parametrize("token", ["?", np.nan, pd.NA, 2, "maybe"])
def test_missing_or_invalid_flags_do_not_receive_grades(token):
    row = metrics()
    row["cross_lineage_dominated"] = token
    with pytest.raises(ValueError, match="cross_lineage_dominated"):
        grade_signature_table(row)


@pytest.mark.parametrize("index", [-1, 3, 1.2, True])
def test_gene_index_bounds(index):
    with pytest.raises(ValueError, match="indices"):
        exact_shapley_shares(np.ones((2, 3)), [index])


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf])
def test_invalid_expression_and_fractions(bad):
    with pytest.raises(ValueError, match="Counts"):
        exact_shapley_shares(np.array([[1.0, bad], [0.0, 1.0]]), [0])
    ref = pd.DataFrame({"CPM_B": [10.0], "CPM_myeloid": [1.0]})
    with pytest.raises(ValueError, match="fractions"):
        compute_mass_action_posterior(
            ref, "B", compartment_fractions={"B": bad, "myeloid": 1.0}
        )


def test_missing_masses_report_uniform_fallback():
    expr = pd.DataFrame([[0.0, 3.0], [2.0, 4.0]], index=["g", "h"])
    with pytest.warns(RuntimeWarning, match="posterior mass"):
        scores, diag = score_probabilistic_signature(
            expr, ["g", "h"], pd.Series(dtype=float)
        )
    np.testing.assert_allclose(scores, [-1.0, 1.0])
    assert diag["mean_posterior_weight"] == 0.0


def test_unexpressed_gene_has_zero_weight_when_detection_scale_is_disabled():
    ref = pd.DataFrame({"CPM_B": [0.0], "CPM_myeloid": [3.0]})
    result = compute_mass_action_posterior(
        ref,
        "B",
        compartment_fractions={"B": 0.1, "myeloid": 0.9},
        pseudocount_cpm=0,
        detection_scale_cpm=0,
    )
    assert result.iloc[0] == 0.0


def test_gene_sets_preserve_identifiers_and_remove_duplicate_markers(tmp_path):
    p = tmp_path / "signatures.tsv"
    p.write_text("sig_id\tgene\tnamed_parent\n01\t G1\tB\n01\tG1\tB\n01\tG2\tB\n")
    assert load_signatures_tsv(p) == ({"01": ["G1", "G2"]}, {"01": "B"})


@pytest.mark.parametrize(
    "row", ["1\t\tB", "1\t \tB", "\tG2\tB", "1\tG2\t ", "1\tG2\tDC"]
)
def test_ambiguous_signature_rows_are_rejected(tmp_path, row):
    p = tmp_path / "s.tsv"
    p.write_text(f"sig_id\tgene\tnamed_parent\n1\tG\tB\n{row}\n")
    with pytest.raises(ValueError, match="Missing|Conflicting"):
        load_signatures_tsv(p)


@pytest.mark.parametrize("gene", ["", "  ", "G1", " G1 "])
def test_reference_requires_one_row_per_gene(tmp_path, gene):
    p = tmp_path / "ref.tsv"
    p.write_text(f"gene\tCPM_B\nG1\t3\n{gene}\t5\n")
    with pytest.raises(ValueError, match="gene"):
        load_reference_table(p)


@pytest.mark.parametrize("gamma", ["-1", "0", "nan", "inf"])
def test_invalid_cli_gamma(gamma):
    with pytest.raises(ValueError, match="gamma"):
        main(
            [
                "weight",
                "--gamma",
                gamma,
                "--reference",
                "unused",
                "--signatures",
                "unused",
                "--out",
                "unused",
            ]
        )


def test_cli_discloses_uniform_fallback(tmp_path):
    s, r, dest = (tmp_path / f"{name}.tsv" for name in ["s", "r", "out"])
    s.write_text("sig_id\tgene\tnamed_parent\n1\tunknown\tB\n1\tmissing\tB\n")
    r.write_text("gene\tCPM_B\tCPM_myeloid\nG1\t2\t3\n")
    with pytest.warns(RuntimeWarning, match="uniform"):
        assert (
            main(
                [
                    "weight",
                    "--reference",
                    str(r),
                    "--signatures",
                    str(s),
                    "--out",
                    str(dest),
                ]
            )
            == 0
        )
    np.testing.assert_allclose(pd.read_table(dest).normalized_weight, [0.5, 0.5])
