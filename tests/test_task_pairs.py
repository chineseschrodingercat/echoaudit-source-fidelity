"""Regression tests for the paired estimates and local study paths."""

import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "manuscript" / "tables"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "nm_analysis"))
from paths import literature_dir
from recovery_counts import load_table
from task_pairs import compare_endpoints, direction_counts, equal_cancer, sibling_errors


def test_literature_folder_selection(tmp_path, monkeypatch):
    monkeypatch.delenv("ECHOAUDIT_LITERATURE", raising=False)
    monkeypatch.setattr("paths._CFG", {})
    parent = tmp_path / "data" / "signatures"
    assert literature_dir(tmp_path) == parent / "literature"
    for folder in ("study_a", "study_b"):
        (parent / folder).mkdir(parents=True)
        (parent / folder / "MANIFEST.csv").touch()
        if folder == "study_a":
            assert literature_dir(tmp_path) == parent / folder
    with pytest.raises(ValueError, match="multiple"):
        literature_dir(tmp_path)
    monkeypatch.setenv("ECHOAUDIT_LITERATURE", "local")
    assert literature_dir(tmp_path) == (tmp_path / "local").resolve()


def test_joint_changes_require_the_same_signatures():
    broad = load_table(TABLES, "S14c")
    fine = load_table(TABLES, "S14e")
    both = compare_endpoints(broad, fine)
    assert len(both) == 5 * 277
    d = direction_counts(both).query("method=='Prob_C6'").set_index("cohort")
    assert (d.paired == 274).all()
    assert list(d.loc[["CohortA_48", "CohortB_48"], "abundance_up_sublineage_down"]) == [83, 97]
    with pytest.raises(ValueError, match="parent"):
        compare_endpoints(broad[broad.sig_id != fine.sig_id.iloc[0]], fine)


def test_common_parent_denominator():
    first = sibling_errors(load_table(TABLES, "S10o")).iloc[0]
    assert (first.common, first.corrected, first.introduced) == (712, 82, 0)


def test_equal_cancer_alias_and_missing_cohort():
    cat = pd.DataFrame(
        [
            dict(
                sig_id="PublishedBench::A",
                named_parent="B",
                strict_cell_type=True,
                cross_lineage_dominated_in_46t=False,
            )
        ]
    )
    row = dict(
        sig_id="Paper1Ref::A",
        patient="p",
        named_parent="B",
        shap_Neut=0.0,
        shap_myeloid=0.2,
        shap_epi=0.1,
        shap_TNK=0.1,
        shap_B=0.6,
        shap_stroma=0.0,
    )
    data = pd.DataFrame([dict(row, cohort=c) for c in "abcd"])
    after = equal_cancer(cat, data)
    assert after.sig_id.iloc[0] == "PublishedBench::A" and not after.fail_eq4.iloc[0]
    with pytest.raises(ValueError, match="four"):
        equal_cancer(cat, data.iloc[:-1])
