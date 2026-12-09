"""CLI integration tests for the `echoaudit` command-line entrypoint."""
import subprocess
import sys

import pandas as pd

from echoaudit.cli import main as cli_main


def test_cli_demo_exits_zero(capsys):
    rc = cli_main(["demo", "--seed", "42"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "GRADE_A_BULK_READY" in out
    assert "RETAINED_CLEAN" in out
    assert "GRADE_D_SCNA_DOSAGE_ARTIFACT" in out
    assert "FLAGGED_UNRESCUABLE" in out


def test_cli_purge_and_adaptive_compact_panel_roundtrip(tmp_path):
    ref_path = tmp_path / "ref.tsv"
    pd.DataFrame(
        [
            {"gene": f"T{i}", "R_T_NK": 20.0, "CPM_T_NK": 100.0, "MolShare_T_NK": 0.80, "DepMapTrain_med_log2TPM": 0.05, "DepMapTrain_q90_log2TPM": 0.2, "DepMapTrain_cis_DNACN_rho": 0.05}
            for i in range(6)
        ]
        + [
            {"gene": f"BAD{i}", "R_T_NK": 0.1, "CPM_T_NK": 1.0, "MolShare_T_NK": 0.01, "DepMapTrain_med_log2TPM": 4.5, "DepMapTrain_q90_log2TPM": 6.0, "DepMapTrain_cis_DNACN_rho": 0.50}
            for i in range(6)
        ]
    ).to_csv(ref_path, sep="\t", index=False)

    sig_path = tmp_path / "sigs.tsv"
    pd.DataFrame(
        [{"sig_id": "Compact_2gene", "gene": f"T{i}", "named_parent": "T_NK"} for i in range(2)]
        + [{"sig_id": "Mixed_T", "gene": f"T{i}", "named_parent": "T_NK"} for i in range(5)]
        + [{"sig_id": "Mixed_T", "gene": f"BAD{i}", "named_parent": "T_NK"} for i in range(5)]
        + [{"sig_id": "Hollow_T", "gene": f"BAD{i}", "named_parent": "T_NK"} for i in range(6)]
    ).to_csv(sig_path, sep="\t", index=False)

    out_path = tmp_path / "purified.tsv"
    rc = cli_main(["purge", "--signatures", str(sig_path), "--reference", str(ref_path), "--out", str(out_path)])
    assert rc == 0
    res = pd.read_table(out_path).set_index("sig_id")
    assert res.loc["Compact_2gene", "EchoPurge_status"] == "RETAINED_CLEAN"
    assert int(res.loc["Compact_2gene", "n_purified"]) == 2
    assert res.loc["Mixed_T", "EchoPurge_status"] == "RESCUED_PURIFIED"
    assert int(res.loc["Mixed_T", "n_purified"]) == 5
    assert res.loc["Hollow_T", "EchoPurge_status"] == "FLAGGED_UNRESCUABLE"


def test_module_entrypoint_version():
    import echoaudit
    proc = subprocess.run([sys.executable, "-m", "echoaudit.cli", "--version"], capture_output=True, text=True, check=True)
    assert f"echoaudit {echoaudit.__version__}" in proc.stdout
