"""Unit and CLI tests for the bundled searchable 522-signature EchoAudit catalog."""
from echoaudit import catalog_summary, load_catalog, lookup_signature
from echoaudit.cli import main as cli_main


def test_load_catalog_complete_522_signatures():
    df = load_catalog()
    assert len(df) == 522
    assert int(df["strict_cell_type"].sum()) == 460
    assert (df["EchoAudit_Grade"] == "GRADE_A_BULK_READY").sum() == 94
    assert (df["EchoAudit_Grade"] == "GRADE_D_SCNA_DOSAGE_ARTIFACT").sum() == 19


def test_lookup_signature_filters():
    ce7 = lookup_signature("S06", library="EcoTyper", grade="D")
    assert "EcoTyper::CD4 T cells S06" in set(ce7["sig_id"])
    assert "EcoTyper::Plasma cells S06" in set(ce7["sig_id"])

    exact_hit = lookup_signature("Bagaev::T_cells", exact=True)
    assert len(exact_hit) == 1
    assert exact_hit.iloc[0]["EchoAudit_Grade"] == "GRADE_A_BULK_READY"

    tnk_a = lookup_signature(parent="T_NK", grade="A")
    assert len(tnk_a) > 0
    assert set(tnk_a["named_parent"]) == {"T_NK"}
    assert set(tnk_a["EchoAudit_Grade"]) == {"GRADE_A_BULK_READY"}


def test_catalog_summary_and_cli_lookup(tmp_path, capsys):
    summ = catalog_summary()
    assert int(summ["n_strict"].sum()) == 460
    assert int(summ["grade_CD_fail"].sum()) == 286

    out_tsv = tmp_path / "hits.tsv"
    rc = cli_main(["lookup", "CD8", "--grade", "A", "--out", str(out_tsv)])
    assert rc == 0
    assert out_tsv.exists()
    out = capsys.readouterr().out
    assert "Matched" in out

    rc_sum = cli_main(["lookup", "--summary"])
    assert rc_sum == 0
