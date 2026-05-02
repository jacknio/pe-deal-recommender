from pathlib import Path

import pandas as pd

from backend.data_pipeline.scrape_pension_cppib_pe import (
    parse_cppib_pe_holdings,
    CPPIBPrivateEquityParser,
)


FIXTURE = Path(__file__).parent / "fixtures" / "cppib_pe_holdings_sample.txt"


def test_parse_fixture_returns_three_rows():
    df = parse_cppib_pe_holdings(FIXTURE.read_text(encoding="utf-8"))
    assert len(df) == 3
    assert list(df.columns) == [
        "fund_name", "currency", "vintage_year",
        "deal_commitment", "paid_in_capital",
    ]


def test_parse_fixture_types_and_values():
    df = parse_cppib_pe_holdings(FIXTURE.read_text(encoding="utf-8"))
    row_i = df[df["fund_name"] == "Example Fund I"].iloc[0]
    assert row_i["currency"] == "USD"
    assert int(row_i["vintage_year"]) == 2020
    assert float(row_i["deal_commitment"]) == 500.0
    assert float(row_i["paid_in_capital"]) == 450.0

    row_ii = df[df["fund_name"] == "Example Fund II"].iloc[0]
    assert row_ii["currency"] == "EUR"


def test_parse_rejects_malformed_rows():
    df = parse_cppib_pe_holdings(FIXTURE.read_text(encoding="utf-8"))
    names = set(df["fund_name"])
    # Malformed and footnote/notes lines must NOT appear
    assert "Malformed Row Only Two Fields" not in names
    assert "Some Footnote Text At End" not in names
    assert not any("Paid in Capital" in n for n in names)


def test_parser_class_run_reads_from_raw_dir(tmp_path):
    # Arrange: CPPIBPrivateEquityParser().run() reads all .txt files under
    # backend/data/_raw/cppib/ and concatenates. Test it via a pointed-path
    # override by writing the fixture to a tmp raw dir.
    raw_dir = tmp_path / "cppib"
    raw_dir.mkdir()
    (raw_dir / "sample.txt").write_text(FIXTURE.read_text(encoding="utf-8"),
                                        encoding="utf-8")

    parser = CPPIBPrivateEquityParser(raw_dir=raw_dir)
    df = parser.run()
    assert len(df) == 3
    # realized_irr column must be present but null for all CPPIB rows
    assert "realized_irr" in df.columns
    assert df["realized_irr"].isna().all()
    assert "realized_multiple" in df.columns
    assert df["realized_multiple"].isna().all()
