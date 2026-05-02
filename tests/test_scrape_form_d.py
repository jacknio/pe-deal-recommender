from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.scrape_form_d import FormDScraper


def test_form_d_scraper_constructs(tmp_path: Path):
    s = FormDScraper(output_dir=tmp_path, start_year=2023, end_year=2023)
    assert s.name == "form_d"
    assert s.contract().source_name == "SEC_EDGAR_Form_D"


def test_form_d_contract_validates_synthetic(tmp_path: Path):
    s = FormDScraper(output_dir=tmp_path, start_year=2023, end_year=2023)
    df = pd.DataFrame({
        "fund_id_temp": [f"x{i}" for i in range(500)],
        "name": ["Test"] * 500,
        "gp_firm_name_raw": ["Test"] * 500,
        "filing_date": ["2023-01-01"] * 500,
        "vintage_year": [2023] * 500,
        "vintage_half": ["H1"] * 250 + ["H2"] * 250,
        "cik": ["0001"] * 500,
        "accession_number": [f"acc{i}" for i in range(500)],
    })
    s.contract().validate(df)  # should not raise


def test_form_d_contract_rejects_out_of_bounds(tmp_path: Path):
    s = FormDScraper(output_dir=tmp_path, start_year=2023, end_year=2023)
    df = pd.DataFrame({
        "vintage_year": [2023] * 50,
        "vintage_half": ["H1"] * 50,
    })
    with pytest.raises(ValueError, match="row count"):
        s.contract().validate(df)
