import pytest
from pydantic import ValidationError
from backend.data_pipeline._enrich_schemas import BrochureExtraction, GPWebsiteFundDesc


def test_brochure_schema_accepts_valid():
    obj = BrochureExtraction(
        strategies=["Buyout"], sectors=["Technology"],
        geographies=["North America"],
        target_fund_size_min_usd_millions=500,
        target_fund_size_max_usd_millions=2000,
    )
    assert obj.strategies == ["Buyout"]


def test_brochure_schema_rejects_out_of_vocab_strategy():
    with pytest.raises(ValidationError):
        BrochureExtraction(
            strategies=["MadeUpCategory"], sectors=[], geographies=[],
            target_fund_size_min_usd_millions=None,
            target_fund_size_max_usd_millions=None,
        )


def test_brochure_schema_rejects_extra_fields():
    with pytest.raises(ValidationError):
        BrochureExtraction(
            strategies=[], sectors=[], geographies=[],
            target_fund_size_min_usd_millions=None,
            target_fund_size_max_usd_millions=None,
            extra_field="not allowed",
        )


def test_gp_website_schema_accepts_valid():
    obj = GPWebsiteFundDesc(
        fund_name_best_match="Example Fund VIII",
        description="A large-cap buyout fund focused on North America.",
        sectors=["Diversified"], geographies=["North America"],
    )
    assert obj.description.startswith("A large-cap")


def test_gp_website_schema_defaults_are_permissive():
    # Empty description allowed; subagent might be uncertain
    obj = GPWebsiteFundDesc()
    assert obj.fund_name_best_match == ""
    assert obj.description == ""
    assert obj.sectors == []
    assert obj.geographies == []
