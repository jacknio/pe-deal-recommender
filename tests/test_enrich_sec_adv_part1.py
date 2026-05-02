"""Tests for backend.data_pipeline.enrich_sec_adv_part1.

All tests use a stubbed httpx.Client — no live sec-api.io calls.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.data_pipeline.enrich_sec_adv_part1 import (
    SecApiClient,
    _extract_part1_fields,
    _escape_lucene,
    fetch_firm_adv,
    run,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(payload: dict[str, Any], status: int = 200) -> httpx.Response:
    request = httpx.Request("POST", "https://api.sec-api.io/form-adv/firm")
    return httpx.Response(status, json=payload, request=request)


def _mock_client(responses: list[httpx.Response]) -> httpx.Client:
    """Build an httpx.Client whose .post(...) returns the next response in order."""
    idx = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        i = idx["i"]
        idx["i"] += 1
        if i >= len(responses):
            return _make_response({"hits": []})
        return responses[i]

    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport)


# ---------------------------------------------------------------------------
# _escape_lucene
# ---------------------------------------------------------------------------

class TestEscapeLucene:
    def test_quotes_escaped(self):
        assert _escape_lucene('he said "hi"') == 'he said \\"hi\\"'

    def test_backslashes_doubled(self):
        assert _escape_lucene("a\\b") == "a\\\\b"

    def test_plain_passthrough(self):
        assert _escape_lucene("Blackstone") == "Blackstone"


# ---------------------------------------------------------------------------
# _extract_part1_fields
# ---------------------------------------------------------------------------

class TestExtractPart1:
    def test_complete_filing(self):
        hit = {
            "Info": {"FirmCrdNb": "361", "FirmName": "KKR"},
            "Q5F2C": 518_000_000_000,   # $518B RAUM
            "MainAddr": {"Cntry": "United States"},
            "FormInfo": {"FirstFormDate": "2011-03-30"},
        }
        r = _extract_part1_fields(hit, firm_name="KKR")
        assert r.cik == "361"
        assert r.firm_name == "KKR"
        assert r.aum_usd_millions == 518000.0
        assert r.founded_year == 2011
        assert r.hq_country == "United States"

    def test_aum_nested_under_q5(self):
        """sec-api.io sometimes nests Q5F2C inside Q5 rather than flat."""
        hit = {
            "Info": {"FirmCrdNb": "123"},
            "Q5": {"F2C": 2_500_000_000},
            "MainAddr": {"Cntry": "GBR"},
            "FormInfo": {"FirstFormDate": "2018-06-15"},
        }
        r = _extract_part1_fields(hit, firm_name="X")
        assert r.aum_usd_millions == 2500.0

    def test_missing_aum_returns_none(self):
        hit = {"Info": {"FirmCrdNb": "999"}, "MainAddr": {}, "FormInfo": {}}
        r = _extract_part1_fields(hit, firm_name="Y")
        assert r.aum_usd_millions is None
        assert r.founded_year is None
        assert r.hq_country is None

    def test_malformed_aum_returns_none(self):
        hit = {
            "Info": {"FirmCrdNb": "1"},
            "Q5F2C": "not-a-number",
            "MainAddr": {}, "FormInfo": {},
        }
        r = _extract_part1_fields(hit, firm_name="Z")
        assert r.aum_usd_millions is None

    def test_short_date_tolerated(self):
        """FirstFormDate sometimes arrives as just a year."""
        hit = {"Info": {}, "MainAddr": {}, "FormInfo": {"FirstFormDate": "2005"}}
        r = _extract_part1_fields(hit, firm_name="Q")
        assert r.founded_year == 2005


# ---------------------------------------------------------------------------
# SecApiClient
# ---------------------------------------------------------------------------

class TestSecApiClient:
    def test_missing_token_raises(self, monkeypatch):
        monkeypatch.delenv("SEC_API_IO_TOKEN", raising=False)
        with pytest.raises(RuntimeError, match="token missing"):
            SecApiClient(token=None)

    def test_explicit_token_wins(self, monkeypatch):
        monkeypatch.delenv("SEC_API_IO_TOKEN", raising=False)
        c = SecApiClient(token="explicit-abc", client=_mock_client([]))
        assert c.token == "explicit-abc"

    def test_env_token_picked_up(self, monkeypatch):
        monkeypatch.setenv("SEC_API_IO_TOKEN", "env-xyz")
        c = SecApiClient(client=_mock_client([]))
        assert c.token == "env-xyz"

    def test_search_firm_sends_auth_and_query(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _make_response({"hits": [{"Info": {"FirmName": "KKR"}}]})

        transport = httpx.MockTransport(handler)
        with httpx.Client(transport=transport) as client:
            c = SecApiClient(token="t", client=client)
            c.search_firm('Info.FirmName:"KKR"', size=1)

        assert len(captured) == 1
        req = captured[0]
        assert req.headers["Authorization"] == "t"
        body = json.loads(req.content)
        assert body["query"] == 'Info.FirmName:"KKR"'
        assert body["size"] == "1"


# ---------------------------------------------------------------------------
# fetch_firm_adv
# ---------------------------------------------------------------------------

class TestFetchFirmAdv:
    def test_hit_returns_part1(self):
        payload = {
            "hits": [{
                "Info": {"FirmCrdNb": "361", "FirmName": "KKR"},
                "Q5F2C": 518_000_000_000,
                "MainAddr": {"Cntry": "US"},
                "FormInfo": {"FirstFormDate": "2011-03-30"},
            }],
        }
        with httpx.Client(transport=httpx.MockTransport(
            lambda r: _make_response(payload),
        )) as client:
            c = SecApiClient(token="t", client=client)
            r = fetch_firm_adv(c, "KKR")
        assert r is not None
        assert r.cik == "361"
        assert r.aum_usd_millions == 518000.0

    def test_empty_hits_returns_none(self):
        with httpx.Client(transport=httpx.MockTransport(
            lambda r: _make_response({"hits": []}),
        )) as client:
            c = SecApiClient(token="t", client=client)
            assert fetch_firm_adv(c, "Nonexistent") is None

    def test_http_error_returns_none(self):
        """Network errors bubble up as None — caller logs as a miss."""
        def raise_err(r):
            raise httpx.ConnectError("no network")

        with httpx.Client(transport=httpx.MockTransport(raise_err)) as client:
            c = SecApiClient(token="t", client=client)
            assert fetch_firm_adv(c, "KKR") is None


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

class TestRun:
    def test_run_writes_csv_and_manifest(self, tmp_path: Path):
        payloads = [
            {"hits": [{
                "Info": {"FirmCrdNb": "361", "FirmName": "KKR"},
                "Q5F2C": 518_000_000_000,
                "MainAddr": {"Cntry": "United States"},
                "FormInfo": {"FirstFormDate": "2011-03-30"},
            }]},
            {"hits": []},   # Blackstone miss
        ]
        responses = [_make_response(p) for p in payloads]
        client = SecApiClient(token="t", client=_mock_client(responses))

        manifest = run(
            firm_names=["KKR", "Blackstone"],
            out_dir=tmp_path,
            client=client,
            sleep_s=0,
        )
        csv_text = (tmp_path / "sec_adv_part1.csv").read_text()
        assert "KKR" in csv_text
        assert "518000.0" in csv_text
        assert "Blackstone" not in csv_text  # miss, not written

        assert manifest["row_count"] == 1
        assert manifest["miss_count"] == 1
        assert manifest["misses"] == ["Blackstone"]
        assert manifest["source_api"] == "sec-api.io"

    def test_run_with_no_hits_writes_header_only_csv(self, tmp_path: Path):
        responses = [_make_response({"hits": []})]
        client = SecApiClient(token="t", client=_mock_client(responses))
        manifest = run(firm_names=["X"], out_dir=tmp_path, client=client, sleep_s=0)
        assert manifest["row_count"] == 0
        csv_text = (tmp_path / "sec_adv_part1.csv").read_text()
        # header row only
        assert csv_text.startswith("cik,firm_name,")
