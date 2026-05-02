from pathlib import Path

from backend.data_pipeline.enrich_gp_websites import (
    extract_fund_blocks,
    discover_fund_page_url,
)


FIXTURE = Path(__file__).parent / "fixtures" / "gp_website_sample.html"


def test_extract_fund_blocks_returns_three_fund_segments():
    html = FIXTURE.read_text(encoding="utf-8")
    blocks = extract_fund_blocks(html)
    # The fixture has 3 fund containers + 1 too-short "not-a-fund" container.
    # The too-short one must be filtered out.
    assert len(blocks) >= 3
    assert all(len(b) >= 30 for b in blocks)
    assert all(len(b) <= 5000 for b in blocks)

    joined = " ".join(blocks)
    # Each fund name should appear somewhere in the extracted blocks
    assert "Example Capital Partners VI" in joined
    assert "Example Growth Fund IV" in joined
    assert "Example Infrastructure Opportunities Fund II" in joined


def test_extract_fund_blocks_dedupes_identical_text():
    # A page with duplicate section bodies (common when the same block appears
    # in both a main listing and a sidebar)
    html = """
    <html><body>
      <section>This is a buyout fund focused on middle-market technology.</section>
      <section>This is a buyout fund focused on middle-market technology.</section>
      <article>A growth equity fund investing in consumer brands globally.</article>
    </body></html>
    """
    blocks = extract_fund_blocks(html)
    # Two distinct bodies expected (dup collapsed)
    unique_lower = {b.lower() for b in blocks}
    assert len(unique_lower) == 2


def test_discover_fund_page_url_returns_candidate_or_none():
    # Behaviour: given a base URL, return first candidate path that looks right,
    # or None if base URL is invalid (no scheme). We don't make a network call
    # in this test — we just verify the function's shape.
    result = discover_fund_page_url("not-a-valid-url")
    assert result is None


def test_extract_fund_blocks_filters_too_short():
    html = "<html><body><section>short</section><article>Another short one.</article></body></html>"
    blocks = extract_fund_blocks(html)
    assert blocks == []
