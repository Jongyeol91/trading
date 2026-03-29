"""Tests for S&P 500 constituents module."""

import json
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.data.sp500 import (
    SP500Constituent,
    _normalize_ticker,
    _save_cache,
    _load_cache,
    get_sp500_constituents,
    get_sp500_tickers,
    CACHE_FILE,
    CACHE_TTL,
)


class TestNormalizeTicker:
    def test_dot_to_hyphen(self):
        assert _normalize_ticker("BRK.B") == "BRK-B"

    def test_no_dot(self):
        assert _normalize_ticker("AAPL") == "AAPL"

    def test_multiple_dots(self):
        assert _normalize_ticker("BF.A.X") == "BF-A-X"


class TestSP500Constituent:
    def test_round_trip(self):
        c = SP500Constituent(ticker="AAPL", name="Apple Inc.", sector="Technology", sub_industry="Consumer Electronics")
        d = c.to_dict()
        c2 = SP500Constituent.from_dict(d)
        assert c == c2

    def test_from_dict_missing_optional(self):
        c = SP500Constituent.from_dict({"ticker": "AAPL", "name": "Apple"})
        assert c.sector == ""
        assert c.sub_industry == ""


class TestCache:
    def test_save_and_load(self, tmp_path):
        cache_file = tmp_path / "sp500_constituents.json"
        constituents = [
            SP500Constituent("AAPL", "Apple Inc.", "Technology", "Consumer Electronics"),
            SP500Constituent("MSFT", "Microsoft Corp.", "Technology", "Systems Software"),
        ]
        with patch("src.data.sp500.CACHE_DIR", tmp_path), \
             patch("src.data.sp500.CACHE_FILE", cache_file):
            _save_cache(constituents)
            loaded = _load_cache()
            assert loaded is not None
            assert len(loaded) == 2
            assert loaded[0].ticker == "AAPL"
            assert loaded[1].name == "Microsoft Corp."

    def test_load_expired_cache(self, tmp_path):
        cache_file = tmp_path / "sp500_constituents.json"
        data = {
            "timestamp": time.time() - CACHE_TTL - 3600,  # expired
            "constituents": [{"ticker": "AAPL", "name": "Apple", "sector": "", "sub_industry": ""}],
        }
        cache_file.write_text(json.dumps(data))
        with patch("src.data.sp500.CACHE_FILE", cache_file):
            result = _load_cache()
            assert result is None

    def test_load_missing_cache(self, tmp_path):
        cache_file = tmp_path / "nonexistent.json"
        with patch("src.data.sp500.CACHE_FILE", cache_file):
            assert _load_cache() is None


SAMPLE_HTML = """
<table id="constituents" class="wikitable sortable">
<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th></tr>
<tr><td>AAPL</td><td>Apple Inc.</td><td>Information Technology</td><td>Technology Hardware</td></tr>
<tr><td>MSFT</td><td>Microsoft Corp.</td><td>Information Technology</td><td>Systems Software</td></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td><td>Multi-Sector Holdings</td></tr>
</table>
"""


class TestFetchConstituents:
    def test_get_sp500_constituents_from_wiki(self, tmp_path):
        cache_file = tmp_path / "sp500_constituents.json"
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_HTML
        mock_resp.raise_for_status = MagicMock()

        with patch("src.data.sp500.CACHE_DIR", tmp_path), \
             patch("src.data.sp500.CACHE_FILE", cache_file), \
             patch("requests.get", return_value=mock_resp):
            result = get_sp500_constituents(force_refresh=True)

        assert len(result) == 3
        tickers = [c.ticker for c in result]
        assert "AAPL" in tickers
        assert "BRK-B" in tickers  # normalized from BRK.B
        assert result[0].name == "Apple Inc."

    def test_get_sp500_tickers(self, tmp_path):
        cache_file = tmp_path / "sp500_constituents.json"
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_HTML
        mock_resp.raise_for_status = MagicMock()

        with patch("src.data.sp500.CACHE_DIR", tmp_path), \
             patch("src.data.sp500.CACHE_FILE", cache_file), \
             patch("requests.get", return_value=mock_resp):
            tickers = get_sp500_tickers(force_refresh=True)

        assert isinstance(tickers, list)
        assert "AAPL" in tickers
        assert "BRK-B" in tickers

    def test_fallback_to_expired_cache_on_fetch_failure(self, tmp_path):
        cache_file = tmp_path / "sp500_constituents.json"
        data = {
            "timestamp": time.time() - CACHE_TTL - 3600,
            "constituents": [{"ticker": "AAPL", "name": "Apple", "sector": "Tech", "sub_industry": "HW"}],
        }
        cache_file.write_text(json.dumps(data))

        with patch("src.data.sp500.CACHE_DIR", tmp_path), \
             patch("src.data.sp500.CACHE_FILE", cache_file), \
             patch("requests.get", side_effect=Exception("Network error")):
            result = get_sp500_constituents(force_refresh=True)

        assert len(result) == 1
        assert result[0].ticker == "AAPL"

    def test_raises_when_no_cache_and_fetch_fails(self, tmp_path):
        cache_file = tmp_path / "nonexistent.json"
        with patch("src.data.sp500.CACHE_DIR", tmp_path), \
             patch("src.data.sp500.CACHE_FILE", cache_file), \
             patch("requests.get", side_effect=Exception("Network error")):
            with pytest.raises(RuntimeError, match="Cannot retrieve S&P 500"):
                get_sp500_constituents(force_refresh=True)
