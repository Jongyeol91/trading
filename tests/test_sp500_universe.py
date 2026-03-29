"""Tests for S&P 500 universe provider."""

import json
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.data.sp500_universe import (
    get_sp500_tickers,
    get_cache_status,
    auto_refresh,
    _fetch_sp500_from_wikipedia,
    _read_cache,
    _write_cache,
    _CACHE_TTL_SECONDS,
)

# Minimal HTML mimicking Wikipedia's S&P 500 table
_FAKE_HTML = """
<html><body>
<table id="constituents">
<tr><th>Symbol</th><th>Security</th></tr>
<tr><td>AAPL</td><td>Apple Inc.</td></tr>
<tr><td>MSFT</td><td>Microsoft Corp.</td></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td></tr>
</table>
</body></html>
"""


@pytest.fixture
def tmp_cache(tmp_path):
    """Provide a temporary cache directory."""
    return tmp_path / "cache"


class TestFetchFromWikipedia:
    """Tests for live-fetch logic (mocked HTTP)."""

    @patch("src.data.sp500_universe.requests.get")
    def test_parses_tickers(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = _FAKE_HTML
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        tickers = _fetch_sp500_from_wikipedia()

        assert "AAPL" in tickers
        assert "MSFT" in tickers
        # BRK.B should become BRK-B
        assert "BRK-B" in tickers
        assert tickers == sorted(tickers)

    @patch("src.data.sp500_universe.requests.get")
    def test_network_error_raises(self, mock_get):
        import requests as req
        mock_get.side_effect = req.ConnectionError("no network")

        with pytest.raises(RuntimeError, match="Failed to fetch"):
            _fetch_sp500_from_wikipedia()


class TestCacheReadWrite:
    """Tests for cache persistence."""

    def test_write_and_read(self, tmp_cache):
        tickers = ["AAPL", "GOOG", "MSFT"]
        cache_path = tmp_cache / "sp500_tickers.json"
        _write_cache(cache_path, tickers)

        data = _read_cache(cache_path)
        assert data is not None
        assert data["tickers"] == tickers
        assert data["count"] == 3
        assert "fetched_at" in data

    def test_read_missing_file(self, tmp_cache):
        assert _read_cache(tmp_cache / "nonexistent.json") is None

    def test_read_corrupt_file(self, tmp_cache):
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("not json{{{")
        assert _read_cache(cache_path) is None


class TestGetSp500Tickers:
    """Integration tests for get_sp500_tickers with caching."""

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_uses_fresh_cache(self, mock_fetch, tmp_cache):
        # Pre-populate cache
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "fetched_at": time.time(),
            "count": 2,
            "tickers": ["AAPL", "GOOG"],
        }))

        result = get_sp500_tickers(cache_dir=tmp_cache)
        assert result == ["AAPL", "GOOG"]
        mock_fetch.assert_not_called()

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_refreshes_stale_cache(self, mock_fetch, tmp_cache):
        mock_fetch.return_value = ["AAPL", "MSFT", "TSLA"]

        # Pre-populate with old cache
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "fetched_at": time.time() - 999999,
            "count": 1,
            "tickers": ["OLD"],
        }))

        result = get_sp500_tickers(cache_dir=tmp_cache)
        assert result == ["AAPL", "MSFT", "TSLA"]
        mock_fetch.assert_called_once()

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_force_refresh(self, mock_fetch, tmp_cache):
        mock_fetch.return_value = ["NVDA"]

        # Fresh cache exists
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "fetched_at": time.time(),
            "count": 1,
            "tickers": ["OLD"],
        }))

        result = get_sp500_tickers(cache_dir=tmp_cache, force_refresh=True)
        assert result == ["NVDA"]
        mock_fetch.assert_called_once()

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_empty_cache_fetches(self, mock_fetch, tmp_cache):
        mock_fetch.return_value = ["AAPL", "GOOG"]

        result = get_sp500_tickers(cache_dir=tmp_cache)
        assert result == ["AAPL", "GOOG"]
        mock_fetch.assert_called_once()

        # Cache file should now exist
        cache_path = tmp_cache / "sp500_tickers.json"
        assert cache_path.exists()

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_fallback_to_expired_cache_on_fetch_failure(self, mock_fetch, tmp_cache):
        """When Wikipedia fetch fails, fall back to expired cache."""
        mock_fetch.side_effect = RuntimeError("Network error")

        # Pre-populate with expired cache
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "fetched_at": time.time() - _CACHE_TTL_SECONDS - 3600,
            "count": 2,
            "tickers": ["AAPL", "MSFT"],
        }))

        result = get_sp500_tickers(cache_dir=tmp_cache)
        assert result == ["AAPL", "MSFT"]

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_raises_when_no_cache_and_fetch_fails(self, mock_fetch, tmp_cache):
        """Raises RuntimeError when no cache exists and fetch fails."""
        mock_fetch.side_effect = RuntimeError("Network error")

        with pytest.raises(RuntimeError, match="Cannot retrieve S&P 500"):
            get_sp500_tickers(cache_dir=tmp_cache)


class TestCacheStatus:
    """Tests for get_cache_status()."""

    def test_no_cache_file(self, tmp_cache):
        status = get_cache_status(cache_dir=tmp_cache)
        assert status.exists is False
        assert status.is_stale is True
        assert status.ticker_count == 0
        assert status.fetched_at is None
        assert status.age_hours is None
        assert status.age_days is None

    def test_fresh_cache(self, tmp_cache):
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "fetched_at": time.time(),
            "count": 3,
            "tickers": ["AAPL", "GOOG", "MSFT"],
        }))

        status = get_cache_status(cache_dir=tmp_cache)
        assert status.exists is True
        assert status.is_stale is False
        assert status.ticker_count == 3
        assert status.age_hours is not None
        assert status.age_hours < 1.0

    def test_stale_cache(self, tmp_cache):
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "fetched_at": time.time() - _CACHE_TTL_SECONDS - 3600,
            "count": 1,
            "tickers": ["AAPL"],
        }))

        status = get_cache_status(cache_dir=tmp_cache)
        assert status.exists is True
        assert status.is_stale is True
        assert status.ticker_count == 1
        assert status.age_days is not None
        assert status.age_days > 7.0

    def test_custom_ttl(self, tmp_cache):
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Cache is 2 hours old
        cache_path.write_text(json.dumps({
            "fetched_at": time.time() - 7200,
            "count": 1,
            "tickers": ["AAPL"],
        }))

        # With 1-hour TTL, it should be stale
        status = get_cache_status(cache_dir=tmp_cache, max_age_seconds=3600)
        assert status.is_stale is True

        # With 24-hour TTL, it should be fresh
        status = get_cache_status(cache_dir=tmp_cache, max_age_seconds=86400)
        assert status.is_stale is False


class TestAutoRefresh:
    """Tests for auto_refresh()."""

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_skips_when_fresh(self, mock_fetch, tmp_cache):
        """No fetch when cache is fresh."""
        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "fetched_at": time.time(),
            "count": 2,
            "tickers": ["AAPL", "GOOG"],
        }))

        result = auto_refresh(cache_dir=tmp_cache)
        assert result is False
        mock_fetch.assert_not_called()

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_refreshes_when_stale(self, mock_fetch, tmp_cache):
        """Fetches when cache is stale."""
        mock_fetch.return_value = ["AAPL", "GOOG", "MSFT"]

        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "fetched_at": time.time() - _CACHE_TTL_SECONDS - 3600,
            "count": 1,
            "tickers": ["OLD"],
        }))

        result = auto_refresh(cache_dir=tmp_cache)
        assert result is True
        mock_fetch.assert_called_once()

        # Verify cache was updated
        data = json.loads(cache_path.read_text())
        assert data["tickers"] == ["AAPL", "GOOG", "MSFT"]

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_refreshes_when_no_cache(self, mock_fetch, tmp_cache):
        """Fetches when no cache exists at all."""
        mock_fetch.return_value = ["AAPL"]

        result = auto_refresh(cache_dir=tmp_cache)
        assert result is True
        mock_fetch.assert_called_once()

    @patch("src.data.sp500_universe._fetch_sp500_from_wikipedia")
    def test_preserves_cache_on_failure(self, mock_fetch, tmp_cache):
        """On fetch failure, existing cache is preserved and returns False."""
        mock_fetch.side_effect = RuntimeError("Network error")

        cache_path = tmp_cache / "sp500_tickers.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        old_data = json.dumps({
            "fetched_at": time.time() - _CACHE_TTL_SECONDS - 3600,
            "count": 2,
            "tickers": ["AAPL", "MSFT"],
        })
        cache_path.write_text(old_data)

        result = auto_refresh(cache_dir=tmp_cache)
        assert result is False
        # Cache should be untouched
        assert json.loads(cache_path.read_text())["tickers"] == ["AAPL", "MSFT"]
