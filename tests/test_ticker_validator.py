"""Tests for ticker validation and filtering against Alpaca tradable assets."""

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.data.ticker_validator import (
    ValidationResult,
    _load_tradable_cache,
    _save_tradable_cache,
    fetch_alpaca_tradable_assets,
    validate_tickers,
    get_tradable_sp500,
)


# --- Fixtures ---


def _make_asset_dict(
    symbol: str,
    tradable: bool = True,
    fractionable: bool = True,
    status: str = "active",
    exchange: str = "NASDAQ",
    name: str = "",
) -> dict:
    return {
        "symbol": symbol,
        "name": name or f"{symbol} Inc.",
        "tradable": tradable,
        "fractionable": fractionable,
        "status": status,
        "exchange": exchange,
    }


@pytest.fixture
def sample_alpaca_assets():
    """A realistic set of Alpaca assets for testing."""
    return {
        "AAPL": _make_asset_dict("AAPL", exchange="NASDAQ"),
        "MSFT": _make_asset_dict("MSFT", exchange="NASDAQ"),
        "GOOGL": _make_asset_dict("GOOGL", exchange="NASDAQ"),
        "JPM": _make_asset_dict("JPM", exchange="NYSE"),
        "XYZ_HALT": _make_asset_dict("XYZ_HALT", tradable=False),
        "NOFRAC": _make_asset_dict("NOFRAC", fractionable=False),
        "OTC_CO": _make_asset_dict("OTC_CO", exchange="OTC"),
    }


# --- ValidationResult tests ---


class TestValidationResult:
    def test_removal_summary(self):
        result = ValidationResult(
            valid_tickers=["AAPL"],
            removed_tickers={
                "XYZ": "not_found_in_alpaca",
                "ABC": "not_found_in_alpaca",
                "DEF": "not_tradable",
            },
            total_input=4,
            total_valid=1,
            total_removed=3,
        )
        summary = result.removal_summary
        assert summary["not_found_in_alpaca"] == 2
        assert summary["not_tradable"] == 1

    def test_to_dict(self):
        result = ValidationResult(
            valid_tickers=["AAPL", "MSFT"],
            removed_tickers={"XYZ": "not_found_in_alpaca"},
            total_input=3,
            total_valid=2,
            total_removed=1,
        )
        d = result.to_dict()
        assert d["total_valid"] == 2
        assert d["total_removed"] == 1
        assert "removal_summary" in d
        assert "validation_timestamp" in d


# --- validate_tickers tests ---


class TestValidateTickers:
    def test_all_valid(self, sample_alpaca_assets):
        result = validate_tickers(
            tickers=["AAPL", "MSFT", "GOOGL"],
            alpaca_assets=sample_alpaca_assets,
        )
        assert result.total_valid == 3
        assert result.total_removed == 0
        assert set(result.valid_tickers) == {"AAPL", "MSFT", "GOOGL"}

    def test_removes_unknown_tickers(self, sample_alpaca_assets):
        result = validate_tickers(
            tickers=["AAPL", "DOESNOTEXIST", "FAKECO"],
            alpaca_assets=sample_alpaca_assets,
        )
        assert result.total_valid == 1
        assert result.total_removed == 2
        assert "DOESNOTEXIST" in result.removed_tickers
        assert result.removed_tickers["DOESNOTEXIST"] == "not_found_in_alpaca"
        assert result.removed_tickers["FAKECO"] == "not_found_in_alpaca"

    def test_removes_non_tradable(self, sample_alpaca_assets):
        result = validate_tickers(
            tickers=["AAPL", "XYZ_HALT"],
            alpaca_assets=sample_alpaca_assets,
        )
        assert "XYZ_HALT" in result.removed_tickers
        assert result.removed_tickers["XYZ_HALT"] == "not_tradable"
        assert "AAPL" in result.valid_tickers

    def test_removes_non_fractionable_when_required(self, sample_alpaca_assets):
        result = validate_tickers(
            tickers=["AAPL", "NOFRAC"],
            alpaca_assets=sample_alpaca_assets,
            require_fractionable=True,
        )
        assert "NOFRAC" in result.removed_tickers
        assert result.removed_tickers["NOFRAC"] == "not_fractionable"

    def test_keeps_non_fractionable_when_not_required(self, sample_alpaca_assets):
        result = validate_tickers(
            tickers=["AAPL", "NOFRAC"],
            alpaca_assets=sample_alpaca_assets,
            require_fractionable=False,
        )
        assert "NOFRAC" in result.valid_tickers
        assert result.total_valid == 2

    def test_exchange_filter(self, sample_alpaca_assets):
        result = validate_tickers(
            tickers=["AAPL", "JPM", "OTC_CO"],
            alpaca_assets=sample_alpaca_assets,
            allowed_exchanges={"NASDAQ", "NYSE"},
            require_fractionable=True,
        )
        assert set(result.valid_tickers) == {"AAPL", "JPM"}
        assert "OTC_CO" in result.removed_tickers
        assert "exchange_excluded" in result.removed_tickers["OTC_CO"]

    def test_empty_input(self, sample_alpaca_assets):
        result = validate_tickers(
            tickers=[],
            alpaca_assets=sample_alpaca_assets,
        )
        assert result.total_valid == 0
        assert result.total_removed == 0
        assert result.valid_tickers == []

    def test_case_normalization(self, sample_alpaca_assets):
        result = validate_tickers(
            tickers=["aapl", "  MSFT  "],
            alpaca_assets=sample_alpaca_assets,
        )
        assert result.total_valid == 2
        assert "AAPL" in result.valid_tickers
        assert "MSFT" in result.valid_tickers

    def test_multiple_removal_reasons(self, sample_alpaca_assets):
        """Test that different tickers get removed for different reasons."""
        result = validate_tickers(
            tickers=["AAPL", "DOESNOTEXIST", "XYZ_HALT", "NOFRAC"],
            alpaca_assets=sample_alpaca_assets,
        )
        assert result.total_valid == 1
        assert result.total_removed == 3
        summary = result.removal_summary
        assert summary["not_found_in_alpaca"] == 1
        assert summary["not_tradable"] == 1
        assert summary["not_fractionable"] == 1

    def test_preserves_order(self, sample_alpaca_assets):
        """Valid tickers maintain their input order."""
        result = validate_tickers(
            tickers=["GOOGL", "AAPL", "MSFT"],
            alpaca_assets=sample_alpaca_assets,
        )
        assert result.valid_tickers == ["GOOGL", "AAPL", "MSFT"]


# --- Cache tests ---


class TestTradableCache:
    def test_save_and_load(self, tmp_path):
        assets = {
            "AAPL": _make_asset_dict("AAPL"),
            "MSFT": _make_asset_dict("MSFT"),
        }
        cache_file = tmp_path / "test_cache.json"

        with patch("src.data.ticker_validator._TRADABLE_CACHE_FILE", cache_file):
            with patch("src.data.ticker_validator._CACHE_DIR", tmp_path):
                _save_tradable_cache(assets)
                loaded = _load_tradable_cache()

        assert loaded is not None
        assert "AAPL" in loaded
        assert "MSFT" in loaded

    def test_expired_cache_returns_none(self, tmp_path):
        cache_file = tmp_path / "test_cache.json"
        data = {
            "timestamp": time.time() - 100000,  # well past TTL
            "count": 1,
            "assets": {"AAPL": _make_asset_dict("AAPL")},
        }
        cache_file.write_text(json.dumps(data))

        with patch("src.data.ticker_validator._TRADABLE_CACHE_FILE", cache_file):
            result = _load_tradable_cache()

        assert result is None

    def test_missing_cache_returns_none(self, tmp_path):
        cache_file = tmp_path / "nonexistent.json"
        with patch("src.data.ticker_validator._TRADABLE_CACHE_FILE", cache_file):
            result = _load_tradable_cache()
        assert result is None

    def test_corrupt_cache_returns_none(self, tmp_path):
        cache_file = tmp_path / "corrupt.json"
        cache_file.write_text("not valid json{{{")

        with patch("src.data.ticker_validator._TRADABLE_CACHE_FILE", cache_file):
            result = _load_tradable_cache()

        assert result is None


# --- fetch_alpaca_tradable_assets tests ---


class TestFetchAlpacaTradableAssets:
    def test_fetches_from_api_and_caches(self, tmp_path):
        """Test that assets are fetched from Alpaca API and cached."""
        mock_asset = MagicMock()
        mock_asset.symbol = "AAPL"
        mock_asset.name = "Apple Inc."
        mock_asset.tradable = True
        mock_asset.fractionable = True
        mock_asset.status = "active"
        mock_asset.exchange = MagicMock()
        mock_asset.exchange.value = "NASDAQ"

        mock_client = MagicMock()

        cache_file = tmp_path / "cache.json"

        with patch("src.data.ticker_validator._get_alpaca_trading_client", return_value=mock_client):
            with patch("src.data.ticker_validator._fetch_all_assets", return_value=[mock_asset]):
                with patch("src.data.ticker_validator._TRADABLE_CACHE_FILE", cache_file):
                    with patch("src.data.ticker_validator._CACHE_DIR", tmp_path):
                        result = fetch_alpaca_tradable_assets(
                            api_key="test", api_secret="test", use_cache=True
                        )

        assert "AAPL" in result
        assert result["AAPL"]["tradable"] is True
        assert result["AAPL"]["fractionable"] is True
        assert cache_file.exists()  # cached after fetch

    def test_uses_cache_when_available(self, tmp_path):
        cache_file = tmp_path / "cache.json"
        data = {
            "timestamp": time.time(),
            "count": 1,
            "assets": {"MSFT": _make_asset_dict("MSFT")},
        }
        cache_file.write_text(json.dumps(data))

        with patch("src.data.ticker_validator._TRADABLE_CACHE_FILE", cache_file):
            # Should not call API since cache is fresh
            result = fetch_alpaca_tradable_assets(
                api_key="test", api_secret="test", use_cache=True
            )

        assert "MSFT" in result


# --- get_tradable_sp500 integration test ---


class TestGetTradableSP500:
    @patch("src.data.ticker_validator.fetch_alpaca_tradable_assets")
    @patch("src.data.ticker_validator._get_sp500_tickers")
    def test_full_pipeline(self, mock_sp500, mock_alpaca_assets):
        mock_sp500.return_value = ["AAPL", "MSFT", "DELISTED", "HALTED"]
        mock_alpaca_assets.return_value = {
            "AAPL": _make_asset_dict("AAPL"),
            "MSFT": _make_asset_dict("MSFT"),
            "HALTED": _make_asset_dict("HALTED", tradable=False),
        }

        result = get_tradable_sp500(
            api_key="test",
            api_secret="test",
        )

        assert result.total_valid == 2
        assert set(result.valid_tickers) == {"AAPL", "MSFT"}
        assert "DELISTED" in result.removed_tickers
        assert result.removed_tickers["DELISTED"] == "not_found_in_alpaca"
        assert "HALTED" in result.removed_tickers
        assert result.removed_tickers["HALTED"] == "not_tradable"

    @patch("src.data.ticker_validator.fetch_alpaca_tradable_assets")
    @patch("src.data.ticker_validator._get_sp500_tickers")
    def test_fractionable_filter_in_pipeline(self, mock_sp500, mock_alpaca_assets):
        mock_sp500.return_value = ["AAPL", "NOFRAC"]
        mock_alpaca_assets.return_value = {
            "AAPL": _make_asset_dict("AAPL"),
            "NOFRAC": _make_asset_dict("NOFRAC", fractionable=False),
        }

        result = get_tradable_sp500(require_fractionable=True)

        assert result.total_valid == 1
        assert result.valid_tickers == ["AAPL"]
        assert result.removed_tickers["NOFRAC"] == "not_fractionable"
