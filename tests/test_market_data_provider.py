"""Tests for the unified MarketDataProvider with Alpaca-first, yfinance-fallback."""

from datetime import datetime
from unittest.mock import MagicMock, patch, PropertyMock

import pandas as pd
import pytest

from src.data.market_data_provider import (
    MarketDataProvider,
    MarketDataError,
    DataSource,
    FallbackResult,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_alpaca():
    """Create a mock AlpacaMarketDataClient."""
    client = MagicMock()
    client.get_historical_bars = MagicMock()
    client.get_daily_close_prices = MagicMock()
    client.get_snapshots = MagicMock()
    client.get_latest_quotes = MagicMock()
    client.get_latest_bars = MagicMock()
    return client


@pytest.fixture
def mock_yfinance():
    """Create a mock YFinanceMarketDataClient."""
    client = MagicMock()
    client.get_historical_bars = MagicMock()
    client.get_daily_close_prices = MagicMock()
    client.get_snapshots = MagicMock()
    client.get_latest_quotes = MagicMock()
    client.get_latest_bars = MagicMock()
    return client


@pytest.fixture
def provider(mock_alpaca, mock_yfinance):
    """Create a MarketDataProvider with both mocked clients."""
    return MarketDataProvider(
        alpaca_client=mock_alpaca,
        yfinance_client=mock_yfinance,
    )


@pytest.fixture
def yf_only_provider(mock_yfinance):
    """Create a MarketDataProvider with yfinance only (no Alpaca)."""
    return MarketDataProvider(
        alpaca_client=None,
        yfinance_client=mock_yfinance,
    )


@pytest.fixture
def sample_prices_df():
    """Sample close price DataFrame."""
    dates = pd.date_range("2025-01-02", periods=3, freq="B")
    return pd.DataFrame(
        {"AAPL": [153.0, 155.0, 157.0], "MSFT": [308.0, 310.0, 312.0]},
        index=dates,
    )


@pytest.fixture
def sample_snapshots():
    """Sample snapshots dict."""
    return {
        "AAPL": {
            "latest_trade": {"price": 150.0, "size": 100, "timestamp": "2025-01-02T10:00:00Z"},
            "latest_quote": {"ask_price": 150.5, "bid_price": 149.5, "ask_size": 200, "bid_size": 300},
            "daily_bar": {"open": 148.0, "high": 151.0, "low": 147.0, "close": 150.0, "volume": 5000, "timestamp": "2025-01-02T16:00:00Z"},
            "prev_daily_bar": {"open": 146.0, "high": 149.0, "low": 145.0, "close": 148.0, "volume": 4000, "timestamp": "2025-01-01T16:00:00Z"},
            "minute_bar": {"open": 149.5, "high": 150.5, "low": 149.0, "close": 150.0, "volume": 500, "timestamp": "2025-01-02T10:00:00Z"},
        }
    }


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------

class TestInit:
    def test_creates_with_both_clients(self, mock_alpaca, mock_yfinance):
        p = MarketDataProvider(alpaca_client=mock_alpaca, yfinance_client=mock_yfinance)
        assert p.alpaca_client is mock_alpaca
        assert p.yfinance_client is mock_yfinance
        assert p.fallback_enabled is True

    def test_creates_yfinance_only(self, mock_yfinance):
        p = MarketDataProvider(alpaca_client=None, yfinance_client=mock_yfinance)
        assert p.alpaca_client is None
        assert p.yfinance_client is mock_yfinance

    def test_creates_default_yfinance_client_if_none(self, mock_alpaca):
        with patch("src.data.yfinance_market_data.YFinanceMarketDataClient") as mock_cls:
            mock_instance = MagicMock()
            mock_cls.return_value = mock_instance
            p = MarketDataProvider(alpaca_client=mock_alpaca, yfinance_client=None)
            assert p.yfinance_client is mock_instance

    def test_initializes_stats(self, provider):
        stats = provider.stats
        assert stats["alpaca_success"] == 0
        assert stats["alpaca_failure"] == 0
        assert stats["yfinance_success"] == 0
        assert stats["yfinance_failure"] == 0
        assert stats["total_requests"] == 0

    def test_fallback_can_be_disabled(self, mock_alpaca, mock_yfinance):
        p = MarketDataProvider(
            alpaca_client=mock_alpaca,
            yfinance_client=mock_yfinance,
            fallback_enabled=False,
        )
        assert p.fallback_enabled is False


class TestFromConfig:
    @patch("src.data.alpaca_market_data.AlpacaMarketDataClient.from_config")
    @patch("src.data.yfinance_market_data.YFinanceMarketDataClient.from_config")
    def test_from_config_with_alpaca(self, mock_yf_from_config, mock_alpaca_from_config):
        from src.config.trading_mode import TradingConfig, TradingMode

        config = TradingConfig(
            trading_mode=TradingMode.PAPER,
            alpaca_api_key="test-key",
            alpaca_secret_key="test-secret",
        )

        mock_alpaca_from_config.return_value = MagicMock()
        mock_yf_from_config.return_value = MagicMock()

        p = MarketDataProvider.from_config(config)

        assert p.alpaca_client is not None
        assert p.yfinance_client is not None
        mock_alpaca_from_config.assert_called_once_with(config)
        mock_yf_from_config.assert_called_once_with(config)

    def test_from_config_alpaca_unavailable(self):
        """When Alpaca can't initialize (empty creds), provider works with yfinance only."""
        from src.config.trading_mode import TradingConfig, TradingMode

        config = TradingConfig(
            trading_mode=TradingMode.PAPER,
            alpaca_api_key="",
            alpaca_secret_key="",
        )

        p = MarketDataProvider.from_config(config)

        assert p.alpaca_client is None
        assert p.yfinance_client is not None

    def test_from_config_no_config(self):
        """When config loading fails, provider works with yfinance only."""
        with patch("src.config.trading_mode.get_trading_config", side_effect=Exception("no config")):
            p = MarketDataProvider.from_config(None)
            assert p.alpaca_client is None
            assert p.yfinance_client is not None


# ---------------------------------------------------------------------------
# Fallback logic tests
# ---------------------------------------------------------------------------

class TestFallbackLogic:
    def test_alpaca_success_no_fallback(self, provider, mock_alpaca, mock_yfinance, sample_prices_df):
        """When Alpaca succeeds, yfinance is not called."""
        mock_alpaca.get_historical_bars.return_value = sample_prices_df

        result = provider.get_historical_bars(
            ["AAPL", "MSFT"], start="2025-01-01", end="2025-01-06"
        )

        assert not result.empty
        mock_alpaca.get_historical_bars.assert_called_once()
        mock_yfinance.get_historical_bars.assert_not_called()
        assert provider.stats["alpaca_success"] == 1
        assert provider.stats["yfinance_success"] == 0

    def test_alpaca_failure_falls_back_to_yfinance(
        self, provider, mock_alpaca, mock_yfinance, sample_prices_df
    ):
        """When Alpaca fails, automatically retries with yfinance."""
        mock_alpaca.get_historical_bars.side_effect = RuntimeError("API error")
        mock_yfinance.get_historical_bars.return_value = sample_prices_df

        result = provider.get_historical_bars(
            ["AAPL", "MSFT"], start="2025-01-01", end="2025-01-06"
        )

        assert not result.empty
        assert "AAPL" in result.columns
        assert "MSFT" in result.columns
        mock_alpaca.get_historical_bars.assert_called_once()
        mock_yfinance.get_historical_bars.assert_called_once()
        assert provider.stats["alpaca_failure"] == 1
        assert provider.stats["yfinance_success"] == 1

    def test_alpaca_empty_result_falls_back(
        self, provider, mock_alpaca, mock_yfinance, sample_prices_df
    ):
        """When Alpaca returns empty DataFrame, falls back to yfinance."""
        mock_alpaca.get_historical_bars.return_value = pd.DataFrame()
        mock_yfinance.get_historical_bars.return_value = sample_prices_df

        result = provider.get_historical_bars(
            ["AAPL", "MSFT"], start="2025-01-01", end="2025-01-06"
        )

        assert not result.empty
        mock_yfinance.get_historical_bars.assert_called_once()

    def test_both_sources_fail_raises(self, provider, mock_alpaca, mock_yfinance):
        """When both sources fail, raises MarketDataError."""
        mock_alpaca.get_historical_bars.side_effect = RuntimeError("Alpaca down")
        mock_yfinance.get_historical_bars.side_effect = RuntimeError("yfinance down")

        with pytest.raises(MarketDataError, match="all sources"):
            provider.get_historical_bars(
                ["AAPL"], start="2025-01-01", end="2025-01-06"
            )

        assert provider.stats["alpaca_failure"] == 1
        assert provider.stats["yfinance_failure"] == 1

    def test_both_sources_empty_returns_empty(self, provider, mock_alpaca, mock_yfinance):
        """When both sources return empty, returns empty DataFrame."""
        mock_alpaca.get_historical_bars.return_value = pd.DataFrame()
        mock_yfinance.get_historical_bars.return_value = pd.DataFrame()

        result = provider.get_historical_bars(
            ["AAPL"], start="2025-01-01", end="2025-01-06"
        )

        assert result.empty

    def test_no_alpaca_goes_directly_to_yfinance(
        self, yf_only_provider, mock_yfinance, sample_prices_df
    ):
        """When no Alpaca client configured, goes directly to yfinance."""
        mock_yfinance.get_historical_bars.return_value = sample_prices_df

        result = yf_only_provider.get_historical_bars(
            ["AAPL", "MSFT"], start="2025-01-01", end="2025-01-06"
        )

        assert not result.empty
        assert yf_only_provider.stats["yfinance_success"] == 1

    def test_fallback_disabled_raises_on_alpaca_failure(
        self, mock_alpaca, mock_yfinance
    ):
        """When fallback is disabled, Alpaca failure raises immediately."""
        p = MarketDataProvider(
            alpaca_client=mock_alpaca,
            yfinance_client=mock_yfinance,
            fallback_enabled=False,
        )
        mock_alpaca.get_historical_bars.side_effect = RuntimeError("Alpaca down")

        with pytest.raises(MarketDataError, match="Alpaca"):
            p.get_historical_bars(
                ["AAPL"], start="2025-01-01", end="2025-01-06"
            )

        mock_yfinance.get_historical_bars.assert_not_called()


# ---------------------------------------------------------------------------
# Data normalization tests
# ---------------------------------------------------------------------------

class TestNormalization:
    def test_normalizes_timezone_aware_index(self, provider, mock_alpaca):
        """Timezone-aware index should be converted to naive."""
        dates = pd.date_range("2025-01-02", periods=3, freq="B", tz="US/Eastern")
        df = pd.DataFrame({"AAPL": [153.0, 155.0, 157.0]}, index=dates)
        mock_alpaca.get_historical_bars.return_value = df

        result = provider.get_historical_bars(
            ["AAPL"], start="2025-01-01", end="2025-01-06"
        )

        assert result.index.tz is None
        assert result.index.name == "Date"

    def test_normalizes_index_name(self, provider, mock_alpaca):
        """Index should always be named 'Date'."""
        dates = pd.date_range("2025-01-02", periods=3, freq="B")
        df = pd.DataFrame({"AAPL": [153.0, 155.0, 157.0]}, index=dates)
        df.index.name = "timestamp"
        mock_alpaca.get_historical_bars.return_value = df

        result = provider.get_historical_bars(
            ["AAPL"], start="2025-01-01", end="2025-01-06"
        )

        assert result.index.name == "Date"

    def test_normalizes_sorts_by_date(self, provider, mock_alpaca):
        """Output should be sorted by date ascending."""
        dates = pd.to_datetime(["2025-01-06", "2025-01-02", "2025-01-03"])
        df = pd.DataFrame({"AAPL": [157.0, 153.0, 155.0]}, index=dates)
        mock_alpaca.get_historical_bars.return_value = df

        result = provider.get_historical_bars(
            ["AAPL"], start="2025-01-01", end="2025-01-07"
        )

        assert list(result.index) == sorted(result.index)

    def test_normalizes_removes_duplicate_columns(self, provider, mock_alpaca):
        """Duplicate columns should be removed."""
        dates = pd.date_range("2025-01-02", periods=2, freq="B")
        df = pd.DataFrame(
            [[153.0, 153.0], [155.0, 155.0]],
            index=dates,
            columns=["AAPL", "AAPL"],
        )
        mock_alpaca.get_historical_bars.return_value = df

        result = provider.get_historical_bars(
            ["AAPL"], start="2025-01-01", end="2025-01-06"
        )

        assert list(result.columns).count("AAPL") == 1

    def test_normalizes_to_float64(self, provider, mock_alpaca):
        """Price columns should be float64."""
        dates = pd.date_range("2025-01-02", periods=2, freq="B")
        df = pd.DataFrame({"AAPL": [153, 155]}, index=dates)  # int type
        mock_alpaca.get_historical_bars.return_value = df

        result = provider.get_historical_bars(
            ["AAPL"], start="2025-01-01", end="2025-01-06"
        )

        assert result["AAPL"].dtype == "float64"

    def test_normalizes_empty_dataframe_passthrough(self):
        """Empty DataFrame should pass through normalization without errors."""
        result = MarketDataProvider._normalize_dataframe(pd.DataFrame())
        assert result.empty


# ---------------------------------------------------------------------------
# Empty symbols tests
# ---------------------------------------------------------------------------

class TestEmptySymbols:
    def test_historical_bars_empty(self, provider):
        result = provider.get_historical_bars([], start="2025-01-01", end="2025-01-06")
        assert result.empty

    def test_daily_close_prices_empty(self, provider):
        result = provider.get_daily_close_prices([], start="2025-01-01", end="2025-01-06")
        assert result.empty

    def test_snapshots_empty(self, provider):
        result = provider.get_snapshots([])
        assert result == {}

    def test_latest_quotes_empty(self, provider):
        result = provider.get_latest_quotes([])
        assert result == {}

    def test_latest_bars_empty(self, provider):
        result = provider.get_latest_bars([])
        assert result == {}


# ---------------------------------------------------------------------------
# All public method fallback tests (snapshots, quotes, bars)
# ---------------------------------------------------------------------------

class TestSnapshotsFallback:
    def test_alpaca_success(self, provider, mock_alpaca, mock_yfinance, sample_snapshots):
        mock_alpaca.get_snapshots.return_value = sample_snapshots
        result = provider.get_snapshots(["AAPL"])
        assert "AAPL" in result
        mock_yfinance.get_snapshots.assert_not_called()

    def test_fallback_on_alpaca_failure(self, provider, mock_alpaca, mock_yfinance, sample_snapshots):
        mock_alpaca.get_snapshots.side_effect = RuntimeError("API error")
        mock_yfinance.get_snapshots.return_value = sample_snapshots
        result = provider.get_snapshots(["AAPL"])
        assert "AAPL" in result

    def test_alpaca_empty_falls_back(self, provider, mock_alpaca, mock_yfinance, sample_snapshots):
        mock_alpaca.get_snapshots.return_value = {}
        mock_yfinance.get_snapshots.return_value = sample_snapshots
        result = provider.get_snapshots(["AAPL"])
        assert "AAPL" in result


class TestLatestQuotesFallback:
    def test_alpaca_success(self, provider, mock_alpaca, mock_yfinance):
        quotes = {"AAPL": {"ask_price": 150.0, "bid_price": 149.5}}
        mock_alpaca.get_latest_quotes.return_value = quotes
        result = provider.get_latest_quotes(["AAPL"])
        assert result["AAPL"]["ask_price"] == 150.0
        mock_yfinance.get_latest_quotes.assert_not_called()

    def test_fallback_on_failure(self, provider, mock_alpaca, mock_yfinance):
        mock_alpaca.get_latest_quotes.side_effect = RuntimeError("fail")
        quotes = {"AAPL": {"ask_price": 150.0, "bid_price": 149.5}}
        mock_yfinance.get_latest_quotes.return_value = quotes
        result = provider.get_latest_quotes(["AAPL"])
        assert result["AAPL"]["ask_price"] == 150.0


class TestLatestBarsFallback:
    def test_alpaca_success(self, provider, mock_alpaca, mock_yfinance):
        bars = {"AAPL": {"open": 148.0, "close": 150.0, "volume": 5000}}
        mock_alpaca.get_latest_bars.return_value = bars
        result = provider.get_latest_bars(["AAPL"])
        assert result["AAPL"]["close"] == 150.0
        mock_yfinance.get_latest_bars.assert_not_called()

    def test_fallback_on_failure(self, provider, mock_alpaca, mock_yfinance):
        mock_alpaca.get_latest_bars.side_effect = RuntimeError("fail")
        bars = {"AAPL": {"open": 148.0, "close": 150.0, "volume": 5000}}
        mock_yfinance.get_latest_bars.return_value = bars
        result = provider.get_latest_bars(["AAPL"])
        assert result["AAPL"]["close"] == 150.0


class TestDailyClosePricesFallback:
    def test_alpaca_success(self, provider, mock_alpaca, mock_yfinance, sample_prices_df):
        mock_alpaca.get_daily_close_prices.return_value = sample_prices_df
        result = provider.get_daily_close_prices(
            ["AAPL", "MSFT"], start="2025-01-01", end="2025-01-06"
        )
        assert not result.empty
        mock_yfinance.get_daily_close_prices.assert_not_called()

    def test_fallback_on_failure(self, provider, mock_alpaca, mock_yfinance, sample_prices_df):
        mock_alpaca.get_daily_close_prices.side_effect = RuntimeError("fail")
        mock_yfinance.get_daily_close_prices.return_value = sample_prices_df
        result = provider.get_daily_close_prices(
            ["AAPL", "MSFT"], start="2025-01-01", end="2025-01-06"
        )
        assert not result.empty
        assert provider.stats["alpaca_failure"] == 1
        assert provider.stats["yfinance_success"] == 1


# ---------------------------------------------------------------------------
# Extended API tests
# ---------------------------------------------------------------------------

class TestGetHistoricalBarsWithSource:
    def test_returns_fallback_result_alpaca(self, provider, mock_alpaca, sample_prices_df):
        mock_alpaca.get_historical_bars.return_value = sample_prices_df

        result = provider.get_historical_bars_with_source(
            ["AAPL", "MSFT"], start="2025-01-01", end="2025-01-06"
        )

        assert isinstance(result, FallbackResult)
        assert result.source == DataSource.ALPACA
        assert not result.data.empty
        assert result.alpaca_error is None
        assert result.elapsed_ms > 0

    def test_returns_fallback_result_yfinance(
        self, provider, mock_alpaca, mock_yfinance, sample_prices_df
    ):
        mock_alpaca.get_historical_bars.side_effect = RuntimeError("fail")
        mock_yfinance.get_historical_bars.return_value = sample_prices_df

        result = provider.get_historical_bars_with_source(
            ["AAPL", "MSFT"], start="2025-01-01", end="2025-01-06"
        )

        assert isinstance(result, FallbackResult)
        assert result.source == DataSource.YFINANCE
        assert not result.data.empty
        assert result.alpaca_error is not None

    def test_empty_symbols(self, provider):
        result = provider.get_historical_bars_with_source(
            [], start="2025-01-01", end="2025-01-06"
        )
        assert result.source == DataSource.NONE
        assert result.data.empty


# ---------------------------------------------------------------------------
# Stats tests
# ---------------------------------------------------------------------------

class TestStats:
    def test_get_stats(self, provider, mock_alpaca, mock_yfinance, sample_prices_df):
        mock_alpaca.get_historical_bars.return_value = sample_prices_df
        provider.get_historical_bars(["AAPL"], start="2025-01-01", end="2025-01-06")

        mock_alpaca.get_historical_bars.side_effect = RuntimeError("fail")
        mock_yfinance.get_historical_bars.return_value = sample_prices_df
        provider.get_historical_bars(["AAPL"], start="2025-01-01", end="2025-01-06")

        stats = provider.get_stats()
        assert stats["total_requests"] == 2
        assert stats["alpaca_success"] == 1
        assert stats["alpaca_failure"] == 1
        assert stats["yfinance_success"] == 1
        assert stats["alpaca_available"] is True
        assert stats["fallback_enabled"] is True
        assert stats["alpaca_success_rate"] == 0.5
        assert stats["yfinance_success_rate"] == 1.0

    def test_reset_stats(self, provider, mock_alpaca, sample_prices_df):
        mock_alpaca.get_historical_bars.return_value = sample_prices_df
        provider.get_historical_bars(["AAPL"], start="2025-01-01", end="2025-01-06")

        assert provider.stats["total_requests"] == 1

        provider.reset_stats()

        assert provider.stats["total_requests"] == 0
        assert provider.stats["alpaca_success"] == 0

    def test_stats_no_alpaca(self, yf_only_provider):
        stats = yf_only_provider.get_stats()
        assert stats["alpaca_available"] is False
        assert stats["alpaca_success_rate"] is None


# ---------------------------------------------------------------------------
# FallbackResult tests
# ---------------------------------------------------------------------------

class TestFallbackResult:
    def test_repr(self, sample_prices_df):
        r = FallbackResult(data=sample_prices_df, source=DataSource.ALPACA, elapsed_ms=42.5)
        repr_str = repr(r)
        assert "alpaca" in repr_str
        assert "DataFrame" in repr_str
        assert "42.5" in repr_str

    def test_attributes(self, sample_prices_df):
        error = RuntimeError("test error")
        r = FallbackResult(
            data=sample_prices_df,
            source=DataSource.YFINANCE,
            alpaca_error=error,
            elapsed_ms=100.0,
        )
        assert r.source == DataSource.YFINANCE
        assert r.alpaca_error is error
        assert r.elapsed_ms == 100.0


# ---------------------------------------------------------------------------
# Is-empty helpers
# ---------------------------------------------------------------------------

class TestIsEmptyResult:
    def test_none_is_empty(self):
        assert MarketDataProvider._is_empty_result(None) is True

    def test_empty_df_is_empty(self):
        assert MarketDataProvider._is_empty_result(pd.DataFrame()) is True

    def test_nonempty_df_is_not_empty(self, sample_prices_df):
        assert MarketDataProvider._is_empty_result(sample_prices_df) is False

    def test_empty_dict_is_empty(self):
        assert MarketDataProvider._is_empty_result({}) is True

    def test_nonempty_dict_is_not_empty(self):
        assert MarketDataProvider._is_empty_result({"AAPL": {}}) is False

    def test_string_is_not_empty(self):
        assert MarketDataProvider._is_empty_result("data") is False


# ---------------------------------------------------------------------------
# Interface compatibility tests
# ---------------------------------------------------------------------------

class TestInterfaceCompatibility:
    """Verify MarketDataProvider has all essential methods from the base clients."""

    def test_has_all_public_data_methods(self):
        from src.data.alpaca_market_data import AlpacaMarketDataClient

        required_methods = {
            "get_historical_bars",
            "get_daily_close_prices",
            "get_snapshots",
            "get_latest_quotes",
            "get_latest_bars",
        }
        provider_methods = {
            m for m in dir(MarketDataProvider)
            if not m.startswith("_") and callable(getattr(MarketDataProvider, m))
        }

        missing = required_methods - provider_methods
        assert not missing, f"MarketDataProvider is missing methods: {missing}"
