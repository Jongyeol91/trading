"""Tests for Alpaca Market Data API client wrapper."""

import sys
import types
from datetime import datetime
from unittest.mock import MagicMock, patch, PropertyMock

import pandas as pd
import pytest

from src.data.alpaca_market_data import (
    AlpacaMarketDataClient,
    AlpacaMarketDataError,
    BATCH_SIZE,
    MAX_RETRIES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_alpaca_modules():
    """Set up mock alpaca SDK modules for import resolution."""
    # Build fake module hierarchy
    alpaca_mod = types.ModuleType("alpaca")
    alpaca_data_mod = types.ModuleType("alpaca.data")
    alpaca_data_hist_mod = types.ModuleType("alpaca.data.historical")
    alpaca_data_requests_mod = types.ModuleType("alpaca.data.requests")
    alpaca_data_timeframe_mod = types.ModuleType("alpaca.data.timeframe")

    # Mock classes
    mock_client_cls = MagicMock()
    alpaca_data_hist_mod.StockHistoricalDataClient = mock_client_cls

    mock_bars_request = MagicMock()
    mock_snapshot_request = MagicMock()
    mock_latest_quote_request = MagicMock()
    mock_latest_bar_request = MagicMock()
    alpaca_data_requests_mod.StockBarsRequest = mock_bars_request
    alpaca_data_requests_mod.StockSnapshotRequest = mock_snapshot_request
    alpaca_data_requests_mod.StockLatestQuoteRequest = mock_latest_quote_request
    alpaca_data_requests_mod.StockLatestBarRequest = mock_latest_bar_request

    mock_timeframe = MagicMock()
    mock_timeframe.Day = "Day"
    mock_timeframe.Minute = "Minute"
    mock_timeframe.Hour = "Hour"
    mock_timeframe.Week = "Week"
    mock_timeframe.Month = "Month"
    alpaca_data_timeframe_mod.TimeFrame = mock_timeframe

    alpaca_mod.data = alpaca_data_mod
    alpaca_data_mod.historical = alpaca_data_hist_mod
    alpaca_data_mod.requests = alpaca_data_requests_mod
    alpaca_data_mod.timeframe = alpaca_data_timeframe_mod

    modules = {
        "alpaca": alpaca_mod,
        "alpaca.data": alpaca_data_mod,
        "alpaca.data.historical": alpaca_data_hist_mod,
        "alpaca.data.requests": alpaca_data_requests_mod,
        "alpaca.data.timeframe": alpaca_data_timeframe_mod,
    }

    with patch.dict(sys.modules, modules):
        yield {
            "client_cls": mock_client_cls,
            "bars_request": mock_bars_request,
            "snapshot_request": mock_snapshot_request,
            "latest_quote_request": mock_latest_quote_request,
            "latest_bar_request": mock_latest_bar_request,
            "timeframe": mock_timeframe,
        }


@pytest.fixture
def client(mock_alpaca_modules):
    """Create an AlpacaMarketDataClient with mocked SDK."""
    c = AlpacaMarketDataClient(
        api_key="test-key",
        api_secret="test-secret",
        max_retries=2,
        retry_delay_base=0.01,  # fast retries for tests
    )
    # Pre-set the SDK client mock
    mock_sdk = MagicMock()
    c._sdk_client = mock_sdk
    return c


@pytest.fixture
def sample_bars_df():
    """Create a sample bars DataFrame as Alpaca SDK would return."""
    index = pd.MultiIndex.from_tuples(
        [
            ("AAPL", pd.Timestamp("2025-01-02")),
            ("AAPL", pd.Timestamp("2025-01-03")),
            ("MSFT", pd.Timestamp("2025-01-02")),
            ("MSFT", pd.Timestamp("2025-01-03")),
        ],
        names=["symbol", "timestamp"],
    )
    return pd.DataFrame(
        {
            "open": [150.0, 152.0, 300.0, 305.0],
            "high": [155.0, 156.0, 310.0, 312.0],
            "low": [149.0, 151.0, 298.0, 303.0],
            "close": [153.0, 155.0, 308.0, 310.0],
            "volume": [1000, 1200, 2000, 2500],
        },
        index=index,
    )


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------

class TestInit:
    def test_requires_api_key(self):
        with pytest.raises(ValueError, match="API key"):
            AlpacaMarketDataClient(api_key="", api_secret="secret")

    def test_requires_api_secret(self):
        with pytest.raises(ValueError, match="API secret"):
            AlpacaMarketDataClient(api_key="key", api_secret="")

    def test_valid_credentials(self):
        c = AlpacaMarketDataClient(api_key="key", api_secret="secret")
        assert c.api_key == "key"
        assert c.api_secret == "secret"

    def test_custom_retry_config(self):
        c = AlpacaMarketDataClient(
            api_key="key",
            api_secret="secret",
            max_retries=5,
            retry_delay_base=1.0,
        )
        assert c.max_retries == 5
        assert c.retry_delay_base == 1.0

    def test_sdk_client_lazy_init(self, mock_alpaca_modules):
        c = AlpacaMarketDataClient(api_key="key", api_secret="secret")
        assert c._sdk_client is None
        # Access property to trigger initialization
        _ = c.sdk_client
        mock_alpaca_modules["client_cls"].assert_called_once_with(
            api_key="key",
            secret_key="secret",
        )


class TestFromConfig:
    def test_from_config(self, mock_alpaca_modules):
        from src.config.trading_mode import TradingConfig, TradingMode

        config = TradingConfig(
            trading_mode=TradingMode.PAPER,
            alpaca_api_key="cfg-key",
            alpaca_secret_key="cfg-secret",
        )
        c = AlpacaMarketDataClient.from_config(config)
        assert c.api_key == "cfg-key"
        assert c.api_secret == "cfg-secret"

    def test_from_config_missing_creds(self):
        from src.config.trading_mode import TradingConfig, TradingMode

        config = TradingConfig(
            trading_mode=TradingMode.PAPER,
            alpaca_api_key="",
            alpaca_secret_key="",
        )
        with pytest.raises(ValueError, match="credentials are required"):
            AlpacaMarketDataClient.from_config(config)


# ---------------------------------------------------------------------------
# Batching tests
# ---------------------------------------------------------------------------

class TestBatching:
    def test_single_batch(self, client):
        symbols = ["AAPL", "MSFT"]
        batches = client._batch_symbols(symbols)
        assert len(batches) == 1
        assert batches[0] == symbols

    def test_multiple_batches(self, client):
        symbols = [f"SYM{i}" for i in range(BATCH_SIZE + 10)]
        batches = client._batch_symbols(symbols)
        assert len(batches) == 2
        assert len(batches[0]) == BATCH_SIZE
        assert len(batches[1]) == 10

    def test_empty_symbols(self, client):
        assert client._batch_symbols([]) == []

    def test_exact_batch_size(self, client):
        symbols = [f"SYM{i}" for i in range(BATCH_SIZE)]
        batches = client._batch_symbols(symbols)
        assert len(batches) == 1
        assert len(batches[0]) == BATCH_SIZE


# ---------------------------------------------------------------------------
# Retry logic tests
# ---------------------------------------------------------------------------

class TestRetryLogic:
    def test_succeeds_first_try(self, client):
        fn = MagicMock(return_value="ok")
        result = client._retry_operation("test_op", fn)
        assert result == "ok"
        assert fn.call_count == 1

    def test_succeeds_after_retry(self, client):
        fn = MagicMock(side_effect=[RuntimeError("fail"), "ok"])
        result = client._retry_operation("test_op", fn)
        assert result == "ok"
        assert fn.call_count == 2

    def test_raises_after_max_retries(self, client):
        fn = MagicMock(side_effect=RuntimeError("always fails"))
        with pytest.raises(AlpacaMarketDataError, match="always fails"):
            client._retry_operation("test_op", fn)
        assert fn.call_count == client.max_retries


# ---------------------------------------------------------------------------
# Historical bars tests
# ---------------------------------------------------------------------------

class TestGetHistoricalBars:
    def test_empty_symbols_returns_empty(self, client):
        result = client.get_historical_bars([], start="2025-01-01", end="2025-12-31")
        assert result.empty

    def test_fetches_bars_and_pivots(self, client, sample_bars_df, mock_alpaca_modules):
        mock_bars_result = MagicMock()
        mock_bars_result.df = sample_bars_df
        client._sdk_client.get_stock_bars.return_value = mock_bars_result

        result = client.get_historical_bars(
            ["AAPL", "MSFT"],
            start="2025-01-01",
            end="2025-01-04",
        )

        assert isinstance(result, pd.DataFrame)
        assert "AAPL" in result.columns
        assert "MSFT" in result.columns
        assert result.index.name == "Date"
        assert len(result) == 2
        assert result.loc[result.index[0], "AAPL"] == 153.0
        assert result.loc[result.index[1], "MSFT"] == 310.0

    def test_accepts_datetime_inputs(self, client, sample_bars_df, mock_alpaca_modules):
        mock_bars_result = MagicMock()
        mock_bars_result.df = sample_bars_df
        client._sdk_client.get_stock_bars.return_value = mock_bars_result

        result = client.get_historical_bars(
            ["AAPL"],
            start=datetime(2025, 1, 1),
            end=datetime(2025, 1, 4),
        )
        assert not result.empty

    def test_handles_empty_batch_response(self, client, mock_alpaca_modules):
        mock_bars_result = MagicMock()
        mock_bars_result.df = pd.DataFrame()
        client._sdk_client.get_stock_bars.return_value = mock_bars_result

        result = client.get_historical_bars(
            ["AAPL"], start="2025-01-01", end="2025-01-04"
        )
        assert result.empty

    def test_multiple_batches_combined(self, client, mock_alpaca_modules):
        """Test that multiple batches are correctly combined."""
        # Create two small DataFrames for two batches
        df1_index = pd.MultiIndex.from_tuples(
            [("AAPL", pd.Timestamp("2025-01-02"))],
            names=["symbol", "timestamp"],
        )
        df1 = pd.DataFrame(
            {"open": [150.0], "high": [155.0], "low": [149.0], "close": [153.0], "volume": [1000]},
            index=df1_index,
        )

        df2_index = pd.MultiIndex.from_tuples(
            [("MSFT", pd.Timestamp("2025-01-02"))],
            names=["symbol", "timestamp"],
        )
        df2 = pd.DataFrame(
            {"open": [300.0], "high": [310.0], "low": [298.0], "close": [308.0], "volume": [2000]},
            index=df2_index,
        )

        mock_result1 = MagicMock()
        mock_result1.df = df1
        mock_result2 = MagicMock()
        mock_result2.df = df2
        client._sdk_client.get_stock_bars.side_effect = [mock_result1, mock_result2]

        # Force batching by using a small batch size via monkeypatch
        with patch("src.data.alpaca_market_data.BATCH_SIZE", 1):
            result = client.get_historical_bars(
                ["AAPL", "MSFT"],
                start="2025-01-01",
                end="2025-01-04",
            )

        assert "AAPL" in result.columns
        assert "MSFT" in result.columns


# ---------------------------------------------------------------------------
# Snapshots tests
# ---------------------------------------------------------------------------

class TestGetSnapshots:
    def test_empty_symbols_returns_empty(self, client):
        result = client.get_snapshots([])
        assert result == {}

    def test_parses_snapshot_data(self, client, mock_alpaca_modules):
        mock_trade = MagicMock()
        mock_trade.price = 150.0
        mock_trade.size = 100
        mock_trade.timestamp = "2025-01-02T10:00:00Z"

        mock_quote = MagicMock()
        mock_quote.ask_price = 150.5
        mock_quote.bid_price = 149.5
        mock_quote.ask_size = 200
        mock_quote.bid_size = 300

        mock_bar = MagicMock()
        mock_bar.open = 148.0
        mock_bar.high = 151.0
        mock_bar.low = 147.0
        mock_bar.close = 150.0
        mock_bar.volume = 5000
        mock_bar.timestamp = "2025-01-02T16:00:00Z"

        mock_snapshot = MagicMock()
        mock_snapshot.latest_trade = mock_trade
        mock_snapshot.latest_quote = mock_quote
        mock_snapshot.minute_bar = mock_bar
        mock_snapshot.daily_bar = mock_bar
        mock_snapshot.previous_daily_bar = mock_bar

        client._sdk_client.get_stock_snapshot.return_value = {"AAPL": mock_snapshot}

        result = client.get_snapshots(["AAPL"])

        assert "AAPL" in result
        snap = result["AAPL"]
        assert snap["latest_trade"]["price"] == 150.0
        assert snap["latest_quote"]["ask_price"] == 150.5
        assert snap["latest_quote"]["bid_price"] == 149.5
        assert snap["daily_bar"]["close"] == 150.0
        assert snap["prev_daily_bar"]["close"] == 150.0

    def test_handles_none_response(self, client, mock_alpaca_modules):
        client._sdk_client.get_stock_snapshot.return_value = None
        result = client.get_snapshots(["AAPL"])
        assert result == {}


# ---------------------------------------------------------------------------
# Latest quotes tests
# ---------------------------------------------------------------------------

class TestGetLatestQuotes:
    def test_empty_symbols_returns_empty(self, client):
        result = client.get_latest_quotes([])
        assert result == {}

    def test_parses_quote_data(self, client, mock_alpaca_modules):
        mock_quote = MagicMock()
        mock_quote.ask_price = 150.5
        mock_quote.bid_price = 149.5
        mock_quote.ask_size = 200
        mock_quote.bid_size = 300
        mock_quote.timestamp = "2025-01-02T10:00:00Z"

        client._sdk_client.get_stock_latest_quote.return_value = {"AAPL": mock_quote}

        result = client.get_latest_quotes(["AAPL"])

        assert "AAPL" in result
        q = result["AAPL"]
        assert q["ask_price"] == 150.5
        assert q["bid_price"] == 149.5
        assert q["ask_size"] == 200
        assert q["bid_size"] == 300
        assert q["timestamp"] == "2025-01-02T10:00:00Z"

    def test_handles_none_response(self, client, mock_alpaca_modules):
        client._sdk_client.get_stock_latest_quote.return_value = None
        result = client.get_latest_quotes(["AAPL"])
        assert result == {}


# ---------------------------------------------------------------------------
# Latest bars tests
# ---------------------------------------------------------------------------

class TestGetLatestBars:
    def test_empty_symbols_returns_empty(self, client):
        result = client.get_latest_bars([])
        assert result == {}

    def test_parses_bar_data(self, client, mock_alpaca_modules):
        mock_bar = MagicMock()
        mock_bar.open = 148.0
        mock_bar.high = 151.0
        mock_bar.low = 147.0
        mock_bar.close = 150.0
        mock_bar.volume = 5000
        mock_bar.timestamp = "2025-01-02T16:00:00Z"

        client._sdk_client.get_stock_latest_bar.return_value = {"AAPL": mock_bar}

        result = client.get_latest_bars(["AAPL"])

        assert "AAPL" in result
        b = result["AAPL"]
        assert b["open"] == 148.0
        assert b["close"] == 150.0
        assert b["volume"] == 5000

    def test_handles_none_response(self, client, mock_alpaca_modules):
        client._sdk_client.get_stock_latest_bar.return_value = None
        result = client.get_latest_bars(["AAPL"])
        assert result == {}


# ---------------------------------------------------------------------------
# Convenience method tests
# ---------------------------------------------------------------------------

class TestGetDailyClosePrices:
    def test_delegates_to_get_historical_bars(self, client, sample_bars_df, mock_alpaca_modules):
        mock_bars_result = MagicMock()
        mock_bars_result.df = sample_bars_df
        client._sdk_client.get_stock_bars.return_value = mock_bars_result

        result = client.get_daily_close_prices(
            ["AAPL", "MSFT"],
            start="2025-01-01",
            end="2025-01-04",
        )

        assert isinstance(result, pd.DataFrame)
        assert "AAPL" in result.columns
        assert "MSFT" in result.columns
