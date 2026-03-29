"""Tests for yfinance Market Data client (fallback for Alpaca)."""

import sys
import types
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.yfinance_market_data import (
    YFinanceMarketDataClient,
    YFinanceMarketDataError,
    BATCH_SIZE,
    MAX_RETRIES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_yfinance():
    """Set up a mock yfinance module so import yfinance works inside the client."""
    yf_mod = types.ModuleType("yfinance")
    yf_mod.download = MagicMock()
    yf_mod.Ticker = MagicMock()

    with patch.dict(sys.modules, {"yfinance": yf_mod}):
        yield yf_mod


@pytest.fixture
def client():
    """Create a YFinanceMarketDataClient with fast retries for tests."""
    return YFinanceMarketDataClient(
        max_retries=2,
        retry_delay_base=0.01,
    )


@pytest.fixture
def sample_yf_single_df():
    """Sample yfinance DataFrame for a single ticker."""
    dates = pd.date_range("2025-01-02", periods=3, freq="B")
    return pd.DataFrame(
        {"Close": [153.0, 155.0, 157.0]},
        index=dates,
    )


@pytest.fixture
def sample_yf_multi_df():
    """Sample yfinance DataFrame for multiple tickers (MultiIndex columns)."""
    dates = pd.date_range("2025-01-02", periods=3, freq="B")
    arrays = [
        ["Close", "Close", "Open", "Open"],
        ["AAPL", "MSFT", "AAPL", "MSFT"],
    ]
    tuples = list(zip(*arrays))
    columns = pd.MultiIndex.from_tuples(tuples)
    data = [
        [153.0, 308.0, 150.0, 300.0],
        [155.0, 310.0, 152.0, 305.0],
        [157.0, 312.0, 154.0, 307.0],
    ]
    return pd.DataFrame(data, index=dates, columns=columns)


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------

class TestInit:
    def test_default_config(self):
        c = YFinanceMarketDataClient()
        assert c.max_retries == MAX_RETRIES
        assert c.retry_delay_base == 2.0

    def test_custom_retry_config(self):
        c = YFinanceMarketDataClient(max_retries=5, retry_delay_base=1.0)
        assert c.max_retries == 5
        assert c.retry_delay_base == 1.0

    def test_from_config(self):
        c = YFinanceMarketDataClient.from_config(config=None)
        assert isinstance(c, YFinanceMarketDataClient)

    def test_from_config_with_config_object(self):
        mock_config = MagicMock()
        c = YFinanceMarketDataClient.from_config(config=mock_config)
        assert isinstance(c, YFinanceMarketDataClient)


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
        with pytest.raises(YFinanceMarketDataError, match="always fails"):
            client._retry_operation("test_op", fn)
        assert fn.call_count == client.max_retries


# ---------------------------------------------------------------------------
# Timeframe mapping tests
# ---------------------------------------------------------------------------

class TestTimeframeMapping:
    @pytest.mark.parametrize("tf,expected", [
        ("1Min", "1m"),
        ("5Min", "5m"),
        ("15Min", "15m"),
        ("1Hour", "1h"),
        ("1Day", "1d"),
        ("1Week", "1wk"),
        ("1Month", "1mo"),
        ("unknown", "1d"),  # defaults to 1d
    ])
    def test_timeframe_to_yf_interval(self, tf, expected):
        assert YFinanceMarketDataClient._timeframe_to_yf_interval(tf) == expected


# ---------------------------------------------------------------------------
# Historical bars tests
# ---------------------------------------------------------------------------

class TestGetHistoricalBars:
    def test_empty_symbols_returns_empty(self, client):
        result = client.get_historical_bars([], start="2025-01-01", end="2025-12-31")
        assert result.empty

    @patch("src.data.yfinance_market_data.YFinanceMarketDataClient._download_yfinance")
    def test_fetches_bars_multi_ticker(self, mock_dl, client, sample_yf_multi_df):
        close_df = sample_yf_multi_df["Close"].copy()
        close_df.index.name = "Date"
        mock_dl.return_value = close_df

        result = client.get_historical_bars(
            ["AAPL", "MSFT"],
            start="2025-01-01",
            end="2025-01-06",
        )

        assert isinstance(result, pd.DataFrame)
        assert "AAPL" in result.columns
        assert "MSFT" in result.columns
        assert result.index.name == "Date"
        assert len(result) == 3
        assert result.iloc[0]["AAPL"] == 153.0
        assert result.iloc[2]["MSFT"] == 312.0

    @patch("src.data.yfinance_market_data.YFinanceMarketDataClient._download_yfinance")
    def test_accepts_datetime_inputs(self, mock_dl, client):
        df = pd.DataFrame(
            {"AAPL": [153.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2025-01-02")], name="Date"),
        )
        mock_dl.return_value = df

        result = client.get_historical_bars(
            ["AAPL"],
            start=datetime(2025, 1, 1),
            end=datetime(2025, 1, 4),
        )
        assert not result.empty

    @patch("src.data.yfinance_market_data.YFinanceMarketDataClient._download_yfinance")
    def test_handles_empty_response(self, mock_dl, client):
        mock_dl.return_value = pd.DataFrame()

        result = client.get_historical_bars(
            ["AAPL"], start="2025-01-01", end="2025-01-04"
        )
        assert result.empty

    @patch("src.data.yfinance_market_data.YFinanceMarketDataClient._download_yfinance")
    def test_multiple_batches_combined(self, mock_dl, client):
        df1 = pd.DataFrame(
            {"AAPL": [153.0, 155.0]},
            index=pd.DatetimeIndex(
                [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")],
                name="Date",
            ),
        )
        df2 = pd.DataFrame(
            {"MSFT": [308.0, 310.0]},
            index=pd.DatetimeIndex(
                [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")],
                name="Date",
            ),
        )
        mock_dl.side_effect = [df1, df2]

        with patch("src.data.yfinance_market_data.BATCH_SIZE", 1):
            result = client.get_historical_bars(
                ["AAPL", "MSFT"],
                start="2025-01-01",
                end="2025-01-04",
            )

        assert "AAPL" in result.columns
        assert "MSFT" in result.columns
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Download yfinance tests (internal method)
# ---------------------------------------------------------------------------

class TestDownloadYfinance:
    def test_multi_ticker_extracts_close(self, client, mock_yfinance, sample_yf_multi_df):
        mock_yfinance.download.return_value = sample_yf_multi_df

        result = client._download_yfinance(["AAPL", "MSFT"], "2025-01-01", "2025-01-06")

        assert "AAPL" in result.columns
        assert "MSFT" in result.columns
        assert result.index.name == "Date"
        assert len(result) == 3

    def test_single_ticker_extracts_close(self, client, mock_yfinance, sample_yf_single_df):
        mock_yfinance.download.return_value = sample_yf_single_df

        result = client._download_yfinance(["AAPL"], "2025-01-01", "2025-01-06")

        assert "AAPL" in result.columns
        assert result.index.name == "Date"

    def test_empty_download(self, client, mock_yfinance):
        mock_yfinance.download.return_value = pd.DataFrame()
        result = client._download_yfinance(["AAPL"], "2025-01-01", "2025-01-06")
        assert result.empty

    def test_timezone_naive_index(self, client, mock_yfinance):
        """Ensure timezone-aware index is converted to naive."""
        dates = pd.date_range("2025-01-02", periods=2, freq="B", tz="US/Eastern")
        df = pd.DataFrame({"Close": [150.0, 152.0]}, index=dates)
        mock_yfinance.download.return_value = df

        result = client._download_yfinance(["AAPL"], "2025-01-01", "2025-01-06")
        assert result.index.tz is None


# ---------------------------------------------------------------------------
# Snapshots tests
# ---------------------------------------------------------------------------

class TestGetSnapshots:
    def test_empty_symbols_returns_empty(self, client):
        result = client.get_snapshots([])
        assert result == {}

    def test_builds_snapshot(self, client, mock_yfinance):
        mock_ticker = MagicMock()
        mock_fast_info = {
            "lastPrice": 150.0,
            "lastVolume": 5000,
            "previousClose": 148.0,
            "dayHigh": 151.0,
            "dayLow": 149.0,
            "open": 149.5,
        }
        mock_ticker.fast_info = mock_fast_info
        mock_yfinance.Ticker.return_value = mock_ticker

        result = client.get_snapshots(["AAPL"])

        assert "AAPL" in result
        snap = result["AAPL"]
        assert snap["latest_trade"]["price"] == 150.0
        assert snap["daily_bar"]["close"] == 150.0
        assert snap["daily_bar"]["open"] == 149.5
        assert snap["daily_bar"]["high"] == 151.0
        assert snap["daily_bar"]["low"] == 149.0
        assert snap["prev_daily_bar"]["close"] == 148.0
        assert snap["latest_quote"]["ask_price"] == 150.0
        assert snap["latest_quote"]["bid_price"] == 150.0

    def test_handles_ticker_error(self, client, mock_yfinance):
        mock_yfinance.Ticker.side_effect = Exception("Network error")
        result = client.get_snapshots(["AAPL"])
        assert result == {}


# ---------------------------------------------------------------------------
# Latest quotes tests
# ---------------------------------------------------------------------------

class TestGetLatestQuotes:
    def test_empty_symbols_returns_empty(self, client):
        result = client.get_latest_quotes([])
        assert result == {}

    def test_fetches_quotes(self, client, mock_yfinance):
        dates = pd.date_range("2025-01-02", periods=2, freq="B")
        arrays = [["Close", "Close"], ["AAPL", "MSFT"]]
        columns = pd.MultiIndex.from_arrays(arrays)
        df = pd.DataFrame(
            [[153.0, 308.0], [155.0, 310.0]],
            index=dates,
            columns=columns,
        )
        mock_yfinance.download.return_value = df

        result = client.get_latest_quotes(["AAPL", "MSFT"])

        assert "AAPL" in result
        assert "MSFT" in result
        assert result["AAPL"]["ask_price"] == 155.0
        assert result["MSFT"]["bid_price"] == 310.0
        assert result["AAPL"]["timestamp"] is not None

    def test_handles_empty_download(self, client, mock_yfinance):
        mock_yfinance.download.return_value = pd.DataFrame()
        result = client.get_latest_quotes(["AAPL"])
        assert result == {}


# ---------------------------------------------------------------------------
# Latest bars tests
# ---------------------------------------------------------------------------

class TestGetLatestBars:
    def test_empty_symbols_returns_empty(self, client):
        result = client.get_latest_bars([])
        assert result == {}

    def test_single_ticker_bar(self, client, mock_yfinance):
        dates = pd.date_range("2025-01-02", periods=2, freq="B")
        df = pd.DataFrame(
            {
                "Open": [150.0, 152.0],
                "High": [155.0, 157.0],
                "Low": [149.0, 151.0],
                "Close": [153.0, 155.0],
                "Volume": [1000, 1200],
            },
            index=dates,
        )
        mock_yfinance.download.return_value = df

        result = client.get_latest_bars(["AAPL"])

        assert "AAPL" in result
        b = result["AAPL"]
        assert b["open"] == 152.0
        assert b["high"] == 157.0
        assert b["low"] == 151.0
        assert b["close"] == 155.0
        assert b["volume"] == 1200

    def test_handles_empty_download(self, client, mock_yfinance):
        mock_yfinance.download.return_value = pd.DataFrame()
        result = client.get_latest_bars(["AAPL"])
        assert result == {}


# ---------------------------------------------------------------------------
# Convenience method tests
# ---------------------------------------------------------------------------

class TestGetDailyClosePrices:
    @patch("src.data.yfinance_market_data.YFinanceMarketDataClient._download_yfinance")
    def test_delegates_to_get_historical_bars(self, mock_dl, client):
        df = pd.DataFrame(
            {"AAPL": [153.0, 155.0], "MSFT": [308.0, 310.0]},
            index=pd.DatetimeIndex(
                [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")],
                name="Date",
            ),
        )
        mock_dl.return_value = df

        result = client.get_daily_close_prices(
            ["AAPL", "MSFT"],
            start="2025-01-01",
            end="2025-01-04",
        )

        assert isinstance(result, pd.DataFrame)
        assert "AAPL" in result.columns
        assert "MSFT" in result.columns


# ---------------------------------------------------------------------------
# Interface compatibility tests
# ---------------------------------------------------------------------------

class TestInterfaceCompatibility:
    """Verify YFinanceMarketDataClient has the same public methods as AlpacaMarketDataClient."""

    def test_has_same_public_methods(self):
        from src.data.alpaca_market_data import AlpacaMarketDataClient

        alpaca_public = {
            m for m in dir(AlpacaMarketDataClient)
            if not m.startswith("_") and callable(getattr(AlpacaMarketDataClient, m))
        }
        yf_public = {
            m for m in dir(YFinanceMarketDataClient)
            if not m.startswith("_") and callable(getattr(YFinanceMarketDataClient, m))
        }

        # yfinance client should have all methods the Alpaca client has
        # (except sdk_client which is Alpaca-specific)
        required_methods = alpaca_public - {"sdk_client"}
        missing = required_methods - yf_public
        assert not missing, f"YFinanceMarketDataClient is missing methods: {missing}"

    def test_get_historical_bars_signature(self):
        import inspect
        from src.data.alpaca_market_data import AlpacaMarketDataClient

        alpaca_sig = inspect.signature(AlpacaMarketDataClient.get_historical_bars)
        yf_sig = inspect.signature(YFinanceMarketDataClient.get_historical_bars)

        alpaca_params = set(alpaca_sig.parameters.keys())
        yf_params = set(yf_sig.parameters.keys())
        assert alpaca_params == yf_params

    def test_get_daily_close_prices_signature(self):
        import inspect
        from src.data.alpaca_market_data import AlpacaMarketDataClient

        alpaca_sig = inspect.signature(AlpacaMarketDataClient.get_daily_close_prices)
        yf_sig = inspect.signature(YFinanceMarketDataClient.get_daily_close_prices)

        alpaca_params = set(alpaca_sig.parameters.keys())
        yf_params = set(yf_sig.parameters.keys())
        assert alpaca_params == yf_params

    def test_get_snapshots_signature(self):
        import inspect
        from src.data.alpaca_market_data import AlpacaMarketDataClient

        alpaca_sig = inspect.signature(AlpacaMarketDataClient.get_snapshots)
        yf_sig = inspect.signature(YFinanceMarketDataClient.get_snapshots)

        alpaca_params = set(alpaca_sig.parameters.keys())
        yf_params = set(yf_sig.parameters.keys())
        assert alpaca_params == yf_params

    def test_get_latest_quotes_signature(self):
        import inspect
        from src.data.alpaca_market_data import AlpacaMarketDataClient

        alpaca_sig = inspect.signature(AlpacaMarketDataClient.get_latest_quotes)
        yf_sig = inspect.signature(YFinanceMarketDataClient.get_latest_quotes)

        alpaca_params = set(alpaca_sig.parameters.keys())
        yf_params = set(yf_sig.parameters.keys())
        assert alpaca_params == yf_params

    def test_get_latest_bars_signature(self):
        import inspect
        from src.data.alpaca_market_data import AlpacaMarketDataClient

        alpaca_sig = inspect.signature(AlpacaMarketDataClient.get_latest_bars)
        yf_sig = inspect.signature(YFinanceMarketDataClient.get_latest_bars)

        alpaca_params = set(alpaca_sig.parameters.keys())
        yf_params = set(yf_sig.parameters.keys())
        assert alpaca_params == yf_params
