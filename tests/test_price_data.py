"""Tests for historical price data fetching module."""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import numpy as np
import pandas as pd
import pytest

from src.data.price_data import (
    ALPACA_BATCH_SIZE,
    CACHE_TTL_HOURS,
    MAX_RETRIES,
    TWELVE_MONTH_CALENDAR_DAYS,
    _cache_key,
    _fetch_prices_alpaca_batch,
    _fetch_prices_yfinance,
    _load_price_cache,
    _save_price_cache,
    fetch_12m_prices,
    fetch_historical_prices,
    get_latest_prices,
    validate_price_data,
)


# --- Helpers ---

def _make_price_df(
    tickers: list[str],
    rows: int = 260,
    start_date: str = "2025-01-01",
) -> pd.DataFrame:
    """Create a synthetic price DataFrame for testing."""
    dates = pd.bdate_range(start=start_date, periods=rows, freq="B")
    data = {}
    rng = np.random.default_rng(42)
    for ticker in tickers:
        # Random walk starting at 100
        returns = rng.normal(0.0005, 0.02, size=rows)
        prices = 100 * np.cumprod(1 + returns)
        data[ticker] = prices
    df = pd.DataFrame(data, index=dates)
    df.index.name = "Date"
    return df


# --- Cache key tests ---

class TestCacheKey:
    def test_deterministic(self):
        k1 = _cache_key(["AAPL", "MSFT"], "2025-01-01", "2025-12-31")
        k2 = _cache_key(["AAPL", "MSFT"], "2025-01-01", "2025-12-31")
        assert k1 == k2

    def test_order_independent(self):
        k1 = _cache_key(["AAPL", "MSFT"], "2025-01-01", "2025-12-31")
        k2 = _cache_key(["MSFT", "AAPL"], "2025-01-01", "2025-12-31")
        assert k1 == k2

    def test_different_dates_differ(self):
        k1 = _cache_key(["AAPL"], "2025-01-01", "2025-12-31")
        k2 = _cache_key(["AAPL"], "2025-02-01", "2025-12-31")
        assert k1 != k2


# --- Cache save/load tests ---

class TestPriceCache:
    def test_save_and_load(self, tmp_path):
        tickers = ["AAPL", "MSFT"]
        df = _make_price_df(tickers, rows=50)
        start, end = "2025-01-01", "2025-03-15"

        with patch("src.data.price_data.CACHE_DIR", tmp_path):
            _save_price_cache(df, tickers, start, end)
            loaded = _load_price_cache(tickers, start, end)

        assert loaded is not None
        assert list(loaded.columns) == tickers
        assert len(loaded) == len(df)
        # Compare values (parquet may lose freq metadata)
        np.testing.assert_array_almost_equal(loaded.values, df.values)

    def test_load_expired_cache(self, tmp_path):
        tickers = ["AAPL"]
        df = _make_price_df(tickers, rows=10)
        start, end = "2025-01-01", "2025-01-15"

        with patch("src.data.price_data.CACHE_DIR", tmp_path):
            _save_price_cache(df, tickers, start, end)

            # Tamper with timestamp to make it expired
            key = _cache_key(tickers, start, end)
            meta_path = tmp_path / f"{key}.meta.json"
            meta = json.loads(meta_path.read_text())
            meta["timestamp"] = time.time() - (CACHE_TTL_HOURS + 1) * 3600
            meta_path.write_text(json.dumps(meta))

            loaded = _load_price_cache(tickers, start, end)

        assert loaded is None

    def test_load_missing_cache(self, tmp_path):
        with patch("src.data.price_data.CACHE_DIR", tmp_path):
            loaded = _load_price_cache(["AAPL"], "2025-01-01", "2025-12-31")
        assert loaded is None

    def test_load_cache_missing_tickers(self, tmp_path):
        """Cache exists but doesn't have all requested tickers → miss."""
        tickers_cached = ["AAPL"]
        df = _make_price_df(tickers_cached, rows=10)
        start, end = "2025-01-01", "2025-01-15"

        with patch("src.data.price_data.CACHE_DIR", tmp_path):
            _save_price_cache(df, tickers_cached, start, end)
            loaded = _load_price_cache(["AAPL", "GOOGL"], start, end)

        assert loaded is None

    def test_save_empty_df_noop(self, tmp_path):
        with patch("src.data.price_data.CACHE_DIR", tmp_path):
            _save_price_cache(pd.DataFrame(), ["AAPL"], "2025-01-01", "2025-01-15")
        # No files should be created
        assert len(list(tmp_path.glob("*.parquet"))) == 0


# --- Validation tests ---

class TestValidatePriceData:
    def test_valid_tickers(self):
        tickers = ["AAPL", "MSFT"]
        df = _make_price_df(tickers, rows=260)
        result = validate_price_data(df, tickers, min_trading_days=252)
        assert result["valid_tickers"] == tickers
        assert result["insufficient_tickers"] == {}
        assert result["missing_tickers"] == []
        assert result["total_rows"] == 260

    def test_insufficient_data(self):
        tickers = ["AAPL"]
        df = _make_price_df(tickers, rows=100)
        result = validate_price_data(df, tickers, min_trading_days=252)
        assert result["valid_tickers"] == []
        assert "AAPL" in result["insufficient_tickers"]
        assert result["insufficient_tickers"]["AAPL"] == 100

    def test_missing_tickers(self):
        df = _make_price_df(["AAPL"], rows=260)
        result = validate_price_data(df, ["AAPL", "MSFT"], min_trading_days=252)
        assert result["valid_tickers"] == ["AAPL"]
        assert result["missing_tickers"] == ["MSFT"]

    def test_empty_df(self):
        result = validate_price_data(pd.DataFrame(), ["AAPL"], min_trading_days=252)
        assert result["valid_tickers"] == []
        assert result["missing_tickers"] == ["AAPL"]
        assert result["total_rows"] == 0

    def test_date_range(self):
        df = _make_price_df(["AAPL"], rows=260, start_date="2025-01-01")
        result = validate_price_data(df, ["AAPL"], min_trading_days=100)
        first, last = result["date_range"]
        assert first is not None
        assert last is not None
        assert first < last

    def test_nan_handling(self):
        """Tickers with too many NaN values should be marked insufficient."""
        df = _make_price_df(["AAPL"], rows=260)
        # Set most values to NaN
        df.iloc[:200, 0] = np.nan
        result = validate_price_data(df, ["AAPL"], min_trading_days=252)
        assert result["valid_tickers"] == []
        assert "AAPL" in result["insufficient_tickers"]


# --- yfinance fetch tests ---

class TestFetchYfinance:
    def test_multiple_tickers(self):
        """yfinance multi-ticker returns MultiIndex columns."""
        tickers = ["AAPL", "MSFT"]
        dates = pd.bdate_range("2025-01-01", periods=10)
        cols = pd.MultiIndex.from_product([["Close"], tickers])
        data = np.random.rand(10, 2)
        mock_df = pd.DataFrame(data, index=dates, columns=cols)

        mock_yf = MagicMock()
        mock_yf.download.return_value = mock_df
        with patch.dict("sys.modules", {"yfinance": mock_yf}):
            # Force re-import inside the function
            result = _fetch_prices_yfinance(tickers, "2025-01-01", "2025-01-15")

        assert list(result.columns) == tickers
        assert len(result) == 10

    def test_empty_response(self):
        mock_yf = MagicMock()
        mock_yf.download.return_value = pd.DataFrame()
        with patch.dict("sys.modules", {"yfinance": mock_yf}):
            result = _fetch_prices_yfinance(["AAPL"], "2025-01-01", "2025-01-15")
        assert result.empty


# --- Alpaca batch fetch tests ---

class TestFetchAlpacaBatch:
    def _make_mock_bars(self, tickers, rows=10):
        """Create mock Alpaca bars response."""
        dates = pd.bdate_range("2025-01-01", periods=rows)
        records = []
        for ticker in tickers:
            for date in dates:
                records.append({
                    "symbol": ticker,
                    "timestamp": date,
                    "close": 100 + np.random.rand() * 50,
                })
        df = pd.DataFrame(records)
        df = df.set_index(["symbol", "timestamp"])
        return df

    @patch("src.data.price_data.StockHistoricalDataClient", create=True)
    @patch("src.data.price_data.StockBarsRequest", create=True)
    @patch("src.data.price_data.TimeFrame", create=True)
    def test_single_batch(self, mock_tf, mock_req, mock_client_cls):
        """Small ticker list fetched in one batch."""
        tickers = ["AAPL", "MSFT", "GOOGL"]
        mock_bars = MagicMock()
        mock_bars.df = self._make_mock_bars(tickers)
        mock_client = MagicMock()
        mock_client.get_stock_bars.return_value = mock_bars
        mock_client_cls.return_value = mock_client

        with patch.dict("sys.modules", {
            "alpaca": MagicMock(),
            "alpaca.data": MagicMock(),
            "alpaca.data.historical": MagicMock(StockHistoricalDataClient=mock_client_cls),
            "alpaca.data.requests": MagicMock(StockBarsRequest=mock_req),
            "alpaca.data.timeframe": MagicMock(TimeFrame=mock_tf),
        }):
            result = _fetch_prices_alpaca_batch(
                tickers, "2025-01-01", "2025-01-15", "key", "secret"
            )

        assert set(result.columns) == set(tickers)
        assert len(result) == 10
        mock_client.get_stock_bars.assert_called_once()

    @patch("src.data.price_data.StockHistoricalDataClient", create=True)
    @patch("src.data.price_data.StockBarsRequest", create=True)
    @patch("src.data.price_data.TimeFrame", create=True)
    def test_multiple_batches(self, mock_tf, mock_req, mock_client_cls):
        """Large ticker list is split into multiple batches."""
        tickers = [f"T{i:03d}" for i in range(150)]  # 150 tickers → 2 batches

        def mock_get_bars(req):
            # Return bars for whatever batch was requested
            batch_tickers = req.symbol_or_symbols if hasattr(req, "symbol_or_symbols") else tickers[:ALPACA_BATCH_SIZE]
            mock_bars = MagicMock()
            mock_bars.df = self._make_mock_bars(batch_tickers[:5], rows=10)
            return mock_bars

        mock_client = MagicMock()
        mock_client.get_stock_bars.side_effect = mock_get_bars
        mock_client_cls.return_value = mock_client

        # We need to mock StockBarsRequest to capture the symbol list
        created_requests = []

        def capture_request(**kwargs):
            req = MagicMock()
            req.symbol_or_symbols = kwargs.get("symbol_or_symbols", [])
            created_requests.append(req)
            return req

        mock_req.side_effect = capture_request

        with patch.dict("sys.modules", {
            "alpaca": MagicMock(),
            "alpaca.data": MagicMock(),
            "alpaca.data.historical": MagicMock(StockHistoricalDataClient=mock_client_cls),
            "alpaca.data.requests": MagicMock(StockBarsRequest=mock_req),
            "alpaca.data.timeframe": MagicMock(TimeFrame=mock_tf),
        }):
            result = _fetch_prices_alpaca_batch(
                tickers, "2025-01-01", "2025-01-15", "key", "secret"
            )

        # Should have made 2 batch calls (100 + 50)
        assert mock_client.get_stock_bars.call_count == 2

    @patch("src.data.price_data.StockHistoricalDataClient", create=True)
    @patch("src.data.price_data.StockBarsRequest", create=True)
    @patch("src.data.price_data.TimeFrame", create=True)
    @patch("src.data.price_data.time.sleep")
    def test_retry_on_failure(self, mock_sleep, mock_tf, mock_req, mock_client_cls):
        """Transient failure retries and succeeds."""
        tickers = ["AAPL"]
        mock_bars_success = MagicMock()
        mock_bars_success.df = self._make_mock_bars(tickers)

        mock_client = MagicMock()
        mock_client.get_stock_bars.side_effect = [
            Exception("rate limit"),
            mock_bars_success,
        ]
        mock_client_cls.return_value = mock_client

        with patch.dict("sys.modules", {
            "alpaca": MagicMock(),
            "alpaca.data": MagicMock(),
            "alpaca.data.historical": MagicMock(StockHistoricalDataClient=mock_client_cls),
            "alpaca.data.requests": MagicMock(StockBarsRequest=mock_req),
            "alpaca.data.timeframe": MagicMock(TimeFrame=mock_tf),
        }):
            result = _fetch_prices_alpaca_batch(
                tickers, "2025-01-01", "2025-01-15", "key", "secret"
            )

        assert not result.empty
        assert mock_client.get_stock_bars.call_count == 2
        mock_sleep.assert_called_once()

    @patch("src.data.price_data.StockHistoricalDataClient", create=True)
    @patch("src.data.price_data.StockBarsRequest", create=True)
    @patch("src.data.price_data.TimeFrame", create=True)
    @patch("src.data.price_data.time.sleep")
    def test_retry_exhausted_raises(self, mock_sleep, mock_tf, mock_req, mock_client_cls):
        """All retries fail → raises exception."""
        mock_client = MagicMock()
        mock_client.get_stock_bars.side_effect = Exception("persistent failure")
        mock_client_cls.return_value = mock_client

        with patch.dict("sys.modules", {
            "alpaca": MagicMock(),
            "alpaca.data": MagicMock(),
            "alpaca.data.historical": MagicMock(StockHistoricalDataClient=mock_client_cls),
            "alpaca.data.requests": MagicMock(StockBarsRequest=mock_req),
            "alpaca.data.timeframe": MagicMock(TimeFrame=mock_tf),
        }):
            with pytest.raises(Exception, match="persistent failure"):
                _fetch_prices_alpaca_batch(
                    ["AAPL"], "2025-01-01", "2025-01-15", "key", "secret"
                )

        assert mock_client.get_stock_bars.call_count == MAX_RETRIES


# --- fetch_historical_prices integration tests ---

class TestFetchHistoricalPrices:
    def test_empty_tickers(self):
        result = fetch_historical_prices([])
        assert result.empty

    @patch("src.data.price_data._fetch_prices_yfinance")
    def test_yfinance_source(self, mock_yf):
        df = _make_price_df(["AAPL"], rows=260)
        mock_yf.return_value = df

        result = fetch_historical_prices(
            ["AAPL"], source="yfinance", use_cache=False
        )
        assert not result.empty
        mock_yf.assert_called_once()

    @patch("src.data.price_data._fetch_prices_alpaca")
    def test_alpaca_source_with_keys(self, mock_alpaca):
        df = _make_price_df(["AAPL"], rows=260)
        mock_alpaca.return_value = df

        result = fetch_historical_prices(
            ["AAPL"],
            source="alpaca",
            alpaca_key="test_key",
            alpaca_secret="test_secret",
            use_cache=False,
        )
        assert not result.empty
        mock_alpaca.assert_called_once()

    @patch("src.data.price_data._fetch_prices_yfinance")
    @patch("src.data.price_data._fetch_prices_alpaca")
    def test_auto_fallback_to_yfinance(self, mock_alpaca, mock_yf):
        """Alpaca fails → falls back to yfinance in auto mode."""
        mock_alpaca.side_effect = Exception("Alpaca down")
        df = _make_price_df(["AAPL"], rows=260)
        mock_yf.return_value = df

        result = fetch_historical_prices(
            ["AAPL"],
            source="auto",
            alpaca_key="key",
            alpaca_secret="secret",
            use_cache=False,
        )
        assert not result.empty
        mock_yf.assert_called_once()

    @patch("src.data.price_data._fetch_prices_yfinance")
    def test_cache_used(self, mock_yf, tmp_path):
        """Second fetch uses cache, doesn't call API."""
        df = _make_price_df(["AAPL"], rows=260)
        mock_yf.return_value = df

        with patch("src.data.price_data.CACHE_DIR", tmp_path):
            # First call populates cache
            result1 = fetch_historical_prices(
                ["AAPL"],
                lookback_days=300,
                end_date="2026-03-30",
                source="yfinance",
                use_cache=True,
            )
            assert mock_yf.call_count == 1

            # Second call should use cache
            result2 = fetch_historical_prices(
                ["AAPL"],
                lookback_days=300,
                end_date="2026-03-30",
                source="yfinance",
                use_cache=True,
            )
            # Still only 1 call — cache was used
            assert mock_yf.call_count == 1
            assert len(result2) == len(result1)

    @patch("src.data.price_data._fetch_prices_yfinance")
    def test_env_var_fallback(self, mock_yf):
        """API keys from environment variables."""
        df = _make_price_df(["AAPL"], rows=10)
        mock_yf.return_value = df

        with patch.dict("os.environ", {
            "ALPACA_API_KEY": "env_key",
            "ALPACA_API_SECRET": "env_secret",
        }):
            with patch("src.data.price_data._fetch_prices_alpaca") as mock_alpaca:
                mock_alpaca.return_value = df
                result = fetch_historical_prices(
                    ["AAPL"], source="auto", use_cache=False
                )
                # Should have tried alpaca with env keys
                mock_alpaca.assert_called_once()
                call_kwargs = mock_alpaca.call_args
                assert call_kwargs[1]["api_key"] == "env_key"

    def test_default_lookback_is_12_months(self):
        """Default lookback_days should be TWELVE_MONTH_CALENDAR_DAYS (400)."""
        assert TWELVE_MONTH_CALENDAR_DAYS == 400

    @patch("src.data.price_data._fetch_prices_yfinance")
    def test_all_sources_fail_raises(self, mock_yf):
        mock_yf.side_effect = Exception("yfinance down")
        with pytest.raises(RuntimeError, match="All price data sources failed"):
            fetch_historical_prices(["AAPL"], source="yfinance", use_cache=False)


# --- fetch_12m_prices tests ---

class TestFetch12mPrices:
    @patch("src.data.price_data.fetch_historical_prices")
    def test_delegates_with_correct_lookback(self, mock_fetch):
        mock_fetch.return_value = _make_price_df(["AAPL"])
        fetch_12m_prices(["AAPL"], source="yfinance", use_cache=False)

        mock_fetch.assert_called_once()
        call_kwargs = mock_fetch.call_args[1]
        assert call_kwargs["lookback_days"] == TWELVE_MONTH_CALENDAR_DAYS

    @patch("src.data.price_data.fetch_historical_prices")
    def test_passes_all_params(self, mock_fetch):
        mock_fetch.return_value = _make_price_df(["AAPL"])
        fetch_12m_prices(
            ["AAPL", "MSFT"],
            end_date="2026-03-30",
            source="alpaca",
            alpaca_key="k",
            alpaca_secret="s",
            use_cache=False,
        )
        call_kwargs = mock_fetch.call_args[1]
        assert call_kwargs["tickers"] == ["AAPL", "MSFT"]
        assert call_kwargs["end_date"] == "2026-03-30"
        assert call_kwargs["source"] == "alpaca"
        assert call_kwargs["alpaca_key"] == "k"
        assert call_kwargs["alpaca_secret"] == "s"
        assert call_kwargs["use_cache"] is False


# --- get_latest_prices tests ---

class TestGetLatestPrices:
    def test_basic(self):
        df = _make_price_df(["AAPL", "MSFT"], rows=10)
        result = get_latest_prices(["AAPL", "MSFT"], prices_df=df)
        assert "AAPL" in result
        assert "MSFT" in result
        assert isinstance(result["AAPL"], float)

    def test_missing_ticker(self):
        df = _make_price_df(["AAPL"], rows=10)
        result = get_latest_prices(["AAPL", "GOOGL"], prices_df=df)
        assert "AAPL" in result
        assert "GOOGL" not in result

    def test_nan_values(self):
        df = _make_price_df(["AAPL"], rows=10)
        df["AAPL"] = np.nan  # All NaN
        result = get_latest_prices(["AAPL"], prices_df=df)
        assert "AAPL" not in result
