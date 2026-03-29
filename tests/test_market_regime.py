"""Tests for market regime detection — 200-day SMA calculation and regime signals."""

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.data.market_regime import (
    SMA_LOOKBACK_CALENDAR_DAYS,
    SMA_WINDOW,
    MarketRegimeResult,
    RegimeSignal,
    calculate_sma,
    calculate_sma_for_tickers,
    check_market_regime,
    detect_regime,
)


# --- Helpers ---

def _make_price_series(
    n: int = 260,
    start_price: float = 100.0,
    daily_return: float = 0.0005,
    start_date: str = "2025-01-01",
) -> pd.Series:
    """Create a synthetic price series."""
    dates = pd.bdate_range(start=start_date, periods=n, freq="B")
    rng = np.random.default_rng(42)
    returns = rng.normal(daily_return, 0.01, size=n)
    prices = start_price * np.cumprod(1 + returns)
    return pd.Series(prices, index=dates, name="SPY")


def _make_price_df(
    tickers: list[str],
    rows: int = 260,
    start_date: str = "2025-01-01",
) -> pd.DataFrame:
    """Create synthetic price DataFrame for multiple tickers."""
    dates = pd.bdate_range(start=start_date, periods=rows, freq="B")
    rng = np.random.default_rng(42)
    data = {}
    for ticker in tickers:
        returns = rng.normal(0.0005, 0.015, size=rows)
        data[ticker] = 100 * np.cumprod(1 + returns)
    df = pd.DataFrame(data, index=dates)
    df.index.name = "Date"
    return df


# --- calculate_sma tests ---

class TestCalculateSMA:
    def test_basic_200_day_sma(self):
        prices = _make_price_series(n=260)
        sma = calculate_sma(prices, window=200)

        # First 199 values should be NaN
        assert sma.iloc[:199].isna().all()
        # Value at index 199 onward should be valid
        assert sma.iloc[199:].notna().all()
        # SMA should be close to mean of the last 200 prices at the end
        expected = prices.iloc[-200:].mean()
        assert abs(sma.iloc[-1] - expected) < 0.01

    def test_sma_window_50(self):
        prices = _make_price_series(n=100)
        sma = calculate_sma(prices, window=50)
        assert sma.iloc[49:].notna().all()
        assert sma.iloc[:49].isna().all()

    def test_exact_window_size(self):
        """Price series length == window should still work."""
        prices = _make_price_series(n=200)
        sma = calculate_sma(prices, window=200)
        # Only the last value should be valid
        assert sma.notna().sum() == 1
        assert abs(sma.iloc[-1] - prices.mean()) < 0.01

    def test_insufficient_data_raises(self):
        prices = _make_price_series(n=100)
        with pytest.raises(ValueError, match="Insufficient data"):
            calculate_sma(prices, window=200)

    def test_empty_series_raises(self):
        with pytest.raises(ValueError, match="empty"):
            calculate_sma(pd.Series(dtype=float), window=200)

    def test_nan_handling(self):
        """NaN values in the series should be dropped before SMA calculation."""
        prices = _make_price_series(n=260)
        # Inject some NaNs in the middle
        prices.iloc[50:55] = np.nan
        clean_count = prices.dropna().shape[0]
        assert clean_count == 255  # 260 - 5

        sma = calculate_sma(prices, window=200)
        # Should still produce valid SMA from the clean data
        assert sma.notna().sum() > 0

    def test_sma_values_are_averages(self):
        """SMA at each point should equal the mean of the preceding window."""
        # Use a simple known series
        n = 210
        dates = pd.bdate_range("2025-01-01", periods=n)
        prices = pd.Series(range(1, n + 1), index=dates, dtype=float)

        sma = calculate_sma(prices, window=200)
        # SMA at index 199 should be mean(1..200)
        expected_at_199 = np.mean(range(1, 201))
        assert abs(sma.iloc[199] - expected_at_199) < 0.001

        # SMA at index 209 should be mean(11..210)
        expected_at_209 = np.mean(range(11, 211))
        assert abs(sma.iloc[209] - expected_at_209) < 0.001


# --- calculate_sma_for_tickers tests ---

class TestCalculateSMAForTickers:
    def test_multiple_tickers(self):
        df = _make_price_df(["SPY", "AAPL", "MSFT"], rows=260)
        sma_df = calculate_sma_for_tickers(df, window=200)

        assert set(sma_df.columns) == {"SPY", "AAPL", "MSFT"}
        # Each should have valid SMA from index 199 onward
        for col in sma_df.columns:
            assert sma_df[col].iloc[199:].notna().all()

    def test_specific_tickers(self):
        df = _make_price_df(["SPY", "AAPL", "MSFT"], rows=260)
        sma_df = calculate_sma_for_tickers(df, tickers=["SPY", "AAPL"], window=200)
        assert set(sma_df.columns) == {"SPY", "AAPL"}

    def test_skip_insufficient_data(self):
        """Tickers with too few data points should be excluded."""
        df = _make_price_df(["SPY", "AAPL"], rows=260)
        # Make AAPL have only 100 non-NaN values
        df.loc[df.index[:160], "AAPL"] = np.nan

        sma_df = calculate_sma_for_tickers(df, window=200)
        assert "SPY" in sma_df.columns
        assert "AAPL" not in sma_df.columns

    def test_missing_ticker_skipped(self):
        df = _make_price_df(["SPY"], rows=260)
        sma_df = calculate_sma_for_tickers(df, tickers=["SPY", "MISSING"], window=200)
        assert "SPY" in sma_df.columns
        assert "MISSING" not in sma_df.columns

    def test_empty_dataframe(self):
        result = calculate_sma_for_tickers(pd.DataFrame(), window=200)
        assert result.empty

    def test_all_insufficient(self):
        df = _make_price_df(["SPY"], rows=50)
        sma_df = calculate_sma_for_tickers(df, window=200)
        assert len(sma_df.columns) == 0


# --- detect_regime tests ---

class TestDetectRegime:
    def test_bullish_signal(self):
        result = detect_regime(
            current_price=450.0,
            sma_value=430.0,
            proxy_ticker="SPY",
            price_date="2026-03-28",
        )
        assert result.signal == RegimeSignal.BULLISH
        assert result.pct_above_sma > 0
        assert result.current_price == 450.0
        assert result.sma_value == 430.0

    def test_bearish_signal(self):
        result = detect_regime(
            current_price=400.0,
            sma_value=430.0,
            proxy_ticker="SPY",
            price_date="2026-03-28",
        )
        assert result.signal == RegimeSignal.BEARISH
        assert result.pct_above_sma < 0

    def test_exactly_at_sma_is_bullish(self):
        """Price exactly equal to SMA should be bullish (>= threshold)."""
        result = detect_regime(current_price=430.0, sma_value=430.0)
        assert result.signal == RegimeSignal.BULLISH
        assert result.pct_above_sma == 0.0

    def test_invalid_sma_returns_neutral(self):
        result = detect_regime(current_price=450.0, sma_value=0.0)
        assert result.signal == RegimeSignal.NEUTRAL

    def test_nan_sma_returns_neutral(self):
        result = detect_regime(current_price=450.0, sma_value=float("nan"))
        assert result.signal == RegimeSignal.NEUTRAL

    def test_pct_above_sma_calculation(self):
        result = detect_regime(current_price=500.0, sma_value=400.0)
        assert abs(result.pct_above_sma - 0.25) < 0.0001

    def test_to_dict(self):
        result = detect_regime(
            current_price=450.0,
            sma_value=430.0,
            proxy_ticker="SPY",
            price_date="2026-03-28",
        )
        d = result.to_dict()
        assert d["signal"] == "bullish"
        assert d["proxy_ticker"] == "SPY"
        assert "pct_above_sma" in d
        assert "price_date" in d


# --- check_market_regime (full pipeline) tests ---

class TestCheckMarketRegime:
    def test_with_pre_fetched_prices(self):
        """Pass pre-fetched price DataFrame — no API call needed."""
        prices = _make_price_df(["SPY"], rows=260)
        result = check_market_regime(
            proxy_ticker="SPY",
            prices_df=prices,
        )
        assert isinstance(result, MarketRegimeResult)
        assert result.signal in (RegimeSignal.BULLISH, RegimeSignal.BEARISH)
        assert result.current_price > 0
        assert result.sma_value > 0
        assert result.price_date != ""
        assert result.proxy_ticker == "SPY"

    def test_with_pre_fetched_prices_custom_proxy(self):
        prices = _make_price_df(["QQQ"], rows=260)
        result = check_market_regime(
            proxy_ticker="QQQ",
            prices_df=prices,
        )
        assert result.proxy_ticker == "QQQ"

    @patch("src.data.price_data.fetch_historical_prices")
    def test_fetches_prices_when_not_provided(self, mock_fetch):
        """Without pre-fetched data, should call fetch_historical_prices."""
        mock_fetch.return_value = _make_price_df(["SPY"], rows=260)

        result = check_market_regime(
            proxy_ticker="SPY",
            source="yfinance",
        )

        mock_fetch.assert_called_once()
        call_kwargs = mock_fetch.call_args[1]
        assert call_kwargs["tickers"] == ["SPY"]
        assert call_kwargs["lookback_days"] == SMA_LOOKBACK_CALENDAR_DAYS
        assert isinstance(result, MarketRegimeResult)

    @patch("src.data.price_data.fetch_historical_prices")
    def test_passes_alpaca_credentials(self, mock_fetch):
        mock_fetch.return_value = _make_price_df(["SPY"], rows=260)

        check_market_regime(
            proxy_ticker="SPY",
            source="alpaca",
            alpaca_key="test_key",
            alpaca_secret="test_secret",
        )

        call_kwargs = mock_fetch.call_args[1]
        assert call_kwargs["alpaca_key"] == "test_key"
        assert call_kwargs["alpaca_secret"] == "test_secret"
        assert call_kwargs["source"] == "alpaca"

    @patch("src.data.price_data.fetch_historical_prices")
    def test_fetch_failure_raises(self, mock_fetch):
        mock_fetch.return_value = pd.DataFrame()

        with pytest.raises(RuntimeError, match="Failed to fetch"):
            check_market_regime(proxy_ticker="SPY")

    def test_insufficient_data_raises(self):
        prices = _make_price_df(["SPY"], rows=100)
        with pytest.raises(ValueError, match="Insufficient"):
            check_market_regime(proxy_ticker="SPY", prices_df=prices)

    def test_proxy_not_in_dataframe_fetches(self):
        """If proxy_ticker not in pre-fetched df, should fetch it."""
        prices = _make_price_df(["AAPL"], rows=260)

        with patch("src.data.price_data.fetch_historical_prices") as mock_fetch:
            mock_fetch.return_value = _make_price_df(["SPY"], rows=260)
            result = check_market_regime(
                proxy_ticker="SPY",
                prices_df=prices,
            )
            mock_fetch.assert_called_once()

    def test_bullish_regime_with_uptrending_prices(self):
        """Strongly uptrending prices should produce bullish signal."""
        n = 260
        dates = pd.bdate_range("2025-01-01", periods=n)
        # Steadily increasing prices
        spy_prices = pd.Series(
            np.linspace(300, 500, n), index=dates, name="SPY"
        )
        df = pd.DataFrame({"SPY": spy_prices})

        result = check_market_regime(proxy_ticker="SPY", prices_df=df)
        assert result.signal == RegimeSignal.BULLISH
        assert result.pct_above_sma > 0

    def test_bearish_regime_with_downtrending_prices(self):
        """Strongly downtrending prices should produce bearish signal."""
        n = 260
        dates = pd.bdate_range("2025-01-01", periods=n)
        # Steadily decreasing prices
        spy_prices = pd.Series(
            np.linspace(500, 300, n), index=dates, name="SPY"
        )
        df = pd.DataFrame({"SPY": spy_prices})

        result = check_market_regime(proxy_ticker="SPY", prices_df=df)
        assert result.signal == RegimeSignal.BEARISH
        assert result.pct_above_sma < 0


# --- Constants tests ---

class TestConstants:
    def test_sma_window_is_200(self):
        assert SMA_WINDOW == 200

    def test_lookback_sufficient(self):
        """Lookback calendar days should provide enough trading days for SMA."""
        # ~300 calendar days ≈ ~210 trading days, which > 200
        assert SMA_LOOKBACK_CALENDAR_DAYS >= 280
