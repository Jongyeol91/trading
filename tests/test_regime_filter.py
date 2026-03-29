"""Tests for regime filter — strategy-level market regime filtering."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.data.market_regime import MarketRegimeResult, RegimeSignal
from src.strategy.regime_filter import (
    RegimeAction,
    RegimeFilterResult,
    apply_regime_filter,
    determine_action,
)


# --- Helpers ---

def _make_price_df(
    tickers: list[str],
    rows: int = 260,
    start_date: str = "2025-01-01",
    trend: str = "up",
) -> pd.DataFrame:
    """Create synthetic price DataFrame."""
    dates = pd.bdate_range(start=start_date, periods=rows, freq="B")
    data = {}
    for ticker in tickers:
        if trend == "up":
            data[ticker] = np.linspace(300, 500, rows)
        elif trend == "down":
            data[ticker] = np.linspace(500, 300, rows)
        else:
            rng = np.random.default_rng(42)
            data[ticker] = 400 + rng.normal(0, 5, rows).cumsum()
    return pd.DataFrame(data, index=dates)


# --- determine_action tests ---

class TestDetermineAction:
    def test_bullish_allows_momentum(self):
        assert determine_action(RegimeSignal.BULLISH) == RegimeAction.ALLOW_MOMENTUM

    def test_bearish_goes_defensive(self):
        assert determine_action(RegimeSignal.BEARISH) == RegimeAction.DEFENSIVE

    def test_neutral_holds(self):
        assert determine_action(RegimeSignal.NEUTRAL) == RegimeAction.HOLD


# --- RegimeFilterResult tests ---

class TestRegimeFilterResult:
    def test_to_dict_basic(self):
        result = RegimeFilterResult(
            regime=RegimeSignal.BULLISH,
            action=RegimeAction.ALLOW_MOMENTUM,
            is_buying_allowed=True,
            message="test",
        )
        d = result.to_dict()
        assert d["regime"] == "bullish"
        assert d["action"] == "allow_momentum"
        assert d["is_buying_allowed"] is True

    def test_to_dict_with_regime_detail(self):
        detail = MarketRegimeResult(
            current_price=450.0,
            sma_value=430.0,
            signal=RegimeSignal.BULLISH,
            proxy_ticker="SPY",
            sma_window=200,
            pct_above_sma=0.0465,
            price_date="2026-03-28",
        )
        result = RegimeFilterResult(
            regime=RegimeSignal.BULLISH,
            action=RegimeAction.ALLOW_MOMENTUM,
            is_buying_allowed=True,
            message="test",
            regime_detail=detail,
        )
        d = result.to_dict()
        assert "regime_detail" in d
        assert d["regime_detail"]["current_price"] == 450.0

    def test_to_dict_without_regime_detail(self):
        result = RegimeFilterResult(
            regime=RegimeSignal.BEARISH,
            action=RegimeAction.DEFENSIVE,
            is_buying_allowed=False,
            message="test",
        )
        d = result.to_dict()
        assert "regime_detail" not in d


# --- apply_regime_filter tests ---

class TestApplyRegimeFilter:
    def test_bullish_market_allows_buying(self):
        """Uptrending SPY should produce bullish signal and allow buying."""
        prices = _make_price_df(["SPY"], rows=260, trend="up")
        result = apply_regime_filter(proxy_ticker="SPY", prices_df=prices)

        assert result.regime == RegimeSignal.BULLISH
        assert result.action == RegimeAction.ALLOW_MOMENTUM
        assert result.is_buying_allowed is True
        assert "BULLISH" in result.message
        assert result.regime_detail is not None
        assert result.regime_detail.pct_above_sma > 0

    def test_bearish_market_blocks_buying(self):
        """Downtrending SPY should produce bearish signal and block buying."""
        prices = _make_price_df(["SPY"], rows=260, trend="down")
        result = apply_regime_filter(proxy_ticker="SPY", prices_df=prices)

        assert result.regime == RegimeSignal.BEARISH
        assert result.action == RegimeAction.DEFENSIVE
        assert result.is_buying_allowed is False
        assert "BEARISH" in result.message

    def test_failure_defaults_to_hold(self):
        """If regime check fails, should return HOLD with buying blocked."""
        with patch("src.strategy.regime_filter.check_market_regime") as mock:
            mock.side_effect = RuntimeError("API down")
            result = apply_regime_filter(proxy_ticker="SPY")

        assert result.regime == RegimeSignal.NEUTRAL
        assert result.action == RegimeAction.HOLD
        assert result.is_buying_allowed is False
        assert "failed" in result.message.lower()

    def test_passes_parameters_through(self):
        """Parameters should be forwarded to check_market_regime."""
        with patch("src.strategy.regime_filter.check_market_regime") as mock:
            mock.return_value = MarketRegimeResult(
                current_price=450.0,
                sma_value=430.0,
                signal=RegimeSignal.BULLISH,
                pct_above_sma=0.0465,
                price_date="2026-03-28",
            )
            apply_regime_filter(
                proxy_ticker="QQQ",
                sma_window=100,
                end_date="2026-03-28",
                source="yfinance",
                alpaca_key="key",
                alpaca_secret="secret",
            )

            call_kwargs = mock.call_args[1]
            assert call_kwargs["proxy_ticker"] == "QQQ"
            assert call_kwargs["sma_window"] == 100
            assert call_kwargs["end_date"] == "2026-03-28"
            assert call_kwargs["source"] == "yfinance"
            assert call_kwargs["alpaca_key"] == "key"
            assert call_kwargs["alpaca_secret"] == "secret"

    def test_custom_proxy_ticker(self):
        prices = _make_price_df(["QQQ"], rows=260, trend="up")
        result = apply_regime_filter(proxy_ticker="QQQ", prices_df=prices)
        assert result.regime_detail.proxy_ticker == "QQQ"

    def test_result_contains_regime_detail(self):
        prices = _make_price_df(["SPY"], rows=260, trend="up")
        result = apply_regime_filter(proxy_ticker="SPY", prices_df=prices)

        assert result.regime_detail is not None
        assert result.regime_detail.current_price > 0
        assert result.regime_detail.sma_value > 0
        assert result.regime_detail.price_date != ""
