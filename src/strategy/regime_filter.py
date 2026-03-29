"""Regime filter for momentum strategy.

Determines whether the momentum strategy should proceed with buying,
hold current positions, or go defensive based on the market regime
(bull vs bear) detected from SPY's 200-day SMA.

Usage:
    result = apply_regime_filter()
    if result.is_buying_allowed:
        # proceed with momentum rebalancing
    else:
        # skip new buys or liquidate depending on action
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import pandas as pd

from src.data.market_regime import (
    MarketRegimeResult,
    RegimeSignal,
    check_market_regime,
)

logger = logging.getLogger(__name__)


class RegimeAction(str, Enum):
    ALLOW_MOMENTUM = "allow_momentum"
    DEFENSIVE = "defensive"
    HOLD = "hold"


@dataclass
class RegimeFilterResult:
    """Result of applying the regime filter."""

    regime: RegimeSignal
    action: RegimeAction
    is_buying_allowed: bool = True
    message: str = ""
    regime_detail: Optional[MarketRegimeResult] = None

    def to_dict(self) -> dict:
        d = {
            "regime": self.regime.value,
            "action": self.action.value,
            "is_buying_allowed": self.is_buying_allowed,
            "message": self.message,
        }
        if self.regime_detail:
            d["regime_detail"] = self.regime_detail.to_dict()
        return d


def determine_action(signal: RegimeSignal) -> RegimeAction:
    """Map a regime signal to a strategy action.

    Args:
        signal: The detected market regime signal.

    Returns:
        RegimeAction indicating what the momentum strategy should do.

    Rules:
        - BULLISH  -> ALLOW_MOMENTUM (proceed with normal momentum buying)
        - BEARISH  -> DEFENSIVE (no new buys; may liquidate)
        - NEUTRAL  -> HOLD (keep existing positions, skip new buys)
    """
    if signal == RegimeSignal.BULLISH:
        return RegimeAction.ALLOW_MOMENTUM
    elif signal == RegimeSignal.BEARISH:
        return RegimeAction.DEFENSIVE
    else:
        return RegimeAction.HOLD


def apply_regime_filter(
    proxy_ticker: str = "SPY",
    sma_window: int = 200,
    end_date: Optional[str] = None,
    source: str = "auto",
    alpaca_key: Optional[str] = None,
    alpaca_secret: Optional[str] = None,
    prices_df: Optional[pd.DataFrame] = None,
) -> RegimeFilterResult:
    """Full pipeline: check market regime and return strategy filter result.

    This is the main entry point for the rebalancing pipeline to decide
    whether momentum buying should proceed.

    Args:
        proxy_ticker: Market proxy ticker (default "SPY").
        sma_window: SMA window in trading days (default 200).
        end_date: End date for price data (YYYY-MM-DD). Defaults to today.
        source: Data source — "alpaca", "yfinance", or "auto".
        alpaca_key: Alpaca API key (falls back to env var).
        alpaca_secret: Alpaca API secret (falls back to env var).
        prices_df: Optional pre-fetched price DataFrame with proxy_ticker column.

    Returns:
        RegimeFilterResult with action and buying decision.

    Raises:
        RuntimeError: If regime check fails and cannot be recovered.
    """
    try:
        regime_result = check_market_regime(
            proxy_ticker=proxy_ticker,
            sma_window=sma_window,
            end_date=end_date,
            source=source,
            alpaca_key=alpaca_key,
            alpaca_secret=alpaca_secret,
            prices_df=prices_df,
        )
    except Exception as e:
        logger.error("Regime check failed: %s — defaulting to HOLD", e)
        return RegimeFilterResult(
            regime=RegimeSignal.NEUTRAL,
            action=RegimeAction.HOLD,
            is_buying_allowed=False,
            message=f"Regime check failed: {e}. Holding current positions.",
        )

    action = determine_action(regime_result.signal)
    is_buying_allowed = action == RegimeAction.ALLOW_MOMENTUM

    pct_str = f"{abs(regime_result.pct_above_sma) * 100:.2f}%"
    direction = "above" if regime_result.pct_above_sma >= 0 else "below"

    if action == RegimeAction.ALLOW_MOMENTUM:
        message = (
            f"Market BULLISH: {proxy_ticker} is {pct_str} {direction} "
            f"{sma_window}-day SMA. Momentum buying allowed."
        )
    elif action == RegimeAction.DEFENSIVE:
        message = (
            f"Market BEARISH: {proxy_ticker} is {pct_str} {direction} "
            f"{sma_window}-day SMA. No new momentum buys — defensive posture."
        )
    else:
        message = (
            f"Market regime NEUTRAL for {proxy_ticker}. "
            f"Holding current positions, no new buys."
        )

    logger.info("Regime filter: %s → %s (buying=%s)", regime_result.signal.value, action.value, is_buying_allowed)

    return RegimeFilterResult(
        regime=regime_result.signal,
        action=action,
        is_buying_allowed=is_buying_allowed,
        message=message,
        regime_detail=regime_result,
    )
