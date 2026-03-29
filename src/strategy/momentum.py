"""Momentum scoring, ranking, and stock selection.

Calculates momentum scores for S&P 500 stocks and returns the top N
ranked candidates for portfolio inclusion.

Momentum formula:
    score = (P[t - skip] / P[t - lookback]) - 1.0

    - lookback_days: 252 trading days (~12 months)
    - skip_days: 21 trading days (~1 month) — avoids short-term reversal

Stocks are ranked by score (descending) and the top N are returned.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class MomentumCandidate:
    """A stock ranked by momentum score."""

    symbol: str
    score: float
    rank: int
    lookback_return: float = 0.0
    data_points: int = 0
    start_price: float = 0.0
    end_price: float = 0.0


@dataclass
class MomentumResult:
    """Result of momentum scoring for the full universe."""

    top_stocks: List[MomentumCandidate] = field(default_factory=list)
    all_scored: List[MomentumCandidate] = field(default_factory=list)
    universe_size: int = 0
    scored_count: int = 0
    skipped_symbols: List[str] = field(default_factory=list)
    calculated_at: str = ""
    lookback_days: int = 252
    skip_days: int = 21
    top_n: int = 10


def calculate_momentum_score(
    prices: pd.Series,
    lookback_days: int = 252,
    skip_days: int = 21,
) -> Optional[float]:
    """Calculate momentum score for a single stock.

    Uses trailing 12-month return, skipping the most recent month
    to avoid short-term mean-reversion effects.

    Args:
        prices: Series of daily close prices (chronological order).
        lookback_days: Number of trading days for the full lookback window.
        skip_days: Number of recent trading days to skip.

    Returns:
        Momentum score (return as decimal), or None if insufficient data.
    """
    clean = prices.dropna()

    if len(clean) < lookback_days:
        return None

    # End price: skip most recent `skip_days` trading days
    if len(clean) > skip_days:
        end_price = clean.iloc[-skip_days - 1]
    else:
        end_price = clean.iloc[-1]

    start_price = clean.iloc[-lookback_days]

    if start_price <= 0:
        return None

    return (end_price / start_price) - 1.0


def score_universe(
    prices: pd.DataFrame,
    universe: List[str],
    lookback_days: int = 252,
    skip_days: int = 21,
) -> List[MomentumCandidate]:
    """Calculate momentum scores for all stocks in the universe.

    Args:
        prices: DataFrame with DatetimeIndex, one column per ticker (close prices).
        universe: List of ticker symbols to score.
        lookback_days: Trading days for lookback period.
        skip_days: Recent trading days to skip (reversal avoidance).

    Returns:
        List of MomentumCandidate objects sorted by score (descending),
        with ranks assigned (1 = best).
    """
    candidates = []
    skipped = []

    for symbol in universe:
        if symbol not in prices.columns:
            skipped.append(symbol)
            continue

        series = prices[symbol].dropna()

        if len(series) < lookback_days:
            skipped.append(symbol)
            logger.debug(
                "Skipping %s: only %d data points (need %d)",
                symbol, len(series), lookback_days,
            )
            continue

        # Calculate prices used for the score
        if len(series) > skip_days:
            end_price = float(series.iloc[-skip_days - 1])
        else:
            end_price = float(series.iloc[-1])

        start_price = float(series.iloc[-lookback_days])

        if start_price <= 0:
            skipped.append(symbol)
            continue

        score = (end_price / start_price) - 1.0

        candidates.append(MomentumCandidate(
            symbol=symbol,
            score=score,
            rank=0,
            lookback_return=score,
            data_points=len(series),
            start_price=start_price,
            end_price=end_price,
        ))

    # Sort by score descending and assign ranks
    candidates.sort(key=lambda c: c.score, reverse=True)
    for i, c in enumerate(candidates):
        c.rank = i + 1

    logger.info(
        "Scored %d stocks, skipped %d (insufficient data or missing)",
        len(candidates),
        len(skipped),
    )

    return candidates


def select_top_momentum(
    prices: pd.DataFrame,
    universe: List[str],
    top_n: int = 10,
    lookback_days: int = 252,
    skip_days: int = 21,
) -> List[MomentumCandidate]:
    """Select top N momentum stocks from universe based on lookback return.

    Convenience wrapper around score_universe that returns only the top N.

    Args:
        prices: DataFrame with DatetimeIndex, one column per ticker (close prices).
        universe: List of ticker symbols.
        top_n: Number of top stocks to select.
        lookback_days: Trading days for lookback period.
        skip_days: Recent trading days to skip.

    Returns:
        List of top N MomentumCandidate objects (ranked 1..N).
    """
    all_scored = score_universe(
        prices=prices,
        universe=universe,
        lookback_days=lookback_days,
        skip_days=skip_days,
    )
    return all_scored[:top_n]


def rank_sp500_momentum(
    prices: pd.DataFrame,
    universe: List[str],
    top_n: int = 10,
    lookback_days: int = 252,
    skip_days: int = 21,
) -> MomentumResult:
    """Full momentum ranking pipeline for S&P 500 stocks.

    This is the main entry point for the momentum scoring system.
    It scores all stocks in the universe, ranks them, and returns
    a comprehensive result including the top picks and diagnostics.

    Args:
        prices: DataFrame with DatetimeIndex, one column per ticker (close prices).
        universe: List of S&P 500 ticker symbols.
        top_n: Number of top momentum stocks to select.
        lookback_days: Trading days for full lookback window (default 252 ≈ 12 months).
        skip_days: Recent trading days to skip (default 21 ≈ 1 month).

    Returns:
        MomentumResult with top stocks, all scored stocks, and diagnostics.
    """
    logger.info(
        "Running momentum ranking: universe=%d, top_n=%d, lookback=%d, skip=%d",
        len(universe), top_n, lookback_days, skip_days,
    )

    all_scored = score_universe(
        prices=prices,
        universe=universe,
        lookback_days=lookback_days,
        skip_days=skip_days,
    )

    # Identify skipped symbols
    scored_symbols = {c.symbol for c in all_scored}
    skipped = [s for s in universe if s not in scored_symbols]

    top_stocks = all_scored[:top_n]

    result = MomentumResult(
        top_stocks=top_stocks,
        all_scored=all_scored,
        universe_size=len(universe),
        scored_count=len(all_scored),
        skipped_symbols=skipped,
        calculated_at=datetime.now().isoformat(),
        lookback_days=lookback_days,
        skip_days=skip_days,
        top_n=top_n,
    )

    if top_stocks:
        logger.info(
            "Top %d momentum stocks: %s",
            len(top_stocks),
            ", ".join(f"{c.symbol}({c.score:+.1%})" for c in top_stocks),
        )
    else:
        logger.warning("No stocks scored — check price data availability")

    return result
