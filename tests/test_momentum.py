"""Tests for momentum scoring and ranking functions."""

import numpy as np
import pandas as pd
import pytest

from src.strategy.momentum import (
    MomentumCandidate,
    MomentumResult,
    calculate_momentum_score,
    rank_sp500_momentum,
    score_universe,
    select_top_momentum,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_price_df(
    tickers: list[str],
    n_days: int = 300,
    base_prices: dict[str, float] | None = None,
    daily_returns: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Create a synthetic price DataFrame for testing.

    Each ticker starts at its base_price and compounds at the given daily return.
    """
    base_prices = base_prices or {}
    daily_returns = daily_returns or {}
    dates = pd.bdate_range(end=pd.Timestamp.now(), periods=n_days)
    data = {}
    for ticker in tickers:
        base = base_prices.get(ticker, 100.0)
        daily_ret = daily_returns.get(ticker, 0.001)
        prices = [base]
        for _ in range(n_days - 1):
            prices.append(prices[-1] * (1 + daily_ret))
        data[ticker] = prices
    return pd.DataFrame(data, index=dates)


# ---------------------------------------------------------------------------
# Tests: calculate_momentum_score
# ---------------------------------------------------------------------------

class TestCalculateMomentumScore:
    def test_basic_uptrend(self):
        """Positive return should give positive score."""
        prices = pd.Series([100.0] + [100.0 + i * 0.5 for i in range(1, 260)])
        score = calculate_momentum_score(prices, lookback_days=252, skip_days=21)
        assert score is not None
        assert score > 0

    def test_basic_downtrend(self):
        """Negative return should give negative score."""
        prices = pd.Series([200.0] + [200.0 - i * 0.3 for i in range(1, 260)])
        score = calculate_momentum_score(prices, lookback_days=252, skip_days=21)
        assert score is not None
        assert score < 0

    def test_insufficient_data_returns_none(self):
        """Should return None when there isn't enough data."""
        prices = pd.Series([100.0] * 50)
        score = calculate_momentum_score(prices, lookback_days=252)
        assert score is None

    def test_zero_start_price_returns_none(self):
        """Zero start price should return None to avoid division by zero."""
        # Put zero at the position that will be used as start_price (iloc[-252])
        prices_list = [100.0] * 260
        prices_list[260 - 252] = 0.0  # index 8 = iloc[-252]
        prices = pd.Series(prices_list)
        score = calculate_momentum_score(prices, lookback_days=252)
        assert score is None

    def test_flat_prices_zero_score(self):
        """Flat prices should give approximately zero score."""
        prices = pd.Series([100.0] * 300)
        score = calculate_momentum_score(prices, lookback_days=252, skip_days=21)
        assert score is not None
        assert abs(score) < 1e-10

    def test_skip_days_effect(self):
        """Skip days should ignore the most recent period."""
        # Create prices that crash in the last 21 days
        prices_list = [100.0 + i * 0.5 for i in range(260)]
        # Last 21 days: crash
        for i in range(21):
            prices_list.append(prices_list[-1] * 0.95)

        prices = pd.Series(prices_list)
        score_with_skip = calculate_momentum_score(prices, lookback_days=252, skip_days=21)
        score_no_skip = calculate_momentum_score(prices, lookback_days=252, skip_days=0)

        # With skip should be higher since it misses the crash
        assert score_with_skip is not None
        assert score_no_skip is not None
        assert score_with_skip > score_no_skip

    def test_handles_nan_values(self):
        """Should handle NaN values in the price series."""
        prices_list = [100.0 + i * 0.5 for i in range(260)]
        prices_list[50] = np.nan
        prices_list[100] = np.nan
        prices = pd.Series(prices_list)
        score = calculate_momentum_score(prices, lookback_days=252)
        assert score is not None


# ---------------------------------------------------------------------------
# Tests: score_universe
# ---------------------------------------------------------------------------

class TestScoreUniverse:
    def test_scores_all_valid_stocks(self):
        """Should score all stocks with sufficient data."""
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
        df = _make_price_df(tickers, n_days=300)
        candidates = score_universe(df, tickers)
        assert len(candidates) == 5
        # All should have ranks assigned
        ranks = [c.rank for c in candidates]
        assert sorted(ranks) == [1, 2, 3, 4, 5]

    def test_ranking_order_by_score(self):
        """Higher momentum stocks should rank higher."""
        tickers = ["SLOW", "MEDIUM", "FAST"]
        daily_returns = {"SLOW": 0.0005, "MEDIUM": 0.001, "FAST": 0.002}
        df = _make_price_df(tickers, n_days=300, daily_returns=daily_returns)

        candidates = score_universe(df, tickers)

        assert candidates[0].symbol == "FAST"
        assert candidates[1].symbol == "MEDIUM"
        assert candidates[2].symbol == "SLOW"
        assert candidates[0].rank == 1
        assert candidates[1].rank == 2
        assert candidates[2].rank == 3

    def test_skips_missing_tickers(self):
        """Should skip tickers not present in the price DataFrame."""
        df = _make_price_df(["AAPL", "MSFT"], n_days=300)
        candidates = score_universe(df, ["AAPL", "MSFT", "MISSING"])
        assert len(candidates) == 2
        symbols = {c.symbol for c in candidates}
        assert "MISSING" not in symbols

    def test_skips_insufficient_data(self):
        """Should skip tickers with insufficient price history."""
        tickers = ["ENOUGH", "SHORT"]
        df = _make_price_df(["ENOUGH"], n_days=300)
        # Add SHORT with only 50 data points
        short_dates = df.index[-50:]
        df["SHORT"] = np.nan
        df.loc[short_dates, "SHORT"] = [100.0 + i for i in range(50)]

        candidates = score_universe(df, tickers, lookback_days=252)
        assert len(candidates) == 1
        assert candidates[0].symbol == "ENOUGH"

    def test_empty_universe(self):
        """Should return empty list for empty universe."""
        df = _make_price_df(["AAPL"], n_days=300)
        candidates = score_universe(df, [])
        assert candidates == []

    def test_empty_prices(self):
        """Should return empty list for empty price DataFrame."""
        df = pd.DataFrame()
        candidates = score_universe(df, ["AAPL", "MSFT"])
        assert candidates == []

    def test_candidate_fields_populated(self):
        """Each candidate should have all fields properly populated."""
        df = _make_price_df(["AAPL"], n_days=300, daily_returns={"AAPL": 0.001})
        candidates = score_universe(df, ["AAPL"])
        assert len(candidates) == 1
        c = candidates[0]
        assert c.symbol == "AAPL"
        assert c.rank == 1
        assert c.score > 0
        assert c.lookback_return == c.score
        assert c.data_points == 300
        assert c.start_price > 0
        assert c.end_price > 0


# ---------------------------------------------------------------------------
# Tests: select_top_momentum
# ---------------------------------------------------------------------------

class TestSelectTopMomentum:
    def test_returns_top_n(self):
        """Should return exactly top_n stocks."""
        tickers = [f"STK{i}" for i in range(20)]
        daily_rets = {t: 0.0001 * (i + 1) for i, t in enumerate(tickers)}
        df = _make_price_df(tickers, n_days=300, daily_returns=daily_rets)

        top = select_top_momentum(df, tickers, top_n=10)
        assert len(top) == 10
        # Top should be highest momentum
        assert top[0].symbol == "STK19"  # highest daily return
        assert top[0].rank == 1

    def test_returns_all_when_fewer_than_n(self):
        """Should return all stocks when universe < top_n."""
        tickers = ["A", "B", "C"]
        df = _make_price_df(tickers, n_days=300)
        top = select_top_momentum(df, tickers, top_n=10)
        assert len(top) == 3

    def test_ranks_are_contiguous(self):
        """Ranks should be 1, 2, ..., N."""
        tickers = [f"S{i}" for i in range(15)]
        daily_rets = {t: 0.0001 * (i + 1) for i, t in enumerate(tickers)}
        df = _make_price_df(tickers, n_days=300, daily_returns=daily_rets)
        top = select_top_momentum(df, tickers, top_n=5)
        assert [c.rank for c in top] == [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Tests: rank_sp500_momentum
# ---------------------------------------------------------------------------

class TestRankSP500Momentum:
    def test_full_pipeline(self):
        """Full pipeline should return MomentumResult with all fields."""
        tickers = [f"STK{i}" for i in range(30)]
        daily_rets = {t: 0.0001 * (i + 1) for i, t in enumerate(tickers)}
        df = _make_price_df(tickers, n_days=300, daily_returns=daily_rets)

        result = rank_sp500_momentum(df, tickers, top_n=10)

        assert isinstance(result, MomentumResult)
        assert len(result.top_stocks) == 10
        assert len(result.all_scored) == 30
        assert result.universe_size == 30
        assert result.scored_count == 30
        assert result.skipped_symbols == []
        assert result.top_n == 10
        assert result.lookback_days == 252
        assert result.skip_days == 21
        assert result.calculated_at != ""

    def test_top_stocks_are_best(self):
        """Top stocks should be the highest scoring."""
        tickers = ["LOW", "MID", "HIGH"]
        daily_rets = {"LOW": 0.0001, "MID": 0.001, "HIGH": 0.003}
        df = _make_price_df(tickers, n_days=300, daily_returns=daily_rets)

        result = rank_sp500_momentum(df, tickers, top_n=2)

        assert len(result.top_stocks) == 2
        assert result.top_stocks[0].symbol == "HIGH"
        assert result.top_stocks[1].symbol == "MID"

    def test_skipped_symbols_tracked(self):
        """Should track which symbols were skipped."""
        df = _make_price_df(["AAPL"], n_days=300)
        result = rank_sp500_momentum(df, ["AAPL", "MISSING1", "MISSING2"], top_n=10)

        assert len(result.top_stocks) == 1
        assert result.scored_count == 1
        assert set(result.skipped_symbols) == {"MISSING1", "MISSING2"}

    def test_custom_parameters(self):
        """Should respect custom lookback and skip parameters."""
        tickers = [f"S{i}" for i in range(5)]
        df = _make_price_df(tickers, n_days=200)

        result = rank_sp500_momentum(
            df, tickers,
            top_n=3,
            lookback_days=100,
            skip_days=10,
        )

        assert len(result.top_stocks) == 3
        assert result.lookback_days == 100
        assert result.skip_days == 10

    def test_empty_universe_handled(self):
        """Should handle empty universe gracefully."""
        df = pd.DataFrame()
        result = rank_sp500_momentum(df, [], top_n=10)

        assert result.top_stocks == []
        assert result.scored_count == 0
        assert result.universe_size == 0

    def test_all_scored_contains_full_rankings(self):
        """all_scored should contain every successfully scored stock."""
        tickers = [f"T{i}" for i in range(50)]
        daily_rets = {t: 0.0001 * (i + 1) for i, t in enumerate(tickers)}
        df = _make_price_df(tickers, n_days=300, daily_returns=daily_rets)

        result = rank_sp500_momentum(df, tickers, top_n=10)

        assert len(result.all_scored) == 50
        # All ranks should be unique 1..50
        ranks = sorted(c.rank for c in result.all_scored)
        assert ranks == list(range(1, 51))


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_negative_momentum_stocks_ranked(self):
        """Stocks with negative momentum should still be ranked."""
        tickers = ["UP", "DOWN"]
        daily_rets = {"UP": 0.002, "DOWN": -0.002}
        df = _make_price_df(tickers, n_days=300, daily_returns=daily_rets)

        candidates = score_universe(df, tickers)
        assert len(candidates) == 2
        assert candidates[0].symbol == "UP"
        assert candidates[0].score > 0
        assert candidates[1].symbol == "DOWN"
        assert candidates[1].score < 0

    def test_identical_scores_handled(self):
        """Stocks with identical scores should all get unique ranks."""
        tickers = ["A", "B", "C"]
        # Same daily return for all
        daily_rets = {"A": 0.001, "B": 0.001, "C": 0.001}
        df = _make_price_df(tickers, n_days=300, daily_returns=daily_rets)

        candidates = score_universe(df, tickers)
        assert len(candidates) == 3
        ranks = sorted(c.rank for c in candidates)
        assert ranks == [1, 2, 3]

    def test_large_universe(self):
        """Should handle a large universe efficiently."""
        n = 500
        tickers = [f"STK{i:04d}" for i in range(n)]
        daily_rets = {t: 0.0001 * (i + 1) / n for i, t in enumerate(tickers)}
        df = _make_price_df(tickers, n_days=260, daily_returns=daily_rets)

        result = rank_sp500_momentum(df, tickers, top_n=10)
        assert len(result.top_stocks) == 10
        assert result.scored_count == n
        # Top stock should be the one with highest return
        assert result.top_stocks[0].symbol == f"STK{n-1:04d}"
