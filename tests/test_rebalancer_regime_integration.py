"""Tests for market regime filter integration in portfolio rebalancing.

Sub-AC 3 of AC 4: Verifies that the rebalancer correctly:
1. Moves to full cash when bear regime is detected
2. Resumes normal momentum allocation when bull regime is restored
3. Holds positions when regime is neutral (error fallback)
4. Handles transitions between regimes correctly
5. Records correct state for each regime action
"""

from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.data.market_regime import MarketRegimeResult, RegimeSignal
from src.strategy.allocation import AllocationResult, PositionTarget
from src.strategy.momentum import MomentumCandidate
from src.strategy.regime_filter import RegimeAction, RegimeFilterResult
from src.strategy.rebalancer import (
    RebalanceAction,
    RebalanceResult,
    _handle_bearish_regime,
    _handle_bullish_regime,
    _liquidate_all_positions,
    calculate_rebalance_orders,
    run_monthly_rebalance,
)
from src.trading.executor import ExecutionSummary, OrderResult, OrderStatus
from src.trading.rebalance_state import RebalanceState, RebalanceStatus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bullish_filter(price=450.0, sma=430.0):
    """Create a bullish regime filter result."""
    pct = (price / sma) - 1.0
    detail = MarketRegimeResult(
        current_price=price,
        sma_value=sma,
        signal=RegimeSignal.BULLISH,
        proxy_ticker="SPY",
        sma_window=200,
        pct_above_sma=round(pct, 4),
        price_date="2026-03-01",
    )
    return RegimeFilterResult(
        regime=RegimeSignal.BULLISH,
        action=RegimeAction.ALLOW_MOMENTUM,
        is_buying_allowed=True,
        message="Market BULLISH",
        regime_detail=detail,
    )


def _bearish_filter(price=380.0, sma=430.0):
    """Create a bearish regime filter result."""
    pct = (price / sma) - 1.0
    detail = MarketRegimeResult(
        current_price=price,
        sma_value=sma,
        signal=RegimeSignal.BEARISH,
        proxy_ticker="SPY",
        sma_window=200,
        pct_above_sma=round(pct, 4),
        price_date="2026-03-01",
    )
    return RegimeFilterResult(
        regime=RegimeSignal.BEARISH,
        action=RegimeAction.DEFENSIVE,
        is_buying_allowed=False,
        message="Market BEARISH",
        regime_detail=detail,
    )


def _neutral_filter():
    """Create a neutral regime filter result (error fallback)."""
    return RegimeFilterResult(
        regime=RegimeSignal.NEUTRAL,
        action=RegimeAction.HOLD,
        is_buying_allowed=False,
        message="Regime check failed. Holding current positions.",
    )


def _make_prices_df(symbols=None, rows=300, trend="up"):
    """Create a synthetic price DataFrame for momentum scoring."""
    if symbols is None:
        symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
                    "META", "TSLA", "JPM", "V", "UNH"]
    dates = pd.bdate_range("2025-01-01", periods=rows)
    data = {}
    for i, s in enumerate(symbols):
        np.random.seed(hash(s) % 2**31)
        base = 100 + i * 20
        if trend == "up":
            data[s] = base + np.cumsum(np.random.randn(rows) * 0.5 + 0.05)
        else:
            data[s] = base + np.cumsum(np.random.randn(rows) * 0.5 - 0.03)
    return pd.DataFrame(data, index=dates)


def _make_candidates(symbols=None):
    """Create mock momentum candidates."""
    if symbols is None:
        symbols = ["AAPL", "MSFT", "GOOGL"]
    return [
        MomentumCandidate(
            symbol=s,
            score=1.0 - i * 0.1,
            rank=i + 1,
            lookback_return=0.2 - i * 0.05,
        )
        for i, s in enumerate(symbols)
    ]


def _filled_summary(symbols, paper=True):
    """Create a fully filled ExecutionSummary."""
    orders = [
        OrderResult(
            symbol=s, side="sell", requested_shares=1.0, requested_dollars=100.0,
            status=OrderStatus.FILLED, filled_shares=1.0, filled_avg_price=100.0,
            filled_dollars=100.0,
        )
        for s in symbols
    ]
    return ExecutionSummary(
        orders=orders, is_paper=paper,
        started_at=datetime.now(), completed_at=datetime.now(),
    )


# ---------------------------------------------------------------------------
# 1. Bear regime: move to full cash
# ---------------------------------------------------------------------------


class TestBearishRegimeMoveToFullCash:
    """When bear regime is detected, all positions should be liquidated."""

    def test_bearish_liquidates_all_positions(self):
        """Bear regime should sell all held positions."""
        result = RebalanceResult(started_at=datetime.now())
        holdings = {"AAPL": 2.5, "MSFT": 1.0, "GOOGL": 0.5}
        prices = {"AAPL": 180.0, "MSFT": 420.0, "GOOGL": 170.0}

        with patch("src.strategy.rebalancer.execute_orders") as mock_exec:
            mock_exec.return_value = _filled_summary(list(holdings.keys()))

            updated = _handle_bearish_regime(
                result=result,
                current_holdings=holdings,
                current_prices=prices,
                paper=True,
                execute=True,
                check_market=False,
            )

        assert updated.action == RebalanceAction.MOVED_TO_CASH
        assert updated.orders_filled == 3
        assert updated.orders_failed == 0
        assert "liquidated" in updated.message.lower()

        # Verify all sell orders were created
        call_args = mock_exec.call_args
        orders = call_args[0][0]
        assert len(orders) == 3
        assert all(o["side"] == "sell" for o in orders)
        assert all(o["reason"] == "regime_defensive_liquidation" for o in orders)

    def test_bearish_already_in_cash_no_action(self):
        """If already in cash, bearish should report no action needed."""
        result = RebalanceResult(started_at=datetime.now())
        updated = _handle_bearish_regime(
            result=result,
            current_holdings={},
            current_prices={},
            paper=True,
            execute=True,
        )

        assert updated.action == RebalanceAction.MOVED_TO_CASH
        assert "already in cash" in updated.message.lower()
        assert updated.execution_summary is None

    def test_bearish_zero_share_positions_ignored(self):
        """Positions with zero shares should be ignored."""
        result = RebalanceResult(started_at=datetime.now())
        holdings = {"AAPL": 0.0, "MSFT": 0}

        updated = _handle_bearish_regime(
            result=result,
            current_holdings=holdings,
            current_prices={"AAPL": 180.0, "MSFT": 420.0},
            paper=True,
            execute=True,
        )

        assert updated.action == RebalanceAction.MOVED_TO_CASH
        assert "already in cash" in updated.message.lower()

    def test_bearish_partial_execution_failure(self):
        """Partial failure during liquidation should be reported."""
        result = RebalanceResult(started_at=datetime.now())
        holdings = {"AAPL": 2.0, "MSFT": 1.0}
        prices = {"AAPL": 180.0, "MSFT": 420.0}

        partial_summary = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=2.0,
                    requested_dollars=360.0, status=OrderStatus.FILLED,
                    filled_shares=2.0, filled_avg_price=180.0, filled_dollars=360.0,
                ),
                OrderResult(
                    symbol="MSFT", side="sell", requested_shares=1.0,
                    requested_dollars=420.0, status=OrderStatus.FAILED,
                    error_message="timeout",
                ),
            ],
            is_paper=True,
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

        with patch("src.strategy.rebalancer.execute_orders") as mock_exec:
            mock_exec.return_value = partial_summary

            updated = _handle_bearish_regime(
                result=result,
                current_holdings=holdings,
                current_prices=prices,
                paper=True,
                execute=True,
                check_market=False,
            )

        assert updated.action == RebalanceAction.MOVED_TO_CASH
        assert updated.orders_filled == 1
        assert updated.orders_failed == 1
        assert "failed" in updated.message.lower()

    def test_bearish_execution_crash(self):
        """Crash during liquidation should result in ERROR action."""
        result = RebalanceResult(started_at=datetime.now())
        holdings = {"AAPL": 2.0}
        prices = {"AAPL": 180.0}

        with patch("src.strategy.rebalancer.execute_orders") as mock_exec:
            mock_exec.side_effect = ConnectionError("Network failure")

            updated = _handle_bearish_regime(
                result=result,
                current_holdings=holdings,
                current_prices=prices,
                paper=True,
                execute=True,
                check_market=False,
            )

        assert updated.action == RebalanceAction.ERROR
        assert "liquidation failed" in updated.error_message.lower()

    def test_bearish_dry_run(self):
        """Dry run should not execute orders."""
        result = RebalanceResult(started_at=datetime.now())
        holdings = {"AAPL": 2.0, "MSFT": 1.0}
        prices = {"AAPL": 180.0, "MSFT": 420.0}

        updated = _handle_bearish_regime(
            result=result,
            current_holdings=holdings,
            current_prices=prices,
            paper=True,
            execute=False,
        )

        assert updated.action == RebalanceAction.MOVED_TO_CASH
        # No execution summary since we didn't execute
        assert updated.execution_summary is not None  # Still returns empty summary


# ---------------------------------------------------------------------------
# 2. Bull regime: normal momentum allocation
# ---------------------------------------------------------------------------


class TestBullishRegimeMomentumAllocation:
    """When bull regime is detected, normal momentum rebalancing should proceed."""

    @patch("src.strategy.rebalancer.execute_orders")
    def test_bullish_runs_full_pipeline(self, mock_exec):
        """Bull regime should score momentum, allocate, and execute."""
        mock_exec.return_value = _filled_summary(["AAPL", "MSFT", "GOOGL"])

        result = RebalanceResult(started_at=datetime.now())
        prices = _make_prices_df(["AAPL", "MSFT", "GOOGL"])
        regime_filter = _bullish_filter()

        updated = _handle_bullish_regime(
            result=result,
            regime_filter=regime_filter,
            prices=prices,
            universe_tickers=["AAPL", "MSFT", "GOOGL"],
            current_holdings={},
            current_prices={"AAPL": 185.0, "MSFT": 420.0, "GOOGL": 175.0},
            total_capital=3700.0,
            max_positions=3,
            paper=True,
            execute=True,
            check_market=False,
        )

        assert updated.action == RebalanceAction.REBALANCED
        assert len(updated.momentum_candidates) > 0
        assert updated.orders_filled > 0

    def test_bullish_with_existing_positions(self):
        """Bull regime should handle rebalancing existing positions."""
        result = RebalanceResult(started_at=datetime.now())
        prices = _make_prices_df(["AAPL", "MSFT", "GOOGL", "TSLA"])
        regime_filter = _bullish_filter()

        # Currently hold TSLA, momentum says switch to AAPL, MSFT, GOOGL
        current_holdings = {"TSLA": 2.0}
        current_prices = {"AAPL": 185.0, "MSFT": 420.0, "GOOGL": 175.0, "TSLA": 250.0}

        with patch("src.strategy.rebalancer.execute_orders") as mock_exec:
            mock_exec.return_value = ExecutionSummary(
                orders=[
                    OrderResult(symbol="TSLA", side="sell", requested_shares=2.0,
                                requested_dollars=500.0, status=OrderStatus.FILLED,
                                filled_shares=2.0, filled_avg_price=250.0, filled_dollars=500.0),
                    OrderResult(symbol="AAPL", side="buy", requested_shares=6.0,
                                requested_dollars=1110.0, status=OrderStatus.FILLED,
                                filled_shares=6.0, filled_avg_price=185.0, filled_dollars=1110.0),
                ],
                is_paper=True,
                started_at=datetime.now(),
                completed_at=datetime.now(),
            )

            updated = _handle_bullish_regime(
                result=result,
                regime_filter=regime_filter,
                prices=prices,
                universe_tickers=["AAPL", "MSFT", "GOOGL", "TSLA"],
                current_holdings=current_holdings,
                current_prices=current_prices,
                total_capital=3700.0,
                max_positions=3,
                paper=True,
                execute=True,
                check_market=False,
            )

        assert updated.action == RebalanceAction.REBALANCED
        # Should have exit orders for TSLA and buy orders for new picks
        assert len(updated.orders_generated) > 0

    def test_bullish_no_candidates_skips(self):
        """If no momentum candidates found, should skip."""
        result = RebalanceResult(started_at=datetime.now())
        # Very few data points -> no candidates
        prices = _make_prices_df(["AAPL"], rows=10)
        regime_filter = _bullish_filter()

        updated = _handle_bullish_regime(
            result=result,
            regime_filter=regime_filter,
            prices=prices,
            universe_tickers=["AAPL"],
            current_holdings={},
            current_prices={"AAPL": 185.0},
            total_capital=3700.0,
            paper=True,
            execute=True,
        )

        assert updated.action == RebalanceAction.SKIPPED
        assert "insufficient" in updated.message.lower() or "no momentum" in updated.message.lower()


# ---------------------------------------------------------------------------
# 3. Neutral regime: hold positions
# ---------------------------------------------------------------------------


class TestNeutralRegimeHold:
    """When regime is neutral (error fallback), hold current positions."""

    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_neutral_holds_positions(self, mock_filter):
        """Neutral regime should hold existing positions without action."""
        mock_filter.return_value = _neutral_filter()

        result = run_monthly_rebalance(
            current_holdings={"AAPL": 2.0},
            current_prices={"AAPL": 185.0},
            total_capital=3700.0,
            execute=False,
        )

        assert result.action == RebalanceAction.HELD
        assert result.orders_executed == 0

    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_neutral_no_orders_generated(self, mock_filter):
        """Neutral regime should generate zero orders."""
        mock_filter.return_value = _neutral_filter()

        result = run_monthly_rebalance(
            current_holdings={"AAPL": 2.0, "MSFT": 1.0},
            current_prices={"AAPL": 185.0, "MSFT": 420.0},
            total_capital=3700.0,
            execute=True,
        )

        assert result.action == RebalanceAction.HELD
        assert len(result.orders_generated) == 0


# ---------------------------------------------------------------------------
# 4. Full pipeline: run_monthly_rebalance with regime routing
# ---------------------------------------------------------------------------


class TestRunMonthlyRebalanceRegimeRouting:
    """Test the main entry point routes correctly based on regime."""

    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_bearish_routes_to_liquidation(self, mock_filter, mock_exec):
        """Bear market should route to full liquidation."""
        mock_filter.return_value = _bearish_filter()
        mock_exec.return_value = _filled_summary(["AAPL", "MSFT"])

        result = run_monthly_rebalance(
            current_holdings={"AAPL": 2.0, "MSFT": 1.0},
            current_prices={"AAPL": 185.0, "MSFT": 420.0},
            total_capital=3700.0,
            paper=True,
            execute=True,
            check_market=False,
        )

        assert result.action == RebalanceAction.MOVED_TO_CASH
        assert result.regime_filter.action == RegimeAction.DEFENSIVE
        # All positions should be sold
        call_args = mock_exec.call_args[0][0]
        assert all(o["side"] == "sell" for o in call_args)

    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_bullish_routes_to_momentum(self, mock_filter, mock_exec):
        """Bull market should route to momentum rebalancing."""
        mock_filter.return_value = _bullish_filter()
        mock_exec.return_value = _filled_summary(["AAPL", "MSFT", "GOOGL"])

        prices = _make_prices_df(["AAPL", "MSFT", "GOOGL"])

        result = run_monthly_rebalance(
            prices=prices,
            universe_tickers=["AAPL", "MSFT", "GOOGL"],
            current_holdings={},
            current_prices={"AAPL": 185.0, "MSFT": 420.0, "GOOGL": 175.0},
            total_capital=3700.0,
            max_positions=3,
            paper=True,
            execute=True,
            check_market=False,
        )

        assert result.action == RebalanceAction.REBALANCED
        assert result.regime_filter.action == RegimeAction.ALLOW_MOMENTUM
        assert len(result.momentum_candidates) > 0

    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_regime_error_defaults_to_hold(self, mock_filter):
        """If regime check fails internally, should hold (neutral)."""
        mock_filter.return_value = _neutral_filter()

        result = run_monthly_rebalance(
            current_holdings={"AAPL": 2.0},
            current_prices={"AAPL": 185.0},
            total_capital=3700.0,
        )

        assert result.action == RebalanceAction.HELD

    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_regime_filter_crash_returns_error(self, mock_filter):
        """If apply_regime_filter raises, should return ERROR."""
        mock_filter.side_effect = RuntimeError("SPY data fetch failed")

        result = run_monthly_rebalance(
            current_holdings={"AAPL": 2.0},
            current_prices={"AAPL": 185.0},
            total_capital=3700.0,
        )

        assert result.action == RebalanceAction.ERROR
        assert "regime filter failed" in result.error_message.lower()

    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_bullish_missing_prices_returns_error(self, mock_filter):
        """Bullish without prices should error."""
        mock_filter.return_value = _bullish_filter()

        result = run_monthly_rebalance(
            prices=None,  # Missing!
            universe_tickers=None,  # Missing!
            current_holdings={},
            current_prices={},
            total_capital=3700.0,
        )

        assert result.action == RebalanceAction.ERROR
        assert "missing" in result.error_message.lower()


# ---------------------------------------------------------------------------
# 5. State tracking per regime action
# ---------------------------------------------------------------------------


class TestRebalanceStateTracking:
    """Test that rebalance state is correctly recorded for each regime."""

    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_bearish_records_success_state(self, mock_filter, tmp_path):
        """Bear regime successful liquidation should record success."""
        mock_filter.return_value = _bearish_filter()
        state_file = str(tmp_path / "state.json")

        with patch("src.strategy.rebalancer.execute_orders") as mock_exec:
            mock_exec.return_value = _filled_summary(["AAPL"])

            result = run_monthly_rebalance(
                current_holdings={"AAPL": 2.0},
                current_prices={"AAPL": 185.0},
                total_capital=3700.0,
                paper=True,
                execute=True,
                check_market=False,
                rebalance_state_file=state_file,
            )

        assert result.action == RebalanceAction.MOVED_TO_CASH

        # Load state and verify
        from src.trading.rebalance_state import load_rebalance_state
        state = load_rebalance_state(state_file)
        assert state.consecutive_failures == 0

    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_neutral_records_success_state(self, mock_filter, tmp_path):
        """Neutral regime (hold) should record success."""
        mock_filter.return_value = _neutral_filter()
        state_file = str(tmp_path / "state.json")

        result = run_monthly_rebalance(
            current_holdings={"AAPL": 2.0},
            current_prices={"AAPL": 185.0},
            total_capital=3700.0,
            rebalance_state_file=state_file,
        )

        assert result.action == RebalanceAction.HELD

        from src.trading.rebalance_state import load_rebalance_state
        state = load_rebalance_state(state_file)
        assert state.consecutive_failures == 0


# ---------------------------------------------------------------------------
# 6. Regime transition scenarios
# ---------------------------------------------------------------------------


class TestRegimeTransitions:
    """Test transitions between bull and bear regimes."""

    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_bull_to_bear_transition(self, mock_filter, mock_exec):
        """Switching from bull to bear should liquidate all positions."""
        # Simulate: was in bull (holding positions), now bear detected
        mock_filter.return_value = _bearish_filter()
        mock_exec.return_value = _filled_summary(["AAPL", "MSFT", "GOOGL"])

        # Currently holding momentum positions from previous bull rebalance
        holdings = {"AAPL": 6.5, "MSFT": 2.9, "GOOGL": 7.0}
        prices = {"AAPL": 185.0, "MSFT": 420.0, "GOOGL": 175.0}

        result = run_monthly_rebalance(
            current_holdings=holdings,
            current_prices=prices,
            total_capital=3700.0,
            paper=True,
            execute=True,
            check_market=False,
        )

        assert result.action == RebalanceAction.MOVED_TO_CASH
        # All 3 positions should have sell orders
        call_args = mock_exec.call_args[0][0]
        sold_symbols = {o["symbol"] for o in call_args}
        assert sold_symbols == {"AAPL", "MSFT", "GOOGL"}

    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_bear_to_bull_transition(self, mock_filter, mock_exec):
        """Switching from bear to bull should re-enter with momentum picks."""
        mock_filter.return_value = _bullish_filter()
        mock_exec.return_value = _filled_summary(["AAPL", "MSFT", "GOOGL"])

        prices = _make_prices_df(["AAPL", "MSFT", "GOOGL"])

        # Coming from bear: no holdings (all cash)
        result = run_monthly_rebalance(
            prices=prices,
            universe_tickers=["AAPL", "MSFT", "GOOGL"],
            current_holdings={},  # Was in cash
            current_prices={"AAPL": 185.0, "MSFT": 420.0, "GOOGL": 175.0},
            total_capital=3700.0,
            max_positions=3,
            paper=True,
            execute=True,
            check_market=False,
        )

        assert result.action == RebalanceAction.REBALANCED
        assert len(result.momentum_candidates) > 0
        # Should have buy orders (entering from cash)
        buy_orders = [o for o in result.orders_generated if o.get("side") == "buy"]
        assert len(buy_orders) > 0

    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_bear_to_bear_stays_cash(self, mock_filter, mock_exec):
        """Consecutive bear months should remain in cash."""
        mock_filter.return_value = _bearish_filter()

        # Already in cash from previous bear month
        result = run_monthly_rebalance(
            current_holdings={},
            current_prices={},
            total_capital=3700.0,
            paper=True,
            execute=True,
        )

        assert result.action == RebalanceAction.MOVED_TO_CASH
        assert "already in cash" in result.message.lower()
        mock_exec.assert_not_called()


# ---------------------------------------------------------------------------
# 7. Order generation with exits
# ---------------------------------------------------------------------------


class TestCalculateRebalanceOrders:
    """Test order generation including position exits."""

    def test_orders_have_sells_before_buys(self):
        """Exit sells should come before new buys."""
        allocation = AllocationResult(
            positions=[
                PositionTarget(
                    symbol="MSFT", target_shares=3.0, target_dollars=1230.0,
                    current_shares=2.0, current_dollars=820.0, current_price=410.0,
                    delta_shares=1.0, delta_dollars=410.0, weight=0.5,
                ),
            ],
        )
        exits = [
            PositionTarget(
                symbol="TSLA", target_shares=0.0, target_dollars=0.0,
                current_shares=2.0, current_dollars=500.0, current_price=250.0,
                delta_shares=-2.0, delta_dollars=-500.0, weight=0.0,
            ),
        ]

        orders = calculate_rebalance_orders(allocation, exits)
        assert len(orders) == 2
        assert orders[0]["side"] == "sell"  # TSLA exit first
        assert orders[0]["symbol"] == "TSLA"
        assert orders[1]["side"] == "buy"   # MSFT buy second
        assert orders[1]["symbol"] == "MSFT"

    def test_empty_allocation_and_exits(self):
        """No positions and no exits should produce no orders."""
        allocation = AllocationResult()
        orders = calculate_rebalance_orders(allocation, [])
        assert orders == []
