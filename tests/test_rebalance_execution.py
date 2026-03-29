"""Tests for core rebalancing execution logic.

Sub-AC 3 of AC 7: Validates the core pipeline that:
1. Calculates target positions from momentum candidates via equal-weight allocation
2. Generates orders (sells-before-buys) with correct quantities
3. Submits orders via Alpaca API with fractional share support
4. Handles the full rebalance execution flow end-to-end

Test categories:
1. Target position calculation accuracy (equal weight with $3,700 capital)
2. Order generation from targets (exits + rebalance deltas, sell-before-buy ordering)
3. Order quantities match calculated targets
4. Fractional share precision through execution path
5. End-to-end: momentum candidates -> allocation -> orders -> execution
6. Edge cases: all-new positions, full rotation, partial rotation, already-at-target
"""

from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.strategy.allocation import (
    AllocationResult,
    PositionTarget,
    calculate_equal_weight_allocation,
    calculate_exit_positions,
)
from src.strategy.momentum import MomentumCandidate
from src.strategy.rebalancer import (
    RebalanceAction,
    RebalanceResult,
    _handle_bullish_regime,
    calculate_rebalance_orders,
    run_monthly_rebalance,
)
from src.strategy.regime_filter import RegimeAction, RegimeFilterResult
from src.data.market_regime import MarketRegimeResult, RegimeSignal
from src.trading.executor import (
    ExecutionSummary,
    OrderResult,
    OrderStatus,
    execute_orders,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CAPITAL = 3700.0
CASH_BUFFER_PCT = 0.01
NUM_POSITIONS = 10

# Realistic prices for top momentum stocks
REALISTIC_PRICES = {
    "NVDA": 950.00,
    "META": 520.00,
    "AAPL": 185.00,
    "MSFT": 420.00,
    "GOOGL": 175.00,
    "AMZN": 195.00,
    "LLY": 780.00,
    "AVGO": 1650.00,
    "JPM": 210.00,
    "V": 285.00,
}

REALISTIC_SYMBOLS = list(REALISTIC_PRICES.keys())


def _bullish_filter():
    detail = MarketRegimeResult(
        current_price=450.0, sma_value=430.0,
        signal=RegimeSignal.BULLISH, proxy_ticker="SPY",
        sma_window=200, pct_above_sma=0.0465, price_date="2026-03-01",
    )
    return RegimeFilterResult(
        regime=RegimeSignal.BULLISH,
        action=RegimeAction.ALLOW_MOMENTUM,
        is_buying_allowed=True,
        message="Market BULLISH",
        regime_detail=detail,
    )


def _make_prices_df(symbols=None, rows=300):
    """Create synthetic price data with enough history for momentum scoring."""
    if symbols is None:
        symbols = REALISTIC_SYMBOLS
    dates = pd.bdate_range("2025-01-01", periods=rows)
    data = {}
    for i, s in enumerate(symbols):
        np.random.seed(hash(s) % 2**31)
        base = 100 + i * 20
        data[s] = base + np.cumsum(np.random.randn(rows) * 0.5 + 0.05)
    return pd.DataFrame(data, index=dates)


def _make_filled_execution(orders_list, paper=True):
    """Create ExecutionSummary where all orders are filled."""
    results = []
    for o in orders_list:
        symbol = o.get("symbol", "")
        side = o.get("side", "buy")
        qty = o.get("qty", 0.0)
        notional = o.get("notional", 0.0)
        price = notional / qty if qty > 0 else 100.0
        results.append(OrderResult(
            symbol=symbol, side=side,
            requested_shares=qty, requested_dollars=notional,
            reason=o.get("reason", ""),
            status=OrderStatus.FILLED,
            filled_shares=qty, filled_avg_price=price,
            filled_dollars=notional,
            order_id=f"order-{symbol}-{side}",
        ))
    return ExecutionSummary(
        orders=results, is_paper=paper,
        started_at=datetime.now(), completed_at=datetime.now(),
    )


# ---------------------------------------------------------------------------
# 1. Target position calculation accuracy
# ---------------------------------------------------------------------------


class TestTargetPositionCalculation:
    """Verify equal-weight allocation produces correct targets for $3,700."""

    def test_ten_stocks_equal_weight_at_3700(self):
        """10 stocks should each get ~$366.30 (= $3,700 * 0.99 / 10)."""
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS,
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        investable = CAPITAL * (1 - CASH_BUFFER_PCT)
        per_stock = investable / NUM_POSITIONS

        assert alloc.num_positions == NUM_POSITIONS
        assert abs(alloc.investable_capital - investable) < 0.01
        assert alloc.target_weight_per_stock == pytest.approx(0.1, abs=0.001)

        # Each position target should be close to per_stock
        for pos in alloc.positions:
            assert abs(pos.target_dollars - per_stock) < 2.0  # rounding tolerance
            assert pos.weight == pytest.approx(0.1, abs=0.001)

    def test_allocated_capital_within_investable(self):
        """Allocated capital should not exceed investable capital."""
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS,
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        assert alloc.allocated_capital <= alloc.investable_capital
        assert alloc.cash_reserve == pytest.approx(CAPITAL * CASH_BUFFER_PCT, abs=0.01)

    def test_fractional_shares_for_expensive_stock(self):
        """Expensive stocks like AVGO ($1650) should get fractional shares."""
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS,
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        avgo = next(p for p in alloc.positions if p.symbol == "AVGO")
        # $366.30 / $1650 = ~0.222 shares
        assert avgo.target_shares < 1.0
        assert avgo.target_shares > 0.1
        assert avgo.target_shares == pytest.approx(0.222, abs=0.01)

    def test_cheap_stock_gets_more_shares(self):
        """Cheaper stocks like GOOGL ($175) should get more shares."""
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS,
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        googl = next(p for p in alloc.positions if p.symbol == "GOOGL")
        # $366.30 / $175 = ~2.093 shares
        assert googl.target_shares > 2.0
        assert googl.target_shares == pytest.approx(2.093, abs=0.01)

    def test_fresh_allocation_all_positions_are_buys(self):
        """With no current holdings, all positions should be buys."""
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS,
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            current_holdings={},
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        for pos in alloc.positions:
            assert pos.side == "buy"
            assert pos.delta_shares > 0


# ---------------------------------------------------------------------------
# 2. Order generation from allocation + exits
# ---------------------------------------------------------------------------


class TestOrderGeneration:
    """Verify order generation produces correct sell-before-buy sequence."""

    def test_fresh_portfolio_generates_all_buy_orders(self):
        """Starting from cash, all orders should be buys."""
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS[:5],
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            current_holdings={},
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        orders = calculate_rebalance_orders(alloc, exit_positions=[])

        assert len(orders) == 5
        assert all(o["side"] == "buy" for o in orders)
        assert all(o["reason"] == "new_position" for o in orders)

    def test_full_rotation_generates_sells_then_buys(self):
        """Rotating from old stocks to new should have sells first."""
        old_symbols = ["XOM", "CVX", "COP"]
        new_symbols = ["NVDA", "META", "AAPL"]
        all_prices = {**REALISTIC_PRICES, "XOM": 110.0, "CVX": 155.0, "COP": 120.0}

        old_holdings = {"XOM": 3.3, "CVX": 2.4, "COP": 3.0}

        alloc = calculate_equal_weight_allocation(
            symbols=new_symbols,
            total_capital=CAPITAL,
            current_prices=all_prices,
            current_holdings=old_holdings,
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        exit_positions = calculate_exit_positions(
            symbols_to_exit=old_symbols,
            current_prices=all_prices,
            current_holdings=old_holdings,
        )

        orders = calculate_rebalance_orders(alloc, exit_positions)

        # Find the boundary between sells and buys
        sell_orders = [o for o in orders if o["side"] == "sell"]
        buy_orders = [o for o in orders if o["side"] == "buy"]

        assert len(sell_orders) == 3  # exit old stocks
        assert len(buy_orders) == 3  # enter new stocks

        # Sells must come before buys in the list
        sell_indices = [i for i, o in enumerate(orders) if o["side"] == "sell"]
        buy_indices = [i for i, o in enumerate(orders) if o["side"] == "buy"]
        assert max(sell_indices) < min(buy_indices)

    def test_partial_rotation_exits_and_rebalances(self):
        """Some stocks stay, some exit, some enter."""
        # Currently hold AAPL, MSFT, GOOGL
        # New target: AAPL, MSFT, NVDA (GOOGL exits, NVDA enters)
        current_holdings = {"AAPL": 2.0, "MSFT": 0.9, "GOOGL": 2.1}
        target_symbols = ["AAPL", "MSFT", "NVDA"]

        alloc = calculate_equal_weight_allocation(
            symbols=target_symbols,
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            current_holdings=current_holdings,
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        symbols_to_exit = ["GOOGL"]  # leaving top N
        exit_positions = calculate_exit_positions(
            symbols_to_exit=symbols_to_exit,
            current_prices=REALISTIC_PRICES,
            current_holdings=current_holdings,
        )

        orders = calculate_rebalance_orders(alloc, exit_positions)

        # GOOGL should be an exit sell
        googl_sells = [o for o in orders if o["symbol"] == "GOOGL" and o["side"] == "sell"]
        assert len(googl_sells) == 1
        assert googl_sells[0]["reason"] == "exit_position"
        assert googl_sells[0]["qty"] == 2.1

        # NVDA should be a new buy
        nvda_buys = [o for o in orders if o["symbol"] == "NVDA" and o["side"] == "buy"]
        assert len(nvda_buys) == 1
        assert nvda_buys[0]["reason"] == "new_position"

    def test_already_at_target_generates_no_orders(self):
        """If portfolio matches target, no orders should be generated."""
        # Calculate target allocation
        alloc = calculate_equal_weight_allocation(
            symbols=["AAPL", "MSFT"],
            total_capital=CAPITAL,
            current_prices={"AAPL": 185.0, "MSFT": 420.0},
            current_holdings={},
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        # Now create allocation where holdings == targets
        holdings = {p.symbol: p.target_shares for p in alloc.positions}
        alloc2 = calculate_equal_weight_allocation(
            symbols=["AAPL", "MSFT"],
            total_capital=CAPITAL,
            current_prices={"AAPL": 185.0, "MSFT": 420.0},
            current_holdings=holdings,
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        orders = calculate_rebalance_orders(alloc2, exit_positions=[])
        assert len(orders) == 0

    def test_exit_positions_have_correct_quantities(self):
        """Exit positions should sell the exact number of held shares."""
        holdings = {"OLD1": 5.123456, "OLD2": 0.789012}
        prices = {"OLD1": 100.0, "OLD2": 200.0}

        exits = calculate_exit_positions(
            symbols_to_exit=["OLD1", "OLD2"],
            current_prices=prices,
            current_holdings=holdings,
        )

        assert len(exits) == 2
        old1 = next(e for e in exits if e.symbol == "OLD1")
        assert old1.abs_delta_shares == pytest.approx(5.123456, abs=1e-6)
        assert old1.target_shares == 0.0

        old2 = next(e for e in exits if e.symbol == "OLD2")
        assert old2.abs_delta_shares == pytest.approx(0.789012, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Order quantities match calculated targets
# ---------------------------------------------------------------------------


class TestOrderQuantityAccuracy:
    """Verify order quantities precisely match allocation deltas."""

    def test_buy_qty_matches_delta(self):
        """Buy order qty should match the allocation delta_shares."""
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS[:3],
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            current_holdings={},
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        orders = calculate_rebalance_orders(alloc, exit_positions=[])

        for order in orders:
            pos = next(p for p in alloc.positions if p.symbol == order["symbol"])
            assert order["qty"] == pytest.approx(pos.abs_delta_shares, abs=1e-6)
            assert order["notional"] == pytest.approx(pos.abs_delta_dollars, abs=0.01)

    def test_sell_qty_matches_delta_for_rebalance(self):
        """Sell order qty for overweight positions matches delta."""
        # AAPL overweight: hold 10 shares, target ~2 shares
        alloc = calculate_equal_weight_allocation(
            symbols=["AAPL", "MSFT"],
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            current_holdings={"AAPL": 10.0, "MSFT": 0.0},
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        orders = calculate_rebalance_orders(alloc, exit_positions=[])

        aapl_order = next(o for o in orders if o["symbol"] == "AAPL")
        aapl_pos = next(p for p in alloc.positions if p.symbol == "AAPL")

        assert aapl_order["side"] == "sell"
        assert aapl_order["reason"] == "rebalance_reduce"
        assert aapl_order["qty"] == pytest.approx(aapl_pos.abs_delta_shares, abs=1e-6)

    def test_order_notional_matches_delta_dollars(self):
        """Order notional values should match the delta_dollars from allocation."""
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS[:5],
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            current_holdings={},
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        orders = calculate_rebalance_orders(alloc, exit_positions=[])

        for order in orders:
            pos = next(p for p in alloc.positions if p.symbol == order["symbol"])
            assert order["notional"] == pytest.approx(pos.abs_delta_dollars, abs=0.01)


# ---------------------------------------------------------------------------
# 4. Fractional share precision through execution
# ---------------------------------------------------------------------------


class TestFractionalShareExecution:
    """Verify fractional shares are preserved through the execution pipeline."""

    @patch("src.trading.executor._get_alpaca_client")
    @patch("src.trading.executor._wait_for_fill")
    @patch("src.trading.executor._submit_fractional_order")
    def test_fractional_shares_submitted_to_alpaca(
        self, mock_submit, mock_wait, mock_get_client
    ):
        """Fractional share quantities should be passed to Alpaca API."""
        mock_get_client.return_value = MagicMock()

        submitted_qtys = []

        def capture_submit(client, symbol, qty, side):
            submitted_qtys.append((symbol, qty, side))
            return OrderResult(
                symbol=symbol, side=side, requested_shares=qty,
                requested_dollars=0, status=OrderStatus.FILLED,
                filled_shares=qty, filled_avg_price=100.0,
                order_id=f"order-{symbol}",
            )

        mock_submit.side_effect = capture_submit
        mock_wait.side_effect = lambda c, r, **kw: r

        orders = [
            {"symbol": "AVGO", "side": "buy", "qty": 0.221818, "notional": 366.0},
            {"symbol": "GOOGL", "side": "buy", "qty": 2.093143, "notional": 366.0},
        ]

        summary = execute_orders(orders, paper=True, check_market=False)

        assert len(submitted_qtys) == 2
        # Fractional quantities preserved
        assert submitted_qtys[0] == ("AVGO", 0.221818, "buy")
        assert submitted_qtys[1] == ("GOOGL", 2.093143, "buy")
        assert summary.all_successful

    @patch("src.trading.executor._get_alpaca_client")
    @patch("src.trading.executor._wait_for_fill")
    @patch("src.trading.executor._submit_fractional_order")
    def test_exit_shares_match_exactly(
        self, mock_submit, mock_wait, mock_get_client
    ):
        """When exiting a position, the exact share count must be sold."""
        mock_get_client.return_value = MagicMock()

        submitted = []

        def capture(client, symbol, qty, side):
            submitted.append({"symbol": symbol, "qty": qty, "side": side})
            return OrderResult(
                symbol=symbol, side=side, requested_shares=qty,
                requested_dollars=0, status=OrderStatus.FILLED,
                filled_shares=qty, filled_avg_price=100.0,
                order_id=f"order-{symbol}",
            )

        mock_submit.side_effect = capture
        mock_wait.side_effect = lambda c, r, **kw: r

        # Exit a position with precise fractional shares
        orders = [
            {"symbol": "TSLA", "side": "sell", "qty": 1.456789, "notional": 364.20},
        ]

        summary = execute_orders(orders, paper=True, check_market=False)
        assert submitted[0]["qty"] == 1.456789
        assert summary.filled_orders[0].filled_shares == 1.456789


# ---------------------------------------------------------------------------
# 5. End-to-end: momentum -> allocation -> orders -> execution
# ---------------------------------------------------------------------------


class TestEndToEndRebalanceExecution:
    """Full pipeline from momentum candidates to executed orders."""

    @patch("src.strategy.rebalancer.execute_orders")
    def test_fresh_portfolio_full_pipeline(self, mock_exec):
        """Starting from cash, full pipeline should buy top 10 momentum stocks."""
        prices_df = _make_prices_df()
        regime_filter = _bullish_filter()

        # Capture the orders passed to execute_orders
        captured_orders = []

        def capture_exec(orders, paper=True, check_market=True):
            captured_orders.extend(orders)
            return _make_filled_execution(orders, paper)

        mock_exec.side_effect = capture_exec

        result = RebalanceResult(started_at=datetime.now())
        updated = _handle_bullish_regime(
            result=result,
            regime_filter=regime_filter,
            prices=prices_df,
            universe_tickers=REALISTIC_SYMBOLS,
            current_holdings={},
            current_prices=REALISTIC_PRICES,
            total_capital=CAPITAL,
            max_positions=NUM_POSITIONS,
            paper=True,
            execute=True,
            check_market=False,
        )

        assert updated.action == RebalanceAction.REBALANCED
        assert len(updated.momentum_candidates) == NUM_POSITIONS

        # All orders should be buys (fresh portfolio)
        assert all(o["side"] == "buy" for o in captured_orders)
        assert len(captured_orders) == NUM_POSITIONS

        # Total ordered dollars should be close to investable capital
        total_ordered = sum(o["notional"] for o in captured_orders)
        investable = CAPITAL * (1 - CASH_BUFFER_PCT)
        assert total_ordered == pytest.approx(investable, abs=5.0)

    @patch("src.strategy.rebalancer.execute_orders")
    def test_portfolio_rotation_full_pipeline(self, mock_exec):
        """Rotating some stocks should generate correct sell-then-buy orders."""
        prices_df = _make_prices_df()
        regime_filter = _bullish_filter()

        captured_orders = []

        def capture_exec(orders, paper=True, check_market=True):
            captured_orders.extend(orders)
            return _make_filled_execution(orders, paper)

        mock_exec.side_effect = capture_exec

        # Currently hold 5 stocks, some will be replaced by momentum
        result = RebalanceResult(started_at=datetime.now())
        updated = _handle_bullish_regime(
            result=result,
            regime_filter=regime_filter,
            prices=prices_df,
            universe_tickers=REALISTIC_SYMBOLS,
            current_holdings={"NVDA": 0.385, "META": 0.704},
            current_prices=REALISTIC_PRICES,
            total_capital=CAPITAL,
            max_positions=NUM_POSITIONS,
            paper=True,
            execute=True,
            check_market=False,
        )

        assert updated.action == RebalanceAction.REBALANCED
        assert updated.orders_filled > 0

    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_run_monthly_rebalance_full_flow(self, mock_filter, mock_exec):
        """run_monthly_rebalance should execute the complete pipeline."""
        mock_filter.return_value = _bullish_filter()

        captured_orders = []

        def capture_exec(orders, paper=True, check_market=True):
            captured_orders.extend(orders)
            return _make_filled_execution(orders, paper)

        mock_exec.side_effect = capture_exec

        prices_df = _make_prices_df()

        result = run_monthly_rebalance(
            prices=prices_df,
            universe_tickers=REALISTIC_SYMBOLS,
            current_holdings={},
            current_prices=REALISTIC_PRICES,
            total_capital=CAPITAL,
            max_positions=NUM_POSITIONS,
            paper=True,
            execute=True,
            check_market=False,
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        assert result.action == RebalanceAction.REBALANCED
        assert result.orders_filled == NUM_POSITIONS
        assert result.orders_failed == 0
        assert result.total_capital == CAPITAL
        assert len(result.momentum_candidates) == NUM_POSITIONS
        assert result.allocation is not None
        assert result.execution_summary is not None
        assert result.execution_summary.all_successful

        # Verify all buy orders have correct structure
        for order in captured_orders:
            assert "symbol" in order
            assert "side" in order
            assert "qty" in order
            assert "notional" in order
            assert "reason" in order
            assert order["qty"] > 0
            assert order["notional"] > 0

    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_dry_run_generates_orders_without_execution(self, mock_filter, mock_exec):
        """Dry run should generate orders but not call execute_orders."""
        mock_filter.return_value = _bullish_filter()

        prices_df = _make_prices_df()

        result = run_monthly_rebalance(
            prices=prices_df,
            universe_tickers=REALISTIC_SYMBOLS,
            current_holdings={},
            current_prices=REALISTIC_PRICES,
            total_capital=CAPITAL,
            max_positions=NUM_POSITIONS,
            paper=True,
            execute=False,  # Dry run
            check_market=False,
        )

        assert result.action == RebalanceAction.REBALANCED
        assert "dry run" in result.message.lower()
        assert len(result.orders_generated) == NUM_POSITIONS
        assert result.execution_summary is None
        mock_exec.assert_not_called()


# ---------------------------------------------------------------------------
# 6. Edge cases
# ---------------------------------------------------------------------------


class TestRebalanceExecutionEdgeCases:
    """Edge cases for the rebalancing execution path."""

    def test_single_stock_allocation(self):
        """With max_positions=1, should allocate all investable to one stock."""
        alloc = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=CAPITAL,
            current_prices={"AAPL": 185.0},
            current_holdings={},
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        investable = CAPITAL * (1 - CASH_BUFFER_PCT)
        assert alloc.num_positions == 1
        assert alloc.positions[0].target_dollars == pytest.approx(investable, abs=2.0)

        orders = calculate_rebalance_orders(alloc, exit_positions=[])
        assert len(orders) == 1
        assert orders[0]["side"] == "buy"

    def test_overweight_position_generates_sell(self):
        """If a stock is heavily overweight, a sell order is generated."""
        # Hold 20 shares of AAPL (~$3,700) but target is only ~$366
        alloc = calculate_equal_weight_allocation(
            symbols=REALISTIC_SYMBOLS,
            total_capital=CAPITAL,
            current_prices=REALISTIC_PRICES,
            current_holdings={"AAPL": 20.0},
            cash_buffer_pct=CASH_BUFFER_PCT,
        )

        aapl = next(p for p in alloc.positions if p.symbol == "AAPL")
        assert aapl.side == "sell"
        assert aapl.abs_delta_shares > 15.0

    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_partial_execution_failure_tracked(self, mock_filter, mock_exec):
        """If some orders fail, result should track filled vs failed."""
        mock_filter.return_value = _bullish_filter()

        # 2 filled, 1 failed
        summary = ExecutionSummary(
            orders=[
                OrderResult("AAPL", "buy", 2.0, 370.0, status=OrderStatus.FILLED,
                            filled_shares=2.0, filled_avg_price=185.0, filled_dollars=370.0),
                OrderResult("MSFT", "buy", 0.9, 370.0, status=OrderStatus.FILLED,
                            filled_shares=0.9, filled_avg_price=420.0, filled_dollars=378.0),
                OrderResult("NVDA", "buy", 0.4, 370.0, status=OrderStatus.FAILED,
                            error_message="insufficient buying power"),
            ],
            is_paper=True,
            started_at=datetime.now(), completed_at=datetime.now(),
        )
        mock_exec.return_value = summary

        prices_df = _make_prices_df(["AAPL", "MSFT", "NVDA"])

        result = run_monthly_rebalance(
            prices=prices_df,
            universe_tickers=["AAPL", "MSFT", "NVDA"],
            current_holdings={},
            current_prices={"AAPL": 185.0, "MSFT": 420.0, "NVDA": 950.0},
            total_capital=CAPITAL,
            max_positions=3,
            paper=True,
            execute=True,
            check_market=False,
        )

        assert result.action == RebalanceAction.REBALANCED
        assert result.orders_filled == 2
        assert result.orders_failed == 1
        assert "failed" in result.message.lower()

    def test_rebalance_result_to_dict_complete(self):
        """RebalanceResult.to_dict() should include all execution fields."""
        result = RebalanceResult(
            action=RebalanceAction.REBALANCED,
            orders_generated=[{"symbol": "AAPL", "side": "buy"}],
            orders_executed=1,
            orders_filled=1,
            orders_failed=0,
            total_capital=CAPITAL,
            message="Rebalanced: 1/1 orders filled",
            started_at=datetime(2026, 3, 1, 10, 0),
            completed_at=datetime(2026, 3, 1, 10, 0, 30),
        )

        d = result.to_dict()
        assert d["action"] == "rebalanced"
        assert d["orders_generated"] == 1
        assert d["orders_executed"] == 1
        assert d["orders_filled"] == 1
        assert d["orders_failed"] == 0
        assert d["total_capital"] == CAPITAL
        assert d["duration_seconds"] == 30.0
