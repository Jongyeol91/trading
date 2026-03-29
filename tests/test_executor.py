"""Tests for order execution engine."""

import os
import time
from dataclasses import dataclass
from datetime import datetime
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from src.trading.executor import (
    OrderStatus,
    OrderResult,
    ExecutionSummary,
    execute_orders,
    execute_rebalance_orders,
    execute_stop_loss_sells,
    is_market_open,
    _get_alpaca_client,
    _submit_fractional_order,
    _wait_for_fill,
    MIN_ORDER_NOTIONAL,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_env(monkeypatch):
    """Set Alpaca API keys in environment."""
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")


@pytest.fixture
def mock_client():
    """Create a mock TradingClient."""
    client = MagicMock()
    # Market is open by default
    clock = MagicMock()
    clock.is_open = True
    client.get_clock.return_value = clock
    return client


@pytest.fixture
def sample_orders():
    """Sample order dicts for testing."""
    return [
        {"symbol": "AAPL", "side": "buy", "qty": 1.5, "notional": 250.00, "reason": "rebalance"},
        {"symbol": "MSFT", "side": "buy", "qty": 0.8, "notional": 300.00, "reason": "rebalance"},
        {"symbol": "GOOGL", "side": "sell", "qty": 0.5, "notional": 70.00, "reason": "rebalance"},
    ]


def _make_filled_alpaca_order(order_id="abc123", symbol="AAPL", qty=1.5, avg_price=166.67):
    """Create a mock Alpaca order object in filled state."""
    order = MagicMock()
    order.id = order_id
    order.status = "filled"
    order.filled_qty = str(qty)
    order.filled_avg_price = str(avg_price)
    order.symbol = symbol
    return order


def _make_pending_alpaca_order(order_id="abc123", symbol="AAPL"):
    """Create a mock Alpaca order object in pending state."""
    order = MagicMock()
    order.id = order_id
    order.status = "pending_new"
    order.filled_qty = "0"
    order.filled_avg_price = "0"
    order.symbol = symbol
    return order


# ---------------------------------------------------------------------------
# OrderResult and ExecutionSummary dataclass tests
# ---------------------------------------------------------------------------

class TestOrderResult:
    def test_default_values(self):
        r = OrderResult(symbol="AAPL", side="buy", requested_shares=1.0, requested_dollars=100.0)
        assert r.status == OrderStatus.PENDING
        assert r.filled_shares is None
        assert r.order_id is None

    def test_with_fill_data(self):
        r = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5, requested_dollars=250.0,
            status=OrderStatus.FILLED, filled_shares=1.5, filled_avg_price=166.67,
            filled_dollars=250.01, order_id="abc123",
        )
        assert r.status == OrderStatus.FILLED
        assert r.filled_shares == 1.5


class TestExecutionSummary:
    def test_empty_summary(self):
        s = ExecutionSummary()
        assert s.filled_orders == []
        assert s.failed_orders == []
        assert not s.all_successful

    def test_all_filled(self):
        s = ExecutionSummary(orders=[
            OrderResult("AAPL", "buy", 1.0, 100.0, status=OrderStatus.FILLED),
            OrderResult("MSFT", "buy", 1.0, 100.0, status=OrderStatus.FILLED),
        ])
        assert s.all_successful
        assert len(s.filled_orders) == 2
        assert len(s.failed_orders) == 0

    def test_mixed_results(self):
        s = ExecutionSummary(orders=[
            OrderResult("AAPL", "buy", 1.0, 100.0, status=OrderStatus.FILLED),
            OrderResult("MSFT", "buy", 1.0, 100.0, status=OrderStatus.FAILED),
        ])
        assert not s.all_successful
        assert len(s.filled_orders) == 1
        assert len(s.failed_orders) == 1

    def test_duration(self):
        now = datetime.now()
        s = ExecutionSummary(
            started_at=datetime(2024, 1, 1, 10, 0, 0),
            completed_at=datetime(2024, 1, 1, 10, 0, 30),
        )
        assert s.duration_seconds == 30.0


# ---------------------------------------------------------------------------
# Client creation tests
# ---------------------------------------------------------------------------

class TestGetAlpacaClient:
    def test_missing_credentials(self, monkeypatch):
        monkeypatch.delenv("ALPACA_API_KEY", raising=False)
        monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
        with pytest.raises(ValueError, match="ALPACA_API_KEY"):
            _get_alpaca_client()

    @patch("src.trading.executor.TradingClient", create=True)
    def test_creates_paper_client(self, mock_tc_class, mock_env):
        # Patch the import inside the function
        with patch("alpaca.trading.client.TradingClient") as mock_cls:
            mock_cls.return_value = MagicMock()
            client = _get_alpaca_client(paper=True)
            mock_cls.assert_called_once_with("test-key", "test-secret", paper=True)

    @patch("alpaca.trading.client.TradingClient")
    def test_creates_live_client(self, mock_cls, mock_env):
        mock_cls.return_value = MagicMock()
        client = _get_alpaca_client(paper=False)
        mock_cls.assert_called_once_with("test-key", "test-secret", paper=False)


# ---------------------------------------------------------------------------
# Market hours check
# ---------------------------------------------------------------------------

class TestIsMarketOpen:
    def test_market_open(self, mock_client):
        assert is_market_open(client=mock_client)

    def test_market_closed(self, mock_client):
        mock_client.get_clock.return_value.is_open = False
        assert not is_market_open(client=mock_client)


# ---------------------------------------------------------------------------
# Submit fractional order
# ---------------------------------------------------------------------------

class TestSubmitFractionalOrder:
    @patch("src.trading.executor.MarketOrderRequest", create=True)
    def test_successful_submission(self, mock_req_cls, mock_client):
        with patch("alpaca.trading.requests.MarketOrderRequest") as mock_req:
            with patch("alpaca.trading.enums.OrderSide") as mock_side:
                with patch("alpaca.trading.enums.TimeInForce") as mock_tif:
                    mock_side.BUY = "buy"
                    mock_tif.DAY = "day"
                    mock_order = MagicMock()
                    mock_order.id = "order-123"
                    mock_order.status = "accepted"
                    mock_client.submit_order.return_value = mock_order

                    result = _submit_fractional_order(mock_client, "AAPL", 1.5, "buy")

                    assert result.status == OrderStatus.PENDING
                    assert result.order_id == "order-123"
                    assert result.symbol == "AAPL"
                    assert result.side == "buy"
                    assert result.requested_shares == 1.5

    def test_submission_failure(self, mock_client):
        mock_client.submit_order.side_effect = Exception("Insufficient funds")
        with patch("alpaca.trading.requests.MarketOrderRequest"):
            with patch("alpaca.trading.enums.OrderSide") as mock_side:
                with patch("alpaca.trading.enums.TimeInForce") as mock_tif:
                    mock_side.BUY = "buy"
                    mock_tif.DAY = "day"
                    result = _submit_fractional_order(mock_client, "AAPL", 1.5, "buy")
                    assert result.status == OrderStatus.FAILED
                    assert "Insufficient funds" in result.error_message


# ---------------------------------------------------------------------------
# Wait for fill
# ---------------------------------------------------------------------------

class TestWaitForFill:
    def test_immediate_fill(self, mock_client):
        """Order that is already filled when first polled."""
        filled_order = _make_filled_alpaca_order()
        mock_client.get_order_by_id.return_value = filled_order

        result = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5,
            requested_dollars=250.0, status=OrderStatus.PENDING,
            order_id="abc123",
        )
        result = _wait_for_fill(mock_client, result, timeout=5, poll_interval=0.1)

        assert result.status == OrderStatus.FILLED
        assert result.filled_shares == 1.5
        assert result.filled_avg_price == 166.67

    def test_rejected_order(self, mock_client):
        """Order that gets rejected."""
        rejected = MagicMock()
        rejected.status = "rejected"
        rejected.filled_qty = "0"
        rejected.filled_avg_price = "0"
        mock_client.get_order_by_id.return_value = rejected

        result = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5,
            requested_dollars=250.0, status=OrderStatus.PENDING,
            order_id="abc123",
        )
        result = _wait_for_fill(mock_client, result, timeout=5, poll_interval=0.1)
        assert result.status == OrderStatus.FAILED
        assert "rejected" in result.error_message

    def test_cancelled_order(self, mock_client):
        cancelled = MagicMock()
        cancelled.status = "cancelled"
        cancelled.filled_qty = "0"
        cancelled.filled_avg_price = "0"
        mock_client.get_order_by_id.return_value = cancelled

        result = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5,
            requested_dollars=250.0, status=OrderStatus.PENDING,
            order_id="abc123",
        )
        result = _wait_for_fill(mock_client, result, timeout=5, poll_interval=0.1)
        assert result.status == OrderStatus.FAILED

    def test_timeout_no_fill(self, mock_client):
        """Order that never fills within timeout."""
        pending = _make_pending_alpaca_order()
        mock_client.get_order_by_id.return_value = pending

        result = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5,
            requested_dollars=250.0, status=OrderStatus.PENDING,
            order_id="abc123",
        )
        result = _wait_for_fill(mock_client, result, timeout=0.3, poll_interval=0.1)
        assert result.status == OrderStatus.FAILED
        assert "Timed out" in result.error_message

    def test_already_failed(self, mock_client):
        """Skips polling for already-failed orders."""
        result = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5,
            requested_dollars=250.0, status=OrderStatus.FAILED,
            error_message="Already failed",
        )
        result = _wait_for_fill(mock_client, result)
        assert result.status == OrderStatus.FAILED
        mock_client.get_order_by_id.assert_not_called()

    def test_poll_error_resilience(self, mock_client):
        """Handles transient polling errors gracefully."""
        filled_order = _make_filled_alpaca_order()
        mock_client.get_order_by_id.side_effect = [
            Exception("Network error"),
            filled_order,
        ]

        result = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5,
            requested_dollars=250.0, status=OrderStatus.PENDING,
            order_id="abc123",
        )
        result = _wait_for_fill(mock_client, result, timeout=5, poll_interval=0.1)
        assert result.status == OrderStatus.FILLED


# ---------------------------------------------------------------------------
# Execute orders (integration-level with mocked client)
# ---------------------------------------------------------------------------

class TestExecuteOrders:
    def test_empty_orders(self, mock_env):
        summary = execute_orders([], paper=True, check_market=False)
        assert len(summary.orders) == 0
        assert summary.completed_at is not None

    def test_missing_credentials(self, monkeypatch):
        monkeypatch.delenv("ALPACA_API_KEY", raising=False)
        monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
        orders = [{"symbol": "AAPL", "side": "buy", "qty": 1.0, "notional": 100.0}]
        summary = execute_orders(orders, paper=True, check_market=False)
        assert len(summary.failed_orders) == 1
        assert "API client error" in summary.failed_orders[0].error_message

    @patch("src.trading.executor._get_alpaca_client")
    @patch("src.trading.executor._wait_for_fill")
    @patch("src.trading.executor._submit_fractional_order")
    def test_successful_buy_orders(self, mock_submit, mock_wait, mock_get_client, mock_env):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        filled_result = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5,
            requested_dollars=250.0, status=OrderStatus.FILLED,
            filled_shares=1.5, filled_avg_price=166.67,
            order_id="abc123",
        )
        mock_submit.return_value = OrderResult(
            symbol="AAPL", side="buy", requested_shares=1.5,
            requested_dollars=0, status=OrderStatus.PENDING,
            order_id="abc123",
        )
        mock_wait.return_value = filled_result

        orders = [{"symbol": "AAPL", "side": "buy", "qty": 1.5, "notional": 250.0}]
        summary = execute_orders(orders, paper=True, check_market=False)

        assert len(summary.orders) == 1
        assert summary.orders[0].status == OrderStatus.FILLED

    @patch("src.trading.executor._get_alpaca_client")
    def test_market_closed_rejects_all(self, mock_get_client, mock_env):
        mock_client = MagicMock()
        mock_client.get_clock.return_value.is_open = False
        mock_get_client.return_value = mock_client

        orders = [
            {"symbol": "AAPL", "side": "buy", "qty": 1.5, "notional": 250.0},
            {"symbol": "MSFT", "side": "buy", "qty": 0.8, "notional": 300.0},
        ]
        summary = execute_orders(orders, paper=True, check_market=True)

        assert len(summary.failed_orders) == 2
        for o in summary.failed_orders:
            assert "Market is closed" in o.error_message

    @patch("src.trading.executor._get_alpaca_client")
    def test_sells_before_buys_ordering(self, mock_get_client, mock_env, sample_orders):
        """Verify sells are executed before buys."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        execution_order = []

        def mock_submit(client, symbol, qty, side):
            execution_order.append((symbol, side))
            return OrderResult(
                symbol=symbol, side=side, requested_shares=qty,
                requested_dollars=0, status=OrderStatus.FILLED,
                filled_shares=qty, filled_avg_price=100.0,
                order_id=f"order-{symbol}",
            )

        with patch("src.trading.executor._submit_fractional_order", side_effect=mock_submit):
            with patch("src.trading.executor._wait_for_fill", side_effect=lambda c, r, **kw: r):
                summary = execute_orders(sample_orders, paper=True, check_market=False)

        # GOOGL sell should come first
        assert execution_order[0] == ("GOOGL", "sell")
        # Then buys
        assert all(side == "buy" for _, side in execution_order[1:])

    def test_dust_order_skipped(self, mock_env):
        """Orders below minimum notional are skipped."""
        with patch("src.trading.executor._get_alpaca_client") as mock_get:
            mock_get.return_value = MagicMock()
            orders = [{"symbol": "AAPL", "side": "buy", "qty": 0.001, "notional": 0.50}]
            summary = execute_orders(orders, paper=True, check_market=False)
            assert summary.orders[0].status == OrderStatus.CANCELLED
            assert "minimum" in summary.orders[0].error_message.lower()

    def test_zero_qty_skipped(self, mock_env):
        with patch("src.trading.executor._get_alpaca_client") as mock_get:
            mock_get.return_value = MagicMock()
            orders = [{"symbol": "AAPL", "side": "buy", "qty": 0, "notional": 100.0}]
            summary = execute_orders(orders, paper=True, check_market=False)
            assert summary.orders[0].status == OrderStatus.CANCELLED

    @patch("src.trading.executor._get_alpaca_client")
    @patch("src.trading.executor._submit_fractional_order")
    def test_retry_on_failure(self, mock_submit, mock_get_client, mock_env):
        """Test that transient failures trigger retries."""
        mock_get_client.return_value = MagicMock()

        # First attempt fails, second succeeds
        mock_submit.side_effect = [
            OrderResult(
                symbol="AAPL", side="buy", requested_shares=1.5,
                requested_dollars=0, status=OrderStatus.FAILED,
                error_message="Transient error",
            ),
            OrderResult(
                symbol="AAPL", side="buy", requested_shares=1.5,
                requested_dollars=0, status=OrderStatus.FILLED,
                filled_shares=1.5, filled_avg_price=166.67,
                order_id="retry-123",
            ),
        ]

        with patch("src.trading.executor._wait_for_fill", side_effect=lambda c, r, **kw: r):
            orders = [{"symbol": "AAPL", "side": "buy", "qty": 1.5, "notional": 250.0}]
            summary = execute_orders(orders, paper=True, check_market=False)

        assert mock_submit.call_count == 2
        assert summary.orders[0].status == OrderStatus.FILLED


# ---------------------------------------------------------------------------
# Execute rebalance orders
# ---------------------------------------------------------------------------

class TestExecuteRebalanceOrders:
    @patch("src.trading.executor.execute_orders")
    def test_converts_allocation_to_orders(self, mock_execute):
        """AllocationResult positions are converted to order dicts."""
        mock_execute.return_value = ExecutionSummary()

        # Create mock AllocationResult
        mock_pos_buy = MagicMock()
        mock_pos_buy.symbol = "AAPL"
        mock_pos_buy.side = "buy"
        mock_pos_buy.abs_delta_shares = 1.5
        mock_pos_buy.abs_delta_dollars = 250.0

        mock_pos_sell = MagicMock()
        mock_pos_sell.symbol = "GOOGL"
        mock_pos_sell.side = "sell"
        mock_pos_sell.abs_delta_shares = 0.5
        mock_pos_sell.abs_delta_dollars = 70.0

        mock_pos_hold = MagicMock()
        mock_pos_hold.side = "hold"

        mock_alloc = MagicMock()
        mock_alloc.sells_before_buys = [mock_pos_sell, mock_pos_buy]
        mock_alloc.positions = [mock_pos_buy, mock_pos_sell, mock_pos_hold]

        execute_rebalance_orders(mock_alloc, paper=True, check_market=False)

        # Verify execute_orders was called with correct order dicts
        call_args = mock_execute.call_args
        orders = call_args[0][0]
        assert len(orders) == 2  # hold should be excluded
        assert orders[0]["symbol"] == "GOOGL"
        assert orders[0]["side"] == "sell"
        assert orders[1]["symbol"] == "AAPL"
        assert orders[1]["side"] == "buy"

    @patch("src.trading.executor.execute_orders")
    def test_empty_allocation(self, mock_execute):
        mock_execute.return_value = ExecutionSummary()
        mock_alloc = MagicMock()
        mock_alloc.sells_before_buys = []
        mock_alloc.positions = []

        execute_rebalance_orders(mock_alloc, paper=True, check_market=False)

        orders = mock_execute.call_args[0][0]
        assert len(orders) == 0


# ---------------------------------------------------------------------------
# Execute stop-loss sells
# ---------------------------------------------------------------------------

class TestExecuteStopLossSells:
    @patch("src.trading.executor.execute_orders")
    def test_creates_sell_orders(self, mock_execute):
        mock_execute.return_value = ExecutionSummary()

        symbols_and_shares = {"AAPL": 1.5, "MSFT": 2.0}
        prices = {"AAPL": 150.0, "MSFT": 300.0}

        execute_stop_loss_sells(symbols_and_shares, prices, paper=True, check_market=False)

        orders = mock_execute.call_args[0][0]
        assert len(orders) == 2
        for o in orders:
            assert o["side"] == "sell"
            assert o["reason"] == "stop_loss"

        aapl_order = next(o for o in orders if o["symbol"] == "AAPL")
        assert aapl_order["qty"] == 1.5
        assert aapl_order["notional"] == 225.0

    @patch("src.trading.executor.execute_orders")
    def test_skips_zero_shares(self, mock_execute):
        mock_execute.return_value = ExecutionSummary()

        symbols_and_shares = {"AAPL": 0, "MSFT": 2.0}
        prices = {"AAPL": 150.0, "MSFT": 300.0}

        execute_stop_loss_sells(symbols_and_shares, prices, paper=True, check_market=False)

        orders = mock_execute.call_args[0][0]
        assert len(orders) == 1
        assert orders[0]["symbol"] == "MSFT"
