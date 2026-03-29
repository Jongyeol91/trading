"""Tests for the auto-retry scheduler for failed rebalancing trades.

Tests cover:
- RetryConfig: centralised configuration and backoff calculation
- should_retry_today: unified pre-flight check with backoff enforcement
- compute_next_order_retry_date: trading-day-aware backoff computation
- RetryResult properties
- check_pending_retry: state inspection
- _filter_retryable_orders / _increment_attempt_counts helpers
- retry_pending_orders: full retry lifecycle
- _build_new_pending: post-retry state construction
- Multi-day retry scenarios (fail → retry → succeed)
- Scheduler integration: backoff-aware _run_order_retry
"""

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from src.scheduler.retry_scheduler import (
    DEFAULT_REBALANCE_STATE_FILE,
    MAX_ORDER_RETRY_ATTEMPTS,
    MAX_RETRY_DAYS,
    RetryConfig,
    RetryResult,
    _build_new_pending,
    _filter_retryable_orders,
    _increment_attempt_counts,
    check_pending_retry,
    compute_next_order_retry_date,
    retry_pending_orders,
    should_retry_today,
)
from src.trading.rebalance_state import (
    PendingOrder,
    RebalanceAttempt,
    RebalancePhase,
    RebalanceState,
    RebalanceStatus,
    load_rebalance_state,
    record_rebalance_failure,
    record_rebalance_start,
    save_rebalance_state,
)


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _make_pending_order(
    symbol: str = "AAPL",
    side: str = "buy",
    shares: float = 1.5,
    dollars: float = 250.0,
    reason: str = "new_position",
    error_message: str = "API timeout",
    attempts: int = 1,
) -> PendingOrder:
    """Create a PendingOrder for testing."""
    return PendingOrder(
        symbol=symbol,
        side=side,
        shares=shares,
        dollars=dollars,
        reason=reason,
        error_message=error_message,
        attempts=attempts,
    )


def _make_state_with_pending(
    pending_orders: Optional[List[PendingOrder]] = None,
    consecutive_failures: int = 1,
    status: RebalanceStatus = RebalanceStatus.RETRY_SCHEDULED,
    completed_at: str = "2026-03-01T16:35:00",
) -> RebalanceState:
    """Create a RebalanceState with pending retry orders."""
    if pending_orders is None:
        pending_orders = [
            _make_pending_order("AAPL", "buy", 1.5, 250.0, attempts=1),
            _make_pending_order("MSFT", "buy", 0.8, 300.0, attempts=1),
        ]

    attempt = RebalanceAttempt(
        attempt_id="2026-03-01T16:30:00",
        started_at="2026-03-01T16:30:00",
        completed_at=completed_at,
        status=status,
        failure_phase=RebalancePhase.ORDER_EXECUTION,
        failure_reason="2 orders failed",
        pending_actions=pending_orders,
        regime_signal="bullish",
    )

    return RebalanceState(
        current_attempt=attempt,
        consecutive_failures=consecutive_failures,
    )


@dataclass
class MockOrderResult:
    """Minimal mock of OrderResult from executor."""
    symbol: str = ""
    side: str = "buy"
    requested_shares: float = 0.0
    requested_dollars: float = 0.0
    reason: str = ""
    error_message: Optional[str] = None
    attempts: int = 0


@dataclass
class MockExecutionSummary:
    """Minimal mock of ExecutionSummary from executor."""
    orders: list = field(default_factory=list)

    @property
    def filled_orders(self):
        return [o for o in self.orders if getattr(o, "_filled", False)]

    @property
    def failed_orders(self):
        return [o for o in self.orders if getattr(o, "_failed", False)]

    @property
    def skipped_orders(self):
        return [o for o in self.orders if getattr(o, "_skipped", False)]

    @property
    def all_successful(self):
        return len(self.failed_orders) == 0 and len(self.skipped_orders) == 0

    @property
    def total_orders(self):
        return len(self.orders)


def _make_filled_order(symbol="AAPL", side="buy", shares=1.5, dollars=250.0):
    o = MockOrderResult(symbol=symbol, side=side, requested_shares=shares, requested_dollars=dollars)
    o._filled = True
    o._failed = False
    o._skipped = False
    return o


def _make_failed_order(symbol="MSFT", side="buy", shares=0.8, dollars=300.0, error="timeout"):
    o = MockOrderResult(symbol=symbol, side=side, requested_shares=shares, requested_dollars=dollars, error_message=error)
    o._filled = False
    o._failed = True
    o._skipped = False
    return o


# ---------------------------------------------------------------------------
# RetryConfig tests
# ---------------------------------------------------------------------------


class TestRetryConfig:
    def test_defaults(self):
        cfg = RetryConfig()
        assert cfg.max_order_attempts == MAX_ORDER_RETRY_ATTEMPTS
        assert cfg.max_retry_days == MAX_RETRY_DAYS
        assert cfg.backoff_base == 2
        assert cfg.backoff_min_days == 1
        assert cfg.backoff_max_days == 5

    def test_custom_values(self):
        cfg = RetryConfig(
            max_order_attempts=10,
            max_retry_days=7,
            backoff_base=3,
            backoff_min_days=2,
            backoff_max_days=8,
        )
        assert cfg.max_order_attempts == 10
        assert cfg.backoff_base == 3

    def test_to_dict(self):
        cfg = RetryConfig()
        d = cfg.to_dict()
        assert d["max_order_attempts"] == MAX_ORDER_RETRY_ATTEMPTS
        assert d["backoff_base"] == 2
        assert "backoff_max_days" in d

    def test_calculate_backoff_days_first_failure(self):
        cfg = RetryConfig()
        # First failure: 2^0 = 1 day
        assert cfg.calculate_backoff_days(1) == 1

    def test_calculate_backoff_days_second_failure(self):
        cfg = RetryConfig()
        # Second failure: 2^1 = 2 days
        assert cfg.calculate_backoff_days(2) == 2

    def test_calculate_backoff_days_third_failure(self):
        cfg = RetryConfig()
        # Third failure: 2^2 = 4 days
        assert cfg.calculate_backoff_days(3) == 4

    def test_calculate_backoff_days_capped(self):
        cfg = RetryConfig(backoff_max_days=5)
        # 2^3 = 8, capped at 5
        assert cfg.calculate_backoff_days(4) == 5
        # 2^4 = 16, still capped
        assert cfg.calculate_backoff_days(5) == 5

    def test_calculate_backoff_days_min_enforced(self):
        cfg = RetryConfig(backoff_min_days=2)
        # Even for first failure (2^0 = 1), min is 2
        assert cfg.calculate_backoff_days(1) == 2

    def test_calculate_backoff_days_zero_failures(self):
        cfg = RetryConfig()
        # 0 or negative: returns min_days
        assert cfg.calculate_backoff_days(0) == cfg.backoff_min_days

    def test_calculate_backoff_days_custom_base(self):
        cfg = RetryConfig(backoff_base=3, backoff_max_days=5)
        assert cfg.calculate_backoff_days(1) == 1   # 3^0 = 1
        assert cfg.calculate_backoff_days(2) == 3   # 3^1 = 3
        assert cfg.calculate_backoff_days(3) == 5   # 3^2 = 9 → capped at 5


# ---------------------------------------------------------------------------
# compute_next_order_retry_date tests
# ---------------------------------------------------------------------------


class TestComputeNextOrderRetryDate:
    @patch("src.scheduler.retry_scheduler.get_trading_days")
    @patch("src.scheduler.retry_scheduler.next_trading_day")
    def test_first_failure_next_trading_day(self, mock_next_td, mock_get_tds):
        """After 1 failure (backoff=1), retry on the very next trading day."""
        mock_get_tds.return_value = [date(2026, 4, 2), date(2026, 4, 3)]
        cfg = RetryConfig()
        result = compute_next_order_retry_date(date(2026, 4, 1), 1, cfg)
        assert result == date(2026, 4, 2)

    @patch("src.scheduler.retry_scheduler.get_trading_days")
    @patch("src.scheduler.retry_scheduler.next_trading_day")
    def test_second_failure_two_days(self, mock_next_td, mock_get_tds):
        """After 2 failures (backoff=2), retry on 2nd trading day."""
        mock_get_tds.return_value = [
            date(2026, 4, 2), date(2026, 4, 3), date(2026, 4, 6),
        ]
        cfg = RetryConfig()
        result = compute_next_order_retry_date(date(2026, 4, 1), 2, cfg)
        assert result == date(2026, 4, 3)

    @patch("src.scheduler.retry_scheduler.get_trading_days")
    @patch("src.scheduler.retry_scheduler.next_trading_day")
    def test_fallback_when_not_enough_days(self, mock_next_td, mock_get_tds):
        """Falls back to next_trading_day loop when get_trading_days is short."""
        mock_get_tds.return_value = []  # No results
        mock_next_td.return_value = date(2026, 4, 2)
        cfg = RetryConfig()
        result = compute_next_order_retry_date(date(2026, 4, 1), 1, cfg)
        assert result == date(2026, 4, 2)
        mock_next_td.assert_called_once()


# ---------------------------------------------------------------------------
# should_retry_today tests
# ---------------------------------------------------------------------------


class TestShouldRetryToday:
    """Unified pre-flight check combining trading-day, pending-retry,
    max-days, and backoff validation."""

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=False)
    def test_non_trading_day_returns_false(self, mock_td):
        ok, reason, _ = should_retry_today(date(2026, 4, 12))  # Saturday
        assert ok is False
        assert "not_a_trading_day" in reason

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True)
    def test_no_pending_retry(self, mock_td):
        state = RebalanceState()
        ok, reason, s = should_retry_today(date(2026, 4, 2), rebalance_state=state)
        assert ok is False
        assert "no_pending_retry" in reason

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True)
    def test_max_retry_days_exceeded(self, mock_td):
        state = _make_state_with_pending(consecutive_failures=5)
        cfg = RetryConfig(max_retry_days=5)
        ok, reason, s = should_retry_today(
            date(2026, 4, 6), rebalance_state=state, config=cfg
        )
        assert ok is False
        assert "max_retry_days_exceeded" in reason

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.retry_scheduler.compute_next_order_retry_date")
    def test_backoff_not_satisfied(self, mock_compute, mock_td):
        """Retry deferred because backoff window hasn't elapsed."""
        state = _make_state_with_pending(consecutive_failures=2)
        cfg = RetryConfig()
        # Eligible date is in the future
        mock_compute.return_value = date(2026, 4, 10)
        ok, reason, s = should_retry_today(
            date(2026, 4, 7), rebalance_state=state, config=cfg
        )
        assert ok is False
        assert "backoff_not_satisfied" in reason
        assert "2026-04-10" in reason

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.retry_scheduler.compute_next_order_retry_date")
    def test_backoff_satisfied_allows_retry(self, mock_compute, mock_td):
        """Retry proceeds when backoff window has elapsed."""
        state = _make_state_with_pending(consecutive_failures=1)
        cfg = RetryConfig()
        mock_compute.return_value = date(2026, 4, 3)
        ok, reason, s = should_retry_today(
            date(2026, 4, 3), rebalance_state=state, config=cfg
        )
        assert ok is True
        assert "retry_eligible" in reason

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.retry_scheduler.compute_next_order_retry_date")
    def test_backoff_past_allows_retry(self, mock_compute, mock_td):
        """Retry proceeds when we're past the backoff date."""
        state = _make_state_with_pending(consecutive_failures=1)
        cfg = RetryConfig()
        mock_compute.return_value = date(2026, 4, 2)
        ok, reason, s = should_retry_today(
            date(2026, 4, 5), rebalance_state=state, config=cfg
        )
        assert ok is True
        assert "retry_eligible" in reason

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.retry_scheduler.compute_next_order_retry_date")
    def test_returns_loaded_state(self, mock_compute, mock_td):
        """Returned state can be reused by caller."""
        state = _make_state_with_pending(consecutive_failures=1)
        cfg = RetryConfig()
        mock_compute.return_value = date(2026, 4, 2)
        ok, reason, returned_state = should_retry_today(
            date(2026, 4, 3), rebalance_state=state, config=cfg
        )
        assert returned_state is state

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.retry_scheduler.compute_next_order_retry_date")
    def test_custom_config_respected(self, mock_compute, mock_td):
        """Custom RetryConfig limits are respected."""
        state = _make_state_with_pending(consecutive_failures=3)
        cfg = RetryConfig(max_retry_days=2)
        ok, reason, _ = should_retry_today(
            date(2026, 4, 5), rebalance_state=state, config=cfg
        )
        assert ok is False
        assert "max_retry_days_exceeded" in reason

    @patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.retry_scheduler.compute_next_order_retry_date")
    def test_loads_from_file_when_no_state(self, mock_compute, mock_td, tmp_path):
        """Loads state from file when rebalance_state is None."""
        state_file = str(tmp_path / "rebalance_state.json")
        state = _make_state_with_pending(consecutive_failures=1)
        save_rebalance_state(state, state_file)
        mock_compute.return_value = date(2026, 4, 2)

        ok, reason, loaded = should_retry_today(
            date(2026, 4, 3),
            state_file=state_file,
            config=RetryConfig(),
        )
        assert ok is True
        assert loaded is not None
        assert loaded.has_pending_retry is True


# ---------------------------------------------------------------------------
# RetryResult tests
# ---------------------------------------------------------------------------


class TestRetryResult:
    def test_default_result(self):
        r = RetryResult()
        assert r.attempted is False
        assert r.is_success is False
        assert r.all_resolved is False

    def test_success_result(self):
        r = RetryResult(attempted=True, orders_retried=2, orders_filled=2)
        assert r.is_success is True

    def test_partial_failure_not_success(self):
        r = RetryResult(attempted=True, orders_retried=2, orders_filled=1, orders_failed=1)
        assert r.is_success is False

    def test_error_not_success(self):
        r = RetryResult(attempted=True, error=ValueError("test"))
        assert r.is_success is False

    def test_to_dict(self):
        r = RetryResult(
            attempted=True,
            reason="retry_success",
            orders_retried=3,
            orders_filled=3,
            all_resolved=True,
        )
        d = r.to_dict()
        assert d["attempted"] is True
        assert d["is_success"] is True
        assert d["orders_retried"] == 3
        assert d["error"] is None


# ---------------------------------------------------------------------------
# check_pending_retry tests
# ---------------------------------------------------------------------------


class TestCheckPendingRetry:
    def test_no_pending_retry(self):
        state = RebalanceState()
        needs, orders, s = check_pending_retry(rebalance_state=state)
        assert needs is False
        assert orders == []

    def test_has_pending_retry(self):
        state = _make_state_with_pending()
        needs, orders, s = check_pending_retry(rebalance_state=state)
        assert needs is True
        assert len(orders) == 2
        assert orders[0]["symbol"] == "AAPL"
        assert orders[1]["symbol"] == "MSFT"

    def test_pending_orders_have_correct_keys(self):
        state = _make_state_with_pending()
        _, orders, _ = check_pending_retry(rebalance_state=state)
        for o in orders:
            assert "symbol" in o
            assert "side" in o
            assert "shares" in o
            assert "dollars" in o
            assert "reason" in o


# ---------------------------------------------------------------------------
# _filter_retryable_orders tests
# ---------------------------------------------------------------------------


class TestFilterRetryableOrders:
    def test_all_retryable(self):
        state = _make_state_with_pending([
            _make_pending_order("AAPL", attempts=1),
            _make_pending_order("MSFT", attempts=2),
        ])
        retryable, exhausted = _filter_retryable_orders(state)
        assert len(retryable) == 2
        assert len(exhausted) == 0

    def test_some_exhausted(self):
        state = _make_state_with_pending([
            _make_pending_order("AAPL", attempts=1),
            _make_pending_order("MSFT", attempts=MAX_ORDER_RETRY_ATTEMPTS),
        ])
        retryable, exhausted = _filter_retryable_orders(state)
        assert len(retryable) == 1
        assert retryable[0].symbol == "AAPL"
        assert len(exhausted) == 1
        assert exhausted[0].symbol == "MSFT"

    def test_all_exhausted(self):
        state = _make_state_with_pending([
            _make_pending_order("AAPL", attempts=MAX_ORDER_RETRY_ATTEMPTS),
            _make_pending_order("MSFT", attempts=MAX_ORDER_RETRY_ATTEMPTS + 1),
        ])
        retryable, exhausted = _filter_retryable_orders(state)
        assert len(retryable) == 0
        assert len(exhausted) == 2

    def test_no_pending(self):
        state = RebalanceState()
        retryable, exhausted = _filter_retryable_orders(state)
        assert retryable == []
        assert exhausted == []

    def test_custom_max_attempts(self):
        state = _make_state_with_pending([
            _make_pending_order("AAPL", attempts=2),
        ])
        retryable, exhausted = _filter_retryable_orders(state, max_attempts=2)
        assert len(retryable) == 0
        assert len(exhausted) == 1


# ---------------------------------------------------------------------------
# _increment_attempt_counts tests
# ---------------------------------------------------------------------------


class TestIncrementAttemptCounts:
    def test_basic_conversion(self):
        orders = [
            _make_pending_order("AAPL", "buy", 1.5, 250.0, reason="new_position", attempts=1),
        ]
        dicts = _increment_attempt_counts(orders)
        assert len(dicts) == 1
        assert dicts[0]["symbol"] == "AAPL"
        assert dicts[0]["side"] == "buy"
        assert dicts[0]["shares"] == 1.5
        assert dicts[0]["dollars"] == 250.0
        assert dicts[0]["reason"] == "retry_new_position"

    def test_already_prefixed_reason(self):
        orders = [
            _make_pending_order("AAPL", reason="retry_new_position"),
        ]
        dicts = _increment_attempt_counts(orders)
        assert dicts[0]["reason"] == "retry_new_position"  # Not double-prefixed

    def test_multiple_orders(self):
        orders = [
            _make_pending_order("AAPL", "buy", 1.5, 250.0),
            _make_pending_order("MSFT", "sell", 2.0, 600.0, reason="exit_momentum"),
        ]
        dicts = _increment_attempt_counts(orders)
        assert len(dicts) == 2
        assert dicts[1]["reason"] == "retry_exit_momentum"


# ---------------------------------------------------------------------------
# retry_pending_orders tests
# ---------------------------------------------------------------------------


class TestRetryPendingOrders:
    def test_no_retry_needed(self):
        state = RebalanceState()
        result = retry_pending_orders(rebalance_state=state)
        assert result.attempted is False
        assert result.reason == "no_pending_retry"

    def test_successful_retry(self):
        state = _make_state_with_pending()

        summary = MockExecutionSummary(orders=[
            _make_filled_order("AAPL", "buy", 1.5, 250.0),
            _make_filled_order("MSFT", "buy", 0.8, 300.0),
        ])

        mock_executor = MagicMock(return_value=summary)

        result = retry_pending_orders(
            paper=True,
            execute=True,
            rebalance_state=state,
            executor_fn=mock_executor,
        )

        assert result.attempted is True
        assert result.is_success is True
        assert result.orders_filled == 2
        assert result.orders_failed == 0
        assert result.all_resolved is True
        mock_executor.assert_called_once()

    def test_partial_failure_retry(self):
        state = _make_state_with_pending()

        summary = MockExecutionSummary(orders=[
            _make_filled_order("AAPL", "buy", 1.5, 250.0),
            _make_failed_order("MSFT", "buy", 0.8, 300.0),
        ])

        mock_executor = MagicMock(return_value=summary)

        result = retry_pending_orders(
            paper=True,
            execute=True,
            rebalance_state=state,
            executor_fn=mock_executor,
        )

        assert result.attempted is True
        assert result.is_success is False
        assert result.orders_filled == 1
        assert result.orders_failed == 1
        assert result.all_resolved is False

    def test_all_orders_exhausted(self):
        state = _make_state_with_pending([
            _make_pending_order("AAPL", attempts=MAX_ORDER_RETRY_ATTEMPTS),
            _make_pending_order("MSFT", attempts=MAX_ORDER_RETRY_ATTEMPTS),
        ])

        result = retry_pending_orders(rebalance_state=state)

        assert result.attempted is False
        assert result.orders_exhausted == 2
        assert result.all_resolved is True
        assert result.reason == "all_orders_exhausted"

    def test_max_retry_days_exceeded(self):
        state = _make_state_with_pending(consecutive_failures=MAX_RETRY_DAYS)

        result = retry_pending_orders(rebalance_state=state)

        assert result.attempted is False
        assert "max_retry_days_exceeded" in result.reason
        assert result.all_resolved is True

    def test_execution_exception(self):
        state = _make_state_with_pending()

        mock_executor = MagicMock(side_effect=ConnectionError("Network down"))

        result = retry_pending_orders(
            paper=True,
            execute=True,
            rebalance_state=state,
            executor_fn=mock_executor,
        )

        assert result.attempted is True
        assert result.error is not None
        assert "Network down" in str(result.error)

    def test_dry_run_mode(self):
        state = _make_state_with_pending()

        result = retry_pending_orders(
            execute=False,
            rebalance_state=state,
        )

        assert result.attempted is True
        assert result.reason == "dry_run_success"
        assert result.orders_filled == 2
        assert result.all_resolved is True

    def test_executor_receives_correct_orders(self):
        pending = [
            _make_pending_order("AAPL", "buy", 1.5, 250.0, reason="new_position"),
        ]
        state = _make_state_with_pending(pending)

        summary = MockExecutionSummary(orders=[
            _make_filled_order("AAPL", "buy", 1.5, 250.0),
        ])
        mock_executor = MagicMock(return_value=summary)

        retry_pending_orders(
            paper=True,
            execute=True,
            rebalance_state=state,
            executor_fn=mock_executor,
        )

        call_args = mock_executor.call_args
        orders = call_args[1]["orders"] if "orders" in call_args[1] else call_args[0][0]
        assert len(orders) == 1
        assert orders[0]["symbol"] == "AAPL"
        assert orders[0]["side"] == "buy"
        assert orders[0]["shares"] == 1.5

    def test_state_cleared_on_success(self, tmp_path):
        """Verify state file is updated after successful retry."""
        state_file = str(tmp_path / "rebalance_state.json")
        state = _make_state_with_pending()
        save_rebalance_state(state, state_file)

        summary = MockExecutionSummary(orders=[
            _make_filled_order("AAPL", "buy", 1.5, 250.0),
            _make_filled_order("MSFT", "buy", 0.8, 300.0),
        ])
        mock_executor = MagicMock(return_value=summary)

        retry_pending_orders(
            paper=True,
            execute=True,
            state_file=state_file,
            rebalance_state=state,
            executor_fn=mock_executor,
        )

        # Reload state from file
        reloaded = load_rebalance_state(state_file)
        # The current_attempt should be SUCCESS
        assert reloaded.current_attempt is not None
        assert reloaded.current_attempt.status == RebalanceStatus.SUCCESS
        assert reloaded.consecutive_failures == 0

    def test_state_kept_on_partial_failure(self, tmp_path):
        """Verify state retains pending orders after partial failure."""
        state_file = str(tmp_path / "rebalance_state.json")
        state = _make_state_with_pending()
        save_rebalance_state(state, state_file)

        summary = MockExecutionSummary(orders=[
            _make_filled_order("AAPL", "buy", 1.5, 250.0),
            _make_failed_order("MSFT", "buy", 0.8, 300.0, error="timeout"),
        ])
        mock_executor = MagicMock(return_value=summary)

        retry_pending_orders(
            paper=True,
            execute=True,
            state_file=state_file,
            rebalance_state=state,
            executor_fn=mock_executor,
        )

        # Reload and verify pending orders
        reloaded = load_rebalance_state(state_file)
        assert reloaded.current_attempt is not None
        assert reloaded.current_attempt.status == RebalanceStatus.RETRY_SCHEDULED
        assert len(reloaded.current_attempt.pending_actions) == 1
        assert reloaded.current_attempt.pending_actions[0].symbol == "MSFT"
        # Attempt count should have incremented
        assert reloaded.current_attempt.pending_actions[0].attempts == 2


# ---------------------------------------------------------------------------
# _build_new_pending tests
# ---------------------------------------------------------------------------


class TestBuildNewPending:
    def test_all_filled(self):
        original = [
            _make_pending_order("AAPL", attempts=1),
            _make_pending_order("MSFT", attempts=1),
        ]
        summary = MockExecutionSummary(orders=[
            _make_filled_order("AAPL"),
            _make_filled_order("MSFT"),
        ])
        result = _build_new_pending(original, summary, exhausted=[])
        assert result == []

    def test_one_failed(self):
        original = [
            _make_pending_order("AAPL", "buy", 1.5, 250.0, attempts=1),
            _make_pending_order("MSFT", "buy", 0.8, 300.0, attempts=1),
        ]
        summary = MockExecutionSummary(orders=[
            _make_filled_order("AAPL", "buy", 1.5, 250.0),
            _make_failed_order("MSFT", "buy", 0.8, 300.0, error="timeout"),
        ])
        result = _build_new_pending(original, summary, exhausted=[])
        assert len(result) == 1
        assert result[0]["symbol"] == "MSFT"
        assert result[0]["attempts"] == 2  # Incremented from 1

    def test_failed_order_reaches_max_attempts(self):
        """Order at max-1 attempts that fails again should be dropped."""
        original = [
            _make_pending_order("AAPL", "buy", 1.5, 250.0, attempts=MAX_ORDER_RETRY_ATTEMPTS - 1),
        ]
        summary = MockExecutionSummary(orders=[
            _make_failed_order("AAPL", "buy", 1.5, 250.0),
        ])
        result = _build_new_pending(original, summary, exhausted=[])
        assert result == []  # Order is now exhausted

    def test_preserves_order_details(self):
        original = [
            _make_pending_order("GOOG", "sell", 3.2, 500.0, reason="exit_momentum", attempts=1),
        ]
        summary = MockExecutionSummary(orders=[
            _make_failed_order("GOOG", "sell", 3.2, 500.0),
        ])
        result = _build_new_pending(original, summary, exhausted=[])
        assert len(result) == 1
        assert result[0]["symbol"] == "GOOG"
        assert result[0]["side"] == "sell"
        assert result[0]["shares"] == 3.2
        assert result[0]["dollars"] == 500.0
        assert result[0]["reason"] == "exit_momentum"
        assert result[0]["attempts"] == 2


# ---------------------------------------------------------------------------
# Scheduler integration with backoff tests
# ---------------------------------------------------------------------------


class TestSchedulerBackoffIntegration:
    """Test that RebalanceScheduler._run_order_retry respects backoff."""

    @patch("src.scheduler.rebalance_scheduler.should_retry_today")
    @patch("src.scheduler.rebalance_scheduler.is_rebalance_day", return_value=False)
    @patch("src.scheduler.rebalance_scheduler.is_trading_day", return_value=True)
    def test_backoff_deferred_no_retry(self, mock_td, mock_rd, mock_should):
        """Scheduler defers retry when backoff is not satisfied."""
        from src.scheduler.rebalance_scheduler import RebalanceScheduler

        mock_should.return_value = (
            False,
            "backoff_not_satisfied (eligible=2026-04-10, wait=3 calendar days)",
            RebalanceState(),
        )

        s = RebalanceScheduler(
            paper=True,
            execute=False,
            state_dir=Path("/tmp/test_backoff_defer"),
            stop_loss_callback=MagicMock(),
        )
        result = s._execute_daily_check(date(2026, 4, 7))

        # Retry was checked but deferred — no order_retry in actions
        assert "order_retry" not in result["actions_taken"]

    @patch("src.scheduler.rebalance_scheduler.retry_pending_orders")
    @patch("src.scheduler.rebalance_scheduler.should_retry_today")
    @patch("src.scheduler.rebalance_scheduler.is_rebalance_day", return_value=False)
    @patch("src.scheduler.rebalance_scheduler.is_trading_day", return_value=True)
    def test_backoff_satisfied_triggers_retry(
        self, mock_td, mock_rd, mock_should, mock_retry
    ):
        """Scheduler triggers retry when backoff is satisfied."""
        from src.scheduler.rebalance_scheduler import RebalanceScheduler

        state = _make_state_with_pending()
        mock_should.return_value = (True, "retry_eligible (2 pending)", state)
        mock_retry.return_value = RetryResult(
            attempted=True,
            orders_retried=2,
            orders_filled=2,
            orders_failed=0,
            all_resolved=True,
            reason="retry_success",
        )

        s = RebalanceScheduler(
            paper=True,
            execute=False,
            state_dir=Path("/tmp/test_backoff_trigger"),
            stop_loss_callback=MagicMock(),
        )
        result = s._execute_daily_check(date(2026, 4, 3))

        assert "order_retry" in result["actions_taken"]
        mock_retry.assert_called_once()

    @patch("src.scheduler.rebalance_scheduler.should_retry_today")
    @patch("src.scheduler.rebalance_scheduler.is_rebalance_day", return_value=False)
    @patch("src.scheduler.rebalance_scheduler.is_trading_day", return_value=True)
    def test_retry_config_passed_to_should_retry(self, mock_td, mock_rd, mock_should):
        """Scheduler passes its RetryConfig to should_retry_today."""
        from src.scheduler.rebalance_scheduler import RebalanceScheduler

        mock_should.return_value = (False, "no_pending_retry", RebalanceState())

        s = RebalanceScheduler(
            paper=True,
            execute=False,
            state_dir=Path("/tmp/test_cfg_pass"),
            stop_loss_callback=MagicMock(),
            backoff_base=3,
            backoff_max_days=10,
        )
        s._execute_daily_check(date(2026, 4, 2))

        call_kwargs = mock_should.call_args[1]
        assert call_kwargs["config"].backoff_base == 3
        assert call_kwargs["config"].backoff_max_days == 10

    @patch("src.scheduler.rebalance_scheduler.should_retry_today")
    @patch("src.scheduler.rebalance_scheduler.is_rebalance_day", return_value=False)
    @patch("src.scheduler.rebalance_scheduler.is_trading_day", return_value=True)
    def test_no_pending_retry_skips_silently(self, mock_td, mock_rd, mock_should):
        """When no retry is pending, no retry actions appear."""
        from src.scheduler.rebalance_scheduler import RebalanceScheduler

        mock_should.return_value = (False, "no_pending_retry", RebalanceState())

        s = RebalanceScheduler(
            paper=True,
            execute=False,
            state_dir=Path("/tmp/test_no_pending"),
            stop_loss_callback=MagicMock(),
        )
        result = s._execute_daily_check(date(2026, 4, 2))

        assert "order_retry" not in result["actions_taken"]

    @patch("src.scheduler.rebalance_scheduler.should_retry_today")
    @patch("src.scheduler.rebalance_scheduler.is_rebalance_day", return_value=False)
    @patch("src.scheduler.rebalance_scheduler.is_trading_day", return_value=True)
    def test_exception_in_retry_handled_gracefully(self, mock_td, mock_rd, mock_should):
        """Exception during retry doesn't crash the daily check."""
        from src.scheduler.rebalance_scheduler import RebalanceScheduler

        mock_should.side_effect = RuntimeError("kaboom")

        s = RebalanceScheduler(
            paper=True,
            execute=False,
            state_dir=Path("/tmp/test_retry_exc"),
            stop_loss_callback=MagicMock(),
            on_error=MagicMock(),
        )
        result = s._execute_daily_check(date(2026, 4, 2))

        # Should still complete — stop-loss check runs despite retry error
        assert "stop_loss_check" in result["actions_taken"]


# ---------------------------------------------------------------------------
# Multi-day retry scenario test
# ---------------------------------------------------------------------------


class TestMultiDayRetryScenario:
    """End-to-end scenario: fail on day 1, retry on day 2, succeed."""

    def test_fail_retry_succeed(self, tmp_path):
        state_file = str(tmp_path / "rebalance_state.json")

        # Day 1: Initial rebalance fails with 2 pending orders
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.ORDER_EXECUTION,
            failure_reason="2 orders failed (AAPL, MSFT)",
            pending_orders=[
                {"symbol": "AAPL", "side": "buy", "shares": 1.5, "dollars": 250.0, "reason": "new_position", "attempts": 0},
                {"symbol": "MSFT", "side": "buy", "shares": 0.8, "dollars": 300.0, "reason": "new_position", "attempts": 0},
            ],
            total_orders=5,
            filled_orders=3,
            failed_orders=2,
        )
        save_rebalance_state(state, state_file)

        # Verify state has pending retry
        loaded = load_rebalance_state(state_file)
        assert loaded.has_pending_retry is True
        assert len(loaded.pending_orders) == 2

        # Day 2: Retry succeeds for all orders
        summary = MockExecutionSummary(orders=[
            _make_filled_order("AAPL", "buy", 1.5, 250.0),
            _make_filled_order("MSFT", "buy", 0.8, 300.0),
        ])
        mock_executor = MagicMock(return_value=summary)

        result = retry_pending_orders(
            paper=True,
            execute=True,
            state_file=state_file,
            executor_fn=mock_executor,
        )

        assert result.is_success is True
        assert result.orders_filled == 2
        assert result.all_resolved is True

        # Verify state is clean
        final_state = load_rebalance_state(state_file)
        assert final_state.current_attempt.status == RebalanceStatus.SUCCESS
        assert final_state.consecutive_failures == 0

    def test_fail_retry_fail_retry_succeed(self, tmp_path):
        """Fail -> retry fail -> retry succeed over 3 days."""
        state_file = str(tmp_path / "rebalance_state.json")

        # Day 1: Initial failure
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.ORDER_EXECUTION,
            failure_reason="AAPL order failed",
            pending_orders=[
                {"symbol": "AAPL", "side": "buy", "shares": 1.5, "dollars": 250.0, "reason": "new_position", "attempts": 0},
            ],
            total_orders=5,
            filled_orders=4,
            failed_orders=1,
        )
        save_rebalance_state(state, state_file)

        # Day 2: Retry fails again
        summary_fail = MockExecutionSummary(orders=[
            _make_failed_order("AAPL", "buy", 1.5, 250.0, error="still timeout"),
        ])
        mock_executor = MagicMock(return_value=summary_fail)

        result2 = retry_pending_orders(
            paper=True,
            execute=True,
            state_file=state_file,
            executor_fn=mock_executor,
        )
        assert result2.is_success is False
        assert result2.orders_failed == 1

        # Verify state still has pending retry with incremented attempts
        state_day2 = load_rebalance_state(state_file)
        assert state_day2.has_pending_retry is True

        # Day 3: Retry succeeds
        summary_ok = MockExecutionSummary(orders=[
            _make_filled_order("AAPL", "buy", 1.5, 250.0),
        ])
        mock_executor.return_value = summary_ok

        result3 = retry_pending_orders(
            paper=True,
            execute=True,
            state_file=state_file,
            executor_fn=mock_executor,
        )
        assert result3.is_success is True
        assert result3.all_resolved is True

        final = load_rebalance_state(state_file)
        assert final.current_attempt.status == RebalanceStatus.SUCCESS
