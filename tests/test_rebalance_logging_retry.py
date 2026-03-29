"""Tests for rebalancing execution logging, status tracking, and retry logic.

Sub-AC 4: Verifies the integration between rebalancing execution and:
- ExecutionLog: Structured JSONL logging of all rebalance/retry events
- RebalanceState: Persistent status tracking with failure phases
- Retry logic: Order-level retry with execution log integration
- Error handling: Proper logging of partial failures and crashes
- API endpoints for execution logs and retry status

Test categories:
1. Execution logging during rebalance (log events written for start/complete/errors)
2. Status tracking for partial execution failures
3. Retry scheduler logging integration (retry events in execution log)
4. Error handling with retry state persistence
5. End-to-end logging flow: rebalance -> partial failure -> retry -> success
6. RebalanceResult new fields
7. Handle bullish regime with execution error handling
8. Rebalancer execution log integration (run_monthly_rebalance with execution_log)
9. API endpoints for execution logs and retry status
"""

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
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
    _build_pending_from_result,
    _handle_bullish_regime,
    _record_rebalance_outcome,
    run_monthly_rebalance,
)
from src.trading.execution_log import ExecutionLog, LogEventType
from src.trading.executor import ExecutionSummary, OrderResult, OrderStatus
from src.trading.rebalance_state import (
    RebalancePhase,
    RebalanceState,
    RebalanceStatus,
    load_rebalance_state,
    record_rebalance_start,
    save_rebalance_state,
)
from src.scheduler.retry_scheduler import (
    RetryResult,
    retry_pending_orders,
    _filter_retryable_orders,
    _increment_attempt_counts,
    PendingOrder,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bullish_regime(price=450.0, sma=430.0) -> MarketRegimeResult:
    pct = ((price / sma) - 1.0) * 100.0
    return MarketRegimeResult(
        current_price=price,
        sma_value=sma,
        signal=RegimeSignal.BULLISH,
        proxy_ticker="SPY",
        sma_window=200,
        pct_above_sma=round(pct, 4),
        price_date="2026-03-01",
    )


def _make_candidates(symbols=None) -> List[MomentumCandidate]:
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


def _make_filled_order_result(symbol, side="buy", shares=1.0, dollars=100.0, price=100.0):
    return OrderResult(
        symbol=symbol,
        side=side,
        requested_shares=shares,
        requested_dollars=dollars,
        reason="new_position",
        status=OrderStatus.FILLED,
        filled_shares=shares,
        filled_avg_price=price,
        filled_dollars=dollars,
    )


def _make_failed_order_result(symbol, side="buy", shares=1.0, dollars=100.0, error="timeout"):
    return OrderResult(
        symbol=symbol,
        side=side,
        requested_shares=shares,
        requested_dollars=dollars,
        reason="new_position",
        status=OrderStatus.FAILED,
        error_message=error,
    )


def _make_execution_summary(orders, paper=True):
    return ExecutionSummary(
        orders=orders,
        is_paper=paper,
        completed_at=datetime.now(),
    )


@pytest.fixture
def tmp_log_dir(tmp_path):
    """Create a temporary directory for execution logs."""
    log_dir = str(tmp_path / "logs")
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


@pytest.fixture
def execution_log(tmp_log_dir):
    """Create an ExecutionLog writing to a temp directory."""
    return ExecutionLog(log_dir=tmp_log_dir)


@pytest.fixture
def tmp_state_file(tmp_path):
    """Create a temporary path for rebalance state."""
    return str(tmp_path / "rebalance_state.json")


def _read_log_lines(execution_log: ExecutionLog) -> List[dict]:
    """Read all log lines from the execution log file."""
    if not os.path.exists(execution_log.log_path):
        return []
    lines = []
    with open(execution_log.log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(json.loads(line))
    return lines


# ---------------------------------------------------------------------------
# 1. Execution logging during rebalance
# ---------------------------------------------------------------------------


class TestRebalanceExecutionLogging:
    """Test that execution log entries are written during rebalance."""

    def test_rebalance_start_logged(self, execution_log):
        """Rebalance start should be logged to execution log."""
        execution_log.log_rebalance_start(
            regime="bullish", capital=3700.0,
            is_retry=False, pending_retry_count=0,
        )
        entries = _read_log_lines(execution_log)
        assert len(entries) == 1
        assert entries[0]["event_type"] == "rebalance_start"
        assert entries[0]["details"]["regime"] == "bullish"
        assert entries[0]["details"]["capital"] == 3700.0

    def test_rebalance_complete_logged(self, execution_log):
        """Rebalance completion should be logged."""
        execution_log.log_rebalance_complete(
            action="rebalanced",
            total_orders=10,
            filled_orders=10,
            candidates=10,
            regime="bullish",
            duration_seconds=5.2,
        )
        entries = _read_log_lines(execution_log)
        assert len(entries) == 1
        assert entries[0]["event_type"] == "rebalance_complete"
        assert entries[0]["details"]["filled_orders"] == 10
        assert entries[0]["level"] == "info"

    def test_rebalance_error_logged(self, execution_log):
        """Rebalance errors should be logged with error level."""
        execution_log.log_rebalance_complete(
            action="error",
            error_message="Market regime check failed",
            total_orders=0,
        )
        entries = _read_log_lines(execution_log)
        assert entries[0]["level"] == "error"
        assert "FAILED" in entries[0]["message"]

    def test_individual_order_logging(self, execution_log):
        """Each order result should be logged individually."""
        execution_log.log_order(
            symbol="AAPL", side="buy", shares=2.5, dollars=370.0,
            status="filled", fill_price=148.0,
        )
        execution_log.log_order(
            symbol="MSFT", side="buy", shares=1.0, dollars=370.0,
            status="failed", error_message="insufficient buying power",
        )
        entries = _read_log_lines(execution_log)
        assert len(entries) == 2
        assert entries[0]["details"]["symbol"] == "AAPL"
        assert entries[0]["level"] == "info"
        assert entries[1]["details"]["symbol"] == "MSFT"
        assert entries[1]["level"] == "error"

    def test_log_orders_from_summary(self, execution_log):
        """log_orders_from_summary should log all orders from ExecutionSummary."""
        summary = _make_execution_summary([
            _make_filled_order_result("AAPL", shares=2.0, dollars=370.0),
            _make_failed_order_result("MSFT", shares=1.0, dollars=370.0),
        ])
        execution_log.log_orders_from_summary(summary)
        entries = _read_log_lines(execution_log)
        assert len(entries) == 2
        symbols = {e["details"]["symbol"] for e in entries}
        assert symbols == {"AAPL", "MSFT"}


# ---------------------------------------------------------------------------
# 2. Status tracking for partial execution failures
# ---------------------------------------------------------------------------


class TestPartialExecutionTracking:
    """Test that partial execution failures are tracked in rebalance state."""

    def test_build_pending_from_result_with_failures(self):
        """_build_pending_from_result should extract failed orders."""
        summary = _make_execution_summary([
            _make_filled_order_result("AAPL"),
            _make_failed_order_result("MSFT", error="timeout"),
            _make_failed_order_result("GOOGL", error="insufficient"),
        ])
        result = RebalanceResult(execution_summary=summary)
        result.orders_failed = 2

        pending = _build_pending_from_result(result)
        assert pending is not None
        assert len(pending) == 2
        symbols = {p["symbol"] for p in pending}
        assert symbols == {"MSFT", "GOOGL"}

    def test_build_pending_from_result_all_success(self):
        """_build_pending_from_result should return None when all succeeded."""
        summary = _make_execution_summary([
            _make_filled_order_result("AAPL"),
            _make_filled_order_result("MSFT"),
        ])
        result = RebalanceResult(execution_summary=summary)
        result.orders_failed = 0

        pending = _build_pending_from_result(result)
        assert pending is None

    def test_build_pending_from_result_no_summary(self):
        """_build_pending_from_result should return None without summary."""
        result = RebalanceResult()
        pending = _build_pending_from_result(result)
        assert pending is None

    def test_record_outcome_partial_failure(self, tmp_state_file):
        """_record_rebalance_outcome should record partial failure with pending orders."""
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")

        # Create a result with partial execution failure
        summary = _make_execution_summary([
            _make_filled_order_result("AAPL"),
            _make_failed_order_result("MSFT", error="timeout"),
        ])
        result = RebalanceResult(
            action=RebalanceAction.REBALANCED,
            regime_result=_bullish_regime(),
            execution_summary=summary,
            orders_generated=[{"symbol": "AAPL"}, {"symbol": "MSFT"}],
            orders_executed=2,
            orders_filled=1,
            orders_failed=1,
            momentum_candidates=_make_candidates(["AAPL", "MSFT"]),
        )

        _record_rebalance_outcome(
            rebalance_state=state,
            result=result,
            regime_result=_bullish_regime(),
            rebalance_state_file=tmp_state_file,
        )

        # State should have pending retry
        assert state.current_attempt is not None
        assert state.current_attempt.status in (
            RebalanceStatus.RETRY_SCHEDULED,
            RebalanceStatus.PARTIAL,
        )
        assert state.consecutive_failures == 1

    def test_record_outcome_full_success(self, tmp_state_file):
        """_record_rebalance_outcome should record full success."""
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")

        summary = _make_execution_summary([
            _make_filled_order_result("AAPL"),
            _make_filled_order_result("MSFT"),
        ])
        result = RebalanceResult(
            action=RebalanceAction.REBALANCED,
            regime_result=_bullish_regime(),
            execution_summary=summary,
            orders_generated=[{"symbol": "AAPL"}, {"symbol": "MSFT"}],
            orders_executed=2,
            orders_filled=2,
            orders_failed=0,
            momentum_candidates=_make_candidates(["AAPL", "MSFT"]),
        )

        _record_rebalance_outcome(
            rebalance_state=state,
            result=result,
            regime_result=_bullish_regime(),
            rebalance_state_file=tmp_state_file,
        )

        assert state.current_attempt is not None
        assert state.current_attempt.status == RebalanceStatus.SUCCESS
        assert state.consecutive_failures == 0

    def test_record_outcome_no_execution_summary(self, tmp_state_file):
        """When no execution_summary, should record as success (dry-run)."""
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")

        result = RebalanceResult(
            action=RebalanceAction.REBALANCED,
            regime_result=_bullish_regime(),
            execution_summary=None,  # dry-run
            orders_generated=[],
            orders_executed=0,
            momentum_candidates=_make_candidates(),
        )

        _record_rebalance_outcome(
            rebalance_state=state,
            result=result,
            regime_result=_bullish_regime(),
            rebalance_state_file=tmp_state_file,
        )

        assert state.current_attempt.status == RebalanceStatus.SUCCESS


# ---------------------------------------------------------------------------
# 3. Retry scheduler logging integration
# ---------------------------------------------------------------------------


class TestRetrySchedulerLogging:
    """Test that retry_pending_orders writes to execution log."""

    def _make_state_with_pending(self, orders=None):
        """Create a RebalanceState with pending retry orders."""
        from src.trading.rebalance_state import PendingOrder, RebalanceAttempt
        if orders is None:
            orders = [
                PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0,
                             reason="new_position", attempts=0),
                PendingOrder(symbol="MSFT", side="buy", shares=0.8, dollars=300.0,
                             reason="new_position", attempts=0),
            ]
        attempt = RebalanceAttempt(
            attempt_id="test-attempt",
            started_at=datetime.now().isoformat(),
            status=RebalanceStatus.RETRY_SCHEDULED,
            pending_actions=orders,
            failure_reason="Previous failure",
        )
        return RebalanceState(
            current_attempt=attempt,
            consecutive_failures=1,
        )

    def test_retry_success_logs_events(self, execution_log):
        """Successful retry should log retry_triggered, orders, and retry_complete."""
        state = self._make_state_with_pending()

        summary = _make_execution_summary([
            _make_filled_order_result("AAPL", shares=1.5, dollars=250.0),
            _make_filled_order_result("MSFT", shares=0.8, dollars=300.0),
        ])
        mock_executor = MagicMock(return_value=summary)

        result = retry_pending_orders(
            paper=True, execute=True,
            rebalance_state=state,
            executor_fn=mock_executor,
            execution_log=execution_log,
        )

        assert result.is_success
        entries = _read_log_lines(execution_log)
        event_types = [e["event_type"] for e in entries]
        assert "retry_triggered" in event_types
        assert "order_executed" in event_types
        assert "retry_complete" in event_types

    def test_retry_partial_failure_logs_events(self, execution_log):
        """Partial retry failure should log retry events and individual orders."""
        state = self._make_state_with_pending()

        summary = _make_execution_summary([
            _make_filled_order_result("AAPL", shares=1.5, dollars=250.0),
            _make_failed_order_result("MSFT", shares=0.8, dollars=300.0),
        ])
        mock_executor = MagicMock(return_value=summary)

        result = retry_pending_orders(
            paper=True, execute=True,
            rebalance_state=state,
            executor_fn=mock_executor,
            execution_log=execution_log,
        )

        assert not result.is_success
        entries = _read_log_lines(execution_log)
        event_types = [e["event_type"] for e in entries]
        assert "retry_triggered" in event_types
        assert "retry_complete" in event_types

        # Find the retry_complete entry and check it records the failure
        retry_complete = [e for e in entries if e["event_type"] == "retry_complete"][0]
        assert retry_complete["details"]["failed"] > 0

    def test_retry_crash_logs_error(self, execution_log):
        """Retry execution crash should log an error event."""
        state = self._make_state_with_pending()

        mock_executor = MagicMock(side_effect=ConnectionError("Network down"))

        result = retry_pending_orders(
            paper=True, execute=True,
            rebalance_state=state,
            executor_fn=mock_executor,
            execution_log=execution_log,
        )

        assert result.error is not None
        entries = _read_log_lines(execution_log)
        error_entries = [e for e in entries if e["event_type"] == "error"]
        assert len(error_entries) >= 1
        assert "Network down" in error_entries[0]["message"]

    def test_max_retry_days_exceeded_logs_error(self, execution_log):
        """Exceeding max retry days should log an error."""
        state = self._make_state_with_pending()
        state.consecutive_failures = 10  # Exceed max

        result = retry_pending_orders(
            paper=True, execute=True,
            rebalance_state=state,
            max_retry_days=5,
            execution_log=execution_log,
        )

        entries = _read_log_lines(execution_log)
        error_entries = [e for e in entries if e["event_type"] == "error"]
        assert len(error_entries) >= 1
        assert "MaxRetryDaysExceeded" in error_entries[0]["details"].get("error_type", "")


# ---------------------------------------------------------------------------
# 4. Error handling with retry state persistence
# ---------------------------------------------------------------------------


class TestErrorHandlingRetryPersistence:
    """Test error handling preserves retry state for next trading day."""

    def test_execution_crash_preserves_pending_orders(self, tmp_state_file):
        """When execution crashes, pending orders should be preserved for retry."""
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")

        # Simulate a failure with pending orders
        from src.trading.rebalance_state import record_rebalance_failure
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.ORDER_EXECUTION,
            failure_reason="API timeout",
            pending_orders=[
                {"symbol": "AAPL", "side": "buy", "shares": 1.5,
                 "dollars": 250.0, "reason": "new_position"},
            ],
            total_orders=1,
            filled_orders=0,
            failed_orders=1,
        )
        save_rebalance_state(state, tmp_state_file)

        # Load and verify state persisted
        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.has_pending_retry
        assert len(loaded.pending_orders) == 1
        assert loaded.pending_orders[0].symbol == "AAPL"

    def test_consecutive_failures_tracked(self, tmp_state_file):
        """Consecutive failures should increment counter."""
        state = RebalanceState()

        for i in range(3):
            record_rebalance_start(state, regime_signal="bullish")
            from src.trading.rebalance_state import record_rebalance_failure
            record_rebalance_failure(
                state,
                failure_phase=RebalancePhase.ORDER_EXECUTION,
                failure_reason=f"Failure {i+1}",
                pending_orders=[
                    {"symbol": "AAPL", "side": "buy", "shares": 1.0,
                     "dollars": 100.0, "reason": "new_position"},
                ],
                total_orders=1,
                filled_orders=0,
                failed_orders=1,
            )

        assert state.consecutive_failures == 3

    def test_success_resets_consecutive_failures(self, tmp_state_file):
        """Successful rebalance should reset consecutive failure counter."""
        state = RebalanceState(consecutive_failures=5)
        record_rebalance_start(state, regime_signal="bullish")
        from src.trading.rebalance_state import record_rebalance_success
        record_rebalance_success(state, total_orders=5, filled_orders=5)

        assert state.consecutive_failures == 0
        assert state.current_attempt.status == RebalanceStatus.SUCCESS


# ---------------------------------------------------------------------------
# 5. End-to-end logging flow
# ---------------------------------------------------------------------------


class TestEndToEndLoggingFlow:
    """Test the complete flow: rebalance -> partial failure -> retry -> success."""

    def test_full_lifecycle_logging(self, execution_log, tmp_state_file):
        """Test that a full rebalance -> failure -> retry cycle is properly logged."""
        state = RebalanceState()

        # Step 1: Start rebalance
        record_rebalance_start(state, regime_signal="bullish")
        execution_log.log_rebalance_start(regime="bullish", capital=3700.0)

        # Step 2: Partial failure
        from src.trading.rebalance_state import record_rebalance_failure
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.ORDER_EXECUTION,
            failure_reason="2 of 3 orders failed",
            pending_orders=[
                {"symbol": "MSFT", "side": "buy", "shares": 1.0,
                 "dollars": 370.0, "reason": "new_position",
                 "error_message": "timeout"},
                {"symbol": "GOOGL", "side": "buy", "shares": 0.5,
                 "dollars": 370.0, "reason": "new_position",
                 "error_message": "timeout"},
            ],
            total_orders=3,
            filled_orders=1,
            failed_orders=2,
        )
        execution_log.log_rebalance_complete(
            action="rebalanced",
            total_orders=3,
            filled_orders=1,
            failed_orders=2,
            regime="bullish",
        )
        save_rebalance_state(state, tmp_state_file)

        # Step 3: Verify pending retry state
        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.has_pending_retry
        assert len(loaded.pending_orders) == 2

        # Step 4: Retry succeeds
        retry_summary = _make_execution_summary([
            _make_filled_order_result("MSFT", shares=1.0, dollars=370.0),
            _make_filled_order_result("GOOGL", shares=0.5, dollars=370.0),
        ])
        mock_executor = MagicMock(return_value=retry_summary)

        retry_result = retry_pending_orders(
            paper=True, execute=True,
            rebalance_state=loaded,
            executor_fn=mock_executor,
            state_file=tmp_state_file,
            execution_log=execution_log,
        )

        assert retry_result.is_success
        assert retry_result.orders_filled == 2

        # Step 5: Verify all log events are present
        entries = _read_log_lines(execution_log)
        event_types = [e["event_type"] for e in entries]

        assert "rebalance_start" in event_types
        assert "rebalance_complete" in event_types
        assert "retry_triggered" in event_types
        assert "order_executed" in event_types
        assert "retry_complete" in event_types

        # Step 6: Verify state is now clear
        final_state = load_rebalance_state(tmp_state_file)
        assert final_state.consecutive_failures == 0

    def test_rebalance_result_tracks_filled_failed(self):
        """RebalanceResult should track orders_filled and orders_failed."""
        result = RebalanceResult()
        result.orders_filled = 8
        result.orders_failed = 2
        result.orders_executed = 10

        assert result.orders_filled == 8
        assert result.orders_failed == 2

    def test_execution_log_summary(self, execution_log):
        """ExecutionLog.get_summary() should aggregate events correctly."""
        execution_log.log_rebalance_start(regime="bullish", capital=3700.0)
        execution_log.log_order("AAPL", "buy", 2.5, 370.0, "filled")
        execution_log.log_order("MSFT", "buy", 1.0, 370.0, "failed", error_message="timeout")
        execution_log.log_rebalance_complete(action="rebalanced", total_orders=2, filled_orders=1)
        execution_log.log_error("API timeout", error_type="ConnectionError", phase="execution")

        summary = execution_log.get_summary()
        assert summary["total_entries"] == 5
        assert summary["level_counts"]["error"] >= 1
        assert "rebalance_start" in summary["type_counts"]
        assert "order_executed" in summary["type_counts"]

    def test_log_read_with_filters(self, execution_log):
        """ExecutionLog.read_log() should support filtering by type and level."""
        execution_log.log_rebalance_start(regime="bullish", capital=3700.0)
        execution_log.log_order("AAPL", "buy", 2.5, 370.0, "filled")
        execution_log.log_error("Test error", phase="test")

        # Filter by event type
        order_entries = execution_log.read_log(event_type="order_executed")
        assert len(order_entries) == 1
        assert order_entries[0].event_type == "order_executed"

        # Filter by level
        error_entries = execution_log.read_log(level="error")
        assert len(error_entries) == 1

    def test_session_id_groups_entries(self, tmp_log_dir):
        """Entries from the same session should share a session_id."""
        log = ExecutionLog(log_dir=tmp_log_dir, session_id="test-session-123")
        log.log_rebalance_start(regime="bullish")
        log.log_order("AAPL", "buy", 1.0, 100.0, "filled")

        entries = _read_log_lines(log)
        assert all(e["session_id"] == "test-session-123" for e in entries)


# ---------------------------------------------------------------------------
# 6. RebalanceResult new fields
# ---------------------------------------------------------------------------


class TestRebalanceResultNewFields:
    """Test the new fields on RebalanceResult."""

    def test_default_values(self):
        """New fields should have sensible defaults."""
        result = RebalanceResult()
        assert result.orders_filled == 0
        assert result.orders_failed == 0
        assert result.execution_summary is None

    def test_execution_summary_stored(self):
        """execution_summary should be stored on the result."""
        summary = _make_execution_summary([
            _make_filled_order_result("AAPL"),
        ])
        result = RebalanceResult(execution_summary=summary)
        assert result.execution_summary is summary
        assert result.execution_summary.all_successful


# ---------------------------------------------------------------------------
# 7. Handle bullish regime with execution error handling
# ---------------------------------------------------------------------------


class TestBullishRegimeErrorHandling:
    """Test that _handle_bullish_regime properly handles execution errors."""

    def _make_prices_df(self, symbols=None):
        """Create a minimal prices DataFrame for momentum scoring."""
        if symbols is None:
            symbols = ["AAPL", "MSFT", "GOOGL"]
        dates = pd.bdate_range("2025-01-01", periods=300)
        data = {}
        for s in symbols:
            np.random.seed(hash(s) % 2**31)
            data[s] = 100 + np.cumsum(np.random.randn(300) * 0.5)
        return pd.DataFrame(data, index=dates)

    @patch("src.strategy.rebalancer.execute_orders")
    def test_execution_crash_returns_error(self, mock_execute):
        """If execute_orders raises, _handle_bullish_regime should return ERROR."""
        mock_execute.side_effect = ConnectionError("Network failure")

        prices = self._make_prices_df()
        regime_filter = RegimeFilterResult(
            regime=RegimeSignal.BULLISH,
            action=RegimeAction.ALLOW_MOMENTUM,
            is_buying_allowed=True,
        )

        result = RebalanceResult(started_at=datetime.now())

        with patch("src.strategy.rebalancer.select_top_momentum") as mock_mom, \
             patch("src.strategy.rebalancer.calculate_equal_weight_allocation") as mock_alloc, \
             patch("src.strategy.rebalancer.calculate_rebalance_orders") as mock_orders:

            mock_mom.return_value = _make_candidates()
            mock_alloc.return_value = AllocationResult(
                positions=[
                    PositionTarget(symbol="AAPL", target_shares=2.0, target_dollars=370.0, current_shares=0.0),
                ],
                total_capital=3700.0,
                allocated_capital=370.0,
            )
            mock_orders.return_value = [
                {"symbol": "AAPL", "side": "buy", "shares": 2.0, "dollars": 370.0, "reason": "new_position"},
            ]

            updated = _handle_bullish_regime(
                result=result,
                regime_filter=regime_filter,
                prices=prices,
                universe_tickers=["AAPL", "MSFT", "GOOGL"],
                current_holdings={},
                current_prices={"AAPL": 185.0, "MSFT": 420.0, "GOOGL": 175.0},
                total_capital=3700.0,
                position_records=None,
                max_positions=10,
                stop_loss_threshold=-0.15,
                paper=True,
                execute=True,
                check_market=False,
            )

        assert updated.action == RebalanceAction.ERROR
        assert "Network failure" in updated.error_message


# ---------------------------------------------------------------------------
# 8. Rebalancer execution log integration
# ---------------------------------------------------------------------------


class TestRebalancerExecutionLogIntegration:
    """Test that run_monthly_rebalance writes events to ExecutionLog."""

    @patch("src.strategy.rebalancer.apply_regime_filter")
    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.select_top_momentum")
    @patch("src.strategy.rebalancer.calculate_equal_weight_allocation")
    @patch("src.strategy.rebalancer.calculate_rebalance_orders")
    def test_successful_rebalance_logs_start_and_complete(
        self,
        mock_orders,
        mock_alloc,
        mock_mom,
        mock_execute,
        mock_regime,
        execution_log,
        tmp_state_file,
    ):
        """Successful rebalance should log start, orders, and completion."""
        # Setup mocks
        mock_regime.return_value = RegimeFilterResult(
            regime=RegimeSignal.BULLISH,
            action=RegimeAction.ALLOW_MOMENTUM,
            is_buying_allowed=True,
            regime_detail=_bullish_regime(),
        )
        mock_mom.return_value = _make_candidates(["AAPL", "MSFT"])
        mock_alloc.return_value = AllocationResult(
            positions=[
                PositionTarget(symbol="AAPL", target_shares=2.0, target_dollars=370.0, current_shares=0.0),
                PositionTarget(symbol="MSFT", target_shares=1.0, target_dollars=370.0, current_shares=0.0),
            ],
            total_capital=3700.0,
            allocated_capital=740.0,
        )
        mock_orders.return_value = [
            {"symbol": "AAPL", "side": "buy", "qty": 2.0, "notional": 370.0, "reason": "new_position"},
            {"symbol": "MSFT", "side": "buy", "qty": 1.0, "notional": 370.0, "reason": "new_position"},
        ]
        mock_execute.return_value = _make_execution_summary([
            _make_filled_order_result("AAPL", shares=2.0, dollars=370.0),
            _make_filled_order_result("MSFT", shares=1.0, dollars=370.0),
        ])

        result = run_monthly_rebalance(
            prices=pd.DataFrame({"AAPL": [100.0], "MSFT": [200.0]}, index=pd.bdate_range("2026-01-01", periods=1)),
            universe_tickers=["AAPL", "MSFT"],
            current_holdings={},
            current_prices={"AAPL": 185.0, "MSFT": 370.0},
            total_capital=3700.0,
            paper=True,
            execute=True,
            check_market=False,
            rebalance_state_file=tmp_state_file,
            execution_log=execution_log,
        )

        assert result.action == RebalanceAction.REBALANCED

        entries = _read_log_lines(execution_log)
        event_types = [e["event_type"] for e in entries]

        # Must have rebalance_start and rebalance_complete
        assert "rebalance_start" in event_types
        assert "rebalance_complete" in event_types

        # Should have order_executed entries
        assert "order_executed" in event_types

        # Verify rebalance_start details
        start_entry = [e for e in entries if e["event_type"] == "rebalance_start"][0]
        assert start_entry["details"]["capital"] == 3700.0

        # Verify completion is not an error
        complete_entry = [e for e in entries if e["event_type"] == "rebalance_complete"][0]
        assert complete_entry["level"] == "info"
        assert complete_entry["details"]["filled_orders"] == 2

    @patch("src.strategy.rebalancer.apply_regime_filter")
    def test_regime_check_failure_logs_error(self, mock_regime, execution_log, tmp_state_file):
        """Regime check failure should log error events."""
        mock_regime.side_effect = ConnectionError("Cannot fetch SPY data")

        result = run_monthly_rebalance(
            paper=True,
            execute=True,
            rebalance_state_file=tmp_state_file,
            execution_log=execution_log,
        )

        assert result.action == RebalanceAction.ERROR

        entries = _read_log_lines(execution_log)
        event_types = [e["event_type"] for e in entries]

        # Should have start, error, and complete
        assert "rebalance_start" in event_types
        assert "error" in event_types
        assert "rebalance_complete" in event_types

        # Error entry should have traceback in details
        error_entries = [e for e in entries if e["event_type"] == "error"]
        assert len(error_entries) >= 1
        assert error_entries[0]["details"]["phase"] == "regime_check"
        assert "ConnectionError" in error_entries[0]["details"]["error_type"]

    @patch("src.strategy.rebalancer.apply_regime_filter")
    @patch("src.strategy.rebalancer.execute_orders")
    @patch("src.strategy.rebalancer.select_top_momentum")
    @patch("src.strategy.rebalancer.calculate_equal_weight_allocation")
    @patch("src.strategy.rebalancer.calculate_rebalance_orders")
    def test_partial_failure_logs_failed_orders(
        self,
        mock_orders,
        mock_alloc,
        mock_mom,
        mock_execute,
        mock_regime,
        execution_log,
        tmp_state_file,
    ):
        """Partial execution failure should log both filled and failed orders."""
        mock_regime.return_value = RegimeFilterResult(
            regime=RegimeSignal.BULLISH,
            action=RegimeAction.ALLOW_MOMENTUM,
            is_buying_allowed=True,
            regime_detail=_bullish_regime(),
        )
        mock_mom.return_value = _make_candidates(["AAPL", "MSFT"])
        mock_alloc.return_value = AllocationResult(
            positions=[
                PositionTarget(symbol="AAPL", target_shares=2.0, target_dollars=370.0, current_shares=0.0),
                PositionTarget(symbol="MSFT", target_shares=1.0, target_dollars=370.0, current_shares=0.0),
            ],
            total_capital=3700.0,
            allocated_capital=740.0,
        )
        mock_orders.return_value = [
            {"symbol": "AAPL", "side": "buy", "qty": 2.0, "notional": 370.0, "reason": "new_position"},
            {"symbol": "MSFT", "side": "buy", "qty": 1.0, "notional": 370.0, "reason": "new_position"},
        ]
        mock_execute.return_value = _make_execution_summary([
            _make_filled_order_result("AAPL", shares=2.0, dollars=370.0),
            _make_failed_order_result("MSFT", shares=1.0, dollars=370.0, error="timeout"),
        ])

        result = run_monthly_rebalance(
            prices=pd.DataFrame({"AAPL": [100.0], "MSFT": [200.0]}, index=pd.bdate_range("2026-01-01", periods=1)),
            universe_tickers=["AAPL", "MSFT"],
            current_holdings={},
            current_prices={"AAPL": 185.0, "MSFT": 370.0},
            total_capital=3700.0,
            paper=True,
            execute=True,
            check_market=False,
            rebalance_state_file=tmp_state_file,
            execution_log=execution_log,
        )

        entries = _read_log_lines(execution_log)
        order_entries = [e for e in entries if e["event_type"] == "order_executed"]
        assert len(order_entries) == 2

        # One should be filled (info), one should be failed (error)
        levels = {e["level"] for e in order_entries}
        assert "info" in levels
        assert "error" in levels

        # Complete entry should reflect failure count
        complete_entry = [e for e in entries if e["event_type"] == "rebalance_complete"][0]
        assert complete_entry["details"]["failed_orders"] == 1

        # State should have pending retry
        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.has_pending_retry

    def test_rebalance_without_execution_log(self, tmp_state_file):
        """run_monthly_rebalance should work fine without execution_log (backward compat)."""
        with patch("src.strategy.rebalancer.apply_regime_filter") as mock_regime:
            mock_regime.return_value = RegimeFilterResult(
                regime=RegimeSignal.BULLISH,
                action=RegimeAction.HOLD,
                is_buying_allowed=False,
                message="Neutral regime — holding",
            )

            result = run_monthly_rebalance(
                paper=True,
                execute=False,
                rebalance_state_file=tmp_state_file,
                # No execution_log parameter
            )

        assert result.action == RebalanceAction.HELD


# ---------------------------------------------------------------------------
# 9. API endpoint tests for execution logs and retry status
# ---------------------------------------------------------------------------


_has_fastapi = True
try:
    import fastapi
except ImportError:
    _has_fastapi = False


@pytest.mark.skipif(not _has_fastapi, reason="fastapi not installed")
class TestAPIExecutionLogEndpoint:
    """Test the /api/execution-logs endpoint."""

    def test_execution_logs_endpoint_returns_entries(self, tmp_log_dir):
        """GET /api/execution-logs should return log entries."""
        from fastapi.testclient import TestClient

        # Write some log entries
        log = ExecutionLog(log_dir=tmp_log_dir)
        log.log_rebalance_start(regime="bullish", capital=3700.0)
        log.log_order("AAPL", "buy", 2.0, 370.0, "filled", fill_price=185.0)
        log.log_rebalance_complete(action="rebalanced", total_orders=1, filled_orders=1)

        # Patch the log dir
        import src.api.app as app_module
        original_log_dir = app_module._LOG_DIR
        app_module._LOG_DIR = tmp_log_dir
        try:
            client = TestClient(app_module.app)
            response = client.get("/api/execution-logs")
            assert response.status_code == 200
            data = response.json()
            assert len(data["entries"]) == 3
            assert data["summary"]["total_entries"] == 3
        finally:
            app_module._LOG_DIR = original_log_dir

    def test_execution_logs_filter_by_event_type(self, tmp_log_dir):
        """GET /api/execution-logs?event_type=order_executed should filter."""
        from fastapi.testclient import TestClient

        log = ExecutionLog(log_dir=tmp_log_dir)
        log.log_rebalance_start(regime="bullish", capital=3700.0)
        log.log_order("AAPL", "buy", 2.0, 370.0, "filled")
        log.log_order("MSFT", "buy", 1.0, 370.0, "failed", error_message="timeout")

        import src.api.app as app_module
        original_log_dir = app_module._LOG_DIR
        app_module._LOG_DIR = tmp_log_dir
        try:
            client = TestClient(app_module.app)
            response = client.get("/api/execution-logs?event_type=order_executed")
            assert response.status_code == 200
            data = response.json()
            assert len(data["entries"]) == 2
            assert all(e["event_type"] == "order_executed" for e in data["entries"])
        finally:
            app_module._LOG_DIR = original_log_dir

    def test_execution_logs_filter_by_level(self, tmp_log_dir):
        """GET /api/execution-logs?level=error should filter errors only."""
        from fastapi.testclient import TestClient

        log = ExecutionLog(log_dir=tmp_log_dir)
        log.log_order("AAPL", "buy", 2.0, 370.0, "filled")
        log.log_order("MSFT", "buy", 1.0, 370.0, "failed", error_message="timeout")
        log.log_error("Something broke", error_type="RuntimeError", phase="test")

        import src.api.app as app_module
        original_log_dir = app_module._LOG_DIR
        app_module._LOG_DIR = tmp_log_dir
        try:
            client = TestClient(app_module.app)
            response = client.get("/api/execution-logs?level=error")
            assert response.status_code == 200
            data = response.json()
            assert len(data["entries"]) >= 1
            assert all(e["level"] == "error" for e in data["entries"])
        finally:
            app_module._LOG_DIR = original_log_dir


@pytest.mark.skipif(not _has_fastapi, reason="fastapi not installed")
class TestAPIRetryStatusEndpoint:
    """Test the /api/retry-status endpoint."""

    def test_retry_status_no_pending(self, tmp_state_file):
        """GET /api/retry-status with no pending should show clean state."""
        from fastapi.testclient import TestClient

        # Create an empty state file
        state = RebalanceState()
        save_rebalance_state(state, tmp_state_file)

        import src.api.app as app_module
        original_state_file = app_module._STATE_FILE
        app_module._STATE_FILE = tmp_state_file
        try:
            client = TestClient(app_module.app)
            response = client.get("/api/retry-status")
            assert response.status_code == 200
            data = response.json()
            assert data["has_pending_retry"] is False
            assert data["pending_order_count"] == 0
            assert data["consecutive_failures"] == 0
        finally:
            app_module._STATE_FILE = original_state_file

    def test_retry_status_with_pending(self, tmp_state_file):
        """GET /api/retry-status with pending orders should show details."""
        from fastapi.testclient import TestClient
        from src.trading.rebalance_state import (
            RebalanceAttempt,
            PendingOrder as StatePendingOrder,
            record_rebalance_failure,
            record_rebalance_start,
        )

        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.ORDER_EXECUTION,
            failure_reason="API timeout",
            pending_orders=[
                {"symbol": "AAPL", "side": "buy", "shares": 1.5,
                 "dollars": 250.0, "reason": "new_position",
                 "error_message": "timeout", "attempts": 1},
            ],
            total_orders=2,
            filled_orders=1,
            failed_orders=1,
        )
        save_rebalance_state(state, tmp_state_file)

        import src.api.app as app_module
        original_state_file = app_module._STATE_FILE
        app_module._STATE_FILE = tmp_state_file
        try:
            client = TestClient(app_module.app)
            response = client.get("/api/retry-status")
            assert response.status_code == 200
            data = response.json()
            assert data["has_pending_retry"] is True
            assert data["pending_order_count"] == 1
            assert data["consecutive_failures"] == 1
            assert data["current_failure_reason"] == "API timeout"
            assert data["current_failure_phase"] == "order_execution"
            assert len(data["pending_orders"]) == 1
            assert data["pending_orders"][0]["symbol"] == "AAPL"
        finally:
            app_module._STATE_FILE = original_state_file


# ---------------------------------------------------------------------------
# 10. Full rebalance retry logic
# ---------------------------------------------------------------------------


class TestFullRebalanceRetryLogic:
    """Test that full pipeline failures trigger full rebalance retries."""

    def test_should_retry_today_full_rebalance(self, tmp_state_file):
        """should_retry_today returns eligible for full rebalance retries
        (pipeline failed before orders, no pending_actions)."""
        from src.scheduler.retry_scheduler import should_retry_today, RetryConfig
        from datetime import date, timedelta

        state = RebalanceState()
        record_rebalance_start(state, regime_signal="checking")
        from src.trading.rebalance_state import record_rebalance_failure
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.REGIME_CHECK,
            failure_reason="API connection timeout",
            pending_orders=None,  # No pending orders — full pipeline failed
        )
        # Set completed_at to yesterday so backoff is satisfied
        state.current_attempt.completed_at = (
            datetime.now() - timedelta(days=2)
        ).isoformat()
        save_rebalance_state(state, tmp_state_file)

        # Verify state properties
        assert state.needs_retry is True
        assert state.has_pending_retry is False  # No pending orders
        from src.trading.rebalance_state import RetryType
        assert state.retry_type == RetryType.FULL_REBALANCE

        config = RetryConfig(max_retry_days=5)

        with patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.retry_scheduler.get_trading_days") as mock_gtd:
            # Make backoff return a date in the past
            mock_gtd.return_value = [date.today() - timedelta(days=1)]
            eligible, reason, loaded_state = should_retry_today(
                today=None,
                state_file=tmp_state_file,
                config=config,
            )

        assert eligible is True
        assert "full_rebalance_retry_eligible" in reason

    def test_should_retry_today_order_retry(self, tmp_state_file):
        """should_retry_today returns eligible for order-level retries."""
        from src.scheduler.retry_scheduler import should_retry_today, RetryConfig
        from datetime import date, timedelta

        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")
        from src.trading.rebalance_state import record_rebalance_failure
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.ORDER_EXECUTION,
            failure_reason="2 orders failed",
            pending_orders=[
                {"symbol": "AAPL", "side": "buy", "shares": 1.5,
                 "dollars": 250.0, "reason": "new_position"},
            ],
        )
        # Set completed_at to 2 days ago so backoff is satisfied
        state.current_attempt.completed_at = (
            datetime.now() - timedelta(days=2)
        ).isoformat()
        save_rebalance_state(state, tmp_state_file)

        from src.trading.rebalance_state import RetryType
        assert state.retry_type == RetryType.ORDER_RETRY

        config = RetryConfig(max_retry_days=5)

        with patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.retry_scheduler.get_trading_days") as mock_gtd:
            mock_gtd.return_value = [date.today() - timedelta(days=1)]
            eligible, reason, _ = should_retry_today(
                today=None,
                state_file=tmp_state_file,
                config=config,
            )

        assert eligible is True
        assert "retry_eligible" in reason
        assert "pending" in reason

    def test_should_retry_today_no_retry_needed(self, tmp_state_file):
        """should_retry_today returns False when no retry is needed."""
        from src.scheduler.retry_scheduler import should_retry_today, RetryConfig

        state = RebalanceState()  # Fresh state, no failures
        save_rebalance_state(state, tmp_state_file)

        config = RetryConfig()

        with patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True):
            eligible, reason, _ = should_retry_today(
                today=None,
                state_file=tmp_state_file,
                config=config,
            )

        assert eligible is False
        assert "no_pending_retry" in reason


class TestExecutionLogNewMethods:
    """Test new ExecutionLog methods."""

    def test_log_info(self, execution_log):
        """log_info writes an INFO event."""
        execution_log.log_info("System started", details={"version": "1.0"})
        entries = _read_log_lines(execution_log)
        assert len(entries) == 1
        assert entries[0]["event_type"] == "info"
        assert entries[0]["level"] == "info"
        assert "System started" in entries[0]["message"]
        assert entries[0]["details"]["version"] == "1.0"

    def test_log_full_rebalance_retry(self, execution_log):
        """log_full_rebalance_retry writes a structured retry event."""
        execution_log.log_full_rebalance_retry(
            attempt_number=2,
            consecutive_failures=1,
            failure_phase="regime_check",
            failure_reason="API timeout",
            outcome="success",
        )
        entries = _read_log_lines(execution_log)
        assert len(entries) == 1
        assert entries[0]["event_type"] == "full_rebalance_retry"
        assert entries[0]["level"] == "info"
        assert entries[0]["details"]["attempt_number"] == 2
        assert entries[0]["details"]["failure_phase"] == "regime_check"
        assert entries[0]["details"]["outcome"] == "success"

    def test_log_full_rebalance_retry_failure(self, execution_log):
        """log_full_rebalance_retry with non-success outcome logs as warning."""
        execution_log.log_full_rebalance_retry(
            attempt_number=3,
            consecutive_failures=2,
            failure_phase="momentum_scoring",
            failure_reason="No data",
            outcome="failed",
        )
        entries = _read_log_lines(execution_log)
        assert len(entries) == 1
        assert entries[0]["level"] == "warning"


class TestMomentumSchedulerFullRebalanceRetry:
    """Test MomentumScheduler handles full rebalance retries."""

    def test_scheduler_triggers_full_rebalance_retry(self, tmp_path):
        """Scheduler should detect FULL_REBALANCE retry type and
        re-run the rebalance pipeline."""
        from src.scheduler.scheduler import MomentumScheduler
        from datetime import timedelta

        state_file = str(tmp_path / "state" / "rebalance_state.json")
        log_dir = str(tmp_path / "logs")
        os.makedirs(os.path.dirname(state_file), exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Set up state with a full pipeline failure (no pending orders)
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="checking")
        from src.trading.rebalance_state import record_rebalance_failure
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.REGIME_CHECK,
            failure_reason="Network error",
        )
        # Set completed_at before test_date so backoff is satisfied
        state.current_attempt.completed_at = "2026-03-12T10:00:00"
        save_rebalance_state(state, state_file)

        # Create a mock rebalance function that returns a real RebalanceResult
        from src.strategy.rebalancer import RebalanceResult
        mock_result = RebalanceResult(
            action=RebalanceAction.REBALANCED,
            orders_filled=5,
            orders_executed=5,
        )

        mock_rebalance = MagicMock(return_value=mock_result)

        scheduler = MomentumScheduler(
            paper=True,
            execute=True,
            state_file=state_file,
            log_dir=log_dir,
            rebalance_fn=mock_rebalance,
        )

        # Run on a non-first-of-month trading day
        from datetime import date
        test_date = date(2026, 3, 15)

        with patch("src.scheduler.scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False), \
             patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.retry_scheduler.get_trading_days", return_value=[date(2026, 3, 13)]):
            result = scheduler.run_daily_check(check_date=test_date)

        assert "full_rebalance_retry" in result
        assert mock_rebalance.called

    def test_scheduler_handles_order_retry_separately(self, tmp_path):
        """Scheduler should use order retry path for ORDER_RETRY type."""
        from src.scheduler.scheduler import MomentumScheduler
        from datetime import timedelta

        state_file = str(tmp_path / "state" / "rebalance_state.json")
        log_dir = str(tmp_path / "logs")
        os.makedirs(os.path.dirname(state_file), exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Set up state with pending orders (order-level failure)
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")
        from src.trading.rebalance_state import record_rebalance_failure
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.ORDER_EXECUTION,
            failure_reason="AAPL order failed",
            pending_orders=[
                {"symbol": "AAPL", "side": "buy", "shares": 1.5,
                 "dollars": 250.0, "reason": "new_position"},
            ],
        )
        # Set completed_at before test_date so backoff is satisfied
        state.current_attempt.completed_at = "2026-03-12T10:00:00"
        save_rebalance_state(state, state_file)

        mock_rebalance = MagicMock()

        from src.scheduler.retry_scheduler import RetryResult
        mock_retry = MagicMock(return_value=RetryResult(
            attempted=True,
            orders_retried=1,
            orders_filled=1,
            reason="retry_success",
        ))

        scheduler = MomentumScheduler(
            paper=True,
            execute=True,
            state_file=state_file,
            log_dir=log_dir,
            rebalance_fn=mock_rebalance,
            retry_fn=mock_retry,
        )

        from datetime import date
        test_date = date(2026, 3, 15)

        with patch("src.scheduler.scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False), \
             patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.retry_scheduler.get_trading_days", return_value=[date(2026, 3, 13)]):
            result = scheduler.run_daily_check(check_date=test_date)

        assert "retry:" in result
        # Should NOT call rebalance_fn — it should use retry path
        assert not mock_rebalance.called
        assert mock_retry.called


class TestRebalanceSchedulerFullRebalanceRetry:
    """Test RebalanceScheduler handles full rebalance retries."""

    def test_rebalance_scheduler_full_retry(self, tmp_path):
        """RebalanceScheduler should detect FULL_REBALANCE and re-run pipeline."""
        from src.scheduler.rebalance_scheduler import RebalanceScheduler
        from datetime import timedelta

        state_dir = tmp_path / "state"
        state_dir.mkdir(parents=True)

        # Set up state with a full pipeline failure
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="checking")
        from src.trading.rebalance_state import record_rebalance_failure
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.MOMENTUM_SCORING,
            failure_reason="Insufficient price data",
        )
        # Set completed_at before test_date so backoff is satisfied
        state.current_attempt.completed_at = "2026-03-12T10:00:00"
        state_file = str(state_dir / "rebalance_state.json")
        save_rebalance_state(state, state_file)

        mock_rebalance = MagicMock(return_value={"status": "completed"})

        scheduler = RebalanceScheduler(
            paper=True,
            execute=True,
            state_dir=state_dir,
            rebalance_callback=mock_rebalance,
        )

        from datetime import date
        test_date = date(2026, 3, 15)

        with patch("src.scheduler.rebalance_scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.rebalance_scheduler.is_rebalance_day", return_value=False), \
             patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.retry_scheduler.get_trading_days", return_value=[date(2026, 3, 13)]):
            result = scheduler._execute_daily_check(test_date)

        assert "full_rebalance_retry" in result["actions_taken"]
        assert mock_rebalance.called


# ---------------------------------------------------------------------------
# 11. End-to-end: pipeline failure → full retry → success
# ---------------------------------------------------------------------------


class TestEndToEndFullRebalanceRetry:
    """End-to-end test: pipeline fails → state saved → next day retries full pipeline."""

    def test_regime_failure_then_retry_success(self, tmp_state_file, execution_log):
        """Full flow: regime check fails → state records failure →
        next trading day → full pipeline retried → succeeds."""

        # Day 1: Regime check fails
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="checking")

        execution_log.log_rebalance_start(
            regime="checking", capital=3700.0,
        )
        execution_log.log_error(
            message="Regime check failed: API timeout",
            error_type="ConnectionError",
            phase="regime_check",
        )

        from src.trading.rebalance_state import record_rebalance_failure
        from datetime import timedelta
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.REGIME_CHECK,
            failure_reason="API timeout",
        )
        # Set completed_at to 2 days ago so backoff is satisfied for Day 2 check
        state.current_attempt.completed_at = (
            datetime.now() - timedelta(days=2)
        ).isoformat()
        save_rebalance_state(state, tmp_state_file)

        # Verify state after failure
        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.needs_retry is True
        from src.trading.rebalance_state import RetryType
        assert loaded.retry_type == RetryType.FULL_REBALANCE
        assert loaded.consecutive_failures == 1
        assert loaded.last_failure_reason == "API timeout"
        assert loaded.last_failure_phase == "regime_check"

        # Day 2: Check eligibility
        from src.scheduler.retry_scheduler import should_retry_today, RetryConfig
        from datetime import date
        config = RetryConfig(max_retry_days=5)

        with patch("src.scheduler.retry_scheduler.is_trading_day", return_value=True), \
             patch("src.scheduler.retry_scheduler.get_trading_days") as mock_gtd:
            mock_gtd.return_value = [date.today() - timedelta(days=1)]
            eligible, reason, _ = should_retry_today(
                today=None,
                state_file=tmp_state_file,
                config=config,
            )

        assert eligible is True
        assert "full_rebalance_retry_eligible" in reason

        # Day 2: Full rebalance retried successfully
        execution_log.log_full_rebalance_retry(
            attempt_number=2,
            consecutive_failures=1,
            failure_phase="regime_check",
            failure_reason="API timeout",
            outcome="success",
        )

        # Verify all log entries
        entries = _read_log_lines(execution_log)
        event_types = [e["event_type"] for e in entries]
        assert "rebalance_start" in event_types
        assert "error" in event_types
        assert "full_rebalance_retry" in event_types
