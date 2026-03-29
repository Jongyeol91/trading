"""Tests for rebalancing failure detection and state persistence.

Sub-AC 1 of AC 8: Verifies that rebalancing outcomes (success/failure) are
tracked with failure reason, timestamp, and pending state in a persistent store,
so the system knows a retry is needed on the next trading day.

Test categories:
1. RetryType detection — ORDER_RETRY vs FULL_REBALANCE vs NONE
2. needs_retry property — covers all failure types
3. Failure metadata accessors — last_failure_reason, phase, timestamp
4. get_retry_summary — dashboard-ready summary dict
5. State persistence round-trip — save/load preserves retry state
6. _determine_failure_phase — infers failure phase from result state
7. _record_rebalance_outcome with ERROR actions — records full rebalance retry
8. End-to-end: failure -> persist -> load -> detect retry needed
"""

import json
import os
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from src.strategy.rebalancer import (
    RebalanceAction,
    RebalanceResult,
    _build_pending_from_result,
    _determine_failure_phase,
    _record_rebalance_outcome,
)
from src.trading.executor import ExecutionSummary, OrderResult, OrderStatus
from src.trading.rebalance_state import (
    PendingOrder,
    RebalanceAttempt,
    RebalancePhase,
    RebalanceState,
    RebalanceStatus,
    RetryType,
    load_rebalance_state,
    record_rebalance_failure,
    record_rebalance_start,
    record_rebalance_success,
    save_rebalance_state,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


def _make_state_with_order_failure() -> RebalanceState:
    """State with a failed attempt that has pending orders (order-level failure)."""
    attempt = RebalanceAttempt(
        attempt_id="test-order-fail",
        started_at="2026-03-01T09:30:00",
        completed_at="2026-03-01T09:35:00",
        status=RebalanceStatus.RETRY_SCHEDULED,
        regime_signal="bullish",
        failure_phase="order_execution",
        failure_reason="2 orders failed: timeout",
        total_orders=5,
        filled_orders=3,
        failed_orders=2,
        pending_actions=[
            PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0,
                         reason="new_position", error_message="timeout", attempts=1),
            PendingOrder(symbol="MSFT", side="buy", shares=0.8, dollars=300.0,
                         reason="new_position", error_message="timeout", attempts=1),
        ],
    )
    return RebalanceState(
        current_attempt=attempt,
        consecutive_failures=1,
    )


def _make_state_with_pipeline_failure() -> RebalanceState:
    """State with a failed attempt at a pre-execution phase (no pending orders)."""
    attempt = RebalanceAttempt(
        attempt_id="test-pipeline-fail",
        started_at="2026-03-01T09:30:00",
        completed_at="2026-03-01T09:31:00",
        status=RebalanceStatus.FAILED,
        regime_signal="checking",
        failure_phase="regime_check",
        failure_reason="API timeout fetching SPY prices",
        total_orders=0,
        filled_orders=0,
        failed_orders=0,
        pending_actions=[],
    )
    return RebalanceState(
        current_attempt=attempt,
        consecutive_failures=1,
    )


def _make_state_success() -> RebalanceState:
    """State with a successful last attempt."""
    attempt = RebalanceAttempt(
        attempt_id="test-success",
        started_at="2026-03-01T09:30:00",
        completed_at="2026-03-01T09:35:00",
        status=RebalanceStatus.SUCCESS,
        regime_signal="bullish",
        failure_phase="",
        failure_reason="",
        total_orders=10,
        filled_orders=10,
        failed_orders=0,
        pending_actions=[],
    )
    return RebalanceState(
        current_attempt=attempt,
        consecutive_failures=0,
        last_successful_rebalance="2026-03-01T09:35:00",
    )


@pytest.fixture
def tmp_state_file(tmp_path):
    return str(tmp_path / "rebalance_state.json")


# ---------------------------------------------------------------------------
# 1. RetryType detection
# ---------------------------------------------------------------------------


class TestRetryTypeDetection:
    """Test that retry_type correctly differentiates failure types."""

    def test_order_failure_returns_order_retry(self):
        """State with pending orders should return ORDER_RETRY."""
        state = _make_state_with_order_failure()
        assert state.retry_type == RetryType.ORDER_RETRY

    def test_pipeline_failure_returns_full_rebalance(self):
        """State with FAILED status and no pending orders -> FULL_REBALANCE."""
        state = _make_state_with_pipeline_failure()
        assert state.retry_type == RetryType.FULL_REBALANCE

    def test_success_returns_none(self):
        """Successful state should return NONE."""
        state = _make_state_success()
        assert state.retry_type == RetryType.NONE

    def test_empty_state_returns_none(self):
        """Fresh state with no attempts should return NONE."""
        state = RebalanceState()
        assert state.retry_type == RetryType.NONE

    def test_in_progress_returns_none(self):
        """IN_PROGRESS state should return NONE (not a failure)."""
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="checking")
        assert state.retry_type == RetryType.NONE

    def test_partial_with_pending_orders(self):
        """PARTIAL status with pending orders -> ORDER_RETRY."""
        attempt = RebalanceAttempt(
            attempt_id="partial",
            status=RebalanceStatus.PARTIAL,
            pending_actions=[
                PendingOrder(symbol="AAPL", side="buy", shares=1.0, dollars=100.0),
            ],
        )
        state = RebalanceState(current_attempt=attempt)
        assert state.retry_type == RetryType.ORDER_RETRY

    def test_partial_without_pending_orders(self):
        """PARTIAL status without pending orders -> FULL_REBALANCE."""
        attempt = RebalanceAttempt(
            attempt_id="partial-no-pending",
            status=RebalanceStatus.PARTIAL,
            pending_actions=[],
        )
        state = RebalanceState(current_attempt=attempt)
        assert state.retry_type == RetryType.FULL_REBALANCE


# ---------------------------------------------------------------------------
# 2. needs_retry property
# ---------------------------------------------------------------------------


class TestNeedsRetry:
    """Test that needs_retry covers all failure types."""

    def test_order_failure_needs_retry(self):
        state = _make_state_with_order_failure()
        assert state.needs_retry is True

    def test_pipeline_failure_needs_retry(self):
        state = _make_state_with_pipeline_failure()
        assert state.needs_retry is True

    def test_success_no_retry(self):
        state = _make_state_success()
        assert state.needs_retry is False

    def test_empty_state_no_retry(self):
        state = RebalanceState()
        assert state.needs_retry is False

    def test_in_progress_no_retry(self):
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="checking")
        assert state.needs_retry is False

    def test_pending_status_needs_retry_false(self):
        """PENDING status (not yet started) should not need retry."""
        attempt = RebalanceAttempt(status=RebalanceStatus.PENDING)
        state = RebalanceState(current_attempt=attempt)
        assert state.needs_retry is False


# ---------------------------------------------------------------------------
# 3. Failure metadata accessors
# ---------------------------------------------------------------------------


class TestFailureMetadataAccessors:
    """Test last_failure_reason, last_failure_phase, last_failure_timestamp."""

    def test_order_failure_metadata(self):
        state = _make_state_with_order_failure()
        assert state.last_failure_reason == "2 orders failed: timeout"
        assert state.last_failure_phase == "order_execution"
        assert state.last_failure_timestamp == "2026-03-01T09:35:00"

    def test_pipeline_failure_metadata(self):
        state = _make_state_with_pipeline_failure()
        assert state.last_failure_reason == "API timeout fetching SPY prices"
        assert state.last_failure_phase == "regime_check"
        assert state.last_failure_timestamp == "2026-03-01T09:31:00"

    def test_success_returns_empty_metadata(self):
        state = _make_state_success()
        assert state.last_failure_reason == ""
        assert state.last_failure_phase == ""
        assert state.last_failure_timestamp == ""

    def test_empty_state_returns_empty_metadata(self):
        state = RebalanceState()
        assert state.last_failure_reason == ""
        assert state.last_failure_phase == ""
        assert state.last_failure_timestamp == ""


# ---------------------------------------------------------------------------
# 4. get_retry_summary
# ---------------------------------------------------------------------------


class TestGetRetrySummary:
    """Test the dashboard-ready retry summary dict."""

    def test_order_failure_summary(self):
        state = _make_state_with_order_failure()
        summary = state.get_retry_summary()

        assert summary["needs_retry"] is True
        assert summary["retry_type"] == "order_retry"
        assert summary["consecutive_failures"] == 1
        assert summary["last_failure_reason"] == "2 orders failed: timeout"
        assert summary["last_failure_phase"] == "order_execution"
        assert summary["last_failure_timestamp"] == "2026-03-01T09:35:00"
        assert summary["pending_order_count"] == 2
        assert summary["last_successful_rebalance"] == ""

    def test_pipeline_failure_summary(self):
        state = _make_state_with_pipeline_failure()
        summary = state.get_retry_summary()

        assert summary["needs_retry"] is True
        assert summary["retry_type"] == "full_rebalance"
        assert summary["pending_order_count"] == 0
        assert summary["last_failure_phase"] == "regime_check"

    def test_success_summary(self):
        state = _make_state_success()
        summary = state.get_retry_summary()

        assert summary["needs_retry"] is False
        assert summary["retry_type"] == "none"
        assert summary["consecutive_failures"] == 0
        assert summary["last_successful_rebalance"] == "2026-03-01T09:35:00"

    def test_empty_state_summary(self):
        state = RebalanceState()
        summary = state.get_retry_summary()

        assert summary["needs_retry"] is False
        assert summary["retry_type"] == "none"
        assert summary["pending_order_count"] == 0


# ---------------------------------------------------------------------------
# 5. State persistence round-trip
# ---------------------------------------------------------------------------


class TestStatePersistenceRoundTrip:
    """Test that retry state survives save/load cycles."""

    def test_order_failure_round_trip(self, tmp_state_file):
        """Save and load state with order-level failure and pending orders."""
        state = _make_state_with_order_failure()
        save_rebalance_state(state, tmp_state_file)

        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.needs_retry is True
        assert loaded.retry_type == RetryType.ORDER_RETRY
        assert loaded.consecutive_failures == 1
        assert len(loaded.pending_orders) == 2
        assert loaded.pending_orders[0].symbol == "AAPL"
        assert loaded.pending_orders[1].symbol == "MSFT"
        assert loaded.last_failure_reason == "2 orders failed: timeout"

    def test_pipeline_failure_round_trip(self, tmp_state_file):
        """Save and load state with pipeline-level failure."""
        state = _make_state_with_pipeline_failure()
        save_rebalance_state(state, tmp_state_file)

        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.needs_retry is True
        assert loaded.retry_type == RetryType.FULL_REBALANCE
        assert loaded.last_failure_phase == "regime_check"
        assert loaded.last_failure_reason == "API timeout fetching SPY prices"
        assert len(loaded.pending_orders) == 0

    def test_success_round_trip(self, tmp_state_file):
        """Save and load successful state."""
        state = _make_state_success()
        save_rebalance_state(state, tmp_state_file)

        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.needs_retry is False
        assert loaded.retry_type == RetryType.NONE
        assert loaded.last_successful_rebalance == "2026-03-01T09:35:00"

    def test_needs_retry_and_retry_type_in_json(self, tmp_state_file):
        """Serialized JSON should include needs_retry and retry_type fields."""
        state = _make_state_with_order_failure()
        save_rebalance_state(state, tmp_state_file)

        with open(tmp_state_file) as f:
            data = json.load(f)

        assert data["needs_retry"] is True
        assert data["retry_type"] == "order_retry"

    def test_consecutive_failures_persisted(self, tmp_state_file):
        """Consecutive failure count should survive round-trip."""
        state = RebalanceState()
        for i in range(4):
            record_rebalance_start(state, regime_signal="bullish")
            record_rebalance_failure(
                state,
                failure_phase=RebalancePhase.ORDER_EXECUTION,
                failure_reason=f"Failure {i + 1}",
                pending_orders=[
                    {"symbol": "AAPL", "side": "buy", "shares": 1.0,
                     "dollars": 100.0, "reason": "new_position"},
                ],
            )

        assert state.consecutive_failures == 4
        save_rebalance_state(state, tmp_state_file)

        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.consecutive_failures == 4
        assert loaded.needs_retry is True

    def test_atomic_write_no_corruption(self, tmp_state_file):
        """State file should use atomic write (write-then-rename)."""
        state = _make_state_with_order_failure()
        save_rebalance_state(state, tmp_state_file)

        # Verify file exists and is valid JSON
        assert os.path.exists(tmp_state_file)
        with open(tmp_state_file) as f:
            data = json.load(f)
        assert "current_attempt" in data

        # Verify no temp file left behind
        assert not os.path.exists(tmp_state_file + ".tmp")

    def test_load_missing_file_returns_fresh_state(self):
        """Loading a non-existent file should return empty state."""
        state = load_rebalance_state("/nonexistent/path/state.json")
        assert state.needs_retry is False
        assert state.retry_type == RetryType.NONE
        assert state.consecutive_failures == 0

    def test_load_corrupted_file_returns_fresh_state(self, tmp_state_file):
        """Loading a corrupted JSON file should return empty state."""
        os.makedirs(os.path.dirname(tmp_state_file), exist_ok=True)
        with open(tmp_state_file, "w") as f:
            f.write("{corrupted json data!!!")

        state = load_rebalance_state(tmp_state_file)
        assert state.needs_retry is False
        assert state.retry_type == RetryType.NONE


# ---------------------------------------------------------------------------
# 6. _determine_failure_phase
# ---------------------------------------------------------------------------


class TestDetermineFailurePhase:
    """Test that _determine_failure_phase correctly infers the phase from result state."""

    def test_no_data_returns_regime_check(self):
        """Result with no data at all -> failed at regime check."""
        result = RebalanceResult(action=RebalanceAction.ERROR)
        assert _determine_failure_phase(result) == RebalancePhase.REGIME_CHECK

    def test_with_regime_result_returns_momentum_scoring(self):
        """Result with regime result but no candidates -> momentum scoring failed."""
        from src.data.market_regime import MarketRegimeResult, RegimeSignal
        result = RebalanceResult(
            action=RebalanceAction.ERROR,
            regime_result=MarketRegimeResult(
                current_price=450.0,
                sma_value=430.0,
                signal=RegimeSignal.BULLISH,
                proxy_ticker="SPY",
                sma_window=200,
                pct_above_sma=4.65,
                price_date="2026-03-01",
            ),
        )
        assert _determine_failure_phase(result) == RebalancePhase.MOMENTUM_SCORING

    def test_with_candidates_returns_allocation(self):
        """Result with momentum candidates but no allocation -> allocation failed."""
        from src.strategy.momentum import MomentumCandidate
        result = RebalanceResult(
            action=RebalanceAction.ERROR,
            momentum_candidates=[
                MomentumCandidate(symbol="AAPL", score=0.5, rank=1, lookback_return=0.5),
            ],
        )
        assert _determine_failure_phase(result) == RebalancePhase.ALLOCATION

    def test_with_allocation_returns_order_generation(self):
        """Result with allocation but no orders -> order generation failed."""
        from src.strategy.allocation import AllocationResult
        result = RebalanceResult(
            action=RebalanceAction.ERROR,
            allocation=AllocationResult(
                positions=[], total_capital=3700.0, allocated_capital=0.0,
            ),
        )
        assert _determine_failure_phase(result) == RebalancePhase.ORDER_GENERATION

    def test_with_orders_returns_order_generation(self):
        """Result with generated orders but no execution summary."""
        result = RebalanceResult(
            action=RebalanceAction.ERROR,
            orders_generated=[{"symbol": "AAPL", "side": "buy"}],
        )
        assert _determine_failure_phase(result) == RebalancePhase.ORDER_GENERATION

    def test_with_execution_summary_returns_order_execution(self):
        """Result with execution summary -> order execution phase."""
        summary = _make_execution_summary([
            _make_failed_order_result("AAPL"),
        ])
        result = RebalanceResult(
            action=RebalanceAction.ERROR,
            execution_summary=summary,
        )
        assert _determine_failure_phase(result) == RebalancePhase.ORDER_EXECUTION


# ---------------------------------------------------------------------------
# 7. _record_rebalance_outcome with ERROR actions
# ---------------------------------------------------------------------------


class TestRecordRebalanceOutcomeErrors:
    """Test that _record_rebalance_outcome correctly handles ERROR action results."""

    def test_regime_check_error_records_full_rebalance_failure(self, tmp_state_file):
        """Error at regime check should record FAILED with no pending orders."""
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="checking")

        result = RebalanceResult(
            action=RebalanceAction.ERROR,
            error_message="API timeout fetching SPY prices",
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

        _record_rebalance_outcome(
            rebalance_state=state,
            result=result,
            rebalance_state_file=tmp_state_file,
        )

        assert state.needs_retry is True
        assert state.retry_type == RetryType.FULL_REBALANCE
        assert state.last_failure_reason == "API timeout fetching SPY prices"
        assert state.last_failure_phase == "regime_check"
        assert state.consecutive_failures == 1

        # Verify persisted
        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.needs_retry is True
        assert loaded.retry_type == RetryType.FULL_REBALANCE

    def test_momentum_scoring_error_records_failure(self, tmp_state_file):
        """Error at momentum scoring should record FAILED at momentum phase."""
        from src.data.market_regime import MarketRegimeResult, RegimeSignal

        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")

        result = RebalanceResult(
            action=RebalanceAction.ERROR,
            error_message="Insufficient price data for momentum scoring",
            regime_result=MarketRegimeResult(
                current_price=450.0, sma_value=430.0,
                signal=RegimeSignal.BULLISH, proxy_ticker="SPY",
                sma_window=200, pct_above_sma=4.65, price_date="2026-03-01",
            ),
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

        _record_rebalance_outcome(
            rebalance_state=state,
            result=result,
            rebalance_state_file=tmp_state_file,
        )

        assert state.needs_retry is True
        assert state.retry_type == RetryType.FULL_REBALANCE
        assert state.last_failure_phase == "momentum_scoring"

    def test_order_execution_error_with_partial_fills(self, tmp_state_file):
        """Error with some filled and some failed orders -> ORDER_RETRY."""
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")

        summary = _make_execution_summary([
            _make_filled_order_result("AAPL"),
            _make_failed_order_result("MSFT", error="insufficient buying power"),
        ])

        result = RebalanceResult(
            action=RebalanceAction.REBALANCED,
            execution_summary=summary,
            orders_executed=2,
            orders_filled=1,
            orders_failed=1,
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

        _record_rebalance_outcome(
            rebalance_state=state,
            result=result,
            rebalance_state_file=tmp_state_file,
        )

        assert state.needs_retry is True
        assert state.retry_type == RetryType.ORDER_RETRY
        assert len(state.pending_orders) == 1
        assert state.pending_orders[0].symbol == "MSFT"

    def test_success_clears_retry_state(self, tmp_state_file):
        """Successful rebalance should clear any retry state."""
        state = RebalanceState(consecutive_failures=3)
        record_rebalance_start(state, regime_signal="bullish")

        summary = _make_execution_summary([
            _make_filled_order_result("AAPL"),
            _make_filled_order_result("MSFT"),
        ])

        result = RebalanceResult(
            action=RebalanceAction.REBALANCED,
            execution_summary=summary,
            orders_executed=2,
            orders_filled=2,
            orders_failed=0,
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

        _record_rebalance_outcome(
            rebalance_state=state,
            result=result,
            rebalance_state_file=tmp_state_file,
        )

        assert state.needs_retry is False
        assert state.retry_type == RetryType.NONE
        assert state.consecutive_failures == 0


# ---------------------------------------------------------------------------
# 8. End-to-end: failure -> persist -> load -> detect retry
# ---------------------------------------------------------------------------


class TestEndToEndFailureDetection:
    """Test the complete lifecycle of failure detection and state persistence."""

    def test_regime_failure_persist_load_detect(self, tmp_state_file):
        """Full lifecycle: regime check fails -> state persisted -> loaded -> retry detected."""
        # Step 1: Rebalance attempt fails at regime check
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="checking")
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.REGIME_CHECK,
            failure_reason="Network error fetching SPY data",
        )
        save_rebalance_state(state, tmp_state_file)

        # Step 2: Process restarts, loads state
        loaded = load_rebalance_state(tmp_state_file)

        # Step 3: Detect that retry is needed
        assert loaded.needs_retry is True
        assert loaded.retry_type == RetryType.FULL_REBALANCE
        assert loaded.last_failure_reason == "Network error fetching SPY data"
        assert loaded.last_failure_phase == "regime_check"
        assert loaded.consecutive_failures == 1

        # Step 4: Retry summary is correct
        summary = loaded.get_retry_summary()
        assert summary["needs_retry"] is True
        assert summary["retry_type"] == "full_rebalance"
        assert summary["pending_order_count"] == 0

    def test_order_failure_persist_retry_success(self, tmp_state_file):
        """Order failure -> persist -> load -> retry succeeds -> state cleared."""
        # Step 1: Initial rebalance with partial failure
        state = RebalanceState()
        record_rebalance_start(state, regime_signal="bullish")
        record_rebalance_failure(
            state,
            failure_phase=RebalancePhase.ORDER_EXECUTION,
            failure_reason="1 order timed out",
            pending_orders=[
                {"symbol": "AAPL", "side": "buy", "shares": 2.0,
                 "dollars": 370.0, "reason": "new_position",
                 "error_message": "timeout"},
            ],
            total_orders=3,
            filled_orders=2,
            failed_orders=1,
        )
        save_rebalance_state(state, tmp_state_file)

        # Step 2: Load and verify retry needed
        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.needs_retry is True
        assert loaded.retry_type == RetryType.ORDER_RETRY
        assert len(loaded.pending_orders) == 1

        # Step 3: Retry succeeds
        record_rebalance_success(loaded, total_orders=1, filled_orders=1)
        save_rebalance_state(loaded, tmp_state_file)

        # Step 4: Final state is clear
        final = load_rebalance_state(tmp_state_file)
        assert final.needs_retry is False
        assert final.retry_type == RetryType.NONE
        assert final.consecutive_failures == 0
        assert final.last_successful_rebalance != ""

    def test_multiple_consecutive_failures(self, tmp_state_file):
        """Multiple consecutive failures increment counter correctly."""
        state = RebalanceState()

        for i in range(5):
            record_rebalance_start(state, regime_signal="bullish")
            record_rebalance_failure(
                state,
                failure_phase=RebalancePhase.REGIME_CHECK,
                failure_reason=f"Failure attempt {i + 1}",
            )
            save_rebalance_state(state, tmp_state_file)

            loaded = load_rebalance_state(tmp_state_file)
            assert loaded.consecutive_failures == i + 1
            assert loaded.needs_retry is True

    def test_success_after_failures_resets_counter(self, tmp_state_file):
        """Success after multiple failures resets consecutive_failures to 0."""
        state = RebalanceState()

        # 3 failures
        for i in range(3):
            record_rebalance_start(state, regime_signal="bullish")
            record_rebalance_failure(
                state,
                failure_phase=RebalancePhase.ORDER_EXECUTION,
                failure_reason=f"Failure {i + 1}",
                pending_orders=[
                    {"symbol": "AAPL", "side": "buy", "shares": 1.0,
                     "dollars": 100.0, "reason": "new_position"},
                ],
            )

        assert state.consecutive_failures == 3

        # Then success
        record_rebalance_start(state, regime_signal="bullish")
        record_rebalance_success(state, total_orders=5, filled_orders=5)
        save_rebalance_state(state, tmp_state_file)

        loaded = load_rebalance_state(tmp_state_file)
        assert loaded.consecutive_failures == 0
        assert loaded.needs_retry is False
        assert loaded.last_successful_rebalance != ""

    def test_to_dict_includes_retry_fields(self, tmp_state_file):
        """to_dict() should include needs_retry and retry_type for API/dashboard use."""
        state = _make_state_with_order_failure()
        d = state.to_dict()
        assert d["needs_retry"] is True
        assert d["retry_type"] == "order_retry"

        state2 = _make_state_with_pipeline_failure()
        d2 = state2.to_dict()
        assert d2["needs_retry"] is True
        assert d2["retry_type"] == "full_rebalance"

        state3 = _make_state_success()
        d3 = state3.to_dict()
        assert d3["needs_retry"] is False
        assert d3["retry_type"] == "none"
