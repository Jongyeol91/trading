"""Tests for the scheduler module (MomentumScheduler).

Tests cover:
- Daily check routing logic (first trading day vs normal day vs non-trading day)
- Rebalance triggering on first trading day of month
- Retry triggering when pending orders exist
- Stop-loss check runs on every trading day
- Scheduler status tracking
- APScheduler integration (start/stop)
- Manual trigger
- Error handling and fault tolerance
"""

import threading
from datetime import date, datetime
from unittest.mock import MagicMock, patch

import pytest

from src.scheduler.scheduler import (
    DEFAULT_STATE_FILE,
    MomentumScheduler,
    SchedulerStatus,
)
from src.trading.rebalance_state import (
    PendingOrder,
    RebalanceAttempt,
    RebalanceState,
    RebalanceStatus,
)


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def tmp_dirs(tmp_path):
    """Create temporary state and log directories."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    state_file = str(state_dir / "rebalance_state.json")
    return str(log_dir), state_file


@pytest.fixture
def mock_rebalance_fn():
    """A mock rebalance function that returns a minimal result and logs to execution_log."""
    result = MagicMock()
    result.action = MagicMock()
    result.action.value = "rebalanced"
    result.orders_executed = 5
    result.orders_filled = 5
    result.orders_failed = 0
    result.momentum_candidates = [MagicMock()] * 10
    result.regime_result = MagicMock()
    result.regime_result.signal = MagicMock()
    result.regime_result.signal.value = "bullish"
    result.duration_seconds = 2.5
    result.error_message = ""

    def _rebalance_fn(**kwargs):
        # Write to execution_log if provided (mirrors real run_monthly_rebalance behavior)
        execution_log = kwargs.get("execution_log")
        if execution_log:
            execution_log.log_rebalance_start(regime="bullish", capital=3700.0)
            execution_log.log_rebalance_complete(
                action="rebalanced", total_orders=5, filled_orders=5,
            )
        return result

    return MagicMock(side_effect=_rebalance_fn)


@pytest.fixture
def mock_retry_fn():
    """A mock retry function."""
    result = MagicMock()
    result.is_success = True
    result.orders_filled = 2
    result.orders_attempted = 2
    return MagicMock(return_value=result)


@pytest.fixture
def mock_stop_loss_fn():
    """A mock stop-loss function."""
    return MagicMock(return_value="no_triggers")


@pytest.fixture
def scheduler(tmp_dirs, mock_rebalance_fn, mock_retry_fn, mock_stop_loss_fn):
    """Create a MomentumScheduler with mocked functions."""
    log_dir, state_file = tmp_dirs
    return MomentumScheduler(
        paper=True,
        execute=True,
        state_file=state_file,
        log_dir=log_dir,
        rebalance_fn=mock_rebalance_fn,
        retry_fn=mock_retry_fn,
        stop_loss_fn=mock_stop_loss_fn,
    )


# ── SchedulerStatus tests ──────────────────────────────────────────────────


class TestSchedulerStatus:
    def test_initial_state(self):
        status = SchedulerStatus()
        assert status.is_running is False
        assert status.total_runs == 0
        assert status.errors_today == 0

    def test_record_check(self):
        status = SchedulerStatus()
        status.record_check("test result")
        assert status.total_runs == 1
        assert status.last_check_result == "test result"
        assert status.last_check_time is not None

    def test_record_error(self):
        status = SchedulerStatus()
        status.record_error()
        status.record_error()
        assert status.errors_today == 2

    def test_to_dict(self):
        status = SchedulerStatus()
        status.record_check("ok")
        d = status.to_dict()
        assert "is_running" in d
        assert "last_check_result" in d
        assert d["total_runs"] == 1


# ── Daily check routing tests ──────────────────────────────────────────────


class TestDailyCheckRouting:
    """Test that run_daily_check routes correctly based on date."""

    @patch("src.scheduler.scheduler.is_trading_day", return_value=False)
    def test_skip_non_trading_day(self, mock_td, scheduler):
        result = scheduler.run_daily_check(check_date=date(2026, 1, 3))  # Saturday
        assert "Not a trading day" in result
        # Rebalance should not have been called
        scheduler._rebalance_fn.assert_not_called()
        scheduler._retry_fn.assert_not_called()

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=True)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_first_trading_day_triggers_rebalance(self, mock_td, mock_ftd, scheduler):
        result = scheduler.run_daily_check(check_date=date(2026, 3, 2))
        assert "rebalance:" in result
        scheduler._rebalance_fn.assert_called_once()

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_normal_trading_day_no_rebalance(self, mock_td, mock_ftd, scheduler):
        result = scheduler.run_daily_check(check_date=date(2026, 3, 15))
        assert "no_rebalance_needed" in result
        scheduler._rebalance_fn.assert_not_called()

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_stop_loss_always_runs_on_trading_day(self, mock_td, mock_ftd, scheduler):
        scheduler.run_daily_check(check_date=date(2026, 3, 15))
        scheduler._stop_loss_fn.assert_called_once()

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=True)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_stop_loss_runs_on_rebalance_day(self, mock_td, mock_ftd, scheduler):
        scheduler.run_daily_check(check_date=date(2026, 3, 2))
        scheduler._stop_loss_fn.assert_called_once()


# ── Retry trigger tests ────────────────────────────────────────────────────


class TestRetryTrigger:
    """Test that retries are triggered when pending orders exist."""

    @patch("src.scheduler.scheduler.should_retry_today")
    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_retry_triggered_with_pending_orders(
        self, mock_load, mock_td, mock_ftd, mock_should_retry, scheduler
    ):
        # Create state with pending orders
        state = RebalanceState(
            current_attempt=RebalanceAttempt(
                status=RebalanceStatus.RETRY_SCHEDULED,
                pending_actions=[
                    PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0),
                ],
            ),
            consecutive_failures=1,
        )
        mock_load.return_value = state
        # should_retry_today returns eligible (backoff satisfied)
        mock_should_retry.return_value = (True, "retry_eligible (1 pending)", state)

        result = scheduler.run_daily_check(check_date=date(2026, 3, 15))
        assert "retry:" in result
        scheduler._retry_fn.assert_called_once()

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_no_retry_without_pending_orders(
        self, mock_load, mock_td, mock_ftd, scheduler
    ):
        state = RebalanceState()  # No pending orders
        mock_load.return_value = state

        result = scheduler.run_daily_check(check_date=date(2026, 3, 15))
        assert "no_rebalance_needed" in result
        scheduler._retry_fn.assert_not_called()

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=True)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_rebalance_takes_priority_over_retry(
        self, mock_load, mock_td, mock_ftd, scheduler
    ):
        """First trading day should rebalance even if retries pending."""
        state = RebalanceState(
            current_attempt=RebalanceAttempt(
                status=RebalanceStatus.RETRY_SCHEDULED,
                pending_actions=[
                    PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0),
                ],
            ),
            consecutive_failures=1,
        )
        mock_load.return_value = state

        result = scheduler.run_daily_check(check_date=date(2026, 4, 1))
        assert "rebalance:" in result
        scheduler._rebalance_fn.assert_called_once()
        # Retry should NOT be called — rebalance takes priority
        scheduler._retry_fn.assert_not_called()


# ── Error handling tests ────────────────────────────────────────────────────


class TestErrorHandling:
    """Test fault tolerance when functions raise exceptions."""

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=True)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_rebalance_error_is_caught(self, mock_td, mock_ftd, tmp_dirs):
        log_dir, state_file = tmp_dirs

        def failing_rebalance(**kwargs):
            raise RuntimeError("API connection failed")

        sched = MomentumScheduler(
            paper=True,
            state_file=state_file,
            log_dir=log_dir,
            rebalance_fn=failing_rebalance,
            stop_loss_fn=MagicMock(return_value="ok"),
        )

        # Should not raise — error is caught internally
        result = sched.run_daily_check(check_date=date(2026, 3, 2))
        assert "error" in result.lower() or "Rebalance error" in result
        assert sched.status.errors_today >= 1

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_stop_loss_error_is_caught(self, mock_td, mock_ftd, tmp_dirs):
        log_dir, state_file = tmp_dirs

        def failing_stop_loss(**kwargs):
            raise ValueError("Price data unavailable")

        sched = MomentumScheduler(
            paper=True,
            state_file=state_file,
            log_dir=log_dir,
            rebalance_fn=MagicMock(),
            stop_loss_fn=failing_stop_loss,
        )

        # Should not raise
        result = sched.run_daily_check(check_date=date(2026, 3, 15))
        assert "Stop-loss error" in result or "error" in result.lower()

    @patch("src.scheduler.scheduler.should_retry_today")
    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_retry_error_is_caught(self, mock_load, mock_td, mock_ftd, mock_should_retry, tmp_dirs):
        log_dir, state_file = tmp_dirs

        state = RebalanceState(
            current_attempt=RebalanceAttempt(
                status=RebalanceStatus.RETRY_SCHEDULED,
                pending_actions=[
                    PendingOrder(symbol="MSFT", side="buy", shares=2, dollars=500),
                ],
            ),
            consecutive_failures=1,
        )
        mock_load.return_value = state
        # should_retry_today returns eligible so the failing retry_fn gets called
        mock_should_retry.return_value = (True, "retry_eligible (1 pending)", state)

        def failing_retry(**kwargs):
            raise ConnectionError("Alpaca unavailable")

        sched = MomentumScheduler(
            paper=True,
            state_file=state_file,
            log_dir=log_dir,
            retry_fn=failing_retry,
            stop_loss_fn=MagicMock(return_value="ok"),
        )

        result = sched.run_daily_check(check_date=date(2026, 3, 15))
        assert "error" in result.lower()


# ── Scheduler lifecycle tests ───────────────────────────────────────────────


class TestSchedulerLifecycle:
    """Test APScheduler start/stop and manual triggers."""

    def test_start_and_stop_non_blocking(self, scheduler):
        scheduler.start(blocking=False)
        assert scheduler.status.is_running is True
        assert scheduler._scheduler is not None
        assert scheduler._scheduler.running is True

        scheduler.stop()
        assert scheduler.status.is_running is False

    def test_get_status(self, scheduler):
        status = scheduler.get_status()
        assert "config" in status
        assert status["config"]["paper"] is True
        assert "is_running" in status

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_trigger_now(self, mock_td, mock_ftd, scheduler):
        result = scheduler.trigger_now()
        assert isinstance(result, str)
        assert "no_rebalance_needed" in result or "stop_loss" in result

    def test_get_next_rebalance_date(self, scheduler):
        next_date = scheduler.get_next_rebalance_date()
        # Should return a date object (or None)
        assert next_date is None or isinstance(next_date, date)

    def test_double_start_warns(self, scheduler):
        scheduler.start(blocking=False)
        try:
            # Second start should warn but not crash
            scheduler.start(blocking=False)
        finally:
            scheduler.stop()


# ── Status tracking tests ───────────────────────────────────────────────────


class TestStatusTracking:
    """Test that scheduler status is properly updated."""

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=True)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_rebalance_updates_status(self, mock_td, mock_ftd, scheduler):
        scheduler.run_daily_check(check_date=date(2026, 3, 2))
        assert scheduler.status.last_rebalance_time is not None
        assert scheduler.status.last_rebalance_result != ""

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_stop_loss_updates_status(self, mock_td, mock_ftd, scheduler):
        scheduler.run_daily_check(check_date=date(2026, 3, 15))
        assert scheduler.status.last_stop_loss_time is not None

    @patch("src.scheduler.scheduler.is_trading_day", return_value=False)
    def test_non_trading_day_updates_check_status(self, mock_td, scheduler):
        scheduler.run_daily_check(check_date=date(2026, 3, 14))
        assert scheduler.status.total_runs == 1
        assert "Not a trading day" in scheduler.status.last_check_result


# ── Execution log integration tests ────────────────────────────────────────


class TestExecutionLogIntegration:
    """Test that execution logs are written during scheduler runs."""

    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=True)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    def test_rebalance_writes_execution_log(self, mock_td, mock_ftd, scheduler, tmp_dirs):
        log_dir, _ = tmp_dirs
        scheduler.run_daily_check(check_date=date(2026, 3, 2))

        # Check log file was created
        import os
        log_files = [f for f in os.listdir(log_dir) if f.endswith(".jsonl")]
        assert len(log_files) > 0

    @patch("src.scheduler.scheduler.is_trading_day", return_value=False)
    def test_non_trading_day_writes_execution_log(self, mock_td, scheduler, tmp_dirs):
        log_dir, _ = tmp_dirs
        scheduler.run_daily_check(check_date=date(2026, 1, 3))

        import os
        log_files = [f for f in os.listdir(log_dir) if f.endswith(".jsonl")]
        assert len(log_files) > 0


# ── Backoff-aware retry integration tests ──────────────────────────────────


class TestBackoffAwareRetry:
    """Test MomentumScheduler backoff-aware retry in _run_retry."""

    @patch("src.scheduler.scheduler.should_retry_today")
    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_retry_deferred_when_backoff_not_satisfied(
        self, mock_load, mock_td, mock_ftd, mock_should_retry, scheduler
    ):
        """Retry is deferred when backoff window hasn't elapsed."""
        state = RebalanceState(
            current_attempt=RebalanceAttempt(
                status=RebalanceStatus.RETRY_SCHEDULED,
                pending_actions=[
                    PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0),
                ],
            ),
            consecutive_failures=2,
        )
        mock_load.return_value = state
        mock_should_retry.return_value = (
            False,
            "backoff_not_satisfied (eligible=2026-03-18, wait=3 calendar days)",
            state,
        )

        result = scheduler.run_daily_check(check_date=date(2026, 3, 15))
        assert "retry:" in result
        assert "retry_deferred" in result
        # retry_fn should NOT have been called due to backoff
        scheduler._retry_fn.assert_not_called()

    @patch("src.scheduler.scheduler.should_retry_today")
    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_retry_proceeds_when_backoff_satisfied(
        self, mock_load, mock_td, mock_ftd, mock_should_retry, scheduler
    ):
        """Retry executes when backoff window has elapsed."""
        state = RebalanceState(
            current_attempt=RebalanceAttempt(
                status=RebalanceStatus.RETRY_SCHEDULED,
                pending_actions=[
                    PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0),
                ],
            ),
            consecutive_failures=1,
        )
        mock_load.return_value = state
        mock_should_retry.return_value = (True, "retry_eligible (1 pending)", state)

        result = scheduler.run_daily_check(check_date=date(2026, 3, 15))
        assert "retry:" in result
        assert "retry_deferred" not in result
        scheduler._retry_fn.assert_called_once()

    @patch("src.scheduler.scheduler.should_retry_today")
    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_max_retry_days_exceeded_defers(
        self, mock_load, mock_td, mock_ftd, mock_should_retry, scheduler
    ):
        """Retry is deferred when max retry days are exceeded."""
        state = RebalanceState(
            current_attempt=RebalanceAttempt(
                status=RebalanceStatus.RETRY_SCHEDULED,
                pending_actions=[
                    PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0),
                ],
            ),
            consecutive_failures=5,
        )
        mock_load.return_value = state
        mock_should_retry.return_value = (
            False,
            "max_retry_days_exceeded (5 >= 5)",
            state,
        )

        result = scheduler.run_daily_check(check_date=date(2026, 3, 15))
        assert "retry_deferred" in result
        scheduler._retry_fn.assert_not_called()

    def test_retry_config_defaults(self, scheduler):
        """Scheduler creates default RetryConfig."""
        assert scheduler.retry_config.max_order_attempts == 3
        assert scheduler.retry_config.max_retry_days == 5
        assert scheduler.retry_config.backoff_base == 2

    def test_retry_config_custom(self, tmp_dirs):
        """Scheduler accepts custom retry configuration."""
        log_dir, state_file = tmp_dirs
        sched = MomentumScheduler(
            paper=True,
            state_file=state_file,
            log_dir=log_dir,
            max_retry_attempts=5,
            max_retry_days=10,
            backoff_base=3,
            backoff_min_days=2,
            backoff_max_days=8,
        )
        assert sched.retry_config.max_order_attempts == 5
        assert sched.retry_config.max_retry_days == 10
        assert sched.retry_config.backoff_base == 3
        assert sched.retry_config.backoff_min_days == 2
        assert sched.retry_config.backoff_max_days == 8

    @patch("src.scheduler.scheduler.should_retry_today")
    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_retry_config_passed_to_should_retry_today(
        self, mock_load, mock_td, mock_ftd, mock_should_retry, tmp_dirs
    ):
        """Verify retry_config is forwarded to should_retry_today."""
        log_dir, state_file = tmp_dirs
        state = RebalanceState(
            current_attempt=RebalanceAttempt(
                status=RebalanceStatus.RETRY_SCHEDULED,
                pending_actions=[
                    PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0),
                ],
            ),
            consecutive_failures=1,
        )
        mock_load.return_value = state
        mock_should_retry.return_value = (False, "no_pending_retry", state)

        sched = MomentumScheduler(
            paper=True,
            state_file=state_file,
            log_dir=log_dir,
            stop_loss_fn=MagicMock(return_value="ok"),
            backoff_base=3,
            backoff_max_days=10,
        )
        sched.run_daily_check(check_date=date(2026, 3, 15))

        # Verify should_retry_today was called with the right config
        call_kwargs = mock_should_retry.call_args[1]
        assert call_kwargs["config"].backoff_base == 3
        assert call_kwargs["config"].backoff_max_days == 10

    def test_get_retry_status(self, scheduler):
        """Test get_retry_status returns meaningful data."""
        status = scheduler.get_retry_status()
        assert "needs_retry" in status
        assert "retry_config" in status
        assert status["retry_config"]["max_order_attempts"] == 3

    @patch("src.scheduler.scheduler.should_retry_today")
    @patch("src.scheduler.scheduler.is_first_trading_day_of_month", return_value=False)
    @patch("src.scheduler.scheduler.is_trading_day", return_value=True)
    @patch("src.scheduler.scheduler.load_rebalance_state")
    def test_retry_updates_last_retry_time(
        self, mock_load, mock_td, mock_ftd, mock_should_retry, scheduler
    ):
        """Verify last_retry_time is updated after successful retry."""
        state = RebalanceState(
            current_attempt=RebalanceAttempt(
                status=RebalanceStatus.RETRY_SCHEDULED,
                pending_actions=[
                    PendingOrder(symbol="AAPL", side="buy", shares=1.5, dollars=250.0),
                ],
            ),
            consecutive_failures=1,
        )
        mock_load.return_value = state
        mock_should_retry.return_value = (True, "retry_eligible (1 pending)", state)

        assert scheduler.status.last_retry_time is None
        scheduler.run_daily_check(check_date=date(2026, 3, 15))
        assert scheduler.status.last_retry_time is not None
