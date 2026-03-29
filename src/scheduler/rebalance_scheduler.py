"""Rebalance scheduler with auto-retry and exponential backoff.

Orchestrates daily trading checks with backoff-aware retry logic for
failed rebalances. On each trading day, it:

1. Checks if today is a rebalance day (first trading day of month) and
   triggers the full rebalance pipeline if so.
2. Checks if there are pending failed orders from a prior rebalance,
   applies exponential backoff, and retries eligible orders.
3. Runs the daily stop-loss check.

The scheduler respects configurable max retry attempts and uses
exponential backoff between retries (e.g., 1, 2, 4 trading days).

Usage:
    scheduler = RebalanceScheduler(
        paper=True,
        execute=True,
        state_dir=Path("data/state"),
        stop_loss_callback=my_stop_loss_fn,
    )
    result = scheduler._execute_daily_check(date.today())
"""

import logging
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.scheduler.retry_scheduler import (
    RetryConfig,
    retry_pending_orders,
    should_retry_today,
)
from src.scheduler.trading_calendar import (
    is_first_trading_day_of_month,
    is_trading_day,
)
from src.trading.execution_log import ExecutionLog
from src.trading.rebalance_state import (
    RebalanceState,
    RetryType,
    load_rebalance_state,
    save_rebalance_state,
)
from src.logging.structured_logger import StructuredLogger
from src.notifications.notifier import Notifier

logger = logging.getLogger(__name__)


# Module-level aliases for clean patching in tests
is_trading_day = is_trading_day
is_rebalance_day = is_first_trading_day_of_month


class RebalanceScheduler:
    """Scheduler with auto-retry and exponential backoff for failed rebalances.

    Checks for pending failed rebalances at market open on the next trading
    day and re-triggers the rebalancing logic with configurable max retry
    attempts and exponential backoff between retries.

    Parameters
    ----------
    paper : bool
        If True, use paper trading mode.
    execute : bool
        If True, actually submit orders. If False, dry-run mode.
    state_dir : Path
        Directory for persisting rebalance state files.
    stop_loss_callback : callable or None
        Function to call for daily stop-loss check.
    rebalance_callback : callable or None
        Function to call for monthly rebalance.
    max_retry_attempts : int
        Maximum per-order retry attempts (default 3).
    max_retry_days : int
        Maximum consecutive failure days before giving up (default 5).
    backoff_base : int
        Base for exponential backoff calculation (default 2).
    backoff_min_days : int
        Minimum backoff in trading days (default 1).
    backoff_max_days : int
        Maximum backoff in trading days (default 5).
    log_dir : str or None
        Directory for execution logs.
    on_error : callable or None
        Error callback for notification/alerting.
    """

    def __init__(
        self,
        paper: bool = True,
        execute: bool = True,
        state_dir: Optional[Path] = None,
        stop_loss_callback: Optional[Callable] = None,
        rebalance_callback: Optional[Callable] = None,
        max_retry_attempts: int = 3,
        max_retry_days: int = 5,
        backoff_base: int = 2,
        backoff_min_days: int = 1,
        backoff_max_days: int = 5,
        log_dir: Optional[str] = None,
        on_error: Optional[Callable] = None,
        alerts_dir: Optional[str] = None,
    ):
        self.paper = paper
        self.execute = execute
        self.state_dir = state_dir or Path("data/state")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = str(self.state_dir / "rebalance_state.json")

        self._stop_loss_callback = stop_loss_callback
        self._rebalance_callback = rebalance_callback
        self._on_error = on_error

        self.log_dir = log_dir or str(self.state_dir.parent / "logs")
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)

        # Build retry configuration
        self.retry_config = RetryConfig(
            max_order_attempts=max_retry_attempts,
            max_retry_days=max_retry_days,
            backoff_base=backoff_base,
            backoff_min_days=backoff_min_days,
            backoff_max_days=backoff_max_days,
        )

        # Initialize notifier for alerts
        self.alerts_dir = alerts_dir or str(self.state_dir.parent / "alerts")
        self.notifier = Notifier(alerts_dir=self.alerts_dir, on_alert=None)

        # Initialize structured logger for queryable retry/rebalance logs
        log_db_path = str(Path(self.log_dir) / "execution.db")
        self.structured_logger = StructuredLogger(db_path=log_db_path)

    def _get_execution_log(self) -> ExecutionLog:
        """Create an ExecutionLog for today's session."""
        return ExecutionLog(log_dir=self.log_dir)

    def _load_state(self) -> RebalanceState:
        """Load rebalance state from disk."""
        return load_rebalance_state(self.state_file)

    def _save_state(self, state: RebalanceState) -> None:
        """Persist rebalance state to disk."""
        save_rebalance_state(state, self.state_file)

    def _execute_daily_check(self, check_date: Optional[date] = None) -> Dict[str, Any]:
        """Execute the daily trading check with backoff-aware retry logic.

        This is the main entry point called by the scheduler each trading day.

        Parameters
        ----------
        check_date : date or None
            Override the date to check (default: today).

        Returns
        -------
        dict
            Result dict with keys:
            - date: ISO date string
            - is_trading_day: bool
            - actions_taken: list of action strings
            - details: dict of action-specific details
        """
        today = check_date or date.today()
        execution_log = self._get_execution_log()
        actions_taken: List[str] = []
        details: Dict[str, Any] = {}

        result = {
            "date": today.isoformat(),
            "is_trading_day": False,
            "actions_taken": actions_taken,
            "details": details,
        }

        # Skip non-trading days
        if not is_trading_day(today):
            logger.info("Not a trading day: %s — skipping", today.isoformat())
            return result

        result["is_trading_day"] = True
        logger.info("=== Daily check for %s ===", today.isoformat())

        # Priority 1: First trading day of month -> monthly rebalance
        if is_rebalance_day(today):
            logger.info("First trading day of month — triggering rebalance")
            rebalance_result = self._run_rebalance(execution_log)
            actions_taken.append("rebalance")
            details["rebalance"] = rebalance_result

        # Priority 2: Check for pending retries with backoff (order-level or full rebalance)
        if not is_rebalance_day(today):
            try:
                state = self._load_state()
                if state.needs_retry and state.retry_type == RetryType.FULL_REBALANCE:
                    # Full pipeline retry (regime check, momentum, etc. failed)
                    logger.info("Full rebalance retry needed — checking backoff")
                    full_retry_result = self._run_full_rebalance_retry(today, execution_log)
                    if full_retry_result is not None:
                        actions_taken.append("full_rebalance_retry")
                        details["full_rebalance_retry"] = full_retry_result
                else:
                    # Order-level retry (individual orders failed)
                    retry_result = self._run_order_retry(today, execution_log)
                    if retry_result is not None:
                        actions_taken.append("order_retry")
                        details["order_retry"] = retry_result
            except Exception as e:
                logger.error("Error during retry check: %s", e, exc_info=True)
                execution_log.log_error(
                    message=f"Retry check failed: {e}",
                    error_type=type(e).__name__,
                    phase="retry_check",
                )
                if self._on_error:
                    try:
                        self._on_error(e)
                    except Exception:
                        pass

        # Always: Daily stop-loss check
        try:
            stop_loss_result = self._run_stop_loss_check(execution_log)
            actions_taken.append("stop_loss_check")
            details["stop_loss_check"] = stop_loss_result
        except Exception as e:
            logger.error("Stop-loss check error: %s", e, exc_info=True)
            actions_taken.append("stop_loss_check")
            details["stop_loss_check"] = {"error": str(e)}
            if self._on_error:
                try:
                    self._on_error(e)
                except Exception:
                    pass

        logger.info("Daily check complete: %s", actions_taken)
        return result

    def _run_rebalance(self, execution_log: ExecutionLog) -> Dict[str, Any]:
        """Execute the monthly rebalance.

        Returns a summary dict.
        """
        logger.info("Starting monthly rebalance (paper=%s, execute=%s)", self.paper, self.execute)

        if self._rebalance_callback is None:
            logger.warning("No rebalance callback configured — skipping")
            return {"status": "skipped", "reason": "no_callback"}

        try:
            state = self._load_state()
            result = self._rebalance_callback(
                paper=self.paper,
                execute=self.execute,
                rebalance_state=state,
                rebalance_state_file=self.state_file,
                execution_log=execution_log,
            )
            self.structured_logger.log_rebalance(
                "Monthly rebalance completed successfully",
                details={"result": str(result)},
            )
            return {"status": "completed", "result": str(result)}
        except Exception as e:
            logger.error("Rebalance error: %s", e, exc_info=True)
            execution_log.log_error(
                message=f"Rebalance failed: {e}",
                error_type=type(e).__name__,
                phase="rebalance",
            )
            # Log to structured logger for dashboard querying
            self.structured_logger.log_error(
                f"Rebalance failed: {e}",
                details={
                    "error_type": type(e).__name__,
                    "phase": "rebalance",
                },
            )
            # Send notification about rebalance failure
            try:
                state_now = self._load_state()
                self.notifier.notify_rebalance_failed(
                    failure_phase="rebalance",
                    failure_reason=str(e),
                    consecutive_failures=state_now.consecutive_failures,
                )
                # Check if consecutive failures exceed threshold
                if state_now.consecutive_failures >= self.retry_config.max_retry_days:
                    self.notifier.notify_max_retries_exceeded(
                        consecutive_failures=state_now.consecutive_failures,
                        max_retry_days=self.retry_config.max_retry_days,
                        last_failure_reason=str(e),
                        last_failure_phase="rebalance",
                        pending_order_count=len(state_now.pending_orders),
                    )
                    self.structured_logger.log_retry(
                        f"Max retries exceeded: {state_now.consecutive_failures} consecutive failures",
                        details={
                            "consecutive_failures": state_now.consecutive_failures,
                            "max_retry_days": self.retry_config.max_retry_days,
                            "last_failure_reason": str(e),
                        },
                        level="critical",
                    )
            except Exception:
                pass
            if self._on_error:
                try:
                    self._on_error(e)
                except Exception:
                    pass
            return {"status": "error", "error": str(e)}

    def _run_full_rebalance_retry(
        self, today: date, execution_log: ExecutionLog
    ) -> Optional[Dict[str, Any]]:
        """Retry the full rebalance pipeline after a pre-execution failure.

        When the pipeline fails before orders are generated (e.g., regime check
        error, momentum scoring crash), the system re-runs the entire pipeline
        on the next eligible trading day with backoff.

        Returns None if retry was deferred, or a result dict.
        """
        # Check backoff eligibility
        eligible, reason, state = should_retry_today(
            today=today,
            state_file=self.state_file,
            config=self.retry_config,
        )

        if not eligible:
            logger.info("Full rebalance retry deferred: %s", reason)
            return None

        logger.info(
            "Full rebalance retry eligible: %s — re-running pipeline (failures=%d)",
            reason,
            state.consecutive_failures if state else 0,
        )

        attempt_number = (state.consecutive_failures if state else 0) + 1
        failures = state.consecutive_failures if state else 0

        execution_log.log_retry_triggered(
            pending_count=0,
            attempt_number=attempt_number,
            consecutive_failures=failures,
        )

        # Log to structured logger
        self.structured_logger.log_retry(
            f"Full rebalance retry #{attempt_number} triggered",
            details={
                "attempt_number": attempt_number,
                "consecutive_failures": failures,
                "retry_type": "full_rebalance",
                "reason": reason,
            },
        )

        rebalance_result = self._run_rebalance(execution_log)

        # Log outcome to execution log and structured logger
        outcome = rebalance_result.get("status", "unknown")
        execution_log.log_full_rebalance_retry(
            attempt_number=attempt_number,
            consecutive_failures=failures,
            failure_phase=state.last_failure_phase if state else "",
            failure_reason=state.last_failure_reason if state else "",
            outcome=outcome,
        )
        self.structured_logger.log_retry(
            f"Full rebalance retry #{attempt_number} outcome: {outcome}",
            details={
                "attempt_number": attempt_number,
                "consecutive_failures": failures,
                "outcome": outcome,
                "retry_type": "full_rebalance",
            },
            level="info" if outcome == "completed" else "warning",
        )

        rebalance_result["retry_reason"] = reason
        rebalance_result["retry_type"] = "full_rebalance"
        return rebalance_result

    def _run_order_retry(
        self, today: date, execution_log: ExecutionLog
    ) -> Optional[Dict[str, Any]]:
        """Check for and execute pending order retries with backoff.

        Uses should_retry_today() to enforce exponential backoff before
        triggering retry_pending_orders().

        Returns None if no retry was needed/eligible, or a result dict.
        """
        # Use should_retry_today for unified pre-flight check with backoff
        eligible, reason, state = should_retry_today(
            today=today,
            state_file=self.state_file,
            config=self.retry_config,
        )

        if not eligible:
            logger.info("Retry check: %s", reason)
            if "backoff_not_satisfied" in reason:
                logger.info("Retry deferred due to backoff: %s", reason)
            return None

        # Backoff satisfied — execute retry
        logger.info("Retry eligible: %s — executing", reason)

        # Log retry start to structured logger
        self.structured_logger.log_retry(
            f"Order retry triggered: {reason}",
            details={
                "consecutive_failures": state.consecutive_failures if state else 0,
                "pending_orders": len(state.pending_orders) if state else 0,
                "reason": reason,
            },
        )

        retry_result = retry_pending_orders(
            paper=self.paper,
            execute=self.execute,
            rebalance_state=state,
            execution_log=execution_log,
            state_file=self.state_file,
            config=self.retry_config,
            notifier=self.notifier,
        )

        result_dict = retry_result.to_dict()
        result_dict["backoff_reason"] = reason

        if retry_result.is_success:
            logger.info(
                "Retry succeeded: %d/%d orders filled",
                retry_result.orders_filled,
                retry_result.orders_retried,
            )
            self.structured_logger.log_retry(
                f"Order retry succeeded: {retry_result.orders_filled}/{retry_result.orders_retried} filled",
                details={
                    "orders_filled": retry_result.orders_filled,
                    "orders_retried": retry_result.orders_retried,
                    "is_success": True,
                },
            )
        else:
            logger.warning(
                "Retry incomplete: %d/%d filled, %d failed",
                retry_result.orders_filled,
                retry_result.orders_retried,
                retry_result.orders_failed,
            )
            self.structured_logger.log_retry(
                f"Order retry incomplete: {retry_result.orders_filled}/{retry_result.orders_retried} filled, "
                f"{retry_result.orders_failed} failed",
                details={
                    "orders_filled": retry_result.orders_filled,
                    "orders_retried": retry_result.orders_retried,
                    "orders_failed": retry_result.orders_failed,
                    "is_success": False,
                },
                level="warning",
            )

        return result_dict

    def _run_stop_loss_check(self, execution_log: ExecutionLog) -> Dict[str, Any]:
        """Run daily close-based stop-loss monitoring.

        Returns a summary dict.
        """
        logger.info("Running daily stop-loss check")

        if self._stop_loss_callback is None:
            return {"status": "skipped", "reason": "no_callback"}

        try:
            result = self._stop_loss_callback(
                paper=self.paper,
                execute=self.execute,
            )
            return {"status": "completed", "result": str(result)}
        except Exception as e:
            logger.error("Stop-loss error: %s", e, exc_info=True)
            execution_log.log_error(
                message=f"Stop-loss check failed: {e}",
                error_type=type(e).__name__,
                phase="stop_loss",
            )
            raise

    def get_retry_config(self) -> Dict[str, Any]:
        """Return the current retry configuration as a dict."""
        return self.retry_config.to_dict()

    def get_retry_status(self) -> Dict[str, Any]:
        """Get the current retry state for monitoring/dashboard.

        Returns a dict with retry status information.
        """
        state = self._load_state()
        status = state.get_retry_summary()
        status["retry_config"] = self.retry_config.to_dict()
        return status
