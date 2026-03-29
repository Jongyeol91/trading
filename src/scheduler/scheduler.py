"""Main scheduler for the momentum trading system.

Runs a daily job that checks whether today is a trading day, and if so:
- On the first trading day of the month: triggers monthly rebalancing.
- On every trading day: checks for pending retries from failed rebalances,
  and monitors daily stop-loss conditions.

Uses APScheduler with a CronTrigger to fire once daily at a configurable
time (default 10:05 AM ET — after market opens at 9:30 AM).

The scheduler is designed to run as a long-lived process on the local Mac.
It can also be triggered manually for testing / ad-hoc runs.

Usage:
    # Start the scheduler (blocking)
    scheduler = MomentumScheduler(paper=True)
    scheduler.start()  # blocks forever

    # Or trigger a single run manually
    scheduler.run_daily_check()
"""

import logging
import os
import signal
import threading
from datetime import date, datetime
from typing import Callable, Dict, Optional

from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED, JobEvent
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from src.scheduler.retry_scheduler import (
    RetryConfig,
    retry_pending_orders,
    should_retry_today,
)
from src.scheduler.trading_calendar import (
    is_first_trading_day_of_month,
    is_trading_day,
)
from src.config.trading_mode import (
    get_trading_config,
    log_startup_mode,
    validate_live_trading_startup,
)
from src.trading.execution_log import ExecutionLog
from src.trading.rebalance_state import (
    RebalanceState,
    RetryType,
    load_rebalance_state,
    save_rebalance_state,
)

logger = logging.getLogger(__name__)

# ── Defaults ────────────────────────────────────────────────────────────────

DEFAULT_TRIGGER_HOUR = 10
DEFAULT_TRIGGER_MINUTE = 5
DEFAULT_TIMEZONE = "US/Eastern"
DEFAULT_STATE_DIR = "data/state"
DEFAULT_LOG_DIR = "data/logs"
DEFAULT_STATE_FILE = "data/state/rebalance_state.json"


class SchedulerStatus:
    """Tracks the scheduler's runtime status for dashboard queries."""

    def __init__(self):
        self.is_running: bool = False
        self.last_check_time: Optional[datetime] = None
        self.last_check_result: str = ""
        self.last_rebalance_time: Optional[datetime] = None
        self.last_rebalance_result: str = ""
        self.last_retry_time: Optional[datetime] = None
        self.last_stop_loss_time: Optional[datetime] = None
        self.next_scheduled_run: Optional[datetime] = None
        self.errors_today: int = 0
        self.total_runs: int = 0
        self.lock = threading.Lock()

    def record_check(self, result: str) -> None:
        with self.lock:
            self.last_check_time = datetime.now()
            self.last_check_result = result
            self.total_runs += 1

    def record_rebalance(self, result: str) -> None:
        with self.lock:
            self.last_rebalance_time = datetime.now()
            self.last_rebalance_result = result

    def record_error(self) -> None:
        with self.lock:
            self.errors_today += 1

    def to_dict(self) -> Dict:
        with self.lock:
            return {
                "is_running": self.is_running,
                "last_check_time": self.last_check_time.isoformat() if self.last_check_time else None,
                "last_check_result": self.last_check_result,
                "last_rebalance_time": (
                    self.last_rebalance_time.isoformat() if self.last_rebalance_time else None
                ),
                "last_rebalance_result": self.last_rebalance_result,
                "last_retry_time": (
                    self.last_retry_time.isoformat() if self.last_retry_time else None
                ),
                "last_stop_loss_time": (
                    self.last_stop_loss_time.isoformat() if self.last_stop_loss_time else None
                ),
                "next_scheduled_run": (
                    self.next_scheduled_run.isoformat() if self.next_scheduled_run else None
                ),
                "errors_today": self.errors_today,
                "total_runs": self.total_runs,
            }


class MomentumScheduler:
    """Orchestrates daily trading checks via APScheduler.

    Responsibilities:
    - Fires daily at a configured time (default 10:05 AM ET).
    - Determines if today is a trading day; skips weekends/holidays.
    - On the first trading day of the month: runs the monthly rebalance.
    - On any trading day: checks for pending retries from failed rebalances.
    - On any trading day: runs daily stop-loss monitoring.
    - Logs all activity to structured execution logs.
    - Exposes status for dashboard queries.

    Parameters
    ----------
    paper : bool
        If True, use paper trading mode (default True).
    execute : bool
        If True, actually execute orders. If False, dry-run mode.
    trigger_hour : int
        Hour (ET) to run daily check (default 10).
    trigger_minute : int
        Minute to run daily check (default 5).
    timezone : str
        Timezone for scheduling (default "US/Eastern").
    state_file : str
        Path to rebalance state JSON.
    log_dir : str
        Directory for execution logs.
    rebalance_fn : callable or None
        Override for the rebalance function (for testing).
    retry_fn : callable or None
        Override for the retry function (for testing).
    stop_loss_fn : callable or None
        Override for the stop-loss check function (for testing).
    """

    def __init__(
        self,
        paper: bool = True,
        execute: bool = True,
        trigger_hour: int = DEFAULT_TRIGGER_HOUR,
        trigger_minute: int = DEFAULT_TRIGGER_MINUTE,
        timezone: str = DEFAULT_TIMEZONE,
        state_file: str = DEFAULT_STATE_FILE,
        log_dir: str = DEFAULT_LOG_DIR,
        rebalance_fn: Optional[Callable] = None,
        retry_fn: Optional[Callable] = None,
        stop_loss_fn: Optional[Callable] = None,
        max_retry_attempts: int = 3,
        max_retry_days: int = 5,
        backoff_base: int = 2,
        backoff_min_days: int = 1,
        backoff_max_days: int = 5,
    ):
        self.paper = paper
        self.execute = execute
        self.trigger_hour = trigger_hour
        self.trigger_minute = trigger_minute
        self.timezone = timezone
        self.state_file = state_file
        self.log_dir = log_dir

        # Pluggable functions (allow test injection)
        self._rebalance_fn = rebalance_fn
        self._retry_fn = retry_fn
        self._stop_loss_fn = stop_loss_fn

        # Retry configuration with exponential backoff
        self.retry_config = RetryConfig(
            max_order_attempts=max_retry_attempts,
            max_retry_days=max_retry_days,
            backoff_base=backoff_base,
            backoff_min_days=backoff_min_days,
            backoff_max_days=backoff_max_days,
        )

        # Runtime state
        self.status = SchedulerStatus()
        self._scheduler: Optional[BackgroundScheduler] = None
        self._shutdown_event = threading.Event()

        # Ensure directories exist
        os.makedirs(os.path.dirname(state_file) or ".", exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

    # ── Execution log helper ────────────────────────────────────────────

    def _get_execution_log(self) -> ExecutionLog:
        """Create an ExecutionLog for today's session."""
        return ExecutionLog(log_dir=self.log_dir)

    # ── State management ────────────────────────────────────────────────

    def _load_state(self) -> RebalanceState:
        """Load rebalance state from disk."""
        return load_rebalance_state(self.state_file)

    def _save_state(self, state: RebalanceState) -> None:
        """Persist rebalance state to disk."""
        save_rebalance_state(state, self.state_file)

    # ── Core daily logic ────────────────────────────────────────────────

    def run_daily_check(self, check_date: Optional[date] = None) -> str:
        """Run the daily trading check.

        This is the main entry point called by the scheduler each day.
        It can also be called manually for testing.

        Parameters
        ----------
        check_date : date or None
            Override the date to check (default: today).

        Returns
        -------
        str
            Summary of what action was taken.
        """
        today = check_date or date.today()
        execution_log = self._get_execution_log()

        logger.info("=== Daily check for %s ===", today.isoformat())

        # Skip non-trading days
        if not is_trading_day(today):
            msg = f"Not a trading day: {today.isoformat()} — skipping"
            logger.info(msg)
            self.status.record_check(msg)
            execution_log.log_rebalance_start(regime="skipped_non_trading_day")
            execution_log.log_rebalance_complete(
                action="skipped",
                regime="non_trading_day",
            )
            return msg

        # Load persistent state
        state = self._load_state()

        # Determine what to do today
        results = []

        # Priority 1: First trading day of month → monthly rebalance
        if is_first_trading_day_of_month(today):
            logger.info("First trading day of month — triggering rebalance")
            result = self._run_rebalance(state, execution_log)
            results.append(f"rebalance: {result}")
        # Priority 2: Full rebalance retry (pipeline failed before orders)
        elif state.needs_retry and state.retry_type == RetryType.FULL_REBALANCE:
            logger.info("Full rebalance retry needed — checking backoff eligibility")
            result = self._run_full_rebalance_retry(state, execution_log, today=today)
            results.append(f"full_rebalance_retry: {result}")
        # Priority 3: Pending order retries from partial failure (with backoff)
        elif state.needs_retry and state.has_pending_retry:
            logger.info("Pending order retries detected — checking backoff eligibility")
            result = self._run_retry(state, execution_log, today=today)
            results.append(f"retry: {result}")
        else:
            results.append("no_rebalance_needed")

        # Always: Daily stop-loss check on trading days
        stop_loss_result = self._run_stop_loss_check(execution_log)
        results.append(f"stop_loss: {stop_loss_result}")

        summary = " | ".join(results)
        self.status.record_check(summary)
        logger.info("Daily check complete: %s", summary)
        return summary

    def _run_rebalance(
        self, state: RebalanceState, execution_log: ExecutionLog
    ) -> str:
        """Execute the monthly rebalance.

        Returns a short summary string.
        """
        logger.info("Starting monthly rebalance (paper=%s, execute=%s)", self.paper, self.execute)

        try:
            if self._rebalance_fn is not None:
                # Use injected function (testing)
                result = self._rebalance_fn(
                    paper=self.paper,
                    execute=self.execute,
                    rebalance_state=state,
                    rebalance_state_file=self.state_file,
                    execution_log=execution_log,
                )
            else:
                # Import and call the real rebalancer
                from src.strategy.rebalancer import run_monthly_rebalance

                result = run_monthly_rebalance(
                    paper=self.paper,
                    execute=self.execute,
                    rebalance_state=state,
                    rebalance_state_file=self.state_file,
                    execution_log=execution_log,
                )

            # Note: run_monthly_rebalance now logs to execution_log internally,
            # so we don't duplicate logging here.
            action_str = result.action.value if hasattr(result.action, "value") else str(result.action)

            summary = f"{action_str} ({result.orders_filled}/{result.orders_executed} filled)"
            self.status.record_rebalance(summary)
            logger.info("Rebalance finished: %s", summary)
            return summary

        except Exception as e:
            error_msg = f"Rebalance error: {e}"
            logger.error(error_msg, exc_info=True)
            execution_log.log_error(
                message=error_msg,
                error_type=type(e).__name__,
                phase="scheduler_rebalance",
            )
            self.status.record_error()
            self.status.record_rebalance(error_msg)
            return error_msg

    def _run_full_rebalance_retry(
        self, state: RebalanceState, execution_log: ExecutionLog, today: Optional[date] = None
    ) -> str:
        """Retry the entire rebalance pipeline after a pre-execution failure.

        When the pipeline fails before orders are generated (e.g., regime check
        error, momentum scoring crash, allocation error), the system schedules
        a full rebalance retry on the next eligible trading day with backoff.

        Returns a short summary string.
        """
        today = today or date.today()
        logger.info(
            "Full rebalance retry check for %s (failures=%d, reason=%s)",
            today.isoformat(),
            state.consecutive_failures,
            state.last_failure_reason,
        )

        try:
            # Check backoff eligibility
            eligible, reason, checked_state = should_retry_today(
                today=today,
                rebalance_state=state,
                state_file=self.state_file,
                config=self.retry_config,
            )

            if not eligible:
                logger.info("Full rebalance retry deferred: %s", reason)
                return f"retry_deferred ({reason})"

            # Backoff satisfied — re-run the full rebalance pipeline
            logger.info("Full rebalance retry eligible: %s — re-running pipeline", reason)

            execution_log.log_retry_triggered(
                pending_count=0,
                attempt_number=state.consecutive_failures + 1,
                consecutive_failures=state.consecutive_failures,
            )

            result = self._run_rebalance(checked_state or state, execution_log)

            summary = f"full_rebalance_retry: {result}"
            with self.status.lock:
                self.status.last_retry_time = datetime.now()
            logger.info("Full rebalance retry finished: %s", summary)
            return summary

        except Exception as e:
            error_msg = f"Full rebalance retry error: {e}"
            logger.error(error_msg, exc_info=True)
            execution_log.log_error(
                message=error_msg,
                error_type=type(e).__name__,
                phase="scheduler_full_rebalance_retry",
            )
            self.status.record_error()
            return error_msg

    def _run_retry(
        self, state: RebalanceState, execution_log: ExecutionLog, today: Optional[date] = None
    ) -> str:
        """Execute pending retry orders with backoff-aware scheduling.

        Uses should_retry_today() to enforce exponential backoff before
        triggering retry_pending_orders(). This ensures retries respect
        the configured backoff intervals between attempts.

        Returns a short summary string.
        """
        today = today or date.today()
        logger.info("Checking retry eligibility for %s", today.isoformat())

        try:
            # Use should_retry_today for unified pre-flight check with backoff
            eligible, reason, checked_state = should_retry_today(
                today=today,
                rebalance_state=state,
                state_file=self.state_file,
                config=self.retry_config,
            )

            if not eligible:
                logger.info("Retry check: %s", reason)
                if "backoff_not_satisfied" in reason:
                    logger.info("Retry deferred due to backoff: %s", reason)
                return f"retry_deferred ({reason})"

            # Backoff satisfied — execute retry
            logger.info("Retry eligible: %s — executing", reason)

            if self._retry_fn is not None:
                result = self._retry_fn(
                    paper=self.paper,
                    execute=self.execute,
                    rebalance_state=checked_state or state,
                    execution_log=execution_log,
                    state_file=self.state_file,
                    config=self.retry_config,
                )
            else:
                result = retry_pending_orders(
                    paper=self.paper,
                    execute=self.execute,
                    rebalance_state=checked_state or state,
                    execution_log=execution_log,
                    state_file=self.state_file,
                    config=self.retry_config,
                )

            summary = (
                f"{'success' if result.is_success else 'failed'} "
                f"({result.orders_filled}/{result.orders_retried} filled)"
            )
            with self.status.lock:
                self.status.last_retry_time = datetime.now()
            logger.info("Retry finished: %s", summary)
            return summary

        except Exception as e:
            error_msg = f"Retry error: {e}"
            logger.error(error_msg, exc_info=True)
            execution_log.log_error(
                message=error_msg,
                error_type=type(e).__name__,
                phase="scheduler_retry",
            )
            self.status.record_error()
            return error_msg

    def _run_stop_loss_check(self, execution_log: ExecutionLog) -> str:
        """Run daily close-based stop-loss monitoring.

        Returns a short summary string.
        """
        logger.info("Running daily stop-loss check")

        try:
            if self._stop_loss_fn is not None:
                result = self._stop_loss_fn(
                    paper=self.paper,
                    execute=self.execute,
                )
            else:
                # Default no-op if stop loss executor not wired yet
                logger.debug("Stop-loss check: no custom function, using default")
                result = "no_triggers"

            with self.status.lock:
                self.status.last_stop_loss_time = datetime.now()

            summary = str(result) if result else "no_triggers"
            logger.info("Stop-loss check: %s", summary)
            return summary

        except Exception as e:
            error_msg = f"Stop-loss error: {e}"
            logger.error(error_msg, exc_info=True)
            execution_log.log_error(
                message=error_msg,
                error_type=type(e).__name__,
                phase="scheduler_stop_loss",
            )
            self.status.record_error()
            return error_msg

    # ── APScheduler management ──────────────────────────────────────────

    def _on_job_executed(self, event: JobEvent) -> None:
        """Callback when a scheduled job completes successfully."""
        logger.debug("Job executed: %s", event.job_id)

    def _on_job_error(self, event: JobEvent) -> None:
        """Callback when a scheduled job raises an exception."""
        logger.error(
            "Job error: %s — %s", event.job_id, event.exception, exc_info=True
        )
        self.status.record_error()

    def _create_scheduler(self) -> BackgroundScheduler:
        """Create and configure the APScheduler instance."""
        scheduler = BackgroundScheduler(
            timezone=self.timezone,
            job_defaults={
                "coalesce": True,       # Merge missed runs into one
                "max_instances": 1,     # Only one daily check at a time
                "misfire_grace_time": 3600,  # 1 hour grace for misfires
            },
        )

        # Daily check job — fires once per day at the configured time
        trigger = CronTrigger(
            hour=self.trigger_hour,
            minute=self.trigger_minute,
            timezone=self.timezone,
        )

        scheduler.add_job(
            func=self.run_daily_check,
            trigger=trigger,
            id="daily_trading_check",
            name="Daily Trading Check",
            replace_existing=True,
        )

        # Listen for job events
        scheduler.add_listener(self._on_job_executed, EVENT_JOB_EXECUTED)
        scheduler.add_listener(self._on_job_error, EVENT_JOB_ERROR)

        return scheduler

    def start(self, blocking: bool = True) -> None:
        """Start the scheduler.

        Performs safety checks before starting. In live mode, all safety
        guards must pass or the scheduler will refuse to start.

        Parameters
        ----------
        blocking : bool
            If True (default), block the current thread until shutdown.
            If False, start in background and return immediately.

        Raises
        ------
        ValueError
            If live trading safety checks fail.
        """
        if self._scheduler is not None and self._scheduler.running:
            logger.warning("Scheduler is already running")
            return

        # --- Safety guards: log mode and validate before starting ---
        try:
            config = get_trading_config()
        except Exception:
            # Config not loaded yet; construct minimal info for logging
            config = None

        if config is not None:
            # Log startup banner and run safety checks
            log_startup_mode(
                config=config,
                component="scheduler",
            )

            # For live mode, enforce all safety checks pass
            if config.is_live:
                validate_live_trading_startup(config, component="scheduler")
                logger.warning(
                    "SCHEDULER STARTING IN LIVE MODE — "
                    "real money orders will be placed on schedule"
                )
        else:
            # Fallback: log mode from the paper flag
            mode = "PAPER" if self.paper else "LIVE"
            logger.info("Scheduler starting in %s mode (config not loaded)", mode)
            if not self.paper:
                logger.warning(
                    "SCHEDULER STARTING IN LIVE MODE — "
                    "config validation was skipped"
                )

        self._scheduler = self._create_scheduler()
        self._scheduler.start()
        self.status.is_running = True

        # Calculate next run time
        job = self._scheduler.get_job("daily_trading_check")
        if job and job.next_run_time:
            self.status.next_scheduled_run = job.next_run_time

        mode = "PAPER" if self.paper else "LIVE"
        logger.info(
            "Scheduler started [%s mode] — daily check at %02d:%02d %s",
            mode,
            self.trigger_hour,
            self.trigger_minute,
            self.timezone,
        )

        if blocking:
            self._block_until_shutdown()

    def stop(self) -> None:
        """Stop the scheduler gracefully."""
        logger.info("Stopping scheduler...")
        self._shutdown_event.set()
        if self._scheduler and self._scheduler.running:
            self._scheduler.shutdown(wait=True)
        self.status.is_running = False
        logger.info("Scheduler stopped")

    def _block_until_shutdown(self) -> None:
        """Block the main thread until a shutdown signal is received."""

        def _signal_handler(signum, frame):
            logger.info("Received signal %d — shutting down", signum)
            self.stop()

        # Register signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        logger.info("Scheduler running. Press Ctrl+C to stop.")
        self._shutdown_event.wait()

    def trigger_now(self) -> str:
        """Trigger an immediate daily check (for manual/API use).

        Returns the result summary string.
        """
        logger.info("Manual trigger: running daily check now")
        return self.run_daily_check()

    def get_status(self) -> Dict:
        """Get scheduler status for dashboard display."""
        status = self.status.to_dict()

        # Add next run info from APScheduler
        if self._scheduler and self._scheduler.running:
            job = self._scheduler.get_job("daily_trading_check")
            if job and job.next_run_time:
                status["next_scheduled_run"] = job.next_run_time.isoformat()

        # Add config info
        status["config"] = {
            "paper": self.paper,
            "execute": self.execute,
            "trigger_time": f"{self.trigger_hour:02d}:{self.trigger_minute:02d}",
            "timezone": self.timezone,
            "state_file": self.state_file,
        }

        return status

    def get_retry_status(self) -> Dict:
        """Get retry status for dashboard display.

        Returns a dict with retry state, config, and backoff information.
        """
        state = self._load_state()
        retry_summary = state.get_retry_summary()
        retry_summary["retry_config"] = self.retry_config.to_dict()
        return retry_summary

    def get_next_rebalance_date(self) -> Optional[date]:
        """Calculate the next rebalance date (first trading day of next month).

        Returns
        -------
        date or None
            The next first-trading-day-of-month, or None if cannot determine.
        """
        from src.scheduler.trading_calendar import first_trading_day_of_month

        today = date.today()

        # Check if today is the first trading day (rebalance today)
        if is_first_trading_day_of_month(today):
            return today

        # Otherwise, find first trading day of next month
        if today.month == 12:
            next_year, next_month = today.year + 1, 1
        else:
            next_year, next_month = today.year, today.month + 1

        try:
            return first_trading_day_of_month(next_year, next_month)
        except ValueError:
            return None
