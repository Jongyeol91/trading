"""Retry scheduler for failed rebalance orders.

When a monthly rebalance partially fails (some orders filled, some didn't),
pending orders are stored in RebalanceState. This module retries those orders
on subsequent trading days until they succeed or max retry days are exceeded.

Features:
- Exponential backoff between retry attempts (configurable base, min, max)
- Trading-day-aware scheduling (skips weekends/holidays)
- Per-order attempt tracking with configurable max attempts
- State persistence for crash recovery
- Integration with ExecutionLog for structured logging

Usage:
    state = load_rebalance_state("data/state/rebalance_state.json")
    if state.has_pending_retry:
        result = retry_pending_orders(paper=True, rebalance_state=state)
"""

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.trading.execution_log import ExecutionLog
from src.trading.rebalance_state import (
    PendingOrder,
    RebalanceState,
    RebalanceStatus,
    RetryType,
    load_rebalance_state,
    record_rebalance_success,
    save_rebalance_state,
)

logger = logging.getLogger(__name__)

# Default constants
DEFAULT_REBALANCE_STATE_FILE = "data/state/rebalance_state.json"
MAX_ORDER_RETRY_ATTEMPTS = 3
MAX_RETRY_DAYS = 5


# ---------------------------------------------------------------------------
# RetryConfig
# ---------------------------------------------------------------------------


@dataclass
class RetryConfig:
    """Configuration for retry scheduling with exponential backoff."""

    max_order_attempts: int = MAX_ORDER_RETRY_ATTEMPTS
    max_retry_days: int = MAX_RETRY_DAYS
    backoff_base: int = 2
    backoff_min_days: int = 1
    backoff_max_days: int = 5

    def calculate_backoff_days(self, consecutive_failures: int) -> int:
        """Calculate backoff wait in trading days using exponential backoff.

        Formula: min(max_days, max(min_days, base^(failures-1)))

        Args:
            consecutive_failures: Number of consecutive failures so far.

        Returns:
            Number of trading days to wait before next retry.
        """
        if consecutive_failures <= 0:
            return self.backoff_min_days

        exponent = consecutive_failures - 1
        raw = self.backoff_base ** exponent
        clamped = max(self.backoff_min_days, min(self.backoff_max_days, raw))
        return clamped

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_order_attempts": self.max_order_attempts,
            "max_retry_days": self.max_retry_days,
            "backoff_base": self.backoff_base,
            "backoff_min_days": self.backoff_min_days,
            "backoff_max_days": self.backoff_max_days,
        }


# ---------------------------------------------------------------------------
# RetryResult
# ---------------------------------------------------------------------------


@dataclass
class RetryResult:
    """Result of a retry attempt."""

    attempted: bool = False
    reason: str = ""
    orders_retried: int = 0
    orders_filled: int = 0
    orders_failed: int = 0
    orders_exhausted: int = 0
    all_resolved: bool = False
    error: Optional[Exception] = None
    remaining_pending: List[PendingOrder] = field(default_factory=list)
    execution_summary: Optional[Any] = None

    @property
    def is_success(self) -> bool:
        if self.error is not None:
            return False
        if not self.attempted:
            return False
        return self.orders_failed == 0 and self.orders_retried > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempted": self.attempted,
            "reason": self.reason,
            "is_success": self.is_success,
            "orders_retried": self.orders_retried,
            "orders_filled": self.orders_filled,
            "orders_failed": self.orders_failed,
            "orders_exhausted": self.orders_exhausted,
            "all_resolved": self.all_resolved,
            "error": str(self.error) if self.error else None,
        }


# ---------------------------------------------------------------------------
# Trading calendar helpers (imported lazily to avoid circular deps)
# ---------------------------------------------------------------------------


def _import_calendar():
    """Import trading calendar functions."""
    from src.scheduler.trading_calendar import (
        is_trading_day,
        next_trading_day,
        get_trading_days,
    )
    return is_trading_day, next_trading_day, get_trading_days


# These are importable for patching by tests
def is_trading_day(d: date) -> bool:
    _, _, _ = None, None, None
    from src.scheduler.trading_calendar import is_trading_day as _is_td
    return _is_td(d)


def next_trading_day(d: date) -> date:
    from src.scheduler.trading_calendar import next_trading_day as _ntd
    return _ntd(d)


def get_trading_days(start: date, end: date) -> List[date]:
    from src.scheduler.trading_calendar import get_trading_days as _gtd
    return _gtd(start, end)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def compute_next_order_retry_date(
    base_date: date,
    consecutive_failures: int,
    config: Optional[RetryConfig] = None,
) -> date:
    """Compute the next eligible retry date using backoff and trading calendar.

    Args:
        base_date: Date of the last failure.
        consecutive_failures: Number of consecutive failures.
        config: Retry configuration.

    Returns:
        Next eligible trading day for retry.
    """
    if config is None:
        config = RetryConfig()

    backoff_days = config.calculate_backoff_days(consecutive_failures)

    # Try to get trading days from calendar
    try:
        # Look ahead enough calendar days to find trading days
        end_date = base_date + timedelta(days=backoff_days * 3 + 10)
        trading_days = get_trading_days(base_date + timedelta(days=1), end_date)

        if len(trading_days) >= backoff_days:
            return trading_days[backoff_days - 1]
    except Exception:
        pass

    # Fallback: use next_trading_day iteratively
    try:
        current = base_date
        for _ in range(backoff_days):
            current = next_trading_day(current)
        return current
    except Exception:
        # Ultimate fallback: just add calendar days
        return base_date + timedelta(days=backoff_days)


def should_retry_today(
    today: Optional[date] = None,
    rebalance_state: Optional[RebalanceState] = None,
    state_file: Optional[str] = None,
    config: Optional[RetryConfig] = None,
) -> Tuple[bool, str, Optional[RebalanceState]]:
    """Unified pre-flight check for retry eligibility.

    Checks:
    1. Is today a trading day?
    2. Are there pending retry orders?
    3. Has max retry days been exceeded?
    4. Has the backoff period elapsed?

    Args:
        today: Current date (defaults to today).
        rebalance_state: Pre-loaded rebalance state.
        state_file: Path to state file (used if rebalance_state is None).
        config: Retry configuration.

    Returns:
        Tuple of (should_retry, reason_string, rebalance_state).
    """
    if today is None:
        today = date.today()
    if config is None:
        config = RetryConfig()

    # Check if trading day
    try:
        if not is_trading_day(today):
            return False, "not_a_trading_day", rebalance_state
    except Exception:
        pass  # If calendar unavailable, proceed anyway

    # Load state if needed
    if rebalance_state is None and state_file:
        rebalance_state = load_rebalance_state(state_file)
    if rebalance_state is None:
        rebalance_state = RebalanceState()

    # Check if any retry is needed (order-level or full rebalance)
    if not rebalance_state.needs_retry:
        return False, "no_pending_retry", rebalance_state

    # Check max retry days
    if rebalance_state.consecutive_failures >= config.max_retry_days:
        return (
            False,
            f"max_retry_days_exceeded ({rebalance_state.consecutive_failures} >= {config.max_retry_days})",
            rebalance_state,
        )

    # Check backoff
    try:
        last_completed = None
        if rebalance_state.current_attempt and rebalance_state.current_attempt.completed_at:
            completed_str = rebalance_state.current_attempt.completed_at
            if "T" in completed_str:
                last_completed = datetime.fromisoformat(completed_str).date()
            else:
                last_completed = date.fromisoformat(completed_str)

        if last_completed:
            eligible_date = compute_next_order_retry_date(
                last_completed,
                rebalance_state.consecutive_failures,
                config,
            )
            if today < eligible_date:
                wait_days = (eligible_date - today).days
                return (
                    False,
                    f"backoff_not_satisfied (eligible={eligible_date.isoformat()}, wait={wait_days} calendar days)",
                    rebalance_state,
                )
    except Exception as e:
        logger.warning("Backoff calculation failed: %s. Allowing retry.", e)

    retry_type = rebalance_state.retry_type
    if retry_type == RetryType.FULL_REBALANCE:
        return (
            True,
            f"full_rebalance_retry_eligible (failures={rebalance_state.consecutive_failures})",
            rebalance_state,
        )

    pending_count = len(rebalance_state.pending_orders)
    return (
        True,
        f"retry_eligible ({pending_count} pending)",
        rebalance_state,
    )


def check_pending_retry(
    rebalance_state: Optional[RebalanceState] = None,
    state_file: Optional[str] = None,
) -> Tuple[bool, List[Dict], Optional[RebalanceState]]:
    """Check if there are pending retry orders.

    Args:
        rebalance_state: Pre-loaded state.
        state_file: Path to state file.

    Returns:
        Tuple of (needs_retry, order_dicts, state).
    """
    if rebalance_state is None and state_file:
        rebalance_state = load_rebalance_state(state_file)
    if rebalance_state is None:
        rebalance_state = RebalanceState()

    if not rebalance_state.has_pending_retry:
        return False, [], rebalance_state

    orders = [
        {
            "symbol": p.symbol,
            "side": p.side,
            "shares": p.shares,
            "dollars": p.dollars,
            "reason": p.reason,
            "attempts": p.attempts,
        }
        for p in rebalance_state.pending_orders
    ]
    return True, orders, rebalance_state


def _filter_retryable_orders(
    state: RebalanceState,
    max_attempts: Optional[int] = None,
) -> Tuple[List[PendingOrder], List[PendingOrder]]:
    """Split pending orders into retryable and exhausted.

    Args:
        state: Rebalance state with pending orders.
        max_attempts: Max attempts per order (defaults to MAX_ORDER_RETRY_ATTEMPTS).

    Returns:
        Tuple of (retryable_orders, exhausted_orders).
    """
    if max_attempts is None:
        max_attempts = MAX_ORDER_RETRY_ATTEMPTS

    if not state.has_pending_retry:
        return [], []

    retryable = []
    exhausted = []
    for order in state.pending_orders:
        if order.attempts >= max_attempts:
            exhausted.append(order)
        else:
            retryable.append(order)

    return retryable, exhausted


def _increment_attempt_counts(orders: List[PendingOrder]) -> List[Dict]:
    """Convert PendingOrder objects to order dicts with incremented attempts
    and "retry_" prefixed reasons.

    Args:
        orders: List of PendingOrder objects.

    Returns:
        List of order dicts suitable for execute_orders.
    """
    result = []
    for order in orders:
        reason = order.reason
        if reason and not reason.startswith("retry_"):
            reason = f"retry_{reason}"

        result.append({
            "symbol": order.symbol,
            "side": order.side,
            "shares": order.shares,
            "dollars": order.dollars,
            "reason": reason,
            "qty": order.shares,
            "notional": order.dollars,
        })
    return result


def _build_new_pending(
    original_orders: List[PendingOrder],
    execution_summary,
    exhausted: List[PendingOrder],
    max_attempts: int = MAX_ORDER_RETRY_ATTEMPTS,
) -> List[Dict]:
    """Build updated pending orders list after a retry attempt.

    Failed orders get their attempt count incremented. Orders that
    reach max_attempts are dropped (considered exhausted).

    Args:
        original_orders: Orders that were retried.
        execution_summary: Result of the retry execution.
        exhausted: Orders already at max attempts (not retried).
        max_attempts: Maximum attempts per order.

    Returns:
        List of pending order dicts for continued retry.
    """
    # Build a set of filled symbols
    filled_symbols = {o.symbol for o in execution_summary.filled_orders}
    failed_symbols = {o.symbol for o in execution_summary.failed_orders}

    new_pending = []
    for order in original_orders:
        if order.symbol in filled_symbols:
            continue  # Successfully filled, no longer pending

        if order.symbol in failed_symbols:
            new_attempts = order.attempts + 1
            if new_attempts >= max_attempts:
                logger.warning(
                    "Order for %s exhausted after %d attempts, dropping",
                    order.symbol, new_attempts,
                )
                continue  # Exhausted

            new_pending.append({
                "symbol": order.symbol,
                "side": order.side,
                "shares": order.shares,
                "dollars": order.dollars,
                "reason": order.reason,
                "attempts": new_attempts,
                "error_message": getattr(
                    next((o for o in execution_summary.failed_orders if o.symbol == order.symbol), None),
                    "error_message", "",
                ) or "",
            })

    return new_pending


def retry_pending_orders(
    paper: bool = True,
    execute: bool = True,
    rebalance_state: Optional[RebalanceState] = None,
    state_file: Optional[str] = None,
    executor_fn: Optional[Callable] = None,
    execution_log: Optional[ExecutionLog] = None,
    max_retry_days: int = MAX_RETRY_DAYS,
    config: Optional[RetryConfig] = None,
    notifier: Optional[Any] = None,
) -> RetryResult:
    """Retry pending orders from a previously failed rebalance.

    Args:
        paper: Paper trading mode.
        execute: If True, actually submit orders. If False, dry run.
        rebalance_state: Current rebalance state with pending orders.
        state_file: Path to state file for loading/saving.
        executor_fn: Optional custom executor function (for testing).
        execution_log: Optional execution log for structured logging.
        max_retry_days: Max consecutive failure days before giving up.
        config: RetryConfig for backoff and attempt limits.
        notifier: Optional Notifier for sending alerts on critical events.

    Returns:
        RetryResult with outcome details.
    """
    result = RetryResult()

    if config is None:
        config = RetryConfig(max_retry_days=max_retry_days)

    # Load state from file if needed
    if rebalance_state is None and state_file:
        rebalance_state = load_rebalance_state(state_file)

    if rebalance_state is None or not rebalance_state.has_pending_retry:
        result.reason = "no_pending_retry"
        return result

    # Check max retry days
    if rebalance_state.consecutive_failures >= config.max_retry_days:
        result.reason = f"max_retry_days_exceeded ({rebalance_state.consecutive_failures} >= {config.max_retry_days})"
        result.all_resolved = True  # Give up

        if execution_log:
            execution_log.log_error(
                message=result.reason,
                error_type="MaxRetryDaysExceeded",
                phase="retry_check",
            )

        # Send critical notification
        if notifier:
            try:
                notifier.notify_max_retries_exceeded(
                    consecutive_failures=rebalance_state.consecutive_failures,
                    max_retry_days=config.max_retry_days,
                    last_failure_reason=rebalance_state.last_failure_reason,
                    last_failure_phase=rebalance_state.last_failure_phase,
                    pending_order_count=len(rebalance_state.pending_orders),
                )
            except Exception as e:
                logger.error("Failed to send max-retries notification: %s", e)

        return result

    # Filter retryable vs exhausted
    retryable, exhausted = _filter_retryable_orders(
        rebalance_state, max_attempts=config.max_order_attempts,
    )

    result.orders_exhausted = len(exhausted)

    if not retryable:
        result.reason = "all_orders_exhausted"
        result.all_resolved = True

        # Notify about exhausted orders
        if notifier and exhausted:
            for order in exhausted:
                try:
                    notifier.notify_order_exhausted(
                        symbol=order.symbol,
                        attempts=order.attempts,
                        max_attempts=config.max_order_attempts,
                        side=order.side,
                        error_message=order.error_message,
                    )
                except Exception as e:
                    logger.error("Failed to send order-exhausted notification: %s", e)

        return result

    # Log retry start
    if execution_log:
        execution_log.log_retry_triggered(
            pending_count=len(retryable),
            attempt_number=rebalance_state.consecutive_failures + 1,
            consecutive_failures=rebalance_state.consecutive_failures,
        )

    # Convert to order dicts
    order_dicts = _increment_attempt_counts(retryable)
    result.orders_retried = len(order_dicts)
    result.attempted = True

    if not execute:
        # Dry run
        result.reason = "dry_run_success"
        result.orders_filled = len(order_dicts)
        result.all_resolved = True
        return result

    # Execute orders
    from src.trading.executor import execute_orders as default_execute
    executor = executor_fn or (lambda orders: default_execute(orders, paper=paper))

    try:
        summary = executor(order_dicts)
        result.execution_summary = summary

        # Log individual orders
        if execution_log:
            execution_log.log_orders_from_summary(summary)

        result.orders_filled = len(summary.filled_orders)
        result.orders_failed = len(summary.failed_orders)

        # Build new pending orders
        new_pending = _build_new_pending(
            retryable, summary, exhausted,
            max_attempts=config.max_order_attempts,
        )

        # Determine if all resolved
        result.all_resolved = len(new_pending) == 0 and len(exhausted) == 0

        # Update rebalance state
        if result.all_resolved and result.orders_failed == 0:
            record_rebalance_success(
                rebalance_state,
                total_orders=result.orders_retried,
                filled_orders=result.orders_filled,
            )
            result.reason = "retry_success"
        else:
            # Update pending actions
            if rebalance_state.current_attempt:
                rebalance_state.current_attempt.pending_actions = [
                    PendingOrder.from_dict(p) if isinstance(p, dict) else p
                    for p in new_pending
                ]
                rebalance_state.current_attempt.status = RebalanceStatus.RETRY_SCHEDULED
                rebalance_state.consecutive_failures += 1
            result.reason = "partial_retry"

        # Persist state
        if state_file:
            save_rebalance_state(rebalance_state, state_file)

        # Log retry complete
        if execution_log:
            execution_log.log_retry_complete(
                filled=result.orders_filled,
                failed=result.orders_failed,
                total=result.orders_retried,
                is_success=result.is_success,
            )

        # Notify about retry outcome
        if notifier:
            try:
                notifier.notify_retry_outcome(
                    is_success=result.is_success,
                    orders_filled=result.orders_filled,
                    orders_failed=result.orders_failed,
                    orders_retried=result.orders_retried,
                    consecutive_failures=rebalance_state.consecutive_failures,
                )
            except Exception as e_notify:
                logger.error("Failed to send retry-outcome notification: %s", e_notify)

        # Notify about individually exhausted orders
        if notifier:
            for order in exhausted:
                try:
                    notifier.notify_order_exhausted(
                        symbol=order.symbol,
                        attempts=order.attempts,
                        max_attempts=config.max_order_attempts,
                        side=order.side,
                        error_message=order.error_message,
                    )
                except Exception as e_notify:
                    logger.error("Failed to send order-exhausted notification: %s", e_notify)

    except Exception as e:
        result.error = e
        result.reason = f"execution_error: {e}"
        logger.error("Retry execution failed: %s", e)

        if execution_log:
            execution_log.log_error(
                message=f"Retry execution failed: {e}",
                error_type=type(e).__name__,
                phase="retry_execution",
            )

    return result
