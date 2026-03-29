"""Persistent rebalance state tracking.

Tracks the status of monthly rebalancing attempts, including partial failures
and pending retry orders. State is persisted as JSON so it survives process
restarts and enables retry-on-next-trading-day logic.

Usage:
    state = load_rebalance_state("data/state/rebalance_state.json")
    record_rebalance_start(state, regime_signal="bullish")
    # ... execute rebalance ...
    record_rebalance_success(state, total_orders=10, filled_orders=10)
    save_rebalance_state(state, "data/state/rebalance_state.json")
"""

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class RebalanceStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    RETRY_SCHEDULED = "retry_scheduled"


class RebalancePhase(str, Enum):
    REGIME_CHECK = "regime_check"
    MOMENTUM_SCORING = "momentum_scoring"
    ALLOCATION = "allocation"
    ORDER_GENERATION = "order_generation"
    ORDER_EXECUTION = "order_execution"
    COMPLETE = "complete"


class RetryType(str, Enum):
    """Type of retry needed on the next trading day."""
    NONE = "none"
    ORDER_RETRY = "order_retry"           # Retry specific failed orders
    FULL_REBALANCE = "full_rebalance"     # Retry the entire rebalance pipeline


@dataclass
class PendingOrder:
    """An order that failed and is pending retry."""

    symbol: str
    side: str
    shares: float
    dollars: float
    reason: str = ""
    error_message: str = ""
    attempts: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PendingOrder":
        return cls(
            symbol=d.get("symbol", ""),
            side=d.get("side", "buy"),
            shares=d.get("shares", 0.0),
            dollars=d.get("dollars", 0.0),
            reason=d.get("reason", ""),
            error_message=d.get("error_message", ""),
            attempts=d.get("attempts", 0),
        )


@dataclass
class RebalanceAttempt:
    """Record of a single rebalance attempt."""

    attempt_id: str = ""
    started_at: str = ""
    completed_at: str = ""
    status: RebalanceStatus = RebalanceStatus.PENDING
    regime_signal: str = ""
    failure_phase: str = ""
    failure_reason: str = ""
    total_orders: int = 0
    filled_orders: int = 0
    failed_orders: int = 0
    pending_actions: List[PendingOrder] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status": self.status.value if isinstance(self.status, RebalanceStatus) else self.status,
            "regime_signal": self.regime_signal,
            "failure_phase": self.failure_phase,
            "failure_reason": self.failure_reason,
            "total_orders": self.total_orders,
            "filled_orders": self.filled_orders,
            "failed_orders": self.failed_orders,
            "pending_actions": [
                p.to_dict() if isinstance(p, PendingOrder) else p
                for p in self.pending_actions
            ],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RebalanceAttempt":
        status_val = d.get("status", "pending")
        try:
            status = RebalanceStatus(status_val)
        except ValueError:
            status = RebalanceStatus.PENDING

        pending = []
        for p in d.get("pending_actions", []):
            if isinstance(p, dict):
                pending.append(PendingOrder.from_dict(p))
            elif isinstance(p, PendingOrder):
                pending.append(p)

        return cls(
            attempt_id=d.get("attempt_id", ""),
            started_at=d.get("started_at", ""),
            completed_at=d.get("completed_at", ""),
            status=status,
            regime_signal=d.get("regime_signal", ""),
            failure_phase=d.get("failure_phase", ""),
            failure_reason=d.get("failure_reason", ""),
            total_orders=d.get("total_orders", 0),
            filled_orders=d.get("filled_orders", 0),
            failed_orders=d.get("failed_orders", 0),
            pending_actions=pending,
        )


@dataclass
class RebalanceState:
    """Full rebalance state with current attempt and history."""

    current_attempt: Optional[RebalanceAttempt] = None
    history: List[RebalanceAttempt] = field(default_factory=list)
    consecutive_failures: int = 0
    last_successful_rebalance: str = ""

    @property
    def has_pending_retry(self) -> bool:
        """Check if there are pending orders from a failed attempt."""
        if self.current_attempt is None:
            return False
        return (
            self.current_attempt.status
            in (RebalanceStatus.RETRY_SCHEDULED, RebalanceStatus.PARTIAL, RebalanceStatus.FAILED)
            and len(self.current_attempt.pending_actions) > 0
        )

    @property
    def pending_orders(self) -> List[PendingOrder]:
        """Get pending retry orders."""
        if self.current_attempt and self.has_pending_retry:
            return self.current_attempt.pending_actions
        return []

    @property
    def needs_retry(self) -> bool:
        """Check if any retry is needed on the next trading day.

        This covers both:
        - ORDER_RETRY: specific failed orders that can be individually retried
        - FULL_REBALANCE: the entire pipeline failed before orders were generated
          (e.g., regime check failure, momentum scoring error, allocation error)

        Returns:
            True if the system should attempt a retry on the next trading day.
        """
        if self.current_attempt is None:
            return False
        return self.current_attempt.status in (
            RebalanceStatus.RETRY_SCHEDULED,
            RebalanceStatus.PARTIAL,
            RebalanceStatus.FAILED,
        )

    @property
    def retry_type(self) -> "RetryType":
        """Determine what type of retry is needed.

        Returns:
            RetryType.NONE if no retry needed.
            RetryType.ORDER_RETRY if specific failed orders can be retried.
            RetryType.FULL_REBALANCE if the entire pipeline needs re-execution.
        """
        if not self.needs_retry:
            return RetryType.NONE

        # If there are pending orders, we can retry just those
        if self.current_attempt and len(self.current_attempt.pending_actions) > 0:
            return RetryType.ORDER_RETRY

        # Failed with no pending orders means a pre-execution phase failed
        # (regime check, momentum scoring, allocation, order generation)
        return RetryType.FULL_REBALANCE

    @property
    def last_failure_reason(self) -> str:
        """Get the failure reason from the current (failed) attempt.

        Useful for dashboard display and monitoring queries.

        Returns:
            Failure reason string, or empty string if no failure.
        """
        if self.current_attempt is None:
            return ""
        if self.current_attempt.status not in (
            RebalanceStatus.FAILED,
            RebalanceStatus.PARTIAL,
            RebalanceStatus.RETRY_SCHEDULED,
        ):
            return ""
        return self.current_attempt.failure_reason

    @property
    def last_failure_phase(self) -> str:
        """Get the phase where the last failure occurred.

        Returns:
            Phase string (e.g., 'regime_check', 'order_execution'), or empty.
        """
        if self.current_attempt is None:
            return ""
        if self.current_attempt.status not in (
            RebalanceStatus.FAILED,
            RebalanceStatus.PARTIAL,
            RebalanceStatus.RETRY_SCHEDULED,
        ):
            return ""
        return self.current_attempt.failure_phase

    @property
    def last_failure_timestamp(self) -> str:
        """Get the timestamp of the last failure.

        Returns:
            ISO timestamp string, or empty string if no failure.
        """
        if self.current_attempt is None:
            return ""
        if self.current_attempt.status not in (
            RebalanceStatus.FAILED,
            RebalanceStatus.PARTIAL,
            RebalanceStatus.RETRY_SCHEDULED,
        ):
            return ""
        return self.current_attempt.completed_at

    def get_retry_summary(self) -> Dict[str, Any]:
        """Get a summary dict of the current retry state for monitoring/dashboard.

        Returns:
            Dict with retry status information suitable for API responses.
        """
        return {
            "needs_retry": self.needs_retry,
            "retry_type": self.retry_type.value,
            "consecutive_failures": self.consecutive_failures,
            "last_failure_reason": self.last_failure_reason,
            "last_failure_phase": self.last_failure_phase,
            "last_failure_timestamp": self.last_failure_timestamp,
            "pending_order_count": len(self.pending_orders),
            "last_successful_rebalance": self.last_successful_rebalance,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_attempt": self.current_attempt.to_dict() if self.current_attempt else None,
            "history": [a.to_dict() for a in self.history],
            "consecutive_failures": self.consecutive_failures,
            "last_successful_rebalance": self.last_successful_rebalance,
            "needs_retry": self.needs_retry,
            "retry_type": self.retry_type.value,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RebalanceState":
        current = None
        if d.get("current_attempt"):
            current = RebalanceAttempt.from_dict(d["current_attempt"])

        history = [
            RebalanceAttempt.from_dict(a)
            for a in d.get("history", [])
        ]

        return cls(
            current_attempt=current,
            history=history,
            consecutive_failures=d.get("consecutive_failures", 0),
            last_successful_rebalance=d.get("last_successful_rebalance", ""),
        )


def record_rebalance_start(
    state: RebalanceState,
    regime_signal: str = "",
) -> None:
    """Record the start of a rebalance attempt."""
    import uuid

    attempt = RebalanceAttempt(
        attempt_id=str(uuid.uuid4())[:12],
        started_at=datetime.now().isoformat(),
        status=RebalanceStatus.IN_PROGRESS,
        regime_signal=regime_signal,
    )
    state.current_attempt = attempt
    logger.info("Rebalance attempt started: %s", attempt.attempt_id)


def record_rebalance_success(
    state: RebalanceState,
    total_orders: int = 0,
    filled_orders: int = 0,
) -> None:
    """Record a successful rebalance completion."""
    if state.current_attempt is None:
        return

    now = datetime.now().isoformat()
    state.current_attempt.status = RebalanceStatus.SUCCESS
    state.current_attempt.completed_at = now
    state.current_attempt.total_orders = total_orders
    state.current_attempt.filled_orders = filled_orders
    state.current_attempt.failed_orders = 0
    state.current_attempt.pending_actions = []

    state.consecutive_failures = 0
    state.last_successful_rebalance = now

    # Move to history
    state.history.append(state.current_attempt)
    if len(state.history) > 30:
        state.history = state.history[-30:]

    logger.info(
        "Rebalance success: %d/%d orders filled",
        filled_orders, total_orders,
    )


def record_rebalance_failure(
    state: RebalanceState,
    failure_phase: RebalancePhase,
    failure_reason: str = "",
    pending_orders: Optional[List[Dict]] = None,
    total_orders: int = 0,
    filled_orders: int = 0,
    failed_orders: int = 0,
) -> None:
    """Record a failed or partially failed rebalance."""
    if state.current_attempt is None:
        return

    now = datetime.now().isoformat()
    state.current_attempt.completed_at = now
    state.current_attempt.failure_phase = failure_phase.value
    state.current_attempt.failure_reason = failure_reason
    state.current_attempt.total_orders = total_orders
    state.current_attempt.filled_orders = filled_orders
    state.current_attempt.failed_orders = failed_orders

    # Convert pending order dicts to PendingOrder objects
    if pending_orders:
        state.current_attempt.pending_actions = [
            PendingOrder.from_dict(p) if isinstance(p, dict) else p
            for p in pending_orders
        ]
        state.current_attempt.status = RebalanceStatus.RETRY_SCHEDULED
    else:
        state.current_attempt.status = RebalanceStatus.FAILED

    state.consecutive_failures += 1

    logger.warning(
        "Rebalance failure at %s: %s (failures=%d, pending=%d)",
        failure_phase.value,
        failure_reason,
        state.consecutive_failures,
        len(state.current_attempt.pending_actions),
    )


def save_rebalance_state(state: RebalanceState, file_path: str) -> None:
    """Persist rebalance state to JSON file."""
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    tmp_path = file_path + ".tmp"
    try:
        with open(tmp_path, "w") as f:
            json.dump(state.to_dict(), f, indent=2)
        os.replace(tmp_path, file_path)
        logger.debug("Saved rebalance state to %s", file_path)
    except OSError as e:
        logger.error("Failed to save rebalance state: %s", e)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def load_rebalance_state(file_path: str) -> RebalanceState:
    """Load rebalance state from JSON file."""
    if not os.path.exists(file_path):
        return RebalanceState()

    try:
        with open(file_path) as f:
            data = json.load(f)
        return RebalanceState.from_dict(data)
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.error("Failed to load rebalance state: %s", e)
        return RebalanceState()
