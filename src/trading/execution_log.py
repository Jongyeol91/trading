"""Structured JSONL execution logging for rebalance and retry events."""

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class LogEventType(str, Enum):
    REBALANCE_START = "rebalance_start"
    REBALANCE_COMPLETE = "rebalance_complete"
    ORDER_EXECUTED = "order_executed"
    RETRY_TRIGGERED = "retry_triggered"
    RETRY_COMPLETE = "retry_complete"
    FULL_REBALANCE_RETRY = "full_rebalance_retry"
    ERROR = "error"
    STOP_LOSS = "stop_loss"
    INFO = "info"


@dataclass
class LogEntry:
    """A single log entry."""
    timestamp: str
    event_type: str
    level: str
    message: str
    session_id: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "level": self.level,
            "message": self.message,
            "session_id": self.session_id,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LogEntry":
        return cls(
            timestamp=d.get("timestamp", ""),
            event_type=d.get("event_type", ""),
            level=d.get("level", "info"),
            message=d.get("message", ""),
            session_id=d.get("session_id", ""),
            details=d.get("details", {}),
        )


class ExecutionLog:
    """Structured JSONL execution logger."""

    def __init__(self, log_dir: str, session_id: Optional[str] = None):
        self.log_dir = log_dir
        self.session_id = session_id or str(uuid.uuid4())[:12]
        os.makedirs(log_dir, exist_ok=True)
        today = datetime.now().strftime("%Y-%m-%d")
        self.log_path = os.path.join(log_dir, f"execution_{today}.jsonl")

    def _write_entry(self, entry: LogEntry):
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry.to_dict()) + "\n")

    def _make_entry(
        self,
        event_type: str,
        level: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> LogEntry:
        return LogEntry(
            timestamp=datetime.now().isoformat(),
            event_type=event_type,
            level=level,
            message=message,
            session_id=self.session_id,
            details=details or {},
        )

    def log_rebalance_start(
        self,
        regime: str = "",
        capital: float = 0.0,
        is_retry: bool = False,
        pending_retry_count: int = 0,
    ):
        details = {
            "regime": regime,
            "capital": capital,
            "is_retry": is_retry,
            "pending_retry_count": pending_retry_count,
        }
        entry = self._make_entry(
            LogEventType.REBALANCE_START.value,
            "info",
            f"Rebalance started | regime={regime} capital={capital}",
            details,
        )
        self._write_entry(entry)

    def log_rebalance_complete(
        self,
        action: str = "",
        total_orders: int = 0,
        filled_orders: int = 0,
        failed_orders: int = 0,
        candidates: int = 0,
        regime: str = "",
        duration_seconds: float = 0.0,
        error_message: str = "",
    ):
        is_error = action == "error" or error_message
        level = "error" if is_error else "info"
        if is_error:
            msg = f"Rebalance FAILED | {error_message or action}"
        else:
            msg = f"Rebalance complete | action={action} filled={filled_orders}/{total_orders}"

        details = {
            "action": action,
            "total_orders": total_orders,
            "filled_orders": filled_orders,
            "failed_orders": failed_orders,
            "candidates": candidates,
            "regime": regime,
            "duration_seconds": duration_seconds,
        }
        if error_message:
            details["error_message"] = error_message

        entry = self._make_entry(
            LogEventType.REBALANCE_COMPLETE.value,
            level,
            msg,
            details,
        )
        self._write_entry(entry)

    def log_order(
        self,
        symbol: str,
        side: str,
        shares: float,
        dollars: float,
        status: str,
        fill_price: Optional[float] = None,
        error_message: Optional[str] = None,
    ):
        is_error = status == "failed" or error_message
        level = "error" if is_error else "info"
        msg = f"Order {status}: {side} {shares} shares of {symbol}"

        details: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "shares": shares,
            "dollars": dollars,
            "status": status,
        }
        if fill_price is not None:
            details["fill_price"] = fill_price
        if error_message:
            details["error_message"] = error_message

        entry = self._make_entry(
            LogEventType.ORDER_EXECUTED.value,
            level,
            msg,
            details,
        )
        self._write_entry(entry)

    def log_orders_from_summary(self, summary):
        """Log all orders from an ExecutionSummary."""
        for order in summary.orders:
            status_str = order.status.value if hasattr(order.status, 'value') else str(order.status)
            self.log_order(
                symbol=order.symbol,
                side=order.side,
                shares=order.requested_shares,
                dollars=order.requested_dollars,
                status=status_str,
                fill_price=order.filled_avg_price,
                error_message=order.error_message,
            )

    def log_error(
        self,
        message: str,
        error_type: str = "",
        phase: str = "",
        details: Optional[Dict[str, Any]] = None,
    ):
        d = details or {}
        d["error_type"] = error_type
        d["phase"] = phase
        entry = self._make_entry(
            LogEventType.ERROR.value,
            "error",
            message,
            d,
        )
        self._write_entry(entry)

    def log_retry_triggered(
        self,
        pending_count: int = 0,
        attempt_number: int = 0,
        consecutive_failures: int = 0,
    ):
        details = {
            "pending_count": pending_count,
            "attempt_number": attempt_number,
            "consecutive_failures": consecutive_failures,
        }
        entry = self._make_entry(
            LogEventType.RETRY_TRIGGERED.value,
            "info",
            f"Retry triggered | {pending_count} pending orders, attempt #{attempt_number}",
            details,
        )
        self._write_entry(entry)

    def log_retry_complete(
        self,
        filled: int = 0,
        failed: int = 0,
        total: int = 0,
        is_success: bool = True,
    ):
        level = "info" if is_success else "warning"
        details = {
            "filled": filled,
            "failed": failed,
            "total": total,
            "is_success": is_success,
        }
        entry = self._make_entry(
            LogEventType.RETRY_COMPLETE.value,
            level,
            f"Retry complete | filled={filled}/{total} failed={failed}",
            details,
        )
        self._write_entry(entry)

    def log_info(
        self,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ):
        """Log a general informational event."""
        entry = self._make_entry(
            LogEventType.INFO.value,
            "info",
            message,
            details,
        )
        self._write_entry(entry)

    def log_full_rebalance_retry(
        self,
        attempt_number: int = 0,
        consecutive_failures: int = 0,
        failure_phase: str = "",
        failure_reason: str = "",
        outcome: str = "",
    ):
        """Log a full rebalance retry attempt."""
        details = {
            "attempt_number": attempt_number,
            "consecutive_failures": consecutive_failures,
            "failure_phase": failure_phase,
            "failure_reason": failure_reason,
            "outcome": outcome,
        }
        entry = self._make_entry(
            LogEventType.FULL_REBALANCE_RETRY.value,
            "info" if outcome == "success" else "warning",
            f"Full rebalance retry #{attempt_number} | phase={failure_phase} outcome={outcome}",
            details,
        )
        self._write_entry(entry)

    def read_log(
        self,
        event_type: Optional[str] = None,
        level: Optional[str] = None,
        limit: int = 1000,
    ) -> List[LogEntry]:
        """Read log entries with optional filters."""
        if not os.path.exists(self.log_path):
            return []
        entries = []
        with open(self.log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if event_type and data.get("event_type") != event_type:
                    continue
                if level and data.get("level") != level:
                    continue
                entries.append(LogEntry.from_dict(data))
                if len(entries) >= limit:
                    break
        return entries

    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics of log entries."""
        if not os.path.exists(self.log_path):
            return {"total_entries": 0, "level_counts": {}, "type_counts": {}}

        entries = []
        with open(self.log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))

        level_counts: Dict[str, int] = {}
        type_counts: Dict[str, int] = {}
        for e in entries:
            lvl = e.get("level", "unknown")
            level_counts[lvl] = level_counts.get(lvl, 0) + 1
            et = e.get("event_type", "unknown")
            type_counts[et] = type_counts.get(et, 0) + 1

        return {
            "total_entries": len(entries),
            "level_counts": level_counts,
            "type_counts": type_counts,
        }
