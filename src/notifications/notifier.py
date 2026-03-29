"""Notification system for alerting on critical trading events.

Supports multiple notification channels:
- File-based alerts (always active, stored in data/alerts/)
- Console/log alerts (always active)
- macOS desktop notifications (via osascript, for local Mac execution)

Notifications are triggered when:
- Rebalance retry exhausts max attempts
- Consecutive failures exceed threshold
- Critical errors in stop-loss execution
"""

import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


def _send_macos_notification(title: str, message: str, sound: bool = True) -> bool:
    """Send a macOS desktop notification via osascript.

    Only works on macOS. Silently returns False on other platforms.

    Args:
        title: Notification title.
        message: Notification body.
        sound: Whether to play a sound.

    Returns:
        True if notification was sent successfully.
    """
    if sys.platform != "darwin":
        return False

    try:
        script = f'display notification "{message}" with title "{title}"'
        if sound:
            script += ' sound name "Ping"'
        subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            timeout=5,
        )
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
        logger.debug("macOS notification failed: %s", e)
        return False


class AlertLevel(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertType(str, Enum):
    MAX_RETRIES_EXCEEDED = "max_retries_exceeded"
    ORDER_EXHAUSTED = "order_exhausted"
    REBALANCE_FAILED = "rebalance_failed"
    CONSECUTIVE_FAILURES = "consecutive_failures"
    STOP_LOSS_ERROR = "stop_loss_error"
    RETRY_SUCCESS = "retry_success"
    RETRY_PARTIAL = "retry_partial"


@dataclass
class Alert:
    """A single alert notification."""

    timestamp: str = ""
    level: str = "warning"
    alert_type: str = ""
    title: str = ""
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    acknowledged: bool = False
    alert_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "level": self.level,
            "alert_type": self.alert_type,
            "title": self.title,
            "message": self.message,
            "details": self.details,
            "acknowledged": self.acknowledged,
            "alert_id": self.alert_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Alert":
        return cls(
            timestamp=d.get("timestamp", ""),
            level=d.get("level", "warning"),
            alert_type=d.get("alert_type", ""),
            title=d.get("title", ""),
            message=d.get("message", ""),
            details=d.get("details", {}),
            acknowledged=d.get("acknowledged", False),
            alert_id=d.get("alert_id", ""),
        )


class Notifier:
    """Manages alert creation, persistence, and delivery.

    Alerts are stored as JSONL in a daily file under alerts_dir.
    """

    def __init__(
        self,
        alerts_dir: str = "data/alerts",
        on_alert: Optional[Callable[["Alert"], None]] = None,
        desktop_notifications: bool = True,
    ):
        self.alerts_dir = alerts_dir
        os.makedirs(alerts_dir, exist_ok=True)
        self._on_alert = on_alert
        self._alert_counter = 0
        self._desktop_notifications = desktop_notifications

    @property
    def _alert_file(self) -> str:
        today = datetime.now().strftime("%Y-%m-%d")
        return os.path.join(self.alerts_dir, f"alerts_{today}.jsonl")

    def _generate_id(self) -> str:
        self._alert_counter += 1
        ts = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"alert_{ts}_{self._alert_counter}"

    def _write_alert(self, alert: Alert) -> None:
        """Persist alert to JSONL file."""
        try:
            with open(self._alert_file, "a") as f:
                f.write(json.dumps(alert.to_dict()) + "\n")
        except OSError as e:
            logger.error("Failed to write alert: %s", e)

    def _deliver_alert(self, alert: Alert) -> None:
        """Deliver alert through configured channels."""
        # Always log
        log_fn = logger.warning if alert.level == "warning" else logger.critical
        if alert.level == "info":
            log_fn = logger.info
        log_fn(
            "ALERT [%s] %s: %s",
            alert.level.upper(),
            alert.title,
            alert.message,
        )

        # Persist
        self._write_alert(alert)

        # macOS desktop notification for warning/critical alerts
        if self._desktop_notifications and alert.level in ("warning", "critical"):
            try:
                prefix = "CRITICAL: " if alert.level == "critical" else ""
                _send_macos_notification(
                    title=f"Momentum Trader: {prefix}{alert.title}",
                    message=alert.message[:200] if alert.message else "",
                    sound=alert.level == "critical",
                )
            except Exception as e:
                logger.debug("Desktop notification failed: %s", e)

        # Custom callback
        if self._on_alert:
            try:
                self._on_alert(alert)
            except Exception as e:
                logger.error("Alert callback failed: %s", e)

    def send_alert(
        self,
        level: str,
        alert_type: str,
        title: str,
        message: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> Alert:
        """Create and deliver an alert.

        Args:
            level: Alert severity (info, warning, critical).
            alert_type: Category of alert.
            title: Short summary.
            message: Detailed description.
            details: Structured data.

        Returns:
            The created Alert object.
        """
        alert = Alert(
            timestamp=datetime.now().isoformat(),
            level=level,
            alert_type=alert_type,
            title=title,
            message=message,
            details=details or {},
            acknowledged=False,
            alert_id=self._generate_id(),
        )
        self._deliver_alert(alert)
        return alert

    def notify_max_retries_exceeded(
        self,
        consecutive_failures: int,
        max_retry_days: int,
        last_failure_reason: str = "",
        last_failure_phase: str = "",
        pending_order_count: int = 0,
    ) -> Alert:
        """Send critical alert when max retry days are exceeded.

        This is the most important alert — means the system has given up
        on retrying and requires manual intervention.
        """
        return self.send_alert(
            level=AlertLevel.CRITICAL.value,
            alert_type=AlertType.MAX_RETRIES_EXCEEDED.value,
            title=f"Rebalance retries exhausted ({consecutive_failures}/{max_retry_days} days)",
            message=(
                f"The monthly rebalance has failed for {consecutive_failures} consecutive "
                f"trading days, exceeding the maximum of {max_retry_days}. "
                f"Manual intervention is required. "
                f"Last failure: {last_failure_reason} at phase: {last_failure_phase}. "
                f"Pending orders: {pending_order_count}."
            ),
            details={
                "consecutive_failures": consecutive_failures,
                "max_retry_days": max_retry_days,
                "last_failure_reason": last_failure_reason,
                "last_failure_phase": last_failure_phase,
                "pending_order_count": pending_order_count,
            },
        )

    def notify_order_exhausted(
        self,
        symbol: str,
        attempts: int,
        max_attempts: int,
        side: str = "",
        error_message: str = "",
    ) -> Alert:
        """Send warning when an individual order exhausts retry attempts."""
        return self.send_alert(
            level=AlertLevel.WARNING.value,
            alert_type=AlertType.ORDER_EXHAUSTED.value,
            title=f"Order for {symbol} exhausted after {attempts} attempts",
            message=(
                f"The {side} order for {symbol} has failed {attempts} times "
                f"(max: {max_attempts}) and will not be retried. "
                f"Last error: {error_message}"
            ),
            details={
                "symbol": symbol,
                "side": side,
                "attempts": attempts,
                "max_attempts": max_attempts,
                "error_message": error_message,
            },
        )

    def notify_retry_outcome(
        self,
        is_success: bool,
        orders_filled: int,
        orders_failed: int,
        orders_retried: int,
        consecutive_failures: int,
    ) -> Alert:
        """Send notification about retry attempt outcome."""
        if is_success:
            return self.send_alert(
                level=AlertLevel.INFO.value,
                alert_type=AlertType.RETRY_SUCCESS.value,
                title=f"Retry succeeded: {orders_filled}/{orders_retried} orders filled",
                message=(
                    f"All {orders_retried} retried orders were filled successfully. "
                    f"Consecutive failure count reset."
                ),
                details={
                    "orders_filled": orders_filled,
                    "orders_retried": orders_retried,
                    "consecutive_failures": 0,
                },
            )
        else:
            return self.send_alert(
                level=AlertLevel.WARNING.value,
                alert_type=AlertType.RETRY_PARTIAL.value,
                title=f"Retry partial: {orders_filled}/{orders_retried} filled, {orders_failed} failed",
                message=(
                    f"Retry attempt completed with {orders_failed} failures. "
                    f"Consecutive failures: {consecutive_failures}. "
                    f"Will retry on next eligible trading day."
                ),
                details={
                    "orders_filled": orders_filled,
                    "orders_failed": orders_failed,
                    "orders_retried": orders_retried,
                    "consecutive_failures": consecutive_failures,
                },
            )

    def notify_rebalance_failed(
        self,
        failure_phase: str,
        failure_reason: str,
        consecutive_failures: int,
    ) -> Alert:
        """Send warning when a rebalance attempt fails."""
        return self.send_alert(
            level=AlertLevel.WARNING.value,
            alert_type=AlertType.REBALANCE_FAILED.value,
            title=f"Rebalance failed at {failure_phase}",
            message=(
                f"Monthly rebalance failed during {failure_phase}: {failure_reason}. "
                f"Consecutive failures: {consecutive_failures}. "
                f"Will auto-retry on next trading day."
            ),
            details={
                "failure_phase": failure_phase,
                "failure_reason": failure_reason,
                "consecutive_failures": consecutive_failures,
            },
        )

    def read_alerts(
        self,
        level: Optional[str] = None,
        alert_type: Optional[str] = None,
        acknowledged: Optional[bool] = None,
        limit: int = 100,
    ) -> List[Alert]:
        """Read alerts from today's file with optional filters.

        Args:
            level: Filter by severity level.
            alert_type: Filter by alert type.
            acknowledged: Filter by acknowledged status.
            limit: Max alerts to return.

        Returns:
            List of matching Alert objects, newest first.
        """
        if not os.path.exists(self._alert_file):
            return []

        alerts: List[Alert] = []
        try:
            with open(self._alert_file) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    if level and data.get("level") != level:
                        continue
                    if alert_type and data.get("alert_type") != alert_type:
                        continue
                    if acknowledged is not None and data.get("acknowledged") != acknowledged:
                        continue
                    alerts.append(Alert.from_dict(data))
        except (OSError, json.JSONDecodeError) as e:
            logger.error("Failed to read alerts: %s", e)

        # Return newest first
        alerts.reverse()
        return alerts[:limit]

    def read_all_alerts(
        self,
        days: int = 7,
        level: Optional[str] = None,
        acknowledged: Optional[bool] = None,
        limit: int = 100,
    ) -> List[Alert]:
        """Read alerts from the last N days.

        Args:
            days: Number of days to look back.
            level: Filter by severity level.
            acknowledged: Filter by acknowledged status.
            limit: Max alerts to return.

        Returns:
            List of Alert objects, newest first.
        """
        from datetime import timedelta

        all_alerts: List[Alert] = []
        today = datetime.now().date()

        for i in range(days):
            day = today - timedelta(days=i)
            day_str = day.strftime("%Y-%m-%d")
            file_path = os.path.join(self.alerts_dir, f"alerts_{day_str}.jsonl")
            if not os.path.exists(file_path):
                continue

            try:
                with open(file_path) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        data = json.loads(line)
                        if level and data.get("level") != level:
                            continue
                        if acknowledged is not None and data.get("acknowledged") != acknowledged:
                            continue
                        all_alerts.append(Alert.from_dict(data))
            except (OSError, json.JSONDecodeError) as e:
                logger.error("Failed to read alerts from %s: %s", file_path, e)

        # Newest first (reverse since we process newest day first, but lines within are oldest first)
        all_alerts.reverse()
        return all_alerts[:limit]

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Mark an alert as acknowledged.

        Rewrites today's alert file with the alert's acknowledged flag updated.

        Returns:
            True if alert was found and updated.
        """
        if not os.path.exists(self._alert_file):
            return False

        try:
            lines = []
            found = False
            with open(self._alert_file) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("alert_id") == alert_id:
                        data["acknowledged"] = True
                        found = True
                    lines.append(json.dumps(data))

            if found:
                with open(self._alert_file, "w") as f:
                    for line in lines:
                        f.write(line + "\n")

            return found
        except (OSError, json.JSONDecodeError) as e:
            logger.error("Failed to acknowledge alert: %s", e)
            return False

    def get_active_counts(self) -> Dict[str, int]:
        """Get counts of unacknowledged alerts by level.

        Returns:
            Dict mapping level to count of active (unacknowledged) alerts.
        """
        alerts = self.read_alerts(acknowledged=False, limit=1000)
        counts: Dict[str, int] = {}
        for a in alerts:
            counts[a.level] = counts.get(a.level, 0) + 1
        return counts
