"""SQLite-backed structured logging for the momentum trading system.

Provides a persistent, queryable log store for execution events including
trades, rebalancing, errors, regime changes, stop-loss triggers, and
general system events. Each log entry has:

- timestamp: ISO 8601 datetime string
- level: info | warning | error | critical
- category: trade | rebalance | error | regime_change | stop_loss | retry | system
- message: human-readable description
- details: optional JSON-serialized structured data
- session_id: groups entries from a single execution run

Usage:
    logger = StructuredLogger("data/logs/execution.db")
    logger.log_trade("Bought 5.2 shares of AAPL", details={"symbol": "AAPL", ...})
    logger.log_regime_change("Regime shifted to bearish", details={"signal": "bearish"})

    # Query recent entries
    entries = logger.query(category="trade", limit=50)
"""

import json
import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional


class LogLevel(str, Enum):
    """Severity levels for log entries."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class LogCategory(str, Enum):
    """Domain categories for log entries."""
    TRADE = "trade"
    REBALANCE = "rebalance"
    ERROR = "error"
    REGIME_CHANGE = "regime_change"
    STOP_LOSS = "stop_loss"
    RETRY = "retry"
    SYSTEM = "system"


@dataclass
class StructuredLogEntry:
    """A single structured log entry."""
    id: int = 0
    timestamp: str = ""
    level: str = "info"
    category: str = "system"
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    session_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "level": self.level,
            "category": self.category,
            "message": self.message,
            "details": self.details,
            "session_id": self.session_id,
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "StructuredLogEntry":
        """Create a StructuredLogEntry from a sqlite3 Row."""
        details_raw = row["details"]
        if details_raw:
            try:
                details = json.loads(details_raw)
            except (json.JSONDecodeError, TypeError):
                details = {}
        else:
            details = {}

        return cls(
            id=row["id"],
            timestamp=row["timestamp"],
            level=row["level"],
            category=row["category"],
            message=row["message"],
            details=details,
            session_id=row["session_id"],
        )


# SQL for creating the execution_logs table
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS execution_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'info',
    category TEXT NOT NULL DEFAULT 'system',
    message TEXT NOT NULL DEFAULT '',
    details TEXT DEFAULT '{}',
    session_id TEXT DEFAULT ''
)
"""

_CREATE_INDEX_TIMESTAMP = """
CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON execution_logs (timestamp)
"""

_CREATE_INDEX_CATEGORY = """
CREATE INDEX IF NOT EXISTS idx_logs_category ON execution_logs (category)
"""

_CREATE_INDEX_LEVEL = """
CREATE INDEX IF NOT EXISTS idx_logs_level ON execution_logs (level)
"""

_CREATE_INDEX_SESSION = """
CREATE INDEX IF NOT EXISTS idx_logs_session_id ON execution_logs (session_id)
"""


class StructuredLogger:
    """SQLite-backed structured logger for the momentum trading system.

    Thread-safe via a threading lock around all database operations.
    The database file and parent directories are created automatically.

    Args:
        db_path: Path to the SQLite database file.
        session_id: Optional session identifier; auto-generated if omitted.
    """

    def __init__(self, db_path: str = "data/logs/execution.db", session_id: Optional[str] = None):
        self.db_path = db_path
        self.session_id = session_id or str(uuid.uuid4())[:12]
        self._lock = threading.Lock()
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Create a new connection (SQLite connections are not thread-safe)."""
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        """Initialize the database schema."""
        with self._lock:
            conn = self._get_connection()
            try:
                conn.execute(_CREATE_TABLE_SQL)
                conn.execute(_CREATE_INDEX_TIMESTAMP)
                conn.execute(_CREATE_INDEX_CATEGORY)
                conn.execute(_CREATE_INDEX_LEVEL)
                conn.execute(_CREATE_INDEX_SESSION)
                conn.commit()
            finally:
                conn.close()

    def _insert(self, level: str, category: str, message: str, details: Optional[Dict[str, Any]] = None):
        """Insert a log entry into the database."""
        timestamp = datetime.now().isoformat()
        details_json = json.dumps(details or {})
        with self._lock:
            conn = self._get_connection()
            try:
                conn.execute(
                    "INSERT INTO execution_logs (timestamp, level, category, message, details, session_id) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (timestamp, level, category, message, details_json, self.session_id),
                )
                conn.commit()
            finally:
                conn.close()

    # ----- Convenience logging methods by category -----

    def log(
        self,
        level: str,
        category: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ):
        """Write a log entry with explicit level and category.

        Args:
            level: Severity level (info, warning, error, critical).
            category: Domain category (trade, rebalance, error, etc.).
            message: Human-readable description.
            details: Optional structured data dict.
        """
        self._insert(level, category, message, details)

    def log_trade(self, message: str, details: Optional[Dict[str, Any]] = None, level: str = LogLevel.INFO.value):
        """Log a trade execution event."""
        self._insert(level, LogCategory.TRADE.value, message, details)

    def log_rebalance(self, message: str, details: Optional[Dict[str, Any]] = None, level: str = LogLevel.INFO.value):
        """Log a rebalancing event (start, complete, skip)."""
        self._insert(level, LogCategory.REBALANCE.value, message, details)

    def log_error(self, message: str, details: Optional[Dict[str, Any]] = None):
        """Log an error event."""
        self._insert(LogLevel.ERROR.value, LogCategory.ERROR.value, message, details)

    def log_regime_change(self, message: str, details: Optional[Dict[str, Any]] = None):
        """Log a market regime change or check."""
        self._insert(LogLevel.INFO.value, LogCategory.REGIME_CHANGE.value, message, details)

    def log_stop_loss(
        self, message: str, details: Optional[Dict[str, Any]] = None, level: str = LogLevel.WARNING.value
    ):
        """Log a stop-loss trigger or check."""
        self._insert(level, LogCategory.STOP_LOSS.value, message, details)

    def log_retry(self, message: str, details: Optional[Dict[str, Any]] = None, level: str = LogLevel.INFO.value):
        """Log a retry event."""
        self._insert(level, LogCategory.RETRY.value, message, details)

    def log_system(self, message: str, details: Optional[Dict[str, Any]] = None, level: str = LogLevel.INFO.value):
        """Log a general system event (startup, shutdown, config change)."""
        self._insert(level, LogCategory.SYSTEM.value, message, details)

    # ----- Query methods -----

    def query(
        self,
        category: Optional[str] = None,
        level: Optional[str] = None,
        session_id: Optional[str] = None,
        since: Optional[str] = None,
        until: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[StructuredLogEntry]:
        """Query log entries with optional filters.

        Args:
            category: Filter by category (trade, rebalance, etc.).
            level: Filter by level (info, warning, error, critical).
            session_id: Filter by execution session.
            since: Return entries from this ISO timestamp (inclusive).
            until: Return entries up to this ISO timestamp (inclusive).
            limit: Maximum entries to return.
            offset: Number of entries to skip (for pagination).

        Returns:
            List of StructuredLogEntry objects, newest first.
        """
        conditions = []
        params: list = []

        if category:
            conditions.append("category = ?")
            params.append(category)
        if level:
            conditions.append("level = ?")
            params.append(level)
        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        if since:
            conditions.append("timestamp >= ?")
            params.append(since)
        if until:
            conditions.append("timestamp <= ?")
            params.append(until)

        where_clause = " AND ".join(conditions) if conditions else "1=1"
        sql = (
            f"SELECT * FROM execution_logs WHERE {where_clause} "
            f"ORDER BY timestamp DESC, id DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])

        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(sql, params).fetchall()
                return [StructuredLogEntry.from_row(row) for row in rows]
            finally:
                conn.close()

    def count(
        self,
        category: Optional[str] = None,
        level: Optional[str] = None,
        since: Optional[str] = None,
        until: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> int:
        """Count log entries matching the given filters.

        Args:
            category: Filter by category.
            level: Filter by level.
            since: Count entries from this timestamp.
            until: Count entries up to this timestamp.
            session_id: Filter by execution session.

        Returns:
            Number of matching entries.
        """
        conditions = []
        params: list = []

        if category:
            conditions.append("category = ?")
            params.append(category)
        if level:
            conditions.append("level = ?")
            params.append(level)
        if since:
            conditions.append("timestamp >= ?")
            params.append(since)
        if until:
            conditions.append("timestamp <= ?")
            params.append(until)
        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)

        where_clause = " AND ".join(conditions) if conditions else "1=1"
        sql = f"SELECT COUNT(*) FROM execution_logs WHERE {where_clause}"

        with self._lock:
            conn = self._get_connection()
            try:
                row = conn.execute(sql, params).fetchone()
                return row[0] if row else 0
            finally:
                conn.close()

    def get_summary(self, since: Optional[str] = None) -> Dict[str, Any]:
        """Get summary statistics of log entries.

        Args:
            since: Optional ISO timestamp to limit scope.

        Returns:
            Dict with total_entries, category_counts, level_counts.
        """
        where_clause = "1=1"
        params: list = []
        if since:
            where_clause = "timestamp >= ?"
            params = [since]

        with self._lock:
            conn = self._get_connection()
            try:
                # Total count
                total = conn.execute(
                    f"SELECT COUNT(*) FROM execution_logs WHERE {where_clause}", params
                ).fetchone()[0]

                # Count by category
                cat_rows = conn.execute(
                    f"SELECT category, COUNT(*) as cnt FROM execution_logs WHERE {where_clause} GROUP BY category",
                    params,
                ).fetchall()
                category_counts = {row["category"]: row["cnt"] for row in cat_rows}

                # Count by level
                lvl_rows = conn.execute(
                    f"SELECT level, COUNT(*) as cnt FROM execution_logs WHERE {where_clause} GROUP BY level",
                    params,
                ).fetchall()
                level_counts = {row["level"]: row["cnt"] for row in lvl_rows}

                # Latest entry
                latest_row = conn.execute(
                    f"SELECT * FROM execution_logs WHERE {where_clause} ORDER BY timestamp DESC, id DESC LIMIT 1",
                    params,
                ).fetchone()
                latest_entry = StructuredLogEntry.from_row(latest_row).to_dict() if latest_row else None

                # Latest error
                error_params = params.copy()
                error_where = f"{where_clause} AND level IN ('error', 'critical')"
                latest_error_row = conn.execute(
                    f"SELECT * FROM execution_logs WHERE {error_where} ORDER BY timestamp DESC, id DESC LIMIT 1",
                    error_params,
                ).fetchone()
                latest_error = StructuredLogEntry.from_row(latest_error_row).to_dict() if latest_error_row else None

                return {
                    "total_entries": total,
                    "category_counts": category_counts,
                    "level_counts": level_counts,
                    "latest_entry": latest_entry,
                    "latest_error": latest_error,
                }
            finally:
                conn.close()

    def purge_old_entries(self, days: int = 90) -> int:
        """Delete log entries older than the specified number of days.

        Args:
            days: Entries older than this many days will be deleted.

        Returns:
            Number of entries deleted.
        """
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with self._lock:
            conn = self._get_connection()
            try:
                cursor = conn.execute(
                    "DELETE FROM execution_logs WHERE timestamp < ?", (cutoff,)
                )
                conn.commit()
                return cursor.rowcount
            finally:
                conn.close()
