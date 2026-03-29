"""Tests for the SQLite-backed structured logging system."""

import json
import os
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta

import pytest

from src.logging.structured_logger import (
    LogCategory,
    LogLevel,
    StructuredLogEntry,
    StructuredLogger,
)


@pytest.fixture
def tmp_db(tmp_path):
    """Create a temporary database path."""
    return str(tmp_path / "test_logs.db")


@pytest.fixture
def logger(tmp_db):
    """Create a StructuredLogger with a temp database."""
    return StructuredLogger(db_path=tmp_db, session_id="test-session")


class TestStructuredLogEntry:
    """Tests for the StructuredLogEntry dataclass."""

    def test_to_dict(self):
        entry = StructuredLogEntry(
            id=1,
            timestamp="2026-03-30T12:00:00",
            level="info",
            category="trade",
            message="Bought AAPL",
            details={"symbol": "AAPL", "shares": 5.0},
            session_id="abc123",
        )
        d = entry.to_dict()
        assert d["id"] == 1
        assert d["timestamp"] == "2026-03-30T12:00:00"
        assert d["level"] == "info"
        assert d["category"] == "trade"
        assert d["message"] == "Bought AAPL"
        assert d["details"]["symbol"] == "AAPL"
        assert d["session_id"] == "abc123"

    def test_defaults(self):
        entry = StructuredLogEntry()
        assert entry.id == 0
        assert entry.level == "info"
        assert entry.category == "system"
        assert entry.message == ""
        assert entry.details == {}


class TestLogEnums:
    """Tests for LogLevel and LogCategory enums."""

    def test_log_levels(self):
        assert LogLevel.INFO.value == "info"
        assert LogLevel.WARNING.value == "warning"
        assert LogLevel.ERROR.value == "error"
        assert LogLevel.CRITICAL.value == "critical"

    def test_log_categories(self):
        assert LogCategory.TRADE.value == "trade"
        assert LogCategory.REBALANCE.value == "rebalance"
        assert LogCategory.ERROR.value == "error"
        assert LogCategory.REGIME_CHANGE.value == "regime_change"
        assert LogCategory.STOP_LOSS.value == "stop_loss"
        assert LogCategory.RETRY.value == "retry"
        assert LogCategory.SYSTEM.value == "system"


class TestStructuredLoggerInit:
    """Tests for logger initialization."""

    def test_creates_db_file(self, tmp_db):
        logger = StructuredLogger(db_path=tmp_db)
        assert os.path.exists(tmp_db)

    def test_creates_parent_directories(self, tmp_path):
        db_path = str(tmp_path / "nested" / "dir" / "logs.db")
        logger = StructuredLogger(db_path=db_path)
        assert os.path.exists(db_path)

    def test_creates_table(self, tmp_db):
        logger = StructuredLogger(db_path=tmp_db)
        conn = sqlite3.connect(tmp_db)
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='execution_logs'"
        )
        assert cursor.fetchone() is not None
        conn.close()

    def test_creates_indexes(self, tmp_db):
        logger = StructuredLogger(db_path=tmp_db)
        conn = sqlite3.connect(tmp_db)
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )
        index_names = {row[0] for row in cursor.fetchall()}
        conn.close()
        assert "idx_logs_timestamp" in index_names
        assert "idx_logs_category" in index_names
        assert "idx_logs_level" in index_names
        assert "idx_logs_session_id" in index_names

    def test_auto_generates_session_id(self, tmp_db):
        logger = StructuredLogger(db_path=tmp_db)
        assert logger.session_id
        assert len(logger.session_id) == 12

    def test_custom_session_id(self, tmp_db):
        logger = StructuredLogger(db_path=tmp_db, session_id="my-session")
        assert logger.session_id == "my-session"

    def test_idempotent_init(self, tmp_db):
        """Initializing twice on same DB should not error."""
        StructuredLogger(db_path=tmp_db)
        StructuredLogger(db_path=tmp_db)


class TestLoggingMethods:
    """Tests for the various logging convenience methods."""

    def test_log_trade(self, logger, tmp_db):
        logger.log_trade("Bought 5 shares of AAPL", details={"symbol": "AAPL", "shares": 5.0})
        entries = logger.query(category="trade")
        assert len(entries) == 1
        assert entries[0].category == "trade"
        assert entries[0].level == "info"
        assert "AAPL" in entries[0].message
        assert entries[0].details["symbol"] == "AAPL"

    def test_log_trade_with_error_level(self, logger):
        logger.log_trade("Order failed for AAPL", level="error")
        entries = logger.query(category="trade")
        assert entries[0].level == "error"

    def test_log_rebalance(self, logger):
        logger.log_rebalance(
            "Rebalance started",
            details={"regime": "bullish", "capital": 3700.0},
        )
        entries = logger.query(category="rebalance")
        assert len(entries) == 1
        assert entries[0].category == "rebalance"
        assert entries[0].details["capital"] == 3700.0

    def test_log_error(self, logger):
        logger.log_error("API connection failed", details={"error_type": "ConnectionError"})
        entries = logger.query(category="error")
        assert len(entries) == 1
        assert entries[0].level == "error"
        assert entries[0].category == "error"

    def test_log_regime_change(self, logger):
        logger.log_regime_change(
            "Market regime shifted to bearish",
            details={"signal": "bearish", "sma_200": 4200.5},
        )
        entries = logger.query(category="regime_change")
        assert len(entries) == 1
        assert entries[0].details["signal"] == "bearish"

    def test_log_stop_loss(self, logger):
        logger.log_stop_loss(
            "Stop-loss triggered for TSLA",
            details={"symbol": "TSLA", "drop_pct": -12.5},
        )
        entries = logger.query(category="stop_loss")
        assert len(entries) == 1
        assert entries[0].level == "warning"

    def test_log_retry(self, logger):
        logger.log_retry("Retrying 3 failed orders", details={"pending_count": 3})
        entries = logger.query(category="retry")
        assert len(entries) == 1
        assert entries[0].details["pending_count"] == 3

    def test_log_system(self, logger):
        logger.log_system("Scheduler started", details={"mode": "paper"})
        entries = logger.query(category="system")
        assert len(entries) == 1

    def test_generic_log_method(self, logger):
        logger.log("warning", "rebalance", "Partial failure", details={"filled": 8, "failed": 2})
        entries = logger.query(category="rebalance")
        assert len(entries) == 1
        assert entries[0].level == "warning"

    def test_log_without_details(self, logger):
        logger.log_system("Simple message")
        entries = logger.query(category="system")
        assert entries[0].details == {}

    def test_session_id_attached(self, logger):
        logger.log_trade("Test trade")
        entries = logger.query()
        assert entries[0].session_id == "test-session"

    def test_timestamp_auto_set(self, logger):
        logger.log_system("Test")
        entries = logger.query()
        ts = entries[0].timestamp
        # Should be a valid ISO timestamp from today
        parsed = datetime.fromisoformat(ts)
        assert parsed.date() == datetime.now().date()


class TestQueryMethods:
    """Tests for querying log entries."""

    def _seed_entries(self, logger):
        """Insert a variety of log entries for testing queries."""
        logger.log_trade("Trade 1", details={"symbol": "AAPL"})
        logger.log_trade("Trade 2", details={"symbol": "MSFT"}, level="error")
        logger.log_rebalance("Rebalance complete")
        logger.log_error("API error")
        logger.log_regime_change("Regime: bullish")
        logger.log_stop_loss("Stop loss TSLA")
        logger.log_system("System start")

    def test_query_all(self, logger):
        self._seed_entries(logger)
        entries = logger.query()
        assert len(entries) == 7

    def test_query_by_category(self, logger):
        self._seed_entries(logger)
        trades = logger.query(category="trade")
        assert len(trades) == 2
        assert all(e.category == "trade" for e in trades)

    def test_query_by_level(self, logger):
        self._seed_entries(logger)
        errors = logger.query(level="error")
        assert len(errors) == 2  # Trade 2 (error) + API error

    def test_query_by_session_id(self, logger):
        self._seed_entries(logger)
        entries = logger.query(session_id="test-session")
        assert len(entries) == 7

        entries = logger.query(session_id="nonexistent")
        assert len(entries) == 0

    def test_query_with_limit(self, logger):
        self._seed_entries(logger)
        entries = logger.query(limit=3)
        assert len(entries) == 3

    def test_query_with_offset(self, logger):
        self._seed_entries(logger)
        all_entries = logger.query()
        offset_entries = logger.query(offset=2)
        assert len(offset_entries) == 5
        assert offset_entries[0].id == all_entries[2].id

    def test_query_newest_first(self, logger):
        self._seed_entries(logger)
        entries = logger.query()
        # Each successive entry should have equal or earlier timestamp
        for i in range(len(entries) - 1):
            assert entries[i].timestamp >= entries[i + 1].timestamp

    def test_query_since(self, logger):
        logger.log_system("Old event")
        # All entries from _seed use current timestamp so 'since' yesterday captures all
        yesterday = (datetime.now() - timedelta(days=1)).isoformat()
        entries = logger.query(since=yesterday)
        assert len(entries) == 1

    def test_query_combined_filters(self, logger):
        self._seed_entries(logger)
        entries = logger.query(category="trade", level="error")
        assert len(entries) == 1
        assert entries[0].message == "Trade 2"


class TestCountMethod:
    """Tests for the count method."""

    def test_count_all(self, logger):
        logger.log_trade("T1")
        logger.log_trade("T2")
        logger.log_error("E1")
        assert logger.count() == 3

    def test_count_by_category(self, logger):
        logger.log_trade("T1")
        logger.log_trade("T2")
        logger.log_error("E1")
        assert logger.count(category="trade") == 2
        assert logger.count(category="error") == 1

    def test_count_by_level(self, logger):
        logger.log_trade("T1")
        logger.log_error("E1")
        assert logger.count(level="info") == 1
        assert logger.count(level="error") == 1

    def test_count_empty(self, logger):
        assert logger.count() == 0


class TestGetSummary:
    """Tests for the get_summary method."""

    def test_summary_empty(self, logger):
        summary = logger.get_summary()
        assert summary["total_entries"] == 0
        assert summary["category_counts"] == {}
        assert summary["level_counts"] == {}
        assert summary["latest_entry"] is None
        assert summary["latest_error"] is None

    def test_summary_with_entries(self, logger):
        logger.log_trade("Trade 1")
        logger.log_trade("Trade 2")
        logger.log_rebalance("Rebalance")
        logger.log_error("Error 1")

        summary = logger.get_summary()
        assert summary["total_entries"] == 4
        assert summary["category_counts"]["trade"] == 2
        assert summary["category_counts"]["rebalance"] == 1
        assert summary["category_counts"]["error"] == 1
        assert summary["level_counts"]["info"] == 3
        assert summary["level_counts"]["error"] == 1
        assert summary["latest_entry"] is not None
        assert summary["latest_error"] is not None
        assert summary["latest_error"]["category"] == "error"


class TestPurgeOldEntries:
    """Tests for the purge_old_entries method."""

    def test_purge_removes_old_entries(self, tmp_db):
        logger = StructuredLogger(db_path=tmp_db, session_id="test")
        # Insert an entry with an old timestamp directly
        conn = sqlite3.connect(tmp_db)
        old_ts = (datetime.now() - timedelta(days=100)).isoformat()
        conn.execute(
            "INSERT INTO execution_logs (timestamp, level, category, message, details, session_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (old_ts, "info", "system", "Old entry", "{}", "test"),
        )
        conn.commit()
        conn.close()

        # Insert a recent entry
        logger.log_system("Recent entry")

        # Purge entries older than 90 days
        deleted = logger.purge_old_entries(days=90)
        assert deleted == 1

        # Recent entry should remain
        entries = logger.query()
        assert len(entries) == 1
        assert entries[0].message == "Recent entry"

    def test_purge_returns_zero_when_nothing_to_delete(self, logger):
        logger.log_system("Recent")
        deleted = logger.purge_old_entries(days=90)
        assert deleted == 0


class TestEdgeCases:
    """Tests for edge cases and robustness."""

    def test_empty_details(self, logger):
        logger.log_system("No details")
        entries = logger.query()
        assert entries[0].details == {}

    def test_complex_details(self, logger):
        details = {
            "symbols": ["AAPL", "MSFT", "GOOGL"],
            "scores": {"AAPL": 0.95, "MSFT": 0.88},
            "nested": {"deep": {"value": 42}},
        }
        logger.log_rebalance("Complex data", details=details)
        entries = logger.query()
        assert entries[0].details["symbols"] == ["AAPL", "MSFT", "GOOGL"]
        assert entries[0].details["nested"]["deep"]["value"] == 42

    def test_special_characters_in_message(self, logger):
        msg = "Error: can't connect — 'host' not found (retry #3)"
        logger.log_error(msg)
        entries = logger.query()
        assert entries[0].message == msg

    def test_unicode_message(self, logger):
        logger.log_system("Status: OK")
        entries = logger.query()
        assert len(entries) == 1

    def test_multiple_sessions(self, tmp_db):
        logger1 = StructuredLogger(db_path=tmp_db, session_id="session-1")
        logger2 = StructuredLogger(db_path=tmp_db, session_id="session-2")

        logger1.log_trade("Trade from session 1")
        logger2.log_trade("Trade from session 2")

        # Both entries are in the DB
        all_entries = logger1.query()
        assert len(all_entries) == 2

        # Can filter by session
        s1 = logger1.query(session_id="session-1")
        assert len(s1) == 1
        assert s1[0].message == "Trade from session 1"

    def test_large_batch_insert(self, logger):
        """Test inserting many entries without issues."""
        for i in range(200):
            logger.log_system(f"Entry {i}")
        assert logger.count() == 200

    def test_from_row_with_invalid_json_details(self, tmp_db):
        """Test that invalid JSON in details column is handled gracefully."""
        logger = StructuredLogger(db_path=tmp_db, session_id="test")
        conn = sqlite3.connect(tmp_db)
        conn.row_factory = sqlite3.Row
        conn.execute(
            "INSERT INTO execution_logs (timestamp, level, category, message, details, session_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(), "info", "system", "Bad details", "not-valid-json", "test"),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM execution_logs ORDER BY id DESC LIMIT 1").fetchone()
        entry = StructuredLogEntry.from_row(row)
        assert entry.details == {}
        conn.close()
