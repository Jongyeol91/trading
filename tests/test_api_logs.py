"""Tests for the GET /api/logs endpoint with filtering and pagination."""

import os
import tempfile
import time

import pytest
from fastapi.testclient import TestClient

from src.logging.structured_logger import StructuredLogger


@pytest.fixture
def tmp_db(tmp_path):
    """Create a temporary database path."""
    return str(tmp_path / "test_execution.db")


@pytest.fixture
def seeded_logger(tmp_db):
    """Create a StructuredLogger with sample data."""
    logger = StructuredLogger(db_path=tmp_db, session_id="seed-session")
    # Insert a variety of log entries
    logger.log_trade("Bought 5 shares of AAPL", details={"symbol": "AAPL", "shares": 5.0})
    logger.log_trade("Sold 3 shares of MSFT", details={"symbol": "MSFT", "shares": 3.0})
    logger.log_rebalance("Rebalance started", details={"regime": "bullish"})
    logger.log_rebalance("Rebalance complete", details={"filled": 10, "failed": 0})
    logger.log_error("API timeout", details={"phase": "data_fetch"})
    logger.log_regime_change("Regime shifted to bearish", details={"signal": "bearish"})
    logger.log_stop_loss("TSLA triggered stop-loss", details={"symbol": "TSLA", "drop_pct": -12.5})
    logger.log_system("Scheduler started", details={"mode": "paper"})
    logger.log_retry("Retry attempt #1", details={"attempt": 1})
    logger.log(
        level="critical",
        category="error",
        message="Critical failure in order execution",
        details={"error": "connection_reset"},
    )
    return logger


@pytest.fixture
def client(tmp_db, seeded_logger, monkeypatch):
    """Create a test client with the app configured to use the temp DB."""
    monkeypatch.setattr("src.api.app._LOG_DB_PATH", tmp_db)
    from src.api.app import app
    return TestClient(app)


class TestGetLogsEndpoint:
    """Tests for GET /api/logs."""

    def test_get_all_logs(self, client):
        """Should return all logs when no filters are applied."""
        resp = client.get("/api/logs")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 10
        assert len(data["entries"]) == 10
        assert data["offset"] == 0
        assert data["limit"] == 100
        assert data["has_more"] is False
        # Entries should be newest first
        timestamps = [e["timestamp"] for e in data["entries"]]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_filter_by_level(self, client):
        """Should filter logs by severity level."""
        resp = client.get("/api/logs", params={"level": "error"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] >= 1
        for entry in data["entries"]:
            assert entry["level"] == "error"

    def test_filter_by_level_warning(self, client):
        """Should filter logs by warning level."""
        resp = client.get("/api/logs", params={"level": "warning"})
        assert resp.status_code == 200
        data = resp.json()
        for entry in data["entries"]:
            assert entry["level"] == "warning"

    def test_filter_by_level_critical(self, client):
        """Should filter logs by critical level."""
        resp = client.get("/api/logs", params={"level": "critical"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] >= 1
        for entry in data["entries"]:
            assert entry["level"] == "critical"

    def test_filter_by_category_trade(self, client):
        """Should filter logs by trade category."""
        resp = client.get("/api/logs", params={"category": "trade"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        for entry in data["entries"]:
            assert entry["category"] == "trade"

    def test_filter_by_category_rebalance(self, client):
        """Should filter logs by rebalance category."""
        resp = client.get("/api/logs", params={"category": "rebalance"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        for entry in data["entries"]:
            assert entry["category"] == "rebalance"

    def test_filter_by_category_stop_loss(self, client):
        """Should filter logs by stop_loss category."""
        resp = client.get("/api/logs", params={"category": "stop_loss"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["entries"][0]["category"] == "stop_loss"

    def test_combined_level_and_category_filter(self, client):
        """Should support filtering by both level and category."""
        resp = client.get("/api/logs", params={"level": "info", "category": "trade"})
        assert resp.status_code == 200
        data = resp.json()
        for entry in data["entries"]:
            assert entry["level"] == "info"
            assert entry["category"] == "trade"

    def test_date_range_filter(self, client):
        """Should filter logs by date range."""
        from datetime import datetime
        today = datetime.now().strftime("%Y-%m-%d")
        resp = client.get("/api/logs", params={"date_from": today, "date_to": today})
        assert resp.status_code == 200
        data = resp.json()
        # All seeded entries were created today
        assert data["total"] == 10

    def test_date_range_past_returns_empty(self, client):
        """Should return empty when date range is in the past."""
        resp = client.get("/api/logs", params={"date_from": "2020-01-01", "date_to": "2020-01-31"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert len(data["entries"]) == 0

    def test_date_from_with_datetime_format(self, client):
        """Should accept full ISO datetime in date_from."""
        resp = client.get("/api/logs", params={"date_from": "2020-01-01T00:00:00"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 10  # All entries are after 2020

    def test_pagination_limit(self, client):
        """Should respect the limit parameter."""
        resp = client.get("/api/logs", params={"limit": 3})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["entries"]) == 3
        assert data["total"] == 10
        assert data["limit"] == 3
        assert data["has_more"] is True

    def test_pagination_offset(self, client):
        """Should respect the offset parameter."""
        # Get first page
        resp1 = client.get("/api/logs", params={"limit": 5, "offset": 0})
        data1 = resp1.json()
        # Get second page
        resp2 = client.get("/api/logs", params={"limit": 5, "offset": 5})
        data2 = resp2.json()

        assert len(data1["entries"]) == 5
        assert len(data2["entries"]) == 5
        assert data2["has_more"] is False

        # Pages should not overlap
        ids1 = {e["id"] for e in data1["entries"]}
        ids2 = {e["id"] for e in data2["entries"]}
        assert ids1.isdisjoint(ids2)

    def test_pagination_beyond_results(self, client):
        """Should return empty when offset exceeds total."""
        resp = client.get("/api/logs", params={"offset": 100})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["entries"]) == 0
        assert data["has_more"] is False

    def test_response_includes_summary(self, client):
        """Should include summary statistics in response."""
        resp = client.get("/api/logs")
        assert resp.status_code == 200
        data = resp.json()
        summary = data["summary"]
        assert summary["total_entries"] == 10
        assert "category_counts" in summary
        assert "level_counts" in summary
        # Should have trade category count
        assert summary["category_counts"].get("trade", 0) == 2

    def test_entry_structure(self, client):
        """Should return properly structured entries."""
        resp = client.get("/api/logs", params={"limit": 1})
        assert resp.status_code == 200
        data = resp.json()
        entry = data["entries"][0]
        assert "id" in entry
        assert "timestamp" in entry
        assert "level" in entry
        assert "category" in entry
        assert "message" in entry
        assert "details" in entry
        assert "session_id" in entry

    def test_session_id_filter(self, client):
        """Should filter by session_id."""
        resp = client.get("/api/logs", params={"session_id": "seed-session"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 10
        for entry in data["entries"]:
            assert entry["session_id"] == "seed-session"

    def test_session_id_filter_no_match(self, client):
        """Should return empty for non-existent session."""
        resp = client.get("/api/logs", params={"session_id": "nonexistent"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0

    def test_limit_validation_min(self, client):
        """Should reject limit < 1."""
        resp = client.get("/api/logs", params={"limit": 0})
        assert resp.status_code == 422

    def test_limit_validation_max(self, client):
        """Should reject limit > 1000."""
        resp = client.get("/api/logs", params={"limit": 1001})
        assert resp.status_code == 422

    def test_offset_validation(self, client):
        """Should reject negative offset."""
        resp = client.get("/api/logs", params={"offset": -1})
        assert resp.status_code == 422

    def test_empty_db(self, tmp_path, monkeypatch):
        """Should handle empty database gracefully."""
        empty_db = str(tmp_path / "empty.db")
        StructuredLogger(db_path=empty_db, session_id="empty")
        monkeypatch.setattr("src.api.app._LOG_DB_PATH", empty_db)
        from src.api.app import app
        client = TestClient(app)
        resp = client.get("/api/logs")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert len(data["entries"]) == 0
        assert data["has_more"] is False
