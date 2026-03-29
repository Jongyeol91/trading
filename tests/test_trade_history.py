"""Tests for the trade history data access layer."""

import json
import os
import tempfile
from datetime import datetime

import pytest

from src.api.trade_history import (
    _list_log_files,
    _parse_trade_from_log_entry,
    get_recent_trades,
    get_trade_history,
)
from src.api.schemas import TradeRecord, TradeHistoryResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_order_entry(
    symbol="AAPL",
    side="buy",
    shares=10.5,
    dollars=1575.0,
    status="filled",
    fill_price=150.0,
    reason="rebalance",
    error_message=None,
    order_id="abc-123",
    session_id="sess-001",
    timestamp=None,
    event_type="order_executed",
):
    """Create a log entry dict that represents an executed order."""
    details = {
        "symbol": symbol,
        "side": side,
        "shares": shares,
        "dollars": dollars,
        "status": status,
    }
    if fill_price is not None:
        details["fill_price"] = fill_price
    if reason:
        details["reason"] = reason
    if error_message:
        details["error_message"] = error_message
    if order_id:
        details["order_id"] = order_id

    return {
        "timestamp": timestamp or datetime.now().isoformat(),
        "event_type": event_type,
        "level": "error" if status == "failed" else "info",
        "message": f"Order {status}: {side} {shares} shares of {symbol}",
        "session_id": session_id,
        "details": details,
    }


def _make_rebalance_entry(action="rebalance", session_id="sess-001", timestamp=None):
    """Create a non-order log entry (rebalance_start, etc.)."""
    return {
        "timestamp": timestamp or datetime.now().isoformat(),
        "event_type": "rebalance_start",
        "level": "info",
        "message": f"Rebalance started | regime=bullish capital=3700",
        "session_id": session_id,
        "details": {"regime": "bullish", "capital": 3700},
    }


def _write_log_file(log_dir, date_str, entries):
    """Write a JSONL log file for the given date."""
    filepath = os.path.join(log_dir, f"execution_{date_str}.jsonl")
    with open(filepath, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")
    return filepath


@pytest.fixture
def log_dir():
    """Create a temporary log directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def populated_log_dir(log_dir):
    """Create a log directory with sample data across multiple dates."""
    # Day 1: 2025-01-15 — 3 trades
    _write_log_file(log_dir, "2025-01-15", [
        _make_rebalance_entry(timestamp="2025-01-15T10:00:00"),
        _make_order_entry(
            symbol="AAPL", side="buy", shares=5.0, dollars=750.0,
            status="filled", fill_price=150.0, timestamp="2025-01-15T10:01:00",
        ),
        _make_order_entry(
            symbol="MSFT", side="buy", shares=3.0, dollars=900.0,
            status="filled", fill_price=300.0, timestamp="2025-01-15T10:02:00",
        ),
        _make_order_entry(
            symbol="GOOG", side="sell", shares=2.0, dollars=280.0,
            status="filled", fill_price=140.0, reason="stop_loss",
            timestamp="2025-01-15T10:03:00",
        ),
    ])

    # Day 2: 2025-01-20 — 2 trades (1 failed)
    _write_log_file(log_dir, "2025-01-20", [
        _make_order_entry(
            symbol="NVDA", side="buy", shares=1.5, dollars=600.0,
            status="filled", fill_price=400.0, timestamp="2025-01-20T10:01:00",
        ),
        _make_order_entry(
            symbol="TSLA", side="buy", shares=2.0, dollars=500.0,
            status="failed", fill_price=None, error_message="Market closed",
            timestamp="2025-01-20T10:02:00",
        ),
    ])

    # Day 3: 2025-02-03 — 1 trade
    _write_log_file(log_dir, "2025-02-03", [
        _make_order_entry(
            symbol="AMZN", side="sell", shares=4.0, dollars=700.0,
            status="filled", fill_price=175.0, reason="rebalance",
            timestamp="2025-02-03T10:01:00",
        ),
    ])

    return log_dir


# ---------------------------------------------------------------------------
# _list_log_files tests
# ---------------------------------------------------------------------------


class TestListLogFiles:
    def test_empty_directory(self, log_dir):
        assert _list_log_files(log_dir) == []

    def test_nonexistent_directory(self):
        assert _list_log_files("/nonexistent/path") == []

    def test_returns_jsonl_files_sorted_newest_first(self, populated_log_dir):
        files = _list_log_files(populated_log_dir)
        assert len(files) == 3
        assert "2025-02-03" in files[0]
        assert "2025-01-20" in files[1]
        assert "2025-01-15" in files[2]

    def test_date_from_filter(self, populated_log_dir):
        files = _list_log_files(populated_log_dir, date_from="2025-01-20")
        assert len(files) == 2
        assert all("2025-01-15" not in f for f in files)

    def test_date_to_filter(self, populated_log_dir):
        files = _list_log_files(populated_log_dir, date_to="2025-01-20")
        assert len(files) == 2
        assert all("2025-02-03" not in f for f in files)

    def test_date_range_filter(self, populated_log_dir):
        files = _list_log_files(
            populated_log_dir, date_from="2025-01-20", date_to="2025-01-20"
        )
        assert len(files) == 1
        assert "2025-01-20" in files[0]

    def test_ignores_non_execution_files(self, log_dir):
        # Write a non-matching file
        with open(os.path.join(log_dir, "other.jsonl"), "w") as f:
            f.write("{}\n")
        with open(os.path.join(log_dir, "execution_bad-date.jsonl"), "w") as f:
            f.write("{}\n")
        _write_log_file(log_dir, "2025-01-10", [_make_order_entry()])
        files = _list_log_files(log_dir)
        assert len(files) == 1


# ---------------------------------------------------------------------------
# _parse_trade_from_log_entry tests
# ---------------------------------------------------------------------------


class TestParseTradeFromLogEntry:
    def test_parses_valid_order_entry(self):
        entry = _make_order_entry(
            symbol="AAPL", side="buy", shares=5.0, dollars=750.0,
            status="filled", fill_price=150.0, reason="rebalance",
            order_id="ord-1", session_id="s1",
            timestamp="2025-01-15T10:00:00",
        )
        trade = _parse_trade_from_log_entry(entry)
        assert trade is not None
        assert trade.symbol == "AAPL"
        assert trade.side == "buy"
        assert trade.shares == 5.0
        assert trade.dollars == 750.0
        assert trade.status == "filled"
        assert trade.fill_price == 150.0
        assert trade.reason == "rebalance"
        assert trade.alpaca_order_id == "ord-1"
        assert trade.session_id == "s1"
        assert trade.timestamp == "2025-01-15T10:00:00"
        assert trade.event_type == "order_executed"

    def test_parses_stop_loss_event(self):
        entry = _make_order_entry(event_type="stop_loss", reason="stop_loss")
        trade = _parse_trade_from_log_entry(entry)
        assert trade is not None
        assert trade.event_type == "stop_loss"

    def test_returns_none_for_non_order_events(self):
        entry = _make_rebalance_entry()
        assert _parse_trade_from_log_entry(entry) is None

    def test_returns_none_for_missing_symbol(self):
        entry = _make_order_entry()
        entry["details"]["symbol"] = ""
        assert _parse_trade_from_log_entry(entry) is None

    def test_returns_none_for_missing_side(self):
        entry = _make_order_entry()
        entry["details"]["side"] = ""
        assert _parse_trade_from_log_entry(entry) is None

    def test_handles_failed_order_with_error(self):
        entry = _make_order_entry(
            status="failed", fill_price=None,
            error_message="Insufficient funds",
        )
        trade = _parse_trade_from_log_entry(entry)
        assert trade is not None
        assert trade.status == "failed"
        assert trade.fill_price == 0.0
        assert trade.error_message == "Insufficient funds"

    def test_handles_missing_optional_fields(self):
        entry = {
            "timestamp": "2025-01-15T10:00:00",
            "event_type": "order_executed",
            "level": "info",
            "message": "Order filled",
            "session_id": "",
            "details": {"symbol": "AAPL", "side": "buy"},
        }
        trade = _parse_trade_from_log_entry(entry)
        assert trade is not None
        assert trade.shares == 0.0
        assert trade.dollars == 0.0
        assert trade.fill_price == 0.0
        assert trade.reason == ""
        assert trade.alpaca_order_id is None


# ---------------------------------------------------------------------------
# get_trade_history tests
# ---------------------------------------------------------------------------


class TestGetTradeHistory:
    def test_returns_empty_for_no_logs(self, log_dir):
        result = get_trade_history(log_dir=log_dir)
        assert isinstance(result, TradeHistoryResponse)
        assert result.trades == []
        assert result.total == 0
        assert result.has_more is False

    def test_returns_all_trades_across_dates(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, limit=100)
        assert result.total == 6  # 3 + 2 + 1
        assert len(result.trades) == 6

    def test_trades_sorted_newest_first(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, limit=100)
        timestamps = [t.timestamp for t in result.trades]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_filter_by_symbol(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, symbol="AAPL", limit=100)
        assert result.total == 1
        assert result.trades[0].symbol == "AAPL"

    def test_filter_by_symbol_case_insensitive(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, symbol="aapl", limit=100)
        assert result.total == 1

    def test_filter_by_side(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, side="sell", limit=100)
        assert result.total == 2  # GOOG sell + AMZN sell
        assert all(t.side == "sell" for t in result.trades)

    def test_filter_by_status(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, status="failed", limit=100)
        assert result.total == 1
        assert result.trades[0].symbol == "TSLA"

    def test_filter_by_date_range(self, populated_log_dir):
        result = get_trade_history(
            log_dir=populated_log_dir,
            date_from="2025-01-20",
            date_to="2025-01-20",
            limit=100,
        )
        assert result.total == 2
        symbols = {t.symbol for t in result.trades}
        assert symbols == {"NVDA", "TSLA"}

    def test_combined_filters(self, populated_log_dir):
        result = get_trade_history(
            log_dir=populated_log_dir,
            side="buy",
            status="filled",
            limit=100,
        )
        assert result.total == 3  # AAPL, MSFT, NVDA
        assert all(t.side == "buy" and t.status == "filled" for t in result.trades)

    def test_pagination_limit(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, limit=2)
        assert len(result.trades) == 2
        assert result.total == 6
        assert result.has_more is True
        assert result.offset == 0
        assert result.limit == 2

    def test_pagination_offset(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, limit=2, offset=4)
        assert len(result.trades) == 2
        assert result.total == 6
        assert result.has_more is False
        assert result.offset == 4

    def test_pagination_offset_beyond_total(self, populated_log_dir):
        result = get_trade_history(log_dir=populated_log_dir, limit=10, offset=100)
        assert len(result.trades) == 0
        assert result.total == 6
        assert result.has_more is False

    def test_skips_non_order_log_entries(self, log_dir):
        """Rebalance start/complete entries should not appear as trades."""
        _write_log_file(log_dir, "2025-01-15", [
            _make_rebalance_entry(),
            _make_order_entry(symbol="AAPL"),
            _make_rebalance_entry(),
        ])
        result = get_trade_history(log_dir=log_dir, limit=100)
        assert result.total == 1
        assert result.trades[0].symbol == "AAPL"

    def test_handles_malformed_json_lines(self, log_dir):
        """Malformed lines should be skipped without crashing."""
        filepath = os.path.join(log_dir, "execution_2025-01-15.jsonl")
        with open(filepath, "w") as f:
            f.write("not valid json\n")
            f.write(json.dumps(_make_order_entry(symbol="GOOD")) + "\n")
            f.write("{bad json too\n")
        result = get_trade_history(log_dir=log_dir, limit=100)
        assert result.total == 1
        assert result.trades[0].symbol == "GOOD"

    def test_nonexistent_log_dir(self):
        result = get_trade_history(log_dir="/nonexistent/dir")
        assert result.total == 0
        assert result.trades == []

    def test_trade_record_fields(self, populated_log_dir):
        """Verify all expected fields are populated on a TradeRecord."""
        result = get_trade_history(
            log_dir=populated_log_dir, symbol="AAPL", limit=1
        )
        trade = result.trades[0]
        assert isinstance(trade, TradeRecord)
        assert trade.timestamp != ""
        assert trade.symbol == "AAPL"
        assert trade.side == "buy"
        assert trade.shares == 5.0
        assert trade.dollars == 750.0
        assert trade.status == "filled"
        assert trade.fill_price == 150.0
        assert trade.event_type == "order_executed"
        assert trade.session_id != ""


# ---------------------------------------------------------------------------
# get_recent_trades tests
# ---------------------------------------------------------------------------


class TestGetRecentTrades:
    def test_returns_list_of_trade_records(self, populated_log_dir):
        trades = get_recent_trades(log_dir=populated_log_dir, days=365, limit=10)
        assert isinstance(trades, list)
        assert all(isinstance(t, TradeRecord) for t in trades)

    def test_respects_limit(self, populated_log_dir):
        trades = get_recent_trades(log_dir=populated_log_dir, days=365 * 5, limit=2)
        assert len(trades) == 2

    def test_empty_for_no_logs(self, log_dir):
        trades = get_recent_trades(log_dir=log_dir)
        assert trades == []
