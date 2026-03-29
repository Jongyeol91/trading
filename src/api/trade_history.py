"""Trade history data access layer.

Reads executed trades from the structured JSONL execution logs and returns
them as TradeRecord objects for the dashboard API. Supports filtering by
symbol, side, status, and date range, plus pagination.
"""

import json
import logging
import os
from datetime import datetime, timedelta
from typing import List, Optional

from src.api.schemas import TradeHistoryResponse, TradeRecord

logger = logging.getLogger(__name__)

# Default log directory (overridable via environment variable)
_DEFAULT_LOG_DIR = os.environ.get("EXECUTION_LOG_DIR", "data/logs")


def _list_log_files(log_dir: str, date_from: Optional[str] = None, date_to: Optional[str] = None) -> List[str]:
    """Return sorted list of JSONL log file paths within the date range.

    Log files are named execution_YYYY-MM-DD.jsonl. Files are returned
    in reverse chronological order (newest first).

    Args:
        log_dir: Directory containing execution log files.
        date_from: Optional start date (inclusive) as YYYY-MM-DD.
        date_to: Optional end date (inclusive) as YYYY-MM-DD.

    Returns:
        List of absolute file paths sorted newest-first.
    """
    if not os.path.isdir(log_dir):
        return []

    files = []
    for filename in os.listdir(log_dir):
        if not filename.startswith("execution_") or not filename.endswith(".jsonl"):
            continue

        # Extract date from filename: execution_YYYY-MM-DD.jsonl
        date_part = filename[len("execution_"):-len(".jsonl")]
        try:
            file_date = datetime.strptime(date_part, "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            continue

        # Apply date range filter
        if date_from and file_date < date_from:
            continue
        if date_to and file_date > date_to:
            continue

        files.append((file_date, os.path.join(log_dir, filename)))

    # Sort newest first
    files.sort(key=lambda x: x[0], reverse=True)
    return [f[1] for f in files]


def _parse_trade_from_log_entry(entry: dict) -> Optional[TradeRecord]:
    """Parse a JSONL log entry into a TradeRecord if it represents an executed trade.

    Only entries with event_type 'order_executed' or 'stop_loss' that contain
    order details are converted.

    Args:
        entry: Parsed JSON dict from a log line.

    Returns:
        TradeRecord if the entry is a trade, None otherwise.
    """
    event_type = entry.get("event_type", "")

    # Only process order-related events
    if event_type not in ("order_executed", "stop_loss"):
        return None

    details = entry.get("details", {})

    # Must have at least symbol and side to be a valid trade record
    symbol = details.get("symbol", "")
    side = details.get("side", "")
    if not symbol or not side:
        return None

    return TradeRecord(
        timestamp=entry.get("timestamp", ""),
        symbol=symbol,
        side=side,
        shares=float(details.get("shares", 0)),
        dollars=float(details.get("dollars", 0)),
        status=details.get("status", "unknown"),
        fill_price=float(details.get("fill_price", 0) or 0),
        reason=details.get("reason", ""),
        error_message=details.get("error_message"),
        alpaca_order_id=details.get("order_id"),
        session_id=entry.get("session_id", ""),
        event_type=event_type,
    )


def get_trade_history(
    log_dir: Optional[str] = None,
    symbol: Optional[str] = None,
    side: Optional[str] = None,
    status: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> TradeHistoryResponse:
    """Read and return executed trades from execution logs.

    Scans JSONL execution log files for order_executed events, applies
    optional filters, and returns a paginated TradeHistoryResponse.

    Args:
        log_dir: Directory containing execution log files. Defaults to
            EXECUTION_LOG_DIR env var or 'data/logs'.
        symbol: Filter by stock ticker (case-insensitive).
        side: Filter by trade side ('buy' or 'sell').
        status: Filter by order status ('filled', 'failed', etc.).
        date_from: Start date filter (inclusive, YYYY-MM-DD).
        date_to: End date filter (inclusive, YYYY-MM-DD).
        limit: Maximum number of trades to return (page size).
        offset: Number of trades to skip (for pagination).

    Returns:
        TradeHistoryResponse with matching trades, total count, and pagination info.
    """
    if log_dir is None:
        log_dir = _DEFAULT_LOG_DIR

    log_files = _list_log_files(log_dir, date_from=date_from, date_to=date_to)

    # Normalize filters
    symbol_upper = symbol.upper() if symbol else None
    side_lower = side.lower() if side else None
    status_lower = status.lower() if status else None

    all_trades: List[TradeRecord] = []

    for filepath in log_files:
        try:
            with open(filepath) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed log line in %s", filepath)
                        continue

                    trade = _parse_trade_from_log_entry(entry)
                    if trade is None:
                        continue

                    # Apply filters
                    if symbol_upper and trade.symbol.upper() != symbol_upper:
                        continue
                    if side_lower and trade.side.lower() != side_lower:
                        continue
                    if status_lower and trade.status.lower() != status_lower:
                        continue

                    all_trades.append(trade)
        except OSError as e:
            logger.warning("Could not read log file %s: %s", filepath, e)
            continue

    # Sort by timestamp descending (newest first)
    all_trades.sort(key=lambda t: t.timestamp, reverse=True)

    total = len(all_trades)
    paginated = all_trades[offset: offset + limit]
    has_more = (offset + limit) < total

    return TradeHistoryResponse(
        trades=paginated,
        total=total,
        offset=offset,
        limit=limit,
        has_more=has_more,
    )


def get_recent_trades(
    log_dir: Optional[str] = None,
    days: int = 7,
    limit: int = 20,
) -> List[TradeRecord]:
    """Convenience function to get the most recent trades.

    Args:
        log_dir: Log directory path.
        days: Number of days to look back.
        limit: Max trades to return.

    Returns:
        List of TradeRecord objects, newest first.
    """
    date_from = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    result = get_trade_history(
        log_dir=log_dir,
        date_from=date_from,
        limit=limit,
    )
    return result.trades
