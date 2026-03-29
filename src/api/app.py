"""FastAPI application for the momentum trading system dashboard API."""

import logging
import os
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.api.holdings import get_portfolio_holdings
from src.api.schemas import (
    AlertResponse,
    AlertsResponse,
    ExecutionLogEntry,
    ExecutionLogResponse,
    ExecutionLogSummary,
    PortfolioHoldingsResponse,
    RetryHistoryEntry,
    RetryHistoryResponse,
    RetryStatusResponse,
    PendingOrderResponse,
    StructuredLogEntryResponse,
    StructuredLogResponse,
    StructuredLogSummary,
    TradeHistoryResponse,
)
from src.api.trade_history import get_trade_history
from src.notifications.notifier import Notifier
from src.logging.structured_logger import StructuredLogger
from src.trading.execution_log import ExecutionLog
from src.trading.rebalance_state import (
    load_rebalance_state,
)
from src.scheduler.retry_scheduler import (
    RetryConfig,
    _filter_retryable_orders,
    compute_next_order_retry_date,
)

logger = logging.getLogger(__name__)

# Determine paper mode from environment (default: paper)
_PAPER_MODE = os.environ.get("TRADING_MODE", "paper").lower() != "live"

# Default paths
_LOG_DIR = os.environ.get("EXECUTION_LOG_DIR", "data/logs")
_STATE_FILE = os.environ.get("REBALANCE_STATE_FILE", "data/state/rebalance_state.json")
_ALERTS_DIR = os.environ.get("ALERTS_DIR", "data/alerts")
_LOG_DB_PATH = os.environ.get("EXECUTION_LOG_DB", "data/logs/execution.db")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: log startup mode and run safety checks."""
    from src.config.trading_mode import (
        load_trading_config,
        log_startup_mode,
    )

    try:
        config = load_trading_config(use_cache=False)
        safety_result = log_startup_mode(config=config, component="api")

        # Store mode info on app state for the /api/health and /api/trading-mode endpoints
        app.state.trading_mode = config.trading_mode.value
        app.state.is_paper = config.is_paper
        app.state.safety_checks_passed = safety_result.passed
        app.state.safety_errors = safety_result.errors
        app.state.safety_warnings = safety_result.warnings

        if config.is_live and not safety_result.passed:
            logger.critical(
                "API starting with FAILED safety checks in LIVE mode! "
                "Errors: %s",
                "; ".join(safety_result.errors),
            )
    except Exception as e:
        logger.warning("Failed to run startup safety checks: %s", e)
        app.state.trading_mode = "paper" if _PAPER_MODE else "live"
        app.state.is_paper = _PAPER_MODE
        app.state.safety_checks_passed = False
        app.state.safety_errors = [str(e)]
        app.state.safety_warnings = []

    yield  # Application runs here

    logger.info("API shutting down — mode was %s", app.state.trading_mode)


app = FastAPI(
    title="Momentum Trading System API",
    description="API for monitoring the S&P 500 momentum trading system",
    version="0.1.0",
    lifespan=lifespan,
)

# Allow React dev server and local origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    """Health check endpoint — includes trading mode information."""
    return {
        "status": "ok",
        "trading_mode": getattr(app.state, "trading_mode", "unknown"),
        "is_paper": getattr(app.state, "is_paper", True),
        "safety_checks_passed": getattr(app.state, "safety_checks_passed", False),
    }


@app.get("/api/trading-mode")
def trading_mode_status():
    """Return detailed trading mode status and safety check results.

    Used by the dashboard to prominently display which mode is active.
    """
    return {
        "trading_mode": getattr(app.state, "trading_mode", "unknown"),
        "is_paper": getattr(app.state, "is_paper", True),
        "safety_checks_passed": getattr(app.state, "safety_checks_passed", False),
        "safety_errors": getattr(app.state, "safety_errors", []),
        "safety_warnings": getattr(app.state, "safety_warnings", []),
    }


@app.get("/api/portfolio/holdings", response_model=PortfolioHoldingsResponse)
def portfolio_holdings():
    """Return current portfolio holdings with weights from Alpaca.

    Returns positions, quantities, market values, percentage weights,
    plus account-level equity, cash, and position count.
    """
    try:
        return get_portfolio_holdings(paper=_PAPER_MODE)
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Failed to fetch portfolio holdings")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch holdings from Alpaca: {e}",
        )


@app.get("/api/execution-logs", response_model=ExecutionLogResponse)
def get_execution_logs(
    event_type: Optional[str] = Query(None, description="Filter by event type"),
    level: Optional[str] = Query(None, description="Filter by level (info, warning, error)"),
    limit: int = Query(100, ge=1, le=1000, description="Max entries to return"),
):
    """Return execution log entries with optional filters.

    Reads today's structured JSONL execution log and returns matching entries
    with summary statistics for the dashboard.
    """
    try:
        log = ExecutionLog(log_dir=_LOG_DIR)
        entries = log.read_log(event_type=event_type, level=level, limit=limit)

        # Convert to response schema
        entry_list = [
            ExecutionLogEntry(
                timestamp=e.timestamp,
                event_type=e.event_type,
                message=e.message,
                details=e.details,
                level=e.level,
                session_id=e.session_id,
            )
            for e in entries
        ]

        # Get summary
        raw_summary = log.get_summary()
        summary = ExecutionLogSummary(
            total_entries=raw_summary.get("total_entries", 0),
            type_counts=raw_summary.get("type_counts", {}),
            level_counts=raw_summary.get("level_counts", {}),
        )

        return ExecutionLogResponse(entries=entry_list, summary=summary)

    except Exception as e:
        logger.exception("Failed to read execution logs")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read execution logs: {e}",
        )


@app.get("/api/logs", response_model=StructuredLogResponse)
def get_logs(
    level: Optional[str] = Query(
        None,
        description="Filter by level: info, warning, error, critical",
    ),
    category: Optional[str] = Query(
        None,
        description="Filter by category: trade, rebalance, error, regime_change, stop_loss, retry, system",
    ),
    date_from: Optional[str] = Query(
        None,
        description="Start date/datetime (ISO format, e.g. 2026-03-01 or 2026-03-01T09:00:00)",
        alias="date_from",
    ),
    date_to: Optional[str] = Query(
        None,
        description="End date/datetime (ISO format, e.g. 2026-03-31 or 2026-03-31T23:59:59)",
        alias="date_to",
    ),
    session_id: Optional[str] = Query(None, description="Filter by execution session ID"),
    limit: int = Query(100, ge=1, le=1000, description="Page size"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
):
    """Retrieve execution logs with filtering by level, category, date range, and pagination.

    Uses the SQLite-backed structured log store for efficient querying.
    Returns paginated results sorted newest-first, with summary statistics.
    """
    try:
        structured_logger = StructuredLogger(db_path=_LOG_DB_PATH, session_id="api")

        # Normalize date_from to include full day start if only date provided
        since = None
        if date_from:
            since = date_from if "T" in date_from else f"{date_from}T00:00:00"

        # Normalize date_to to include full day end if only date provided
        until = None
        if date_to:
            until = date_to if "T" in date_to else f"{date_to}T23:59:59"

        # Query entries with filters and pagination
        entries = structured_logger.query(
            category=category,
            level=level,
            session_id=session_id,
            since=since,
            until=until,
            limit=limit,
            offset=offset,
        )

        # Get total count for pagination (same filters, no limit/offset)
        total = structured_logger.count(
            category=category,
            level=level,
            since=since,
            until=until,
            session_id=session_id,
        )

        # Build entry responses
        entry_list = [
            StructuredLogEntryResponse(
                id=e.id,
                timestamp=e.timestamp,
                level=e.level,
                category=e.category,
                message=e.message,
                details=e.details,
                session_id=e.session_id,
            )
            for e in entries
        ]

        # Get summary statistics
        raw_summary = structured_logger.get_summary(since=since)
        summary = StructuredLogSummary(
            total_entries=raw_summary.get("total_entries", 0),
            category_counts=raw_summary.get("category_counts", {}),
            level_counts=raw_summary.get("level_counts", {}),
            latest_entry=raw_summary.get("latest_entry"),
            latest_error=raw_summary.get("latest_error"),
        )

        return StructuredLogResponse(
            entries=entry_list,
            total=total,
            offset=offset,
            limit=limit,
            has_more=(offset + limit) < total,
            summary=summary,
        )

    except Exception as e:
        logger.exception("Failed to retrieve logs")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve logs: {e}",
        )


@app.get("/api/retry-status", response_model=RetryStatusResponse)
def get_retry_status():
    """Return the current retry/rebalance status for monitoring.

    Reads persisted rebalance state to show pending retries,
    failure information, and retry configuration.
    """
    try:
        state = load_rebalance_state(_STATE_FILE)
        config = RetryConfig()

        # Calculate retryable vs exhausted
        retryable, exhausted = _filter_retryable_orders(
            state, max_attempts=config.max_order_attempts
        )

        # Build pending order details
        pending_orders = [
            PendingOrderResponse(
                symbol=p.symbol,
                side=p.side,
                shares=p.shares,
                dollars=p.dollars,
                reason=p.reason,
                error_message=p.error_message,
                attempts=p.attempts,
            )
            for p in state.pending_orders
        ]

        # Compute next retry date and exhausted status
        next_retry_date_str = None
        retry_exhausted = False
        if state.needs_retry:
            if state.consecutive_failures >= config.max_retry_days:
                retry_exhausted = True
            else:
                try:
                    last_completed = None
                    if state.current_attempt and state.current_attempt.completed_at:
                        completed_str = state.current_attempt.completed_at
                        if "T" in completed_str:
                            last_completed = datetime.fromisoformat(completed_str).date()
                        else:
                            last_completed = date.fromisoformat(completed_str)
                    if last_completed:
                        eligible = compute_next_order_retry_date(
                            last_completed,
                            state.consecutive_failures,
                            config,
                        )
                        next_retry_date_str = eligible.isoformat()
                except Exception:
                    pass

        return RetryStatusResponse(
            has_pending_retry=state.has_pending_retry,
            pending_order_count=len(state.pending_orders),
            retryable_order_count=len(retryable),
            exhausted_order_count=len(exhausted),
            consecutive_failures=state.consecutive_failures,
            max_retry_days=config.max_retry_days,
            max_order_attempts=config.max_order_attempts,
            current_status=(
                state.current_attempt.status.value
                if state.current_attempt and hasattr(state.current_attempt.status, "value")
                else None
            ),
            current_failure_reason=(
                state.current_attempt.failure_reason
                if state.current_attempt else None
            ),
            current_failure_phase=(
                state.current_attempt.failure_phase
                if state.current_attempt else None
            ),
            current_attempt_started=(
                state.current_attempt.started_at
                if state.current_attempt else None
            ),
            last_successful_date=state.last_successful_rebalance or None,
            pending_orders=pending_orders,
            history_count=len(state.history),
            next_retry_date=next_retry_date_str,
            retry_exhausted=retry_exhausted,
            last_updated=(
                state.current_attempt.completed_at
                if state.current_attempt and state.current_attempt.completed_at
                else ""
            ),
        )

    except Exception as e:
        logger.exception("Failed to read retry status")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read retry status: {e}",
        )


@app.get("/api/trades", response_model=TradeHistoryResponse)
def trade_history(
    symbol: Optional[str] = Query(None, description="Filter by stock ticker"),
    side: Optional[str] = Query(None, description="Filter by side: buy or sell"),
    status: Optional[str] = Query(None, description="Filter by status: filled, failed, etc."),
    date_from: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    limit: int = Query(50, ge=1, le=500, description="Page size"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
):
    """Return paginated trade execution history with optional filters.

    Reads executed trades from structured JSONL execution logs and returns
    them sorted newest-first with pagination support.
    """
    try:
        return get_trade_history(
            log_dir=_LOG_DIR,
            symbol=symbol,
            side=side,
            status=status,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            offset=offset,
        )
    except Exception as e:
        logger.exception("Failed to fetch trade history")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch trade history: {e}",
        )


@app.get("/api/alerts", response_model=AlertsResponse)
def get_alerts(
    level: Optional[str] = Query(None, description="Filter by level: info, warning, critical"),
    acknowledged: Optional[bool] = Query(None, description="Filter by acknowledged status"),
    days: int = Query(7, ge=1, le=30, description="Number of days to look back"),
    limit: int = Query(50, ge=1, le=500, description="Max alerts to return"),
):
    """Return alert notifications for the dashboard.

    Reads alerts from the last N days and returns them filtered
    by optional level and acknowledged status.
    """
    try:
        notifier = Notifier(alerts_dir=_ALERTS_DIR)
        alerts = notifier.read_all_alerts(
            days=days,
            level=level,
            acknowledged=acknowledged,
            limit=limit,
        )
        active_counts = notifier.get_active_counts()

        alert_list = [
            AlertResponse(
                timestamp=a.timestamp,
                level=a.level,
                alert_type=a.alert_type,
                title=a.title,
                message=a.message,
                details=a.details,
                acknowledged=a.acknowledged,
                alert_id=a.alert_id,
            )
            for a in alerts
        ]

        return AlertsResponse(
            alerts=alert_list,
            total=len(alert_list),
            active_counts=active_counts,
        )

    except Exception as e:
        logger.exception("Failed to read alerts")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read alerts: {e}",
        )


@app.post("/api/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: str):
    """Mark an alert as acknowledged."""
    try:
        notifier = Notifier(alerts_dir=_ALERTS_DIR)
        found = notifier.acknowledge_alert(alert_id)
        if not found:
            raise HTTPException(status_code=404, detail="Alert not found")
        return {"status": "acknowledged", "alert_id": alert_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to acknowledge alert")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to acknowledge alert: {e}",
        )


@app.get("/api/retry-logs", response_model=StructuredLogResponse)
def get_retry_logs(
    level: Optional[str] = Query(None, description="Filter by level: info, warning, error, critical"),
    limit: int = Query(50, ge=1, le=500, description="Max entries to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
):
    """Return retry-specific structured logs for the dashboard.

    Filters the structured log store to only show retry-category entries,
    providing a focused view of all retry attempts and their outcomes.
    """
    try:
        structured_logger = StructuredLogger(db_path=_LOG_DB_PATH, session_id="api")

        entries = structured_logger.query(
            category="retry",
            level=level,
            limit=limit,
            offset=offset,
        )

        total = structured_logger.count(category="retry", level=level)

        entry_list = [
            StructuredLogEntryResponse(
                id=e.id,
                timestamp=e.timestamp,
                level=e.level,
                category=e.category,
                message=e.message,
                details=e.details,
                session_id=e.session_id,
            )
            for e in entries
        ]

        raw_summary = structured_logger.get_summary()
        retry_count = raw_summary.get("category_counts", {}).get("retry", 0)
        level_counts = {}
        # Get level breakdown for retry entries only
        retry_entries_all = structured_logger.query(category="retry", limit=10000)
        for re_entry in retry_entries_all:
            level_counts[re_entry.level] = level_counts.get(re_entry.level, 0) + 1

        summary = StructuredLogSummary(
            total_entries=retry_count,
            category_counts={"retry": retry_count},
            level_counts=level_counts,
        )

        return StructuredLogResponse(
            entries=entry_list,
            total=total,
            offset=offset,
            limit=limit,
            has_more=(offset + limit) < total,
            summary=summary,
        )

    except Exception as e:
        logger.exception("Failed to retrieve retry logs")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve retry logs: {e}",
        )


@app.get("/api/retry-history", response_model=RetryHistoryResponse)
def get_retry_history(
    limit: int = Query(20, ge=1, le=100, description="Max entries to return"),
):
    """Return rebalance attempt history for monitoring.

    Shows historical rebalance attempts including retries, their outcomes,
    and failure details.
    """
    try:
        state = load_rebalance_state(_STATE_FILE)

        entries = []

        # Include current attempt if it exists
        if state.current_attempt:
            ca = state.current_attempt
            entries.append(
                RetryHistoryEntry(
                    attempt_id=ca.attempt_id or "current",
                    started_at=ca.started_at,
                    completed_at=ca.completed_at or None,
                    status=ca.status.value if hasattr(ca.status, "value") else str(ca.status),
                    failure_phase=ca.failure_phase or None,
                    failure_reason=ca.failure_reason,
                    total_orders=ca.total_orders,
                    filled_orders=ca.filled_orders,
                    failed_orders=ca.failed_orders,
                    pending_count=len(ca.pending_actions),
                    regime_signal=ca.regime_signal,
                    is_retry=False,
                )
            )

        # Add history entries (newest first)
        for attempt in reversed(state.history):
            if len(entries) >= limit:
                break
            entries.append(
                RetryHistoryEntry(
                    attempt_id=attempt.attempt_id,
                    started_at=attempt.started_at,
                    completed_at=attempt.completed_at or None,
                    status=attempt.status.value if hasattr(attempt.status, "value") else str(attempt.status),
                    failure_phase=attempt.failure_phase or None,
                    failure_reason=attempt.failure_reason,
                    total_orders=attempt.total_orders,
                    filled_orders=attempt.filled_orders,
                    failed_orders=attempt.failed_orders,
                    pending_count=len(attempt.pending_actions),
                    regime_signal=attempt.regime_signal,
                    is_retry=False,
                )
            )

        return RetryHistoryResponse(
            entries=entries[:limit],
            total=len(state.history) + (1 if state.current_attempt else 0),
        )

    except Exception as e:
        logger.exception("Failed to read retry history")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read retry history: {e}",
        )
