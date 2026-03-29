"""Pydantic models for API request/response schemas."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PositionResponse(BaseModel):
    """A single portfolio position with current market data."""

    symbol: str = Field(..., description="Stock ticker symbol")
    shares: float = Field(..., description="Number of shares held (fractional)")
    current_price: float = Field(..., description="Current market price per share")
    market_value: float = Field(..., description="Current market value (shares x price)")
    weight_pct: float = Field(
        ..., description="Percentage weight of this position in the portfolio"
    )
    purchase_price: Optional[float] = Field(
        None, description="Average purchase price (from local state)"
    )
    unrealized_pnl: Optional[float] = Field(
        None, description="Unrealized profit/loss in dollars"
    )
    unrealized_pnl_pct: Optional[float] = Field(
        None, description="Unrealized profit/loss as percentage"
    )


class TradeRecord(BaseModel):
    """A single executed trade from the execution log."""

    timestamp: str = Field(..., description="ISO timestamp of the trade")
    symbol: str = Field(..., description="Stock ticker symbol")
    side: str = Field(..., description="Trade side: 'buy' or 'sell'")
    shares: float = Field(..., description="Number of shares traded")
    dollars: float = Field(..., description="Dollar value of the trade")
    status: str = Field(..., description="Order status: filled, failed, skipped, etc.")
    fill_price: float = Field(0.0, description="Average fill price")
    reason: str = Field("", description="Reason for the trade (e.g. new_position, stop_loss)")
    error_message: Optional[str] = Field(None, description="Error details if failed")
    alpaca_order_id: Optional[str] = Field(None, description="Alpaca order ID")
    session_id: str = Field("", description="Execution session ID")
    event_type: str = Field("order_executed", description="Log event type")


class TradeHistoryResponse(BaseModel):
    """Paginated trade history response."""

    trades: List[TradeRecord] = Field(
        default_factory=list, description="List of trade records"
    )
    total: int = Field(..., description="Total number of matching trades")
    offset: int = Field(0, description="Current offset")
    limit: int = Field(50, description="Page size")
    has_more: bool = Field(False, description="Whether more records exist beyond this page")


class PortfolioHoldingsResponse(BaseModel):
    """Complete portfolio holdings with weights and summary."""

    positions: List[PositionResponse] = Field(
        default_factory=list, description="List of current positions"
    )
    total_equity: float = Field(..., description="Total account equity in USD")
    total_market_value: float = Field(
        ..., description="Total market value of all positions"
    )
    cash: float = Field(..., description="Cash balance in USD")
    position_count: int = Field(..., description="Number of open positions")
    timestamp: datetime = Field(
        default_factory=datetime.now, description="When this snapshot was taken"
    )
    is_paper: bool = Field(True, description="Whether this is paper trading mode")
    data_source: str = Field(
        "alpaca", description="Source of position data: 'alpaca' or 'local_state'"
    )


# ---------------------------------------------------------------------------
# Retry status schemas
# ---------------------------------------------------------------------------


class PendingOrderResponse(BaseModel):
    """A pending order awaiting retry."""

    symbol: str = Field(..., description="Stock ticker symbol")
    side: str = Field(..., description="Order side: buy or sell")
    shares: float = Field(..., description="Target number of shares")
    dollars: float = Field(..., description="Target dollar amount")
    reason: str = Field("", description="Order reason")
    error_message: str = Field("", description="Last error message")
    attempts: int = Field(0, description="Number of attempts so far")


class RetryStatusResponse(BaseModel):
    """Current retry/rebalance status for the dashboard."""

    has_pending_retry: bool = Field(
        ..., description="Whether there are pending orders awaiting retry"
    )
    pending_order_count: int = Field(0, description="Number of pending orders")
    retryable_order_count: int = Field(0, description="Orders that can still be retried")
    exhausted_order_count: int = Field(0, description="Orders that hit max attempts")
    consecutive_failures: int = Field(0, description="Number of consecutive retry failures")
    max_retry_days: int = Field(5, description="Maximum consecutive retry days allowed")
    max_order_attempts: int = Field(5, description="Maximum retry attempts per order")
    current_status: Optional[str] = Field(None, description="Current rebalance attempt status")
    current_failure_reason: Optional[str] = Field(None, description="Current failure reason")
    current_failure_phase: Optional[str] = Field(None, description="Phase where failure occurred")
    current_attempt_started: Optional[str] = Field(None, description="When current attempt started")
    last_successful_date: Optional[str] = Field(None, description="Date of last successful rebalance")
    pending_orders: List[PendingOrderResponse] = Field(
        default_factory=list, description="Details of pending orders"
    )
    history_count: int = Field(0, description="Total number of historical attempts")
    next_retry_date: Optional[str] = Field(None, description="Next eligible retry date (ISO)")
    retry_exhausted: bool = Field(False, description="Whether all retries are exhausted")
    last_updated: str = Field("", description="Last state update timestamp")


class RetryHistoryEntry(BaseModel):
    """A single retry history entry."""

    attempt_id: str = Field(..., description="Unique attempt identifier")
    started_at: str = Field(..., description="When attempt started")
    completed_at: Optional[str] = Field(None, description="When attempt ended")
    status: str = Field(..., description="Attempt outcome status")
    failure_phase: Optional[str] = Field(None, description="Failure phase")
    failure_reason: str = Field("", description="Failure description")
    total_orders: int = Field(0, description="Total orders in attempt")
    filled_orders: int = Field(0, description="Orders filled")
    failed_orders: int = Field(0, description="Orders failed")
    pending_count: int = Field(0, description="Orders still pending")
    regime_signal: str = Field("", description="Market regime at time")
    is_retry: bool = Field(False, description="Whether this was a retry")


class RetryHistoryResponse(BaseModel):
    """Retry/rebalance attempt history."""

    entries: List[RetryHistoryEntry] = Field(
        default_factory=list, description="Historical retry attempts"
    )
    total: int = Field(0, description="Total entries available")


class AlertResponse(BaseModel):
    """A single alert notification."""

    timestamp: str = Field(..., description="When the alert was created")
    level: str = Field(..., description="Severity: info, warning, critical")
    alert_type: str = Field(..., description="Category of alert")
    title: str = Field(..., description="Short alert summary")
    message: str = Field("", description="Detailed description")
    details: Dict[str, Any] = Field(default_factory=dict, description="Structured alert data")
    acknowledged: bool = Field(False, description="Whether alert is acknowledged")
    alert_id: str = Field("", description="Unique alert identifier for acknowledgment")


class AlertsResponse(BaseModel):
    """List of alerts for the dashboard."""

    alerts: List[AlertResponse] = Field(
        default_factory=list, description="Alert notifications"
    )
    total: int = Field(0, description="Total alerts returned")
    active_counts: Dict[str, int] = Field(
        default_factory=dict,
        description="Count of unacknowledged alerts by level",
    )


# ---------------------------------------------------------------------------
# Execution log schemas
# ---------------------------------------------------------------------------


class ExecutionLogEntry(BaseModel):
    """A single execution log entry for the dashboard."""

    timestamp: str = Field(..., description="ISO timestamp of the event")
    event_type: str = Field(..., description="Event category")
    message: str = Field(..., description="Human-readable event summary")
    details: Dict[str, Any] = Field(default_factory=dict, description="Structured event data")
    level: str = Field("info", description="Severity: info, warning, error")
    session_id: str = Field("", description="Execution session identifier")


class ExecutionLogSummary(BaseModel):
    """Summary statistics for the execution log."""

    total_entries: int = Field(0, description="Total log entries in scope")
    type_counts: Dict[str, int] = Field(default_factory=dict, description="Count by event type")
    level_counts: Dict[str, int] = Field(default_factory=dict, description="Count by severity")
    latest_by_type: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict, description="Most recent entry for each event type"
    )
    last_entry: Optional[Dict[str, Any]] = Field(None, description="The most recent log entry")
    last_error: Optional[Dict[str, Any]] = Field(None, description="The most recent error entry")


class ExecutionLogResponse(BaseModel):
    """Execution log entries with summary for the dashboard."""

    entries: List[ExecutionLogEntry] = Field(
        default_factory=list, description="Log entries (most recent first)"
    )
    summary: ExecutionLogSummary = Field(
        default_factory=ExecutionLogSummary, description="Summary statistics"
    )


# ---------------------------------------------------------------------------
# Structured log schemas (SQLite-backed /api/logs endpoint)
# ---------------------------------------------------------------------------


class StructuredLogEntryResponse(BaseModel):
    """A single structured log entry from the SQLite log store."""

    id: int = Field(..., description="Unique log entry ID")
    timestamp: str = Field(..., description="ISO timestamp of the event")
    level: str = Field(..., description="Severity: info, warning, error, critical")
    category: str = Field(
        ..., description="Domain category: trade, rebalance, error, regime_change, stop_loss, retry, system"
    )
    message: str = Field(..., description="Human-readable event description")
    details: Dict[str, Any] = Field(default_factory=dict, description="Structured event data")
    session_id: str = Field("", description="Execution session identifier")


class StructuredLogSummary(BaseModel):
    """Summary statistics for structured log queries."""

    total_entries: int = Field(0, description="Total matching entries (before pagination)")
    category_counts: Dict[str, int] = Field(default_factory=dict, description="Count by category")
    level_counts: Dict[str, int] = Field(default_factory=dict, description="Count by severity level")
    latest_entry: Optional[Dict[str, Any]] = Field(None, description="The most recent log entry")
    latest_error: Optional[Dict[str, Any]] = Field(None, description="The most recent error/critical entry")


class StructuredLogResponse(BaseModel):
    """Paginated structured log response for GET /api/logs."""

    entries: List[StructuredLogEntryResponse] = Field(
        default_factory=list, description="Log entries (most recent first)"
    )
    total: int = Field(0, description="Total matching entries (for pagination)")
    offset: int = Field(0, description="Current offset")
    limit: int = Field(100, description="Page size")
    has_more: bool = Field(False, description="Whether more records exist beyond this page")
    summary: StructuredLogSummary = Field(
        default_factory=StructuredLogSummary, description="Summary statistics"
    )


# ---------------------------------------------------------------------------
# Scheduler status schemas
# ---------------------------------------------------------------------------


class SchedulerStatusResponse(BaseModel):
    """Scheduler operational status for the dashboard."""

    is_running: bool = Field(..., description="Whether the scheduler is active")
    paper_mode: bool = Field(True, description="Paper trading mode")
    execute_mode: bool = Field(True, description="Whether orders are executed")
    run_time_et: str = Field("16:30", description="Scheduled daily run time (ET)")
    today: str = Field(..., description="Today's date (ISO)")
    today_is_trading_day: bool = Field(..., description="Whether today is a trading day")
    today_is_rebalance_day: bool = Field(..., description="Whether today is rebalance day")
    next_rebalance_date: str = Field(..., description="Next expected rebalance date")
    last_rebalance_date: Optional[str] = Field(None, description="Date of last rebalance")
    last_stop_loss_date: Optional[str] = Field(None, description="Date of last stop-loss check")
    pending_retry: bool = Field(False, description="Whether a retry is pending")
    retry_count: int = Field(0, description="Current retry attempt count")
    max_retry_count: int = Field(3, description="Maximum retry attempts")
    next_retry_date: Optional[str] = Field(None, description="Next eligible retry date")
    last_error: Optional[str] = Field(None, description="Last scheduler error")
    last_run_timestamp: Optional[str] = Field(None, description="Last scheduler execution")
