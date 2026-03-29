"""Order execution engine for Alpaca API.

Handles fractional share buy/sell orders with:
- Paper and live trading mode support
- Market hours validation
- Order status tracking and polling
- Error handling with per-order granularity
- Sells-before-buys execution ordering
"""

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# How long to wait for order fills (seconds)
ORDER_FILL_TIMEOUT = 60
# Poll interval when waiting for fills
ORDER_POLL_INTERVAL = 2
# Max retries per individual order on transient failures
MAX_ORDER_RETRIES = 2
# Minimum order notional value (Alpaca rejects below $1)
MIN_ORDER_NOTIONAL = 1.0


class OrderStatus(str, Enum):
    FILLED = "filled"
    FAILED = "failed"
    PARTIAL = "partial"
    PENDING = "pending"
    CANCELLED = "cancelled"


@dataclass
class OrderResult:
    """Result of a single order execution."""
    symbol: str
    side: str
    requested_shares: float
    requested_dollars: float
    reason: str = ""
    status: OrderStatus = OrderStatus.PENDING
    filled_shares: Optional[float] = None
    filled_avg_price: Optional[float] = None
    filled_dollars: Optional[float] = None
    error_message: Optional[str] = None
    order_id: Optional[str] = None
    alpaca_status: Optional[str] = None


@dataclass
class ExecutionSummary:
    """Summary of a batch of order executions."""
    orders: List[OrderResult] = field(default_factory=list)
    is_paper: bool = True
    completed_at: Optional[datetime] = None
    started_at: Optional[datetime] = None

    @property
    def filled_orders(self) -> List[OrderResult]:
        return [o for o in self.orders if o.status == OrderStatus.FILLED]

    @property
    def failed_orders(self) -> List[OrderResult]:
        return [o for o in self.orders if o.status == OrderStatus.FAILED]

    @property
    def all_successful(self) -> bool:
        return len(self.orders) > 0 and all(
            o.status == OrderStatus.FILLED for o in self.orders
        )

    @property
    def duration_seconds(self) -> float:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return 0.0


def _get_alpaca_client(paper: bool = True):
    """Create an Alpaca TradingClient from environment variables.

    Requires:
        ALPACA_API_KEY: API key ID
        ALPACA_SECRET_KEY: API secret key

    Args:
        paper: If True, use paper trading endpoint.

    Returns:
        alpaca.trading.client.TradingClient instance.

    Raises:
        ValueError: If API credentials are not set.
    """
    api_key = os.environ.get("ALPACA_API_KEY", "")
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "")

    if not api_key or not secret_key:
        raise ValueError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables must be set"
        )

    from alpaca.trading.client import TradingClient
    return TradingClient(api_key, secret_key, paper=paper)


def is_market_open(client=None, paper: bool = True) -> bool:
    """Check if the US stock market is currently open.

    Args:
        client: Optional pre-created TradingClient.
        paper: Paper or live mode (used if client is None).

    Returns:
        True if market is open.
    """
    if client is None:
        client = _get_alpaca_client(paper)
    clock = client.get_clock()
    return clock.is_open


def _submit_fractional_order(
    client,
    symbol: str,
    qty: float,
    side: str,
) -> "OrderResult":
    """Submit a single fractional share market order via Alpaca.

    Args:
        client: TradingClient instance.
        symbol: Stock ticker.
        qty: Number of fractional shares (positive).
        side: 'buy' or 'sell'.

    Returns:
        OrderResult with initial submission status.
    """
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce

    alpaca_side = OrderSide.BUY if side == "buy" else OrderSide.SELL

    order_request = MarketOrderRequest(
        symbol=symbol,
        qty=round(qty, 6),  # Alpaca supports up to 9 decimals; 6 is safe
        side=alpaca_side,
        time_in_force=TimeInForce.DAY,
    )

    try:
        order = client.submit_order(order_data=order_request)
        logger.info(
            "Order submitted: %s %s %.6f shares of %s | order_id=%s",
            side, "fractional" if qty != int(qty) else "whole",
            qty, symbol, order.id,
        )
        return OrderResult(
            symbol=symbol,
            side=side,
            requested_shares=qty,
            requested_dollars=0.0,  # Will be filled in by caller
            status=OrderStatus.PENDING,
            order_id=str(order.id),
            alpaca_status=str(order.status),
        )
    except Exception as e:
        error_msg = str(e)
        logger.error("Order submission failed for %s: %s", symbol, error_msg)
        return OrderResult(
            symbol=symbol,
            side=side,
            requested_shares=qty,
            requested_dollars=0.0,
            status=OrderStatus.FAILED,
            error_message=error_msg,
        )


def _wait_for_fill(
    client,
    order_result: OrderResult,
    timeout: float = ORDER_FILL_TIMEOUT,
    poll_interval: float = ORDER_POLL_INTERVAL,
) -> OrderResult:
    """Poll Alpaca for order fill status until filled, failed, or timeout.

    Updates the OrderResult in place and returns it.
    """
    if order_result.status == OrderStatus.FAILED or not order_result.order_id:
        return order_result

    start = time.time()
    while time.time() - start < timeout:
        try:
            order = client.get_order_by_id(order_result.order_id)
            status_str = str(order.status).lower()

            if "fill" in status_str and "partial" not in status_str:
                # Fully filled
                order_result.status = OrderStatus.FILLED
                order_result.filled_shares = float(order.filled_qty or 0)
                order_result.filled_avg_price = float(order.filled_avg_price or 0)
                order_result.filled_dollars = round(
                    order_result.filled_shares * order_result.filled_avg_price, 2
                )
                order_result.alpaca_status = status_str
                logger.info(
                    "Order filled: %s %s %.6f shares @ $%.2f | order_id=%s",
                    order_result.side, order_result.symbol,
                    order_result.filled_shares, order_result.filled_avg_price,
                    order_result.order_id,
                )
                return order_result

            if status_str in ("cancelled", "canceled", "expired", "rejected"):
                order_result.status = OrderStatus.FAILED
                order_result.alpaca_status = status_str
                order_result.error_message = f"Order {status_str}"
                logger.warning(
                    "Order %s for %s: %s",
                    status_str, order_result.symbol, order_result.order_id,
                )
                return order_result

            if "partial" in status_str:
                order_result.filled_shares = float(order.filled_qty or 0)
                order_result.filled_avg_price = float(order.filled_avg_price or 0)
                order_result.alpaca_status = status_str

        except Exception as e:
            logger.warning(
                "Error polling order %s: %s", order_result.order_id, e
            )

        time.sleep(poll_interval)

    # Timeout — mark as failed (could be partial)
    if order_result.filled_shares and order_result.filled_shares > 0:
        order_result.status = OrderStatus.PARTIAL
        order_result.filled_dollars = round(
            (order_result.filled_shares or 0) * (order_result.filled_avg_price or 0), 2
        )
        order_result.error_message = "Timed out waiting for full fill"
    else:
        order_result.status = OrderStatus.FAILED
        order_result.error_message = "Timed out waiting for fill"

    logger.warning(
        "Order timeout for %s: status=%s filled=%.6f | order_id=%s",
        order_result.symbol, order_result.status.value,
        order_result.filled_shares or 0, order_result.order_id,
    )
    return order_result


def execute_orders(
    orders: List[Dict],
    paper: bool = True,
    check_market: bool = True,
) -> ExecutionSummary:
    """Execute a list of orders via Alpaca API with fractional share support.

    Each order dict should contain:
        - symbol (str): Stock ticker
        - side (str): 'buy' or 'sell'
        - qty (float): Number of shares (fractional OK)
        - notional (float, optional): Dollar amount of order (for logging)

    Execution flow:
        1. Validate API credentials and market hours
        2. Filter out sub-minimum orders
        3. Execute sells first, then buys (frees capital)
        4. Track each order to fill with polling
        5. Return ExecutionSummary with all results

    Args:
        orders: List of order dicts.
        paper: If True, use paper trading mode.
        check_market: If True, verify market is open before trading.

    Returns:
        ExecutionSummary with all order results.
    """
    summary = ExecutionSummary(is_paper=paper, started_at=datetime.now())

    if not orders:
        logger.info("No orders to execute")
        summary.completed_at = datetime.now()
        return summary

    # Get Alpaca client
    try:
        client = _get_alpaca_client(paper)
    except ValueError as e:
        logger.error("Failed to create Alpaca client: %s", e)
        for order in orders:
            summary.orders.append(OrderResult(
                symbol=order.get("symbol", "UNKNOWN"),
                side=order.get("side", "buy"),
                requested_shares=order.get("qty", 0),
                requested_dollars=order.get("notional", 0),
                status=OrderStatus.FAILED,
                error_message=f"API client error: {e}",
            ))
        summary.completed_at = datetime.now()
        return summary

    # Check market hours
    if check_market:
        try:
            if not is_market_open(client):
                logger.warning("Market is closed. Orders will not be executed.")
                for order in orders:
                    summary.orders.append(OrderResult(
                        symbol=order.get("symbol", "UNKNOWN"),
                        side=order.get("side", "buy"),
                        requested_shares=order.get("qty", 0),
                        requested_dollars=order.get("notional", 0),
                        status=OrderStatus.FAILED,
                        error_message="Market is closed",
                    ))
                summary.completed_at = datetime.now()
                return summary
        except Exception as e:
            logger.warning("Could not check market hours: %s. Proceeding anyway.", e)

    # Separate sells and buys (execute sells first to free capital)
    sells = [o for o in orders if o.get("side") == "sell"]
    buys = [o for o in orders if o.get("side") == "buy"]
    ordered = sells + buys

    logger.info(
        "Executing %d orders (%d sells, %d buys) | paper=%s",
        len(ordered), len(sells), len(buys), paper,
    )

    for order_dict in ordered:
        symbol = order_dict.get("symbol", "")
        side = order_dict.get("side", "buy")
        qty = order_dict.get("qty", 0.0)
        notional = order_dict.get("notional", 0.0)
        reason = order_dict.get("reason", "")

        # Validate minimum order size
        if notional < MIN_ORDER_NOTIONAL and qty * 100 < MIN_ORDER_NOTIONAL:
            # Skip dust orders (estimated at $100/share if no notional)
            logger.info("Skipping dust order: %s %s %.6f shares ($%.2f)", side, symbol, qty, notional)
            summary.orders.append(OrderResult(
                symbol=symbol,
                side=side,
                requested_shares=qty,
                requested_dollars=notional,
                status=OrderStatus.CANCELLED,
                error_message="Below minimum order size",
                reason=reason,
            ))
            continue

        if qty <= 0:
            logger.warning("Skipping zero/negative qty order: %s %s", side, symbol)
            summary.orders.append(OrderResult(
                symbol=symbol,
                side=side,
                requested_shares=qty,
                requested_dollars=notional,
                status=OrderStatus.CANCELLED,
                error_message="Invalid quantity",
                reason=reason,
            ))
            continue

        # Submit order with retries for transient failures
        result = None
        for attempt in range(1, MAX_ORDER_RETRIES + 1):
            result = _submit_fractional_order(client, symbol, qty, side)
            result.requested_dollars = notional
            result.reason = reason

            if result.status != OrderStatus.FAILED:
                break

            if attempt < MAX_ORDER_RETRIES:
                logger.info(
                    "Retrying order for %s (attempt %d/%d)",
                    symbol, attempt + 1, MAX_ORDER_RETRIES,
                )
                time.sleep(1)

        # Wait for fill if order was submitted
        if result and result.status == OrderStatus.PENDING:
            result = _wait_for_fill(client, result)

        if result:
            summary.orders.append(result)

    summary.completed_at = datetime.now()

    # Log summary
    filled = len(summary.filled_orders)
    failed = len(summary.failed_orders)
    total = len(summary.orders)
    logger.info(
        "Execution complete: %d/%d filled, %d failed | %.1fs",
        filled, total, failed, summary.duration_seconds,
    )

    return summary


def execute_rebalance_orders(
    allocation_result,
    paper: bool = True,
    check_market: bool = True,
) -> ExecutionSummary:
    """Execute orders derived from an AllocationResult.

    Converts allocation positions into order dicts and executes them,
    with sells processed before buys.

    Args:
        allocation_result: An AllocationResult from the allocation module.
        paper: Paper trading mode.
        check_market: Verify market hours.

    Returns:
        ExecutionSummary.
    """
    orders = []

    # Use sells_before_buys ordering from allocation
    for pos in allocation_result.sells_before_buys:
        if pos.side == "hold":
            continue

        orders.append({
            "symbol": pos.symbol,
            "side": pos.side,
            "qty": pos.abs_delta_shares,
            "notional": pos.abs_delta_dollars,
            "reason": "rebalance",
        })

    logger.info(
        "Rebalance: %d orders from %d positions",
        len(orders), len(allocation_result.positions),
    )

    return execute_orders(orders, paper=paper, check_market=check_market)


def execute_stop_loss_sells(
    symbols_and_shares: Dict[str, float],
    prices: Dict[str, float],
    paper: bool = True,
    check_market: bool = True,
) -> ExecutionSummary:
    """Execute sell orders for stop-loss triggered positions.

    Sells entire positions for each triggered symbol.

    Args:
        symbols_and_shares: Dict of symbol -> shares to sell.
        prices: Current prices for notional calculation.
        paper: Paper trading mode.
        check_market: Verify market hours.

    Returns:
        ExecutionSummary.
    """
    orders = []
    for symbol, shares in symbols_and_shares.items():
        if shares <= 0:
            continue
        price = prices.get(symbol, 0)
        orders.append({
            "symbol": symbol,
            "side": "sell",
            "qty": shares,
            "notional": round(shares * price, 2),
            "reason": "stop_loss",
        })

    logger.info("Stop-loss: executing %d sell orders", len(orders))
    return execute_orders(orders, paper=paper, check_market=check_market)
