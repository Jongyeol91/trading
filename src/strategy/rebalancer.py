"""Monthly portfolio rebalancer with market regime filter integration.

Orchestrates the full monthly rebalancing pipeline:
1. Check market regime (SPY vs 200-day SMA)
2. If BEARISH: liquidate all positions -> move to full cash
3. If BULLISH: score momentum, allocate, execute orders
4. If NEUTRAL (error fallback): hold current positions, no action

The regime filter is the primary gate: in bear markets, the system goes
to 100% cash regardless of individual stock momentum. In bull markets,
the top 10 momentum stocks are held in equal weight.

Usage:
    result = run_monthly_rebalance(paper=True, execute=True)
    if result.action == RebalanceAction.MOVED_TO_CASH:
        print("Bear market detected — moved to cash")
    elif result.action == RebalanceAction.REBALANCED:
        print(f"Rebalanced into {len(result.momentum_candidates)} stocks")
"""

import logging
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from src.data.market_regime import MarketRegimeResult
from src.strategy.allocation import (
    AllocationResult,
    PositionTarget,
    calculate_equal_weight_allocation,
    calculate_exit_positions,
)
from src.strategy.momentum import (
    MomentumCandidate,
    select_top_momentum,
)
from src.strategy.regime_filter import (
    RegimeAction,
    RegimeFilterResult,
    apply_regime_filter,
)
from src.trading.execution_log import ExecutionLog
from src.trading.executor import (
    ExecutionSummary,
    OrderStatus,
    execute_orders,
)
from src.trading.rebalance_state import (
    RebalancePhase,
    RebalanceState,
    record_rebalance_failure,
    record_rebalance_start,
    record_rebalance_success,
    save_rebalance_state,
)

logger = logging.getLogger(__name__)

# Default configuration
DEFAULT_MAX_POSITIONS = 10
DEFAULT_STOP_LOSS_THRESHOLD = -0.15
DEFAULT_CASH_BUFFER_PCT = 0.01


class RebalanceAction(str, Enum):
    """Action taken during rebalancing."""
    REBALANCED = "rebalanced"
    MOVED_TO_CASH = "moved_to_cash"
    HELD = "held"
    RESTORED_FROM_CASH = "restored_from_cash"
    ERROR = "error"
    SKIPPED = "skipped"


@dataclass
class RebalanceResult:
    """Complete result of a monthly rebalance cycle."""

    action: RebalanceAction = RebalanceAction.SKIPPED
    regime_result: Optional[MarketRegimeResult] = None
    regime_filter: Optional[RegimeFilterResult] = None
    momentum_candidates: List[MomentumCandidate] = field(default_factory=list)
    allocation: Optional[AllocationResult] = None
    orders_generated: List[Dict] = field(default_factory=list)
    orders_executed: int = 0
    orders_filled: int = 0
    orders_failed: int = 0
    execution_summary: Optional[ExecutionSummary] = None
    error_message: str = ""
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    total_capital: float = 0.0
    message: str = ""

    @property
    def duration_seconds(self) -> float:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action.value,
            "regime": self.regime_result.to_dict() if self.regime_result else None,
            "regime_filter": self.regime_filter.to_dict() if self.regime_filter else None,
            "momentum_candidates": [
                {"symbol": c.symbol, "score": c.score, "rank": c.rank}
                for c in self.momentum_candidates
            ],
            "orders_generated": len(self.orders_generated),
            "orders_executed": self.orders_executed,
            "orders_filled": self.orders_filled,
            "orders_failed": self.orders_failed,
            "error_message": self.error_message,
            "total_capital": self.total_capital,
            "message": self.message,
            "duration_seconds": self.duration_seconds,
        }


def calculate_rebalance_orders(
    allocation: AllocationResult,
    exit_positions: List[PositionTarget],
) -> List[Dict]:
    """Convert allocation and exit positions into order dicts.

    Produces a list of order dicts suitable for execute_orders(),
    ordered sells-before-buys.

    Args:
        allocation: Equal-weight allocation result for target positions.
        exit_positions: Positions to fully liquidate (no longer in top N).

    Returns:
        List of order dicts with symbol, side, shares, dollars, reason.
    """
    orders = []

    # Sells first (exits)
    for pos in exit_positions:
        if pos.abs_delta_shares > 0:
            orders.append({
                "symbol": pos.symbol,
                "side": "sell",
                "qty": pos.abs_delta_shares,
                "notional": pos.abs_delta_dollars,
                "reason": "exit_position",
            })

    # Sells from rebalance (reducing positions)
    for pos in allocation.positions_to_sell:
        orders.append({
            "symbol": pos.symbol,
            "side": "sell",
            "qty": pos.abs_delta_shares,
            "notional": pos.abs_delta_dollars,
            "reason": "rebalance_reduce",
        })

    # Buys (new or increasing positions)
    for pos in allocation.positions_to_buy:
        orders.append({
            "symbol": pos.symbol,
            "side": "buy",
            "qty": pos.abs_delta_shares,
            "notional": pos.abs_delta_dollars,
            "reason": "new_position" if pos.current_shares == 0 else "rebalance_increase",
        })

    return orders


def _liquidate_all_positions(
    current_holdings: Dict[str, float],
    current_prices: Dict[str, float],
    paper: bool = True,
    execute: bool = True,
    check_market: bool = True,
) -> ExecutionSummary:
    """Liquidate all current positions (move to 100% cash).

    Used when bear regime is detected. Sells all held positions.

    Args:
        current_holdings: Dict of symbol -> shares held.
        current_prices: Dict of symbol -> current price.
        paper: Paper trading mode.
        execute: If True, actually submit orders.
        check_market: Verify market is open.

    Returns:
        ExecutionSummary with sell order results.
    """
    orders = []
    for symbol, shares in current_holdings.items():
        if shares <= 0:
            continue
        price = current_prices.get(symbol, 0)
        orders.append({
            "symbol": symbol,
            "side": "sell",
            "qty": shares,
            "notional": round(shares * price, 2),
            "reason": "regime_defensive_liquidation",
        })

    if not orders:
        logger.info("No positions to liquidate")
        return ExecutionSummary(
            is_paper=paper,
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

    logger.warning(
        "Bear regime: liquidating %d positions to move to cash",
        len(orders),
    )

    if not execute:
        logger.info("Dry run: would liquidate %d positions", len(orders))
        return ExecutionSummary(
            is_paper=paper,
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

    return execute_orders(orders, paper=paper, check_market=check_market)


def _handle_bearish_regime(
    result: RebalanceResult,
    current_holdings: Dict[str, float],
    current_prices: Dict[str, float],
    paper: bool = True,
    execute: bool = True,
    check_market: bool = True,
) -> RebalanceResult:
    """Handle bearish regime: liquidate all positions to cash.

    When the market regime filter detects a bear market (SPY below 200-day SMA),
    the system moves to a full cash position by selling all holdings.

    Args:
        result: RebalanceResult being built.
        current_holdings: Current portfolio positions.
        current_prices: Current market prices.
        paper: Paper trading mode.
        execute: If True, execute orders.
        check_market: Verify market hours.

    Returns:
        Updated RebalanceResult.
    """
    if not current_holdings or all(v <= 0 for v in current_holdings.values()):
        result.action = RebalanceAction.MOVED_TO_CASH
        result.message = "Bear regime: already in cash, no positions to liquidate"
        result.completed_at = datetime.now()
        logger.info(result.message)
        return result

    try:
        summary = _liquidate_all_positions(
            current_holdings=current_holdings,
            current_prices=current_prices,
            paper=paper,
            execute=execute,
            check_market=check_market,
        )

        result.action = RebalanceAction.MOVED_TO_CASH
        result.execution_summary = summary
        result.orders_executed = len(summary.orders)
        result.orders_filled = len(summary.filled_orders)
        result.orders_failed = len(summary.failed_orders)

        # Build orders_generated for tracking
        result.orders_generated = [
            {"symbol": s, "side": "sell", "shares": sh}
            for s, sh in current_holdings.items()
            if sh > 0
        ]

        if summary.all_successful or not execute:
            result.message = (
                f"Bear regime: liquidated {result.orders_filled} positions to cash"
            )
        else:
            result.message = (
                f"Bear regime: liquidated {result.orders_filled}/{result.orders_executed} "
                f"positions ({result.orders_failed} failed)"
            )

        result.completed_at = datetime.now()
        logger.info(result.message)

    except Exception as e:
        result.action = RebalanceAction.ERROR
        result.error_message = f"Liquidation failed: {e}"
        result.completed_at = datetime.now()
        logger.error(result.error_message)

    return result


def _handle_bullish_regime(
    result: RebalanceResult,
    regime_filter: RegimeFilterResult,
    prices,  # pd.DataFrame
    universe_tickers: List[str],
    current_holdings: Dict[str, float],
    current_prices: Dict[str, float],
    total_capital: float,
    position_records=None,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    stop_loss_threshold: float = DEFAULT_STOP_LOSS_THRESHOLD,
    paper: bool = True,
    execute: bool = True,
    check_market: bool = True,
    cash_buffer_pct: float = DEFAULT_CASH_BUFFER_PCT,
) -> RebalanceResult:
    """Handle bullish regime: score momentum and rebalance portfolio.

    When bull regime is active, run the full momentum pipeline:
    1. Score all S&P 500 stocks by momentum
    2. Select top N candidates
    3. Calculate equal-weight allocation
    4. Determine exit positions (stocks leaving top N)
    5. Generate and execute orders (sells before buys)

    Args:
        result: RebalanceResult being built.
        regime_filter: Result of the regime filter.
        prices: Historical price DataFrame for momentum scoring.
        universe_tickers: S&P 500 ticker list.
        current_holdings: Current positions (symbol -> shares).
        current_prices: Current market prices.
        total_capital: Total portfolio value.
        position_records: Position records with cost basis (for stop-loss).
        max_positions: Number of top momentum stocks to hold.
        stop_loss_threshold: Stop-loss threshold percentage.
        paper: Paper trading mode.
        execute: If True, execute orders.
        check_market: Verify market hours.
        cash_buffer_pct: Cash buffer percentage.

    Returns:
        Updated RebalanceResult.
    """
    # Step 1: Score momentum
    try:
        candidates = select_top_momentum(
            prices=prices,
            universe=universe_tickers,
            top_n=max_positions,
        )
        result.momentum_candidates = candidates

        if not candidates:
            result.action = RebalanceAction.SKIPPED
            result.message = "No momentum candidates found (insufficient data)"
            result.completed_at = datetime.now()
            return result

        target_symbols = [c.symbol for c in candidates]
        logger.info(
            "Momentum top %d: %s",
            len(candidates),
            ", ".join(f"{c.symbol}({c.score:+.1%})" for c in candidates),
        )

    except Exception as e:
        result.action = RebalanceAction.ERROR
        result.error_message = f"Momentum scoring failed: {e}"
        result.completed_at = datetime.now()
        logger.error(result.error_message)
        return result

    # Step 2: Calculate allocation
    try:
        allocation = calculate_equal_weight_allocation(
            symbols=target_symbols,
            total_capital=total_capital,
            current_prices=current_prices,
            current_holdings=current_holdings,
            cash_buffer_pct=cash_buffer_pct,
        )
        result.allocation = allocation

    except Exception as e:
        result.action = RebalanceAction.ERROR
        result.error_message = f"Allocation calculation failed: {e}"
        result.completed_at = datetime.now()
        logger.error(result.error_message)
        return result

    # Step 3: Calculate exit positions (stocks no longer in top N)
    held_symbols = set(current_holdings.keys())
    target_set = set(target_symbols)
    symbols_to_exit = [s for s in held_symbols if s not in target_set and current_holdings[s] > 0]

    exit_positions = calculate_exit_positions(
        symbols_to_exit=symbols_to_exit,
        current_prices=current_prices,
        current_holdings=current_holdings,
    )

    # Step 4: Generate orders
    orders = calculate_rebalance_orders(allocation, exit_positions)
    result.orders_generated = orders

    if not orders:
        result.action = RebalanceAction.HELD
        result.message = "Portfolio already at target — no orders needed"
        result.completed_at = datetime.now()
        logger.info(result.message)
        return result

    logger.info(
        "Generated %d orders: %d sells, %d buys",
        len(orders),
        sum(1 for o in orders if o["side"] == "sell"),
        sum(1 for o in orders if o["side"] == "buy"),
    )

    # Step 5: Execute orders
    if not execute:
        result.action = RebalanceAction.REBALANCED
        result.message = f"Dry run: would execute {len(orders)} orders"
        result.completed_at = datetime.now()
        return result

    try:
        summary = execute_orders(orders, paper=paper, check_market=check_market)
        result.execution_summary = summary
        result.orders_executed = len(summary.orders)
        result.orders_filled = len(summary.filled_orders)
        result.orders_failed = len(summary.failed_orders)

        result.action = RebalanceAction.REBALANCED
        result.message = (
            f"Rebalanced: {result.orders_filled}/{result.orders_executed} orders filled"
        )
        if result.orders_failed > 0:
            result.message += f" ({result.orders_failed} failed)"

        result.completed_at = datetime.now()

    except Exception as e:
        result.action = RebalanceAction.ERROR
        result.error_message = f"Order execution failed: {e}"
        result.completed_at = datetime.now()
        logger.error(result.error_message)

    return result


def _build_pending_from_result(result: RebalanceResult) -> Optional[List[Dict]]:
    """Extract failed orders from a RebalanceResult for retry scheduling.

    Args:
        result: RebalanceResult with execution summary.

    Returns:
        List of pending order dicts, or None if no failures.
    """
    if result.execution_summary is None:
        return None

    if result.orders_failed == 0:
        return None

    pending = []
    for order in result.execution_summary.orders:
        if order.status in (OrderStatus.FAILED, OrderStatus.CANCELLED):
            pending.append({
                "symbol": order.symbol,
                "side": order.side,
                "shares": order.requested_shares,
                "dollars": order.requested_dollars,
                "reason": getattr(order, "reason", "retry"),
                "error_message": order.error_message or "",
            })

    return pending if pending else None


def _determine_failure_phase(result: RebalanceResult) -> RebalancePhase:
    """Determine which phase failed based on the RebalanceResult state.

    Examines what data was populated in the result to infer the phase
    at which the pipeline failed.

    Args:
        result: RebalanceResult from the failed rebalance run.

    Returns:
        The RebalancePhase where the failure occurred.
    """
    # If we have an execution summary, failure was during order execution
    if result.execution_summary is not None:
        return RebalancePhase.ORDER_EXECUTION

    # If we generated orders but no execution summary, order generation/submission failed
    if result.orders_generated:
        return RebalancePhase.ORDER_GENERATION

    # If we have allocation but no orders, allocation succeeded but order gen failed
    if result.allocation is not None:
        return RebalancePhase.ORDER_GENERATION

    # If we have momentum candidates but no allocation, allocation failed
    if result.momentum_candidates:
        return RebalancePhase.ALLOCATION

    # If we have a regime result but no candidates, momentum scoring failed
    if result.regime_result is not None:
        return RebalancePhase.MOMENTUM_SCORING

    # Otherwise, regime check itself failed
    return RebalancePhase.REGIME_CHECK


def _record_rebalance_outcome(
    rebalance_state: RebalanceState,
    result: RebalanceResult,
    regime_result: Optional[MarketRegimeResult] = None,
    rebalance_state_file: Optional[str] = None,
) -> None:
    """Record the outcome of a rebalance into persistent state.

    Handles three outcome types:
    1. Full success — all orders filled (or dry run)
    2. Partial failure — some orders failed, schedule individual order retries
    3. Pipeline failure — failed before orders (regime check, momentum, etc.),
       schedule full rebalance retry on next trading day

    Args:
        rebalance_state: Current rebalance state object.
        result: RebalanceResult from the rebalance run.
        regime_result: Market regime result (for metadata).
        rebalance_state_file: Path to persist state.
    """
    if result.action == RebalanceAction.ERROR:
        # Pipeline failed at some phase — record failure for full rebalance retry
        failure_phase = _determine_failure_phase(result)
        pending = _build_pending_from_result(result)

        record_rebalance_failure(
            rebalance_state,
            failure_phase=failure_phase,
            failure_reason=result.error_message or "Unknown error",
            pending_orders=pending,
            total_orders=result.orders_executed,
            filled_orders=result.orders_filled,
            failed_orders=result.orders_failed,
        )
    else:
        pending = _build_pending_from_result(result)

        if pending:
            # Partial order failure — schedule order-level retry
            record_rebalance_failure(
                rebalance_state,
                failure_phase=RebalancePhase.ORDER_EXECUTION,
                failure_reason=result.error_message or f"{result.orders_failed} orders failed",
                pending_orders=pending,
                total_orders=result.orders_executed,
                filled_orders=result.orders_filled,
                failed_orders=result.orders_failed,
            )
        else:
            # Full success (or dry run)
            record_rebalance_success(
                rebalance_state,
                total_orders=result.orders_executed,
                filled_orders=result.orders_filled,
            )

    if rebalance_state_file:
        save_rebalance_state(rebalance_state, rebalance_state_file)


def run_monthly_rebalance(
    prices=None,  # pd.DataFrame
    universe_tickers: Optional[List[str]] = None,
    current_holdings: Optional[Dict[str, float]] = None,
    current_prices: Optional[Dict[str, float]] = None,
    total_capital: float = 3700.0,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    stop_loss_threshold: float = DEFAULT_STOP_LOSS_THRESHOLD,
    paper: bool = True,
    execute: bool = True,
    check_market: bool = True,
    cash_buffer_pct: float = DEFAULT_CASH_BUFFER_PCT,
    rebalance_state: Optional[RebalanceState] = None,
    rebalance_state_file: Optional[str] = None,
    regime_prices_df=None,  # Optional pre-fetched prices for regime check
    position_records=None,
    execution_log: Optional[ExecutionLog] = None,
) -> RebalanceResult:
    """Run the full monthly rebalancing pipeline with regime filter.

    This is the main entry point called on the first trading day of each month.

    Pipeline:
    1. Check market regime via SPY 200-day SMA
    2. If BEARISH -> liquidate all positions, move to 100% cash
    3. If BULLISH -> run momentum scoring, allocate, execute orders
    4. If NEUTRAL (error) -> hold current positions, take no action
    5. Record outcome for retry scheduling

    Args:
        prices: Historical price DataFrame for momentum scoring.
        universe_tickers: S&P 500 ticker list.
        current_holdings: Current positions (symbol -> shares).
        current_prices: Current market prices per symbol.
        total_capital: Total portfolio value in USD.
        max_positions: Number of top momentum stocks to hold.
        stop_loss_threshold: Stop-loss threshold percentage.
        paper: Paper trading mode.
        execute: If True, actually execute orders.
        check_market: Verify market hours before trading.
        cash_buffer_pct: Cash buffer percentage.
        rebalance_state: Persistent rebalance state for retry tracking.
        rebalance_state_file: Path to save rebalance state.
        regime_prices_df: Optional pre-fetched SPY prices for regime check.
        position_records: Position records with cost basis.

    Returns:
        RebalanceResult with full details of actions taken.
    """
    result = RebalanceResult(
        started_at=datetime.now(),
        total_capital=total_capital,
    )

    if current_holdings is None:
        current_holdings = {}
    if current_prices is None:
        current_prices = {}

    # Initialize rebalance state tracking
    if rebalance_state is None:
        rebalance_state = RebalanceState()

    is_retry = rebalance_state.consecutive_failures > 0
    pending_retry_count = len(rebalance_state.pending_orders)

    record_rebalance_start(rebalance_state, regime_signal="checking")

    # Log rebalance start to execution log
    if execution_log:
        execution_log.log_rebalance_start(
            regime="checking",
            capital=total_capital,
            is_retry=is_retry,
            pending_retry_count=pending_retry_count,
        )

    # ─── Step 1: Check market regime ─────────────────────────────────────
    try:
        regime_filter = apply_regime_filter(
            prices_df=regime_prices_df,
        )
        result.regime_filter = regime_filter
        result.regime_result = regime_filter.regime_detail

        logger.info("Regime filter: %s", regime_filter.message)

    except Exception as e:
        result.action = RebalanceAction.ERROR
        result.error_message = f"Regime filter failed: {e}"
        result.completed_at = datetime.now()
        logger.error(result.error_message)

        if execution_log:
            execution_log.log_error(
                message=result.error_message,
                error_type=type(e).__name__,
                phase="regime_check",
                details={"traceback": traceback.format_exc()},
            )
            execution_log.log_rebalance_complete(
                action="error",
                error_message=result.error_message,
                duration_seconds=result.duration_seconds,
            )

        record_rebalance_failure(
            rebalance_state,
            failure_phase=RebalancePhase.REGIME_CHECK,
            failure_reason=str(e),
        )
        if rebalance_state_file:
            save_rebalance_state(rebalance_state, rebalance_state_file)

        return result

    # ─── Step 2: Route based on regime ───────────────────────────────────
    regime_signal = ""
    if regime_filter.regime_detail and hasattr(regime_filter.regime_detail.signal, "value"):
        regime_signal = regime_filter.regime_detail.signal.value

    if regime_filter.action == RegimeAction.DEFENSIVE:
        # BEARISH: Move to full cash
        logger.warning("Bear regime detected — moving to full cash position")
        result = _handle_bearish_regime(
            result=result,
            current_holdings=current_holdings,
            current_prices=current_prices,
            paper=paper,
            execute=execute,
            check_market=check_market,
        )

    elif regime_filter.action == RegimeAction.ALLOW_MOMENTUM:
        # BULLISH: Run momentum rebalance
        logger.info("Bull regime confirmed — proceeding with momentum rebalance")

        if prices is None or universe_tickers is None:
            result.action = RebalanceAction.ERROR
            result.error_message = "Missing price data or universe for momentum scoring"
            result.completed_at = datetime.now()
            logger.error(result.error_message)
            if execution_log:
                execution_log.log_error(
                    message=result.error_message,
                    error_type="MissingData",
                    phase="pre_momentum",
                )
        else:
            result = _handle_bullish_regime(
                result=result,
                regime_filter=regime_filter,
                prices=prices,
                universe_tickers=universe_tickers,
                current_holdings=current_holdings,
                current_prices=current_prices,
                total_capital=total_capital,
                position_records=position_records,
                max_positions=max_positions,
                stop_loss_threshold=stop_loss_threshold,
                paper=paper,
                execute=execute,
                check_market=check_market,
                cash_buffer_pct=cash_buffer_pct,
            )

    elif regime_filter.action == RegimeAction.HOLD:
        # NEUTRAL (usually error fallback): Hold current positions
        result.action = RebalanceAction.HELD
        result.message = regime_filter.message
        result.completed_at = datetime.now()
        logger.info("Holding positions: %s", regime_filter.message)

    # ─── Step 3: Log execution details ───────────────────────────────────
    if execution_log:
        # Log individual orders if we have an execution summary
        if result.execution_summary is not None:
            execution_log.log_orders_from_summary(result.execution_summary)

        # Log final rebalance completion
        action_str = result.action.value if hasattr(result.action, "value") else str(result.action)
        execution_log.log_rebalance_complete(
            action=action_str,
            total_orders=result.orders_executed,
            filled_orders=result.orders_filled,
            failed_orders=result.orders_failed,
            candidates=len(result.momentum_candidates),
            regime=regime_signal,
            duration_seconds=result.duration_seconds,
            error_message=result.error_message,
        )

    # ─── Step 4: Record outcome ──────────────────────────────────────────
    _record_rebalance_outcome(
        rebalance_state=rebalance_state,
        result=result,
        regime_result=regime_filter.regime_detail if regime_filter else None,
        rebalance_state_file=rebalance_state_file,
    )

    return result
