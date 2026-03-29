"""Stop-loss execution orchestrator.

Coordinates the full stop-loss workflow:
1. Fetch current positions from Alpaca API
2. Get latest daily close prices (Alpaca primary, yfinance fallback)
3. Check positions against stop-loss threshold
4. Execute sell orders for breached positions
5. Update local portfolio state tracking
6. Log all actions to structured execution log

Usage:
    executor = StopLossExecutor(paper=True)
    result = executor.run()
    if result.has_sells:
        print(f"Sold {len(result.sold_symbols)} positions")

Design decisions:
- Uses daily close prices only (not intraday) per system spec
- Sells entire position on breach (no partial exits)
- Portfolio state persisted to JSON for dashboard consumption
- Graceful failure: errors in one position don't block others
- Auto-retry deferred to next daily check (no immediate retry)
"""

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.strategy.stop_loss import (
    Position,
    StopLossBreachResult,
    build_positions_from_alpaca,
    check_stop_losses,
    DEFAULT_STOP_LOSS_PCT,
)
from src.trading.execution_log import ExecutionLog, LogEventType
from src.trading.executor import (
    ExecutionSummary,
    execute_stop_loss_sells,
)

logger = logging.getLogger(__name__)

# Default paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_LOG_DIR = str(PROJECT_ROOT / "data" / "logs")
DEFAULT_STATE_DIR = str(PROJECT_ROOT / "data" / "state")


@dataclass
class StopLossRunResult:
    """Result of a complete stop-loss check-and-execute cycle."""

    checked_at: str = ""
    positions_checked: int = 0
    positions_skipped: int = 0
    breaches_found: int = 0
    breach_details: List[Dict] = field(default_factory=list)
    sells_attempted: int = 0
    sells_filled: int = 0
    sells_failed: int = 0
    sold_symbols: List[str] = field(default_factory=list)
    total_sold_value: float = 0.0
    threshold_pct: float = DEFAULT_STOP_LOSS_PCT
    is_paper: bool = True
    error_message: str = ""
    skipped_reason: str = ""

    @property
    def has_breaches(self) -> bool:
        return self.breaches_found > 0

    @property
    def has_sells(self) -> bool:
        return self.sells_filled > 0

    @property
    def all_sells_successful(self) -> bool:
        return self.sells_attempted > 0 and self.sells_failed == 0

    @property
    def is_error(self) -> bool:
        return bool(self.error_message)

    def to_dict(self) -> Dict:
        return {
            "checked_at": self.checked_at,
            "positions_checked": self.positions_checked,
            "positions_skipped": self.positions_skipped,
            "breaches_found": self.breaches_found,
            "breach_details": self.breach_details,
            "sells_attempted": self.sells_attempted,
            "sells_filled": self.sells_filled,
            "sells_failed": self.sells_failed,
            "sold_symbols": self.sold_symbols,
            "total_sold_value": self.total_sold_value,
            "threshold_pct": self.threshold_pct,
            "is_paper": self.is_paper,
            "error_message": self.error_message,
            "skipped_reason": self.skipped_reason,
        }


class StopLossExecutor:
    """Orchestrates the full stop-loss check and execution workflow.

    Connects the detection logic (stop_loss.py) with the execution engine
    (executor.py) and maintains portfolio state tracking for the dashboard.
    """

    def __init__(
        self,
        paper: bool = True,
        threshold_pct: float = DEFAULT_STOP_LOSS_PCT,
        log_dir: str = DEFAULT_LOG_DIR,
        state_dir: str = DEFAULT_STATE_DIR,
        check_market: bool = True,
    ):
        """Initialize the stop-loss executor.

        Args:
            paper: If True, use Alpaca paper trading.
            threshold_pct: Stop-loss threshold (default -15%).
            log_dir: Directory for execution logs.
            state_dir: Directory for portfolio state JSON files.
            check_market: If True, verify market is open before selling.
        """
        self.paper = paper
        self.threshold_pct = threshold_pct
        self.check_market = check_market
        self.log_dir = log_dir
        self.state_dir = state_dir

        # Ensure directories exist
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(state_dir, exist_ok=True)

        self.execution_log = ExecutionLog(log_dir)
        self._state_path = os.path.join(state_dir, "stop_loss_state.json")

    def run(
        self,
        positions: Optional[List[Position]] = None,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> StopLossRunResult:
        """Execute the full stop-loss check and sell workflow.

        Steps:
        1. Fetch positions from Alpaca (or use provided)
        2. Fetch current daily close prices (or use provided)
        3. Check all positions against threshold
        4. Execute sell orders for any breaches
        5. Update portfolio state
        6. Log everything

        Args:
            positions: Optional pre-built positions (for testing).
                If None, fetches from Alpaca API.
            current_prices: Optional price dict (for testing).
                If None, fetches from Alpaca/yfinance.

        Returns:
            StopLossRunResult with full details.
        """
        now = datetime.now().isoformat()
        result = StopLossRunResult(
            checked_at=now,
            threshold_pct=self.threshold_pct,
            is_paper=self.paper,
        )

        try:
            # Step 1: Get positions
            if positions is None:
                positions = self._fetch_alpaca_positions()

            if not positions:
                result.skipped_reason = "No positions held"
                logger.info("Stop-loss check skipped: no positions")
                self._log_stop_loss_event(result)
                return result

            # Step 2: Get current prices
            if current_prices is None:
                symbols = [p.symbol for p in positions]
                current_prices = self._fetch_current_prices(symbols)

            if not current_prices:
                result.error_message = "Failed to fetch current prices"
                logger.error("Stop-loss check failed: no prices available")
                self._log_stop_loss_event(result)
                return result

            # Step 3: Check stop-losses
            check_result = check_stop_losses(
                positions, current_prices, self.threshold_pct
            )
            result.positions_checked = check_result.checked_positions
            result.positions_skipped = check_result.skipped_positions
            result.breaches_found = check_result.breach_count

            # Store breach details for logging/dashboard
            result.breach_details = [
                {
                    "symbol": b.symbol,
                    "shares": b.shares,
                    "purchase_price": b.purchase_price,
                    "current_price": b.current_price,
                    "loss_pct": round(b.loss_pct * 100, 2),
                    "threshold_pct": round(b.threshold_pct * 100, 2),
                    "market_value": b.market_value,
                    "unrealized_loss": b.unrealized_loss,
                }
                for b in check_result.breaches
            ]

            if not check_result.has_breaches:
                logger.info(
                    "Stop-loss check: %d positions checked, no breaches",
                    check_result.checked_positions,
                )
                self._log_stop_loss_event(result)
                self._save_state(result)
                return result

            # Step 4: Execute sells for breached positions
            logger.warning(
                "Stop-loss triggered for %d positions: %s",
                check_result.breach_count,
                check_result.breach_symbols,
            )

            execution_summary = self._execute_breach_sells(
                check_result.breaches, current_prices
            )

            # Step 5: Update result with execution outcome
            result.sells_attempted = len(execution_summary.orders)
            result.sells_filled = len(execution_summary.filled_orders)
            result.sells_failed = len(execution_summary.failed_orders)
            result.sold_symbols = [
                o.symbol
                for o in execution_summary.filled_orders
            ]
            result.total_sold_value = round(
                sum(
                    o.filled_dollars or 0
                    for o in execution_summary.filled_orders
                ),
                2,
            )

            # Log individual orders
            self.execution_log.log_orders_from_summary(execution_summary)

            if result.sells_failed > 0:
                failed_symbols = [
                    o.symbol for o in execution_summary.failed_orders
                ]
                logger.error(
                    "Stop-loss sells failed for: %s", failed_symbols
                )

        except Exception as e:
            result.error_message = str(e)
            logger.exception("Stop-loss execution failed: %s", e)
            self.execution_log.log_error(
                message=f"Stop-loss execution failed: {e}",
                error_type=type(e).__name__,
                phase="stop_loss_run",
            )

        # Step 6: Log and persist state
        self._log_stop_loss_event(result)
        self._save_state(result)

        return result

    def _fetch_alpaca_positions(self) -> List[Position]:
        """Fetch current positions from Alpaca API and convert to Position objects.

        Returns:
            List of Position objects with cost basis info.
        """
        try:
            from src.trading.executor import _get_alpaca_client

            client = _get_alpaca_client(self.paper)
            raw_positions = client.get_all_positions()

            # Convert Alpaca position objects to dicts
            alpaca_dicts = []
            for pos in raw_positions:
                alpaca_dicts.append({
                    "symbol": str(pos.symbol),
                    "qty": str(pos.qty),
                    "avg_entry_price": str(pos.avg_entry_price),
                    "current_price": str(pos.current_price),
                })

            positions = build_positions_from_alpaca(alpaca_dicts)
            logger.info(
                "Fetched %d positions from Alpaca (%s)",
                len(positions),
                "paper" if self.paper else "live",
            )
            return positions

        except Exception as e:
            logger.error("Failed to fetch Alpaca positions: %s", e)
            raise

    def _fetch_current_prices(
        self, symbols: List[str]
    ) -> Dict[str, float]:
        """Fetch latest daily close prices for position symbols.

        Uses Alpaca as primary source, yfinance as fallback.

        Args:
            symbols: List of ticker symbols to get prices for.

        Returns:
            Dict mapping symbol -> latest close price.
        """
        try:
            from src.data.price_data import get_latest_prices

            prices = get_latest_prices(symbols)

            if prices:
                logger.info(
                    "Fetched prices for %d/%d symbols",
                    len(prices),
                    len(symbols),
                )
                return prices

            logger.warning("No prices returned from primary source")
            return {}

        except Exception as e:
            logger.error("Failed to fetch current prices: %s", e)
            return {}

    def _execute_breach_sells(
        self,
        breaches: List[StopLossBreachResult],
        current_prices: Dict[str, float],
    ) -> ExecutionSummary:
        """Execute sell orders for all breached positions.

        Args:
            breaches: List of stop-loss breach results.
            current_prices: Current prices for notional calculation.

        Returns:
            ExecutionSummary with order results.
        """
        symbols_and_shares = {
            b.symbol: b.shares for b in breaches
        }

        return execute_stop_loss_sells(
            symbols_and_shares=symbols_and_shares,
            prices=current_prices,
            paper=self.paper,
            check_market=self.check_market,
        )

    def _log_stop_loss_event(self, result: StopLossRunResult) -> None:
        """Log stop-loss check result to structured execution log."""
        if result.is_error:
            self.execution_log.log_error(
                message=f"Stop-loss check error: {result.error_message}",
                error_type="stop_loss_error",
                phase="stop_loss_check",
                details=result.to_dict(),
            )
        elif result.has_breaches:
            details = result.to_dict()
            entry = self.execution_log._make_entry(
                LogEventType.STOP_LOSS.value,
                "warning",
                f"Stop-loss triggered: {result.breaches_found} breaches, "
                f"{result.sells_filled} sold, {result.sells_failed} failed",
                details,
            )
            self.execution_log._write_entry(entry)
        else:
            details = {
                "positions_checked": result.positions_checked,
                "threshold_pct": result.threshold_pct,
                "skipped_reason": result.skipped_reason,
            }
            entry = self.execution_log._make_entry(
                LogEventType.STOP_LOSS.value,
                "info",
                f"Stop-loss check: {result.positions_checked} positions OK"
                + (f" ({result.skipped_reason})" if result.skipped_reason else ""),
                details,
            )
            self.execution_log._write_entry(entry)

    def _save_state(self, result: StopLossRunResult) -> None:
        """Persist the latest stop-loss check result for dashboard consumption.

        Maintains a rolling history of the last 30 checks.
        """
        try:
            state = self._load_state()

            # Add current result to history
            state["last_check"] = result.to_dict()
            state["history"].append(result.to_dict())

            # Keep only last 30 entries
            if len(state["history"]) > 30:
                state["history"] = state["history"][-30:]

            # Update cumulative stats
            if result.has_sells:
                state["cumulative"]["total_sells"] += result.sells_filled
                state["cumulative"]["total_sold_value"] += result.total_sold_value
                state["cumulative"]["total_breaches"] += result.breaches_found
                state["cumulative"]["last_sell_date"] = result.checked_at

            state["cumulative"]["total_checks"] += 1
            state["cumulative"]["last_check_date"] = result.checked_at

            with open(self._state_path, "w") as f:
                json.dump(state, f, indent=2)

            logger.debug("Saved stop-loss state to %s", self._state_path)

        except Exception as e:
            logger.warning("Failed to save stop-loss state: %s", e)

    def _load_state(self) -> Dict:
        """Load existing stop-loss state or return empty structure."""
        if os.path.exists(self._state_path):
            try:
                with open(self._state_path) as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning("Failed to load stop-loss state: %s", e)

        return {
            "last_check": None,
            "history": [],
            "cumulative": {
                "total_checks": 0,
                "total_breaches": 0,
                "total_sells": 0,
                "total_sold_value": 0.0,
                "last_check_date": None,
                "last_sell_date": None,
            },
        }

    def get_state(self) -> Dict:
        """Get current stop-loss state for dashboard API."""
        return self._load_state()


def run_daily_stop_loss_check(
    paper: bool = True,
    threshold_pct: float = DEFAULT_STOP_LOSS_PCT,
    check_market: bool = True,
    log_dir: str = DEFAULT_LOG_DIR,
    state_dir: str = DEFAULT_STATE_DIR,
) -> StopLossRunResult:
    """Convenience function to run a daily stop-loss check.

    This is the primary entry point for the scheduler to call daily
    after market close.

    Args:
        paper: Paper trading mode.
        threshold_pct: Stop-loss threshold (default -15%).
        check_market: Verify market is open before selling.
        log_dir: Directory for execution logs.
        state_dir: Directory for portfolio state files.

    Returns:
        StopLossRunResult with full details.
    """
    executor = StopLossExecutor(
        paper=paper,
        threshold_pct=threshold_pct,
        check_market=check_market,
        log_dir=log_dir,
        state_dir=state_dir,
    )
    return executor.run()
