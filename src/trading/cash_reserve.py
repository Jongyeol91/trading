"""Stop-loss cash reserve manager.

Tracks proceeds from stop-loss sales that must be held as cash until the next
monthly rebalancing cycle. This prevents the system from reinvesting stop-loss
proceeds mid-month.

Design:
- Persisted as a JSON file so state survives restarts
- Each stop-loss sale is recorded with symbol, amount, and timestamp
- Total reserved cash is excluded from allocation during daily stop-loss checks
- On rebalancing day, the reserve is cleared (proceeds become available for
  reinvestment as part of the fresh equal-weight allocation)

Usage:
    reserve = CashReserve(data_dir="data")
    reserve.add_stop_loss_proceeds("AAPL", 370.00)
    print(reserve.total_reserved)  # 370.00
    # On rebalance day:
    reserve.clear_for_rebalance()
"""

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_RESERVE_FILE = "stop_loss_cash_reserve.json"


@dataclass
class StopLossProceeds:
    """Record of a single stop-loss sale's proceeds held as cash."""

    symbol: str
    proceeds: float  # Dollar amount received from sale
    shares_sold: float
    sale_price: float
    purchase_price: float
    loss_pct: float
    sold_at: str  # ISO timestamp
    rebalance_cleared: bool = False  # True once cleared during rebalance

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StopLossProceeds":
        return cls(
            symbol=d["symbol"],
            proceeds=d["proceeds"],
            shares_sold=d["shares_sold"],
            sale_price=d["sale_price"],
            purchase_price=d.get("purchase_price", 0.0),
            loss_pct=d.get("loss_pct", 0.0),
            sold_at=d["sold_at"],
            rebalance_cleared=d.get("rebalance_cleared", False),
        )


@dataclass
class CashReserveState:
    """Full state of the stop-loss cash reserve."""

    active_reserves: List[StopLossProceeds] = field(default_factory=list)
    cleared_reserves: List[StopLossProceeds] = field(default_factory=list)
    last_cleared_at: Optional[str] = None
    last_updated_at: Optional[str] = None

    @property
    def total_reserved(self) -> float:
        """Total cash currently reserved from stop-loss sales."""
        return round(sum(r.proceeds for r in self.active_reserves), 2)

    @property
    def active_count(self) -> int:
        return len(self.active_reserves)

    @property
    def active_symbols(self) -> List[str]:
        return [r.symbol for r in self.active_reserves]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "active_reserves": [r.to_dict() for r in self.active_reserves],
            "cleared_reserves": [r.to_dict() for r in self.cleared_reserves],
            "last_cleared_at": self.last_cleared_at,
            "last_updated_at": self.last_updated_at,
            "total_reserved": self.total_reserved,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CashReserveState":
        return cls(
            active_reserves=[
                StopLossProceeds.from_dict(r)
                for r in d.get("active_reserves", [])
            ],
            cleared_reserves=[
                StopLossProceeds.from_dict(r)
                for r in d.get("cleared_reserves", [])
            ],
            last_cleared_at=d.get("last_cleared_at"),
            last_updated_at=d.get("last_updated_at"),
        )


class CashReserve:
    """Manages stop-loss proceeds held as cash until next rebalancing.

    Persists state to a JSON file so it survives process restarts.
    Thread-safe via file-level atomicity (write-then-rename).

    Args:
        data_dir: Directory to store the reserve state file.
        filename: Name of the JSON state file.
    """

    def __init__(
        self,
        data_dir: str = "data",
        filename: str = DEFAULT_RESERVE_FILE,
    ):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.file_path = os.path.join(data_dir, filename)
        self._state = self._load()

    def _load(self) -> CashReserveState:
        """Load state from disk, or return empty state if file doesn't exist."""
        if not os.path.exists(self.file_path):
            logger.debug("No existing cash reserve file at %s", self.file_path)
            return CashReserveState()

        try:
            with open(self.file_path, "r") as f:
                data = json.load(f)
            state = CashReserveState.from_dict(data)
            logger.info(
                "Loaded cash reserve: $%.2f reserved from %d stop-loss sales",
                state.total_reserved,
                state.active_count,
            )
            return state
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.error(
                "Failed to load cash reserve from %s: %s. Starting fresh.",
                self.file_path,
                e,
            )
            return CashReserveState()

    def _save(self):
        """Persist current state to disk atomically."""
        self._state.last_updated_at = datetime.now().isoformat()
        tmp_path = self.file_path + ".tmp"
        try:
            with open(tmp_path, "w") as f:
                json.dump(self._state.to_dict(), f, indent=2)
            os.replace(tmp_path, self.file_path)
        except OSError as e:
            logger.error("Failed to save cash reserve: %s", e)
            # Clean up temp file if it exists
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    @property
    def total_reserved(self) -> float:
        """Total cash currently reserved from stop-loss sales (not yet rebalanced)."""
        return self._state.total_reserved

    @property
    def active_count(self) -> int:
        """Number of active (unrebalanced) stop-loss reserves."""
        return self._state.active_count

    @property
    def active_symbols(self) -> List[str]:
        """Symbols with active stop-loss reserves."""
        return self._state.active_symbols

    @property
    def state(self) -> CashReserveState:
        """Current state (read-only view)."""
        return self._state

    def add_stop_loss_proceeds(
        self,
        symbol: str,
        proceeds: float,
        shares_sold: float = 0.0,
        sale_price: float = 0.0,
        purchase_price: float = 0.0,
        loss_pct: float = 0.0,
    ) -> StopLossProceeds:
        """Record proceeds from a stop-loss sale as reserved cash.

        The proceeds will be held as cash and excluded from any mid-month
        allocation calculations. They become available for reinvestment
        only when clear_for_rebalance() is called on the next rebalancing day.

        Args:
            symbol: Stock ticker that was sold.
            proceeds: Dollar amount received from the sale.
            shares_sold: Number of shares sold.
            sale_price: Price per share at which the sale executed.
            purchase_price: Original purchase price per share.
            loss_pct: Loss percentage that triggered the stop-loss.

        Returns:
            The StopLossProceeds record that was created.
        """
        if proceeds <= 0:
            logger.warning(
                "Ignoring non-positive stop-loss proceeds for %s: $%.2f",
                symbol,
                proceeds,
            )
            return StopLossProceeds(
                symbol=symbol,
                proceeds=0.0,
                shares_sold=shares_sold,
                sale_price=sale_price,
                purchase_price=purchase_price,
                loss_pct=loss_pct,
                sold_at=datetime.now().isoformat(),
            )

        record = StopLossProceeds(
            symbol=symbol,
            proceeds=round(proceeds, 2),
            shares_sold=round(shares_sold, 6),
            sale_price=round(sale_price, 2),
            purchase_price=round(purchase_price, 2),
            loss_pct=round(loss_pct, 6),
            sold_at=datetime.now().isoformat(),
        )

        self._state.active_reserves.append(record)
        self._save()

        logger.info(
            "Stop-loss cash reserved: %s | $%.2f proceeds held "
            "(%.6f shares @ $%.2f, loss=%.2f%%) | total reserved=$%.2f",
            symbol,
            proceeds,
            shares_sold,
            sale_price,
            loss_pct * 100,
            self._state.total_reserved,
        )

        return record

    def record_from_execution(
        self,
        symbol: str,
        filled_shares: float,
        filled_avg_price: float,
        purchase_price: float = 0.0,
        loss_pct: float = 0.0,
    ) -> StopLossProceeds:
        """Record stop-loss proceeds from an execution result.

        Convenience method that calculates proceeds from filled shares and price.

        Args:
            symbol: Stock ticker.
            filled_shares: Shares that were actually sold (filled).
            filled_avg_price: Average fill price.
            purchase_price: Original purchase price per share.
            loss_pct: Loss percentage that triggered the stop-loss.

        Returns:
            The StopLossProceeds record.
        """
        proceeds = round(filled_shares * filled_avg_price, 2)
        return self.add_stop_loss_proceeds(
            symbol=symbol,
            proceeds=proceeds,
            shares_sold=filled_shares,
            sale_price=filled_avg_price,
            purchase_price=purchase_price,
            loss_pct=loss_pct,
        )

    def clear_for_rebalance(self) -> float:
        """Clear all active reserves, making proceeds available for reinvestment.

        Called at the start of a monthly rebalancing cycle. Moves all active
        reserves to the cleared history and returns the total amount freed.

        Returns:
            Total dollar amount that was reserved and is now available.
        """
        total = self._state.total_reserved
        count = self._state.active_count
        symbols = self._state.active_symbols

        if count == 0:
            logger.info("No stop-loss cash reserves to clear for rebalance")
            return 0.0

        # Mark all as cleared and move to history
        now = datetime.now().isoformat()
        for reserve in self._state.active_reserves:
            reserve.rebalance_cleared = True
        self._state.cleared_reserves.extend(self._state.active_reserves)
        self._state.active_reserves = []
        self._state.last_cleared_at = now

        # Trim cleared history to last 100 entries to prevent unbounded growth
        if len(self._state.cleared_reserves) > 100:
            self._state.cleared_reserves = self._state.cleared_reserves[-100:]

        self._save()

        logger.info(
            "Cleared %d stop-loss reserves for rebalance: $%.2f now available | "
            "symbols=%s",
            count,
            total,
            symbols,
        )

        return total

    def get_investable_capital(self, total_portfolio_value: float) -> float:
        """Calculate investable capital after excluding stop-loss reserves.

        During non-rebalancing days, stop-loss proceeds should NOT be reinvested.
        This method returns the portfolio value minus reserved cash, which should
        be used for any mid-month allocation calculations.

        Args:
            total_portfolio_value: Total portfolio value (cash + positions).

        Returns:
            Effective investable capital (total minus reserved).
        """
        reserved = self._state.total_reserved
        investable = max(0.0, total_portfolio_value - reserved)

        if reserved > 0:
            logger.info(
                "Investable capital: $%.2f total - $%.2f reserved = $%.2f available",
                total_portfolio_value,
                reserved,
                investable,
            )

        return round(investable, 2)

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the current cash reserve state for dashboard display.

        Returns:
            Dict with reserve summary information.
        """
        return {
            "total_reserved": self._state.total_reserved,
            "active_count": self._state.active_count,
            "active_symbols": self._state.active_symbols,
            "active_reserves": [r.to_dict() for r in self._state.active_reserves],
            "last_cleared_at": self._state.last_cleared_at,
            "last_updated_at": self._state.last_updated_at,
        }

    def has_reserved_cash(self) -> bool:
        """Check if there is any cash currently reserved from stop-loss sales."""
        return self._state.total_reserved > 0
