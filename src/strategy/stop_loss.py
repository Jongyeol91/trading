"""Stop-loss monitoring for individual positions.

Checks daily closing prices against purchase prices and identifies positions
that have breached the configurable stop-loss threshold (default -15%).

Usage:
    positions = get_current_positions(...)  # from Alpaca or local state
    breaches = check_stop_losses(positions, current_prices)
    for b in breaches:
        print(f"{b.symbol} breached: {b.loss_pct:.1%} loss")

Design decisions:
- Uses daily close prices only (not intraday) per system spec
- Purchase price = cost_basis / qty (average cost basis from Alpaca)
- Threshold is configurable but defaults to -15%
- Returns structured results for downstream execution and logging
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List

logger = logging.getLogger(__name__)

# Default stop-loss threshold: -15% from purchase price
DEFAULT_STOP_LOSS_PCT = -0.15


@dataclass
class Position:
    """Represents a current portfolio position with cost basis."""

    symbol: str
    shares: float
    purchase_price: float  # Average cost basis per share
    current_price: float = 0.0

    @property
    def market_value(self) -> float:
        return round(self.shares * self.current_price, 2)

    @property
    def cost_basis(self) -> float:
        return round(self.shares * self.purchase_price, 2)

    @property
    def unrealized_pnl(self) -> float:
        return round(self.market_value - self.cost_basis, 2)

    @property
    def unrealized_pnl_pct(self) -> float:
        if self.purchase_price <= 0:
            return 0.0
        return (self.current_price - self.purchase_price) / self.purchase_price


@dataclass
class StopLossBreachResult:
    """Result for a single position that breached the stop-loss threshold."""

    symbol: str
    shares: float
    purchase_price: float
    current_price: float
    loss_pct: float
    threshold_pct: float
    market_value: float
    unrealized_loss: float
    checked_at: str  # ISO timestamp

    @property
    def should_sell(self) -> bool:
        """Whether this position should be sold (always True for breaches)."""
        return True


@dataclass
class StopLossCheckResult:
    """Result of a stop-loss check across all positions."""

    breaches: List[StopLossBreachResult]
    checked_positions: int
    skipped_positions: int
    threshold_pct: float
    checked_at: str

    @property
    def has_breaches(self) -> bool:
        return len(self.breaches) > 0

    @property
    def breach_count(self) -> int:
        return len(self.breaches)

    @property
    def breach_symbols(self) -> List[str]:
        return [b.symbol for b in self.breaches]

    @property
    def total_breach_value(self) -> float:
        """Total market value of positions that need to be sold."""
        return round(sum(b.market_value for b in self.breaches), 2)


def check_stop_losses(
    positions: List[Position],
    current_prices: Dict[str, float],
    threshold_pct: float = DEFAULT_STOP_LOSS_PCT,
) -> StopLossCheckResult:
    """Check all positions against the stop-loss threshold using daily close prices.

    Compares each position's current closing price against its average purchase
    price. If the loss exceeds the threshold, the position is flagged for exit.

    Args:
        positions: List of current portfolio positions with cost basis info.
        current_prices: Dict mapping symbol -> latest daily close price.
            These should be end-of-day closing prices (not intraday).
        threshold_pct: Stop-loss threshold as a negative fraction (default -0.15 = -15%).
            Must be negative. Values like -0.10 = -10%, -0.20 = -20%.

    Returns:
        StopLossCheckResult with list of breaches and summary stats.

    Raises:
        ValueError: If threshold_pct is not negative.
    """
    if threshold_pct >= 0:
        raise ValueError(
            f"Stop-loss threshold must be negative, got {threshold_pct}. "
            "Use -0.15 for -15%."
        )

    now = datetime.now().isoformat()
    breaches: List[StopLossBreachResult] = []
    skipped = 0

    for pos in positions:
        # Skip positions with no shares
        if pos.shares <= 0:
            skipped += 1
            logger.debug("Skipping %s: no shares held", pos.symbol)
            continue

        # Skip positions with invalid purchase price
        if pos.purchase_price <= 0:
            skipped += 1
            logger.warning(
                "Skipping %s: invalid purchase price (%.4f)",
                pos.symbol,
                pos.purchase_price,
            )
            continue

        # Get current daily close price
        close_price = current_prices.get(pos.symbol)
        if close_price is None or close_price <= 0:
            skipped += 1
            logger.warning(
                "Skipping %s: no valid close price available", pos.symbol
            )
            continue

        # Update position with current price for calculation
        pos.current_price = close_price

        # Calculate percentage change from purchase price
        loss_pct = (close_price - pos.purchase_price) / pos.purchase_price

        logger.debug(
            "Stop-loss check: %s | purchase=%.2f close=%.2f change=%.2f%%",
            pos.symbol,
            pos.purchase_price,
            close_price,
            loss_pct * 100,
        )

        # Check if loss exceeds threshold
        if loss_pct <= threshold_pct:
            breach = StopLossBreachResult(
                symbol=pos.symbol,
                shares=pos.shares,
                purchase_price=pos.purchase_price,
                current_price=close_price,
                loss_pct=round(loss_pct, 6),
                threshold_pct=threshold_pct,
                market_value=round(pos.shares * close_price, 2),
                unrealized_loss=round(
                    pos.shares * (close_price - pos.purchase_price), 2
                ),
                checked_at=now,
            )
            breaches.append(breach)
            logger.warning(
                "STOP-LOSS BREACH: %s | loss=%.2f%% (threshold=%.2f%%) | "
                "purchase=$%.2f -> close=$%.2f | unrealized=$%.2f",
                pos.symbol,
                loss_pct * 100,
                threshold_pct * 100,
                pos.purchase_price,
                close_price,
                breach.unrealized_loss,
            )

    checked = len(positions) - skipped

    result = StopLossCheckResult(
        breaches=breaches,
        checked_positions=checked,
        skipped_positions=skipped,
        threshold_pct=threshold_pct,
        checked_at=now,
    )

    logger.info(
        "Stop-loss check complete: %d positions checked, %d breaches found "
        "(threshold=%.0f%%)",
        checked,
        len(breaches),
        threshold_pct * 100,
    )

    return result


def build_positions_from_alpaca(
    alpaca_positions: List[Dict],
) -> List[Position]:
    """Convert Alpaca position data to our Position objects.

    Args:
        alpaca_positions: List of position dicts from Alpaca API.
            Each dict should have: symbol, qty, avg_entry_price, current_price.

    Returns:
        List of Position objects with cost basis information.
    """
    positions = []
    for ap in alpaca_positions:
        try:
            symbol = ap.get("symbol", "")
            shares = float(ap.get("qty", 0))
            purchase_price = float(ap.get("avg_entry_price", 0))
            current_price = float(ap.get("current_price", 0))

            if not symbol or shares <= 0:
                continue

            positions.append(
                Position(
                    symbol=symbol,
                    shares=shares,
                    purchase_price=purchase_price,
                    current_price=current_price,
                )
            )
        except (ValueError, TypeError) as e:
            logger.warning("Failed to parse Alpaca position: %s — %s", ap, e)

    return positions
