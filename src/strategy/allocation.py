"""Equal-weight portfolio allocation calculator.

Takes a list of top momentum stocks and total portfolio value, then computes
target dollar amounts and fractional share quantities for each position.

Key features:
- Equal-weight allocation across N stocks (typically 10)
- Fractional share support for precise equal weighting
- Cash buffer reservation (configurable, default 1%)
- Delta calculation for rebalancing (buy/sell differences from current holdings)
- Minimum position size enforcement
- Handles missing/zero prices gracefully
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Minimum position value to avoid dust orders
MIN_POSITION_DOLLARS = 1.00

# Default cash buffer as fraction of total capital (1%)
DEFAULT_CASH_BUFFER_PCT = 0.01

# Maximum fractional share decimal places (Alpaca supports up to 9)
FRACTIONAL_SHARE_PRECISION = 6


@dataclass
class PositionTarget:
    """Target position for a single stock."""

    symbol: str
    target_shares: float
    target_dollars: float
    current_shares: float = 0.0
    current_dollars: float = 0.0
    current_price: float = 0.0
    delta_shares: float = 0.0
    delta_dollars: float = 0.0
    weight: float = 0.0

    @property
    def side(self) -> str:
        """Order side needed to reach target: 'buy', 'sell', or 'hold'."""
        if self.delta_shares > 1e-8:
            return "buy"
        elif self.delta_shares < -1e-8:
            return "sell"
        return "hold"

    @property
    def abs_delta_shares(self) -> float:
        return abs(self.delta_shares)

    @property
    def abs_delta_dollars(self) -> float:
        return abs(self.delta_dollars)


@dataclass
class AllocationResult:
    """Result of allocation calculation."""

    positions: List[PositionTarget] = field(default_factory=list)
    total_capital: float = 0.0
    investable_capital: float = 0.0
    allocated_capital: float = 0.0
    cash_reserve: float = 0.0
    unallocated: float = 0.0
    num_positions: int = 0
    target_weight_per_stock: float = 0.0
    skipped_symbols: List[str] = field(default_factory=list)

    @property
    def positions_to_buy(self) -> List[PositionTarget]:
        """Positions that need buying (new or increasing)."""
        return [p for p in self.positions if p.side == "buy"]

    @property
    def positions_to_sell(self) -> List[PositionTarget]:
        """Positions that need selling (reducing or exiting)."""
        return [p for p in self.positions if p.side == "sell"]

    @property
    def positions_to_hold(self) -> List[PositionTarget]:
        """Positions at target (no action needed)."""
        return [p for p in self.positions if p.side == "hold"]

    @property
    def sells_before_buys(self) -> List[PositionTarget]:
        """All positions ordered: sells first, then buys. For execution ordering."""
        sells = sorted(self.positions_to_sell, key=lambda p: p.delta_dollars)
        buys = sorted(self.positions_to_buy, key=lambda p: p.delta_dollars, reverse=True)
        return sells + buys


def calculate_equal_weight_allocation(
    symbols: List[str],
    total_capital: float,
    current_prices: Dict[str, float],
    current_holdings: Optional[Dict[str, float]] = None,
    cash_buffer_pct: float = DEFAULT_CASH_BUFFER_PCT,
) -> AllocationResult:
    """Calculate equal-weight allocation across symbols.

    Given a list of stock symbols (typically top 10 momentum picks),
    the total portfolio value, and current market prices, compute the
    target number of fractional shares and dollar amount for each position.

    Args:
        symbols: List of stock symbols to allocate across.
        total_capital: Total portfolio value in USD (cash + positions).
        current_prices: Dict mapping symbol -> current price per share.
        current_holdings: Optional dict mapping symbol -> current shares held.
            If None, assumes no existing positions (fresh allocation).
        cash_buffer_pct: Fraction of capital to reserve as cash (default 1%).

    Returns:
        AllocationResult with computed targets for each position.
    """
    if not symbols or total_capital <= 0:
        return AllocationResult(
            total_capital=total_capital,
            investable_capital=0.0,
            cash_reserve=0.0,
            unallocated=total_capital,
        )

    # Validate cash buffer
    cash_buffer_pct = max(0.0, min(cash_buffer_pct, 0.5))

    # Reserve cash buffer
    cash_reserve = round(total_capital * cash_buffer_pct, 2)
    investable_capital = total_capital - cash_reserve

    # Filter symbols with valid prices
    valid_symbols = []
    skipped = []
    for symbol in symbols:
        price = current_prices.get(symbol, 0)
        if price is None or price <= 0:
            skipped.append(symbol)
            logger.warning(
                "Skipping %s: invalid price (%s)", symbol, price,
            )
        else:
            valid_symbols.append(symbol)

    if not valid_symbols:
        return AllocationResult(
            total_capital=total_capital,
            investable_capital=investable_capital,
            cash_reserve=cash_reserve,
            unallocated=investable_capital,
            skipped_symbols=skipped,
        )

    # Equal weight per stock
    n = len(valid_symbols)
    per_stock_dollars = investable_capital / n
    target_weight = 1.0 / n
    holdings = current_holdings or {}

    positions = []
    allocated = 0.0

    for symbol in valid_symbols:
        price = current_prices[symbol]
        target_shares = _round_shares(per_stock_dollars / price)
        # Recalculate target_dollars from shares * price to match actual allocation
        target_dollars = round(target_shares * price, 2)

        current_shares = holdings.get(symbol, 0.0)
        current_dollars = round(current_shares * price, 2)

        delta_shares = _round_shares(target_shares - current_shares)
        delta_dollars = round(delta_shares * price, 2)

        # Skip dust positions
        if target_dollars < MIN_POSITION_DOLLARS:
            skipped.append(symbol)
            logger.info(
                "Skipping %s: target $%.2f below minimum $%.2f",
                symbol, target_dollars, MIN_POSITION_DOLLARS,
            )
            continue

        positions.append(
            PositionTarget(
                symbol=symbol,
                target_shares=target_shares,
                target_dollars=target_dollars,
                current_shares=current_shares,
                current_dollars=current_dollars,
                current_price=price,
                delta_shares=delta_shares,
                delta_dollars=delta_dollars,
                weight=target_weight,
            )
        )
        allocated += target_dollars

    allocated = round(allocated, 2)
    unallocated = round(investable_capital - allocated, 2)

    result = AllocationResult(
        positions=positions,
        total_capital=total_capital,
        investable_capital=round(investable_capital, 2),
        allocated_capital=allocated,
        cash_reserve=cash_reserve,
        unallocated=unallocated,
        num_positions=len(positions),
        target_weight_per_stock=round(target_weight, 6),
        skipped_symbols=skipped,
    )

    logger.info(
        "Allocation: $%.2f total, $%.2f investable, $%.2f allocated across %d positions, "
        "$%.2f cash reserve, $%.2f unallocated",
        total_capital, investable_capital, allocated, len(positions),
        cash_reserve, unallocated,
    )

    return result


def calculate_exit_positions(
    symbols_to_exit: List[str],
    current_prices: Dict[str, float],
    current_holdings: Dict[str, float],
) -> List[PositionTarget]:
    """Calculate sell orders to fully exit positions not in the new target list.

    During rebalancing, stocks dropped from the momentum top-N need to be
    sold entirely. This function computes those sell orders.

    Args:
        symbols_to_exit: Symbols to sell entirely.
        current_prices: Current price per share for each symbol.
        current_holdings: Current shares held for each symbol.

    Returns:
        List of PositionTarget objects with target_shares=0 (full exit).
    """
    exits = []
    for symbol in symbols_to_exit:
        shares = current_holdings.get(symbol, 0.0)
        price = current_prices.get(symbol, 0.0)
        if shares <= 0:
            continue

        current_dollars = round(shares * price, 2)
        exits.append(
            PositionTarget(
                symbol=symbol,
                target_shares=0.0,
                target_dollars=0.0,
                current_shares=shares,
                current_dollars=current_dollars,
                current_price=price,
                delta_shares=_round_shares(-shares),
                delta_dollars=round(-shares * price, 2),
                weight=0.0,
            )
        )

    return exits


def _round_shares(shares: float) -> float:
    """Round share quantity to supported fractional precision."""
    return round(shares, FRACTIONAL_SHARE_PRECISION)
