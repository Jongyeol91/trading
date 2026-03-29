"""Portfolio holdings endpoint — returns current positions from Alpaca.

Fetches positions, account info, and calculates percentage weights
for each holding relative to total portfolio equity.
"""

import logging
import os
from datetime import datetime

from src.api.schemas import PortfolioHoldingsResponse, PositionResponse

logger = logging.getLogger(__name__)


def _get_trading_client(paper: bool = True):
    """Create an Alpaca TradingClient from environment variables."""
    api_key = os.environ.get("ALPACA_API_KEY", "")
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "")

    if not api_key or not secret_key:
        raise ValueError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables must be set"
        )

    from alpaca.trading.client import TradingClient

    return TradingClient(api_key, secret_key, paper=paper)


def get_portfolio_holdings(
    client=None,
    paper: bool = True,
) -> PortfolioHoldingsResponse:
    """Fetch current portfolio holdings and weights from Alpaca.

    Retrieves all open positions and the account summary, then calculates
    the percentage weight of each position relative to total equity.

    Args:
        client: Optional pre-created TradingClient (for testing).
        paper: If True, use paper trading endpoint.

    Returns:
        PortfolioHoldingsResponse with positions, weights, and account summary.
    """
    if client is None:
        client = _get_trading_client(paper)

    # Fetch account info
    account = client.get_account()
    total_equity = float(account.equity)
    cash = float(account.cash)

    # Fetch all open positions
    alpaca_positions = client.get_all_positions()

    positions = []
    total_market_value = 0.0

    for pos in alpaca_positions:
        market_value = float(pos.market_value)
        total_market_value += abs(market_value)

        current_price = float(pos.current_price)
        shares = float(pos.qty)
        avg_entry = float(pos.avg_entry_price)
        unrealized_pl = float(pos.unrealized_pl)
        cost_basis = shares * avg_entry

        unrealized_pnl_pct = (
            (unrealized_pl / cost_basis * 100.0) if cost_basis != 0 else 0.0
        )

        # Weight as percentage of total equity
        weight_pct = (
            (abs(market_value) / total_equity * 100.0) if total_equity > 0 else 0.0
        )

        positions.append(
            PositionResponse(
                symbol=pos.symbol,
                shares=shares,
                current_price=current_price,
                market_value=market_value,
                weight_pct=round(weight_pct, 2),
                purchase_price=avg_entry,
                unrealized_pnl=round(unrealized_pl, 2),
                unrealized_pnl_pct=round(unrealized_pnl_pct, 2),
            )
        )

    # Sort by weight descending
    positions.sort(key=lambda p: p.weight_pct, reverse=True)

    return PortfolioHoldingsResponse(
        positions=positions,
        total_equity=round(total_equity, 2),
        total_market_value=round(total_market_value, 2),
        cash=round(cash, 2),
        position_count=len(positions),
        timestamp=datetime.now(),
        is_paper=paper,
        data_source="alpaca",
    )
