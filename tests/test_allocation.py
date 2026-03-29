"""Tests for equal-weight portfolio allocation calculator."""

import pytest

from src.strategy.allocation import (
    AllocationResult,
    PositionTarget,
    calculate_equal_weight_allocation,
    calculate_exit_positions,
    DEFAULT_CASH_BUFFER_PCT,
    MIN_POSITION_DOLLARS,
    FRACTIONAL_SHARE_PRECISION,
    _round_shares,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _top10_symbols() -> list[str]:
    return ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "JPM", "V", "UNH"]


def _prices_for(symbols: list[str], price: float = 150.0) -> dict[str, float]:
    return {s: price for s in symbols}


def _uniform_prices() -> dict[str, float]:
    """Prices for top 10 all at $150."""
    return _prices_for(_top10_symbols(), 150.0)


def _varied_prices() -> dict[str, float]:
    """Realistic varied prices for top 10."""
    return {
        "AAPL": 185.50, "MSFT": 415.20, "GOOGL": 175.30,
        "AMZN": 195.80, "TSLA": 175.60, "NVDA": 875.40,
        "META": 505.10, "JPM": 198.70, "V": 282.50, "UNH": 527.30,
    }


# ---------------------------------------------------------------------------
# Tests: Basic equal-weight allocation
# ---------------------------------------------------------------------------

class TestBasicAllocation:
    """Core equal-weight allocation functionality."""

    def test_ten_stocks_equal_weight(self):
        """10 stocks should each get 10% of investable capital."""
        symbols = _top10_symbols()
        prices = _uniform_prices()
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=3700.0,
            current_prices=prices,
        )
        assert result.num_positions == 10
        assert result.target_weight_per_stock == pytest.approx(0.1, abs=1e-6)

        # Each position should get ~$366.30 (3700 * 0.99 / 10)
        investable = 3700.0 * (1 - DEFAULT_CASH_BUFFER_PCT)
        per_stock = investable / 10
        for p in result.positions:
            assert p.target_dollars == pytest.approx(per_stock, abs=1.0)
            assert p.weight == pytest.approx(0.1, abs=1e-6)

    def test_target_dollar_amounts_sum_to_investable(self):
        """Sum of all target_dollars should approximately equal investable capital."""
        symbols = _top10_symbols()
        prices = _varied_prices()
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=3700.0,
            current_prices=prices,
        )
        total_allocated = sum(p.target_dollars for p in result.positions)
        # Should be close to investable (small rounding differences acceptable)
        assert total_allocated == pytest.approx(result.investable_capital, abs=5.0)

    def test_fractional_shares_computed(self):
        """Should compute fractional shares for precise equal weighting."""
        symbols = _top10_symbols()
        prices = _varied_prices()
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=3700.0,
            current_prices=prices,
        )
        for p in result.positions:
            assert p.target_shares > 0
            # Verify shares * price ≈ target_dollars
            assert p.target_shares * p.current_price == pytest.approx(
                p.target_dollars, abs=0.01
            )

    def test_fractional_precision(self):
        """Share quantities should respect fractional precision limit."""
        result = calculate_equal_weight_allocation(
            symbols=["NVDA"],
            total_capital=1000.0,
            current_prices={"NVDA": 875.40},
        )
        pos = result.positions[0]
        # Check that shares are rounded to FRACTIONAL_SHARE_PRECISION
        share_str = f"{pos.target_shares:.{FRACTIONAL_SHARE_PRECISION + 2}f}"
        decimal_part = share_str.split(".")[1]
        # All digits beyond precision should be zero
        assert decimal_part[FRACTIONAL_SHARE_PRECISION:] == "00"

    def test_capital_3700_realistic_prices(self):
        """$3,700 capital with realistic varied prices."""
        symbols = _top10_symbols()
        prices = _varied_prices()
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=3700.0,
            current_prices=prices,
        )
        assert result.total_capital == 3700.0
        assert result.cash_reserve == pytest.approx(37.0, abs=0.01)
        assert result.investable_capital == pytest.approx(3663.0, abs=0.01)
        assert result.num_positions == 10

        # Each position should be ~$366.30
        for p in result.positions:
            assert 360.0 < p.target_dollars < 370.0


# ---------------------------------------------------------------------------
# Tests: Cash buffer
# ---------------------------------------------------------------------------

class TestCashBuffer:
    """Cash buffer reservation."""

    def test_default_cash_buffer(self):
        """Default 1% cash buffer should be reserved."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=10000.0,
            current_prices={"AAPL": 150.0},
        )
        assert result.cash_reserve == pytest.approx(100.0, abs=0.01)
        assert result.investable_capital == pytest.approx(9900.0, abs=0.01)

    def test_zero_cash_buffer(self):
        """Zero buffer should invest all capital."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=10000.0,
            current_prices={"AAPL": 150.0},
            cash_buffer_pct=0.0,
        )
        assert result.cash_reserve == 0.0
        assert result.investable_capital == 10000.0

    def test_custom_cash_buffer(self):
        """Custom 5% buffer."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=10000.0,
            current_prices={"AAPL": 150.0},
            cash_buffer_pct=0.05,
        )
        assert result.cash_reserve == pytest.approx(500.0, abs=0.01)
        assert result.investable_capital == pytest.approx(9500.0, abs=0.01)

    def test_cash_buffer_capped_at_50pct(self):
        """Buffer above 50% should be capped."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=10000.0,
            current_prices={"AAPL": 150.0},
            cash_buffer_pct=0.8,
        )
        assert result.cash_reserve == pytest.approx(5000.0, abs=0.01)

    def test_negative_cash_buffer_treated_as_zero(self):
        """Negative buffer should be treated as 0."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=10000.0,
            current_prices={"AAPL": 150.0},
            cash_buffer_pct=-0.1,
        )
        assert result.cash_reserve == 0.0


# ---------------------------------------------------------------------------
# Tests: Delta calculation (rebalancing)
# ---------------------------------------------------------------------------

class TestDeltaCalculation:
    """Delta computation for rebalancing from current holdings."""

    def test_fresh_allocation_all_buys(self):
        """With no current holdings, all positions should be buys."""
        symbols = _top10_symbols()
        prices = _uniform_prices()
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=3700.0,
            current_prices=prices,
        )
        for p in result.positions:
            assert p.side == "buy"
            assert p.delta_shares > 0
            assert p.delta_dollars > 0
            assert p.current_shares == 0.0

    def test_already_at_target_is_hold(self):
        """If current holdings match target, delta should be ~0 (hold)."""
        symbols = ["AAPL"]
        prices = {"AAPL": 100.0}
        # With $1000, 1% buffer, investable = $990
        # Target: 990/100 = 9.9 shares
        holdings = {"AAPL": 9.9}
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=1000.0,
            current_prices=prices,
            current_holdings=holdings,
        )
        pos = result.positions[0]
        assert pos.side == "hold"
        assert abs(pos.delta_shares) < 1e-6

    def test_overweight_position_sells(self):
        """Position above target weight should generate a sell."""
        symbols = ["AAPL", "MSFT"]
        prices = {"AAPL": 100.0, "MSFT": 100.0}
        # With $1000, 1% buffer, investable = $990, per stock = $495
        # Target shares each: 4.95
        holdings = {"AAPL": 8.0, "MSFT": 2.0}  # AAPL overweight, MSFT underweight
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=1000.0,
            current_prices=prices,
            current_holdings=holdings,
        )
        aapl = next(p for p in result.positions if p.symbol == "AAPL")
        msft = next(p for p in result.positions if p.symbol == "MSFT")

        assert aapl.side == "sell"
        assert aapl.delta_shares < 0
        assert msft.side == "buy"
        assert msft.delta_shares > 0

    def test_delta_dollars_consistent_with_shares(self):
        """delta_dollars should equal delta_shares * price."""
        symbols = _top10_symbols()[:5]
        prices = {s: 100.0 + i * 50 for i, s in enumerate(symbols)}
        holdings = {symbols[0]: 5.0, symbols[2]: 3.0}
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=5000.0,
            current_prices=prices,
            current_holdings=holdings,
        )
        for p in result.positions:
            expected = round(p.delta_shares * p.current_price, 2)
            assert p.delta_dollars == pytest.approx(expected, abs=0.02)

    def test_sells_before_buys_ordering(self):
        """sells_before_buys should list sells first, then buys."""
        symbols = ["A", "B", "C"]
        prices = {"A": 100.0, "B": 100.0, "C": 100.0}
        holdings = {"A": 10.0, "B": 0.0, "C": 0.0}  # A overweight
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=1000.0,
            current_prices=prices,
            current_holdings=holdings,
        )
        ordered = result.sells_before_buys
        # First should be sells, then buys
        found_buy = False
        for p in ordered:
            if p.side == "buy":
                found_buy = True
            if p.side == "sell" and found_buy:
                pytest.fail("Found sell after buy in sells_before_buys")


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge cases and error handling."""

    def test_empty_symbols_list(self):
        """Empty symbol list should return empty allocation."""
        result = calculate_equal_weight_allocation(
            symbols=[],
            total_capital=3700.0,
            current_prices={},
        )
        assert result.num_positions == 0
        assert result.positions == []
        assert result.total_capital == 3700.0

    def test_zero_capital(self):
        """Zero capital should return empty allocation."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=0.0,
            current_prices={"AAPL": 150.0},
        )
        assert result.num_positions == 0
        assert result.positions == []

    def test_negative_capital(self):
        """Negative capital should return empty allocation."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=-1000.0,
            current_prices={"AAPL": 150.0},
        )
        assert result.num_positions == 0

    def test_missing_price_skipped(self):
        """Symbols without prices should be skipped."""
        symbols = ["AAPL", "MSFT", "MISSING"]
        prices = {"AAPL": 150.0, "MSFT": 400.0}
        result = calculate_equal_weight_allocation(
            symbols=symbols,
            total_capital=3700.0,
            current_prices=prices,
        )
        assert result.num_positions == 2
        assert "MISSING" in result.skipped_symbols
        # Weight should adjust to 1/2
        assert result.target_weight_per_stock == pytest.approx(0.5, abs=1e-6)

    def test_zero_price_skipped(self):
        """Symbols with zero price should be skipped."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL", "BAD"],
            total_capital=1000.0,
            current_prices={"AAPL": 150.0, "BAD": 0.0},
        )
        assert result.num_positions == 1
        assert "BAD" in result.skipped_symbols

    def test_negative_price_skipped(self):
        """Symbols with negative price should be skipped."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL", "NEG"],
            total_capital=1000.0,
            current_prices={"AAPL": 150.0, "NEG": -10.0},
        )
        assert result.num_positions == 1
        assert "NEG" in result.skipped_symbols

    def test_none_price_skipped(self):
        """Symbols with None price should be skipped."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL", "NONE"],
            total_capital=1000.0,
            current_prices={"AAPL": 150.0, "NONE": None},
        )
        assert result.num_positions == 1
        assert "NONE" in result.skipped_symbols

    def test_all_prices_invalid(self):
        """All invalid prices should return empty allocation."""
        result = calculate_equal_weight_allocation(
            symbols=["A", "B"],
            total_capital=1000.0,
            current_prices={"A": 0.0, "B": -1.0},
        )
        assert result.num_positions == 0
        assert result.positions == []
        assert len(result.skipped_symbols) == 2

    def test_single_stock(self):
        """Should work with a single stock (100% allocation)."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=1000.0,
            current_prices={"AAPL": 150.0},
        )
        assert result.num_positions == 1
        assert result.target_weight_per_stock == pytest.approx(1.0, abs=1e-6)
        assert result.positions[0].target_dollars == pytest.approx(990.0, abs=1.0)

    def test_very_expensive_stock(self):
        """Expensive stock should get fractional shares."""
        result = calculate_equal_weight_allocation(
            symbols=["BRK.A"],
            total_capital=3700.0,
            current_prices={"BRK.A": 620000.0},
            cash_buffer_pct=0.0,
        )
        pos = result.positions[0]
        assert pos.target_shares < 1.0
        assert pos.target_shares > 0.0
        assert pos.target_shares == pytest.approx(3700.0 / 620000.0, abs=1e-6)

    def test_very_cheap_stock(self):
        """Cheap stock should get many shares."""
        result = calculate_equal_weight_allocation(
            symbols=["PENNY"],
            total_capital=3700.0,
            current_prices={"PENNY": 0.50},
            cash_buffer_pct=0.0,
        )
        pos = result.positions[0]
        assert pos.target_shares == pytest.approx(7400.0, abs=1.0)

    def test_none_holdings_treated_as_empty(self):
        """None current_holdings should be treated as no holdings."""
        result = calculate_equal_weight_allocation(
            symbols=["AAPL"],
            total_capital=1000.0,
            current_prices={"AAPL": 100.0},
            current_holdings=None,
        )
        assert result.positions[0].current_shares == 0.0
        assert result.positions[0].side == "buy"


# ---------------------------------------------------------------------------
# Tests: Exit positions (for dropped stocks during rebalancing)
# ---------------------------------------------------------------------------

class TestExitPositions:
    """Full exit calculations for stocks dropped from momentum top-N."""

    def test_basic_exit(self):
        """Should create sell order for full position."""
        exits = calculate_exit_positions(
            symbols_to_exit=["OLD1", "OLD2"],
            current_prices={"OLD1": 100.0, "OLD2": 200.0},
            current_holdings={"OLD1": 5.0, "OLD2": 3.5},
        )
        assert len(exits) == 2

        old1 = next(e for e in exits if e.symbol == "OLD1")
        assert old1.target_shares == 0.0
        assert old1.delta_shares == pytest.approx(-5.0)
        assert old1.delta_dollars == pytest.approx(-500.0)
        assert old1.side == "sell"

        old2 = next(e for e in exits if e.symbol == "OLD2")
        assert old2.target_shares == 0.0
        assert old2.delta_shares == pytest.approx(-3.5)

    def test_exit_skips_zero_holdings(self):
        """Should skip symbols with no current holdings."""
        exits = calculate_exit_positions(
            symbols_to_exit=["HAS", "NONE"],
            current_prices={"HAS": 100.0, "NONE": 100.0},
            current_holdings={"HAS": 10.0, "NONE": 0.0},
        )
        assert len(exits) == 1
        assert exits[0].symbol == "HAS"

    def test_exit_empty_list(self):
        """Empty exit list should return empty."""
        exits = calculate_exit_positions(
            symbols_to_exit=[],
            current_prices={},
            current_holdings={},
        )
        assert exits == []


# ---------------------------------------------------------------------------
# Tests: PositionTarget properties
# ---------------------------------------------------------------------------

class TestPositionTargetProperties:
    """PositionTarget dataclass properties."""

    def test_buy_side(self):
        pt = PositionTarget(symbol="A", target_shares=10.0, target_dollars=1000.0, delta_shares=5.0)
        assert pt.side == "buy"
        assert pt.abs_delta_shares == 5.0

    def test_sell_side(self):
        pt = PositionTarget(symbol="A", target_shares=5.0, target_dollars=500.0, delta_shares=-3.0)
        assert pt.side == "sell"
        assert pt.abs_delta_shares == 3.0

    def test_hold_side(self):
        pt = PositionTarget(symbol="A", target_shares=10.0, target_dollars=1000.0, delta_shares=0.0)
        assert pt.side == "hold"

    def test_tiny_delta_is_hold(self):
        """Very small deltas should be treated as hold."""
        pt = PositionTarget(symbol="A", target_shares=10.0, target_dollars=1000.0, delta_shares=1e-10)
        assert pt.side == "hold"


# ---------------------------------------------------------------------------
# Tests: AllocationResult properties
# ---------------------------------------------------------------------------

class TestAllocationResultProperties:
    def test_positions_to_buy_sell_hold(self):
        result = AllocationResult(positions=[
            PositionTarget(symbol="BUY", target_shares=10, target_dollars=1000, delta_shares=5.0),
            PositionTarget(symbol="SELL", target_shares=5, target_dollars=500, delta_shares=-3.0),
            PositionTarget(symbol="HOLD", target_shares=7, target_dollars=700, delta_shares=0.0),
        ])
        assert len(result.positions_to_buy) == 1
        assert result.positions_to_buy[0].symbol == "BUY"
        assert len(result.positions_to_sell) == 1
        assert result.positions_to_sell[0].symbol == "SELL"
        assert len(result.positions_to_hold) == 1
        assert result.positions_to_hold[0].symbol == "HOLD"


# ---------------------------------------------------------------------------
# Tests: round_shares helper
# ---------------------------------------------------------------------------

class TestRoundShares:
    def test_rounds_to_precision(self):
        assert _round_shares(1.123456789) == 1.123457

    def test_preserves_whole_numbers(self):
        assert _round_shares(10.0) == 10.0

    def test_small_fractional(self):
        assert _round_shares(0.005963) == 0.005963
