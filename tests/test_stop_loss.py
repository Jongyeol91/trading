"""Tests for stop-loss monitoring function."""

import pytest
from src.strategy.stop_loss import (
    Position,
    StopLossBreachResult,
    StopLossCheckResult,
    check_stop_losses,
    build_positions_from_alpaca,
    DEFAULT_STOP_LOSS_PCT,
)


# --- Position dataclass tests ---

class TestPosition:
    def test_market_value(self):
        pos = Position(symbol="AAPL", shares=10.0, purchase_price=150.0, current_price=160.0)
        assert pos.market_value == 1600.0

    def test_cost_basis(self):
        pos = Position(symbol="AAPL", shares=10.0, purchase_price=150.0)
        assert pos.cost_basis == 1500.0

    def test_unrealized_pnl_profit(self):
        pos = Position(symbol="AAPL", shares=10.0, purchase_price=150.0, current_price=160.0)
        assert pos.unrealized_pnl == 100.0

    def test_unrealized_pnl_loss(self):
        pos = Position(symbol="AAPL", shares=10.0, purchase_price=150.0, current_price=120.0)
        assert pos.unrealized_pnl == -300.0

    def test_unrealized_pnl_pct(self):
        pos = Position(symbol="AAPL", shares=10.0, purchase_price=100.0, current_price=85.0)
        assert pos.unrealized_pnl_pct == pytest.approx(-0.15)

    def test_unrealized_pnl_pct_zero_purchase(self):
        pos = Position(symbol="AAPL", shares=10.0, purchase_price=0.0, current_price=85.0)
        assert pos.unrealized_pnl_pct == 0.0

    def test_fractional_shares(self):
        pos = Position(symbol="AAPL", shares=0.123456, purchase_price=150.0, current_price=160.0)
        assert pos.market_value == pytest.approx(19.75, abs=0.01)


# --- check_stop_losses core logic ---

class TestCheckStopLosses:
    def test_no_positions(self):
        result = check_stop_losses([], {})
        assert result.has_breaches is False
        assert result.checked_positions == 0
        assert result.breach_count == 0

    def test_no_breach_healthy_positions(self):
        """Positions above threshold should not trigger."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=150.0),
            Position(symbol="MSFT", shares=5.0, purchase_price=300.0),
        ]
        prices = {"AAPL": 145.0, "MSFT": 290.0}  # ~3% loss each, within threshold
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is False
        assert result.checked_positions == 2

    def test_breach_at_exactly_threshold(self):
        """Position at exactly -15% should trigger (<=)."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        # 100 * (1 - 0.15) = 85.0
        prices = {"AAPL": 85.0}
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is True
        assert result.breach_count == 1
        assert result.breaches[0].symbol == "AAPL"
        assert result.breaches[0].loss_pct == pytest.approx(-0.15)

    def test_breach_below_threshold(self):
        """Position with >15% loss should trigger."""
        positions = [
            Position(symbol="TSLA", shares=2.5, purchase_price=200.0),
        ]
        prices = {"TSLA": 160.0}  # -20%
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is True
        assert result.breaches[0].loss_pct == pytest.approx(-0.20)
        assert result.breaches[0].unrealized_loss == pytest.approx(-100.0)
        assert result.breaches[0].market_value == pytest.approx(400.0)

    def test_mixed_breach_and_healthy(self):
        """Some positions breach, others don't."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),  # will breach
            Position(symbol="MSFT", shares=5.0, purchase_price=300.0),   # healthy
            Position(symbol="TSLA", shares=3.0, purchase_price=200.0),   # will breach
        ]
        prices = {"AAPL": 80.0, "MSFT": 295.0, "TSLA": 150.0}
        result = check_stop_losses(positions, prices)
        assert result.breach_count == 2
        assert set(result.breach_symbols) == {"AAPL", "TSLA"}
        assert result.checked_positions == 3

    def test_custom_threshold(self):
        """Custom threshold (-10%) should trigger at different level."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 88.0}  # -12% loss
        # Should NOT breach at default -15%
        result_default = check_stop_losses(positions, prices)
        assert result_default.has_breaches is False

        # Should breach at -10%
        result_custom = check_stop_losses(positions, prices, threshold_pct=-0.10)
        assert result_custom.has_breaches is True
        assert result_custom.breaches[0].threshold_pct == -0.10

    def test_invalid_threshold_positive(self):
        """Positive threshold should raise ValueError."""
        with pytest.raises(ValueError, match="must be negative"):
            check_stop_losses([], {}, threshold_pct=0.15)

    def test_invalid_threshold_zero(self):
        """Zero threshold should raise ValueError."""
        with pytest.raises(ValueError, match="must be negative"):
            check_stop_losses([], {}, threshold_pct=0.0)

    def test_skip_zero_shares(self):
        """Positions with zero shares should be skipped."""
        positions = [
            Position(symbol="AAPL", shares=0.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 50.0}
        result = check_stop_losses(positions, prices)
        assert result.checked_positions == 0
        assert result.skipped_positions == 1

    def test_skip_invalid_purchase_price(self):
        """Positions with zero/negative purchase price should be skipped."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=0.0),
            Position(symbol="MSFT", shares=5.0, purchase_price=-10.0),
        ]
        prices = {"AAPL": 50.0, "MSFT": 50.0}
        result = check_stop_losses(positions, prices)
        assert result.checked_positions == 0
        assert result.skipped_positions == 2

    def test_skip_missing_price(self):
        """Positions missing from current_prices should be skipped."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {}  # no price for AAPL
        result = check_stop_losses(positions, prices)
        assert result.checked_positions == 0
        assert result.skipped_positions == 1
        assert result.has_breaches is False

    def test_skip_zero_current_price(self):
        """Zero current price should be skipped."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 0.0}
        result = check_stop_losses(positions, prices)
        assert result.checked_positions == 0
        assert result.skipped_positions == 1

    def test_total_breach_value(self):
        """Total breach value sums market value of breached positions."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
            Position(symbol="TSLA", shares=5.0, purchase_price=200.0),
        ]
        prices = {"AAPL": 80.0, "TSLA": 160.0}  # both breach at -20%
        result = check_stop_losses(positions, prices)
        # AAPL: 10 * 80 = 800, TSLA: 5 * 160 = 800
        assert result.total_breach_value == 1600.0

    def test_breach_result_should_sell(self):
        """StopLossBreachResult.should_sell is always True."""
        positions = [Position(symbol="AAPL", shares=10.0, purchase_price=100.0)]
        prices = {"AAPL": 80.0}
        result = check_stop_losses(positions, prices)
        assert result.breaches[0].should_sell is True

    def test_position_current_price_updated(self):
        """check_stop_losses should update position.current_price."""
        pos = Position(symbol="AAPL", shares=10.0, purchase_price=100.0)
        prices = {"AAPL": 95.0}
        check_stop_losses([pos], prices)
        assert pos.current_price == 95.0

    def test_fractional_shares_breach(self):
        """Fractional share positions should work correctly."""
        positions = [
            Position(symbol="AAPL", shares=0.5, purchase_price=100.0),
        ]
        prices = {"AAPL": 80.0}  # -20%
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is True
        assert result.breaches[0].market_value == pytest.approx(40.0)
        assert result.breaches[0].unrealized_loss == pytest.approx(-10.0)

    def test_checked_at_is_set(self):
        """Result and breaches should have checked_at timestamps."""
        positions = [Position(symbol="AAPL", shares=10.0, purchase_price=100.0)]
        prices = {"AAPL": 80.0}
        result = check_stop_losses(positions, prices)
        assert result.checked_at is not None
        assert len(result.checked_at) > 0
        assert result.breaches[0].checked_at is not None

    def test_default_threshold_is_minus_15_pct(self):
        """Verify the default threshold constant."""
        assert DEFAULT_STOP_LOSS_PCT == -0.15


# --- build_positions_from_alpaca ---

class TestBuildPositionsFromAlpaca:
    def test_basic_conversion(self):
        alpaca_data = [
            {
                "symbol": "AAPL",
                "qty": "10.5",
                "avg_entry_price": "150.25",
                "current_price": "155.00",
            },
        ]
        positions = build_positions_from_alpaca(alpaca_data)
        assert len(positions) == 1
        assert positions[0].symbol == "AAPL"
        assert positions[0].shares == 10.5
        assert positions[0].purchase_price == 150.25
        assert positions[0].current_price == 155.0

    def test_multiple_positions(self):
        alpaca_data = [
            {"symbol": "AAPL", "qty": "10", "avg_entry_price": "150", "current_price": "155"},
            {"symbol": "MSFT", "qty": "5", "avg_entry_price": "300", "current_price": "310"},
        ]
        positions = build_positions_from_alpaca(alpaca_data)
        assert len(positions) == 2
        symbols = {p.symbol for p in positions}
        assert symbols == {"AAPL", "MSFT"}

    def test_skip_zero_qty(self):
        alpaca_data = [
            {"symbol": "AAPL", "qty": "0", "avg_entry_price": "150", "current_price": "155"},
        ]
        positions = build_positions_from_alpaca(alpaca_data)
        assert len(positions) == 0

    def test_skip_missing_symbol(self):
        alpaca_data = [
            {"qty": "10", "avg_entry_price": "150", "current_price": "155"},
        ]
        positions = build_positions_from_alpaca(alpaca_data)
        assert len(positions) == 0

    def test_handles_numeric_values(self):
        """Should handle both string and numeric values."""
        alpaca_data = [
            {"symbol": "AAPL", "qty": 10.5, "avg_entry_price": 150.25, "current_price": 155.0},
        ]
        positions = build_positions_from_alpaca(alpaca_data)
        assert len(positions) == 1
        assert positions[0].shares == 10.5

    def test_empty_list(self):
        positions = build_positions_from_alpaca([])
        assert len(positions) == 0

    def test_malformed_entry_skipped(self):
        """Malformed entries should be skipped without crashing."""
        alpaca_data = [
            {"symbol": "AAPL", "qty": "not_a_number", "avg_entry_price": "150"},
            {"symbol": "MSFT", "qty": "5", "avg_entry_price": "300", "current_price": "310"},
        ]
        positions = build_positions_from_alpaca(alpaca_data)
        assert len(positions) == 1
        assert positions[0].symbol == "MSFT"


# --- Edge case tests for stop-loss calculation ---

class TestStopLossEdgeCases:
    """Edge cases for stop-loss threshold calculation and boundary conditions."""

    def test_exact_threshold_boundary_triggers(self):
        """Loss at exactly -15.0% (the boundary) should trigger stop-loss."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        # Exactly -15%: 100 * 0.85 = 85.0
        prices = {"AAPL": 85.0}
        result = check_stop_losses(positions, prices, threshold_pct=-0.15)
        assert result.has_breaches is True
        assert result.breaches[0].loss_pct == pytest.approx(-0.15)

    def test_just_above_threshold_does_not_trigger(self):
        """Loss at -14.99% should NOT trigger -15% stop-loss."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        # -14.99%: price = 85.01
        prices = {"AAPL": 85.01}
        result = check_stop_losses(positions, prices, threshold_pct=-0.15)
        assert result.has_breaches is False

    def test_just_below_threshold_triggers(self):
        """Loss at -15.01% should trigger -15% stop-loss."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        # -15.01%: price = 84.99
        prices = {"AAPL": 84.99}
        result = check_stop_losses(positions, prices, threshold_pct=-0.15)
        assert result.has_breaches is True
        assert result.breaches[0].loss_pct < -0.15

    def test_exact_threshold_with_custom_10pct(self):
        """Exact -10% boundary with custom threshold."""
        positions = [
            Position(symbol="MSFT", shares=5.0, purchase_price=200.0),
        ]
        prices = {"MSFT": 180.0}  # exactly -10%
        result = check_stop_losses(positions, prices, threshold_pct=-0.10)
        assert result.has_breaches is True
        assert result.breaches[0].loss_pct == pytest.approx(-0.10)

    def test_exact_threshold_with_fractional_price(self):
        """Exact threshold hit with non-round purchase price and fractional shares."""
        positions = [
            Position(symbol="NVDA", shares=0.37, purchase_price=142.57),
        ]
        # Exactly -15%: 142.57 * 0.85 = 121.1845
        exact_threshold_price = 142.57 * 0.85
        prices = {"NVDA": exact_threshold_price}
        result = check_stop_losses(positions, prices, threshold_pct=-0.15)
        assert result.has_breaches is True
        assert result.breaches[0].loss_pct == pytest.approx(-0.15, abs=1e-6)
        expected_value = round(0.37 * exact_threshold_price, 2)
        assert result.breaches[0].market_value == expected_value

    def test_already_sold_position_zero_shares(self):
        """Position with 0 shares (already sold) should be skipped, not trigger."""
        positions = [
            Position(symbol="AAPL", shares=0.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 50.0}  # massive drop, but 0 shares
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is False
        assert result.checked_positions == 0
        assert result.skipped_positions == 1

    def test_already_sold_position_negative_shares(self):
        """Position with negative shares (data anomaly) should be skipped."""
        positions = [
            Position(symbol="AAPL", shares=-5.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 50.0}
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is False
        assert result.skipped_positions == 1

    def test_mix_of_sold_and_held_positions(self):
        """Only held positions should be checked; sold (0 shares) skipped."""
        positions = [
            Position(symbol="AAPL", shares=0.0, purchase_price=100.0),   # already sold
            Position(symbol="MSFT", shares=5.0, purchase_price=300.0),   # held, safe
            Position(symbol="TSLA", shares=0.0, purchase_price=200.0),   # already sold
            Position(symbol="NVDA", shares=3.0, purchase_price=100.0),   # held, breaches
        ]
        prices = {"AAPL": 50.0, "MSFT": 290.0, "TSLA": 50.0, "NVDA": 80.0}
        result = check_stop_losses(positions, prices)
        assert result.checked_positions == 2  # only MSFT and NVDA
        assert result.skipped_positions == 2  # AAPL and TSLA
        assert result.breach_count == 1  # only NVDA
        assert result.breach_symbols == ["NVDA"]

    def test_near_zero_loss_no_trigger(self):
        """Tiny price change should not trigger."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 99.99}
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is False

    def test_price_increase_no_trigger(self):
        """Price increase (positive change) should never trigger stop-loss."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 200.0}  # +100%
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is False

    def test_catastrophic_loss_triggers(self):
        """Near-total loss (-99%) should trigger."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 1.0}  # -99%
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is True
        assert result.breaches[0].loss_pct == pytest.approx(-0.99)

    def test_negative_current_price_skipped(self):
        """Negative current price (data error) should be skipped."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": -5.0}
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is False
        assert result.skipped_positions == 1

    def test_very_small_fractional_shares(self):
        """Very small fractional position (e.g., 0.001 shares) handles correctly."""
        positions = [
            Position(symbol="AAPL", shares=0.001, purchase_price=100.0),
        ]
        prices = {"AAPL": 80.0}
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is True
        assert result.breaches[0].market_value == pytest.approx(0.08, abs=0.01)
        assert result.breaches[0].unrealized_loss == pytest.approx(-0.02, abs=0.01)

    def test_multiple_positions_all_at_exact_threshold(self):
        """All positions at exactly the threshold should all trigger."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
            Position(symbol="MSFT", shares=5.0, purchase_price=200.0),
            Position(symbol="GOOG", shares=3.0, purchase_price=150.0),
        ]
        # All exactly -15%
        prices = {
            "AAPL": 85.0,
            "MSFT": 170.0,
            "GOOG": 127.5,
        }
        result = check_stop_losses(positions, prices)
        assert result.breach_count == 3
        for breach in result.breaches:
            assert breach.loss_pct == pytest.approx(-0.15, abs=1e-6)

    def test_threshold_just_barely_not_met_floating_point(self):
        """Floating-point precision edge: ensure no false trigger near boundary."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=333.33),
        ]
        # Just above -15%: 333.33 * 0.8501 ≈ 283.3463
        safe_price = 333.33 * 0.8501
        prices = {"AAPL": safe_price}
        result = check_stop_losses(positions, prices, threshold_pct=-0.15)
        assert result.has_breaches is False

    def test_unrealized_loss_calculation_accuracy(self):
        """Verify unrealized loss dollar amount is correct for breach."""
        positions = [
            Position(symbol="AAPL", shares=7.5, purchase_price=120.0),
        ]
        prices = {"AAPL": 96.0}  # -20%
        result = check_stop_losses(positions, prices)
        assert result.has_breaches is True
        # Loss: 7.5 * (96 - 120) = 7.5 * (-24) = -180
        assert result.breaches[0].unrealized_loss == pytest.approx(-180.0)
        # Market value: 7.5 * 96 = 720
        assert result.breaches[0].market_value == pytest.approx(720.0)

    def test_large_portfolio_all_breached(self):
        """10 positions all breaching should all be returned."""
        symbols = [f"SYM{i}" for i in range(10)]
        positions = [
            Position(symbol=s, shares=1.0, purchase_price=100.0) for s in symbols
        ]
        prices = {s: 80.0 for s in symbols}  # -20% each
        result = check_stop_losses(positions, prices)
        assert result.breach_count == 10
        assert set(result.breach_symbols) == set(symbols)
        assert result.total_breach_value == pytest.approx(800.0)
