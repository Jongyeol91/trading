"""Tests for stop-loss cash reserve manager.

Validates that stop-loss proceeds are properly tracked as reserved cash
and only released for reinvestment during monthly rebalancing.
"""

import json
import os
import pytest
import tempfile
from datetime import datetime

from src.trading.cash_reserve import (
    CashReserve,
    CashReserveState,
    StopLossProceeds,
)


@pytest.fixture
def tmp_data_dir():
    """Create a temporary directory for test data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def reserve(tmp_data_dir):
    """Create a CashReserve instance with temporary storage."""
    return CashReserve(data_dir=tmp_data_dir)


# --- StopLossProceeds ---


class TestStopLossProceeds:
    def test_to_dict_round_trip(self):
        record = StopLossProceeds(
            symbol="AAPL",
            proceeds=370.00,
            shares_sold=2.5,
            sale_price=148.00,
            purchase_price=174.12,
            loss_pct=-0.15,
            sold_at="2026-03-15T10:30:00",
        )
        d = record.to_dict()
        restored = StopLossProceeds.from_dict(d)
        assert restored.symbol == "AAPL"
        assert restored.proceeds == 370.00
        assert restored.shares_sold == 2.5
        assert restored.sale_price == 148.00
        assert restored.purchase_price == 174.12
        assert restored.loss_pct == -0.15
        assert restored.rebalance_cleared is False

    def test_from_dict_defaults(self):
        d = {"symbol": "MSFT", "proceeds": 500.0, "shares_sold": 1.0,
             "sale_price": 500.0, "sold_at": "2026-01-01T00:00:00"}
        record = StopLossProceeds.from_dict(d)
        assert record.purchase_price == 0.0
        assert record.loss_pct == 0.0
        assert record.rebalance_cleared is False


# --- CashReserveState ---


class TestCashReserveState:
    def test_empty_state(self):
        state = CashReserveState()
        assert state.total_reserved == 0.0
        assert state.active_count == 0
        assert state.active_symbols == []

    def test_total_reserved_calculation(self):
        state = CashReserveState(active_reserves=[
            StopLossProceeds(symbol="AAPL", proceeds=370.00, shares_sold=2.5,
                             sale_price=148.0, purchase_price=174.0,
                             loss_pct=-0.15, sold_at="2026-03-15T10:00:00"),
            StopLossProceeds(symbol="TSLA", proceeds=800.00, shares_sold=5.0,
                             sale_price=160.0, purchase_price=200.0,
                             loss_pct=-0.20, sold_at="2026-03-16T10:00:00"),
        ])
        assert state.total_reserved == 1170.00
        assert state.active_count == 2
        assert set(state.active_symbols) == {"AAPL", "TSLA"}

    def test_to_dict_from_dict_round_trip(self):
        state = CashReserveState(
            active_reserves=[
                StopLossProceeds(symbol="AAPL", proceeds=370.00, shares_sold=2.5,
                                 sale_price=148.0, purchase_price=174.0,
                                 loss_pct=-0.15, sold_at="2026-03-15T10:00:00"),
            ],
            last_cleared_at="2026-03-01T09:30:00",
        )
        d = state.to_dict()
        restored = CashReserveState.from_dict(d)
        assert restored.total_reserved == 370.00
        assert restored.active_count == 1
        assert restored.last_cleared_at == "2026-03-01T09:30:00"


# --- CashReserve main class ---


class TestCashReserve:
    def test_initial_state_empty(self, reserve):
        assert reserve.total_reserved == 0.0
        assert reserve.active_count == 0
        assert reserve.has_reserved_cash() is False

    def test_add_stop_loss_proceeds(self, reserve):
        record = reserve.add_stop_loss_proceeds(
            symbol="AAPL",
            proceeds=370.00,
            shares_sold=2.5,
            sale_price=148.00,
            purchase_price=174.12,
            loss_pct=-0.15,
        )
        assert record.symbol == "AAPL"
        assert record.proceeds == 370.00
        assert reserve.total_reserved == 370.00
        assert reserve.active_count == 1
        assert reserve.has_reserved_cash() is True

    def test_add_multiple_proceeds(self, reserve):
        reserve.add_stop_loss_proceeds("AAPL", 370.00)
        reserve.add_stop_loss_proceeds("TSLA", 800.00)
        assert reserve.total_reserved == 1170.00
        assert reserve.active_count == 2
        assert set(reserve.active_symbols) == {"AAPL", "TSLA"}

    def test_add_zero_proceeds_ignored(self, reserve):
        reserve.add_stop_loss_proceeds("AAPL", 0.0)
        assert reserve.total_reserved == 0.0
        assert reserve.active_count == 0

    def test_add_negative_proceeds_ignored(self, reserve):
        reserve.add_stop_loss_proceeds("AAPL", -100.0)
        assert reserve.total_reserved == 0.0
        assert reserve.active_count == 0

    def test_record_from_execution(self, reserve):
        record = reserve.record_from_execution(
            symbol="AAPL",
            filled_shares=2.5,
            filled_avg_price=148.00,
            purchase_price=174.12,
            loss_pct=-0.15,
        )
        assert record.proceeds == 370.00
        assert record.shares_sold == 2.5
        assert record.sale_price == 148.00
        assert reserve.total_reserved == 370.00

    def test_clear_for_rebalance(self, reserve):
        reserve.add_stop_loss_proceeds("AAPL", 370.00)
        reserve.add_stop_loss_proceeds("TSLA", 800.00)

        freed = reserve.clear_for_rebalance()

        assert freed == 1170.00
        assert reserve.total_reserved == 0.0
        assert reserve.active_count == 0
        assert reserve.has_reserved_cash() is False

    def test_clear_for_rebalance_empty(self, reserve):
        freed = reserve.clear_for_rebalance()
        assert freed == 0.0

    def test_clear_moves_to_history(self, reserve):
        reserve.add_stop_loss_proceeds("AAPL", 370.00)
        reserve.clear_for_rebalance()
        state = reserve.state
        assert len(state.cleared_reserves) == 1
        assert state.cleared_reserves[0].symbol == "AAPL"
        assert state.cleared_reserves[0].rebalance_cleared is True

    def test_clear_sets_timestamp(self, reserve):
        reserve.add_stop_loss_proceeds("AAPL", 370.00)
        reserve.clear_for_rebalance()
        assert reserve.state.last_cleared_at is not None

    def test_get_investable_capital_no_reserves(self, reserve):
        result = reserve.get_investable_capital(3700.00)
        assert result == 3700.00

    def test_get_investable_capital_with_reserves(self, reserve):
        reserve.add_stop_loss_proceeds("AAPL", 370.00)
        result = reserve.get_investable_capital(3700.00)
        assert result == 3330.00

    def test_get_investable_capital_reserves_exceed_portfolio(self, reserve):
        """If reserved exceeds portfolio (shouldn't happen), floor at 0."""
        reserve.add_stop_loss_proceeds("AAPL", 5000.00)
        result = reserve.get_investable_capital(3700.00)
        assert result == 0.0

    def test_persistence_across_instances(self, tmp_data_dir):
        """Reserve state should persist across CashReserve instances."""
        reserve1 = CashReserve(data_dir=tmp_data_dir)
        reserve1.add_stop_loss_proceeds("AAPL", 370.00)
        reserve1.add_stop_loss_proceeds("TSLA", 800.00)

        # Create new instance pointing to same directory
        reserve2 = CashReserve(data_dir=tmp_data_dir)
        assert reserve2.total_reserved == 1170.00
        assert reserve2.active_count == 2

    def test_persistence_after_clear(self, tmp_data_dir):
        """Cleared state should persist."""
        reserve1 = CashReserve(data_dir=tmp_data_dir)
        reserve1.add_stop_loss_proceeds("AAPL", 370.00)
        reserve1.clear_for_rebalance()

        reserve2 = CashReserve(data_dir=tmp_data_dir)
        assert reserve2.total_reserved == 0.0
        assert len(reserve2.state.cleared_reserves) == 1

    def test_get_summary(self, reserve):
        reserve.add_stop_loss_proceeds("AAPL", 370.00, shares_sold=2.5,
                                        sale_price=148.00)
        summary = reserve.get_summary()
        assert summary["total_reserved"] == 370.00
        assert summary["active_count"] == 1
        assert summary["active_symbols"] == ["AAPL"]
        assert len(summary["active_reserves"]) == 1

    def test_corrupted_file_handled(self, tmp_data_dir):
        """Corrupted JSON file should be handled gracefully."""
        file_path = os.path.join(tmp_data_dir, "stop_loss_cash_reserve.json")
        with open(file_path, "w") as f:
            f.write("not valid json {{{")

        reserve = CashReserve(data_dir=tmp_data_dir)
        assert reserve.total_reserved == 0.0
        assert reserve.active_count == 0


class TestCashReserveRebalanceCycle:
    """Integration-style tests for the full rebalance cycle."""

    def test_full_cycle_add_then_rebalance(self, reserve):
        """Simulate: stop-loss fires mid-month, then rebalance clears it."""
        # Mid-month: stop-loss triggers
        reserve.add_stop_loss_proceeds("AAPL", 370.00, shares_sold=2.5,
                                        sale_price=148.0, purchase_price=174.12,
                                        loss_pct=-0.15)

        # Verify cash is reserved
        assert reserve.total_reserved == 370.00
        investable = reserve.get_investable_capital(3700.00)
        assert investable == 3330.00

        # Rebalance day: clear reserves
        freed = reserve.clear_for_rebalance()
        assert freed == 370.00
        assert reserve.total_reserved == 0.0

        # Now full capital is investable again
        investable = reserve.get_investable_capital(3700.00)
        assert investable == 3700.00

    def test_multiple_stop_losses_then_rebalance(self, reserve):
        """Multiple stop-losses in one month, all cleared at rebalance."""
        reserve.add_stop_loss_proceeds("AAPL", 370.00)
        reserve.add_stop_loss_proceeds("TSLA", 320.00)
        reserve.add_stop_loss_proceeds("NVDA", 350.00)

        assert reserve.total_reserved == 1040.00
        investable = reserve.get_investable_capital(3700.00)
        assert investable == 2660.00

        freed = reserve.clear_for_rebalance()
        assert freed == 1040.00
        assert reserve.total_reserved == 0.0

    def test_no_stop_losses_rebalance_is_noop(self, reserve):
        """Rebalancing with no stop-losses should be a no-op."""
        freed = reserve.clear_for_rebalance()
        assert freed == 0.0
        investable = reserve.get_investable_capital(3700.00)
        assert investable == 3700.00

    def test_add_after_clear_starts_fresh(self, reserve):
        """After clearing, new stop-loss proceeds start a fresh reserve."""
        reserve.add_stop_loss_proceeds("AAPL", 370.00)
        reserve.clear_for_rebalance()
        assert reserve.total_reserved == 0.0

        # New month, new stop-loss
        reserve.add_stop_loss_proceeds("MSFT", 500.00)
        assert reserve.total_reserved == 500.00
        assert reserve.active_count == 1
        assert reserve.active_symbols == ["MSFT"]

    def test_cleared_history_trimmed(self, tmp_data_dir):
        """Cleared history should be trimmed to prevent unbounded growth."""
        reserve = CashReserve(data_dir=tmp_data_dir)

        # Add and clear 120 reserves across multiple "months"
        for i in range(120):
            reserve.add_stop_loss_proceeds(f"SYM{i}", 10.0)
        reserve.clear_for_rebalance()

        # History should be capped at 100
        assert len(reserve.state.cleared_reserves) <= 100
