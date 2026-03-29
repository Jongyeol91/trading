"""Tests for stop-loss execution orchestrator.

Tests the full workflow: detection -> execution -> state update -> logging,
using mocks for Alpaca API and price data sources.
"""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.strategy.stop_loss import (
    Position,
    StopLossBreachResult,
    StopLossCheckResult,
    DEFAULT_STOP_LOSS_PCT,
)
from src.trading.executor import ExecutionSummary, OrderResult, OrderStatus
from src.trading.stop_loss_executor import (
    StopLossExecutor,
    StopLossRunResult,
    run_daily_stop_loss_check,
)


@pytest.fixture
def tmp_dirs():
    """Create temporary log and state directories."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_dir = os.path.join(tmpdir, "logs")
        state_dir = os.path.join(tmpdir, "state")
        os.makedirs(log_dir)
        os.makedirs(state_dir)
        yield log_dir, state_dir


@pytest.fixture
def executor(tmp_dirs):
    """Create a StopLossExecutor with temp directories."""
    log_dir, state_dir = tmp_dirs
    return StopLossExecutor(
        paper=True,
        threshold_pct=-0.15,
        log_dir=log_dir,
        state_dir=state_dir,
        check_market=False,  # Skip market check in tests
    )


@pytest.fixture
def sample_positions():
    """Sample positions for testing."""
    return [
        Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        Position(symbol="MSFT", shares=5.0, purchase_price=300.0),
        Position(symbol="TSLA", shares=2.5, purchase_price=200.0),
    ]


@pytest.fixture
def breach_prices():
    """Prices that trigger stop-loss for AAPL and TSLA but not MSFT."""
    return {
        "AAPL": 80.0,   # -20% -> breach
        "MSFT": 295.0,  # -1.7% -> safe
        "TSLA": 160.0,  # -20% -> breach
    }


@pytest.fixture
def safe_prices():
    """Prices where no positions breach stop-loss."""
    return {
        "AAPL": 98.0,   # -2%
        "MSFT": 295.0,  # -1.7%
        "TSLA": 195.0,  # -2.5%
    }


# --- StopLossRunResult tests ---

class TestStopLossRunResult:
    def test_default_values(self):
        result = StopLossRunResult()
        assert result.has_breaches is False
        assert result.has_sells is False
        assert result.all_sells_successful is False
        assert result.is_error is False

    def test_has_breaches(self):
        result = StopLossRunResult(breaches_found=2)
        assert result.has_breaches is True

    def test_has_sells(self):
        result = StopLossRunResult(sells_filled=1)
        assert result.has_sells is True

    def test_all_sells_successful(self):
        result = StopLossRunResult(sells_attempted=2, sells_filled=2, sells_failed=0)
        assert result.all_sells_successful is True

    def test_not_all_sells_successful(self):
        result = StopLossRunResult(sells_attempted=2, sells_filled=1, sells_failed=1)
        assert result.all_sells_successful is False

    def test_is_error(self):
        result = StopLossRunResult(error_message="Something went wrong")
        assert result.is_error is True

    def test_to_dict(self):
        result = StopLossRunResult(
            checked_at="2026-03-30T16:00:00",
            positions_checked=3,
            breaches_found=1,
            sells_filled=1,
            sold_symbols=["AAPL"],
            total_sold_value=800.0,
        )
        d = result.to_dict()
        assert d["checked_at"] == "2026-03-30T16:00:00"
        assert d["positions_checked"] == 3
        assert d["breaches_found"] == 1
        assert d["sold_symbols"] == ["AAPL"]
        assert d["total_sold_value"] == 800.0


# --- StopLossExecutor core tests ---

class TestStopLossExecutorNoBreaches:
    def test_no_positions(self, executor):
        """No positions held -> skip with reason."""
        result = executor.run(positions=[], current_prices={})
        assert result.has_breaches is False
        assert result.skipped_reason == "No positions held"
        assert result.positions_checked == 0

    def test_all_safe(self, executor, sample_positions, safe_prices):
        """All positions within threshold -> no breaches."""
        result = executor.run(
            positions=sample_positions,
            current_prices=safe_prices,
        )
        assert result.has_breaches is False
        assert result.positions_checked == 3
        assert result.breaches_found == 0
        assert result.sells_attempted == 0

    def test_no_prices_available(self, executor, sample_positions):
        """No prices -> error result."""
        result = executor.run(
            positions=sample_positions,
            current_prices={},
        )
        assert result.error_message == "Failed to fetch current prices"
        assert result.is_error is True


class TestStopLossExecutorWithBreaches:
    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_breach_triggers_sells(
        self, mock_execute, executor, sample_positions, breach_prices
    ):
        """Breached positions should trigger sell orders."""
        # Mock successful execution
        filled_aapl = OrderResult(
            symbol="AAPL", side="sell", requested_shares=10.0,
            requested_dollars=800.0, status=OrderStatus.FILLED,
            filled_shares=10.0, filled_avg_price=80.0, filled_dollars=800.0,
        )
        filled_tsla = OrderResult(
            symbol="TSLA", side="sell", requested_shares=2.5,
            requested_dollars=400.0, status=OrderStatus.FILLED,
            filled_shares=2.5, filled_avg_price=160.0, filled_dollars=400.0,
        )
        mock_execute.return_value = ExecutionSummary(
            orders=[filled_aapl, filled_tsla], is_paper=True,
        )

        result = executor.run(
            positions=sample_positions,
            current_prices=breach_prices,
        )

        assert result.has_breaches is True
        assert result.breaches_found == 2
        assert result.sells_attempted == 2
        assert result.sells_filled == 2
        assert result.sells_failed == 0
        assert set(result.sold_symbols) == {"AAPL", "TSLA"}
        assert result.total_sold_value == 1200.0
        assert result.all_sells_successful is True

        # Verify execute was called with correct symbols
        mock_execute.assert_called_once()
        call_kwargs = mock_execute.call_args
        symbols_and_shares = call_kwargs[1]["symbols_and_shares"] if "symbols_and_shares" in call_kwargs[1] else call_kwargs[0][0]
        assert "AAPL" in symbols_and_shares
        assert "TSLA" in symbols_and_shares
        assert "MSFT" not in symbols_and_shares

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_partial_sell_failure(
        self, mock_execute, executor, sample_positions, breach_prices
    ):
        """Some sells fail -> result reflects partial success."""
        filled = OrderResult(
            symbol="AAPL", side="sell", requested_shares=10.0,
            requested_dollars=800.0, status=OrderStatus.FILLED,
            filled_shares=10.0, filled_avg_price=80.0, filled_dollars=800.0,
        )
        failed = OrderResult(
            symbol="TSLA", side="sell", requested_shares=2.5,
            requested_dollars=400.0, status=OrderStatus.FAILED,
            error_message="Insufficient shares",
        )
        mock_execute.return_value = ExecutionSummary(
            orders=[filled, failed], is_paper=True,
        )

        result = executor.run(
            positions=sample_positions,
            current_prices=breach_prices,
        )

        assert result.sells_filled == 1
        assert result.sells_failed == 1
        assert result.sold_symbols == ["AAPL"]
        assert result.all_sells_successful is False

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_breach_details_populated(
        self, mock_execute, executor, sample_positions, breach_prices
    ):
        """Breach details should contain loss percentages and values."""
        mock_execute.return_value = ExecutionSummary(orders=[], is_paper=True)

        result = executor.run(
            positions=sample_positions,
            current_prices=breach_prices,
        )

        assert len(result.breach_details) == 2
        aapl_breach = next(
            b for b in result.breach_details if b["symbol"] == "AAPL"
        )
        assert aapl_breach["loss_pct"] == pytest.approx(-20.0, abs=0.1)
        assert aapl_breach["purchase_price"] == 100.0
        assert aapl_breach["current_price"] == 80.0
        assert aapl_breach["market_value"] == 800.0
        assert aapl_breach["unrealized_loss"] == -200.0


class TestStopLossExecutorCustomThreshold:
    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_custom_threshold_10pct(self, mock_execute, tmp_dirs):
        """Custom -10% threshold triggers on smaller losses."""
        log_dir, state_dir = tmp_dirs
        executor = StopLossExecutor(
            paper=True,
            threshold_pct=-0.10,
            log_dir=log_dir,
            state_dir=state_dir,
            check_market=False,
        )

        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 88.0}  # -12% -> breaches -10% threshold

        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=880.0, status=OrderStatus.FILLED,
                    filled_shares=10.0, filled_avg_price=88.0, filled_dollars=880.0,
                )
            ],
            is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.has_breaches is True
        assert result.breaches_found == 1
        assert result.threshold_pct == -0.10


# --- State persistence tests ---

class TestStopLossState:
    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_state_saved_after_check(
        self, mock_execute, executor, sample_positions, safe_prices
    ):
        """State file should be created after a check."""
        executor.run(
            positions=sample_positions,
            current_prices=safe_prices,
        )

        state = executor.get_state()
        assert state["last_check"] is not None
        assert state["last_check"]["positions_checked"] == 3
        assert state["last_check"]["breaches_found"] == 0
        assert state["cumulative"]["total_checks"] == 1

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_state_tracks_sells(
        self, mock_execute, executor, sample_positions, breach_prices
    ):
        """State should track cumulative sell statistics."""
        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=800.0, status=OrderStatus.FILLED,
                    filled_shares=10.0, filled_avg_price=80.0, filled_dollars=800.0,
                ),
            ],
            is_paper=True,
        )

        executor.run(
            positions=sample_positions,
            current_prices=breach_prices,
        )

        state = executor.get_state()
        assert state["cumulative"]["total_sells"] == 1
        assert state["cumulative"]["total_sold_value"] == 800.0
        assert state["cumulative"]["total_breaches"] == 2
        assert state["cumulative"]["last_sell_date"] is not None

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_state_history_accumulates(
        self, mock_execute, executor, sample_positions, safe_prices
    ):
        """Multiple runs should accumulate in history."""
        mock_execute.return_value = ExecutionSummary(orders=[], is_paper=True)

        for _ in range(3):
            executor.run(
                positions=sample_positions,
                current_prices=safe_prices,
            )

        state = executor.get_state()
        assert len(state["history"]) == 3
        assert state["cumulative"]["total_checks"] == 3

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_state_history_capped_at_30(
        self, mock_execute, executor, sample_positions, safe_prices
    ):
        """History should be capped at 30 entries."""
        mock_execute.return_value = ExecutionSummary(orders=[], is_paper=True)

        for _ in range(35):
            executor.run(
                positions=sample_positions,
                current_prices=safe_prices,
            )

        state = executor.get_state()
        assert len(state["history"]) == 30
        assert state["cumulative"]["total_checks"] == 35

    def test_load_corrupted_state(self, executor):
        """Corrupted state file should return empty structure."""
        with open(executor._state_path, "w") as f:
            f.write("not valid json{{{")

        state = executor._load_state()
        assert state["last_check"] is None
        assert state["history"] == []
        assert state["cumulative"]["total_checks"] == 0


# --- Logging tests ---

class TestStopLossLogging:
    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_log_created_on_check(
        self, mock_execute, executor, sample_positions, safe_prices
    ):
        """Execution log should have entries after a check."""
        executor.run(
            positions=sample_positions,
            current_prices=safe_prices,
        )

        entries = executor.execution_log.read_log(
            event_type="stop_loss"
        )
        assert len(entries) >= 1
        assert entries[0].level == "info"

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_log_warning_on_breach(
        self, mock_execute, executor, sample_positions, breach_prices
    ):
        """Breach should log at warning level."""
        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=800.0, status=OrderStatus.FILLED,
                    filled_shares=10.0, filled_avg_price=80.0, filled_dollars=800.0,
                ),
            ],
            is_paper=True,
        )

        executor.run(
            positions=sample_positions,
            current_prices=breach_prices,
        )

        entries = executor.execution_log.read_log(
            event_type="stop_loss"
        )
        assert any(e.level == "warning" for e in entries)

    def test_log_error_on_failure(self, executor, sample_positions):
        """Failed price fetch should log an error."""
        executor.run(
            positions=sample_positions,
            current_prices={},
        )

        entries = executor.execution_log.read_log(
            event_type="error"
        )
        assert len(entries) >= 1


# --- Alpaca integration tests (mocked) ---

class TestAlpacaIntegration:
    @patch("src.trading.stop_loss_executor.StopLossExecutor._fetch_current_prices")
    @patch("src.trading.stop_loss_executor.StopLossExecutor._fetch_alpaca_positions")
    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_full_flow_with_alpaca_mocks(
        self, mock_execute, mock_positions, mock_prices, executor
    ):
        """Full flow using mocked Alpaca data."""
        mock_positions.return_value = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
            Position(symbol="MSFT", shares=5.0, purchase_price=300.0),
        ]
        mock_prices.return_value = {
            "AAPL": 80.0,   # breach
            "MSFT": 295.0,  # safe
        }
        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=800.0, status=OrderStatus.FILLED,
                    filled_shares=10.0, filled_avg_price=80.0, filled_dollars=800.0,
                ),
            ],
            is_paper=True,
        )

        # Run without providing positions/prices -> uses mocked fetchers
        result = executor.run()

        assert result.positions_checked == 2
        assert result.breaches_found == 1
        assert result.sells_filled == 1
        assert result.sold_symbols == ["AAPL"]
        mock_positions.assert_called_once()
        mock_prices.assert_called_once()

    @patch("src.trading.stop_loss_executor.StopLossExecutor._fetch_alpaca_positions")
    def test_alpaca_fetch_error(self, mock_positions, executor):
        """Alpaca API failure should produce error result."""
        mock_positions.side_effect = Exception("Connection timeout")

        result = executor.run()

        assert result.is_error is True
        assert "Connection timeout" in result.error_message


# --- Fractional shares tests ---

class TestFractionalShares:
    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_fractional_position_breach(self, mock_execute, executor):
        """Fractional share positions should be handled correctly."""
        positions = [
            Position(symbol="AAPL", shares=0.5, purchase_price=100.0),
        ]
        prices = {"AAPL": 80.0}  # -20%

        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=0.5,
                    requested_dollars=40.0, status=OrderStatus.FILLED,
                    filled_shares=0.5, filled_avg_price=80.0, filled_dollars=40.0,
                ),
            ],
            is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)

        assert result.has_breaches is True
        assert result.sells_filled == 1
        assert result.total_sold_value == 40.0

        # Verify the shares passed to execute
        call_kwargs = mock_execute.call_args[1]
        assert call_kwargs["symbols_and_shares"]["AAPL"] == 0.5


# --- Convenience function tests ---

class TestRunDailyStopLossCheck:
    @patch("src.trading.stop_loss_executor.StopLossExecutor.run")
    def test_convenience_function(self, mock_run, tmp_dirs):
        """run_daily_stop_loss_check should create executor and run."""
        log_dir, state_dir = tmp_dirs
        mock_run.return_value = StopLossRunResult(
            positions_checked=5, breaches_found=0
        )

        result = run_daily_stop_loss_check(
            paper=True,
            threshold_pct=-0.15,
            check_market=False,
            log_dir=log_dir,
            state_dir=state_dir,
        )

        assert result.positions_checked == 5
        mock_run.assert_called_once()


# --- Edge case tests: exact threshold, partial fills, already-sold positions ---

class TestStopLossExactThresholdEdgeCases:
    """Tests for exact threshold boundary behavior in the executor workflow."""

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_exact_threshold_triggers_sell(self, mock_execute, executor):
        """Position at exactly -15% should trigger a sell order via executor."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 85.0}  # exactly -15%

        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=850.0, status=OrderStatus.FILLED,
                    filled_shares=10.0, filled_avg_price=85.0, filled_dollars=850.0,
                ),
            ],
            is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.has_breaches is True
        assert result.breaches_found == 1
        assert result.sells_filled == 1
        assert result.sold_symbols == ["AAPL"]
        mock_execute.assert_called_once()

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_just_above_threshold_no_sell(self, mock_execute, executor):
        """Position at -14.99% should NOT trigger any sell order."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 85.01}  # -14.99%, just above -15%

        result = executor.run(positions=positions, current_prices=prices)
        assert result.has_breaches is False
        assert result.breaches_found == 0
        assert result.sells_attempted == 0
        mock_execute.assert_not_called()

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_exact_threshold_fractional_shares(self, mock_execute, executor):
        """Fractional shares at exact threshold should trigger correctly."""
        positions = [
            Position(symbol="NVDA", shares=0.37, purchase_price=142.57),
        ]
        exact_price = 142.57 * 0.85  # exactly -15%
        prices = {"NVDA": exact_price}

        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="NVDA", side="sell", requested_shares=0.37,
                    requested_dollars=round(0.37 * exact_price, 2),
                    status=OrderStatus.FILLED,
                    filled_shares=0.37, filled_avg_price=exact_price,
                    filled_dollars=round(0.37 * exact_price, 2),
                ),
            ],
            is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.has_breaches is True
        assert result.sells_filled == 1
        call_kwargs = mock_execute.call_args[1]
        assert call_kwargs["symbols_and_shares"]["NVDA"] == pytest.approx(0.37)


class TestStopLossPartialFills:
    """Tests for partial fill scenarios during stop-loss execution."""

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_partial_fill_single_position(self, mock_execute, executor):
        """A partially filled sell should be reflected as PARTIAL status."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 80.0}

        # Simulate partial fill: requested 10 shares, only 7 filled
        partial_order = OrderResult(
            symbol="AAPL", side="sell", requested_shares=10.0,
            requested_dollars=800.0, status=OrderStatus.PARTIAL,
            filled_shares=7.0, filled_avg_price=80.0, filled_dollars=560.0,
        )
        mock_execute.return_value = ExecutionSummary(
            orders=[partial_order], is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.has_breaches is True
        assert result.breaches_found == 1
        assert result.sells_attempted == 1
        # PARTIAL is neither FILLED nor FAILED
        assert result.sells_filled == 0
        assert result.sells_failed == 0

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_partial_fill_mixed_with_full_fill(self, mock_execute, executor):
        """One fully filled, one partially filled in same run."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
            Position(symbol="TSLA", shares=5.0, purchase_price=200.0),
        ]
        prices = {"AAPL": 80.0, "TSLA": 160.0}  # both -20%

        filled_order = OrderResult(
            symbol="AAPL", side="sell", requested_shares=10.0,
            requested_dollars=800.0, status=OrderStatus.FILLED,
            filled_shares=10.0, filled_avg_price=80.0, filled_dollars=800.0,
        )
        partial_order = OrderResult(
            symbol="TSLA", side="sell", requested_shares=5.0,
            requested_dollars=800.0, status=OrderStatus.PARTIAL,
            filled_shares=3.0, filled_avg_price=160.0, filled_dollars=480.0,
        )
        mock_execute.return_value = ExecutionSummary(
            orders=[filled_order, partial_order], is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.breaches_found == 2
        assert result.sells_attempted == 2
        assert result.sells_filled == 1  # only AAPL fully filled
        assert result.sells_failed == 0
        assert result.sold_symbols == ["AAPL"]
        assert result.total_sold_value == 800.0  # only fully filled value

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_all_partial_fills(self, mock_execute, executor):
        """All orders partially filled: no sells_filled, no sells_failed."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
            Position(symbol="MSFT", shares=5.0, purchase_price=300.0),
        ]
        prices = {"AAPL": 80.0, "MSFT": 240.0}

        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=800.0, status=OrderStatus.PARTIAL,
                    filled_shares=6.0, filled_avg_price=80.0, filled_dollars=480.0,
                ),
                OrderResult(
                    symbol="MSFT", side="sell", requested_shares=5.0,
                    requested_dollars=1200.0, status=OrderStatus.PARTIAL,
                    filled_shares=2.0, filled_avg_price=240.0, filled_dollars=480.0,
                ),
            ],
            is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.breaches_found == 2
        assert result.sells_attempted == 2
        assert result.sells_filled == 0
        assert result.sells_failed == 0
        assert result.sold_symbols == []
        assert result.total_sold_value == 0.0
        # Note: all_sells_successful checks sells_attempted > 0 and sells_failed == 0
        # PARTIAL orders are not classified as FAILED, so this is True
        # (the system considers partial fills as non-failures that retry next cycle)
        assert result.all_sells_successful is True
        # But has_sells is False since no orders were fully filled
        assert result.has_sells is False

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_partial_fill_plus_failed(self, mock_execute, executor):
        """Mixed partial and failed orders."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
            Position(symbol="TSLA", shares=5.0, purchase_price=200.0),
        ]
        prices = {"AAPL": 80.0, "TSLA": 160.0}

        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=800.0, status=OrderStatus.PARTIAL,
                    filled_shares=4.0, filled_avg_price=80.0, filled_dollars=320.0,
                ),
                OrderResult(
                    symbol="TSLA", side="sell", requested_shares=5.0,
                    requested_dollars=800.0, status=OrderStatus.FAILED,
                    error_message="Order rejected",
                ),
            ],
            is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.sells_filled == 0
        assert result.sells_failed == 1
        assert result.all_sells_successful is False


class TestStopLossAlreadySoldPositions:
    """Tests for handling positions that have already been sold (0 or near-0 shares)."""

    def test_zero_shares_skipped_no_breach(self, executor):
        """Position with 0 shares (already sold) should be skipped entirely."""
        positions = [
            Position(symbol="AAPL", shares=0.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 50.0}  # massive loss, but no shares held

        result = executor.run(positions=positions, current_prices=prices)
        # The check_stop_losses skips 0-share positions, so no breach
        # But positions list is non-empty so it won't say "No positions held"
        assert result.has_breaches is False
        assert result.positions_checked == 0
        assert result.positions_skipped == 1
        assert result.sells_attempted == 0

    def test_mix_of_sold_and_active_only_active_sells(self, executor):
        """Only active positions should be checked; sold ones ignored."""
        positions = [
            Position(symbol="AAPL", shares=0.0, purchase_price=100.0),   # sold
            Position(symbol="MSFT", shares=5.0, purchase_price=300.0),   # active, safe
            Position(symbol="TSLA", shares=0.0, purchase_price=200.0),   # sold
        ]
        prices = {
            "AAPL": 50.0,   # would breach if held
            "MSFT": 290.0,  # safe
            "TSLA": 50.0,   # would breach if held
        }

        result = executor.run(positions=positions, current_prices=prices)
        assert result.has_breaches is False
        assert result.positions_checked == 1  # only MSFT
        assert result.positions_skipped == 2  # AAPL and TSLA

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_sold_positions_not_included_in_sell_orders(
        self, mock_execute, executor
    ):
        """Sold positions should NOT generate sell orders even if price crashed."""
        positions = [
            Position(symbol="AAPL", shares=0.0, purchase_price=100.0),   # sold
            Position(symbol="NVDA", shares=10.0, purchase_price=100.0),  # active, breach
        ]
        prices = {"AAPL": 50.0, "NVDA": 80.0}

        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="NVDA", side="sell", requested_shares=10.0,
                    requested_dollars=800.0, status=OrderStatus.FILLED,
                    filled_shares=10.0, filled_avg_price=80.0, filled_dollars=800.0,
                ),
            ],
            is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.breaches_found == 1
        assert result.sells_filled == 1
        assert result.sold_symbols == ["NVDA"]

        # Verify only NVDA was passed to execute, not AAPL
        call_kwargs = mock_execute.call_args[1]
        assert "AAPL" not in call_kwargs["symbols_and_shares"]
        assert "NVDA" in call_kwargs["symbols_and_shares"]

    def test_all_positions_already_sold(self, executor):
        """All positions already sold (0 shares) should produce no breaches."""
        positions = [
            Position(symbol="AAPL", shares=0.0, purchase_price=100.0),
            Position(symbol="MSFT", shares=0.0, purchase_price=200.0),
            Position(symbol="TSLA", shares=0.0, purchase_price=300.0),
        ]
        prices = {"AAPL": 10.0, "MSFT": 10.0, "TSLA": 10.0}

        result = executor.run(positions=positions, current_prices=prices)
        assert result.has_breaches is False
        assert result.positions_checked == 0
        assert result.positions_skipped == 3
        assert result.sells_attempted == 0

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_position_sold_between_detection_and_execution(
        self, mock_execute, executor
    ):
        """Simulate scenario where position was sold between check and execute.

        The executor should handle this gracefully — the order may fail with
        'insufficient shares' but the overall run should not error out.
        """
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 80.0}

        # Simulate: executor tries to sell but Alpaca says insufficient shares
        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=800.0, status=OrderStatus.FAILED,
                    error_message="insufficient qty available for order",
                ),
            ],
            is_paper=True,
        )

        result = executor.run(positions=positions, current_prices=prices)
        assert result.has_breaches is True
        assert result.sells_attempted == 1
        assert result.sells_failed == 1
        assert result.sells_filled == 0
        assert result.sold_symbols == []
        # Should NOT set error_message on the result (per-order failure, not run failure)
        assert result.is_error is False


class TestStopLossExecutionExceptionHandling:
    """Tests for graceful error handling during stop-loss execution."""

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_execution_exception_caught(self, mock_execute, executor):
        """Exception during sell execution should be caught and logged."""
        positions = [
            Position(symbol="AAPL", shares=10.0, purchase_price=100.0),
        ]
        prices = {"AAPL": 80.0}

        mock_execute.side_effect = Exception("Network timeout during order")

        result = executor.run(positions=positions, current_prices=prices)
        assert result.is_error is True
        assert "Network timeout" in result.error_message

    @patch("src.trading.stop_loss_executor.execute_stop_loss_sells")
    def test_state_saved_after_partial_failure(
        self, mock_execute, executor, sample_positions, breach_prices
    ):
        """State should be saved even when some sells fail."""
        mock_execute.return_value = ExecutionSummary(
            orders=[
                OrderResult(
                    symbol="AAPL", side="sell", requested_shares=10.0,
                    requested_dollars=800.0, status=OrderStatus.FILLED,
                    filled_shares=10.0, filled_avg_price=80.0, filled_dollars=800.0,
                ),
                OrderResult(
                    symbol="TSLA", side="sell", requested_shares=2.5,
                    requested_dollars=400.0, status=OrderStatus.FAILED,
                    error_message="Order rejected",
                ),
            ],
            is_paper=True,
        )

        executor.run(
            positions=sample_positions,
            current_prices=breach_prices,
        )

        state = executor.get_state()
        assert state["last_check"] is not None
        assert state["last_check"]["sells_filled"] == 1
        assert state["last_check"]["sells_failed"] == 1
        assert state["cumulative"]["total_sells"] == 1
