"""Tests for the portfolio holdings endpoint and logic."""

import os
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.api.holdings import get_portfolio_holdings, _get_trading_client
from src.api.schemas import PortfolioHoldingsResponse, PositionResponse


# ---------------------------------------------------------------------------
# Helpers — mock Alpaca objects
# ---------------------------------------------------------------------------


def _make_account(equity="3700.00", cash="500.00"):
    """Create a mock Alpaca account object."""
    acct = SimpleNamespace()
    acct.equity = equity
    acct.cash = cash
    return acct


def _make_position(
    symbol, qty, current_price, avg_entry_price, market_value=None, unrealized_pl=None
):
    """Create a mock Alpaca position object."""
    qty_f = float(qty)
    price_f = float(current_price)
    entry_f = float(avg_entry_price)
    mv = market_value if market_value is not None else qty_f * price_f
    upl = unrealized_pl if unrealized_pl is not None else (price_f - entry_f) * qty_f

    pos = SimpleNamespace()
    pos.symbol = symbol
    pos.qty = str(qty)
    pos.current_price = str(current_price)
    pos.avg_entry_price = str(avg_entry_price)
    pos.market_value = str(mv)
    pos.unrealized_pl = str(upl)
    return pos


# ---------------------------------------------------------------------------
# _get_trading_client tests
# ---------------------------------------------------------------------------


class TestGetTradingClient:
    """Tests for _get_trading_client."""

    def test_raises_without_credentials(self, monkeypatch):
        monkeypatch.delenv("ALPACA_API_KEY", raising=False)
        monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
        with pytest.raises(ValueError, match="ALPACA_API_KEY"):
            _get_trading_client(paper=True)

    def test_raises_with_empty_key(self, monkeypatch):
        monkeypatch.setenv("ALPACA_API_KEY", "")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        with pytest.raises(ValueError):
            _get_trading_client(paper=True)

    @patch("src.api.holdings.TradingClient", create=True)
    def test_creates_client_with_credentials(self, mock_cls, monkeypatch):
        monkeypatch.setenv("ALPACA_API_KEY", "test-key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")
        # Patch the import inside the function
        with patch("alpaca.trading.client.TradingClient") as mock_tc:
            mock_tc.return_value = MagicMock()
            client = _get_trading_client(paper=True)
            mock_tc.assert_called_once_with("test-key", "test-secret", paper=True)


# ---------------------------------------------------------------------------
# get_portfolio_holdings tests
# ---------------------------------------------------------------------------


class TestGetPortfolioHoldings:
    """Tests for the get_portfolio_holdings function."""

    def test_empty_portfolio(self):
        """Empty portfolio returns zero positions and correct account data."""
        client = MagicMock()
        client.get_account.return_value = _make_account(equity="3700.00", cash="3700.00")
        client.get_all_positions.return_value = []

        result = get_portfolio_holdings(client=client, paper=True)

        assert isinstance(result, PortfolioHoldingsResponse)
        assert result.position_count == 0
        assert result.positions == []
        assert result.total_equity == 3700.00
        assert result.cash == 3700.00
        assert result.total_market_value == 0.0
        assert result.is_paper is True
        assert result.data_source == "alpaca"

    def test_single_position(self):
        """Single position returns correct weight (100% of invested)."""
        client = MagicMock()
        client.get_account.return_value = _make_account(equity="1000.00", cash="500.00")
        client.get_all_positions.return_value = [
            _make_position("AAPL", "5.0", "100.00", "90.00"),
        ]

        result = get_portfolio_holdings(client=client, paper=True)

        assert result.position_count == 1
        assert len(result.positions) == 1

        pos = result.positions[0]
        assert pos.symbol == "AAPL"
        assert pos.shares == 5.0
        assert pos.current_price == 100.0
        assert pos.market_value == 500.0
        assert pos.weight_pct == 50.0  # 500/1000 * 100
        assert pos.purchase_price == 90.0
        assert pos.unrealized_pnl == 50.0  # (100-90)*5
        assert pos.unrealized_pnl_pct == 11.11  # 50/(90*5)*100 = 11.11

    def test_multiple_positions_weight_calculation(self):
        """Multiple positions have correct weights summing close to 100%."""
        client = MagicMock()
        # equity = 1000, cash = 0 => all invested
        client.get_account.return_value = _make_account(equity="1000.00", cash="0.00")
        client.get_all_positions.return_value = [
            _make_position("AAPL", "2.0", "200.00", "180.00"),  # mv=400
            _make_position("MSFT", "2.0", "150.00", "140.00"),  # mv=300
            _make_position("GOOG", "1.0", "300.00", "280.00"),  # mv=300
        ]

        result = get_portfolio_holdings(client=client, paper=True)

        assert result.position_count == 3
        assert result.total_equity == 1000.00
        assert result.total_market_value == 1000.00

        weights = {p.symbol: p.weight_pct for p in result.positions}
        assert weights["AAPL"] == 40.0
        assert weights["MSFT"] == 30.0
        assert weights["GOOG"] == 30.0

        # Weights should sum to 100
        assert sum(weights.values()) == pytest.approx(100.0, abs=0.1)

    def test_positions_sorted_by_weight_descending(self):
        """Positions are returned sorted by weight, highest first."""
        client = MagicMock()
        client.get_account.return_value = _make_account(equity="1000.00", cash="0.00")
        client.get_all_positions.return_value = [
            _make_position("SMALL", "1.0", "100.00", "100.00"),  # mv=100
            _make_position("BIG", "1.0", "500.00", "500.00"),    # mv=500
            _make_position("MED", "1.0", "400.00", "400.00"),    # mv=400
        ]

        result = get_portfolio_holdings(client=client, paper=True)

        symbols = [p.symbol for p in result.positions]
        assert symbols == ["BIG", "MED", "SMALL"]

    def test_fractional_shares(self):
        """Fractional share quantities are handled correctly."""
        client = MagicMock()
        client.get_account.return_value = _make_account(equity="370.00", cash="0.00")
        client.get_all_positions.return_value = [
            _make_position("AAPL", "0.25", "200.00", "190.00"),  # mv=50
            _make_position("NVDA", "0.40", "800.00", "750.00"),  # mv=320
        ]

        result = get_portfolio_holdings(client=client, paper=True)

        assert result.position_count == 2
        nvda = next(p for p in result.positions if p.symbol == "NVDA")
        assert nvda.shares == 0.40
        assert nvda.market_value == 320.0

    def test_unrealized_pnl_negative(self):
        """Negative unrealized P&L is calculated correctly."""
        client = MagicMock()
        client.get_account.return_value = _make_account(equity="900.00", cash="0.00")
        client.get_all_positions.return_value = [
            _make_position("LOSER", "10.0", "90.00", "100.00"),  # lost $100
        ]

        result = get_portfolio_holdings(client=client, paper=True)

        pos = result.positions[0]
        assert pos.unrealized_pnl == -100.0
        assert pos.unrealized_pnl_pct == -10.0  # -100/1000 * 100

    def test_zero_equity_no_division_error(self):
        """Zero equity doesn't cause division by zero."""
        client = MagicMock()
        client.get_account.return_value = _make_account(equity="0.00", cash="0.00")
        client.get_all_positions.return_value = [
            _make_position("TEST", "1.0", "100.00", "100.00", market_value="100.00", unrealized_pl="0.00"),
        ]

        result = get_portfolio_holdings(client=client, paper=True)

        assert result.positions[0].weight_pct == 0.0

    def test_paper_mode_flag(self):
        """Paper mode flag is passed through to response."""
        client = MagicMock()
        client.get_account.return_value = _make_account()
        client.get_all_positions.return_value = []

        result_paper = get_portfolio_holdings(client=client, paper=True)
        assert result_paper.is_paper is True

        result_live = get_portfolio_holdings(client=client, paper=False)
        assert result_live.is_paper is False

    def test_ten_equal_weight_positions(self):
        """10 equal-weight positions each get ~10% weight (typical momentum portfolio)."""
        client = MagicMock()
        client.get_account.return_value = _make_account(equity="3700.00", cash="0.00")

        positions = []
        for i, sym in enumerate(["AAPL", "MSFT", "GOOG", "AMZN", "NVDA",
                                   "META", "TSLA", "JPM", "V", "UNH"]):
            positions.append(
                _make_position(sym, "1.0", "370.00", "370.00")
            )
        client.get_all_positions.return_value = positions

        result = get_portfolio_holdings(client=client, paper=True)

        assert result.position_count == 10
        for p in result.positions:
            assert p.weight_pct == 10.0

    def test_timestamp_is_recent(self):
        """Response timestamp is set to approximately now."""
        client = MagicMock()
        client.get_account.return_value = _make_account()
        client.get_all_positions.return_value = []

        before = datetime.now()
        result = get_portfolio_holdings(client=client, paper=True)
        after = datetime.now()

        assert before <= result.timestamp <= after


# ---------------------------------------------------------------------------
# FastAPI endpoint tests
# ---------------------------------------------------------------------------


class TestPortfolioEndpoint:
    """Tests for the /api/portfolio/holdings endpoint."""

    @pytest.fixture
    def test_client(self):
        from fastapi.testclient import TestClient
        from src.api.app import app
        return TestClient(app)

    def test_health_check(self, test_client):
        resp = test_client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    @patch("src.api.app.get_portfolio_holdings")
    def test_holdings_success(self, mock_get, test_client):
        """Endpoint returns 200 with valid holdings data."""
        mock_get.return_value = PortfolioHoldingsResponse(
            positions=[
                PositionResponse(
                    symbol="AAPL",
                    shares=5.0,
                    current_price=200.0,
                    market_value=1000.0,
                    weight_pct=27.03,
                    purchase_price=190.0,
                    unrealized_pnl=50.0,
                    unrealized_pnl_pct=5.26,
                )
            ],
            total_equity=3700.0,
            total_market_value=3200.0,
            cash=500.0,
            position_count=1,
            is_paper=True,
            data_source="alpaca",
        )

        resp = test_client.get("/api/portfolio/holdings")
        assert resp.status_code == 200

        data = resp.json()
        assert data["position_count"] == 1
        assert data["total_equity"] == 3700.0
        assert data["cash"] == 500.0
        assert data["is_paper"] is True
        assert len(data["positions"]) == 1
        assert data["positions"][0]["symbol"] == "AAPL"
        assert data["positions"][0]["weight_pct"] == 27.03

    @patch("src.api.app.get_portfolio_holdings")
    def test_holdings_no_credentials(self, mock_get, test_client):
        """Endpoint returns 503 when API credentials are missing."""
        mock_get.side_effect = ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")

        resp = test_client.get("/api/portfolio/holdings")
        assert resp.status_code == 503

    @patch("src.api.app.get_portfolio_holdings")
    def test_holdings_alpaca_error(self, mock_get, test_client):
        """Endpoint returns 502 on Alpaca API errors."""
        mock_get.side_effect = ConnectionError("Alpaca API unreachable")

        resp = test_client.get("/api/portfolio/holdings")
        assert resp.status_code == 502
        assert "Failed to fetch holdings" in resp.json()["detail"]

    @patch("src.api.app.get_portfolio_holdings")
    def test_holdings_empty_portfolio(self, mock_get, test_client):
        """Endpoint returns valid response for empty portfolio."""
        mock_get.return_value = PortfolioHoldingsResponse(
            positions=[],
            total_equity=3700.0,
            total_market_value=0.0,
            cash=3700.0,
            position_count=0,
            is_paper=True,
            data_source="alpaca",
        )

        resp = test_client.get("/api/portfolio/holdings")
        assert resp.status_code == 200
        data = resp.json()
        assert data["position_count"] == 0
        assert data["positions"] == []
        assert data["cash"] == 3700.0
