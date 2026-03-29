"""Tests for Alpaca API client factory."""

import sys
import types
import pytest
from unittest.mock import MagicMock, patch

from src.config.trading_mode import TradingConfig, TradingMode, reset_trading_config
from src.trading.alpaca_client import (
    PAPER_BASE_URL,
    LIVE_BASE_URL,
    _resolve_base_url,
    _validate_credentials,
    create_trading_client,
    get_trading_client,
    create_data_client,
    get_data_client,
    get_base_url,
    clear_client_cache,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def paper_config():
    """Paper trading config with test credentials."""
    return TradingConfig(
        trading_mode=TradingMode.PAPER,
        alpaca_api_key="PKTEST1234567890ABCD",
        alpaca_secret_key="secretkey1234567890abcdef",
    )


@pytest.fixture
def live_config():
    """Live trading config with test credentials."""
    return TradingConfig(
        trading_mode=TradingMode.LIVE,
        alpaca_api_key="AKLIVE1234567890ABCD",
        alpaca_secret_key="livesecretkey1234567890ab",
        confirm_live_trading=True,
    )


@pytest.fixture
def custom_url_config():
    """Config with custom base URL override."""
    return TradingConfig(
        trading_mode=TradingMode.PAPER,
        alpaca_api_key="PKTEST1234567890ABCD",
        alpaca_secret_key="secretkey1234567890abcdef",
        alpaca_base_url="https://custom-api.example.com",
    )


@pytest.fixture
def no_creds_config():
    """Config with no API credentials."""
    return TradingConfig(
        trading_mode=TradingMode.PAPER,
        alpaca_api_key="",
        alpaca_secret_key="",
    )


@pytest.fixture
def missing_secret_config():
    """Config with API key but no secret."""
    return TradingConfig(
        trading_mode=TradingMode.PAPER,
        alpaca_api_key="PKTEST1234567890ABCD",
        alpaca_secret_key="",
    )


@pytest.fixture(autouse=True)
def clean_cache():
    """Clear client cache and config cache before/after each test."""
    clear_client_cache()
    reset_trading_config()
    yield
    clear_client_cache()
    reset_trading_config()


@pytest.fixture
def mock_alpaca_trading():
    """Mock the alpaca.trading.client module so imports inside factory work."""
    mock_trading_client_cls = MagicMock()

    # Build fake module hierarchy: alpaca -> alpaca.trading -> alpaca.trading.client
    alpaca_mod = types.ModuleType("alpaca")
    alpaca_trading_mod = types.ModuleType("alpaca.trading")
    alpaca_trading_client_mod = types.ModuleType("alpaca.trading.client")
    alpaca_trading_client_mod.TradingClient = mock_trading_client_cls

    alpaca_mod.trading = alpaca_trading_mod
    alpaca_trading_mod.client = alpaca_trading_client_mod

    with patch.dict(sys.modules, {
        "alpaca": alpaca_mod,
        "alpaca.trading": alpaca_trading_mod,
        "alpaca.trading.client": alpaca_trading_client_mod,
    }):
        yield mock_trading_client_cls


@pytest.fixture
def mock_alpaca_data():
    """Mock the alpaca.data.historical module so imports inside factory work."""
    mock_data_client_cls = MagicMock()

    alpaca_mod = sys.modules.get("alpaca", types.ModuleType("alpaca"))
    alpaca_data_mod = types.ModuleType("alpaca.data")
    alpaca_data_hist_mod = types.ModuleType("alpaca.data.historical")
    alpaca_data_hist_mod.StockHistoricalDataClient = mock_data_client_cls

    alpaca_mod.data = alpaca_data_mod
    alpaca_data_mod.historical = alpaca_data_hist_mod

    with patch.dict(sys.modules, {
        "alpaca": alpaca_mod,
        "alpaca.data": alpaca_data_mod,
        "alpaca.data.historical": alpaca_data_hist_mod,
    }):
        yield mock_data_client_cls


# ---------------------------------------------------------------------------
# URL resolution tests
# ---------------------------------------------------------------------------

class TestResolveBaseUrl:
    def test_paper_mode_returns_paper_url(self, paper_config):
        url = _resolve_base_url(paper_config)
        assert url == PAPER_BASE_URL
        assert "paper-api" in url

    def test_live_mode_returns_live_url(self, live_config):
        url = _resolve_base_url(live_config)
        assert url == LIVE_BASE_URL
        assert "paper" not in url

    def test_custom_url_overrides_mode(self, custom_url_config):
        url = _resolve_base_url(custom_url_config)
        assert url == "https://custom-api.example.com"

    def test_paper_url_is_correct(self):
        assert PAPER_BASE_URL == "https://paper-api.alpaca.markets"

    def test_live_url_is_correct(self):
        assert LIVE_BASE_URL == "https://api.alpaca.markets"


# ---------------------------------------------------------------------------
# Credential validation tests
# ---------------------------------------------------------------------------

class TestValidateCredentials:
    def test_valid_credentials_pass(self, paper_config):
        _validate_credentials(paper_config)

    def test_missing_api_key_raises(self, no_creds_config):
        with pytest.raises(ValueError, match="API key"):
            _validate_credentials(no_creds_config)

    def test_missing_secret_key_raises(self, missing_secret_config):
        with pytest.raises(ValueError, match="secret key"):
            _validate_credentials(missing_secret_config)

    def test_live_credentials_pass(self, live_config):
        _validate_credentials(live_config)


# ---------------------------------------------------------------------------
# TradingClient creation tests
# ---------------------------------------------------------------------------

class TestCreateTradingClient:
    def test_paper_client_uses_paper_flag(self, mock_alpaca_trading, paper_config):
        mock_alpaca_trading.return_value = MagicMock()
        create_trading_client(paper_config)
        mock_alpaca_trading.assert_called_once_with(
            api_key=paper_config.alpaca_api_key,
            secret_key=paper_config.alpaca_secret_key,
            paper=True,
        )

    def test_live_client_uses_live_flag(self, mock_alpaca_trading, live_config):
        mock_alpaca_trading.return_value = MagicMock()
        create_trading_client(live_config)
        mock_alpaca_trading.assert_called_once_with(
            api_key=live_config.alpaca_api_key,
            secret_key=live_config.alpaca_secret_key,
            paper=False,
        )

    def test_custom_url_passes_url_override(self, mock_alpaca_trading, custom_url_config):
        mock_alpaca_trading.return_value = MagicMock()
        create_trading_client(custom_url_config)
        mock_alpaca_trading.assert_called_once_with(
            api_key=custom_url_config.alpaca_api_key,
            secret_key=custom_url_config.alpaca_secret_key,
            paper=True,
            url_override="https://custom-api.example.com",
        )

    def test_missing_credentials_raises(self, no_creds_config):
        with pytest.raises(ValueError, match="API key"):
            create_trading_client(no_creds_config)

    def test_uses_default_config_when_none(self, mock_alpaca_trading, monkeypatch):
        """When no config passed, loads from get_trading_config()."""
        monkeypatch.setenv("ALPACA_API_KEY", "test-key-from-env")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret-from-env")
        mock_alpaca_trading.return_value = MagicMock()

        reset_trading_config()
        create_trading_client()

        mock_alpaca_trading.assert_called_once()
        call_kwargs = mock_alpaca_trading.call_args
        assert call_kwargs.kwargs["api_key"] == "test-key-from-env"
        assert call_kwargs.kwargs["paper"] is True  # default mode

    def test_paper_and_live_use_different_endpoints(self, mock_alpaca_trading, paper_config, live_config):
        """Paper and live configs produce clients with different paper flags."""
        mock_alpaca_trading.return_value = MagicMock()

        create_trading_client(paper_config)
        paper_call = mock_alpaca_trading.call_args
        assert paper_call.kwargs["paper"] is True

        mock_alpaca_trading.reset_mock()

        create_trading_client(live_config)
        live_call = mock_alpaca_trading.call_args
        assert live_call.kwargs["paper"] is False


# ---------------------------------------------------------------------------
# Cached client tests
# ---------------------------------------------------------------------------

class TestGetTradingClient:
    def test_returns_cached_client(self, mock_alpaca_trading, paper_config):
        mock_alpaca_trading.return_value = MagicMock()
        client1 = get_trading_client(paper_config)
        client2 = get_trading_client(paper_config)
        assert client1 is client2
        assert mock_alpaca_trading.call_count == 1  # Only created once

    def test_separate_cache_per_mode(self, mock_alpaca_trading, paper_config, live_config):
        mock_paper = MagicMock(name="paper_client")
        mock_live = MagicMock(name="live_client")
        mock_alpaca_trading.side_effect = [mock_paper, mock_live]

        paper_client = get_trading_client(paper_config)
        live_client = get_trading_client(live_config)

        assert paper_client is not live_client
        assert paper_client is mock_paper
        assert live_client is mock_live
        assert mock_alpaca_trading.call_count == 2

    def test_clear_cache_forces_recreation(self, mock_alpaca_trading, paper_config):
        mock_alpaca_trading.return_value = MagicMock()
        client1 = get_trading_client(paper_config)
        clear_client_cache()
        client2 = get_trading_client(paper_config)
        assert mock_alpaca_trading.call_count == 2


# ---------------------------------------------------------------------------
# Data client tests
# ---------------------------------------------------------------------------

class TestCreateDataClient:
    def test_creates_data_client(self, mock_alpaca_data, paper_config):
        mock_alpaca_data.return_value = MagicMock()
        create_data_client(paper_config)
        mock_alpaca_data.assert_called_once_with(
            api_key=paper_config.alpaca_api_key,
            secret_key=paper_config.alpaca_secret_key,
        )

    def test_missing_credentials_raises(self, no_creds_config):
        with pytest.raises(ValueError, match="API key"):
            create_data_client(no_creds_config)


class TestGetDataClient:
    def test_returns_cached_data_client(self, mock_alpaca_data, paper_config):
        mock_alpaca_data.return_value = MagicMock()
        client1 = get_data_client(paper_config)
        client2 = get_data_client(paper_config)
        assert client1 is client2
        assert mock_alpaca_data.call_count == 1


# ---------------------------------------------------------------------------
# get_base_url utility tests
# ---------------------------------------------------------------------------

class TestGetBaseUrl:
    def test_paper_url(self, paper_config):
        assert get_base_url(paper_config) == PAPER_BASE_URL

    def test_live_url(self, live_config):
        assert get_base_url(live_config) == LIVE_BASE_URL

    def test_custom_url(self, custom_url_config):
        assert get_base_url(custom_url_config) == "https://custom-api.example.com"


# ---------------------------------------------------------------------------
# clear_client_cache tests
# ---------------------------------------------------------------------------

class TestClearClientCache:
    def test_clears_all_cached_clients(self, mock_alpaca_trading, paper_config, live_config):
        mock_alpaca_trading.return_value = MagicMock()
        get_trading_client(paper_config)
        get_trading_client(live_config)
        clear_client_cache()
        # After clearing, next call should create new client
        get_trading_client(paper_config)
        assert mock_alpaca_trading.call_count == 3  # 2 before clear + 1 after

    def test_clear_empty_cache_is_safe(self):
        """Clearing an empty cache should not raise."""
        clear_client_cache()  # Should not raise
