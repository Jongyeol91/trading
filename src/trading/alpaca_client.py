"""Alpaca API client factory.

Creates properly configured TradingClient instances based on trading mode
(paper vs live), using credentials and settings from TradingConfig.

Endpoints:
    - Paper trading: https://paper-api.alpaca.markets
    - Live trading:  https://api.alpaca.markets

Usage:
    from src.trading.alpaca_client import get_trading_client, get_data_client

    # Uses cached TradingConfig singleton
    client = get_trading_client()

    # Or pass explicit config
    config = load_trading_config()
    client = get_trading_client(config)
"""

import logging
from typing import Optional

from src.config.trading_mode import TradingConfig, TradingMode, get_trading_config

logger = logging.getLogger(__name__)

# Alpaca API base URLs
PAPER_BASE_URL = "https://paper-api.alpaca.markets"
LIVE_BASE_URL = "https://api.alpaca.markets"

# Alpaca data base URLs
PAPER_DATA_URL = "https://data.alpaca.markets"
LIVE_DATA_URL = "https://data.alpaca.markets"

# Module-level client cache (per mode)
_client_cache: dict = {}


def _resolve_base_url(config: TradingConfig) -> str:
    """Determine the correct Alpaca API base URL from config.

    Priority:
        1. Explicit alpaca_base_url override in config
        2. Mode-based default (paper-api vs api)

    Args:
        config: Trading configuration.

    Returns:
        Base URL string for the Alpaca API.
    """
    if config.alpaca_base_url:
        logger.info("Using custom Alpaca base URL: %s", config.alpaca_base_url)
        return config.alpaca_base_url

    if config.trading_mode == TradingMode.PAPER:
        return PAPER_BASE_URL
    return LIVE_BASE_URL


def _validate_credentials(config: TradingConfig) -> None:
    """Validate that API credentials are present in the config.

    Args:
        config: Trading configuration.

    Raises:
        ValueError: If API key or secret key is missing.
    """
    if not config.alpaca_api_key:
        raise ValueError(
            "Alpaca API key is not configured. "
            "Set ALPACA_API_KEY environment variable or add alpaca_api_key to config.yaml."
        )
    if not config.alpaca_secret_key:
        raise ValueError(
            "Alpaca secret key is not configured. "
            "Set ALPACA_SECRET_KEY environment variable or add alpaca_secret_key to config.yaml."
        )


def create_trading_client(config: Optional[TradingConfig] = None):
    """Create a new Alpaca TradingClient instance.

    Always creates a fresh client (no caching). Use get_trading_client()
    for a cached version.

    Args:
        config: Trading configuration. If None, loads from get_trading_config().

    Returns:
        alpaca.trading.client.TradingClient instance configured for the
        correct trading mode (paper or live).

    Raises:
        ValueError: If API credentials are missing.
        ImportError: If alpaca-py is not installed.
    """
    if config is None:
        config = get_trading_config()

    _validate_credentials(config)

    base_url = _resolve_base_url(config)
    is_paper = config.is_paper

    try:
        from alpaca.trading.client import TradingClient
    except ImportError:
        raise ImportError(
            "alpaca-py package is required. Install with: pip install alpaca-py"
        )

    logger.info(
        "Creating Alpaca TradingClient: mode=%s, base_url=%s, key=%s...%s",
        config.trading_mode.value,
        base_url,
        config.alpaca_api_key[:4] if len(config.alpaca_api_key) >= 4 else "****",
        config.alpaca_api_key[-4:] if len(config.alpaca_api_key) >= 4 else "****",
    )

    # The alpaca-py SDK uses the `paper` flag to select the correct endpoint.
    # If a custom base_url is provided, we pass url_override instead.
    if config.alpaca_base_url:
        client = TradingClient(
            api_key=config.alpaca_api_key,
            secret_key=config.alpaca_secret_key,
            paper=is_paper,
            url_override=config.alpaca_base_url,
        )
    else:
        client = TradingClient(
            api_key=config.alpaca_api_key,
            secret_key=config.alpaca_secret_key,
            paper=is_paper,
        )

    if config.is_live:
        logger.warning(
            "*** LIVE Alpaca TradingClient created *** "
            "Real money orders will be executed."
        )

    return client


def get_trading_client(config: Optional[TradingConfig] = None):
    """Get a cached Alpaca TradingClient for the current trading mode.

    Returns the same client instance for repeated calls with the same mode.
    Call clear_client_cache() to force re-creation.

    Args:
        config: Trading configuration. If None, loads from get_trading_config().

    Returns:
        alpaca.trading.client.TradingClient instance.

    Raises:
        ValueError: If API credentials are missing.
    """
    global _client_cache

    if config is None:
        config = get_trading_config()

    cache_key = f"trading_{config.trading_mode.value}"

    if cache_key not in _client_cache:
        _client_cache[cache_key] = create_trading_client(config)

    return _client_cache[cache_key]


def create_data_client(config: Optional[TradingConfig] = None):
    """Create an Alpaca StockHistoricalDataClient for market data.

    Args:
        config: Trading configuration. If None, loads from get_trading_config().

    Returns:
        alpaca.data.historical.StockHistoricalDataClient instance.

    Raises:
        ValueError: If API credentials are missing.
        ImportError: If alpaca-py is not installed.
    """
    if config is None:
        config = get_trading_config()

    _validate_credentials(config)

    try:
        from alpaca.data.historical import StockHistoricalDataClient
    except ImportError:
        raise ImportError(
            "alpaca-py package is required. Install with: pip install alpaca-py"
        )

    logger.info(
        "Creating Alpaca StockHistoricalDataClient: mode=%s",
        config.trading_mode.value,
    )

    return StockHistoricalDataClient(
        api_key=config.alpaca_api_key,
        secret_key=config.alpaca_secret_key,
    )


def get_data_client(config: Optional[TradingConfig] = None):
    """Get a cached Alpaca StockHistoricalDataClient.

    Args:
        config: Trading configuration. If None, loads from get_trading_config().

    Returns:
        alpaca.data.historical.StockHistoricalDataClient instance.
    """
    global _client_cache

    if config is None:
        config = get_trading_config()

    cache_key = f"data_{config.trading_mode.value}"

    if cache_key not in _client_cache:
        _client_cache[cache_key] = create_data_client(config)

    return _client_cache[cache_key]


def clear_client_cache() -> None:
    """Clear all cached client instances.

    Call this after changing trading mode configuration to ensure
    fresh clients are created with updated credentials/endpoints.
    """
    global _client_cache
    count = len(_client_cache)
    _client_cache.clear()
    logger.info("Alpaca client cache cleared (%d clients removed)", count)


def get_base_url(config: Optional[TradingConfig] = None) -> str:
    """Get the resolved Alpaca API base URL for the current config.

    Useful for logging and diagnostics without creating a client.

    Args:
        config: Trading configuration. If None, loads from get_trading_config().

    Returns:
        The base URL string.
    """
    if config is None:
        config = get_trading_config()
    return _resolve_base_url(config)
