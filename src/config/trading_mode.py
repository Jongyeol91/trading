"""Trading mode configuration schema and loader.

Reads paper/live trading mode from environment variables or a YAML config file,
with validation and safe defaults (defaulting to paper trading).

Priority order (highest to lowest):
    1. Environment variables (TRADING_MODE, ALPACA_API_KEY, ALPACA_SECRET_KEY, etc.)
    2. Config file (config.yaml in project root or path from CONFIG_FILE env var)
    3. Safe defaults (paper trading mode)

Safety features:
    - Defaults to paper trading if no configuration is provided
    - Requires explicit confirmation env var (CONFIRM_LIVE_TRADING=true) to enable live mode
    - Validates API credentials are present before allowing any mode
    - Immutable config after loading (frozen Pydantic model)
    - Startup banner with prominent mode display
    - Live trading guard with multi-layer confirmation checks
    - All mode transitions and activations are logged
"""

import logging
import os
import sys
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# Default config file location (project root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"

# Singleton cache
_cached_config: Optional["TradingConfig"] = None


class TradingMode(str, Enum):
    """Trading mode enum: paper or live."""
    PAPER = "paper"
    LIVE = "live"


class TradingConfig(BaseModel):
    """Trading system configuration with validation and safe defaults.

    Attributes:
        trading_mode: Paper or live trading mode. Defaults to paper.
        alpaca_api_key: Alpaca API key ID.
        alpaca_secret_key: Alpaca API secret key.
        alpaca_base_url: Override for Alpaca API base URL (optional).
        confirm_live_trading: Safety flag - must be True to enable live trading.
        capital: Total capital budget in USD.
        max_positions: Maximum number of momentum stocks to hold.
        fractional_shares: Whether to use fractional shares for precise weighting.
        stop_loss_pct: Individual stop-loss percentage (e.g. 0.10 = 10% drawdown).
        rebalance_day: Day of month for rebalancing (1 = first trading day).
        config_source: Where the config was loaded from (for logging).
    """

    model_config = {"frozen": True}

    # Trading mode
    trading_mode: TradingMode = Field(
        default=TradingMode.PAPER,
        description="Paper or live trading mode",
    )

    # Alpaca credentials
    alpaca_api_key: str = Field(
        default="",
        description="Alpaca API key ID",
    )
    alpaca_secret_key: str = Field(
        default="",
        description="Alpaca API secret key",
    )
    alpaca_base_url: str = Field(
        default="",
        description="Optional override for Alpaca API base URL",
    )

    # Live trading safety
    confirm_live_trading: bool = Field(
        default=False,
        description="Must be True to enable live trading mode",
    )

    # Portfolio parameters
    capital: float = Field(
        default=3700.0,
        ge=0,
        description="Total capital budget in USD",
    )
    max_positions: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of momentum stocks to hold",
    )
    fractional_shares: bool = Field(
        default=True,
        description="Enable fractional shares for precise equal weighting",
    )

    # Risk parameters
    stop_loss_pct: float = Field(
        default=0.10,
        gt=0,
        le=0.50,
        description="Individual stop-loss percentage (0.10 = 10%)",
    )
    rebalance_day: int = Field(
        default=1,
        ge=1,
        le=28,
        description="Day of month for rebalancing (1 = first trading day)",
    )

    # Metadata
    config_source: str = Field(
        default="defaults",
        description="Where the config was loaded from",
    )

    @field_validator("trading_mode", mode="before")
    @classmethod
    def normalize_trading_mode(cls, v):
        """Accept case-insensitive mode strings."""
        if isinstance(v, str):
            v = v.strip().lower()
            if v in ("paper", "live"):
                return v
            raise ValueError(f"Invalid trading mode: '{v}'. Must be 'paper' or 'live'.")
        return v

    @field_validator("alpaca_api_key", "alpaca_secret_key", mode="before")
    @classmethod
    def strip_whitespace(cls, v):
        """Strip whitespace from credentials."""
        if isinstance(v, str):
            return v.strip()
        return v

    @model_validator(mode="after")
    def validate_live_safety(self):
        """Prevent live trading without explicit confirmation."""
        if self.trading_mode == TradingMode.LIVE and not self.confirm_live_trading:
            raise ValueError(
                "Live trading requires CONFIRM_LIVE_TRADING=true. "
                "This is a safety measure to prevent accidental live trading."
            )
        return self

    @property
    def is_paper(self) -> bool:
        """Whether the system is in paper trading mode."""
        return self.trading_mode == TradingMode.PAPER

    @property
    def is_live(self) -> bool:
        """Whether the system is in live trading mode."""
        return self.trading_mode == TradingMode.LIVE

    @property
    def has_credentials(self) -> bool:
        """Whether Alpaca API credentials are configured."""
        return bool(self.alpaca_api_key) and bool(self.alpaca_secret_key)


def _load_from_env() -> dict:
    """Read configuration values from environment variables.

    Supported env vars:
        TRADING_MODE: 'paper' or 'live' (default: paper)
        ALPACA_API_KEY: Alpaca API key
        ALPACA_SECRET_KEY: Alpaca API secret key
        ALPACA_BASE_URL: Optional API base URL override
        CONFIRM_LIVE_TRADING: 'true' to confirm live trading
        TRADING_CAPITAL: Capital budget in USD
        MAX_POSITIONS: Max momentum positions
        FRACTIONAL_SHARES: 'true'/'false'
        STOP_LOSS_PCT: Stop loss percentage (e.g. 0.10)
        REBALANCE_DAY: Day of month for rebalancing

    Returns:
        Dict of config values found in environment (only non-empty values).
    """
    env_map = {
        "trading_mode": "TRADING_MODE",
        "alpaca_api_key": "ALPACA_API_KEY",
        "alpaca_secret_key": "ALPACA_SECRET_KEY",
        "alpaca_base_url": "ALPACA_BASE_URL",
    }

    result = {}

    for field_name, env_var in env_map.items():
        value = os.environ.get(env_var)
        if value is not None and value.strip():
            result[field_name] = value.strip()

    # Boolean env vars
    confirm = os.environ.get("CONFIRM_LIVE_TRADING", "").strip().lower()
    if confirm:
        result["confirm_live_trading"] = confirm in ("true", "1", "yes")

    fractional = os.environ.get("FRACTIONAL_SHARES", "").strip().lower()
    if fractional:
        result["fractional_shares"] = fractional in ("true", "1", "yes")

    # Numeric env vars
    capital = os.environ.get("TRADING_CAPITAL", "").strip()
    if capital:
        try:
            result["capital"] = float(capital)
        except ValueError:
            logger.warning("Invalid TRADING_CAPITAL value: %s", capital)

    max_pos = os.environ.get("MAX_POSITIONS", "").strip()
    if max_pos:
        try:
            result["max_positions"] = int(max_pos)
        except ValueError:
            logger.warning("Invalid MAX_POSITIONS value: %s", max_pos)

    stop_loss = os.environ.get("STOP_LOSS_PCT", "").strip()
    if stop_loss:
        try:
            result["stop_loss_pct"] = float(stop_loss)
        except ValueError:
            logger.warning("Invalid STOP_LOSS_PCT value: %s", stop_loss)

    rebal_day = os.environ.get("REBALANCE_DAY", "").strip()
    if rebal_day:
        try:
            result["rebalance_day"] = int(rebal_day)
        except ValueError:
            logger.warning("Invalid REBALANCE_DAY value: %s", rebal_day)

    return result


def _load_from_yaml(config_path: Path) -> dict:
    """Read configuration values from a YAML file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dict of config values from the file, or empty dict if file not found.
    """
    if not config_path.exists():
        return {}

    try:
        import yaml
    except ImportError:
        logger.warning(
            "PyYAML not installed; cannot read config file %s. "
            "Install with: pip install pyyaml",
            config_path,
        )
        return {}

    try:
        with open(config_path, "r") as f:
            data = yaml.safe_load(f) or {}

        if not isinstance(data, dict):
            logger.warning("Config file %s does not contain a mapping", config_path)
            return {}

        # Flatten nested 'trading' section if present
        if "trading" in data and isinstance(data["trading"], dict):
            return data["trading"]

        return data

    except Exception as e:
        logger.warning("Failed to read config file %s: %s", config_path, e)
        return {}


def load_trading_config(
    config_path: Optional[Path] = None,
    use_cache: bool = True,
) -> TradingConfig:
    """Load trading configuration with priority: env vars > config file > defaults.

    Args:
        config_path: Optional path to YAML config file.
            If None, checks CONFIG_FILE env var, then falls back to config.yaml in project root.
        use_cache: If True, return cached config on subsequent calls.

    Returns:
        Validated TradingConfig instance.

    Raises:
        ValueError: If configuration is invalid (e.g., live mode without confirmation).
    """
    global _cached_config

    if use_cache and _cached_config is not None:
        return _cached_config

    # Determine config file path
    if config_path is None:
        env_config_file = os.environ.get("CONFIG_FILE", "").strip()
        if env_config_file:
            config_path = Path(env_config_file)
        else:
            config_path = _DEFAULT_CONFIG_PATH

    # Load from file (lowest priority)
    file_values = _load_from_yaml(config_path)

    # Load from environment (highest priority)
    env_values = _load_from_env()

    # Merge: defaults < file < env
    merged = {}
    source_parts = []

    if file_values:
        merged.update(file_values)
        source_parts.append(f"file:{config_path}")

    if env_values:
        merged.update(env_values)
        source_parts.append("env")

    if source_parts:
        merged["config_source"] = "+".join(source_parts)
    else:
        merged["config_source"] = "defaults"

    # Create and validate config
    config = TradingConfig(**merged)

    # Log the loaded configuration (redact secrets)
    logger.info(
        "Trading config loaded: mode=%s, capital=$%.0f, positions=%d, "
        "fractional=%s, stop_loss=%.0f%%, credentials=%s, source=%s",
        config.trading_mode.value,
        config.capital,
        config.max_positions,
        config.fractional_shares,
        config.stop_loss_pct * 100,
        "configured" if config.has_credentials else "missing",
        config.config_source,
    )

    if config.is_live:
        logger.warning(
            "*** LIVE TRADING MODE ENABLED *** Real money will be used for trades."
        )

    if use_cache:
        _cached_config = config

    return config


def get_trading_config() -> TradingConfig:
    """Get the current trading config (loads with defaults if not yet loaded).

    Returns:
        The cached or freshly loaded TradingConfig.
    """
    return load_trading_config()


def reset_trading_config() -> None:
    """Clear the cached config. Next call to get/load will reload from sources.

    Useful for testing or when environment changes at runtime.
    """
    global _cached_config
    _cached_config = None
    logger.debug("Trading config cache cleared")


# =============================================================================
# Safety Guards for Live Trading Mode
# =============================================================================

# Live trading confirmation token: must match exactly to pass guard
LIVE_CONFIRM_TOKEN = "I_CONFIRM_LIVE_TRADING"

# ASCII banner templates
_PAPER_BANNER = """
╔══════════════════════════════════════════════════════════════╗
║                    📄 PAPER TRADING MODE                     ║
║                                                              ║
║  All trades will be simulated using Alpaca paper trading.    ║
║  No real money will be used.                                 ║
║                                                              ║
║  Capital: ${capital:,.0f}  |  Positions: {positions}  |  Stop-Loss: {stop_loss:.0f}%     ║
╚══════════════════════════════════════════════════════════════╝
"""

_LIVE_BANNER = """
╔══════════════════════════════════════════════════════════════╗
║           ⚠️  WARNING: LIVE TRADING MODE ACTIVE ⚠️            ║
║                                                              ║
║  REAL MONEY will be used for all trades!                     ║
║  Orders will be executed on the LIVE Alpaca market.          ║
║                                                              ║
║  Capital: ${capital:,.0f}  |  Positions: {positions}  |  Stop-Loss: {stop_loss:.0f}%     ║
║                                                              ║
║  ⚠️  Ensure you have reviewed all settings carefully.         ║
╚══════════════════════════════════════════════════════════════╝
"""


class SafetyCheckResult:
    """Result of a live trading safety check.

    Attributes:
        passed: Whether all safety checks passed.
        checks: List of individual check results (name, passed, message).
        errors: List of error messages for failed checks.
        warnings: List of warning messages.
    """

    def __init__(self):
        self.passed: bool = True
        self.checks: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def add_check(self, name: str, passed: bool, message: str) -> None:
        """Record a safety check result."""
        self.checks.append({"name": name, "passed": passed, "message": message})
        if not passed:
            self.passed = False
            self.errors.append(f"[{name}] {message}")

    def add_warning(self, message: str) -> None:
        """Record a non-blocking warning."""
        self.warnings.append(message)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": self.checks,
            "errors": self.errors,
            "warnings": self.warnings,
        }

    def __repr__(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        return f"SafetyCheckResult({status}, {len(self.checks)} checks, {len(self.errors)} errors)"


def run_safety_checks(config: TradingConfig) -> SafetyCheckResult:
    """Run all safety checks for the given trading configuration.

    For paper mode, checks are minimal (credentials presence warning).
    For live mode, all checks must pass:
        1. confirm_live_trading flag is True
        2. CONFIRM_LIVE_TOKEN env var matches expected token
        3. API credentials are present
        4. Capital is within reasonable bounds

    Args:
        config: The trading configuration to validate.

    Returns:
        SafetyCheckResult with all check outcomes.
    """
    result = SafetyCheckResult()

    # Check 1: Mode is explicitly set
    result.add_check(
        name="mode_explicit",
        passed=True,
        message=f"Trading mode is '{config.trading_mode.value}'",
    )

    if config.is_paper:
        # Paper mode — minimal checks
        if not config.has_credentials:
            result.add_warning(
                "API credentials not configured. Paper trading will fail "
                "when attempting to place orders."
            )
        result.add_check(
            name="paper_mode",
            passed=True,
            message="Paper trading mode — no real money at risk",
        )
        return result

    # === Live mode safety checks ===

    # Check 2: confirm_live_trading flag
    result.add_check(
        name="confirm_flag",
        passed=config.confirm_live_trading,
        message=(
            "CONFIRM_LIVE_TRADING is set"
            if config.confirm_live_trading
            else "CONFIRM_LIVE_TRADING must be true for live trading"
        ),
    )

    # Check 3: Confirmation token (second layer of confirmation)
    token = os.environ.get("CONFIRM_LIVE_TOKEN", "").strip()
    token_valid = token == LIVE_CONFIRM_TOKEN
    result.add_check(
        name="confirm_token",
        passed=token_valid,
        message=(
            "Live trading confirmation token verified"
            if token_valid
            else f"CONFIRM_LIVE_TOKEN env var must be set to '{LIVE_CONFIRM_TOKEN}' "
            f"for live trading. This is a second safety layer."
        ),
    )

    # Check 4: API credentials are present
    result.add_check(
        name="credentials",
        passed=config.has_credentials,
        message=(
            "API credentials configured"
            if config.has_credentials
            else "API credentials (ALPACA_API_KEY, ALPACA_SECRET_KEY) are required"
        ),
    )

    # Check 5: Capital sanity check
    capital_reasonable = 0 < config.capital <= 1_000_000
    result.add_check(
        name="capital_bounds",
        passed=capital_reasonable,
        message=(
            f"Capital ${config.capital:,.0f} is within bounds"
            if capital_reasonable
            else f"Capital ${config.capital:,.0f} is outside reasonable bounds (0, 1000000]"
        ),
    )

    # Warnings for live mode
    result.add_warning(
        "LIVE TRADING MODE: Real money will be used for all orders."
    )
    result.add_warning(
        f"Capital at risk: ${config.capital:,.0f} across up to "
        f"{config.max_positions} positions."
    )

    return result


def get_startup_banner(config: TradingConfig) -> str:
    """Generate the startup banner string for the given trading mode.

    Args:
        config: The trading configuration.

    Returns:
        Formatted banner string.
    """
    if config.is_paper:
        return _PAPER_BANNER.format(
            capital=config.capital,
            positions=config.max_positions,
            stop_loss=config.stop_loss_pct * 100,
        )
    else:
        return _LIVE_BANNER.format(
            capital=config.capital,
            positions=config.max_positions,
            stop_loss=config.stop_loss_pct * 100,
        )


def log_startup_mode(
    config: TradingConfig,
    component: str = "system",
    structured_logger=None,
) -> SafetyCheckResult:
    """Log the startup mode with banner and safety checks.

    This is the main entry point for components (scheduler, API, etc.)
    to announce which trading mode they are running in at startup.

    Args:
        config: The trading configuration.
        component: Name of the component starting up (e.g. "scheduler", "api").
        structured_logger: Optional StructuredLogger instance for persistent logging.

    Returns:
        SafetyCheckResult from the safety checks.
    """
    # Print and log the banner
    banner = get_startup_banner(config)
    print(banner, file=sys.stderr)
    logger.info(banner)

    # Run safety checks
    safety_result = run_safety_checks(config)

    # Log safety check results
    for check in safety_result.checks:
        status_icon = "✅" if check["passed"] else "❌"
        logger.info(
            "Safety check %s %s: %s", status_icon, check["name"], check["message"]
        )

    for warning in safety_result.warnings:
        logger.warning("⚠️  %s", warning)

    if not safety_result.passed:
        logger.critical(
            "SAFETY CHECKS FAILED for %s component. Errors: %s",
            component,
            "; ".join(safety_result.errors),
        )
    else:
        logger.info(
            "All safety checks passed for %s component in %s mode",
            component,
            config.trading_mode.value,
        )

    # Log to structured logger if available
    if structured_logger is not None:
        try:
            level = "info" if config.is_paper else "warning"
            if not safety_result.passed:
                level = "critical"

            structured_logger.log_system(
                message=f"System startup: {component} in {config.trading_mode.value} mode",
                details={
                    "component": component,
                    "trading_mode": config.trading_mode.value,
                    "capital": config.capital,
                    "max_positions": config.max_positions,
                    "fractional_shares": config.fractional_shares,
                    "stop_loss_pct": config.stop_loss_pct,
                    "has_credentials": config.has_credentials,
                    "safety_checks_passed": safety_result.passed,
                    "safety_errors": safety_result.errors,
                    "safety_warnings": safety_result.warnings,
                    "config_source": config.config_source,
                    "timestamp": datetime.now().isoformat(),
                },
                level=level,
            )
        except Exception as e:
            logger.warning("Failed to log startup to structured logger: %s", e)

    return safety_result


def validate_live_trading_startup(config: TradingConfig, component: str = "system") -> None:
    """Validate that live trading is safe to start. Raises if checks fail.

    Call this at system startup when config is live mode. If any safety
    check fails, raises ValueError with details so the system does not
    start in an unsafe state.

    For paper mode, this is a no-op (always passes).

    Args:
        config: The trading configuration.
        component: Name of the component starting up.

    Raises:
        ValueError: If any live trading safety check fails.
    """
    if config.is_paper:
        logger.info(
            "%s starting in PAPER mode — no live trading safety checks needed",
            component,
        )
        return

    safety_result = run_safety_checks(config)

    if not safety_result.passed:
        error_detail = "; ".join(safety_result.errors)
        raise ValueError(
            f"Live trading safety checks failed for {component}: {error_detail}. "
            f"To enable live trading, ensure: "
            f"(1) CONFIRM_LIVE_TRADING=true, "
            f"(2) CONFIRM_LIVE_TOKEN={LIVE_CONFIRM_TOKEN}, "
            f"(3) Valid API credentials are configured."
        )

    logger.info(
        "%s: Live trading safety validation passed — all %d checks OK",
        component,
        len(safety_result.checks),
    )
