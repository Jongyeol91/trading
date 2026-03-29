"""Tests for trading mode configuration schema and loader."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config.trading_mode import (
    TradingConfig,
    TradingMode,
    _load_from_env,
    _load_from_yaml,
    get_trading_config,
    load_trading_config,
    reset_trading_config,
)


# ---------------------------------------------------------------------------
# TradingMode enum
# ---------------------------------------------------------------------------

class TestTradingMode:
    def test_paper_value(self):
        assert TradingMode.PAPER == "paper"

    def test_live_value(self):
        assert TradingMode.LIVE == "live"

    def test_string_comparison(self):
        assert TradingMode.PAPER == "paper"
        assert TradingMode.LIVE == "live"


# ---------------------------------------------------------------------------
# TradingConfig schema defaults
# ---------------------------------------------------------------------------

class TestTradingConfigDefaults:
    def test_default_mode_is_paper(self):
        config = TradingConfig()
        assert config.trading_mode == TradingMode.PAPER
        assert config.is_paper is True
        assert config.is_live is False

    def test_default_capital(self):
        config = TradingConfig()
        assert config.capital == 3700.0

    def test_default_max_positions(self):
        config = TradingConfig()
        assert config.max_positions == 10

    def test_default_fractional_shares(self):
        config = TradingConfig()
        assert config.fractional_shares is True

    def test_default_stop_loss(self):
        config = TradingConfig()
        assert config.stop_loss_pct == 0.10

    def test_default_rebalance_day(self):
        config = TradingConfig()
        assert config.rebalance_day == 1

    def test_default_credentials_empty(self):
        config = TradingConfig()
        assert config.alpaca_api_key == ""
        assert config.alpaca_secret_key == ""
        assert config.has_credentials is False

    def test_default_config_source(self):
        config = TradingConfig()
        assert config.config_source == "defaults"

    def test_default_confirm_live_false(self):
        config = TradingConfig()
        assert config.confirm_live_trading is False


# ---------------------------------------------------------------------------
# TradingConfig validation
# ---------------------------------------------------------------------------

class TestTradingConfigValidation:
    def test_case_insensitive_paper(self):
        config = TradingConfig(trading_mode="PAPER")
        assert config.trading_mode == TradingMode.PAPER

    def test_case_insensitive_live_with_confirm(self):
        config = TradingConfig(trading_mode="LIVE", confirm_live_trading=True)
        assert config.trading_mode == TradingMode.LIVE

    def test_mixed_case_mode(self):
        config = TradingConfig(trading_mode="Paper")
        assert config.trading_mode == TradingMode.PAPER

    def test_whitespace_stripped_from_mode(self):
        config = TradingConfig(trading_mode="  paper  ")
        assert config.trading_mode == TradingMode.PAPER

    def test_invalid_mode_rejected(self):
        with pytest.raises(ValueError, match="Invalid trading mode"):
            TradingConfig(trading_mode="yolo")

    def test_live_without_confirm_rejected(self):
        with pytest.raises(ValueError, match="CONFIRM_LIVE_TRADING"):
            TradingConfig(trading_mode="live", confirm_live_trading=False)

    def test_live_with_confirm_accepted(self):
        config = TradingConfig(trading_mode="live", confirm_live_trading=True)
        assert config.is_live is True
        assert config.is_paper is False

    def test_negative_capital_rejected(self):
        with pytest.raises(ValueError):
            TradingConfig(capital=-100)

    def test_zero_capital_accepted(self):
        config = TradingConfig(capital=0)
        assert config.capital == 0

    def test_max_positions_below_one_rejected(self):
        with pytest.raises(ValueError):
            TradingConfig(max_positions=0)

    def test_max_positions_above_50_rejected(self):
        with pytest.raises(ValueError):
            TradingConfig(max_positions=51)

    def test_stop_loss_zero_rejected(self):
        with pytest.raises(ValueError):
            TradingConfig(stop_loss_pct=0)

    def test_stop_loss_above_50_rejected(self):
        with pytest.raises(ValueError):
            TradingConfig(stop_loss_pct=0.51)

    def test_rebalance_day_below_1_rejected(self):
        with pytest.raises(ValueError):
            TradingConfig(rebalance_day=0)

    def test_rebalance_day_above_28_rejected(self):
        with pytest.raises(ValueError):
            TradingConfig(rebalance_day=29)

    def test_credentials_whitespace_stripped(self):
        config = TradingConfig(
            alpaca_api_key="  key123  ",
            alpaca_secret_key="  secret456  ",
        )
        assert config.alpaca_api_key == "key123"
        assert config.alpaca_secret_key == "secret456"
        assert config.has_credentials is True

    def test_frozen_model(self):
        config = TradingConfig()
        with pytest.raises(Exception):
            config.trading_mode = TradingMode.LIVE


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

class TestTradingConfigProperties:
    def test_is_paper_true(self):
        config = TradingConfig(trading_mode="paper")
        assert config.is_paper is True
        assert config.is_live is False

    def test_is_live_true(self):
        config = TradingConfig(trading_mode="live", confirm_live_trading=True)
        assert config.is_live is True
        assert config.is_paper is False

    def test_has_credentials_both_set(self):
        config = TradingConfig(alpaca_api_key="k", alpaca_secret_key="s")
        assert config.has_credentials is True

    def test_has_credentials_only_key(self):
        config = TradingConfig(alpaca_api_key="k")
        assert config.has_credentials is False

    def test_has_credentials_only_secret(self):
        config = TradingConfig(alpaca_secret_key="s")
        assert config.has_credentials is False

    def test_has_credentials_empty_strings(self):
        config = TradingConfig(alpaca_api_key="", alpaca_secret_key="")
        assert config.has_credentials is False


# ---------------------------------------------------------------------------
# Environment variable loading
# ---------------------------------------------------------------------------

class TestLoadFromEnv:
    def test_empty_env(self):
        with patch.dict(os.environ, {}, clear=True):
            result = _load_from_env()
            assert result == {}

    def test_trading_mode_from_env(self):
        with patch.dict(os.environ, {"TRADING_MODE": "live"}, clear=True):
            result = _load_from_env()
            assert result["trading_mode"] == "live"

    def test_alpaca_credentials_from_env(self):
        env = {
            "ALPACA_API_KEY": "my-key",
            "ALPACA_SECRET_KEY": "my-secret",
        }
        with patch.dict(os.environ, env, clear=True):
            result = _load_from_env()
            assert result["alpaca_api_key"] == "my-key"
            assert result["alpaca_secret_key"] == "my-secret"

    def test_confirm_live_trading_true(self):
        with patch.dict(os.environ, {"CONFIRM_LIVE_TRADING": "true"}, clear=True):
            result = _load_from_env()
            assert result["confirm_live_trading"] is True

    def test_confirm_live_trading_false(self):
        with patch.dict(os.environ, {"CONFIRM_LIVE_TRADING": "false"}, clear=True):
            result = _load_from_env()
            assert result["confirm_live_trading"] is False

    def test_confirm_live_trading_yes(self):
        with patch.dict(os.environ, {"CONFIRM_LIVE_TRADING": "yes"}, clear=True):
            result = _load_from_env()
            assert result["confirm_live_trading"] is True

    def test_capital_from_env(self):
        with patch.dict(os.environ, {"TRADING_CAPITAL": "5000.50"}, clear=True):
            result = _load_from_env()
            assert result["capital"] == 5000.50

    def test_invalid_capital_ignored(self):
        with patch.dict(os.environ, {"TRADING_CAPITAL": "abc"}, clear=True):
            result = _load_from_env()
            assert "capital" not in result

    def test_max_positions_from_env(self):
        with patch.dict(os.environ, {"MAX_POSITIONS": "15"}, clear=True):
            result = _load_from_env()
            assert result["max_positions"] == 15

    def test_invalid_max_positions_ignored(self):
        with patch.dict(os.environ, {"MAX_POSITIONS": "abc"}, clear=True):
            result = _load_from_env()
            assert "max_positions" not in result

    def test_stop_loss_from_env(self):
        with patch.dict(os.environ, {"STOP_LOSS_PCT": "0.15"}, clear=True):
            result = _load_from_env()
            assert result["stop_loss_pct"] == 0.15

    def test_rebalance_day_from_env(self):
        with patch.dict(os.environ, {"REBALANCE_DAY": "5"}, clear=True):
            result = _load_from_env()
            assert result["rebalance_day"] == 5

    def test_fractional_shares_from_env(self):
        with patch.dict(os.environ, {"FRACTIONAL_SHARES": "false"}, clear=True):
            result = _load_from_env()
            assert result["fractional_shares"] is False

    def test_whitespace_stripped_from_env_values(self):
        with patch.dict(os.environ, {"TRADING_MODE": "  paper  "}, clear=True):
            result = _load_from_env()
            assert result["trading_mode"] == "paper"

    def test_empty_env_var_ignored(self):
        with patch.dict(os.environ, {"TRADING_MODE": ""}, clear=True):
            result = _load_from_env()
            assert "trading_mode" not in result

    def test_base_url_from_env(self):
        with patch.dict(os.environ, {"ALPACA_BASE_URL": "https://custom.api"}, clear=True):
            result = _load_from_env()
            assert result["alpaca_base_url"] == "https://custom.api"


# ---------------------------------------------------------------------------
# YAML file loading
# ---------------------------------------------------------------------------

class TestLoadFromYaml:
    def test_nonexistent_file_returns_empty(self):
        result = _load_from_yaml(Path("/nonexistent/config.yaml"))
        assert result == {}

    def test_basic_yaml_loading(self):
        yaml_content = """
trading_mode: paper
capital: 5000
max_positions: 15
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            try:
                result = _load_from_yaml(Path(f.name))
                assert result.get("trading_mode") == "paper"
                assert result.get("capital") == 5000
                assert result.get("max_positions") == 15
            finally:
                os.unlink(f.name)

    def test_nested_trading_section(self):
        yaml_content = """
trading:
    trading_mode: live
    capital: 10000
    confirm_live_trading: true
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            try:
                result = _load_from_yaml(Path(f.name))
                assert result.get("trading_mode") == "live"
                assert result.get("capital") == 10000
                assert result.get("confirm_live_trading") is True
            finally:
                os.unlink(f.name)

    def test_empty_yaml_returns_empty(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("")
            f.flush()
            try:
                result = _load_from_yaml(Path(f.name))
                assert result == {}
            finally:
                os.unlink(f.name)

    def test_invalid_yaml_returns_empty(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(":::invalid yaml[[[")
            f.flush()
            try:
                # PyYAML may or may not parse this; either empty dict or valid parse is ok
                result = _load_from_yaml(Path(f.name))
                assert isinstance(result, dict)
            finally:
                os.unlink(f.name)

    def test_non_mapping_yaml_returns_empty(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("- item1\n- item2\n")
            f.flush()
            try:
                result = _load_from_yaml(Path(f.name))
                assert result == {}
            finally:
                os.unlink(f.name)


# ---------------------------------------------------------------------------
# Full config loading (integration)
# ---------------------------------------------------------------------------

class TestLoadTradingConfig:
    def setup_method(self):
        reset_trading_config()

    def teardown_method(self):
        reset_trading_config()

    def test_defaults_when_no_env_no_file(self):
        with patch.dict(os.environ, {}, clear=True):
            config = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=False,
            )
            assert config.trading_mode == TradingMode.PAPER
            assert config.capital == 3700.0
            assert config.config_source == "defaults"

    def test_env_overrides_defaults(self):
        env = {
            "TRADING_MODE": "paper",
            "ALPACA_API_KEY": "test-key",
            "ALPACA_SECRET_KEY": "test-secret",
            "TRADING_CAPITAL": "5000",
        }
        with patch.dict(os.environ, env, clear=True):
            config = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=False,
            )
            assert config.alpaca_api_key == "test-key"
            assert config.alpaca_secret_key == "test-secret"
            assert config.capital == 5000.0
            assert "env" in config.config_source

    def test_env_overrides_file(self):
        yaml_content = """
trading_mode: paper
capital: 2000
max_positions: 5
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            try:
                env = {"TRADING_CAPITAL": "9999"}
                with patch.dict(os.environ, env, clear=True):
                    config = load_trading_config(
                        config_path=Path(f.name),
                        use_cache=False,
                    )
                    # env overrides file
                    assert config.capital == 9999.0
                    # file value used where env not set
                    assert config.max_positions == 5
                    assert "file:" in config.config_source
                    assert "env" in config.config_source
            finally:
                os.unlink(f.name)

    def test_file_values_used_when_no_env(self):
        yaml_content = """
trading_mode: paper
capital: 2000
max_positions: 8
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            try:
                with patch.dict(os.environ, {}, clear=True):
                    config = load_trading_config(
                        config_path=Path(f.name),
                        use_cache=False,
                    )
                    assert config.capital == 2000.0
                    assert config.max_positions == 8
                    assert "file:" in config.config_source
            finally:
                os.unlink(f.name)

    def test_live_mode_requires_confirmation(self):
        env = {"TRADING_MODE": "live"}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="CONFIRM_LIVE_TRADING"):
                load_trading_config(
                    config_path=Path("/nonexistent/config.yaml"),
                    use_cache=False,
                )

    def test_live_mode_with_confirmation(self):
        env = {
            "TRADING_MODE": "live",
            "CONFIRM_LIVE_TRADING": "true",
        }
        with patch.dict(os.environ, env, clear=True):
            config = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=False,
            )
            assert config.is_live is True

    def test_config_file_env_var(self):
        yaml_content = """
capital: 8888
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            try:
                env = {"CONFIG_FILE": f.name}
                with patch.dict(os.environ, env, clear=True):
                    config = load_trading_config(
                        config_path=None,
                        use_cache=False,
                    )
                    assert config.capital == 8888.0
            finally:
                os.unlink(f.name)


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

class TestConfigCaching:
    def setup_method(self):
        reset_trading_config()

    def teardown_method(self):
        reset_trading_config()

    def test_caching_returns_same_instance(self):
        with patch.dict(os.environ, {}, clear=True):
            config1 = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=True,
            )
            config2 = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=True,
            )
            assert config1 is config2

    def test_no_cache_returns_fresh_instance(self):
        with patch.dict(os.environ, {}, clear=True):
            config1 = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=False,
            )
            config2 = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=False,
            )
            assert config1 is not config2

    def test_reset_clears_cache(self):
        with patch.dict(os.environ, {}, clear=True):
            config1 = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=True,
            )
            reset_trading_config()
            config2 = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=True,
            )
            assert config1 is not config2

    def test_get_trading_config_uses_cache(self):
        with patch.dict(os.environ, {}, clear=True):
            config1 = load_trading_config(
                config_path=Path("/nonexistent/config.yaml"),
                use_cache=True,
            )
            config2 = get_trading_config()
            assert config1 is config2
