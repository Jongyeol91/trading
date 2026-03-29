"""Tests for live trading safety guards and confirmation mechanisms."""

import logging
import os
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.config.trading_mode import (
    LIVE_CONFIRM_TOKEN,
    SafetyCheckResult,
    TradingConfig,
    TradingMode,
    get_startup_banner,
    log_startup_mode,
    reset_trading_config,
    run_safety_checks,
    validate_live_trading_startup,
)


# ---------------------------------------------------------------------------
# SafetyCheckResult
# ---------------------------------------------------------------------------

class TestSafetyCheckResult:
    def test_initial_state_passes(self):
        result = SafetyCheckResult()
        assert result.passed is True
        assert result.checks == []
        assert result.errors == []
        assert result.warnings == []

    def test_add_passing_check(self):
        result = SafetyCheckResult()
        result.add_check("test_check", True, "All good")
        assert result.passed is True
        assert len(result.checks) == 1
        assert result.checks[0]["name"] == "test_check"
        assert result.checks[0]["passed"] is True
        assert result.errors == []

    def test_add_failing_check(self):
        result = SafetyCheckResult()
        result.add_check("test_check", False, "Something failed")
        assert result.passed is False
        assert len(result.errors) == 1
        assert "[test_check]" in result.errors[0]

    def test_add_warning(self):
        result = SafetyCheckResult()
        result.add_warning("Be careful")
        assert result.passed is True  # Warnings don't affect pass/fail
        assert len(result.warnings) == 1

    def test_multiple_checks_one_failure(self):
        result = SafetyCheckResult()
        result.add_check("check_a", True, "OK")
        result.add_check("check_b", False, "Failed")
        result.add_check("check_c", True, "OK")
        assert result.passed is False
        assert len(result.checks) == 3
        assert len(result.errors) == 1

    def test_to_dict(self):
        result = SafetyCheckResult()
        result.add_check("check", True, "OK")
        result.add_warning("Heads up")
        d = result.to_dict()
        assert d["passed"] is True
        assert len(d["checks"]) == 1
        assert len(d["warnings"]) == 1

    def test_repr(self):
        result = SafetyCheckResult()
        result.add_check("ok", True, "ok")
        assert "PASSED" in repr(result)

        result.add_check("fail", False, "bad")
        assert "FAILED" in repr(result)


# ---------------------------------------------------------------------------
# run_safety_checks — paper mode
# ---------------------------------------------------------------------------

class TestSafetyChecksPaperMode:
    def test_paper_mode_passes_without_credentials(self):
        config = TradingConfig(trading_mode="paper")
        result = run_safety_checks(config)
        assert result.passed is True
        # Should have a warning about missing credentials
        assert any("credentials" in w.lower() for w in result.warnings)

    def test_paper_mode_passes_with_credentials(self):
        config = TradingConfig(
            trading_mode="paper",
            alpaca_api_key="key",
            alpaca_secret_key="secret",
        )
        result = run_safety_checks(config)
        assert result.passed is True
        # No credential warning
        assert not any("credentials" in w.lower() for w in result.warnings)

    def test_paper_mode_has_mode_check(self):
        config = TradingConfig(trading_mode="paper")
        result = run_safety_checks(config)
        mode_checks = [c for c in result.checks if c["name"] == "mode_explicit"]
        assert len(mode_checks) == 1
        assert mode_checks[0]["passed"] is True

    def test_paper_mode_has_paper_check(self):
        config = TradingConfig(trading_mode="paper")
        result = run_safety_checks(config)
        paper_checks = [c for c in result.checks if c["name"] == "paper_mode"]
        assert len(paper_checks) == 1
        assert paper_checks[0]["passed"] is True


# ---------------------------------------------------------------------------
# run_safety_checks — live mode
# ---------------------------------------------------------------------------

class TestSafetyChecksLiveMode:
    def _make_live_config(self, **kwargs):
        defaults = {
            "trading_mode": "live",
            "confirm_live_trading": True,
            "alpaca_api_key": "test-key",
            "alpaca_secret_key": "test-secret",
            "capital": 3700.0,
        }
        defaults.update(kwargs)
        return TradingConfig(**defaults)

    def test_live_mode_all_checks_pass_with_token(self):
        config = self._make_live_config()
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            result = run_safety_checks(config)
        assert result.passed is True
        assert len(result.errors) == 0

    def test_live_mode_fails_without_confirm_token(self):
        config = self._make_live_config()
        with patch.dict(os.environ, {}, clear=True):
            result = run_safety_checks(config)
        assert result.passed is False
        assert any("confirm_token" in e for e in result.errors)

    def test_live_mode_fails_with_wrong_token(self):
        config = self._make_live_config()
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": "wrong_token"}):
            result = run_safety_checks(config)
        assert result.passed is False
        assert any("confirm_token" in e for e in result.errors)

    def test_live_mode_fails_without_credentials(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
            alpaca_api_key="",
            alpaca_secret_key="",
        )
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            result = run_safety_checks(config)
        assert result.passed is False
        assert any("credentials" in e for e in result.errors)

    def test_live_mode_fails_with_zero_capital(self):
        config = self._make_live_config(capital=0)
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            result = run_safety_checks(config)
        assert result.passed is False
        assert any("capital" in e.lower() for e in result.errors)

    def test_live_mode_fails_with_excessive_capital(self):
        config = self._make_live_config(capital=2_000_000)
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            result = run_safety_checks(config)
        assert result.passed is False
        assert any("capital" in e.lower() for e in result.errors)

    def test_live_mode_has_all_expected_checks(self):
        config = self._make_live_config()
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            result = run_safety_checks(config)
        check_names = {c["name"] for c in result.checks}
        assert "mode_explicit" in check_names
        assert "confirm_flag" in check_names
        assert "confirm_token" in check_names
        assert "credentials" in check_names
        assert "capital_bounds" in check_names

    def test_live_mode_has_risk_warnings(self):
        config = self._make_live_config()
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            result = run_safety_checks(config)
        assert any("real money" in w.lower() for w in result.warnings)
        assert any("capital" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# get_startup_banner
# ---------------------------------------------------------------------------

class TestStartupBanner:
    def test_paper_banner_contains_paper(self):
        config = TradingConfig(trading_mode="paper")
        banner = get_startup_banner(config)
        assert "PAPER" in banner

    def test_paper_banner_contains_capital(self):
        config = TradingConfig(trading_mode="paper", capital=3700)
        banner = get_startup_banner(config)
        assert "$3,700" in banner

    def test_live_banner_contains_warning(self):
        config = TradingConfig(trading_mode="live", confirm_live_trading=True)
        banner = get_startup_banner(config)
        assert "WARNING" in banner
        assert "LIVE" in banner

    def test_live_banner_contains_real_money(self):
        config = TradingConfig(trading_mode="live", confirm_live_trading=True)
        banner = get_startup_banner(config)
        assert "REAL MONEY" in banner

    def test_banner_contains_positions(self):
        config = TradingConfig(trading_mode="paper", max_positions=10)
        banner = get_startup_banner(config)
        assert "10" in banner

    def test_banner_contains_stop_loss(self):
        config = TradingConfig(trading_mode="paper", stop_loss_pct=0.10)
        banner = get_startup_banner(config)
        assert "10%" in banner


# ---------------------------------------------------------------------------
# log_startup_mode
# ---------------------------------------------------------------------------

class TestLogStartupMode:
    def test_paper_mode_returns_passing_result(self):
        config = TradingConfig(trading_mode="paper")
        result = log_startup_mode(config, component="test")
        assert result.passed is True

    def test_live_mode_with_full_confirmation(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
            alpaca_api_key="key",
            alpaca_secret_key="secret",
        )
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            result = log_startup_mode(config, component="test")
        assert result.passed is True

    def test_live_mode_without_token_fails(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
            alpaca_api_key="key",
            alpaca_secret_key="secret",
        )
        with patch.dict(os.environ, {}, clear=True):
            result = log_startup_mode(config, component="test")
        assert result.passed is False

    def test_structured_logger_called_for_paper(self):
        config = TradingConfig(trading_mode="paper")
        mock_logger = MagicMock()
        log_startup_mode(config, component="test", structured_logger=mock_logger)
        mock_logger.log_system.assert_called_once()
        call_kwargs = mock_logger.log_system.call_args
        assert "paper" in call_kwargs.kwargs.get("message", call_kwargs[0][0] if call_kwargs[0] else "")

    def test_structured_logger_called_for_live(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
            alpaca_api_key="key",
            alpaca_secret_key="secret",
        )
        mock_logger = MagicMock()
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            log_startup_mode(config, component="test", structured_logger=mock_logger)
        mock_logger.log_system.assert_called_once()
        call_args = mock_logger.log_system.call_args
        # Live mode should log at warning level
        assert call_args.kwargs.get("level") == "warning" or call_args[1].get("level") == "warning"

    def test_structured_logger_failure_doesnt_crash(self):
        config = TradingConfig(trading_mode="paper")
        mock_logger = MagicMock()
        mock_logger.log_system.side_effect = Exception("DB error")
        # Should not raise
        result = log_startup_mode(config, component="test", structured_logger=mock_logger)
        assert result.passed is True


# ---------------------------------------------------------------------------
# validate_live_trading_startup
# ---------------------------------------------------------------------------

class TestValidateLiveTradingStartup:
    def test_paper_mode_always_passes(self):
        config = TradingConfig(trading_mode="paper")
        # Should not raise
        validate_live_trading_startup(config, component="test")

    def test_live_mode_with_full_confirmation_passes(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
            alpaca_api_key="key",
            alpaca_secret_key="secret",
        )
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            validate_live_trading_startup(config, component="test")

    def test_live_mode_without_token_raises(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
            alpaca_api_key="key",
            alpaca_secret_key="secret",
        )
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="safety checks failed"):
                validate_live_trading_startup(config, component="test")

    def test_live_mode_without_credentials_raises(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
        )
        with patch.dict(os.environ, {"CONFIRM_LIVE_TOKEN": LIVE_CONFIRM_TOKEN}):
            with pytest.raises(ValueError, match="safety checks failed"):
                validate_live_trading_startup(config, component="test")

    def test_error_message_contains_instructions(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
        )
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError) as exc_info:
                validate_live_trading_startup(config, component="test")
            error_msg = str(exc_info.value)
            assert "CONFIRM_LIVE_TRADING" in error_msg
            assert "CONFIRM_LIVE_TOKEN" in error_msg
            assert LIVE_CONFIRM_TOKEN in error_msg

    def test_error_message_includes_component(self):
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
        )
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="scheduler"):
                validate_live_trading_startup(config, component="scheduler")


# ---------------------------------------------------------------------------
# LIVE_CONFIRM_TOKEN constant
# ---------------------------------------------------------------------------

class TestLiveConfirmToken:
    def test_token_is_not_empty(self):
        assert len(LIVE_CONFIRM_TOKEN) > 0

    def test_token_is_specific_value(self):
        assert LIVE_CONFIRM_TOKEN == "I_CONFIRM_LIVE_TRADING"


# ---------------------------------------------------------------------------
# Integration: multiple failures accumulate
# ---------------------------------------------------------------------------

class TestMultipleFailures:
    def test_all_live_checks_fail_together(self):
        """When everything is misconfigured for live, all checks should fail."""
        config = TradingConfig(
            trading_mode="live",
            confirm_live_trading=True,
            alpaca_api_key="",
            alpaca_secret_key="",
            capital=0,
        )
        with patch.dict(os.environ, {}, clear=True):
            result = run_safety_checks(config)
        assert result.passed is False
        # Should have multiple errors
        assert len(result.errors) >= 2  # token, credentials, capital at minimum
        check_names_failed = [
            c["name"] for c in result.checks if not c["passed"]
        ]
        assert "confirm_token" in check_names_failed
        assert "credentials" in check_names_failed
        assert "capital_bounds" in check_names_failed
