"""Tests for the trading calendar utility."""

from datetime import date

import pytest

from src.scheduler.trading_calendar import (
    first_trading_day_of_month,
    first_trading_days_in_range,
    is_first_trading_day_of_month,
    is_trading_day,
    next_trading_day,
    previous_trading_day,
    trading_days_in_range,
)


# ── is_trading_day ───────────────────────────────────────────────


class TestIsTradingDay:
    def test_regular_weekday_is_trading(self):
        # 2026-03-30 is Monday
        assert is_trading_day(date(2026, 3, 30)) is True

    def test_saturday_is_not_trading(self):
        assert is_trading_day(date(2026, 3, 28)) is False

    def test_sunday_is_not_trading(self):
        assert is_trading_day(date(2026, 3, 29)) is False

    def test_christmas_is_not_trading(self):
        # Dec 25, 2025 is Thursday — NYSE closed
        assert is_trading_day(date(2025, 12, 25)) is False

    def test_new_years_day_is_not_trading(self):
        # Jan 1, 2026 is Thursday — NYSE closed
        assert is_trading_day(date(2026, 1, 1)) is False

    def test_juneteenth_is_not_trading(self):
        # June 19, 2026 is Friday — NYSE closed
        assert is_trading_day(date(2026, 6, 19)) is False


# ── first_trading_day_of_month ───────────────────────────────────


class TestFirstTradingDayOfMonth:
    def test_jan_2026_new_years_on_thursday(self):
        # Jan 1, 2026 = Thursday (holiday), first trading day = Jan 2 (Fri)
        assert first_trading_day_of_month(2026, 1) == date(2026, 1, 2)

    def test_feb_2026_starts_on_sunday(self):
        # Feb 1, 2026 = Sunday → first trading day = Feb 2 (Mon)
        assert first_trading_day_of_month(2026, 2) == date(2026, 2, 2)

    def test_march_2026_starts_on_sunday(self):
        # Mar 1, 2026 = Sunday → first trading day = Mar 2 (Mon)
        assert first_trading_day_of_month(2026, 3) == date(2026, 3, 2)

    def test_april_2026_starts_on_wednesday(self):
        # Apr 1, 2026 = Wednesday → regular trading day
        assert first_trading_day_of_month(2026, 4) == date(2026, 4, 1)

    def test_sept_2025_labor_day(self):
        # Sep 1, 2025 = Monday (Labor Day) → first trading day = Sep 2
        assert first_trading_day_of_month(2025, 9) == date(2025, 9, 2)

    def test_year_2024_jan(self):
        # Jan 1, 2024 = Monday (holiday), Jan 2 = Tue
        assert first_trading_day_of_month(2024, 1) == date(2024, 1, 2)

    def test_normal_month_starts_on_weekday(self):
        # Jul 2025: Jul 1 = Tuesday, regular trading day
        assert first_trading_day_of_month(2025, 7) == date(2025, 7, 1)


# ── is_first_trading_day_of_month ────────────────────────────────


class TestIsFirstTradingDayOfMonth:
    def test_true_for_first_trading_day(self):
        ftd = first_trading_day_of_month(2026, 4)
        assert is_first_trading_day_of_month(ftd) is True

    def test_false_for_second_trading_day(self):
        ftd = first_trading_day_of_month(2026, 4)
        second = next_trading_day(ftd)
        assert is_first_trading_day_of_month(second) is False

    def test_false_for_weekend(self):
        assert is_first_trading_day_of_month(date(2026, 3, 28)) is False

    def test_false_for_holiday(self):
        # Jan 1, 2026 is a holiday, not the first trading day
        assert is_first_trading_day_of_month(date(2026, 1, 1)) is False


# ── next / previous trading day ──────────────────────────────────


class TestNextPreviousTradingDay:
    def test_next_from_friday_is_monday(self):
        # Mar 27, 2026 = Friday
        assert next_trading_day(date(2026, 3, 27)) == date(2026, 3, 30)

    def test_next_from_weekday(self):
        assert next_trading_day(date(2026, 3, 30)) == date(2026, 3, 31)

    def test_previous_from_monday_is_friday(self):
        assert previous_trading_day(date(2026, 3, 30)) == date(2026, 3, 27)

    def test_next_skips_holiday(self):
        # Dec 24, 2025 = Wed, Dec 25 = Thu (holiday), next = Dec 26 (Fri)
        assert next_trading_day(date(2025, 12, 24)) == date(2025, 12, 26)


# ── first_trading_days_in_range ──────────────────────────────────


class TestFirstTradingDaysInRange:
    def test_full_year_2026(self):
        days = first_trading_days_in_range(date(2026, 1, 1), date(2026, 12, 31))
        assert len(days) == 12
        # All should be in different months
        months = [d.month for d in days]
        assert months == list(range(1, 13))

    def test_partial_range(self):
        days = first_trading_days_in_range(date(2026, 3, 1), date(2026, 5, 31))
        assert len(days) == 3

    def test_empty_range(self):
        days = first_trading_days_in_range(date(2026, 3, 15), date(2026, 3, 20))
        # No first-trading-day falls in this mid-month range
        assert len(days) == 0


# ── trading_days_in_range ────────────────────────────────────────


class TestTradingDaysInRange:
    def test_one_week(self):
        # Mon Mar 30 to Fri Apr 3, 2026
        # Apr 3 is Good Friday (NYSE closed) → 4 trading days
        days = trading_days_in_range(date(2026, 3, 30), date(2026, 4, 3))
        assert len(days) == 4
        # All should be weekdays
        for d in days:
            assert d.weekday() < 5

    def test_excludes_weekends(self):
        days = trading_days_in_range(date(2026, 3, 28), date(2026, 3, 29))
        assert len(days) == 0
