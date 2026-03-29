"""Trading calendar utility for NYSE trading days.

Determines the first trading day of each month, accounting for
weekends and NYSE holidays (e.g. New Year's, MLK Day, Presidents' Day,
Good Friday, Memorial Day, Juneteenth, Independence Day, Labor Day,
Thanksgiving, Christmas).

Uses the `exchange_calendars` library (XNYS = NYSE) as the
authoritative source for the NYSE schedule.
"""

import logging
from datetime import date, datetime
from typing import List, Optional, Union

import exchange_calendars
import pandas as pd

logger = logging.getLogger(__name__)

# NYSE calendar identifier in exchange_calendars
_NYSE_MIC = "XNYS"

# Module-level singleton (lazy)
_calendar: Optional[exchange_calendars.ExchangeCalendar] = None


def _get_calendar() -> exchange_calendars.ExchangeCalendar:
    """Return a cached NYSE exchange calendar instance."""
    global _calendar
    if _calendar is None:
        _calendar = exchange_calendars.get_calendar(_NYSE_MIC)
        logger.debug("Loaded NYSE calendar (XNYS)")
    return _calendar


# ── public helpers ───────────────────────────────────────────────


def is_trading_day(dt: Union[date, datetime]) -> bool:
    """Return True if *dt* is a regular NYSE trading session day."""
    cal = _get_calendar()
    ts = pd.Timestamp(dt)
    # is_session checks if the date is an actual trading session
    return cal.is_session(ts)


def next_trading_day(dt: Union[date, datetime]) -> date:
    """Return the next NYSE trading day strictly after *dt*."""
    cal = _get_calendar()
    ts = pd.Timestamp(dt)
    next_day = ts + pd.Timedelta(days=1)
    # Find sessions starting from the next calendar day
    end = next_day + pd.Timedelta(days=10)  # look ahead up to 10 days
    sessions = cal.sessions_in_range(next_day, end)
    return sessions[0].date()


def previous_trading_day(dt: Union[date, datetime]) -> date:
    """Return the most recent NYSE trading day strictly before *dt*."""
    cal = _get_calendar()
    ts = pd.Timestamp(dt)
    prev_day = ts - pd.Timedelta(days=1)
    start = prev_day - pd.Timedelta(days=10)
    sessions = cal.sessions_in_range(start, prev_day)
    return sessions[-1].date()


def first_trading_day_of_month(year: int, month: int) -> date:
    """Return the first NYSE trading day for the given year/month.

    If the 1st of the month falls on a weekend or holiday, the
    next valid trading session is returned.

    Parameters
    ----------
    year : int
        Calendar year (e.g. 2026).
    month : int
        Calendar month (1–12).

    Returns
    -------
    date
        The first trading day of the specified month.

    Raises
    ------
    ValueError
        If the month/year combination has no valid sessions (should
        never happen for any normal NYSE month).
    """
    cal = _get_calendar()
    first_of_month = pd.Timestamp(year, month, 1)

    # Find sessions in the first 10 days of the month (covers all edge cases)
    end_of_search = first_of_month + pd.Timedelta(days=10)
    sessions = cal.sessions_in_range(first_of_month, end_of_search)

    if len(sessions) == 0 or sessions[0].month != month:
        raise ValueError(
            f"No trading sessions found in {year}-{month:02d}"
        )

    result = sessions[0].date()

    logger.debug(
        "First trading day of %d-%02d: %s (1st was non-session)",
        year,
        month,
        result.isoformat(),
    )
    return result


def is_first_trading_day_of_month(dt: Union[date, datetime]) -> bool:
    """Return True if *dt* is the first trading day of its month."""
    if isinstance(dt, datetime):
        dt = dt.date()
    try:
        first_td = first_trading_day_of_month(dt.year, dt.month)
        return dt == first_td
    except ValueError:
        return False


def first_trading_days_in_range(
    start: Union[date, datetime],
    end: Union[date, datetime],
) -> List[date]:
    """Return a list of first-trading-day-of-month dates in [start, end].

    Useful for scheduling or back-testing rebalance dates over a range.

    Parameters
    ----------
    start : date or datetime
        Inclusive start of the range.
    end : date or datetime
        Inclusive end of the range.

    Returns
    -------
    list[date]
        Sorted list of first trading days, one per month that
        overlaps the range.
    """
    if isinstance(start, datetime):
        start = start.date()
    if isinstance(end, datetime):
        end = end.date()

    results: List[date] = []
    # Walk month-by-month from start to end
    current_year, current_month = start.year, start.month
    while True:
        ftd = first_trading_day_of_month(current_year, current_month)
        if ftd > end:
            break
        if ftd >= start:
            results.append(ftd)
        # Advance to next month
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1
    return results


def trading_days_in_range(
    start: Union[date, datetime],
    end: Union[date, datetime],
) -> List[date]:
    """Return all NYSE trading sessions in [start, end] inclusive."""
    cal = _get_calendar()
    sessions = cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return [s.date() for s in sessions]


# Alias used by retry_scheduler
get_trading_days = trading_days_in_range
