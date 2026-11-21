"""Trading-calendar helpers shared by the example scripts.

``pd.bdate_range`` enumerates Monday–Friday business days, which includes exchange
holidays. Feeding those dates to the model mis-aligns every calendar feature
(``weekday`` / ``day`` / ``month``) of the forecast horizon.

These helpers use the A-share trading calendar when ``akshare`` is available and
otherwise degrade to business days with an explicit warning, so the fallback is
visible instead of silent.
"""

from __future__ import annotations

import warnings

import pandas as pd


def _akshare_calendar():
    """Return the A-share trading calendar as a normalised DatetimeIndex, or None."""
    try:
        import akshare as ak
    except Exception:
        return None

    try:
        df = ak.tool_trade_date_hist_sina()
    except Exception:
        return None

    if df is None or len(df) == 0:
        return None

    column = "trade_date" if "trade_date" in df.columns else df.columns[0]
    try:
        return pd.DatetimeIndex(pd.to_datetime(df[column])).normalize()
    except Exception:
        return None


def get_trading_days(start, end):
    """Trading days within ``[start, end]``."""
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()

    calendar = _akshare_calendar()
    if calendar is not None:
        days = calendar[(calendar >= start) & (calendar <= end)]
        if len(days) > 0:
            return pd.DatetimeIndex(days)

    warnings.warn(
        "akshare trading calendar unavailable; falling back to pd.bdate_range. "
        "Exchange holidays are NOT excluded, so calendar features may be shifted.",
        RuntimeWarning,
    )
    return pd.bdate_range(start=start, end=end, freq="B")


def next_trading_days(last_date, periods):
    """The next ``periods`` trading days strictly after ``last_date``."""
    last = pd.Timestamp(last_date).normalize()
    periods = int(periods)

    calendar = _akshare_calendar()
    if calendar is not None:
        future = calendar[calendar > last]
        if len(future) >= periods:
            return pd.DatetimeIndex(future[:periods])
        warnings.warn(
            f"trading calendar only covers {len(future)} of {periods} requested days",
            RuntimeWarning,
        )

    warnings.warn(
        "akshare trading calendar unavailable; falling back to pd.bdate_range. "
        "Exchange holidays are NOT excluded, so calendar features may be shifted.",
        RuntimeWarning,
    )
    return pd.bdate_range(start=last + pd.Timedelta(days=1), periods=periods, freq="B")
