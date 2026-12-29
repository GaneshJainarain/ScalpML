"""Lets the tests import the project files, and makes fake random-walk data for them."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def fake():
    rng = np.random.default_rng(7)
    t = pd.date_range("2025-01-05 23:00", periods=45 * 1440, freq="min", tz="UTC")
    ny = t.tz_convert("America/New_York")
    open_ = (ny.hour != 17) & ~((ny.day_of_week == 4) & (ny.hour >= 17)) & (ny.day_of_week != 5) & ~((ny.day_of_week == 6) & (ny.hour < 18))
    t = t[open_]
    close = 5000 + np.round(rng.normal(0, 1.2, len(t)).cumsum() * 4) / 4
    df = pd.DataFrame({"open": np.r_[5000, close[:-1]], "close": close}, index=t)
    df["high"] = df[["open", "close"]].max(axis=1) + rng.integers(0, 4, len(t)) / 4
    df["low"] = df[["open", "close"]].min(axis=1) - rng.integers(0, 4, len(t)) / 4
    df["volume"] = rng.integers(50, 500, len(t))
    df["instrument_id"], df["is_roll"] = 1, False
    # One contract roll with a 60-point jump
    roll = int(len(t) * 0.7)
    df.iloc[roll:, :4] += 60.0
    df.iloc[roll, df.columns.get_loc("is_roll")] = True
    return df
