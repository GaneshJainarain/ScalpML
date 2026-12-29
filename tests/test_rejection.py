"""Rejection signals must follow the rule and must not see the future."""
import numpy as np
import pandas as pd
import pytest

from scalpml import config as c
from scalpml.bars import NY, resample
from scalpml.rejection import find_signals
from scalpml.touches import build_touches
from tests.test_leakage import scramble_after


def signals(raw):
    df = build_touches(raw)
    df["time_utc"] = pd.to_datetime(df.time_utc, utc=True)
    return find_signals(df, raw)


@pytest.fixture(scope="module")
def found(fake):
    s = signals(fake)
    assert len(s) > 60
    return s


def test_signal_follows_the_rule(fake, found):
    bar = resample(fake, "5min").loc[found.time_utc - pd.Timedelta(minutes=5)].reset_index(drop=True)
    d = np.where(found.side == "support", 1, -1)
    assert (d * (bar.close - bar.open) > 0).all() and (d * (bar.close - found.level) > 0).all()
    ny = found.time_utc.dt.tz_convert(NY)
    minute = ny.dt.hour * 60 + ny.dt.minute
    assert minute.between(c.SIGNAL_START + 5, c.SIGNAL_END).all()
    assert (found.risk * c.POINT_VALUE <= c.MAX_STOP_USD).all() and (found.f_minutes_since_touch <= 60).all()
    out = found.y_time_utc.dt.tz_convert(NY)
    assert (found.y_time_utc > found.time_utc).all() and (out.dt.hour * 60 + out.dt.minute <= c.FLAT_BY + 1).all()
    # the signal minute has finished before the trade begins
    assert (fake.index[found.i] + pd.Timedelta(minutes=1) == found.time_utc).all()


@pytest.mark.parametrize("where", [0.2, 0.5, 0.9])
def test_signals_ignore_the_future(fake, found, where):
    cut = found.time_utc.iloc[int(len(found) * where)]
    changed = signals(scramble_after(fake, cut))
    known = [x for x in found if not x.startswith("y_")]
    a, b = (x.loc[x.time_utc <= cut, known].reset_index(drop=True) for x in (found, changed))
    pd.testing.assert_frame_equal(a, b)
