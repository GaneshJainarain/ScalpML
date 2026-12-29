"""Proof that nothing known only later gets into a touch row."""
import numpy as np
import pandas as pd
import pytest

from scalpml import config as c
from scalpml.bars import remove_roll_jumps
from scalpml.candles import build_candles
from scalpml.indicators import add_indicators
from scalpml.levels import LevelTracker
from scalpml.touches import build_touches


@pytest.fixture(scope="module")
def touches(fake):
    df = build_touches(fake)
    assert len(df) > 300
    return df


def scramble_after(raw, cut):
    """Replace every bar that starts at or after `cut` with nonsense."""
    out, future = raw.copy(), raw.index >= cut
    rng = np.random.default_rng(1)
    base = raw.close[~future].iloc[-1] + rng.normal(0, 15, future.sum()).cumsum()
    out.loc[future, ["open", "close"]] = np.c_[base, base]
    out.loc[future, "high"], out.loc[future, "low"] = base + 9, base - 9
    out.loc[future, "volume"] = 99_999
    return out


@pytest.mark.parametrize("where", [0.02, 0.2, 0.4, 0.6, 0.8, 0.95])
def test_features_ignore_the_future(fake, touches, where):
    # Cut exactly at a touch: even the rest of the same 5m bar is scrambled
    cut = touches.time_ny.iloc[int(len(touches) * where)]
    changed = build_touches(scramble_after(fake, cut))
    past = touches[touches.time_ny <= cut].reset_index(drop=True)
    again = changed[changed.time_ny <= cut].reset_index(drop=True)
    known = [col for col in touches if not col.startswith("y_")]
    pd.testing.assert_frame_equal(past[known], again[known])


def test_the_scramble_would_catch_a_leak(fake, touches):
    # Labels DO use the future, so the same check must fail on them
    differs = 0
    for where in (0.2, 0.4, 0.6, 0.8):
        cut = touches.time_ny.iloc[int(len(touches) * where)]
        changed = build_touches(scramble_after(fake, cut))
        a = touches[touches.time_ny <= cut].y_time_utc.reset_index(drop=True)
        b = changed[changed.time_ny <= cut].y_time_utc.reset_index(drop=True)
        differs += int((a != b).sum())
    assert differs > 0


def test_swing_is_unknown_until_10_bars_later(fake):
    bars = add_indicators(remove_roll_jumps(fake))
    tracker, seen = LevelTracker(bars), 0
    for k in range(3000):
        old = {id(z) for z in tracker.zones}
        tracker.update(k)
        for z in tracker.zones:
            if id(z) not in old and z.created == k:
                seen += 1
                swing = z.first_bar
                assert k == swing + c.PIVOT_LEN
                assert z.mid in (bars.high.iloc[swing], bars.low.iloc[swing])
    assert seen > 50


def test_roll_is_not_a_price_move(fake):
    adj, roll = remove_roll_jumps(fake), fake.index[fake.is_roll][0]
    assert adj.open[roll] == adj.close.shift()[roll]
    before = fake.index < roll
    pd.testing.assert_series_equal(adj.close[before], fake.close[before])  # history untouched
    df = build_touches(fake)
    start, end = df.time_ny, df.time_ny + pd.Timedelta(minutes=c.MAX_MINUTES)
    assert not ((start <= roll) & (end > roll)).any()


def test_no_touch_is_already_decided(touches):
    # depth is measured from the near edge; the zone is 2 * ZONE_ATR deep
    assert touches.depth_in_zone.between(-c.MOVE_ATR, c.MOVE_ATR + 2 * c.ZONE_ATR, inclusive="neither").all()


def test_level_history_counts_only_settled_touches(touches):
    # warm-up rows are dropped, so only levels seen from their first touch are complete
    seen = 0
    for _, g in touches.groupby("level_id"):
        if g.touch_no.iloc[0] != 1:
            continue
        for n in range(1, len(g)):
            now, before = g.iloc[n], g.iloc[:n]
            assert (before.y_time_utc < now.time_utc).all()
            assert now.hist_touches == n and now.hist_bounce == (before.y_label == "bounce").sum()
            seen += 1
    assert seen > 100


@pytest.mark.parametrize("where", [0.3, 0.7, 0.95])
def test_candles_ignore_the_future(fake, touches, where):
    cut = touches.time_ny.iloc[int(len(touches) * where)]
    past = touches[touches.time_ny <= cut]
    a, b = build_candles(fake, past), build_candles(scramble_after(fake, cut), past)
    np.testing.assert_array_equal(a, b)


def test_last_candle_ends_at_the_touch(fake, touches):
    x = build_candles(fake, touches)
    side = np.where(touches.side == "support", 1, -1)
    np.testing.assert_allclose(x[:, -1, 3], side * (touches.price - touches.level) / touches.atr, atol=1e-3)
    assert (x[:, :, 1] >= x[:, :, 2]).all()          # high above low, also when flipped
    assert (x[:, -1, 2] <= 0.25 + 1e-3).all()        # and it reached the zone
