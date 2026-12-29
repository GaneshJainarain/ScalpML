"""Rejection-candle entries: wait for a 5m candle that dips into the level and closes back out.

A signal is the first such candle within 60 minutes of a touch. Entry is the next minute's open.
Not copied from the Pine script: targets capped at the next level, pullback entries, news pauses, daily bias.
"""
import numpy as np
import pandas as pd

from scalpml import config as c
from scalpml.backtest import price_arrays, simulate
from scalpml.bars import NY, remove_roll_jumps, resample
from scalpml.indicators import add_indicators


def find_signals(touches, raw):
    bars = add_indicators(remove_roll_jumps(raw))
    bars["adj_close"] = bars.close  # VWAP is on roll-adjusted prices, so compare like with like
    bars[["open", "high", "low", "close"]] = resample(raw, "5min")[["open", "high", "low", "close"]]  # real prices
    b, m = {x: bars[x].to_numpy() for x in bars}, price_arrays(raw)
    starts = bars.index.tz_localize(None).to_numpy()
    ny = bars.index.tz_convert(NY)
    minute = (ny.hour * 60 + ny.minute).to_numpy()
    five, touch_times = np.timedelta64(5, "m"), touches.time_utc.dt.tz_localize(None).to_numpy()
    first_bar = np.searchsorted(starts, touch_times - np.timedelta64(1, "m"), side="right") - 1  # the bar holding the touch
    rows = []

    for t, known, k0 in zip(touches.itertuples(), touch_times, first_bar):
        d = 1 if t.side == "support" else -1
        near, far = (t.zone_top, t.zone_bot) if d == 1 else (t.zone_bot, t.zone_top)
        for k in range(k0, min(k0 + 12, len(starts))):
            if starts[k] + five > known + np.timedelta64(60, "m"):
                break
            touched = b["low"][k] <= near if d == 1 else b["high"][k] >= near
            if not (touched and d * (b["close"][k] - near) > 0 and d * (b["close"][k] - b["open"][k]) > 0):
                continue
            if minute[k] < c.SIGNAL_START or minute[k] + 5 > c.SIGNAL_END:
                break
            close, atr, seen = b["close"][k], b["atr"][k], slice(k0, k + 1)
            i = np.searchsorted(m["time"], starts[k] + five) - 1  # last minute of the signal candle
            stop = d * min(d * far - c.STOP_BUFFER_ATR * atr, d * close - c.MIN_STOP_ATR * atr)
            risk = d * (close - stop)
            if risk * c.POINT_VALUE > c.MAX_STOP_USD:
                break
            target, hold = close + d * c.TARGET_R * risk, c.FLAT_BY - minute[k] - 5
            points, j = simulate(m, i, d, target, stop, minutes=hold)
            deepest = (b["low"][seen].min() if d == 1 else -b["high"][seen].max())
            size = b["high"][k] - b["low"][k]
            rows.append({
                "time_utc": pd.Timestamp(starts[k] + five, tz="UTC"), "side": t.side, "level": t.level, "i": i, "k": k,
                "stop": stop, "target": target, "close": close, "hold": hold, "atr": atr, "risk": risk,
                "f_strength": t.strength, "f_tests": t.tests, "f_flips": t.flips, "f_hist_bounce": t.hist_bounce,
                "f_hist_break": t.hist_break, "f_adr_used": t.adr_used,
                "f_minutes_since_touch": (starts[k] + five - known) / np.timedelta64(1, "m"),
                "f_body": d * (close - b["open"][k]) / atr, "f_size": size / atr, "f_close_beyond": d * (close - near) / atr,
                "f_wick": (min(b["open"][k], close) - b["low"][k] if d == 1 else b["high"][k] - max(b["open"][k], close)) / size,
                "f_volume": b["volume"][k] / b["vol_avg"][k], "f_volume_vs_usual": b["vol_vs_usual"][k],
                "f_deepest": (d * near - deepest) / atr,
                "f_closed_through": int((d * b["close"][seen] < d * far).any()),
                "f_risk_atr": risk / atr, "f_minute": minute[k] + 5, "f_is_support": int(d == 1),
                "f_market_with": d * b["mkt"][k] if abs(b["mkt"][k]) == 1 else 0, "f_market_range": int(b["mkt"][k] == 2),
                "f_market_warn": int(b["mkt_warn"][k]), "f_efficiency": b["mkt_er"][k], "f_range_vs_normal": b["mkt_rel"][k],
                "f_bias_with": d * b["bias_1h"][k], "f_rsi_with": d * (b["rsi"][k] - 50), "f_adx": b["adx"][k],
                "f_vwap_dist": d * (b["adj_close"][k] - b["vwap"][k]) / atr,
                "y_points": points, "y_time_utc": pd.Timestamp(m["time"][j], tz="UTC") + pd.Timedelta(minutes=1),
            })
            break
    df = pd.DataFrame(rows).sort_values(["time_utc", "f_strength"], ascending=[True, False], kind="stable")
    # Two levels can fire on the same candle: that is one trade, keep the stronger level
    return df.drop_duplicates(["time_utc", "side"]).reset_index(drop=True)


def market_allows(s):
    """The indicator's playbook: with the trend, or either edge of a range, and no warning."""
    return (s.f_market_warn == 0) & ((s.f_market_with == 1) | (s.f_market_range == 1))


def one_at_a_time(s):
    keep, free_at = [], None
    for index, start, end in zip(s.index, s.time_utc, s.y_time_utc):
        if free_at is None or start >= free_at:
            keep.append(index)
            free_at = end
    return s.loc[keep]


def random_days(s, raw, reps=10, seed=0):
    """The same trades at the same time of day, on random days. $ before costs, one row per trade per try."""
    m, rng = price_arrays(raw), np.random.default_rng(seed)
    ny = raw.index[: s.i.max() + 1].tz_convert(NY)
    minute = (ny.hour * 60 + ny.minute).to_numpy()
    lo = s.i.min()
    places = {x: lo + np.flatnonzero(minute[lo:] == x) for x in np.unique(minute[s.i.to_numpy()])}
    wiggle = (raw.high - raw.low).rolling(60).mean().to_numpy()  # recent volatility, to scale the distances
    out = []
    for _ in range(reps):
        for t in s.itertuples():
            i = int(rng.choice(places[minute[t.i]]))
            scale, now, d = wiggle[i] / wiggle[t.i], m["close"][i], 1 if t.side == "support" else -1
            out.append(simulate(m, i, d, now + (t.target - t.close) * scale, now + (t.stop - t.close) * scale, minutes=t.hold)[0])
    return np.array(out) * c.POINT_VALUE
