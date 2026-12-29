"""Turn probabilities into pretend trades on 1-minute bars. Research only: no orders.

fade  = trade the bounce: target at the bounce line, out if a 5m bar closes through the level
follow = trade the break: target at the break line, stop at the bounce line
Both enter at the next minute's open and leave after 60 minutes at the latest.
"""
import numpy as np
import pandas as pd

from scalpml import config as c
from scalpml.model import LABELS


def price_arrays(raw):
    bar = raw.index.floor("5min").to_numpy()
    return {**{x: raw[x].to_numpy() for x in ["open", "high", "low", "close"]},
            "time": raw.index.tz_localize(None).to_numpy(), "bar_end": np.append(bar[1:] != bar[:-1], True)}


def simulate(m, i, direction, target, stop, close_stop=None, minutes=c.MAX_MINUTES):
    """Enter at the open after minute i. Returns (points before costs, exit minute index)."""
    d, end = direction, m["time"][i] + np.timedelta64(int(minutes) + 1, "m")
    entry, j, leave_now = m["open"][i + 1], i, False
    while j + 1 < len(m["time"]) and m["time"][j + 1] < end:
        j += 1
        open_ = m["open"][j]
        worst, best = (m["low"][j], m["high"][j]) if d == 1 else (m["high"][j], m["low"][j])
        if leave_now:
            return d * (open_ - entry), j
        if d * (worst - stop) <= 0:  # stop is checked first, so ties count as losses
            return min(d * (stop - entry), d * (open_ - entry)), j
        if d * (best - target) >= 0:
            return max(d * (target - entry), d * (open_ - entry)), j
        leave_now = close_stop is not None and m["bar_end"][j] and d * (m["close"][j] - close_stop) < 0
    return d * (m["close"][j] - entry), j


def trade_plan(t):
    """(direction, target, stop, close_stop) of both trades for one touch."""
    side = 1 if t.side == "support" else -1
    near, far = (t.zone_top, t.zone_bot) if side == 1 else (t.zone_bot, t.zone_top)
    bounce_at, break_at = near + side * c.MOVE_ATR * t.atr, far - side * c.MOVE_ATR * t.atr
    return {"fade": (side, bounce_at, break_at, far), "follow": (-side, break_at, bounce_at, None)}


def add_trades(df, raw):
    """What each trade would have made at every touch. y_ columns: the future."""
    m, out = price_arrays(raw), []
    index = np.searchsorted(m["time"], df.time_utc.dt.tz_localize(None).to_numpy() - np.timedelta64(1, "m"))
    for i, t in zip(index, df.itertuples()):
        row = {"y_i": i}
        for name, plan in trade_plan(t).items():
            points, j = simulate(m, i, *plan)
            row |= {f"y_{name}": points, f"y_{name}_exit": m["time"][j] + np.timedelta64(1, "m")}
        out.append(row)
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


def cost(ticks):
    """Dollars for a round trip, with slippage on the way in and out."""
    return 2 * (c.FEE_PER_SIDE + ticks * c.TICK_VALUE)


def expected_dollars(train, test, p, labels=LABELS):
    """Average result per label in TRAINING, weighted by the model's probabilities, minus 1-tick costs."""
    ev = {}
    for name, sign in [("fade", 1), ("follow", -1)]:
        # Measure exits from the zone edge, then subtract where price is now: a late entry earns less
        exit_from_edge = train[f"y_{name}"] / train.atr - sign * train.depth_in_zone
        by_label = exit_from_edge.groupby(train.y_label).mean().reindex(labels).to_numpy()
        ev[name] = (p @ by_label + sign * test.depth_in_zone.to_numpy()) * test.atr.to_numpy() * c.POINT_VALUE - cost(1)
    return pd.DataFrame(ev, index=test.index)


def choose_trades(test, ev, only=None):
    """Take the better trade when it is expected to pay. One position at a time."""
    ev, rows, free_at = ev[[only]] if only else ev, [], None
    for name, value, (index, t) in zip(ev.idxmax(axis=1), ev.max(axis=1), test.iterrows()):
        now = t.time_utc.tz_localize(None)
        if value <= 0 or (free_at is not None and now < free_at):
            continue
        free_at = t[f"y_{name}_exit"]
        rows.append({"touch": index, "time_utc": t.time_utc, "trade": name, "is_rth": t.is_rth, "i": t.y_i,
                     "atr": t.atr, "gross": t[f"y_{name}"] * c.POINT_VALUE})
    return pd.DataFrame(rows, columns=["touch", "time_utc", "trade", "is_rth", "i", "atr", "gross"])


def random_entries(trades, test, raw, reps=10, seed=0):
    """Same trades (direction, distances, minute of day), moved to random days. Mean gross $ per trade."""
    m, rng = price_arrays(raw), np.random.default_rng(seed)
    first, last = test.y_i.min(), test.y_i.max()
    ny = raw.index.tz_convert("America/New_York")
    minute = (ny.hour * 60 + ny.minute).to_numpy()
    same_minute = {k: first + np.flatnonzero(minute[first:last] == k) for k in np.unique(minute[trades.i.to_numpy()])}
    atr = (pd.Series(raw.high - raw.low).rolling(60).mean()).to_numpy()  # local volatility, past bars only
    results = []
    for _ in range(reps):
        for t in trades.itertuples():
            touch, i = test.loc[t.touch], int(rng.choice(same_minute[minute[t.i]]))
            if raw.is_roll.to_numpy()[i + 1:i + c.MAX_MINUTES + 2].any():
                continue
            scale, now, then = atr[i] / atr[t.i], m["close"][i], m["close"][t.i]
            d, *lines = trade_plan(touch)[t.trade]
            target, stop, close_stop = [None if x is None else now + (x - then) * scale for x in lines]
            results.append(simulate(m, i, d, target, stop, close_stop)[0] * c.POINT_VALUE)
    return np.mean(results)
