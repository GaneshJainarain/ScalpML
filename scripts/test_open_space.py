"""Bounce off one zone, ride the open space to the next.  Run: python -m scripts.test_open_space

Entry: rejection candle (scalpml/rejection.py). Target: near edge of the next zone of strength 30+.
Stop: the usual one behind the zone. Out by 16:00. Only setups with 1.5+ ATR of open space."""
import numpy as np
import pandas as pd

from scalpml import backtest as bt, config as c, model as md, rejection as rj
from scalpml.bars import load_1m, remove_roll_jumps
from scalpml.indicators import add_indicators
from scalpml.levels import LevelTracker
from scripts.test_rejection import line

MIN_STRENGTH, MIN_SPACE_ATR = 30, 1.5  # the Pine inputs "Min strength to show" and "Min open space"


def next_zone(signals, raw):
    """Near edge of the closest strong zone ahead, using zones as they stood when the signal candle closed."""
    m1 = remove_roll_jumps(raw)
    bars, offset = add_indicators(m1), m1.offset.to_numpy()
    tracker, roll = LevelTracker(bars), bars.is_roll.to_numpy()
    wanted, edge = dict(list(signals.groupby("k"))), pd.Series(np.nan, signals.index)
    for k in range(signals.k.max() + 1):
        if roll[k]:
            tracker.reset(k)
        tracker.update(k)
        for t in wanted[k].itertuples() if k in wanted else ():
            close, zones = t.close - offset[t.i], [z for z in tracker.zones if z.strength >= MIN_STRENGTH]
            ahead = [z.bot for z in zones if z.bot > close] if t.side == "support" else [z.top for z in zones if z.top < close]
            if ahead:
                edge[t.Index] = (min(ahead) if t.side == "support" else max(ahead)) + offset[t.i]
    return edge


def open_space_trades(s, raw, sealed_from):
    """Rejection signals with a strong zone far enough ahead, traded to that zone."""
    s = s.copy()
    s["target"] = next_zone(s, raw)
    d = np.where(s.side == "support", 1, -1)
    s["space"], s["reward"] = d * (s.target - s.close) / s.atr, d * (s.target - s.close)
    print(f"{len(s):,} bounces, {s.target.notna().sum():,} with a strong zone ahead, median space {s.space.median():.1f} ATR")
    s = s[s.space >= MIN_SPACE_ATR].copy()

    m = bt.price_arrays(raw)
    results = [bt.simulate(m, t.i, 1 if t.side == "support" else -1, t.target, t.stop, minutes=t.hold) for t in s.itertuples()]
    s["y_points"] = [r[0] for r in results]
    s["y_time_utc"] = [pd.Timestamp(m["time"][r[1]], tz="UTC") + pd.Timedelta(minutes=1) for r in results]
    return s[s.y_time_utc < sealed_from]


def main():
    raw = load_1m()
    dev, holdout = md.split_holdout(md.load_touches())
    sealed_from = holdout.time_utc.iloc[0]
    del holdout
    raw = raw[raw.index < sealed_from]
    s = open_space_trades(rj.find_signals(dev, raw), raw, sealed_from)

    d = np.where(s.side == "support", 1, -1)
    s["end"] = np.select([s.y_points >= s.reward - 1, s.y_points <= -s.risk + 1], ["next zone", "stopped"], "16:00 exit")
    fair = s.risk / (s.risk + s.reward)
    done = s.end != "16:00 exit"
    print(f"\nWHERE DID PRICE GO? {len(s):,} bounces with open space: {s.end.value_counts(normalize=True).mul(100).round(1).to_dict()}")
    print(f"of those that finished, reached the next zone {(s.end[done] == 'next zone').mean():.1%}; pure chance for those distances {fair[done].mean():.1%}")

    # Is there more movement after a bounce than at the same time on other days?
    size = pd.Series(raw.high - raw.low).rolling(60).sum().shift(-60).to_numpy()  # the next hour: a measurement, not a signal
    before = (raw.high - raw.low).rolling(60).sum().to_numpy()
    ny = raw.index.tz_convert("America/New_York")
    minute = pd.Series(ny.hour * 60 + ny.minute, index=raw.index)
    usual = pd.Series(size, raw.index).groupby(minute).transform("mean").to_numpy()
    usual_before = pd.Series(before, raw.index).groupby(minute).transform("mean").to_numpy()
    print(f"movement vs usual for the time of day: hour before {np.nanmean(before[s.i] / usual_before[s.i]):.2f}x, hour after {np.nanmean(size[s.i] / usual[s.i]):.2f}x")

    print(f"\n$ per trade, 1 contract\n{'':34}{'trades':>6}{'win':>6}{'gross':>9}{'after 1 tick (95% range)':>27}{'2 ticks':>9}{'total':>9}{'max drop':>9}")
    line("bounce to next zone", rj.one_at_a_time(s))
    line("  market type allows it", rj.one_at_a_time(s[rj.market_allows(s)]))
    line("  market type is RANGE", rj.one_at_a_time(s[s.f_market_range == 1]))
    for lo, hi in [(1.5, 3), (3, 6), (6, 99)]:
        line(f"  open space {lo}-{hi} ATR" if hi < 99 else f"  open space {lo}+ ATR", rj.one_at_a_time(s[(s.space >= lo) & (s.space < hi)]))
    for year, part in s.groupby(s.time_utc.dt.year):
        line(f"  {year}", rj.one_at_a_time(part))
    r = rj.random_days(rj.one_at_a_time(s), raw)
    print(f"\nsame trades on random days: gross {r.mean():+.2f} (n={len(r):,})")
    print(f"median risk ${s.risk.median() * c.POINT_VALUE:.0f}, median reward ${s.reward.median() * c.POINT_VALUE:.0f}")


if __name__ == "__main__":
    main()
