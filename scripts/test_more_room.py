"""What if a prediction gets more room to be wrong first?  Run: python -m scripts.test_more_room
Takes LightGBM's unseen bounce/break calls (data/guesses.csv), enters at the next minute's open and follows up to 4 hours.
The control is the exact opposite of every call: if the calls carry real direction, they must beat it."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scalpml import backtest as bt, config as c, model as md
from scalpml.bars import load_1m, resample, session_date
from scripts.plot_touches import INK, MUTED, ZONE, draw_candles, position

HOURS, WRONG, RIGHT = 4, 1.0, 1.5    # "wrong first" = 1 ATR against before 1 ATR in favour; "right later" = 1.5 ATR in favour
STOPS, TARGETS = [1, 2, 3, 5, None], [1.5, 3]  # in ATR from the entry. None = no stop, only the 4-hour limit


def load():
    raw = load_1m()
    dev, sealed = md.split_holdout(md.load_touches())
    raw = raw[raw.index < sealed.time_utc.iloc[0]]
    del sealed
    g = pd.read_csv("data/guesses.csv", parse_dates=["time_utc"])
    for name in ("bounce", "break"):
        g[f"p_{name}"] = g[f"lightgbm|features only|{name}"]
    t = dev.merge(g[["time_utc", "level_id", "touch_no", "p_bounce", "p_break"]], on=["time_utc", "level_id", "touch_no"], validate="one_to_one")
    m = bt.price_arrays(raw)
    t["i"] = np.searchsorted(m["time"], t.time_utc.dt.tz_localize(None).to_numpy() - np.timedelta64(1, "m"))
    day = session_date(raw.index)
    last = pd.Series(np.arange(len(raw))).groupby(np.asarray(day)).transform("last").to_numpy()  # out by the session close
    to_close = ((m["time"][last[t.i]] - m["time"][t.i]) / np.timedelta64(1, "m")).astype(int)
    t["hold"] = np.minimum(to_close, HOURS * 60)
    side = np.where(t.side == "support", 1, -1)
    t["call"] = np.where(t.p_bounce >= t.p_break, side, -side)  # +1 = the model expects higher prices
    gap = (t.p_bounce - t.p_break).abs()
    t["sure"] = gap >= gap.quantile(.8)
    return raw, m, t


def path(m, t, d):
    """'right first', 'wrong first, right later', 'wrong first, stayed wrong' or 'no move'."""
    end = np.searchsorted(m["time"], m["time"][t.i] + np.timedelta64(int(t.hold) + 1, "m"))
    entry, s = m["open"][t.i + 1], slice(t.i + 1, end)
    good = d * ((m["high"] if d == 1 else m["low"])[s] - entry) / t.atr
    bad = -d * ((m["low"] if d == 1 else m["high"])[s] - entry) / t.atr
    first = lambda hit: int(hit.argmax()) if hit.any() else 10**9
    against, favour = first(bad >= WRONG), first(good >= WRONG)
    if against == favour == 10**9:
        return "no move"
    if favour < against:
        return "right first"
    return "wrong first, right later" if (good[against + 1:] >= RIGHT).any() else "wrong first, stayed wrong"


def trades(m, t, d, stop, target):
    out, free = [], None
    for r, way in zip(t.itertuples(), d):
        now = r.time_utc.tz_localize(None)
        if free is not None and now < free:
            continue
        entry = m["open"][r.i + 1]
        points, j = bt.simulate(m, r.i, way, entry + way * target * r.atr, entry - way * (stop or 999) * r.atr, minutes=r.hold)
        free = pd.Timestamp(m["time"][j]) + pd.Timedelta(minutes=1)
        out.append((r.time_utc, points * c.POINT_VALUE))
    return pd.DataFrame(out, columns=["time_utc", "gross"])


def draw(raw, t, picks):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (n, name) in zip(axes.flat, picks):
        r = t.loc[n]
        bars = resample(raw[r.time_utc.floor("5min") - pd.Timedelta(minutes=60):r.time_utc + pd.Timedelta(minutes=int(r.hold))], "5min")
        draw_candles(ax, bars, 12)
        entry = raw.open.iloc[r.i + 1]
        ax.axhspan(r.zone_bot, r.zone_top, color=ZONE, alpha=.25, lw=0)
        ax.axvline(position(bars, r.time_utc), color=ZONE, lw=1.6)
        for level, text in [(entry - r.call * WRONG * r.atr, "wrong: 1 ATR against"), (entry + r.call * RIGHT * r.atr, "right: 1.5 ATR in favour")]:
            ax.axhline(level, color=MUTED, lw=1, ls="--")
            ax.text(len(bars), level, text + " ", fontsize=8.5, color=INK, ha="right", va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": .8})
        ax.set_title(f"{name.capitalize()}\n{r.time_utc.tz_convert('America/New_York'):%a %Y-%m-%d %H:%M} NY, {r.side} {r.level:.2f}, model expected {'UP' if r.call == 1 else 'DOWN'}", fontsize=10, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig("docs/figures/more_room_examples.png", dpi=80)


def main():
    raw, m, t = load()
    days = session_date(pd.DatetimeIndex(t.time_utc))
    t["path"] = [path(m, r, r.call) for r in t.itertuples()]
    t["opposite"] = [path(m, r, -r.call) for r in t.itertuples()]
    order = ["right first", "wrong first, right later", "wrong first, stayed wrong", "no move"]
    print(f"1. WHAT HAPPENED AFTER {len(t):,} UNSEEN CALLS, up to {HOURS} hours")
    print(f"{'':28}{'model':>8}{'opposite':>10}{'surest 20%':>12}{'opposite':>10}")
    for name in order:
        print(f"{name:28}{(t.path == name).mean():8.1%}{(t.opposite == name).mean():10.1%}{(t[t.sure].path == name).mean():12.1%}{(t[t.sure].opposite == name).mean():10.1%}")
    for label, part in (("all", t), ("surest 20%", t[t.sure])):
        rec = lambda s: (s == order[1]).sum() / s.isin(order[1:3]).sum()
        gap = (part.path == order[1]).astype(float) - (part.opposite == order[1])
        lo, hi = md.interval(gap, days[part.index])
        print(f"  {label}: once wrong, it came right {rec(part.path):.1%} of the time; the opposite call {rec(part.opposite):.1%}. Difference in share of all calls {gap.mean():+.1%} ({lo:+.1%} to {hi:+.1%})")

    print("\n2. MORE ROOM IN DOLLARS, per trade, 1 contract, one position at a time")
    print(f"{'calls':12}{'target':>7}{'stop':>6}{'trades':>8}{'win':>6}{'avg win':>9}{'avg loss':>10}{'gross':>8}{'after 1 tick (95% range)':>28}{'opposite gross':>16}{'max drop':>10}")
    rows = []
    for label, part in (("all", t), ("surest 20%", t[t.sure])):
        for target in TARGETS:
            for stop in STOPS:
                x, o = trades(m, part, part.call, stop, target), trades(m, part, -part.call, stop, target)
                net = x.gross - bt.cost(1)
                lo, hi = md.interval(net, session_date(pd.DatetimeIndex(x.time_utc)))
                curve = np.r_[0, net.cumsum()]
                print(f"{label:12}{target:7}{stop or 'none':>6}{len(x):8,}{(x.gross > 0).mean():6.0%}{x.gross[x.gross > 0].mean():+9.2f}{x.gross[x.gross <= 0].mean():+10.2f}{x.gross.mean():+8.2f}"
                      f"{net.mean():+10.2f} ({lo:+.2f} to {hi:+.2f}){o.gross.mean():+16.2f}{(curve - np.maximum.accumulate(curve)).min():10,.0f}")
                rows.append(dict(calls=label, target=target, stop=stop or "none", trades=len(x), win=(x.gross > 0).mean(), avg_win=x.gross[x.gross > 0].mean(), avg_loss=x.gross[x.gross <= 0].mean(), gross=x.gross.mean(), net=net.mean(), net_lo=lo, net_hi=hi, opposite=o.gross.mean()))
    pd.DataFrame(rows).to_csv("docs/results/more_room.csv", index=False)

    day = t[(t.is_rth == 1) & (t.strength >= 30) & (t.minute_ny < 780)]
    draw(raw, t, [(n, name) for name in order[1:3] for n in day[day.path == name].sample(2, random_state=3).index])


if __name__ == "__main__":
    main()
