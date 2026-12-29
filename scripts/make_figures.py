"""Draw the README figures from the data, into docs/figures/.  Run: python -m scripts.make_figures
Uses only the older 80% of touches. Needs data/guesses.csv from scripts.compare_candles."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scalpml import backtest as bt, model as md, rejection as rj
from scalpml.bars import load_1m, remove_roll_jumps, resample, session_date
from scripts.plot_touches import INK, MUTED, ZONE, draw
from scripts.test_open_space import open_space_trades

GREY = "#c9c8c2"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"docs/figures/{name}.png", dpi=110)
    plt.close(fig)


def outcomes(dev, m1):
    """Figure 1: one randomly drawn touch for each label."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    day = dev[(dev.is_rth == 1) & (dev.strength >= 30)]
    for n, (ax, name) in enumerate(zip(axes.flat, md.LABELS), 1):
        t = next(day[day.y_label == name].sample(1, random_state=4).assign(
            time_ny=lambda x: x.time_utc.dt.tz_convert("America/New_York"), y_time_ny=lambda x: x.y_time_utc.dt.tz_convert("America/New_York")).itertuples())
        start = t.time_utc.floor("5min")
        bars = resample(m1[start - pd.Timedelta(hours=2):start + pd.Timedelta(minutes=74)], "5min")
        bars[["open", "high", "low", "close"]] += m1.offset.asof(start)
        draw(ax, bars, t, n)
    save(fig, "1_outcomes")


def shares(dev):
    """Figure 2: how often each outcome happens, and whether strength changes the bounce rate."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8))
    share = dev.y_label.value_counts(normalize=True)[["bounce", "fakeout", "break", "nothing"]] * 100
    a.barh(share.index[::-1], share[::-1], .55, color=ZONE)
    for y, v in enumerate(share[::-1]):
        a.text(v + .6, y, f"{v:.1f}%", va="center")
    a.set_title(f"What happens after a touch (n = {len(dev):,})")
    a.set_xlim(0, 48); a.set_xticks([])
    days = session_date(pd.DatetimeIndex(dev.time_utc))
    names = ["0-20", "20-30", "30-45", "45-60", "60-100"]
    group = pd.cut(dev.strength, [0, 20, 30, 45, 60, 100], labels=names)
    for x, name in enumerate(names):
        hit = (dev.y_label[group == name] == "bounce") * 100
        lo, hi = md.interval(hit, days[group == name])
        b.plot([x, x], [lo, hi], color=ZONE, lw=2)
        b.plot(x, hit.mean(), "o", color=ZONE, ms=8)
        b.text(x + .1, hit.mean(), f"{hit.mean():.1f}%\nn={len(hit):,}", va="center", fontsize=9)
        print(f"  strength {name}: bounce {hit.mean():.1f}% ({lo:.1f} to {hi:.1f}), n={len(hit):,}")
    b.axhline(share["bounce"], color=MUTED, lw=1, ls="--")
    b.set_xticks(range(5), names); b.set_xlim(-.4, 4.7); b.set_ylim(30, 48)
    b.set_xlabel("Level strength"); b.set_ylabel("Bounce rate, %")
    b.set_title("Stronger levels do not bounce more (bars: 95% range)")
    save(fig, "2_outcome_shares")


def honesty(test, p):
    """Figure 3: calibration of LightGBM."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), sharex=True, sharey=True)
    table = md.calibration(p, test.y_label, bins=10)
    for ax, name in zip(axes, md.LABELS):
        g = table[table.label == name]
        ax.plot([0, 75], [0, 75], color=MUTED, lw=1, ls="--")
        ax.plot(g.said * 100, g.happened * 100, "-o", color=ZONE, lw=2, ms=6)
        ax.set_title(name.capitalize()); ax.set_xlabel("Model said, %"); ax.grid(color="#e7e7e7", lw=.7); ax.set_axisbelow(True)
    axes[0].set_ylabel("Really happened, %")
    save(fig, "3_calibration")


def profit(rows):
    """Figure 4: dollars per trade after costs, with 95% ranges."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for y, (name, s) in enumerate(reversed(rows)):
        net = s.gross - bt.cost(1)
        lo, hi = md.interval(net, session_date(pd.DatetimeIndex(s.time_utc)))
        ax.plot([lo, hi], [y, y], color=ZONE, lw=2.5)
        ax.plot(net.mean(), y, "o", color=ZONE, ms=9)
        ax.plot(s.gross.mean(), y, "o", mfc="white", mec=MUTED, ms=7)
        ax.text(9, y, f"-${-net.mean():.2f}   n={len(s):,}", va="center")
        print(f"  {name}: {net.mean():+.2f} ({lo:+.2f} to {hi:+.2f}), before costs {s.gross.mean():+.2f}, n={len(s):,}")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)]); ax.set_xlim(-10, 15); ax.set_ylim(-.6, len(rows) - .4)
    ax.set_xticks(range(-10, 9, 2)); ax.grid(axis="x", color="#e7e7e7", lw=.7); ax.set_axisbelow(True)
    ax.set_xlabel("Dollars per trade, 1 MES contract")
    ax.set_title("Every strategy loses after costs\nFilled: after fees + 1 tick per side, with 95% range. Hollow: before costs.", fontsize=11)
    save(fig, "4_profit")


def importance(train):
    """Figure 5: what LightGBM leans on."""
    x = md.make_features(train)
    gain = md.lightgbm().fit(x, train.y_label).booster_.feature_importance("gain")
    top = (pd.Series(gain / gain.sum() * 100, x.columns)).nlargest(12)[::-1]
    names = {"depth_in_zone": "Price position in the zone", "minute_ny": "Time of day", "volume_5m": "Volume, last 5 min", "range_pos": "Position in 1h range",
             "volume_touch": "Volume, touch minute", "move_in_5m": "Move in, 5 min", "move_in_15m": "Move in, 15 min", "move_in_60m": "Move in, 60 min", "atr": "ATR",
             "adr_used": "ADR used", "vwap_dist": "Distance from VWAP", "mkt_range_vs_normal": "Range vs normal", "range_width": "Width of 1h range",
             "wick_3bars": "Wicks, last 3 candles", "wick_touch": "Wick, touch minute", "strength": "Level strength", "level_age_bars": "Level age"}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh([names.get(k, k) for k in top.index], top, .6, color=ZONE)
    for y, v in enumerate(top):
        ax.text(v + .2, y, f"{v:.0f}%", va="center")
    ax.set_xticks([]); ax.set_title("What LightGBM uses most (share of total importance)")
    order = pd.Series(gain, x.columns).rank(ascending=False).astype(int)
    print("  strength ranks", order["strength"], "of", len(order))
    save(fig, "5_importance")


def main():
    raw = load_1m()
    dev, sealed = md.split_holdout(md.load_touches())
    sealed_from = sealed.time_utc.iloc[0]
    del sealed
    raw = raw[raw.index < sealed_from]
    outcomes(dev, remove_roll_jumps(raw))
    shares(dev)

    folds = list(md.walk_forward(dev))
    test = pd.concat([t for _, t in folds])
    saved = pd.read_csv("data/guesses.csv", parse_dates=["time_utc"])
    assert (saved.time_utc.to_numpy() == test.time_utc.to_numpy()).all()
    p = saved[[f"lightgbm|features only|{n}" for n in md.LABELS]].to_numpy()
    honesty(test, p)

    traded = bt.add_trades(dev, raw)
    picks, at = [], 0
    for train, part in folds:
        a, b = traded.loc[train.index], traded.loc[part.index]
        picks.append(bt.choose_trades(b, bt.expected_dollars(a, b, p[at:at + len(b)])))
        at += len(b)
    every = pd.DataFrame({"fade": 1.0, "follow": 1.0}, index=test.index)
    signals = rj.find_signals(dev, raw)
    signals = signals[signals.y_time_utc < sealed_from]
    waited = rj.one_at_a_time(pd.concat([t for _, t in md.walk_forward(signals)]))
    space = rj.one_at_a_time(open_space_trades(signals, raw, sealed_from))
    dollars = lambda s: s.assign(gross=s.y_points * bt.c.POINT_VALUE)
    profit([("Trade every bounce at the touch", bt.choose_trades(traded.loc[test.index], every, "fade")),
            ("Trade every break at the touch", bt.choose_trades(traded.loc[test.index], every, "follow")),
            ("LightGBM picks at the touch", pd.concat(picks)), ("Wait for a rejection candle", dollars(waited)),
            ("Bounce, then ride to the next zone", dollars(space))])
    importance(dev.loc[folds[-1][0].index])


if __name__ == "__main__":
    main()
