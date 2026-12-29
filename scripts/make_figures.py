"""Draw the README figures from the data, into docs/figures/.  Run: python -m scripts.make_figures
Uses only the older 80% of touches. Needs data/guesses.csv from scripts.compare_candles."""
import re

import matplotlib
import numpy as np
import pandas as pd

from scalpml import backtest as bt, config as c, model as md, rejection as rj
from scalpml.bars import load_1m, remove_roll_jumps, resample, session_date
from scalpml.indicators import add_indicators
from scalpml.levels import LevelTracker
from scripts.plot_touches import draw, draw_candles, position
from scripts.style import DOWN, GREY, HALO, INK, MUTED, ORANGE, UP, ZONE, plt, save
from scripts.test_open_space import open_space_trades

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
        b.text(x + .1, hit.mean(), f"{hit.mean():.1f}%\nn={len(hit):,}", va="center", fontsize=9, bbox=HALO)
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
        ax.set_title(name.capitalize()); ax.set_xlabel("Model said, %"); ax.grid()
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
    ax.set_xticks(range(-10, 9, 2)); ax.grid(axis="x")
    ax.set_xlabel("Dollars per trade, 1 MES contract")
    ax.set_title("Every strategy loses after costs", pad=28)
    ax.text(0, 1.03, "Filled: after fees + 1 tick per side, with 95% range. Hollow: before costs.", transform=ax.transAxes, fontsize=10.5, color=MUTED)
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


def anatomy(dev, m1):
    """How one row is made: swing, 10-bar wait, touch, then the answer."""
    ok = dev[(dev.is_rth == 1) & (dev.touch_no == 1) & (dev.pivots == 1) & (dev.flips == 0) & dev.level_age_bars.between(16, 30)
             & (dev.strength >= 30) & (dev.y_label == "bounce") & (dev.minute_ny > 720) & (dev.minute_ny < 900)]
    t = next(ok[(ok.y_time_utc - ok.time_utc) > pd.Timedelta(minutes=20)].sample(1, random_state=2).itertuples())
    k, five = t.time_utc.floor("5min"), pd.Timedelta(minutes=5)
    if t.time_utc == k:  # the touch minute was the last one of the previous candle
        k -= five
    swing = k - five * (t.level_age_bars + 1)
    bars = resample(m1[swing - 14 * five:k + 14 * five], "5min")
    bars[["open", "high", "low", "close"]] += m1.offset.asof(k)
    fig, ax = plt.subplots(figsize=(13, 6))
    draw_candles(ax, bars, 6)
    side = 1 if t.side == "support" else -1
    x0, known, touch, done = position(bars, swing) + .5, position(bars, swing) + 11, position(bars, t.time_utc), position(bars, t.y_time_utc)
    near = t.zone_top if side == 1 else t.zone_bot
    goal = near + side * c.MOVE_ATR * t.atr
    lo, hi = min(bars.low.min(), goal), max(bars.high.max(), goal)
    room = hi - lo
    ax.set_ylim(lo - room * .08, hi + room * .30)
    ax.set_xlim(0, len(bars))
    ax.fill_between([known, len(bars)], t.zone_bot, t.zone_top, color=ZONE, alpha=.18, lw=0)
    ax.axvspan(touch, min(touch + c.MAX_MINUTES / 5, len(bars)), color=MUTED, alpha=.12, lw=0)
    ax.plot([touch, len(bars)], [goal, goal], color=MUTED, lw=1, ls="--")
    ax.plot(x0, t.level, "o", mfc="none", mec=ZONE, ms=16, mew=2.5)
    for x, style in [(known, "--"), (touch, "-"), (done, ":")]:
        ax.axvline(x, color=ZONE, lw=1.6, ls=style, ymax=.80)
    top = hi + room * .27
    for x, text, ha in [(x0, "1. Swing\nPrice turns here", "center"), (known, "2. Level is known\n10 candles later", "center"),
                        (touch, "3. Touch\nFeatures use only\nwhat is left of here", "right"), (done, "4. Answer\n" + t.y_label.capitalize(), "left")]:
        ax.text(x + {"right": -.3, "left": .3}.get(ha, 0), top, text, ha=ha, va="top", fontsize=10.5, color=INK, linespacing=1.35)
    ax.text(len(bars) - .1, goal, "bounce target ", ha="right", va="bottom", color=MUTED, fontsize=9)
    save(fig, "dataset_anatomy")
    print(f"  anatomy: {t.time_utc.tz_convert('America/New_York')} {t.side} {t.level:.2f} swing {swing.tz_convert('America/New_York'):%H:%M} strength {t.strength:.0f} "
          f"atr {t.atr:.2f} move_in_15m {t.move_in_15m:.2f} volume_5m {t.volume_5m:.2f} vwap_dist {t.vwap_dist:.2f} mkt {t.mkt} bias_in {t.bias_1h_in} adr {t.adr_used:.2f} "
          f"goal {goal:.2f} -> {t.y_label} after {(t.y_time_utc - t.time_utc).seconds // 60} min")


def splits(dev, folds, sealed_from, end):
    """Which data trains, which tests, and what stays sealed."""
    fig, ax = plt.subplots(figsize=(12, 3.8))
    rows = len(folds) + 1
    for n, (train, test) in enumerate(folds):
        y = rows - n
        for part, color in [(train, GREY), (test, ZONE)]:
            a, b = part.time_utc.iloc[0], part.time_utc.iloc[-1]
            ax.barh(y, b - a, .62, left=a, color=color)
        ax.text(train.time_utc.iloc[0] + pd.Timedelta(days=6), y, f"train on {len(train):,}", va="center", fontsize=9)
        ax.text(test.time_utc.iloc[0] + (test.time_utc.iloc[-1] - test.time_utc.iloc[0]) / 2, y, f"test {len(test):,}", va="center", ha="center", fontsize=9, color="white")
    ax.barh(1, end - sealed_from, .62, left=sealed_from, color="white", edgecolor=INK, hatch="///", lw=1)
    ax.text(sealed_from - pd.Timedelta(days=6), 1, "sealed for one final test: 4,924", va="center", ha="right", fontsize=9)
    ax.set_yticks(range(1, rows + 1), ["Final"] + [f"Round {n}" for n in range(len(folds), 0, -1)])
    ax.set_title("Always train on the past and test on what came next")
    save(fig, "dataset_splits")


def by_hour(dev):
    ny = dev.time_utc.dt.tz_convert("America/New_York")
    order = [(18 + n) % 24 for n in range(22)]  # sessions start at 18:00; touches after 16:00 are left out
    share = pd.crosstab(ny.dt.hour, dev.y_label, normalize="index").reindex(order) * 100
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharey=True)
    for ax, name in zip(axes, md.LABELS):
        ax.axvspan(15, 21.5, color=MUTED, alpha=.12, lw=0)
        ax.axhline((dev.y_label == name).mean() * 100, color=MUTED, lw=1, ls="--")
        ax.plot(range(22), share[name], "-o", color=ZONE, lw=2, ms=4)
        ax.set_title(name.capitalize())
        ax.set_xticks([0, 6, 12, 18], ["18:00", "00:00", "06:00", "12:00"])
        ax.grid(axis="y")
    axes[0].set_ylabel("Share of touches, %"); axes[0].set_ylim(0, 55)
    save(fig, "dataset_by_hour")
    print("  nothing by hour:", share.nothing.round(1).to_dict())


def market_and_speed(dev):
    names = {1: "Trend up", -1: "Trend down", 2: "Range", 3: "Dead chop", 0: "Unclear"}
    table = pd.crosstab(dev.mkt.map(names), dev.y_label, normalize="index").loc[list(names.values()), md.LABELS] * 100
    count = dev.mkt.map(names).value_counts()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4), width_ratios=[1.15, 1])
    a.imshow(table, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#257de0"]), vmin=0, vmax=60, aspect="auto")
    for i, j in np.ndindex(table.shape):
        a.text(j, i, f"{table.iloc[i, j]:.0f}%", ha="center", va="center")
    a.set_xticks(range(4), [x.capitalize() for x in md.LABELS]); a.set_yticks(range(5), [f"{x} (n={count[x]:,})" for x in table.index])
    a.tick_params(length=0); a.spines[:].set_visible(False); a.set_title("Outcome by market type at the touch")
    minutes = (dev.y_time_utc - dev.time_utc).dt.total_seconds() / 60
    decided = minutes[dev.y_label != "nothing"]
    b.hist(decided, bins=range(0, 65, 5), color=ZONE, rwidth=.92)
    b.axvline(decided.median(), color=INK, lw=1.2, ls=":")
    b.text(decided.median() + 1, b.get_ylim()[1] * .95, f"half are decided within {decided.median():.0f} minutes", va="top")
    b.set_xlabel("Minutes from touch to bounce, break or fakeout"); b.set_ylabel("Touches"); b.set_title("How fast it is decided")
    save(fig, "dataset_market_speed")
    print("  market table:", table.round(1).to_dict("index"))


def inputs():
    """Did more information help? Read from the saved experiment output."""
    rows = []
    for file in ("compare_candles", "compare_indicators"):
        for line in open(f"docs/results/{file}.txt"):
            m = re.match(r"lightgbm\s+(\S.*?)\s{2,}[\d.]+%\s+([+-][\d.]+) \(([+-][\d.]+) to ([+-][\d.]+)\)", line)
            if m and m[1] not in ("features only", "24 candles alone"):
                rows.append((m[1], *map(float, m.groups()[1:])))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for y, (name, mid, lo, hi) in enumerate(reversed(rows)):
        ax.plot([lo, hi], [y, y], color=ZONE, lw=2.5)
        ax.plot(mid, y, "o", color=ZONE, ms=8)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)), [x[0] for x in reversed(rows)])
    ax.grid(axis="x")
    ax.set_xlabel("Improvement over the main features (drop in log loss). Left of zero = worse")
    ax.set_title("More information did not help: no range is clearly above zero")
    save(fig, "results_inputs")
    assert len(rows) == 9


def models():
    """Every model on the same touches: accuracy and profit. Read from scripts.compare_models."""
    t = pd.read_csv("docs/results/models.csv")[::-1].reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, mid, lo, hi, scale in [(a, "accuracy", "acc_lo", "acc_hi", 100), (b, "net", "net_lo", "net_hi", 1)]:
        ax.hlines(t.index, t[lo] * scale, t[hi] * scale, color=ZONE, lw=2.5)
        ax.plot(t[mid] * scale, t.index, "o", color=ZONE, ms=8)
        ax.grid(axis="x")
    a.set_yticks(t.index, t.model); a.set_xlim(38, 45)
    a.axvline(39.0, color=INK, lw=1); a.text(39.1, -.55, "always guess bounce", fontsize=9.5, color=MUTED, va="center"); a.set_ylim(-.85, len(t) - .5)
    a.set_xlabel("Accuracy, %"); a.set_title("All slightly better than guessing", pad=16)
    b.axvline(0, color=INK, lw=1); b.set_xlabel("Dollars per trade after fees + 1 tick per side"); b.set_title("None makes money on average", pad=16)
    save(fig, "results_models")


def did_not_hold(dev, m1):
    """One random touch labelled bounce where price later closed through the level."""
    day = dev[(dev.y_label == "bounce") & (dev.strength >= 30) & dev.minute_ny.between(570, 840) & ((dev.y_time_utc - dev.time_utc) > pd.Timedelta(minutes=9))]
    for t in day.sample(frac=1, random_state=1).itertuples():
        side, k = 1 if t.side == "support" else -1, t.time_utc.floor("5min")
        bars = resample(m1[k - pd.Timedelta(minutes=75):t.time_utc + pd.Timedelta(minutes=125)], "5min")
        bars[["open", "high", "low", "close"]] += m1.offset.asof(k)
        far = t.zone_bot if side == 1 else t.zone_top
        after = bars[(bars.index >= t.y_time_utc) & (side * bars.close < side * far)]
        if len(after):
            break
    fig, ax = plt.subplots(figsize=(13, 5.4))
    draw_candles(ax, bars, 6)
    touch, hit, failed = position(bars, t.time_utc), position(bars, t.y_time_utc), position(bars, after.index[0]) + 1
    goal = (t.zone_top if side == 1 else t.zone_bot) + side * c.MOVE_ATR * t.atr
    ax.axhspan(t.zone_bot, t.zone_top, color=ZONE, alpha=.18, lw=0)
    ax.axhline(goal, color=MUTED, lw=1, ls="--")
    ax.text(.2, goal, "bounce target", fontsize=9, color=MUTED, va="bottom" if side == 1 else "top")
    lo, hi = min(bars.low.min(), goal), max(bars.high.max(), goal)
    ax.set_ylim(lo - (hi - lo) * .05, hi + (hi - lo) * .28)
    ny = lambda time: time.tz_convert("America/New_York").strftime("%H:%M")
    end = after.index[0] + pd.Timedelta(minutes=5)
    for x, text, ha in [(touch, f"Touch {ny(t.time_utc)}", "right"), (hit, f'Labelled "bounce" {ny(t.y_time_utc)}', "left"), (failed, f"Closed through anyway {ny(end)}", "left")]:
        ax.axvline(x, color=ZONE, lw=1.6, ls="-" if x == touch else ":", ymax=.84)
        ax.text(x + (.3 if ha == "left" else -.3), hi + (hi - lo) * (.25 if x != failed else .17), text, ha=ha, va="top", fontsize=10.5)
    save(fig, "labels_example")
    print(f"  did not hold: {t.time_utc.tz_convert('America/New_York')} {t.side} {t.level:.2f}, bounce at {ny(t.y_time_utc)}, closed through at {ny(end)}")


def label_check():
    """Where price ended up after each label, and profit under eight definitions."""
    after = pd.read_csv("docs/results/after_labels.csv", index_col=0).loc[["nothing", "fakeout", "break", "bounce"]]
    table = pd.read_csv("docs/results/labels.csv")[::-1].reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.4), width_ratios=[1, 1.05])
    left = np.zeros(4)
    for col, name, color, ink in [("original side", "Original side", ZONE, "white"), ("inside", "Inside the zone", GREY, INK), ("broken side", "Broken side", ORANGE, INK)]:
        a.barh(range(4), after[col], .6, left=left, color=color, edgecolor="white", lw=2, label=name)
        for y, v in enumerate(after[col]):
            a.text(left[y] + v / 2, y, f"{v:.0f}%", ha="center", va="center", color=ink, fontsize=10)
        left += after[col].to_numpy()
    a.set_yticks(range(4), [x.capitalize() for x in after.index]); a.set_xticks([]); a.spines["bottom"].set_visible(False)
    a.legend(loc="upper center", bbox_to_anchor=(.5, 0), ncol=3, frameon=False); a.set_title("Where price was 2 hours after the touch, by label")
    b.hlines(table.index, table.net_lo, table.net_hi, color=ZONE, lw=2.5); b.plot(table.net, table.index, "o", color=ZONE, ms=8)
    b.axvline(0, color=INK, lw=1); b.set_yticks(table.index, table.rule); b.grid(axis="x")
    b.set_xlabel("Dollars per trade after fees + 1 tick per side"); b.set_title("No definition makes money on average")
    save(fig, "labels_check")


def order_flow():
    t = pd.read_csv("docs/results/order_flow.csv")
    t = t[t.inputs == "with"][::-1].reset_index(drop=True)
    fifths = pd.read_csv("docs/results/order_flow_fifths.csv", index_col=[0, 1]).loc["did it hold, 60 min"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 4), width_ratios=[2.1, 1, 1, 1, 1])
    a = axes[0]
    a.hlines(t.index, t.better_lo, t.better_hi, color=ZONE, lw=2.5); a.plot(t.better, t.index, "o", color=ZONE, ms=8)
    a.axvline(0, color=INK, lw=1); a.set_yticks(t.index, t.question.str.capitalize() + ", " + t.model)
    a.grid(axis="x"); a.set_title("Improvement from order flow\n(left of zero = worse)", fontsize=11); a.locator_params(axis="x", nbins=5)
    for ax, (key, name) in zip(axes[1:], {"of_push_1m": "Push into the level", "of_absorption": "Absorption", "of_large_push": "Large trades' push", "of_speed": "Speed-up"}.items()):
        v = fifths.loc[key]
        ax.plot(range(5), v, "-o", color=ZONE, lw=2, ms=6); ax.axhline(fifths.to_numpy().mean(), color=MUTED, lw=1, ls="--")
        ax.set_ylim(30, 70); ax.set_xticks([0, 4], ["weakest", "strongest"]); ax.set_xlim(-.6, 4.6); ax.set_title(name, fontsize=11)
        ax.grid(axis="y")
    axes[1].set_ylabel("Level held 60 min, %")
    save(fig, "order_flow")


def more_room():
    t = pd.read_csv("docs/results/more_room.csv")
    t = t[(t.calls == "all") & (t.target == 1.5)].reset_index(drop=True)
    names = [f"{x} ATR" if x != "none" else "No stop" for x in t.stop]
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(14, 3.9))
    a.bar(range(5), t.win * 100, .6, color=ZONE); a.set_title("Win rate rises..."); a.set_yticks([]); a.set_ylim(0, 90)
    for x, v in enumerate(t.win * 100):
        a.text(x, v + 1.5, f"{v:.0f}%", ha="center")
    b.bar(range(5), t.avg_win, .6, color=ZONE); b.bar(range(5), t.avg_loss, .6, color=ORANGE); b.axhline(0, color=INK, lw=1)
    b.set_title("...but so does the average loss"); b.set_yticks([]); b.set_ylim(-122, 55)
    for x, (w, l) in enumerate(zip(t.avg_win, t.avg_loss)):
        b.text(x, w + 3, f"+${w:.0f}", ha="center"); b.text(x, l - 4, f"-${-l:.0f}", ha="center", va="top")
    d.vlines(range(5), t.net_lo, t.net_hi, color=ZONE, lw=2.5); d.plot(range(5), t.net, "o", color=ZONE, ms=8); d.axhline(0, color=INK, lw=1)
    d.set_title("$ per trade after costs stays negative"); d.set_ylim(-9, 2); d.grid(axis="y")
    for ax in (a, b, d):
        ax.set_xticks(range(5), names); ax.set_xlabel("Stop distance"); ax.set_xlim(-.6, 4.6)
    save(fig, "more_room_stops")


def forecasts():
    """The pre-trained network on all candles: movement is partly predictable, direction is not."""
    t = pd.read_csv("docs/results/forecast_groups.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(1, 11)
    a.bar(x, t.real_move, .7, color=ZONE)
    for i, v in zip(x, t.real_move):
        a.text(i, v + .08, f"{v:.1f}", ha="center", fontsize=10)
    a.set_title("How MUCH price moves: partly predictable"); a.set_ylabel("Real range of the next hour, in ATR"); a.set_ylim(0, 5.6)
    b.axhspan(58.3, 66, color=UP, alpha=.12, lw=0); b.text(1, 62, "needed to cover costs: 58.3% or more", va="center", color=INK, fontsize=10.5)
    b.axhline(50, color=INK, lw=1, ls="--"); b.text(.6, 50.8, "coin flip", color=MUTED, fontsize=10)
    b.plot(x, t.went_up, "-o", color=ZONE, lw=2.5, ms=7)
    b.set_title("WHICH WAY it moves: almost a coin flip"); b.set_ylabel("Went up first, %"); b.set_ylim(36, 66); b.grid(axis="y")
    for ax, low, high in ((a, "least\nmovement", "most\nmovement"), (b, "surest\nDOWN", "surest\nUP")):
        ax.set_xticks([1, 10], [low, high]); ax.set_xlim(.4, 10.6); ax.set_xlabel("The network's forecast, in ten equal groups")
    save(fig, "network_forecasts")


def direction():
    """How far the network's sense of direction is from paying for itself. Numbers from docs/results/pretrained.txt."""
    text = open("docs/results/pretrained.txt").read()
    up, need = map(float, re.search(r"right ([\d.]+)%\. Needed .*?: ([\d.]+)%", text).groups())
    found = [tuple(map(float, m)) for m in re.findall(r"right ([\d.]+)% \(([\d.]+)% to ([\d.]+)%\)", text)[:2]]
    rows = [("Always guess up", up, None, None), ("Network, all candles", *found[0]), ("Network, surest 10%", *found[1])]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axvspan(need, 61, color=UP, alpha=.12, lw=0); ax.axvline(need, color=UP, lw=2); ax.axvline(50, color=INK, lw=1, ls="--")
    ax.text(need + .15, 2.62, f"covers costs: {need}%+", va="center"); ax.text(50.1, 2.62, "coin flip", va="center", color=MUTED)
    for y, (name, mid, lo, hi) in enumerate(reversed(rows)):
        if lo:
            ax.plot([lo, hi], [y, y], color=ZONE, lw=3.5)
        ax.plot(mid, y, "o", color=ZONE if lo else MUTED, ms=11)
        ax.text(hi + .25 if hi else mid - .25, y, f"{mid}%", va="center", ha="left" if hi else "right", weight="bold")
    ax.set_yticks(range(3), [r[0] for r in reversed(rows)]); ax.set_ylim(-.5, 2.9); ax.set_xlim(48, 61); ax.grid(axis="x")
    ax.set_xlabel("Direction right, % (lines: 95% range)"); ax.set_title("The network's sense of direction is far from paying for itself")
    save(fig, "network_direction")


def network_touches():
    t = pd.read_csv("docs/results/pretrained.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.6))
    for ax, (question, g), title in zip(axes, t.groupby("question", sort=False), ("Which line is hit first?", "Does the level hold for 60 minutes?")):
        g = g[::-1].reset_index(drop=True)
        ax.axvline(g.guess[0] * 100, color=INK, lw=1, ls="--"); ax.text(g.guess[0] * 100, 2.62, " guessing", color=MUTED, va="center")
        ax.hlines(g.index, g.acc_lo * 100, g.acc_hi * 100, color=ZONE, lw=3.5); ax.plot(g.accuracy * 100, g.index, "o", color=ZONE, ms=10)
        for y, r in g.iterrows():
            ax.text(r.acc_hi * 100 + .2, y, f"{r.accuracy:.1%}", va="center", weight="bold")
        ax.set_yticks(g.index, [m[0].upper() + m[1:] for m in g.model]); ax.set_ylim(-.5, 2.9); ax.grid(axis="x"); ax.set_title(title); ax.set_xlabel("Accuracy, %")
        ax.set_xlim(g.guess[0] * 100 - 2.5, g.guess[0] * 100 + 6.5)
    save(fig, "network_touches")


def optimized():
    text = open("docs/results/optimize_forest.txt").read()
    found = np.array([tuple(map(float, m)) for m in re.findall(r"past ([+-][\d.]+) per trade -> unseen ([+-][\d.]+)", text)])
    assert len(found) == 6
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axvspan(0, 5.5, color=UP, alpha=.12, lw=0); ax.axvline(0, color=INK, lw=1.2)
    for y, (past, unseen) in enumerate(found[::-1]):
        ax.annotate("", (unseen, y), (past, y), arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.6, "shrinkA": 7, "shrinkB": 7})
        ax.plot(past, y, "o", mfc="white", mec=ZONE, mew=2, ms=11); ax.plot(unseen, y, "o", color=ZONE, ms=11)
    ax.set_yticks(range(6), [f"Round {n}" for n in range(6, 0, -1)]); ax.set_xlim(-9, 5.5); ax.set_ylim(-.6, 5.6); ax.grid(axis="x")
    ax.set_xlabel("Dollars per trade after fees + 1 tick per side")
    ax.set_title("What worked in the past did not keep working", pad=28)
    ax.text(0, 1.03, "Hollow: the chosen settings on past data. Filled: the same settings on the next, unseen data.", transform=ax.transAxes, fontsize=10.5, color=MUTED)
    save(fig, "optimize_forest")


def everything(rows):
    """Every version tested, as one dot each: dollars per trade after costs."""
    nets = lambda f, keep=None: (lambda t: t[keep(t)] if keep else t)(pd.read_csv(f"docs/results/{f}.csv")).net.tolist()
    lines = [x for f in ("compare_candles", "compare_indicators") for x in open(f"docs/results/{f}.txt") if x.startswith(("logistic", "lightgbm")) and "features only" not in x]
    groups = [("Simple rules", [(s.gross - bt.cost(1)).mean() for _, s in rows if "LightGBM" not in _]), ("Kinds of model", nets("models")),
              ("More candles, history\nand indicators", [float(re.findall(r"([+-][\d.]+) \(", x)[-1]) for x in lines]),
              ("Other label definitions", nets("labels", lambda t: ~t.rule.str.startswith("current"))), ("Order flow", nets("order_flow", lambda t: t.inputs != "without")),
              ("Wider stops, more time", nets("more_room")), ("Pre-trained network", nets("pretrained", lambda t: t.model != "LightGBM"))]
    total, best = sum(len(v) for _, v in groups), max(max(v) for _, v in groups)
    assert best < 0, "a version made money: rewrite the title"
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.axvspan(0, 2.4, color=UP, alpha=.12, lw=0); ax.axvline(0, color=INK, lw=1.2); ax.text(.15, 6.62, "makes money", va="center")
    for y, (name, v) in enumerate(reversed(groups)):
        v = np.sort(v)
        ax.scatter(v, y + (np.arange(len(v)) % 5 - 2) * .11 * (len(v) > 4), s=75, color=ZONE, alpha=.75, edgecolor="white", lw=1, zorder=3)
        ax.text(-9.9, y - .32, f"{len(v)} tested", color=MUTED, fontsize=9.5)
    ax.set_yticks(range(len(groups)), [g[0] for g in reversed(groups)]); ax.set_xlim(-10, 2.4); ax.set_ylim(-.6, 6.9); ax.grid(axis="x")
    ax.set_xlabel("Dollars per trade after fees + 1 tick per side. Each dot is one version")
    ax.set_title(f"Everything we tried: {total} versions, none made money")
    save(fig, "everything")
    print(f"  everything: {total} versions, best {best:+.2f}")


def running(rows):
    """Running total for each strategy, with and without costs."""
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6))
    for ax, (name, s) in zip(axes, rows):
        s = s.sort_values("time_utc")
        for value, color in [(s.gross, MUTED), (s.gross - bt.cost(1), ZONE)]:
            ax.plot(s.time_utc, value.cumsum() / 1000, color=color, lw=1.8)
        ax.axhline(0, color=INK, lw=.8)
        ax.set_title(name.replace(" at the touch", "\nat the touch").replace("Wait for a ", "Wait for a\n").replace(", then ride", ",\nthen ride"), fontsize=10)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
        ax.grid(axis="y")
    axes[0].set_ylabel("Running total, $ thousands")
    fig.suptitle("Grey: before costs. Blue: after fees and 1 tick of slippage per side. Scales differ.", fontsize=10, color=INK, x=.01, ha="left")
    save(fig, "results_running")


def dataset_counts(m1):
    bars = add_indicators(m1)
    tracker, roll = LevelTracker(bars), bars.is_roll.to_numpy()
    for k in range(len(bars)):
        if roll[k]:
            tracker.reset(k)
        tracker.update(k)
    print(f"  dataset: {len(m1):,} one-minute bars -> {len(bars):,} five-minute bars -> {tracker.made:,} levels created")
    touches = md.load_touches()
    boxes = [(0, 1, "1-minute bars", f"{len(m1):,}"), (1, 1, "Roll jumps", "removed"), (2, 1, "5-minute bars", f"{len(bars):,}"),
             (3, 1, "S/R levels", f"{tracker.made:,} created"), (4, 1, "Touches", f"{len(touches):,} on\n{touches.level_id.nunique():,} levels"),
             (5, 1.62, "Features", "what was known"), (5, .38, "Label", "what happened next"), (6, 1, "Dataset", "one row per touch")]
    fig, ax = plt.subplots(figsize=(14, 3))
    for x, y, title, text in boxes:
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x - .38, y - .24), .76, .48, boxstyle="round,pad=0.02,rounding_size=.06",
                                                       fc="#dcebfb" if x in (4, 6) else "white", ec=ZONE, lw=1.6))
        ax.text(x, y + .15, title, ha="center", va="center", weight="bold", fontsize=11)
        ax.text(x, y - .07, text, ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.3)
    for (x0, y0), (x1, y1) in [((n, 1), (n + 1, 1)) for n in range(4)] + [((4, 1), (5, 1.62)), ((4, 1), (5, .38)), ((5, 1.62), (6, 1)), ((5, .38), (6, 1))]:
        ax.annotate("", (x1 - .41, y1), (x0 + .41, y0), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.3})
    ax.set_xlim(-.5, 6.5); ax.set_ylim(.05, 1.95); ax.axis("off")
    save(fig, "dataset_pipeline")


def main():
    raw = load_1m()
    dev, sealed = md.split_holdout(md.load_touches())
    sealed_from = sealed.time_utc.iloc[0]
    del sealed
    dataset_counts(remove_roll_jumps(raw))
    end, raw = raw.index[-1], raw[raw.index < sealed_from]
    outcomes(dev, remove_roll_jumps(raw))
    anatomy(dev, remove_roll_jumps(raw))
    shares(dev)
    by_hour(dev)
    market_and_speed(dev)
    inputs()
    models()
    did_not_hold(dev, remove_roll_jumps(raw))
    label_check()
    order_flow()
    more_room()
    forecasts()
    direction()
    network_touches()

    folds = list(md.walk_forward(dev))
    splits(dev, folds, sealed_from, end)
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
    rows = [("Trade every bounce at the touch", bt.choose_trades(traded.loc[test.index], every, "fade")),
            ("Trade every break at the touch", bt.choose_trades(traded.loc[test.index], every, "follow")),
            ("LightGBM picks at the touch", pd.concat(picks)), ("Wait for a rejection candle", dollars(waited)),
            ("Bounce, then ride to the next zone", dollars(space))]
    profit(rows)
    running(rows)
    everything(rows)
    optimized()
    importance(dev.loc[folds[-1][0].index])


if __name__ == "__main__":
    main()
