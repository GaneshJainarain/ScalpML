"""Draw random touches (5 of each label) for checking by eye.  Run: python -m scripts.plot_touches [seed]"""
import sys
from pathlib import Path

import pandas as pd

from scalpml import config as c
from scalpml.bars import NY, load_1m, remove_roll_jumps, resample
from scalpml.model import load_touches, split_holdout
from scripts.style import DOWN, INK, MUTED, UP, ZONE, plt


def position(bars, time):
    """Bar number of a time, so the 17:00-18:00 break takes no space."""
    i = bars.index.searchsorted(time, side="right") - 1
    return i + min((time - bars.index[i]) / pd.Timedelta(minutes=5), 1)


def draw_candles(ax, bars, tick_every=12):
    for i, b in enumerate(bars.itertuples()):
        color = UP if b.close >= b.open else DOWN  # green hollow = up, red filled = down
        ax.plot([i + .5] * 2, [b.low, b.high], color=color, lw=1.1, zorder=2)
        ax.bar(i + .5, max(abs(b.close - b.open), .05), .68, min(b.open, b.close), zorder=3,
               facecolor="white" if color == UP else color, edgecolor=color, lw=1.1)
    ticks = range(0, len(bars), tick_every)
    ax.set_xticks(list(ticks), [bars.index[i].tz_convert(NY).strftime("%H:%M") for i in ticks])
    ax.tick_params(labelsize=9.5, colors=MUTED)
    ax.grid(axis="y")
    ax.set_xlim(0, len(bars))


def draw(ax, bars, t, number):
    side = 1 if t.side == "support" else -1
    near, far = (t.zone_top, t.zone_bot) if side == 1 else (t.zone_bot, t.zone_top)
    x = lambda time: position(bars, time)
    draw_candles(ax, bars)
    touch, done = x(t.time_utc), x(t.y_time_utc)
    ax.axhspan(t.zone_bot, t.zone_top, color=ZONE, alpha=.18, lw=0)
    ax.axvspan(touch, x(t.time_utc + pd.Timedelta(minutes=c.MAX_MINUTES)), color=MUTED, alpha=.10, lw=0)
    ax.axvline(touch, color=ZONE, lw=2)
    ax.axvline(done, color=INK, lw=1.2, ls=":")
    for price, name in [(near + side * c.MOVE_ATR * t.atr, "bounce"), (far - side * c.MOVE_ATR * t.atr, "break")]:
        ax.axhline(price, color=MUTED, lw=1, ls="--")
        ax.text(len(bars) + .4, price, name, fontsize=10, color=INK, va="center")
    ax.set_title(f"{number}. {t.y_label.capitalize()} at {t.side} {t.level:.2f}", pad=26)
    ax.text(0, 1.025, f"{t.time_ny:%a %Y-%m-%d %H:%M} NY, strength {t.strength:.0f}, decided {t.y_time_ny:%H:%M}", transform=ax.transAxes, fontsize=10.5, color=MUTED)


def main(seed=1):
    df, _ = split_holdout(load_touches())  # never show answers from the sealed final test
    df["time_ny"], df["y_time_ny"] = df.time_utc.dt.tz_convert(NY), df.y_time_utc.dt.tz_convert(NY)
    picks = df.groupby("y_label").sample(5, random_state=seed).sample(frac=1, random_state=seed)
    m1 = remove_roll_jumps(load_1m())
    Path("plots").mkdir(exist_ok=True)
    for page in range(5):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        for n, (ax, t) in enumerate(zip(axes.flat, picks.iloc[page * 4:page * 4 + 4].itertuples()), page * 4 + 1):
            start = t.time_utc.floor("5min")
            bars = resample(m1[start - pd.Timedelta(hours=3):start + pd.Timedelta(minutes=89)], "5min")
            bars[["open", "high", "low", "close"]] += m1.offset.asof(start)
            draw(ax, bars, t, n)
        fig.suptitle("Blue band = level. Blue line = touch. Dotted line = label decided. Grey = the 60-minute window.", fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(f"plots/touches_{page + 1}.png", dpi=80)
        plt.close(fig)
    cols = ["time_ny", "side", "level", "strength", "y_label", "y_time_ny"]
    picks[cols].assign(number=range(1, 21)).to_csv("plots/touches_key.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
