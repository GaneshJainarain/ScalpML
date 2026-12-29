"""Draw case studies from the model's UNSEEN guesses.  Run: python -m scripts.case_studies [seed]
Needs data/guesses.csv from scripts.compare_candles. Cases are drawn at random by rule, not hand-picked."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scalpml import config as c
from scalpml.bars import load_1m, remove_roll_jumps, resample
from scalpml.model import LABELS, load_touches
from scripts.plot_touches import INK, MUTED, ZONE, draw_candles, position

MODEL = "lightgbm|+ history + 24 candles"


def get_bars(m1, start, end, at):
    bars = resample(m1[start:end], "5min")
    bars[["open", "high", "low", "close"]] += m1.offset.asof(at)
    return bars


def one_touch(ax, side_ax, m1, t, title):
    start = t.time_utc.floor("5min")
    bars = get_bars(m1, start - pd.Timedelta(minutes=115), t.time_utc + pd.Timedelta(minutes=64), t.time_utc)
    draw_candles(ax, bars, 6)
    touch, side = position(bars, t.time_utc), 1 if t.side == "support" else -1
    near, far = (t.zone_top, t.zone_bot) if side == 1 else (t.zone_bot, t.zone_top)
    ax.axhspan(t.zone_bot, t.zone_top, color=ZONE, alpha=.25, lw=0)
    ax.axvspan(touch, len(bars), color=MUTED, alpha=.12, lw=0)
    ax.axvline(touch, color=ZONE, lw=1.5)
    ax.axvline(position(bars, t.y_time_utc), color=INK, lw=1.2, ls=":")
    for price, name in [(near + side * c.MOVE_ATR * t.atr, "bounce"), (far - side * c.MOVE_ATR * t.atr, "break")]:
        ax.axhline(price, color=MUTED, lw=1, ls="--")
        ax.text(len(bars) + .3, price, name, fontsize=8, color=MUTED, va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_title(f"{title}\n{t.time_ny:%a %Y-%m-%d %H:%M} NY, {t.side} {t.level:.2f}, touch #{t.touch_no} of this level, strength {t.strength:.0f}",
                 fontsize=10, loc="left", color=INK)
    p = [getattr(t, f"p_{name}") for name in LABELS]
    y = range(len(LABELS))[::-1]
    side_ax.barh(list(y), p, .55, color=[ZONE if name == t.y_label else "#c9c8c2" for name in LABELS])
    for yy, v, name in zip(y, p, LABELS):
        side_ax.text(v + .02, yy, f"{v:.0%}" + ("  happened" if name == t.y_label else ""), va="center", fontsize=9, color=INK)
    side_ax.set_yticks(list(y), LABELS, fontsize=9, color=INK)
    side_ax.set_xlim(0, 1.15)
    side_ax.set_xticks([])
    side_ax.spines[["top", "right", "bottom"]].set_visible(False)
    side_ax.set_title("Model's guess at the touch", fontsize=9, loc="left", color=MUTED)


def level_story(ax, m1, g):
    first, last = g.iloc[0], g.iloc[-1]
    bars = get_bars(m1, first.time_utc.floor("5min") - pd.Timedelta(minutes=60), last.time_utc + pd.Timedelta(minutes=75), first.time_utc)
    draw_candles(ax, bars, 12)
    ax.axhspan(first.zone_bot, first.zone_top, color=ZONE, alpha=.25, lw=0)
    top = bars.high.max()
    pad = (top - bars.low.min()) * .06
    for n, t in enumerate(g.itertuples()):
        x = position(bars, t.time_utc)
        guess = max(LABELS, key=lambda name: getattr(t, f"p_{name}"))
        ax.axvline(x, color=ZONE, lw=1.6)
        ax.text(x + .2, top + pad * (1 + 2.6 * (n % 3)), f"#{t.touch_no} from {'above' if t.side == 'support' else 'below'}\n{t.y_label.upper()}\nguess {guess} {getattr(t, f'p_{guess}'):.0%}",
                fontsize=8, color=INK, va="bottom")
    ax.set_ylim(bars.low.min() - pad, top + pad * 9.5)
    ax.set_title(f"Level {first.level:.2f} from {first.time_ny:%a %Y-%m-%d}", fontsize=11, loc="left", color=INK)


def main(seed=1):
    m1, touches, guesses = remove_roll_jumps(load_1m()), load_touches(), pd.read_csv("data/guesses.csv", parse_dates=["time_utc"])
    p = guesses[["time_utc", "level_id", "touch_no"]].assign(**{f"p_{n}": guesses[f"{MODEL}|{n}"] for n in LABELS})
    df = touches.merge(p, on=["time_utc", "level_id", "touch_no"], validate="one_to_one")
    df["time_ny"] = df.time_utc.dt.tz_convert("America/New_York")
    day = df[df.is_rth == 1]

    # "Confident" = the top 10% of that label's probabilities
    sure = {n: day[day[f"p_{n}"] >= day[f"p_{n}"].quantile(.9)] for n in LABELS}
    for name in ("bounce", "break", "fakeout"):
        print(f"most confident {name} guesses, 09:30-16:00: right {(sure[name].y_label == name).mean():.0%} of {len(sure[name])}")
    cases = [("Confident BOUNCE, right", sure["bounce"], "bounce"), ("Confident BOUNCE, wrong: it broke", sure["bounce"], "break"),
             ("Confident BREAK, right", sure["break"], "break"), ("Confident BREAK, wrong: it bounced", sure["break"], "bounce"),
             ("Confident FAKEOUT, right", sure["fakeout"], "fakeout"), ("Confident FAKEOUT, wrong: it broke", sure["fakeout"], "break")]
    for page in range(3):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), width_ratios=[3.2, 1])
        for row, (title, pool, happened) in enumerate(cases[page * 2:page * 2 + 2]):
            pick = next(pool[pool.y_label == happened].sample(1, random_state=seed).itertuples())
            one_touch(*axes[row], m1, pick, f"{page * 2 + row + 1}. {title}")
        fig.suptitle("White side = candles the model saw. Grey = what happened next. Dotted line = outcome decided.", fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(f"plots/case_{page + 1}.png", dpi=80)
        plt.close(fig)

    # Whole life of a level: 4-6 touches in one trading day, at least 3 different outcomes
    ok = df.groupby("level_id").filter(lambda g: 4 <= len(g) <= 6 and g.touch_no.iloc[0] == 1 and g.y_label.nunique() >= 3
                                       and g.is_rth.mean() >= .5 and g.time_utc.iloc[-1] - g.time_utc.iloc[0] < pd.Timedelta(hours=9))
    ids = pd.Series(ok.level_id.unique()).sample(2, random_state=seed)
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    for ax, i in zip(axes, ids):
        level_story(ax, m1, ok[ok.level_id == i])
    fig.suptitle("Two levels, every touch. Blue band = the level when first touched.", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig("plots/case_levels.png", dpi=80)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
