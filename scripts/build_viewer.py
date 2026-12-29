"""Make data/viewer.html, a page for browsing touches and practising.  Run: python -m scripts.build_viewer
Then open it: open data/viewer.html . It works offline. The sealed newest 20% is left out."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scalpml import config as c, model as md
from scalpml.bars import load_1m, remove_roll_jumps
from scalpml.indicators import add_indicators
from scalpml.levels import LevelTracker

MODEL = "lightgbm|features only"
MIN_STRENGTH = 30  # the Pine input "Min strength to show"


def epoch_minutes(times):
    return ((times - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(minutes=1)).tolist()


def zones_at_touch(bars, t, k):
    """Every level worth drawing, as it stood when the last candle before each touch closed."""
    tracker, roll, out = LevelTracker(bars), bars.is_roll.to_numpy(), [None] * len(t)
    waiting = pd.Series(range(len(t))).groupby(k).agg(list).to_dict()
    ids, strengths = t.level_id.to_numpy(), t.strength.to_numpy()
    for bar in range(k.max() + 1):
        if roll[bar]:
            tracker.reset(bar)
        for n in waiting.get(bar, ()):
            touched = next(z for z in tracker.zones if z.id == ids[n])
            assert abs(touched.strength - strengths[n]) < 1e-6  # must agree with touches.csv
            out[n] = [[round(z.mid, 2), round(z.strength), z.pivots, z.first_bar, int(z is touched)]
                      for z in tracker.zones if z is touched or z.strength >= MIN_STRENGTH]
        tracker.update(bar)
    return out


def main():
    dev, sealed = md.split_holdout(md.load_touches())
    sealed_from = sealed.time_utc.iloc[0]
    del sealed
    m1 = remove_roll_jumps(load_1m())
    m1 = m1[m1.index < sealed_from]
    bars = add_indicators(m1)

    guesses = pd.read_csv("data/guesses.csv", parse_dates=["time_utc"])
    chance = guesses[["time_utc", "level_id", "touch_no"]].assign(**{n: guesses[f"{MODEL}|{n}"] for n in md.LABELS})
    t = dev.merge(chance, on=["time_utc", "level_id", "touch_no"], how="left", validate="one_to_one")

    minute = m1.index.get_indexer(t.time_utc - pd.Timedelta(minutes=1))  # the touch minute
    k = bars.index.get_indexer((t.time_utc - pd.Timedelta(minutes=1)).dt.floor("5min"))
    offset, side = m1.offset.to_numpy()[minute], np.where(t.side == "support", 1, -1)
    first = m1.index.searchsorted(bars.index[k])
    o, h, l, cl, v = (m1[x].to_numpy() for x in ["open", "high", "low", "close", "volume"])
    so_far = [[o[a], h[a:i + 1].max(), l[a:i + 1].min(), cl[i], int(v[a:i + 1].sum())] for a, i in zip(first, minute)]  # the candle up to the touch
    percent = [None if np.isnan(p).any() else (p * 100).round().astype(int).tolist() for p in t[md.LABELS].to_numpy(float)]

    cols = {
        "time": epoch_minutes(t.time_utc), "end": epoch_minutes(t.y_time_utc), "k": k.tolist(), "side": side.tolist(),
        "mid": (t.level - offset).round(2).tolist(), "half": ((t.zone_top - t.zone_bot) / 2).round(3).tolist(), "off": offset.tolist(),
        "level": t.level_id.tolist(), "no": t.touch_no.tolist(), "strength": t.strength.round().astype(int).tolist(),
        "mkt": t.mkt.tolist(), "bias": (-side * t.bias_1h_in).astype(int).tolist(), "atr": t.atr.round(3).tolist(),
        "vwap": bars.vwap.to_numpy()[k - 1].round(2).tolist(), "adr": (t.adr_used * 100).round().astype(int).tolist(),
        "vol": t.volume_5m.round(2).tolist(), "rth": t.is_rth.tolist(), "label": [md.LABELS.index(x) for x in t.y_label], "now": so_far, "p": percent,
        "zones": zones_at_touch(bars, t, k),
    }
    ticks = lambda s: (s * 4).round().astype(int).tolist()  # whole numbers keep the file small
    data = {"cols": list(cols), "touches": cols, "move": c.MOVE_ATR, "minutes": c.MAX_MINUTES,
            "bars": {"t": epoch_minutes(bars.index.to_series()), "o": ticks(bars.open), "h": ticks(bars.high), "l": ticks(bars.low),
                     "c": ticks(bars.close), "v": bars.volume.astype(int).tolist(), "w": ticks(bars.vwap)}}
    page = Path(__file__).with_name("viewer.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False))
    out = Path("data/viewer.html")
    out.write_text(page)
    print(f"{len(t):,} touches, last {t.time_utc.max()}, {out.stat().st_size / 1e6:.0f} MB. Open it with: open {out}")


if __name__ == "__main__":
    main()
