"""Order flow in the 5 minutes before each touch: who was aggressive, and did price give way?

A trade's side is whoever crossed the spread: B = an impatient buyer, A = an impatient seller.
Same direction rule as features.py: positive = pushing INTO the level (selling into support).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path("data/trades")
LARGE = 10  # contracts in one trade: about the top 5%
SECOND = 1_000_000_000


def read_folder(folder=FOLDER):
    """All bought trades as time-sorted arrays. Windows never overlap, so sorting files is enough."""
    import databento as db

    def read(path):
        a = db.DBNStore.from_file(path).to_ndarray()
        side = np.where(a["side"] == b"B", 1, np.where(a["side"] == b"A", -1, 0))
        return a["ts_recv"].astype("int64"), a["price"] / 1e9, a["size"].astype("int64"), side

    with ThreadPoolExecutor(6) as pool:
        parts = list(pool.map(read, sorted(folder.glob("*.zst"))))
    return dict(zip(["time", "price", "size", "side"], (np.concatenate(x) for x in zip(*parts))))


def balance(size, signed):
    """-1 = all pushing away from the level, +1 = all pushing into it."""
    total = size.sum()
    return signed.sum() / total if total else 0.0


def flow_features(t, trades):
    """t: one touch (a row of touches.csv). Reads only trades from the 5 minutes before t.time_utc."""
    end = pd.Timestamp(t.time_utc).value
    a, minute, b = np.searchsorted(trades["time"], [end - 300 * SECOND, end - 60 * SECOND, end])
    into = -1 if t.side == "support" else 1  # selling pushes into support, buying into resistance
    time, price, size = (trades[x][a:b] for x in ("time", "price", "size"))
    signed, last = trades["side"][a:b] * size * into, slice(minute - a, None)
    large, zone = size >= LARGE, (price >= t.zone_bot) & (price <= t.zone_top)
    per_minute = t.volume_per_minute  # normal volume, from the 50 candles before the touch
    n, final = len(size), price[last]
    progress = into * (final[-1] - final[0]) / t.atr if len(final) else 0.0  # how far the last minute moved into the level
    return {
        # 1. Aggression
        "of_push_5m": balance(size, signed), "of_push_1m": balance(size[last], signed[last]),
        "of_push_zone": balance(size[zone], signed[zone]),
        # 2. Absorption: a hard push that price does not follow
        "of_absorption": signed[last].sum() / per_minute - progress,
        "of_zone_volume": size[zone].sum() / per_minute,
        # 3. Large trades
        "of_large_push": balance(size[large], signed[large]), "of_large_share": size[large].sum() / max(size.sum(), 1),
        # 4. Speed
        "of_speed": len(time[last]) / (n / 5) if n else 1.0,
        "of_speed_10s": (time >= end - 10 * SECOND).sum() / (n / 30) if n else 1.0,
    }


def add_flow(touches, trades):
    """touches needs a volume_per_minute column: normal volume, known before the touch."""
    return pd.concat([touches, pd.DataFrame([flow_features(t, trades) for t in touches.itertuples()], index=touches.index)], axis=1)
