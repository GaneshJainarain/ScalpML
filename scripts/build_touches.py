"""Build the datasets.  Run: python -m scripts.build_touches

data/touches.csv        one row per touch, in time order: features and answer
data/level_history.csv  the same touches grouped by level, short and easy to read
data/candles.npy        the 48 candles leading up to each row of touches.csv
"""
import numpy as np

from scalpml.bars import load_1m
from scalpml.candles import build_candles
from scalpml.touches import build_touches

HISTORY = ["level_id", "touch_no", "time_ny", "side", "level", "strength", "mkt", "bias_1h_in", "price", "y_label", "minutes_to_answer"]

if __name__ == "__main__":
    raw = load_1m()
    df = build_touches(raw)
    df.to_csv("data/touches.csv", index=False)
    np.save("data/candles.npy", build_candles(raw, df))
    history = df.assign(minutes_to_answer=(df.y_time_utc - df.time_utc).dt.total_seconds() / 60)
    history[HISTORY].sort_values(["level_id", "touch_no"]).to_csv("data/level_history.csv", index=False, float_format="%.2f")

    print(f"{len(df):,} touches of {df.level_id.nunique():,} levels, {df.time_ny.iloc[0]} to {df.time_ny.iloc[-1]}")
    for name, part in [("all", df), ("09:30-16:00", df[df.is_rth == 1]), ("strength 30+", df[df.strength >= 30])]:
        print(f"{name:13} n={len(part):6,} ", part.y_label.value_counts(normalize=True).mul(100).round(1).to_dict())
