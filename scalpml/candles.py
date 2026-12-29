"""The 5-minute candles leading up to each touch, as a (touches, candles, 5) array.

Prices are in ATRs from the level and flipped for resistance, so every picture reads the
same way: price arrives from above (+) and 0 is the level. The last candle is the
unfinished one, built only from minutes up to the touch.
"""
import numpy as np

from scalpml.bars import remove_roll_jumps
from scalpml.indicators import add_indicators

MAX_CANDLES = 48
COLUMNS = ["open", "high", "low", "close", "volume"]


def build_candles(raw, touches, n=MAX_CANDLES):
    m1 = remove_roll_jumps(raw)
    bars = add_indicators(m1)
    full, vol_avg = bars[COLUMNS].to_numpy(), bars.vol_avg.to_numpy()
    minutes, offset = m1[COLUMNS].to_numpy(), m1.offset.to_numpy()
    start = touches.time_utc.to_numpy(dtype="datetime64[ns]") - np.timedelta64(1, "m")
    times = m1.index.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    touch_minute = np.searchsorted(times, start)
    k_all = bars.index.get_indexer(m1.index[touch_minute].floor("5min"))
    first = np.searchsorted(times, bars.index.tz_localize(None).to_numpy(dtype="datetime64[ns]")[k_all])

    out = np.zeros((len(touches), n, 5), dtype="float32")
    for row, (i, k, f, t) in enumerate(zip(touch_minute, k_all, first, touches.itertuples())):
        now = minutes[f:i + 1]
        partial = [now[0, 0], now[:, 1].max(), now[:, 2].min(), now[-1, 3], now[:, 4].sum()]
        x = np.vstack([full[k - n + 1:k], partial])
        side = 1 if t.side == "support" else -1
        x[:, :4] = side * (x[:, :4] - (t.level - offset[i])) / t.atr
        if side == -1:
            x[:, [1, 2]] = x[:, [2, 1]]  # upside down, the low becomes the high
        x[:, 4] /= vol_avg[k - 1]
        out[row] = x
    return out
