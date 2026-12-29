"""Features at the close of the touch minute.

i = the touch minute (finished). k = the last FINISHED 5-minute bar. Nothing later is read.
"Into the level" is positive: falling into support and rising into resistance look the same.
"""
import numpy as np


def touch_features(m, b, z, i, k, side):
    atr, price = b["atr"][k], m["close"][i]
    f = {
        "strength": z.strength, "pivots": z.pivots, "rejections": z.rejections,
        "tests": z.tests, "recent_tests": z.recent_tests, "flips": z.flips,
        "level_age_bars": k - z.first_bar, "bars_since_touch": k - z.last_touch,
        "depth_in_zone": side * ((z.top if side == 1 else z.bot) - price) / atr,
    }

    # Trend and efficiency. Speed is the same number: ATRs travelled into the level
    for n in (5, 15, 60):
        closes = m["close"][i - n:i + 1]
        net, path = closes[-1] - closes[0], abs(closes[1:] - closes[:-1]).sum()
        f[f"move_in_{n}m"] = -side * net / atr
        f[f"efficiency_{n}m"] = abs(net) / path if path else 0.0

    # Approach volume (1 = normal for the last 50 five-minute bars)
    f["volume_5m"] = m["volume"][i - 4:i + 1].sum() / b["vol_avg"][k]
    f["volume_touch"] = m["volume"][i] * 5 / b["vol_avg"][k]

    # Wicks on the level's side, as a share of the bar (rejection when large)
    f["wick_touch"] = _wick(m, slice(i, i + 1), side)
    f["wick_3bars"] = _wick(b, slice(k - 2, k + 1), side)

    # Market type, VWAP, 1h bias
    mkt = b["mkt"][k]
    f["mkt"] = mkt
    f["mkt_trend_in"] = -side * mkt if abs(mkt) == 1 else 0
    f["mkt_warn"] = int(b["mkt_warn"][k])
    f["mkt_range_vs_normal"] = b["mkt_rel"][k]
    f["vwap_dist"] = side * (price - b["vwap"][k]) / atr   # + = VWAP lies behind the level
    f["bias_1h_in"] = -side * b["bias_1h"][k]

    # Time and how much of a normal day is used up
    f["minute_ny"] = m["minute_ny"][i]
    f["is_rth"] = int(570 <= m["minute_ny"][i] < 960)
    # adr[k + 1] is safe: it averages sessions that finished before today
    f["adr_used"] = (m["day_high"][i] - m["day_low"][i]) / b["adr"][k + 1]
    f["atr"] = atr

    # Range = high/low of the last hour, the classifier's window
    hi, lo = b["hi"][k], b["lo"][k]
    f["range_width"] = (hi - lo) / atr
    f["range_pos"] = (price - lo) / (hi - lo) if hi > lo else 0.5   # 0 = bottom, 1 = top
    f["bars_in_range"] = _bars_in_range(b["close"], k, hi, lo)
    return f


def extra_features(m, b, z, i, k, side):
    """More indicators, in three groups. Same direction rule: positive = pushing into the level."""
    atr, price = b["atr"][k], m["close"][i]
    f = {}
    for name in ("ema20", "ema50", "ema20_1h", "ema50_1h"):
        f[f"x_trend_{name}"] = side * (price - b[name][k]) / atr  # + = the average lies behind the level
    f["x_trend_rsi"] = -side * (b["rsi"][k] - 50)
    f["x_trend_macd"] = -side * b["macd_hist"][k] / atr
    f["x_trend_adx"] = b["adx"][k]

    f["x_volume_vs_usual"] = b["vol_vs_usual"][k]
    f["x_volume_pressure"] = -side * b["pressure"][k]
    # Volume profile of the last 200 candles in 40 price rows, like the chart
    window = slice(max(0, k - 199), k + 1)
    middle, volume = (b["high"][window] + b["low"][window] + b["close"][window]) / 3, b["volume"][window]
    rows, edges = np.histogram(middle, bins=40, weights=volume)
    busiest = rows.argmax()
    f["x_volume_poc_dist"] = side * (z.mid - (edges[busiest] + edges[busiest + 1]) / 2) / atr
    row = np.searchsorted(edges, z.mid, side="right") - 1
    f["x_volume_at_level"] = rows[row] / rows[busiest] if 0 <= row < 40 else 0.0

    f["x_price_vwap_to_level"] = side * (z.mid - b["vwap"][k]) / atr
    f["x_price_vwap_bands"] = side * (price - b["vwap"][k]) / b["vwap_sd"][k]
    f["x_price_vwap_slope"] = -side * (b["vwap"][k] - b["vwap"][k - 6]) / atr
    # k + 1 = the current bar; its prior-day values come from finished sessions
    for name, ref in [("prior_high", b["pdh"][k + 1]), ("prior_low", b["pdl"][k + 1]), ("day_high", m["day_high"][i]), ("day_low", m["day_low"][i])]:
        f[f"x_price_{name}"] = side * (z.mid - ref) / atr
    return f


def history_features(z, known_at):
    """How earlier touches of this same level ended. All were settled before this touch."""
    f = {"hist_touches": len(z.history)}
    for name in ("bounce", "break", "fakeout"):
        f[f"hist_{name}"] = z.history.count(name)
        f[f"hist_last_{name}"] = int(z.history[-1:] == [name])
    f["hist_minutes_since"] = (known_at - z.busy_until) / np.timedelta64(1, "m") if z.history else 0.0
    return f


def _wick(a, s, side):
    high, low, open_, close = a["high"][s], a["low"][s], a["open"][s], a["close"][s]
    total = (high - low).sum()
    if total == 0:
        return 0.0
    wick = np.minimum(open_, close) - low if side == 1 else high - np.maximum(open_, close)
    return wick.sum() / total


def _bars_in_range(close, k, hi, lo, cap=288):
    """How many 5m closes in a row, going back, stayed inside the current range."""
    n = 0
    while n < cap and k - n >= 0 and lo <= close[k - n] <= hi:
        n += 1
    return n
