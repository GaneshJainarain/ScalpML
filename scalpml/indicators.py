"""Pine's indicators on 5-minute bars. Row k only uses bars that closed by the end of bar k."""
import numpy as np
import pandas as pd

from scalpml import config as c
from scalpml.bars import NY, resample, session_date


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):  # the smoothing Pine uses for ATR and RSI
    return s.ewm(alpha=1 / n, adjust=False).mean()


def atr(b, n=14):
    prev = b.close.shift()
    true_range = pd.concat([b.high - b.low, (b.high - prev).abs(), (b.low - prev).abs()], axis=1).max(axis=1)
    return rma(true_range, n)


def rsi(close, n=14):
    move = close.diff()
    up, down = rma(move.clip(lower=0), n), rma(-move.clip(upper=0), n)
    return 100 * up / (up + down)


def macd_hist(close):
    macd = ema(close, 12) - ema(close, 26)
    return macd - ema(macd, 9)


def adx(b, n=14):
    up, down = b.high.diff(), -b.low.diff()
    plus = rma(up.where((up > down) & (up > 0), 0.0), n)
    minus = rma(down.where((down > up) & (down > 0), 0.0), n)
    return 100 * rma(((plus - minus).abs() / (plus + minus)).fillna(0), n)


def bias_score(close):
    """The indicator's -4..+4 score: EMA20, EMA stack, RSI, MACD histogram."""
    e20, e50, strength, hist = ema(close, 20), ema(close, 50), rsi(close), macd_hist(close)
    sign = lambda cond: np.where(cond, 1, -1)
    return sign(close > e20) + sign(e20 > e50) + np.where(strength > 55, 1, np.where(strength < 45, -1, 0)) + sign(hist > 0)


def add_indicators(m1: pd.DataFrame) -> pd.DataFrame:
    b = resample(m1, "5min")
    b["atr"] = atr(b)
    b["vol_avg"] = b.volume.rolling(50).mean()
    day = session_date(b.index)

    # VWAP restarts at 18:00 New York, like the chart
    typical = (b.high + b.low + b.close) / 3
    b["vwap"] = (typical * b.volume).groupby(day).cumsum() / b.volume.groupby(day).cumsum()

    # 1-hour values: only hours that had FINISHED when this 5m bar started
    h1 = resample(m1, "1h")
    hour = pd.DataFrame({"bias_1h": bias_score(h1.close), "ema50_1h": ema(h1.close, 50), "ema20_1h": ema(h1.close, 20)}, index=h1.index)
    hour.index += pd.Timedelta(hours=1)  # move from start time to the time it is known
    b = b.join(hour.reindex(b.index, method="ffill"))

    # Daily values: shift(1) = previous finished session
    d = resample(m1, "D")
    daily = pd.DataFrame({"adr": (d.high - d.low).rolling(14).mean(), "pdh": d.high, "pdl": d.low}).shift(1)
    for col in daily:
        b[col] = daily[col].reindex(day).to_numpy()
    return add_market(add_extras(b, typical, day))


def add_extras(b, typical, day):
    """More chart indicators, used only by the x_ features."""
    b["ema20"], b["ema50"] = ema(b.close, 20), ema(b.close, 50)
    b["rsi"], b["macd_hist"], b["adx"] = rsi(b.close), macd_hist(b.close), adx(b)
    # VWAP band width: the volume-weighted spread of today's prices around VWAP
    spread = ((typical - b.vwap) ** 2 * b.volume).groupby(day).cumsum() / b.volume.groupby(day).cumsum()
    b["vwap_sd"] = np.sqrt(spread).clip(lower=0.25)
    # Volume against the previous 20 sessions at this time of day
    ny = b.index.tz_convert(NY)
    usual = b.volume.groupby(ny.hour * 60 + ny.minute).transform(lambda v: v.shift().rolling(20, min_periods=3).mean())
    b["vol_vs_usual"] = (b.volume / usual).fillna(1.0)
    # No bid/ask data here, so guess pressure from where each candle closed: +1 at the high, -1 at the low
    size = (b.high - b.low).where(b.high > b.low)
    pressure = ((2 * b.close - b.high - b.low) / size).fillna(0) * b.volume
    b["pressure"] = pressure.rolling(12).sum() / b.volume.rolling(12).sum()
    return b


def add_market(b: pd.DataFrame) -> pd.DataFrame:
    """Market type: 1 trend up, -1 trend down, 2 range, 3 dead chop, 0 unclear."""
    net = b.close.diff(c.SLOW).fillna(0)
    path = b.close.diff().abs().rolling(c.SLOW).sum()
    b["mkt_er"] = (net.abs() / path.where(path > 0)).fillna(0)
    b["hi"], b["lo"] = b.high.rolling(c.SLOW).max(), b.low.rolling(c.SLOW).min()
    above = (b.close > b.vwap).rolling(c.SLOW).mean()

    # Range vs the average at the same time of day (Pine's running ~20-day average)
    ny = b.index.tz_convert(NY)
    slots, slot_avg, slot_n = (ny.hour * 60 + ny.minute).to_numpy(), np.zeros(1440), np.zeros(1440)
    cols = [b[x].to_numpy() for x in ["high", "low", "close", "vwap", "atr", "mkt_er", "hi", "lo"]]
    net, fast, above = net.to_numpy(), b.close.diff(c.FAST).fillna(0).to_numpy(), above.to_numpy()
    n = len(b)
    out_type, out_warn, out_rel = np.zeros(n, int), np.zeros(n, bool), np.full(n, np.nan)
    mkt = pending = count = 0
    warn_bar = -1000

    for k, (high, low, close, vwap, atr_, er, hi, lo) in enumerate(zip(*cols)):
        rel, s = np.nan, slots[k]
        if hi == hi:  # skips the first bars, where the window is not full (NaN)
            if slot_n[s] >= 5 and slot_avg[s] > 0:
                rel = (hi - lo) / slot_avg[s]
            slot_n[s] += 1
            slot_avg[s] += (hi - lo - slot_avg[s]) / min(slot_n[s], 20)

        range_cut = c.RANGE_OFF if mkt in (2, 3) else c.RANGE_ON
        is_up = net[k] > 0 and close > vwap and (er >= c.TREND_OFF if mkt == 1 else er >= c.TREND_ON and above[k] >= 0.7)
        is_down = net[k] < 0 and close < vwap and (er >= c.TREND_OFF if mkt == -1 else er >= c.TREND_ON and above[k] <= 0.3)
        is_dead = er < range_cut and rel <= (c.DEAD_X + 0.1 if mkt == 3 else c.DEAD_X)
        new = 1 if is_up else -1 if is_down else 3 if is_dead else 2 if er < range_cut else 0

        # Instant warnings, judged against the type we were in
        if k and (high - low > c.SHOCK_X * cols[4][k - 1]
                  or (mkt == 2 and (close > cols[6][k - 1] or close < cols[7][k - 1]))
                  or (mkt == 1 and close < vwap) or (mkt == -1 and close > vwap)
                  or (abs(mkt) == 1 and -mkt * fast[k] > c.FAST_X * atr_)):
            warn_bar = k

        # Switch only after CONFIRM closes in a row agree
        if new == mkt:
            count = 0
        else:
            count = count + 1 if new == pending else 1
            pending = new
            if count >= c.CONFIRM:
                mkt, count = new, 0
        out_type[k], out_rel[k] = mkt, rel
        out_warn[k] = k - warn_bar < 2 or count > 0

    b["mkt"], b["mkt_warn"], b["mkt_rel"] = out_type, out_warn, out_rel
    return b
