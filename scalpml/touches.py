"""Find every touch of an S/R level and build one row for each."""
import numpy as np
import pandas as pd

from scalpml import config as c
from scalpml.bars import NY, remove_roll_jumps, session_date
from scalpml.features import extra_features, history_features, touch_features
from scalpml.indicators import add_indicators
from scalpml.labels import label_touch
from scalpml.levels import LevelTracker


def minute_arrays(m1, bar_of):
    ny, day = m1.index.tz_convert(NY), session_date(m1.index)
    m = {x: m1[x].to_numpy() for x in ["open", "high", "low", "close", "volume", "offset"]}
    m["time"] = m1.index.tz_localize(None).to_numpy()
    m["minute_ny"] = (ny.hour * 60 + ny.minute).to_numpy()
    m["day_high"] = m1.high.groupby(day).cummax().to_numpy()
    m["day_low"] = m1.low.groupby(day).cummin().to_numpy()
    m["bar_end"] = np.append(bar_of[1:] != bar_of[:-1], True)  # last minute of its 5m bar
    return m


def outcome_fits(m1):
    """True where the whole outcome window ends before the session close and the next roll."""
    day = pd.Series(session_date(m1.index), index=m1.index)
    block = (day.ne(day.shift()) | m1.is_roll).cumsum()
    last = m1.index.to_series().groupby(block).transform("last")
    return (m1.index + pd.Timedelta(minutes=c.MAX_MINUTES) <= last).to_numpy()


def build_touches(raw: pd.DataFrame) -> pd.DataFrame:
    m1 = remove_roll_jumps(raw)
    bars = add_indicators(m1)
    bar_of = bars.index.get_indexer(m1.index.floor("5min"))  # which 5m bar each minute is in
    first = np.searchsorted(bar_of, np.arange(len(bars) + 1))
    m, b = minute_arrays(m1, bar_of), {x: bars[x].to_numpy() for x in bars}
    fits, levels, rows = outcome_fits(m1), LevelTracker(bars), []

    for k in range(len(bars)):
        if b["is_roll"][k]:
            levels.reset(k)
        # Zones here were last updated by bar k-1, which has closed
        for z in levels.zones:
            if z.touching or b["high"][k] < z.bot or b["low"][k] > z.top:
                continue
            minutes = slice(first[k], first[k + 1])
            hit = (m["high"][minutes] >= z.bot) & (m["low"][minutes] <= z.top)
            if not hit.any():
                continue
            i = first[k] + int(hit.argmax())
            before = m["close"][i - 1]
            side = 1 if before > z.top else -1 if before < z.bot else 0
            known_at = m["time"][i] + np.timedelta64(1, "m")
            # One open question per level: no new row until the last touch is settled
            if side == 0 or not fits[i] or (z.busy_until is not None and known_at <= z.busy_until):
                continue
            atr = b["atr"][k - 1]
            # Price ran past a target within the touch minute: nothing left to predict
            past_near = side * (m["close"][i] - (z.top if side == 1 else z.bot))
            past_far = side * ((z.bot if side == 1 else z.top) - m["close"][i])
            if max(past_near, past_far) >= c.MOVE_ATR * atr:
                continue
            label, j = label_touch(m, i, side, z.top, z.bot, atr)
            past = history_features(z, known_at)
            z.history.append(label)
            z.busy_until = m["time"][j] + np.timedelta64(1, "m")
            rows.append({
                "time_ny": pd.Timestamp(known_at, tz="UTC").tz_convert(NY), "time_utc": known_at,
                "level_id": z.id, "touch_no": len(z.history),
                "side": "support" if side == 1 else "resistance",
                # Real contract prices, to compare with your chart
                "level": z.mid + m["offset"][i], "zone_top": z.top + m["offset"][i], "zone_bot": z.bot + m["offset"][i],
                "price": m["close"][i] + m["offset"][i],
                **touch_features(m, b, z, i, k - 1, side), **past, **extra_features(m, b, z, i, k - 1, side),
                # y_ columns are the FUTURE: never use them as features
                "y_label": label, "y_time_utc": z.busy_until,
            })
        levels.update(k)

    df = pd.DataFrame(rows)
    df = df.dropna()  # drops the warm-up (ADR needs 14 sessions)
    return df.sort_values("time_utc", kind="stable").reset_index(drop=True)
