"""Audit the 1-minute file: gaps, duplicates, time zones, contract rolls.  Run: python -m scripts.check_data"""
import pandas as pd

from scalpml.bars import NY, load_1m, session_date


def main():
    df = load_1m()
    ny = df.index.tz_convert(NY)
    print(f"{len(df):,} bars, {ny[0]} to {ny[-1]}")

    print("\nBASIC CHECKS (all should be 0)")
    print("duplicate times  ", df.index.duplicated().sum())
    print("out of order     ", (df.index.to_series().diff() < pd.Timedelta(0)).sum())
    print("missing values   ", df.isna().sum().sum())
    print("impossible OHLC  ", ((df.high < df[["open", "close", "low"]].max(axis=1)) | (df.low > df[["open", "close"]].min(axis=1))).sum())
    print("zero volume      ", (df.volume <= 0).sum())
    print("off the 0.25 tick", (df[["open", "high", "low", "close"]] % 0.25 != 0).any(axis=1).sum())

    print("\nTIME ZONE (CME is closed 17:00-18:00 New York, and volume should jump at 09:30)")
    print("bars in the 17:00 hour:", (ny.hour == 17).sum())
    by_min = df.volume.groupby(ny.strftime("%H:%M")).median()
    print("median volume by minute:", by_min.loc["09:28":"09:32"].to_dict())
    for month in (1, 7):  # winter and summer clocks
        m = ny.month == month
        v = df.volume[m].groupby(ny[m].strftime("%H:%M")).median()
        print(f"  month {month}: 09:29 {v['09:29']:.0f}, 09:30 {v['09:30']:.0f}")

    print("\nGAPS")
    step = df.index.to_series().diff()
    day = pd.Series(session_date(df.index), index=df.index)
    inside = step[(step > pd.Timedelta(minutes=1)) & (day == day.shift())]
    rth = (inside.index.tz_convert(NY).strftime("%H:%M") >= "09:30") & (inside.index.tz_convert(NY).strftime("%H:%M") < "16:00")
    print(f"gaps inside a session: {len(inside)}, missing minutes {int(inside.dt.total_seconds().sum() / 60 - len(inside))}, ending 09:30-16:00: {rth.sum()}")
    for t, g in inside.sort_values(ascending=False).head(12).items():
        print(f"  {g} ending {t.tz_convert(NY)}")
    per_day = df.groupby(session_date(df.index)).size()
    print(f"sessions {len(per_day)}, median {per_day.median():.0f} bars (full day = 1380)")
    print("short sessions (<1200 bars):", {str(d.date()): int(n) for d, n in per_day[per_day < 1200].items()})
    missing = pd.bdate_range(per_day.index[0], per_day.index[-1]).difference(per_day.index)
    print("weekdays with no data:", [str(d.date()) for d in missing])

    print("\nROLLS")
    prev = df.shift()
    for t, r in df[df.is_roll].iterrows():
        print(f"  {t.tz_convert(NY)}  {int(prev.instrument_id[t])} -> {int(r.instrument_id)}  jump {r.open - prev.close[t]:+.2f}")

    print("\nBIGGEST 1-MINUTE JUMPS inside a session, rolls excluded")
    jump = (df.open - prev.close)[(day == day.shift()) & ~df.is_roll]
    for t in jump.abs().nlargest(8).index:
        print(f"  {t.tz_convert(NY)}  {jump[t]:+.2f}")


if __name__ == "__main__":
    main()
