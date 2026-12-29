"""Load 1-minute bars and build bigger bars from them."""
import pandas as pd

NY = "America/New_York"


def load_1m(path="data/mes_1m.csv.gz") -> pd.DataFrame:
    """1-minute bars indexed by START time in UTC (a 09:30 bar covers 09:30:00-09:30:59)."""
    df = pd.read_csv(path)
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    return df.drop(columns="time_ny").set_index("time_utc")


def session_date(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """CME trading day. It starts at 18:00 New York, so Sunday evening counts as Monday."""
    # Wall-clock time (no zone), so adding 6 hours is right on clock-change days too
    return (index.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=6)).normalize()


def remove_roll_jumps(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract each roll's jump from every LATER price.

    Usual back-adjusting rewrites old prices using future rolls. This way old
    prices never change. raw price = adjusted price + offset.
    """
    df = df.copy()
    jump = (df["open"] - df["close"].shift()).where(df["is_roll"], 0.0)
    df["offset"] = jump.cumsum()
    for col in ["open", "high", "low", "close"]:
        df[col] -= df["offset"]
    return df


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Bigger bars, labelled by START time. A 'D' bar is one CME session."""
    key = session_date(df.index) if rule == "D" else df.index.floor(rule)
    return df.groupby(key).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                               close=("close", "last"), volume=("volume", "sum"), is_roll=("is_roll", "any"))
