"""Download 1-minute MES bars from Databento. Works on Mac, Windows and Linux.

Setup (Terminal):
    python3.12 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    python -m scripts.download_mes              # shows the cost, then asks before downloading
    python -m scripts.download_mes --years 5    # more history (MES starts in May 2019)

Your API key is typed at a hidden prompt and never saved. Don't paste it into a chat.
"""
import argparse
import os
from datetime import date, timedelta
from getpass import getpass

import databento as db

DATASET = "GLBX.MDP3"      # CME Globex
SCHEMA = "ohlcv-1m"        # 1-minute bars
MES_LAUNCH = date(2019, 5, 6)


def build_request(years: float) -> dict:
    # Stop two days back: the newest data can need a live license
    end = date.today() - timedelta(days=2)
    start = max(MES_LAUNCH, end - timedelta(days=int(365.25 * years)))
    return {
        "dataset": DATASET,
        "schema": SCHEMA,
        "symbols": ["MES.v.0"],     # always the most-traded MES contract
        "stype_in": "continuous",
        "start": start.isoformat(),
        "end": end.isoformat(),
    }


def tidy(df):
    """Keep what we need, add New York time, and flag contract rolls."""
    df = df[["open", "high", "low", "close", "volume", "instrument_id"]].copy()
    df.index.name = "time_utc"
    df.insert(0, "time_ny", df.index.tz_convert("America/New_York"))
    # Prices are NOT back-adjusted. The jump at each roll is not a real move.
    df["is_roll"] = df["instrument_id"].ne(df["instrument_id"].shift()) & df["instrument_id"].shift().notna()
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=float, default=3)
    parser.add_argument("--out", default="data/mes_1m.csv.gz")
    args = parser.parse_args()

    key = os.environ.get("DATABENTO_API_KEY") or getpass("Databento API key (hidden): ")
    client = db.Historical(key.strip())
    request = build_request(args.years)

    cost = client.metadata.get_cost(**request)
    print(f"{request['start']} to {request['end']}: ${cost:.2f} (free credits apply first)")
    if input("Download? Type yes: ").strip().lower() != "yes":
        print("Nothing downloaded.")
        return

    df = tidy(client.timeseries.get_range(**request).to_df())
    df.to_csv(args.out)
    print(f"Saved {len(df):,} bars to {args.out}")
    print(f"First {df['time_ny'].iloc[0]}  Last {df['time_ny'].iloc[-1]}  Rolls {int(df['is_roll'].sum())}")


if __name__ == "__main__":
    main()
