"""Price more data from Databento WITHOUT downloading any.  Run: python -m scripts.check_costs"""
from getpass import getpass

import databento as db
import pandas as pd

from scalpml.bars import load_1m

WANTED = [("MES trades (order flow)", "MES.v.0", "trades"), ("ES trades (the big contract)", "ES.v.0", "trades"),
          ("MNQ 1-minute bars", "MNQ.v.0", "ohlcv-1m"), ("ES 1-minute bars", "ES.v.0", "ohlcv-1m")]

if __name__ == "__main__":
    index = load_1m().index
    end = index[-1].date().isoformat()
    client = db.Historical(getpass("Databento API key (hidden): ").strip())
    for years in (3, 1):
        start = max(index[0], index[-1] - pd.Timedelta(days=365.25 * years)).date().isoformat()
        print(f"\n{start} to {end}")
        for name, symbol, schema in WANTED:
            q = dict(dataset="GLBX.MDP3", symbols=[symbol], stype_in="continuous", schema=schema, start=start, end=end)
            print(f"  {name:30} ${client.metadata.get_cost(**q):9.2f}   {client.metadata.get_billable_size(**q) / 1e9:6.2f} GB")
    print("\nNothing was downloaded or charged. Free credits, if you have any left, apply first.")
