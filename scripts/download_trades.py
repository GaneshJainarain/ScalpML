"""Buy MES trades (order flow) for only the 5 minutes before each touch.  Run: python -m scripts.download_trades

1. Prices every window (free, about 10 minutes). Databento rounds each window out to 10-minute
   blocks for this estimate but bills only the data sent, so the bill should be far lower.
2. Downloads only if you type "yes".
Uses the year before the sealed final-test period. Safe to stop and rerun: finished windows
are kept in data/trades/ and not bought again. Your API key is hidden and never saved.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
from pathlib import Path

import databento as db
import pandas as pd

from scalpml.bars import load_1m
from scalpml.model import load_touches, split_holdout

FOLDER = Path("data/trades")
MINUTES = 5            # how much to buy before each touch, the touch minute included
CALLS_PER_SECOND = 15  # Databento allows 20 price checks a second
MAX_SPEND = 30         # dollars: stop buying when the running tally gets here
PRICE_PER_BYTE = 120.44 / 4.6e9  # from the full-year quote. shortcut: update if Databento changes its price
CHECK_FIRST = 20       # compare this many windows with our own volume before buying the rest
QUERY = dict(dataset="GLBX.MDP3", schema="trades", symbols=["MES.v.0"], stype_in="continuous")


def touch_windows(touch_times, minutes=MINUTES):
    """[start, end) before each touch, with overlaps joined so nothing is bought twice."""
    windows = []
    for end in sorted(touch_times):
        start = end - pd.Timedelta(minutes=minutes)
        if windows and start <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], end)
        else:
            windows.append([start, end])
    return windows


def file_for(window):
    return FOLDER / f"{window[0]:%Y%m%dT%H%M}_{window[1]:%Y%m%dT%H%M}.dbn.zst"


class Throttle:
    """Keeps all threads together under the rate limit."""
    def __init__(self, per_second):
        self.gap, self.next, self.lock = 1 / per_second, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            self.next = max(self.next, now) + self.gap
            pause = self.next - self.gap - now
        time.sleep(max(pause, 0))


def polite(call, throttle):
    """Run a request, waiting when Databento says 'too many' (refused requests are not billed)."""
    for _ in range(6):
        throttle.wait()
        try:
            return call()
        except db.BentoHttpError as e:
            if e.http_status != 429:
                raise
            time.sleep(float((e.headers or {}).get("Retry-After", 1)))
    raise RuntimeError("Databento keeps saying 'too many requests'. Try again later.")


def price_all(client, windows, throttle):
    """Exact price of each window. Remembered in prices.json, so a rerun is quick."""
    book = FOLDER / "prices.json"
    prices = json.loads(book.read_text()) if book.exists() else {}
    todo = [w for w in windows if file_for(w).name not in prices]

    def price(w):
        prices[file_for(w).name] = polite(lambda: client.metadata.get_cost(**QUERY, start=w[0].isoformat(), end=w[1].isoformat()), throttle)

    try:
        with ThreadPoolExecutor(8) as pool:
            for n, _ in enumerate(pool.map(price, todo), 1):
                if n % 250 == 0 or n == len(todo):
                    print(f"  priced {n:,}/{len(todo):,}", flush=True)
    finally:
        book.write_text(json.dumps(dict(prices)))
    return sum(prices[file_for(w).name] for w in windows)


def dollars(path):
    """What a finished window should have cost, from the size of the data in it."""
    return db.DBNStore.from_file(path).to_ndarray().nbytes * PRICE_PER_BYTE


def buy(client, w, throttle):
    path = file_for(w)
    part = path.with_name(path.name + ".part")  # renamed only when complete

    def get():
        part.unlink(missing_ok=True)
        client.timeseries.get_range(**QUERY, start=w[0].isoformat(), end=w[1].isoformat(), path=part)

    polite(get, throttle)
    part.rename(path)
    return dollars(path)


def matches_our_volume(windows, volume):
    """Do the trades add up to the volume in the 1-minute bars we already have?"""
    bought = sum(int(db.DBNStore.from_file(file_for(w)).to_ndarray()["size"].sum()) for w in windows)
    ours = sum(int(volume[(volume.index >= a) & (volume.index < b)].sum()) for a, b in windows)
    print(f"  check: {bought:,} contracts in the trades, {ours:,} in our 1-minute bars")
    return abs(bought - ours) <= 0.02 * ours


def main():
    dev, sealed = split_holdout(load_touches())
    end = sealed.time_utc.iloc[0]
    times = dev.time_utc[dev.time_utc >= end - pd.DateOffset(years=1)]
    windows = touch_windows(times)
    todo = [w for w in windows if not file_for(w).exists()]
    print(f"{len(times):,} touches, {times.min():%Y-%m-%d} to {times.max():%Y-%m-%d}: {len(windows):,} windows, {len(todo):,} still to buy")
    if not todo:
        return
    volume, throttle = load_1m().volume, Throttle(CALLS_PER_SECOND)
    client = db.Historical(getpass("Databento API key (hidden): ").strip())
    FOLDER.mkdir(parents=True, exist_ok=True)
    print("Pricing (free)...")
    print(f"AT MOST: ${price_all(client, todo, throttle):.2f} (rounded-up estimate). Buying stops at about ${MAX_SPEND}.   Free credits, if you have any left, apply first.")
    if input("Download? Type yes: ").strip().lower() != "yes":
        print("Nothing downloaded.")
        return

    spent = sum(dollars(file_for(w)) for w in windows if file_for(w).exists())  # earlier runs count too
    if spent >= MAX_SPEND:
        raise SystemExit(f"Already at the ${MAX_SPEND} limit. Nothing more was bought.")
    for w in todo[:CHECK_FIRST]:
        spent += buy(client, w, throttle)
    if not matches_our_volume(todo[:CHECK_FIRST], volume):
        print("STOPPED: the trades don't match our bars. Nothing more was bought.")
        return
    rest = todo[CHECK_FIRST:]
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(buy, client, w, throttle) for w in rest]
        try:
            for n, job in enumerate(jobs, 1):
                spent += job.result()
                if spent >= MAX_SPEND:
                    raise SystemExit(f"Reached the ${MAX_SPEND} limit.")
                if n % 250 == 0 or n == len(jobs):
                    print(f"  downloaded {n:,}/{len(jobs):,}, about ${spent:.2f} so far", flush=True)
        except BaseException:  # any error or Ctrl-C: stop buying, keep what is finished
            pool.shutdown(cancel_futures=True)
            print("Stopped early. Finished windows are saved; run the same command to continue.")
            raise
    print("Done.")


if __name__ == "__main__":
    main()
