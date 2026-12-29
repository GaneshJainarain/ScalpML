"""Does level history help? How many candles?  Run: python -m scripts.compare_candles
Saves each unseen guess to data/guesses.csv, for the case studies."""
from scalpml.experiment import compare

HIST = ("hist_",)
SETUPS = [("features only", (), 0), ("+ level history", HIST, 0)] \
    + [(f"+ history + {n} candles", HIST, n) for n in (6, 12, 24, 48)] + [("24 candles alone", None, 24)]

if __name__ == "__main__":
    compare(SETUPS, "data/guesses.csv")
