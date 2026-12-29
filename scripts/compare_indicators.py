"""Do more indicators help?  Run: python -m scripts.compare_indicators"""
from scalpml.experiment import compare

TREND, VOLUME, PRICE = "x_trend_", "x_volume_", "x_price_"
SETUPS = [("features only", (), 0), ("+ EMAs RSI MACD ADX", (TREND,), 0), ("+ volume group", (VOLUME,), 0),
          ("+ VWAP and key prices", (PRICE,), 0), ("+ all indicators", (TREND, VOLUME, PRICE), 0)]

if __name__ == "__main__":
    compare(SETUPS)
