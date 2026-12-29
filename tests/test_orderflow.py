"""Order-flow measures on hand-made trades, and proof that they stop at the touch."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scalpml.orderflow import flow_features

END = pd.Timestamp("2025-06-02 14:00", tz="UTC")


def tape(rows):
    """rows = (seconds before the touch, price, size, side)"""
    rows = sorted(rows, key=lambda r: -r[0])
    return {"time": np.array([END.value - int(r[0] * 1e9) for r in rows]), "price": np.array([r[1] for r in rows], float),
            "size": np.array([r[2] for r in rows]), "side": np.array([r[3] for r in rows])}


def touch(side="support"):
    return SimpleNamespace(time_utc=END, side=side, zone_top=100.0, zone_bot=99.0, atr=2.0, volume_per_minute=50.0)


ROWS = [(200, 103, 10, 1), (100, 102, 10, -1), (50, 101, 20, -1), (30, 100, 20, -1), (5, 100, 10, 1)]


def test_selling_into_support():
    f = flow_features(touch(), tape(ROWS))
    assert f["of_push_5m"] == pytest.approx((50 - 20) / 70)      # sellers minus buyers, over all volume
    assert f["of_push_1m"] == pytest.approx((40 - 10) / 50)
    assert f["of_push_zone"] == pytest.approx((20 - 10) / 30)
    assert f["of_absorption"] == pytest.approx(30 / 50 - 0.5)    # net 30 sold, and price fell 1 point = 0.5 ATR
    assert f["of_speed"] == pytest.approx(3 / 1)


def test_resistance_is_the_mirror_image():
    mirrored = [(s, 199 - p, n, -side) for s, p, n, side in ROWS]
    assert flow_features(touch("resistance"), tape(mirrored)) == pytest.approx(flow_features(touch(), tape(ROWS)))


def test_trades_at_or_after_the_touch_are_ignored():
    future = [(0, 90, 999, -1), (-0.001, 90, 999, -1), (-30, 90, 999, 1)]
    assert flow_features(touch(), tape(ROWS + future)) == flow_features(touch(), tape(ROWS))
    assert flow_features(touch(), tape(ROWS + [(301, 90, 999, 1)])) == flow_features(touch(), tape(ROWS))


def test_no_trades_is_not_an_error():
    f = flow_features(touch(), tape([]))
    assert all(np.isfinite(list(f.values())))
