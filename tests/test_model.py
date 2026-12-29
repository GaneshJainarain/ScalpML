"""The time split must not leak, and pretend trades must fill honestly."""
import numpy as np
import pandas as pd
import pytest

from scalpml import backtest as bt, config as c, model as md
from scalpml.touches import build_touches


@pytest.fixture(scope="module")
def touches(fake):
    df = build_touches(fake)
    for col in ["time_utc", "y_time_utc"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df.sort_values("time_utc", kind="stable").reset_index(drop=True)


def test_training_outcomes_end_before_testing_starts(touches):
    dev, holdout = md.split_holdout(touches)
    assert dev.y_time_utc.max() < holdout.time_utc.min()
    folds = list(md.walk_forward(dev))
    assert len(folds) == c.FOLDS
    for train, test in folds:
        assert train.y_time_utc.max() < test.time_utc.min()
    tested = pd.concat([t for _, t in folds]).index
    assert not tested.duplicated().any() and tested.max() == dev.index.max()


def test_purge_really_removes_rows(touches):
    dropped = [((dev_t := touches[touches.time_utc < s]).y_time_utc >= s).sum() for s in touches.time_utc.iloc[100:200]]
    assert max(dropped) > 0


def test_no_future_or_chart_columns_in_features(touches, fake):
    x = md.make_features(bt.add_trades(touches, fake))
    assert not [col for col in x if col.startswith("y_") or col in md.NOT_FEATURES]
    with pytest.raises(AssertionError, match="Name answers y_"):
        md.make_features(touches.assign(held="bounce"))
    assert x.shape[1] == 32 + 1 + 3  # + is_support, market type split into 4 yes/no columns


def trade(bars, d=1, target=103, stop=96, close_stop=None):
    """bars = (open, high, low, close) after the signal minute, which is minute 0."""
    a = np.array([(100, 100, 100, 100)] + bars, float)
    if d == -1:
        a = 200 - a[:, [0, 2, 1, 3]]
        target, stop, close_stop = 200 - target, 200 - stop, close_stop and 200 - close_stop
    m = dict(zip(["open", "high", "low", "close"], a.T))
    m["time"] = np.datetime64("2025-01-06T15:00") + np.arange(len(a)) * np.timedelta64(1, "m")
    m["bar_end"] = np.arange(len(a)) % 5 == 4
    return bt.simulate(m, 0, d, target, stop, close_stop)


FLAT = (100, 100, 100, 100)


@pytest.mark.parametrize("d", [1, -1])
@pytest.mark.parametrize("bars,close_stop,expected", [
    ([FLAT, (100, 104, 100, 104)], None, (3, 2)),
    ([FLAT, (100, 104, 95, 100)], None, (-4, 2)),          # both touched: count the loss
    ([FLAT, (94, 95, 93, 94)], None, (-6, 2)),             # gap past the stop: worse fill
    ([FLAT] * 3 + [(100, 100, 98, 98), (97.5, 99, 97, 99)], 99, (-2.5, 5)),  # out at the NEXT open
    ([(101, 101, 101, 101), (101, 103, 101, 103)], None, (2, 2)),            # entry is the next open, not the signal price
    ([FLAT] * 70, None, (0, 60)),
])
def test_simulated_fills(bars, close_stop, expected, d):
    assert trade(bars, d, close_stop=close_stop) == expected


def test_costs():
    assert (bt.cost(1), bt.cost(2)) == pytest.approx((4.30, 6.80))
