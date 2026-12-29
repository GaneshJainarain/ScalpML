"""Each label on a hand-made price path. Zone 99-100, ATR 2: bounce at 103, break at 96."""
import numpy as np
import pytest

from scalpml.labels import label_touch

IN, UP, DOWN, THROUGH = 99.5, 103, 96, 98.5


def run(path, side=1, touch_minute=0):
    """path = closes after the touch, one per minute. 5m bars end on minutes 4, 9, 14..."""
    p = np.array([IN] * (touch_minute + 1) + path, float)
    if side == -1:
        p = 199 - p  # mirror image: same story at a resistance
    n = len(p)
    m = {"time": np.datetime64("2025-01-06T15:00") + np.arange(n) * np.timedelta64(1, "m"),
         "high": p, "low": p, "close": p, "bar_end": np.arange(n) % 5 == 4}
    label, j = label_touch(m, touch_minute, side, 100, 99, 2.0)
    return label, j


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("path,expected", [
    ([IN, IN, UP], ("bounce", 3)),
    ([DOWN, IN, UP], ("bounce", 3)),                    # a spike is not a close through
    ([IN, IN, IN, THROUGH, 98, DOWN], ("break", 6)),
    ([IN, IN, IN, DOWN], ("break", 4)),                 # the close itself went the distance
    ([IN, IN, IN, THROUGH, 98, IN, IN, IN, IN], ("fakeout", 9)),  # decided at the 5m close
    ([IN] * 80, ("nothing", 60)),
    ([THROUGH] * 80, ("nothing", 60)),                  # broke but went nowhere
    ([IN] * 60 + [UP], ("nothing", 60)),                # too late
])
def test_labels(path, expected, side):
    assert run(path, side) == expected


def test_touch_minute_that_already_closed_through():
    p = np.array([IN] * 4 + [THROUGH, IN, UP], float)
    m = {"time": np.datetime64("2025-01-06T15:00") + np.arange(7) * np.timedelta64(1, "m"),
         "high": p, "low": p, "close": p, "bar_end": np.array([0, 0, 0, 0, 1, 0, 1], bool)}
    assert label_touch(m, 4, 1, 100, 99, 2.0) == ("fakeout", 6)


def test_strict_fakeout_must_return_to_the_original_side(monkeypatch):
    from scalpml import config as c
    path = [IN, IN, IN, THROUGH] + [IN] * 5 + [100.5] * 5  # minute 9 closes inside the zone, minute 14 above it
    assert run(path) == ("fakeout", 9)
    monkeypatch.setattr(c, "FULL_RETURN", True)
    assert run(path) == ("fakeout", 14)
