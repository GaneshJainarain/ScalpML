"""Pre-training must never see a candle from the test period, and must be able to learn."""
from concurrent.futures import ProcessPoolExecutor
from importlib.util import find_spec
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pytest

from scalpml import pretrain as pt
from scalpml.bars import remove_roll_jumps
from scalpml.indicators import add_indicators


@pytest.fixture(scope="module")
def bars(fake):
    return add_indicators(remove_roll_jumps(fake))


def test_nothing_from_the_test_period(bars):
    cut = bars.index[5000].tz_localize(None)
    table = pt.candle_table(bars)
    pick = pt.usable(table, cut)
    assert len(pick) > 1000 and (table["end"][pick] < np.datetime64(cut)).all()
    # scramble everything from the cut on: what pre-training sees must not change
    changed = bars.copy()
    changed.loc[changed.index >= cut.tz_localize("UTC"), ["open", "high", "low", "close", "volume", "atr"]] = 1.0
    other = pt.candle_table(changed)
    again = pt.usable(other, cut)
    np.testing.assert_array_equal(pt.windows(table, pick), pt.windows(other, again))
    np.testing.assert_array_equal(table["side"][pick], other["side"][again])


def test_answers_match_the_candles(bars):
    table, k = pt.candle_table(bars), 700
    row = table["rows"][k]
    now, ahead = bars.iloc[row], bars.iloc[row + 1:row + 13]
    assert table["size"][k, 0] == pytest.approx(min((ahead.high.max() - now.close) / now.atr, 8), rel=1e-4)
    assert table["size"][k, 2] == pytest.approx(np.clip((ahead.close.iloc[-1] - now.close) / now.atr, -8, 8), rel=1e-4)
    assert pt.windows(table, np.array([k]))[0, -1, 3] == 0  # prices are measured from the latest close


def learn_a_pattern(_):
    """Fake market where the last hour's direction always continues."""
    import torch
    torch.manual_seed(0), np.random.seed(0)
    torch.set_num_threads(2)
    rng, n = np.random.default_rng(0), 24_000
    trend = np.repeat(rng.choice([-1, 1], n // 60), 60)
    close = 5000 + (trend * .5 + rng.normal(0, .5, n)).cumsum()
    index = pd.date_range("2025-01-06", periods=n, freq="5min", tz="UTC")
    b = pd.DataFrame({"open": close, "high": close + .5, "low": close - .5, "close": close, "volume": 1.0, "vol_avg": 1.0, "atr": 1.5}, index=index)
    table = pt.candle_table(b)
    net = pt.make_net(torch, 1, 4)
    pt.pretrain(torch, net, table, index[18_000].tz_localize(None))
    unseen = np.flatnonzero(table["start"] >= np.datetime64(index[18_000].tz_localize(None)))
    guess = np.sign(pt.look_ahead(torch, net, table, unseen)[:, 0])
    return (guess == table["side"][unseen])[table["side"][unseen] != 0].mean()


@pytest.mark.skipif(find_spec("torch") is None, reason="PyTorch is optional")
def test_pretraining_finds_a_pattern_that_exists():
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        assert pool.submit(learn_a_pattern, 0).result() > 0.75
