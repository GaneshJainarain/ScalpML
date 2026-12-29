"""The extra models must be able to learn, and must line up with our label order."""
from concurrent.futures import ProcessPoolExecutor
from importlib.util import find_spec
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pytest

from scalpml import model as md
from scalpml.zoo import GRU, MODELS


@pytest.fixture(scope="module")
def puzzle():
    """The answer depends on the ORDER of the candles: did the spike come early or late, and was it up or down?"""
    rng = np.random.default_rng(0)
    n = 12_000  # about the size of our training sets
    y = rng.integers(0, 4, n)
    candles = rng.normal(0, .3, (n, 24, 5))
    where = np.where(y % 2 == 0, 4, 18)
    candles[np.arange(n), where, 3] += np.where(y < 2, 3, -3)
    x = pd.DataFrame(candles.reshape(n, -1), columns=[f"{c}_{24 - i}" for i in range(24) for c in "ohlcv"])
    x["fact"] = rng.normal(size=n)
    return x, np.array(md.LABELS)[y]


def fit_gru(x, y):
    return GRU().fit(x[:10_000], y[:10_000]).predict_proba(x[10_000:])


@pytest.mark.skipif(find_spec("torch") is None, reason="PyTorch is optional")
def test_gru_can_learn_order(puzzle):
    x, y = puzzle
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:  # away from LightGBM, as in compare_models
        p = pool.submit(fit_gru, x, y).result()
    assert (np.array(md.LABELS)[p.argmax(axis=1)] == y[10_000:]).mean() > 0.9
    np.testing.assert_allclose(p.sum(axis=1), 1)


@pytest.mark.parametrize("name", [n for n in MODELS if "GRU" not in n])
def test_other_models_learn_and_keep_label_order(name):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 1600)
    x = pd.DataFrame(rng.normal(0, .5, (1600, 6)) + np.eye(4, 6)[y] * 3)
    x.columns = [f"f{i}" for i in range(6)]
    p = MODELS[name][0]().fit(x[:1200], np.array(md.LABELS)[y[:1200]]).predict_proba(x[1200:])
    assert (p.argmax(axis=1) == y[1200:]).mean() > 0.9
