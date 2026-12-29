"""Compare models that see different inputs. Walk-forward on the older 80% only.
A setup is (name, optional feature groups or None, number of candles)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scalpml import backtest as bt, model as md
from scalpml.bars import load_1m, session_date


def inputs(df, candles, keep, n):
    parts = [] if keep is None else [md.make_features(df, keep)]
    if n:
        parts.append(pd.DataFrame(candles[df.index, -n:].reshape(len(df), -1), index=df.index,
                                  columns=[f"{c}_{n - i}" for i in range(n) for c in "ohlcv"]))
    return pd.concat(parts, axis=1)


def load():
    """(prices, research touches, candles, walk-forward folds). The sealed 20% is dropped here."""
    raw, touches, candles = load_1m(), md.load_touches(), np.load("data/candles.npy")
    assert len(touches) == len(candles), "run build_touches again"
    dev, holdout = md.split_holdout(touches)
    del holdout
    return raw, dev, candles, list(md.walk_forward(dev))


def trades_from(probs, folds, traded):
    """The trades a model would have taken, fold by fold."""
    return pd.concat([bt.choose_trades(traded.loc[te.index], bt.expected_dollars(traded.loc[tr.index], traded.loc[te.index], q))
                      for (tr, te), q in zip(folds, probs)])


def compare(setups, save_to=None):
    raw, dev, candles, folds = load()
    traded = bt.add_trades(dev, raw)

    def run(job):
        (name, keep, n), kind = job
        x, probs = inputs(dev, candles, keep, n), []
        for train, test in folds:
            model = md.logistic() if kind == "logistic" else md.lightgbm()
            probs.append(model.fit(x.loc[train.index], train.y_label).predict_proba(x.loc[test.index]))
        return probs

    jobs = [(s, kind) for kind in ("logistic", "lightgbm") for s in setups]
    with ThreadPoolExecutor(3) as pool:  # each LightGBM uses 4 cores
        results = list(pool.map(run, jobs))

    test = pd.concat([t for _, t in folds])
    y, days = test.y_label.to_numpy(), session_date(pd.DatetimeIndex(test.time_utc))
    two = np.isin(y, ["bounce", "break"])
    print(f"{len(test):,} unseen touches. Improvement = lower log loss than 'features only' (above 0 = better)")
    print(f"{'model':9} {'inputs':25}{'accuracy':>9}{'improvement (95% range)':>32}{'bounce v break':>16}{'trades':>8}{'$ after 1 tick (95% range)':>30}")
    saved = test[["time_utc", "level_id", "touch_no", "y_label"]].copy()
    for ((name, _, _), kind), probs in zip(jobs, results):
        p = np.vstack(probs)
        acc, loss = md.row_scores(p, y)
        if name == "features only":
            base = loss
        lo, hi = md.interval(base - loss, days)
        auc = roc_auc_score(y[two] == "bounce", (p[:, 0] / (p[:, 0] + p[:, 1]))[two])
        trades = trades_from(probs, folds, traded)
        net = trades.gross - bt.cost(1)
        a, b = md.interval(net, session_date(pd.DatetimeIndex(trades.time_utc)))
        print(f"{kind:9} {name:25}{acc.mean():9.1%}{(base - loss).mean():+14.4f} ({lo:+.4f} to {hi:+.4f}){auc:16.3f}{len(trades):8,}{net.mean():+12.2f} ({a:+.2f} to {b:+.2f})")
        for n, label in enumerate(md.LABELS):
            saved[f"{kind}|{name}|{label}"] = p[:, n]
    if save_to:
        saved.to_csv(save_to, index=False)
