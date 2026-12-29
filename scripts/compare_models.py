"""Do other kinds of model do better?  Run: python -m scripts.compare_models   (needs: pip install torch)
Same touches, same walk-forward rounds, same costs for every model. Saves the table to docs/results/models.csv."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scalpml import backtest as bt, model as md
from scalpml.bars import session_date
from scalpml.experiment import inputs, load, trades_from
from scalpml.zoo import MODELS


def run(name):
    """Train and predict every round. Runs in its own process, so PyTorch and LightGBM never share one."""
    make, n = MODELS[name]
    _, dev, candles, folds = load()
    x = inputs(dev, candles, (), n)
    return [make().fit(x.loc[train.index], train.y_label).predict_proba(x.loc[test.index]) for train, test in folds]


def main():
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        # slowest first, so the processes finish together
        order = sorted(MODELS, key=lambda n: "GRU" not in n)
        results = dict(zip(order, pool.map(run, order)))
    results = {name: results[name] for name in MODELS}
    results["average of all"] = [np.mean(p, axis=0) for p in zip(*results.values())]

    raw, dev, _, folds = load()
    traded = bt.add_trades(dev, raw)
    test = pd.concat([t for _, t in folds])
    y, days = test.y_label.to_numpy(), session_date(pd.DatetimeIndex(test.time_utc))
    two = np.isin(y, ["bounce", "break"])
    guess = np.vstack([np.tile([(tr.y_label == n).mean() for n in md.LABELS], (len(te), 1)) for tr, te in folds])
    base_acc, base_loss = md.row_scores(guess, y)
    light = md.row_scores(np.vstack(results["lightgbm"]), y)[1]

    print(f"{len(test):,} unseen touches. Always guessing bounce: {base_acc.mean():.1%}")
    print(f"{'model':21}{'accuracy (95% range)':>26}{'log loss':>10}{'better than lightgbm by':>32}{'bounce v break':>16}{'trades':>8}{'gross':>8}{'after 1 tick (95% range)':>28}{'2 ticks':>9}")
    rows = []
    for name, probs in results.items():
        p = np.vstack(probs)
        acc, loss = md.row_scores(p, y)
        trades = trades_from(probs, folds, traded)
        net = trades.gross - bt.cost(1)
        a, b, d = md.interval(acc, days), md.interval(net, session_date(pd.DatetimeIndex(trades.time_utc))), md.interval(light - loss, days)
        auc = roc_auc_score(y[two] == "bounce", (p[:, 0] / (p[:, 0] + p[:, 1]))[two])
        print(f"{name:21}{acc.mean():10.1%} ({a[0]:.1%} to {a[1]:.1%}){loss.mean():10.4f}{(light - loss).mean():+13.4f} ({d[0]:+.4f} to {d[1]:+.4f}){auc:16.3f}"
              f"{len(trades):8,}{trades.gross.mean():+8.2f}{net.mean():+10.2f} ({b[0]:+.2f} to {b[1]:+.2f}){(trades.gross - bt.cost(2)).mean():+9.2f}")
        rows.append(dict(model=name, accuracy=acc.mean(), acc_lo=a[0], acc_hi=a[1], log_loss=loss.mean(), trades=len(trades), gross=trades.gross.mean(), net=net.mean(), net_lo=b[0], net_hi=b[1]))
    pd.DataFrame(rows).to_csv("docs/results/models.csv", index=False)

    picks = pd.DataFrame({n: np.vstack(p).argmax(axis=1) for n, p in results.items() if n != "average of all"})
    same = (picks.nunique(axis=1) == 1).to_numpy()
    print(f"\nAll {picks.shape[1]} models agree on {same.mean():.0%} of touches. When they agree they are right {(np.array(md.LABELS)[picks.iloc[:, 0]] == y)[same].mean():.1%} of the time.")


if __name__ == "__main__":
    main()
