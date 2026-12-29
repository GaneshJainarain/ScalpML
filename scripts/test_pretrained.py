"""The last neural network test: study all candles first, then touches.  Run: python -m scripts.test_pretrained   (needs: pip install torch)
Takes about 8 minutes. Add --forecasts for part 1 only, about 2 minutes."""
import copy
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from scalpml import backtest as bt, config as c, model as md, pretrain as pt
from scalpml.bars import remove_roll_jumps, session_date
from scalpml.experiment import load
from scalpml.indicators import add_indicators

KEY = ["time_utc", "level_id", "touch_no"]
QUESTIONS = {"which line first": "y_label", "did it hold, 60 min": "y_held"}
_shared = {}


def hold_labels(_):
    """Labels and trades for 'did it hold', made in their own process because they change the config."""
    from scripts.compare_labels import RULES, prepare
    dev, _ = prepare(RULES["where is it after 60 min"])
    return dev


def setup(held):
    """Runs once in each worker."""
    raw, dev, candles, folds = load()
    dev = dev.merge(held[KEY + ["y_label"]].rename(columns={"y_label": "y_held"}), on=KEY, how="left", validate="one_to_one").set_index(dev.index)
    x = candles[dev.index].copy()
    x[..., :4] -= x[:, -1:, 3:4]  # prices from the latest one, as in pre-training; the features know where the level is
    bars = add_indicators(remove_roll_jumps(raw[raw.index < dev.time_utc.iloc[-1]]))
    _shared.update(dev=dev, x=pd.Series(range(len(dev)), dev.index), candles=pt.tidy(x), facts=md.make_features(dev).to_numpy("float32"),
                   folds=[(a.index, b.index, b.time_utc.iloc[0], b.time_utc.iloc[-1]) for a, b in folds], table=pt.candle_table(bars))


def job(args):
    """One walk-forward round with one random start."""
    import torch
    fold, seed, touches = args
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    s = _shared
    train, test, begins, ends = s["folds"][fold]
    a, b = s["x"][train].to_numpy(), s["x"][test].to_numpy()
    mean, sd = s["facts"][a].mean(axis=0), s["facts"][a].std(axis=0) + 1e-6
    facts = np.clip((s["facts"] - mean) / sd, -5, 5)
    begins, ends = begins.tz_localize(None), ends.tz_localize(None)

    fresh = pt.make_net(torch, facts.shape[1], 4)
    studied = copy.deepcopy(fresh)
    pt.pretrain(torch, studied, s["table"], begins)
    unseen = np.flatnonzero((s["table"]["start"] >= np.datetime64(begins)) & (s["table"]["end"] < np.datetime64(ends)))
    out = {"rows": unseen, "ahead": pt.look_ahead(torch, studied, s["table"], unseen)}
    for question, column in QUESTIONS.items() if touches else ():
        names, y = np.unique(s["dev"][column], return_inverse=True)
        for kind, start in (("pre-trained", studied), ("not pre-trained", fresh)):
            net = copy.deepcopy(start)
            net.head[-1] = torch.nn.Linear(32, len(names))
            pt.tune(torch, net, s["candles"][a], facts[a], y[a], kind == "pre-trained")
            out[question, kind] = pt.predict(torch, net, s["candles"][b], facts[b])
    return (fold, seed), out


def forecast_groups(ahead, side, size):
    """Ten equal groups by forecast, lowest to highest: what was forecast and what happened."""
    moved, tenth = side != 0, lambda v: pd.qcut(pd.Series(v).rank(method="first"), 10, labels=False).to_numpy()
    lean, move, real = ahead[moved, 0], ahead[:, 1] + ahead[:, 2], size[:, 0] + size[:, 1]
    return pd.DataFrame({"went_up": pd.Series(side[moved] == 1).groupby(tenth(lean)).mean() * 100, "n_direction": pd.Series(lean).groupby(tenth(lean)).size(),
                         "forecast_move": pd.Series(move).groupby(tenth(move)).mean(), "real_move": pd.Series(real).groupby(tenth(move)).mean()})


def main():
    touches = "--forecasts" not in sys.argv
    from sklearn.metrics import roc_auc_score
    began, spawn = time.time(), get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=spawn) as pool:
        held = pool.submit(hold_labels, 0).result()
    _, dev, _, folds = load()
    with ProcessPoolExecutor(6, mp_context=spawn, initializer=setup, initargs=(held,)) as pool:
        done = dict(pool.map(job, [(f, seed, touches) for f in reversed(range(len(folds))) for seed in range(pt.SEEDS)]))
    average = lambda f, key: np.mean([done[f, seed][key] for seed in range(pt.SEEDS)], axis=0)

    setup(held)  # the same table here, for scoring
    table, dev = _shared["table"], _shared["dev"]
    rows, ahead = np.concatenate([done[f, 0]["rows"] for f in range(len(folds))]), np.vstack([average(f, "ahead") for f in range(len(folds))])
    side, size, days = table["side"][rows], table["size"][rows], session_date(pd.DatetimeIndex(table["start"][rows], tz="UTC"))
    moved = side != 0
    right = (np.sign(ahead[moved, 0]) == side[moved]).astype(float)
    lo, hi = md.interval(right, days[moved])
    print(f"1. ALL CANDLES: forecasts for {len(rows):,} five-minute candles the network had not seen")
    always_up = (side[moved] == 1).mean()
    bet = c.MOVE_ATR * np.median(table["atr"][table["rows"][rows]]) * c.POINT_VALUE
    print(f"  always guessing up: right {always_up:.1%}. Needed to cover costs with an equal target and stop: {0.5 + bt.cost(1) / (2 * bet):.1%}")
    print(f"  direction (which way 1.5 ATR comes first): right {right.mean():.1%} ({lo:.1%} to {hi:.1%}), AUC {roc_auc_score(side[moved] == 1, ahead[moved, 0]):.3f}")
    sure = np.abs(ahead[:, 0]) >= np.quantile(np.abs(ahead[:, 0]), .9)
    pick = right[sure[moved]]
    lo, hi = md.interval(pick, days[moved & sure])
    print(f"  direction, its surest 10%: right {pick.mean():.1%} ({lo:.1%} to {hi:.1%})")
    print(f"  how much price will move (range of the next hour, in ATR): correlation {np.corrcoef(ahead[:, 1] + ahead[:, 2], size[:, 0] + size[:, 1])[0, 1]:.2f}")

    forecast_groups(ahead, side, size).to_csv("docs/results/forecast_groups.csv", index=False)
    if not touches:
        return

    traded = {"which line first": bt.add_trades(dev, load()[0])}
    h = held.merge(dev.reset_index()[KEY + ["index"]], on=KEY, validate="one_to_one").set_index("index")
    traded["did it hold, 60 min"] = h
    test = pd.concat([b for _, b in folds])
    tdays, results = session_date(pd.DatetimeIndex(test.time_utc)), []
    print(f"\n2. TOUCHES: {len(test):,} unseen touches. Better = lower log loss than LightGBM (above 0 = better)")
    print(f"{'question':22}{'model':17}{'guess':>7}{'accuracy (95% range)':>26}{'better than LightGBM by':>32}{'trades':>8}{'gross':>8}{'after 1 tick (95% range)':>28}")
    for question, column in QUESTIONS.items():
        names, y = np.unique(dev[column], return_inverse=True)
        y, d, features = pd.Series(y, dev.index), traded[question], md.make_features(dev)
        truth = y[test.index].to_numpy()
        guess = np.concatenate([np.full(len(b), y[a.index].mode()[0]) for a, b in folds]) == truth
        probs = {"LightGBM": [md.lightgbm().fit(features.loc[a.index], y[a.index]).predict_proba(features.loc[b.index]) for a, b in folds]}
        for kind in ("not pre-trained", "pre-trained"):
            probs[kind] = [average(f, (question, kind)) for f in range(len(folds))]
        for kind, parts in probs.items():
            p = np.vstack(parts)
            hit, loss = (p.argmax(axis=1) == truth).astype(float), -np.log(np.clip(p[np.arange(len(p)), truth], 1e-9, 1))
            if kind == "LightGBM":
                light = loss
            trades = pd.concat([bt.choose_trades(d.loc[b.index], bt.expected_dollars(d.loc[a.index], d.loc[b.index], q, list(names))) for (a, b), q in zip(folds, parts)])
            net = trades.gross - bt.cost(1)
            i, j, k = md.interval(hit, tdays), md.interval(light - loss, tdays), md.interval(net, session_date(pd.DatetimeIndex(trades.time_utc)))
            print(f"{question:22}{kind:17}{guess.mean():7.1%}{hit.mean():10.1%} ({i[0]:.1%} to {i[1]:.1%}){(light - loss).mean():+13.4f} ({j[0]:+.4f} to {j[1]:+.4f}){len(trades):8,}{trades.gross.mean():+8.2f}{net.mean():+10.2f} ({k[0]:+.2f} to {k[1]:+.2f})")
            results.append(dict(question=question, model=kind, guess=guess.mean(), accuracy=hit.mean(), acc_lo=i[0], acc_hi=i[1], better=(light - loss).mean(), trades=len(trades), gross=trades.gross.mean(), net=net.mean(), net_lo=k[0], net_hi=k[1]))
    pd.DataFrame(results).to_csv("docs/results/pretrained.csv", index=False)
    print(f"took {(time.time() - began) / 60:.1f} minutes", file=sys.stderr)


if __name__ == "__main__":
    main()
