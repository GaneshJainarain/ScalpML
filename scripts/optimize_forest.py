"""Can the random forest be tuned into profit, honestly?  Run: python -m scripts.optimize_forest
In every walk-forward round the settings are chosen on the newest quarter of the TRAINING data, then used on the next, unseen block."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from scalpml import backtest as bt, model as md
from scalpml.bars import session_date
from scalpml.experiment import load

FORESTS = list(product([20, 40, 100, 200], ["sqrt", 0.5]))  # fewest touches per leaf, share of features tried at each split
EXTRA = [0, 5, 10, 15]                                      # take a trade only if it is expected to make this many dollars after costs
ORIGINAL, FEWEST = ((40, "sqrt"), 0), 80                    # today's settings; ignore choices with fewer trades than this
_shared = {}


def setup():
    raw, dev, _, folds = load()
    dev = bt.add_trades(dev, raw)
    pairs = []
    for train, test in folds:
        train, test = dev.loc[train.index], dev.loc[test.index]
        start = train.time_utc.iloc[int(len(train) * .75)]
        pairs.append(((md.purge(train[train.time_utc < start], start), train[train.time_utc >= start]), (train, test)))
    _shared.update(pairs=pairs)


def run(args):
    """One forest in one round: its trades on the choosing data and on the unseen data, for every level of pickiness."""
    fold, (leaf, share) = args
    out = {}
    for stage, (train, test) in zip(("choose", "unseen"), _shared["pairs"][fold]):
        forest = RandomForestClassifier(400, min_samples_leaf=leaf, max_features=share, n_jobs=3, random_state=0)
        p = forest.fit(md.make_features(train), train.y_label).predict_proba(md.make_features(test))
        ev = bt.expected_dollars(train, test, p)
        for extra in EXTRA:
            out[stage, extra] = bt.choose_trades(test, ev - extra)[["time_utc", "gross"]]
    return args, out


def line(name, parts):
    t = pd.concat(parts)
    net = t.gross - bt.cost(1)
    lo, hi = md.interval(net, session_date(pd.DatetimeIndex(t.time_utc)))
    print(f"{name:46}{len(t):7,}{t.gross.mean():+9.2f}{net.mean():+9.2f} ({lo:+.2f} to {hi:+.2f}){(t.gross - bt.cost(2)).mean():+9.2f}{net.sum():+10,.0f}")
    return net.mean()


def main():
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=setup) as pool:
        done = dict(pool.map(run, [(f, x) for f in reversed(range(6)) for x in FORESTS]))
    combos = list(product(FORESTS, EXTRA))
    get = lambda f, combo, stage: done[f, combo[0]][stage, combo[1]]
    mean = lambda t: (t.gross - bt.cost(1)).mean() if len(t) else np.nan

    print("CHOICES made from past data only")
    chosen = []
    for f in range(6):
        past = {c: mean(get(f, c, "choose")) for c in combos if len(get(f, c, "choose")) >= FEWEST}
        best = max(past, key=past.get)
        chosen.append((best, past[best]))
        later = get(f, best, "unseen")
        print(f"  round {f + 1}: leaf {best[0][0]}, features {best[0][1]}, extra ${best[1]}: past {past[best]:+.2f} per trade -> unseen {mean(later):+.2f} ({len(later)} trades)")

    print(f"\n{'UNSEEN RESULTS, $ per trade':46}{'trades':>7}{'gross':>9}{'after 1 tick (95% range)':>27}{'2 ticks':>9}{'total':>10}")
    line("original settings", [get(f, ORIGINAL, "unseen") for f in range(6)])
    line("optimized on past data", [get(f, c, "unseen") for f, (c, _) in enumerate(chosen)])
    good = [get(f, c, "unseen") for f, (c, v) in enumerate(chosen) if v > 0]
    if good:
        line(f"  only rounds where the past was profitable ({len(good)})", good)
    totals = {c: pd.concat([get(f, c, "unseen") for f in range(6)]) for c in combos}
    totals = {c: t for c, t in totals.items() if len(t) >= FEWEST * 3}
    best = max(totals, key=lambda c: mean(totals[c]))
    line(f"CHEATING: best in hindsight ({best[0][0]}, {best[0][1]}, ${best[1]})", [totals[best]])

    print(f"\n{sum(mean(t) > 0 for t in totals.values())} of {len(totals)} combinations were profitable over the whole unseen period")
    print("by pickiness (average of 8 forests):", {f"+${e}": f"{np.mean([mean(t) for c, t in totals.items() if c[1] == e]):+.2f}" for e in EXTRA if any(c[1] == e for c in totals)})
    pairs = [(mean(get(f, c, "choose")), mean(get(f, c, "unseen"))) for f in range(6) for c in combos if min(len(get(f, c, s)) for s in ("choose", "unseen")) >= 40]
    within = [np.corrcoef(*zip(*[(mean(get(f, c, "choose")), mean(get(f, c, "unseen"))) for c in combos if min(len(get(f, c, s)) for s in ("choose", "unseen")) >= 40]))[0, 1] for f in range(6)]
    print(f"does a good past predict a good future? correlation in each round: {' '.join(f'{x:+.2f}' for x in within)} (average {np.mean(within):+.2f}, {len(pairs)} pairs)")


if __name__ == "__main__":
    main()
