"""Train and test the models.  Run: python -m scripts.train_model
Add --final ONLY ONCE, when everything is decided: it opens the sealed newest 20%."""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scalpml import backtest as bt, config as c, model as md
from scalpml.bars import load_1m, session_date


def report(test, probs, evs, raw):
    y, days = test.y_label, session_date(pd.DatetimeIndex(test.time_utc))
    print(f"\nPREDICTIONS on {len(test):,} unseen touches")
    base_acc, base_loss = md.row_scores(probs["always most common"], y)
    print(f"{'model':21}{'accuracy':>9}{'gain vs guess (95% range)':>30}{'log loss':>10}{'improvement (95% range)':>30}")
    for name, p in probs.items():
        acc, loss = md.row_scores(p, y)
        a, b = md.interval(acc - base_acc, days), md.interval(base_loss - loss, days)
        print(f"{name:21}{acc.mean():9.1%}{(acc - base_acc).mean():+12.1%} ({a[0]:+.1%} to {a[1]:+.1%}){loss.mean():10.4f}"
              f"{(base_loss - loss).mean():+12.4f} ({b[0]:+.4f} to {b[1]:+.4f})")

    print("\nWHERE IS THE SKILL? AUC, 0.5 = coin flip")
    label, two = y.to_numpy(), y.isin(["bounce", "break"]).to_numpy()
    for name, p in list(probs.items())[1:]:
        print(f"  {name:21} bounce or break {roc_auc_score(label[two] == 'bounce', (p[:, 0] / (p[:, 0] + p[:, 1]))[two]):.3f}"
              f"   nothing or something {roc_auc_score(label == 'nothing', p[:, 3]):.3f}")

    for name in ["logistic", "lightgbm"]:
        t = md.calibration(probs[name], y)
        print(f"\nARE THE PROBABILITIES HONEST? {name}  (model said -> really happened, n about {t.n.median():.0f} each)")
        for label, g in t.groupby("label"):
            print(f"  {label:8}", "  ".join(f"{r.said:.0%}->{r.happened:.0%}" for r in g.itertuples()))
        print(f"  average miss {np.average((t.said - t.happened).abs(), weights=t.n):.1%}")

    print("\nPROFIT, $ per trade for 1 contract, one position at a time")
    print(f"{'strategy':28}{'trades':>7}{'win':>6}{'before costs':>14}{'1 tick (95% range)':>26}{'2 ticks':>9}{'total 1t':>10}{'max drop':>10}")
    everything = pd.DataFrame({"fade": 1.0, "follow": 1.0}, index=test.index)
    runs = {"fade every touch": bt.choose_trades(test, everything, "fade"), "follow every touch": bt.choose_trades(test, everything, "follow")}
    for name, ev in evs.items():
        runs[name] = bt.choose_trades(test, ev)
    for name, tr in list(runs.items()):
        runs[f"  {name}, 09:30-16:00"] = tr[tr.is_rth == 1]
    for name, tr in runs.items():
        if len(tr) < 2:
            print(f"{name:28}{len(tr):7}   too few trades")
            continue
        net = tr.gross - bt.cost(1)
        lo, hi = md.interval(net, session_date(pd.DatetimeIndex(tr.time_utc)))
        curve = np.r_[0, net.cumsum()]
        print(f"{name:28}{len(tr):7,}{(net > 0).mean():6.0%}{tr.gross.mean():+14.2f}{net.mean():+10.2f} ({lo:+.2f} to {hi:+.2f}){(tr.gross - bt.cost(2)).mean():+9.2f}"
              f"{net.sum():+10,.0f}{(curve - np.maximum.accumulate(curve)).min():10,.0f}")
    print("\nRANDOM ENTRIES with the same trades and time of day, before costs")
    for name in ["logistic", "lightgbm"]:
        if len(runs[name]) >= 2:
            print(f"  {name}: model {runs[name].gross.mean():+.2f}, random {bt.random_entries(runs[name], test, raw):+.2f}")
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    final = parser.parse_args().final
    raw = load_1m()
    dev, holdout = md.split_holdout(md.load_touches())
    print(f"Practice data {len(dev):,} touches to {dev.time_utc.iloc[-1]:%Y-%m-%d}. Sealed: {len(holdout):,} touches after that.")
    if final:
        splits = [(dev, holdout)]
    else:
        splits = list(md.walk_forward(dev))
        del holdout
    needed = pd.concat([s for pair in splits for s in pair])
    traded = bt.add_trades(needed[~needed.index.duplicated()].sort_index(), raw)

    tests, probs, evs, cheats = [], [], [], []
    for train, test in splits:
        train, test = traded.loc[train.index], traded.loc[test.index]
        p = md.predict_all(train, test)
        tests.append(test)
        probs.append(p)
        evs.append({name: bt.expected_dollars(train, test, q) for name, q in p.items() if name != "always most common"})
        answers = (test.y_label.to_numpy()[:, None] == np.array(md.LABELS)).astype(float)
        cheats.append(bt.choose_trades(test, bt.expected_dollars(train, test, answers)))
        gain = {n: (md.row_scores(p["always most common"], test.y_label)[1] - md.row_scores(p[n], test.y_label)[1]).mean() for n in p}
        print(f"  train {len(train):6,} -> test {test.time_utc.iloc[0]:%Y-%m-%d} to {test.time_utc.iloc[-1]:%Y-%m-%d} ({len(test):,})  log loss gain:",
              "  ".join(f"{n} {g:+.4f}" for n, g in gain.items() if n != "always most common"))
    test = pd.concat(tests)
    report(test, {n: np.vstack([p[n] for p in probs]) for n in probs[0]}, {n: pd.concat([e[n] for e in evs]) for n in evs[0]}, raw)

    cheat = pd.concat(cheats)
    print(f"\nCAN THIS BACKTEST FIND AN EDGE? Given the true answers: {(cheat.gross - bt.cost(1)).mean():+.2f} per trade after costs (n={len(cheat):,})")

    train = traded.loc[splits[-1][0].index]
    x = md.make_features(train)
    gain = md.lightgbm().fit(x, train.y_label).booster_.feature_importance("gain")
    top = pd.Series(gain / gain.sum(), x.columns).nlargest(8)
    print("\nLIGHTGBM LEANS ON:", ", ".join(f"{k} {v:.0%}" for k, v in top.items()))


if __name__ == "__main__":
    main()
