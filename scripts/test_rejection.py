"""Does waiting for the rejection candle make money?  Run: python -m scripts.test_rejection"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from scalpml import backtest as bt, config as c, model as md, rejection as rj
from scalpml.bars import load_1m, session_date


def line(name, s):
    if len(s) < 30:
        print(f"{name:34}{len(s):6}   too few trades")
        return
    gross = s.y_points * c.POINT_VALUE
    net = gross - bt.cost(1)
    lo, hi = md.interval(net, session_date(pd.DatetimeIndex(s.time_utc)))
    curve = np.r_[0, net.cumsum()]
    print(f"{name:34}{len(s):6,}{(net > 0).mean():6.0%}{gross.mean():+9.2f}{net.mean():+9.2f} ({lo:+.2f} to {hi:+.2f}){(gross - bt.cost(2)).mean():+9.2f}"
          f"{net.sum():+9,.0f}{(curve - np.maximum.accumulate(curve)).min():9,.0f}")


def main():
    raw = load_1m()
    dev, holdout = md.split_holdout(md.load_touches())
    sealed_from = holdout.time_utc.iloc[0]
    del holdout
    raw = raw[raw.index < sealed_from]  # the sealed period is not even loaded into the test
    s = rj.find_signals(dev, raw)
    s = s[s.y_time_utc < sealed_from]
    folds = list(md.walk_forward(s))
    test = pd.concat([t for _, t in folds])
    print(f"{len(s):,} signals. Tested on {len(test):,} from {test.time_utc.iloc[0]:%Y-%m-%d} to {test.time_utc.iloc[-1]:%Y-%m-%d}. "
          f"Median risk ${test.risk.median() * c.POINT_VALUE:.0f} per contract")

    cols, picks, chance = [x for x in s if x.startswith("f_")], {"logistic": [], "lightgbm": []}, {"logistic": [], "lightgbm": []}
    for train, part in folds:
        won, r = train.y_points > 0, train.y_points / train.risk
        for name in picks:
            model = md.logistic() if name == "logistic" else LGBMClassifier(**{**md.lightgbm().get_params(), "min_child_samples": 100})
            p = model.fit(train[cols], won).predict_proba(part[cols])[:, 1]
            value = (p * r[won].mean() + (1 - p) * r[~won].mean()) * part.risk * c.POINT_VALUE - bt.cost(1)
            picks[name].append(part[value > 0])
            chance[name].append(p)

    print(f"\n$ per trade, 1 contract\n{'':34}{'trades':>6}{'win':>6}{'gross':>9}{'after 1 tick (95% range)':>27}{'2 ticks':>9}{'total':>9}{'max drop':>9}")
    allowed = test[rj.market_allows(test)]
    every = rj.one_at_a_time(test)
    line("every rejection candle", every)
    line("  market type allows it", rj.one_at_a_time(allowed))
    for name in picks:
        line(f"  {name} picks", rj.one_at_a_time(pd.concat(picks[name])))
    for year, part in every.groupby(every.time_utc.dt.year):
        line(f"  every, {year}", part)
    r = rj.random_days(every, raw)
    print(f"\nsame trades on random days: gross {r.mean():+.2f} (n={len(r):,})")
    for name in chance:
        print(f"{name}: can it tell winners from losers? AUC {roc_auc_score(test.y_points > 0, np.concatenate(chance[name])):.3f} (0.5 = coin flip)")


if __name__ == "__main__":
    main()
