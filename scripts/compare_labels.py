"""Are the labels too rigid?  Run: python -m scripts.compare_labels
1. What happens after each label is given. 2. The same model on eight definitions of the outcome.
Every definition uses the same touches (older 80% only), minus those it cannot judge."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from scalpml import config as c

# name: (move in ATR, minutes, close-through buffer in ATR, fakeout must return fully, judge by where price ends up)
RULES = {
    "current: 1.5 ATR, 60 min": (1.5, 60, 0, False, False),
    "smaller: 1 ATR, 60 min": (1.0, 60, 0, False, False),
    "bigger: 2.5 ATR, 2 hours": (2.5, 120, 0, False, False),
    "much bigger: 4 ATR, 4 hours": (4.0, 240, 0, False, False),
    "break needs 0.25 ATR more": (1.5, 60, 0.25, False, False),
    "fakeout returns fully": (1.5, 60, 0, True, False),
    "where is it after 60 min": (1.5, 60, 0, False, True),
    "where is it after 2 hours": (1.5, 120, 0, False, True),
}


def prepare(rule):
    """Touches relabelled by one rule. Changes the config, so it must run in its own process."""
    c.MOVE_ATR, c.MAX_MINUTES, c.BREAK_BUFFER, c.FULL_RETURN, ends = rule
    from scalpml import backtest as bt, model as md
    from scalpml.bars import load_1m
    from scalpml.labels import label_touch
    from scalpml.touches import outcome_fits

    raw = load_1m()
    dev, sealed = md.split_holdout(md.load_touches())
    raw, sealed_from = raw[raw.index < sealed.time_utc.iloc[0]], sealed.time_utc.iloc[0]
    del sealed
    m, window = bt.price_arrays(raw), pd.Timedelta(minutes=c.MAX_MINUTES)
    dev["i"] = np.searchsorted(m["time"], dev.time_utc.dt.tz_localize(None).to_numpy() - np.timedelta64(1, "m"))
    undecided = dev.depth_in_zone.between(-c.MOVE_ATR, c.MOVE_ATR + 2 * c.ZONE_ATR, inclusive="neither")
    dev = dev[undecided & outcome_fits(raw)[dev.i] & (dev.time_utc + window < sealed_from)].reset_index(drop=True)

    labels, rows = [], []
    for t in dev.itertuples():
        side = 1 if t.side == "support" else -1
        last = np.searchsorted(m["time"], m["time"][t.i] + np.timedelta64(c.MAX_MINUTES + 1, "m")) - 1
        near, far = (t.zone_top, t.zone_bot) if side == 1 else (t.zone_bot, t.zone_top)
        plans = bt.trade_plan(t)
        if ends:  # no target: hold to the end of the window, with a stop 1.5 ATR past the level
            close = m["close"][last]
            labels.append("bounce" if side * (close - near) > 0 else "break" if side * (close - far) < 0 else "nothing")
            nowhere = 99 * t.atr
            plans = {"fade": (side, near + side * nowhere, plans["fade"][2], None), "follow": (-side, far - side * nowhere, plans["fade"][1], None)}
        else:
            labels.append(label_touch(m, t.i, side, t.zone_top, t.zone_bot, t.atr)[0])
        row = {}
        for name, plan in plans.items():
            points, j = bt.simulate(m, t.i, *plan, minutes=c.MAX_MINUTES)
            row |= {f"y_{name}": points, f"y_{name}_exit": m["time"][j] + np.timedelta64(1, "m")}
        rows.append(row)
    dev = pd.concat([dev.drop(columns="i").assign(y_i=dev.i), pd.DataFrame(rows)], axis=1)
    dev["y_label"] = labels
    dev["y_time_utc"] = dev.time_utc + window  # nothing about a touch is used for training before its window ends
    return dev, m


def test_rule(name):
    from sklearn.metrics import roc_auc_score
    dev, _ = prepare(RULES[name])
    from scalpml import backtest as bt, model as md
    from scalpml.bars import session_date

    names = sorted(dev.y_label.unique())
    probs, near_only, guesses, trades, fades = [], [], [], [], []
    folds = list(md.walk_forward(dev))
    for train, test in folds:
        p = md.lightgbm().fit(md.make_features(train), train.y_label).predict_proba(md.make_features(test))
        probs.append(p)
        near_only.append(md.logistic().fit(train[["depth_in_zone"]], train.y_label).predict_proba(test[["depth_in_zone"]]))
        guesses.append(np.full(len(test), names.index(train.y_label.mode()[0])))
        trades.append(bt.choose_trades(test, bt.expected_dollars(train, test, p, names)))
        fades.append(bt.choose_trades(test, pd.DataFrame({"fade": 1.0}, index=test.index), "fade"))
    test, p, near_only = pd.concat([t for _, t in folds]), np.vstack(probs), np.vstack(near_only)
    y = np.array([names.index(v) for v in test.y_label])
    days = session_date(pd.DatetimeIndex(test.time_utc))
    gain = (p.argmax(axis=1) == y).astype(float) - (np.concatenate(guesses) == y)
    a, b = names.index("bounce"), names.index("break")
    two = np.isin(y, [a, b])
    auc = [roc_auc_score(y[two] == a, (q[:, a] / (q[:, a] + q[:, b]))[two]) for q in (p, near_only)]
    trades, fades = pd.concat(trades), pd.concat(fades)
    net = trades.gross - bt.cost(1)
    lo, hi = md.interval(net, session_date(pd.DatetimeIndex(trades.time_utc)))
    g = md.interval(gain, days)
    share = test.y_label.value_counts(normalize=True).mul(100).round().astype(int).to_dict()
    return dict(rule=name, touches=len(test), bounce=share.get("bounce", 0), brk=share.get("break", 0), fakeout=share.get("fakeout", 0), nothing=share.get("nothing", 0),
                guess=(np.concatenate(guesses) == y).mean(), model=(p.argmax(axis=1) == y).mean(), gain=gain.mean(), gain_lo=g[0], gain_hi=g[1], auc=auc[0], auc_near=auc[1],
                trades=len(trades), gross=trades.gross.mean(), net=net.mean(), net_lo=lo, net_hi=hi, fade_net=(fades.gross - bt.cost(1)).mean())


def after_the_label(_):
    """Follow every touch for 2 hours, past the moment its current label was given."""
    dev, m = prepare((1.5, 120, 0, False, False))
    c.MAX_MINUTES = 60  # judge with the current rule, on touches that can be followed for 2 hours
    from scalpml.labels import label_touch
    rows = []
    for t in dev.itertuples():
        i, side = t.y_i, 1 if t.side == "support" else -1
        near, far = (t.zone_top, t.zone_bot) if side == 1 else (t.zone_bot, t.zone_top)
        label, j = label_touch(m, i, side, t.zone_top, t.zone_bot, t.atr)
        last = np.searchsorted(m["time"], m["time"][i] + np.timedelta64(121, "m")) - 1
        closes = (side * m["close"][j + 1:last + 1])[m["bar_end"][j + 1:last + 1]]
        best = (side * (m["high"] if side == 1 else m["low"])[i + 1:j + 1]).max(initial=-np.inf)
        end = side * m["close"][last]
        rows.append((label, (closes < side * far).any(), (closes > side * near).any(), (best - side * near) / t.atr >= 1,
                     "original side" if end > side * near else "broken side" if end < side * far else "inside"))
    return pd.DataFrame(rows, columns=["label", "later_through", "later_back", "moved_1atr_first", "end"])


def main():
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        after = pool.submit(after_the_label, 0)
        table = pd.DataFrame(pool.map(test_rule, RULES))
        after = after.result()
    pct = lambda s: f"{s.mean():.0%}"
    print(f"1. AFTER THE LABEL, followed for 2 hours from the touch ({len(after):,} touches)")
    b, k, f = (after[after.label == x] for x in ("bounce", "break", "fakeout"))
    print(f"  bounce:  {pct(b.later_through)} later closed through the level anyway")
    print(f"  break:   {pct(k.later_back)} later closed back on the original side")
    print(f"  fakeout: {pct(f.later_through)} later closed through again")
    print(f"  not labelled bounce, but first moved 1+ ATR away: {pct(after[after.label != 'bounce'].moved_1atr_first)}")
    print("  where price was after 2 hours:")
    print((pd.crosstab(after.label, after.end, normalize="index") * 100).round(0).astype(int).to_string())

    print("\n2. EIGHT DEFINITIONS, LightGBM, walk-forward. Accuracy is only comparable with the guess on the same line.")
    print(f"{'definition':29}{'touches':>8}{'bounce/break/fake/none':>24}{'guess':>7}{'model':>7}{'gain (95% range)':>24}{'AUC':>7}{'dist. only':>11}{'trades':>8}{'gross':>7}{'after 1 tick (95% range)':>27}{'every fade':>11}")
    for r in table.itertuples():
        print(f"{r.rule:29}{r.touches:8,}{f'{r.bounce}/{r.brk}/{r.fakeout}/{r.nothing}':>24}{r.guess:7.1%}{r.model:7.1%}{r.gain:+9.1%} ({r.gain_lo:+.1%} to {r.gain_hi:+.1%}){r.auc:7.3f}{r.auc_near:11.3f}"
              f"{r.trades:8,}{r.gross:+7.2f}{r.net:+9.2f} ({r.net_lo:+.2f} to {r.net_hi:+.2f}){r.fade_net:+11.2f}")
    (pd.crosstab(after.label, after.end, normalize="index") * 100).to_csv("docs/results/after_labels.csv")
    table.to_csv("docs/results/labels.csv", index=False)


if __name__ == "__main__":
    main()
