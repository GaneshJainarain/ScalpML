"""Does order flow help?  Run: python -m scripts.test_order_flow   (needs scripts.download_trades first)
The same model with and without order flow, on the same touches, for three questions:
which line is hit first (the original labels), and did the level hold after 60 minutes and after 2 hours."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from scripts.compare_labels import RULES, prepare

QUESTIONS = {"which line first": "current: 1.5 ATR, 60 min", "did it hold, 60 min": "where is it after 60 min", "did it hold, 2 hours": "where is it after 2 hours"}
MODELS = ("logistic", "lightgbm")


def with_flow(dev):
    """Touches that have order flow, with the of_ columns added."""
    from scalpml.bars import load_1m, remove_roll_jumps
    from scalpml.indicators import add_indicators
    from scalpml.orderflow import add_flow, read_folder
    trades = read_folder()
    dev = dev[dev.time_utc >= pd.Timestamp(trades["time"][0], tz="UTC")].reset_index(drop=True)
    bars = add_indicators(remove_roll_jumps(load_1m()))
    k = bars.index.get_indexer((dev.time_utc - pd.Timedelta(minutes=1)).dt.floor("5min")) - 1  # last finished candle
    dev["volume_per_minute"] = bars.vol_avg.to_numpy()[k] / 5
    return add_flow(dev, trades).drop(columns="volume_per_minute")


def ask(question):
    dev, _ = prepare(RULES[QUESTIONS[question]])
    from sklearn.metrics import roc_auc_score
    from scalpml import backtest as bt, model as md
    from scalpml.bars import session_date
    dev = with_flow(dev)
    flow = [x for x in dev if x.startswith("of_")]
    names, folds = sorted(dev.y_label.unique()), list(md.walk_forward(dev))
    test = pd.concat([t for _, t in folds])
    y, days = np.array([names.index(v) for v in test.y_label]), session_date(pd.DatetimeIndex(test.time_utc))
    guess = np.concatenate([np.full(len(te), names.index(tr.y_label.mode()[0])) for tr, te in folds]) == y
    a, b = names.index("bounce"), names.index("break")
    two, rows, losses = np.isin(y, [a, b]), [], {}
    for kind in MODELS:
        for name in ("without", "with", "flow only"):
            def x(d):
                base = md.make_features(d.drop(columns=flow))
                return {"without": base, "with": pd.concat([base, d[flow]], axis=1), "flow only": d[flow]}[name]
            probs = [getattr(md, kind)().fit(x(tr), tr.y_label).predict_proba(x(te)) for tr, te in folds]
            p = np.vstack(probs)
            loss = -np.log(np.clip(p[np.arange(len(p)), y], 1e-9, 1))
            losses[name] = loss
            better = losses["without"] - loss
            lo, hi = md.interval(better, days)
            trades = pd.concat([bt.choose_trades(te, bt.expected_dollars(tr, te, q, names)) for (tr, te), q in zip(folds, probs)])
            net = trades.gross - bt.cost(1)
            n_lo, n_hi = md.interval(net, session_date(pd.DatetimeIndex(trades.time_utc)))
            rows.append(dict(question=question, model=kind, inputs=name, touches=len(test), guess=guess.mean(), accuracy=(p.argmax(axis=1) == y).mean(),
                             better=better.mean(), better_lo=lo, better_hi=hi, auc=roc_auc_score(y[two] == a, (p[:, a] / (p[:, a] + p[:, b]))[two]),
                             trades=len(trades), gross=trades.gross.mean(), net=net.mean(), net_lo=n_lo, net_hi=n_hi))
    # Each measure on its own: how often the level bounced / held, from its lowest to its highest fifth
    held = (dev.y_label == "bounce").to_numpy(float) * 100
    fifths = {f: [held[g].mean() for _, g in dev.groupby(pd.qcut(dev[f].rank(method="first"), 5, labels=False)).indices.items()] for f in flow}
    return rows, fifths, held.mean(), len(dev)


def main():
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        answers = dict(zip(QUESTIONS, pool.map(ask, QUESTIONS)))
    table = pd.DataFrame([r for rows, *_ in answers.values() for r in rows])
    print("Better = lower log loss than the same model without order flow (above 0 = order flow helps)")
    print(f"{'question':22}{'model':10}{'order flow':11}{'touches':>8}{'guess':>7}{'model':>7}{'better by (95% range)':>30}{'AUC':>7}{'trades':>8}{'gross':>8}{'after 1 tick (95% range)':>28}")
    for r in table.itertuples():
        print(f"{r.question:22}{r.model:10}{r.inputs:11}{r.touches:8,}{r.guess:7.1%}{r.accuracy:7.1%}{r.better:+12.4f} ({r.better_lo:+.4f} to {r.better_hi:+.4f}){r.auc:7.3f}{r.trades:8,}{r.gross:+8.2f}{r.net:+10.2f} ({r.net_lo:+.2f} to {r.net_hi:+.2f})")
    for question, (_, fifths, average, n) in answers.items():
        print(f"\n{question}: % that bounced / held, from the lowest to the highest fifth of each measure (average {average:.1f}%, n={n:,})")
        for f, v in fifths.items():
            print(f"  {f:16}", "  ".join(f"{x:5.1f}" for x in v))
    pd.concat({q: pd.DataFrame(a[1]).T for q, a in answers.items()}, names=["question", "measure"]).to_csv("docs/results/order_flow_fifths.csv")
    table.to_csv("docs/results/order_flow.csv", index=False)


if __name__ == "__main__":
    main()
