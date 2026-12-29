"""Time splits, the two models, and how good their probabilities are."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scalpml import config as c

LABELS = ["bounce", "break", "fakeout", "nothing"]  # alphabetical, the order sklearn uses
NOT_FEATURES = ["time_ny", "time_utc", "level_id", "touch_no", "side", "level", "zone_top", "zone_bot", "price"]


def load_touches(path="data/touches.csv"):
    df = pd.read_csv(path)
    for col in ["time_utc", "y_time_utc"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df.sort_values("time_utc", kind="stable").reset_index(drop=True)


OPTIONAL = ("hist_", "x_trend_", "x_volume_", "x_price_")  # feature groups left out unless asked for


def make_features(df, keep=()):
    skip = ("y_",) + tuple(g for g in OPTIONAL if g not in keep)
    x = df.drop(columns=[col for col in df if col in NOT_FEATURES or col.startswith(skip)])
    text = x.columns[[not pd.api.types.is_numeric_dtype(t) for t in x.dtypes]]
    assert not len(text), f"not a feature: {list(text)}. Name answers y_..."
    x["is_support"] = (df.side == "support").astype(int)
    for code, name in [(1, "up"), (-1, "down"), (2, "range"), (3, "dead")]:  # market type is a name, not a size
        x[f"mkt_{name}"] = (df.mkt == code).astype(int)
    return x.drop(columns="mkt")


def purge(train, test_start):
    """Drop training rows whose outcome was not yet known when the test period starts."""
    return train[train.y_time_utc < test_start]


def split_holdout(df):
    start = df.time_utc.iloc[int(len(df) * (1 - c.HOLDOUT))]
    return purge(df[df.time_utc < start], start), df[df.time_utc >= start]


def walk_forward(dev):
    """Yield (train, test): always train on the past, test on the next block."""
    edges = np.linspace(len(dev) * c.FIRST_TRAIN, len(dev), c.FOLDS + 1).astype(int)
    times = [dev.time_utc.iloc[e] for e in edges[:-1]] + [dev.time_utc.iloc[-1] + pd.Timedelta(minutes=1)]
    for start, end in zip(times[:-1], times[1:]):
        yield purge(dev[dev.time_utc < start], start), dev[(dev.time_utc >= start) & (dev.time_utc < end)]


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))


def lightgbm():  # small, slow-learning trees: cautious on noisy data. Not tuned.
    from lightgbm import LGBMClassifier  # loaded only here: on a Mac it crashes PyTorch in the same process
    return LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                          random_state=0, n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1)


def predict_all(train, test):
    """Probabilities for each label from every model, plus two simple yardsticks."""
    x, xt, y = make_features(train), make_features(test), train.y_label
    base = np.tile([(y == name).mean() for name in LABELS], (len(test), 1))
    where = ["depth_in_zone"]  # how close price already is to either target
    return {
        "always most common": base,
        "price position only": logistic().fit(x[where], y).predict_proba(xt[where]),
        "logistic": logistic().fit(x, y).predict_proba(xt),
        "lightgbm": lightgbm().fit(x, y).predict_proba(xt),
    }


def row_scores(p, y):
    """Per-row accuracy (1/0) and log loss (lower = better probabilities)."""
    answer = pd.Index(LABELS).get_indexer(y)
    chance = p[np.arange(len(p)), answer]
    return (p.argmax(axis=1) == answer).astype(float), -np.log(np.clip(chance, 1e-9, 1))


def calibration(p, y, bins=5):
    """For each label: when the model says X%, how often does it happen?"""
    rows = []
    for n, name in enumerate(LABELS):
        group = pd.qcut(p[:, n], bins, labels=False, duplicates="drop")
        t = pd.DataFrame({"said": p[:, n], "happened": (np.asarray(y) == name).astype(float)}).groupby(group)
        rows.append(t.mean().assign(label=name, n=t.size()))
    return pd.concat(rows).reset_index(drop=True)


def interval(values, days, reps=2000, seed=0):
    """95% range for the average, resampling whole days because touches on one day are related."""
    g = pd.DataFrame({"v": np.asarray(values, float), "d": np.asarray(days)}).groupby("d").v.agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(g), (reps, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])
