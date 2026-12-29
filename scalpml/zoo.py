"""More models, all with .fit(x, y) and .predict_proba(x). Settings were chosen once, before any results, and not tuned."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scalpml import model as md

CANDLES = 24  # for the GRU: 2 hours


class SeedAverage:
    """Neural networks depend on their random start, so train a few and average them."""
    def __init__(self, make, seeds):
        self.make, self.seeds = make, seeds

    def fit(self, x, y):
        self.models = [self.make(seed).fit(x, y) for seed in range(self.seeds)]
        return self

    def predict_proba(self, x):
        return np.mean([m.predict_proba(x) for m in self.models], axis=0)


class GRU:
    """Reads the candles in order, oldest first, then combines what it remembers with the main features.
    Rows must be in time order: the newest 15% of the training rows decide when to stop learning."""
    def __init__(self, seed=0, epochs=15, hidden=32):
        self.seed, self.epochs, self.hidden = seed, epochs, hidden

    def _split(self, x):
        flat = np.clip((x.to_numpy("float32") - self.mean) / self.sd, -5, 5)  # scaled with training data only
        is_candle = x.columns.str.fullmatch(r"[ohlcv]_\d+")
        return (self.torch.from_numpy(flat[:, is_candle].reshape(len(x), -1, 5)), self.torch.from_numpy(flat[:, ~is_candle]))

    def fit(self, x, y):
        import torch  # only this model needs it
        self.torch = torch
        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        values = x.to_numpy("float32")
        self.mean, self.sd = values.mean(axis=0), values.std(axis=0) + 1e-6
        self.classes_, target = np.unique(y, return_inverse=True)
        candles, facts = self._split(x)
        target = torch.from_numpy(target)
        nn = torch.nn
        self.gru = nn.GRU(5, self.hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * self.hidden + facts.shape[1], 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, len(self.classes_)))
        optimizer = torch.optim.AdamW([*self.gru.parameters(), *self.head.parameters()], lr=5e-3, weight_decay=1e-2)
        learn, best = int(len(target) * 0.85), (float("inf"), None)
        parts = nn.ModuleList([self.gru, self.head])
        for _ in range(self.epochs):
            parts.train()
            for batch in torch.randperm(learn).split(256):
                optimizer.zero_grad()
                nn.functional.cross_entropy(self._forward(candles[batch], facts[batch]), target[batch]).backward()
                optimizer.step()
            parts.eval()  # turns dropout off
            with torch.no_grad():
                loss = nn.functional.cross_entropy(self._forward(candles[learn:], facts[learn:]), target[learn:]).item()
            if loss < best[0]:
                best = (loss, {k: v.clone() for k, v in parts.state_dict().items()})
        parts.load_state_dict(best[1])
        return self

    def _forward(self, candles, facts):
        steps = self.gru(candles)[0]  # what it remembers after each candle
        return self.head(self.torch.cat([steps[:, -1], steps.mean(dim=1), facts], dim=1))

    def predict_proba(self, x):
        with self.torch.no_grad():
            return self._forward(*self._split(x)).double().softmax(dim=1).numpy()


def forest(kind):
    return kind(n_estimators=400, min_samples_leaf=40, max_features="sqrt", n_jobs=3, random_state=0)


# name: (how to make it, how many candles it sees on top of the main features)
MODELS = {
    "logistic regression": (md.logistic, 0),
    "lightgbm": (md.lightgbm, 0),
    "random forest": (lambda: forest(RandomForestClassifier), 0),
    "extra trees": (lambda: forest(ExtraTreesClassifier), 0),
    "nearest neighbors": (lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(200, n_jobs=3)), 0),
    "neural network": (lambda: SeedAverage(lambda seed: make_pipeline(StandardScaler(), MLPClassifier(
        (32,), alpha=1.0, max_iter=30, random_state=seed)), 5), 0),
    "GRU on 24 candles": (lambda: SeedAverage(GRU, 3), CANDLES),
}
