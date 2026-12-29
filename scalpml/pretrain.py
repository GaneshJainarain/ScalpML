"""A neural network that first studies every 5-minute candle, then learns about touches.

Pre-training: read 48 candles, predict the next hour (12 candles): which way 1.5 ATR is hit first,
how far price rises, how far it falls, and where it ends. No levels involved.
Prices are in ATRs from the latest close, and half the samples are turned upside down, so up and down are treated alike.
PyTorch is imported inside the functions: it must not share a process with LightGBM.
"""
import numpy as np

from scalpml import config as c
from scalpml.bars import session_date

LOOK, AHEAD, STEP = 48, 12, 3  # candles read, candles predicted, and use every 3rd candle (neighbours are near copies)
SEEDS = 3


def candle_table(bars):
    """Arrays for pre-training, plus the rows that can be used. `end` = when a row's answer is fully known."""
    p = bars[["open", "high", "low", "close"]].to_numpy()
    atr, volume = bars.atr.to_numpy(), (bars.volume / bars.vol_avg).to_numpy()
    day, start = session_date(bars.index), bars.index
    rows = np.arange(LOOK + 100, len(bars) - AHEAD)
    rows = rows[(day[rows] == day[rows + AHEAD]) & np.isfinite(volume[rows - LOOK])]  # the hour ahead stays in one session
    ahead = rows[:, None] + np.arange(1, AHEAD + 1)
    close, a = p[rows, 3], atr[rows]
    up, down = (p[ahead, 1] - close[:, None]) / a[:, None], (close[:, None] - p[ahead, 2]) / a[:, None]
    first = lambda hit: np.where(hit.any(axis=1), hit.argmax(axis=1), 99)
    hit_up, hit_down = first(up >= c.MOVE_ATR), first(down >= c.MOVE_ATR)
    final = (p[rows + AHEAD, 3] - close) / a
    side = np.where(hit_up == hit_down, np.sign(final) * (hit_up < 99), np.where(hit_up < hit_down, 1, -1)).astype(int)
    return dict(p=p.astype("float32"), v=volume.astype("float32"), atr=atr.astype("float32"), rows=rows, side=side,
                size=np.c_[up.max(axis=1), down.max(axis=1), final].clip(-8, 8).astype("float32"),
                end=(start[rows + AHEAD] + (start[1] - start[0])).tz_localize(None).to_numpy(), start=start[rows].tz_localize(None).to_numpy())


def usable(table, before):
    """Rows whose whole answer was known before `before`: the only ones pre-training may see."""
    return np.flatnonzero(table["end"] < np.datetime64(before))


def windows(table, pick):
    k = table["rows"][pick]
    idx = k[:, None] + np.arange(1 - LOOK, 1)
    x = (table["p"][idx] - table["p"][k, 3][:, None, None]) / table["atr"][k][:, None, None]
    return np.concatenate([x, table["v"][idx][..., None]], axis=2)


def tidy(x):
    """Same scale for candles from both stages: prices squashed to about -3..3, volume on a log scale."""
    out = np.empty_like(x)
    out[..., :4] = np.arcsinh(x[..., :4])
    out[..., 4] = np.log1p(np.clip(x[..., 4], 0, 50)) - 0.7
    return out


def make_net(torch, facts, classes, hidden=64):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(5, hidden, num_layers=2, batch_first=True, dropout=0.1)
            self.first, self.size = nn.Linear(2 * hidden, 3), nn.Linear(2 * hidden, 3)  # used in pre-training
            self.head = nn.Sequential(nn.Linear(2 * hidden + facts, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, classes))

        def read(self, x):
            steps = self.gru(x)[0]
            return torch.cat([steps[:, -1], steps.mean(dim=1)], dim=1)

    return Net()


def _fit(torch, net, groups, loss_of, learn, check, epochs, batch):
    """Train, and keep the version that does best on `check` (always the newest part of the training data)."""
    best = (float("inf"), None)
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-2)
    for _ in range(epochs):
        net.train()
        for part in np.array_split(np.random.permutation(learn), max(1, len(learn) // batch)):
            optimizer.zero_grad()
            loss_of(part, True).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            loss = np.mean([loss_of(part, False).item() for part in np.array_split(check, max(1, len(check) // 2048))])
        if loss < best[0]:
            best = (loss, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    net.eval()


def pretrain(torch, net, table, before, epochs=4):
    pick = usable(table, before)[::STEP]
    cut = int(len(pick) * 0.9)
    F = torch.nn.functional

    def loss_of(part, flip):
        x, side, size = windows(table, part), table["side"][part].copy(), table["size"][part].copy()
        if flip:  # upside down: high and low swap, up and down swap
            n = len(part) // 2
            x[:n, :, :4] *= -1
            x[:n, :, 1:3] = x[:n, :, 2:0:-1].copy()
            side[:n] *= -1
            size[:n] = size[:n][:, [1, 0, 2]] * [1, 1, -1]
        seen = net.read(torch.from_numpy(tidy(x)))
        return F.cross_entropy(net.first(seen), torch.from_numpy(side + 1)) + 0.5 * F.smooth_l1_loss(net.size(seen), torch.from_numpy(size))

    _fit(torch, net, [{"params": net.parameters(), "lr": 2e-3}], loss_of, pick[:cut], pick[cut:], epochs, 512)


def look_ahead(torch, net, table, pick):
    """Pre-training forecasts for some rows: (P(up first) - P(down first), rise, fall)."""
    out = []
    with torch.no_grad():
        for part in np.array_split(pick, max(1, len(pick) // 2048)):
            seen = net.read(torch.from_numpy(tidy(windows(table, part))))
            p = net.first(seen).softmax(dim=1)
            out.append(torch.cat([(p[:, 2] - p[:, 0])[:, None], net.size(seen)[:, :2]], dim=1).numpy())
    return np.vstack(out)


def tune(torch, net, candles, facts, y, pretrained, epochs=15):
    """Learn touches. Pre-trained layers move slowly, so they do not forget."""
    x, f, target = (torch.from_numpy(a) for a in (candles, facts, y))
    cut = int(len(y) * 0.85)
    loss_of = lambda part, _: torch.nn.functional.cross_entropy(net.head(torch.cat([net.read(x[part]), f[part]], dim=1)), target[part])
    groups = [{"params": net.gru.parameters(), "lr": 3e-4 if pretrained else 2e-3}, {"params": net.head.parameters(), "lr": 2e-3}]
    _fit(torch, net, groups, loss_of, np.arange(cut), np.arange(cut, len(y)), epochs, 256)


def predict(torch, net, candles, facts):
    with torch.no_grad():
        seen = net.read(torch.from_numpy(candles))
        return net.head(torch.cat([seen, torch.from_numpy(facts)], dim=1)).double().softmax(dim=1).numpy()
