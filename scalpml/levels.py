"""S/R zones: a port of the Pine zone code. Call update(k) once per CLOSED 5m bar, in order."""
from dataclasses import dataclass, field

from scalpml import config as c


@dataclass
class Zone:
    mid: float
    top: float
    bot: float
    vol_sum: float
    first_bar: int        # the swing bar itself
    created: int          # the bar that confirmed it, PIVOT_LEN later
    last_touch: int
    last_test: int
    side: int             # +1 price above the zone, -1 below
    touching: bool
    pivots: int = 1
    rejections: int = 0
    recent_tests: int = 1
    tests: int = 1
    flips: int = 0        # times broken
    rejected: bool = False
    strength: float = 0.0
    id: int = 0
    busy_until: object = None  # end of the current touch's outcome (see touches.py)
    history: list = field(default_factory=list)  # labels of its earlier, settled touches


class LevelTracker:
    def __init__(self, bars):
        self.zones, self.made = [], 0
        self.start = 0  # first bar since the last contract roll
        for col in ["high", "low", "close", "volume", "vol_avg", "atr", "vwap", "ema50_1h", "pdh", "pdl"]:
            setattr(self, col, bars[col].to_numpy())

    def reset(self, k):
        self.zones, self.start = [], k

    def update(self, k):
        self._add_new_swings(k)
        for z in self.zones[:]:
            self._update_zone(z, k)
        while len(self.zones) > c.MAX_ZONES:
            self.zones.remove(min(self.zones, key=lambda z: z.strength))

    def _add_new_swings(self, k):
        n, p = c.PIVOT_LEN, k - c.PIVOT_LEN  # p = the bar that may be a swing
        if p - n < self.start:
            return
        rel_vol = self.volume[p] / self.vol_avg[p] if self.vol_avg[p] > 0 else 1.0
        # Ties: an equal high is allowed on the left, not on the right
        if self.high[p] >= self.high[p - n:p].max() and self.high[p] > self.high[p + 1:k + 1].max():
            self._add_swing(self.high[p], rel_vol, k)
        if self.low[p] <= self.low[p - n:p].min() and self.low[p] < self.low[p + 1:k + 1].min():
            self._add_swing(self.low[p], rel_vol, k)

    def _add_swing(self, price, rel_vol, k):
        near = min(self.zones, key=lambda z: abs(z.mid - price), default=None)
        if near and abs(near.mid - price) <= c.MERGE_ATR * self.atr[k]:
            near.mid = (near.mid * near.pivots + price) / (near.pivots + 1)
            near.pivots += 1
            near.vol_sum += rel_vol
            near.last_touch = k
            return
        top, bot = price + c.ZONE_ATR * self.atr[k], price - c.ZONE_ATR * self.atr[k]
        self.made += 1
        self.zones.append(Zone(price, top, bot, rel_vol, k - c.PIVOT_LEN, k, k, k,
                               1 if self.close[k] > price else -1, self.high[k] >= bot and self.low[k] <= top, id=self.made))

    def _update_zone(self, z, k):
        atr, close = self.atr[k], self.close[k]
        z.top, z.bot = z.mid + c.ZONE_ATR * atr, z.mid - c.ZONE_ATR * atr
        inside = self.high[k] >= z.bot and self.low[k] <= z.top

        if inside and not z.touching:  # a new test
            z.recent_tests = 1 if k - z.last_test > c.TEST_WINDOW else z.recent_tests + 1
            z.tests += 1
            z.last_test = z.last_touch = k
            z.rejected = False
        if inside and not z.rejected and ((z.side == 1 and close > z.top) or (z.side == -1 and close < z.bot)):
            z.rejections += 1
            z.rejected = True
        z.touching = inside

        buffer = c.TRACK_BREAK_ATR * atr
        side = 1 if close > z.top + buffer else -1 if close < z.bot - buffer else 0
        if side and side != z.side:  # broken: the level loses half its history
            kept = max(1, z.pivots // 2)
            z.vol_sum *= kept / z.pivots
            z.pivots, z.rejections, z.recent_tests = kept, 0, 0
            z.flips += 1
        if side:
            z.side = side

        z.strength = self._strength(z, k)
        if z.flips > c.MAX_FLIPS or k - z.last_touch > c.MAX_AGE:
            self.zones.remove(z)

    def _strength(self, z, k):
        """0-100: bounces, volume at them, rejections, nearby reference prices; fades with age."""
        score = min(z.pivots, 5) * 12 + min(z.vol_sum / z.pivots, 2) * 10 + min(z.rejections, 4) * 5
        if any(abs(z.mid - ref[k]) <= 0.5 * self.atr[k] for ref in (self.pdh, self.pdl, self.ema50_1h, self.vwap)):
            score += 10
        age = k - z.last_touch
        decay = 1 if age <= c.TEST_WINDOW else max(0.5, 1 - (age - c.TEST_WINDOW) / c.MAX_AGE)
        return min(100, score * decay)
