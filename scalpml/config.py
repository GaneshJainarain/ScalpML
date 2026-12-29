"""Every adjustable number in one place. Level and market values match the Pine inputs."""

# Labels
MOVE_ATR = 1.5        # bounce / break distance, measured from the zone edge
BREAK_BUFFER = 0.0    # extra ATR a 5m close must clear beyond the zone edge
MAX_MINUTES = 60      # no outcome by then = "nothing"
FULL_RETURN = False   # True: a fakeout must close all the way back on the original side

# Support / resistance
PIVOT_LEN = 10        # bars each side, so a swing is known 10 bars late
ZONE_ATR = 0.25       # zone half-width
MERGE_ATR = 0.5
TRACK_BREAK_ATR = 0.25  # the indicator's own break rule (not the label's)
TEST_WINDOW = 50
MAX_AGE = 500
MAX_ZONES = 12
MAX_FLIPS = 2

# Market classifier (in 5-minute bars)
SLOW, FAST = 12, 3
CONFIRM = 2
TREND_ON, TREND_OFF = 0.40, 0.30
RANGE_ON, RANGE_OFF = 0.25, 0.35
DEAD_X = 0.6
FAST_X, SHOCK_X = 1.5, 2.0

# Model testing
HOLDOUT = 0.20        # newest share of touches, sealed until the very end
FIRST_TRAIN = 1 / 3   # share of the rest used before the first walk-forward test
FOLDS = 6

# Trading costs for 1 MES contract
FEE_PER_SIDE = 0.90   # dollars, from the Pine input
TICK, TICK_VALUE, POINT_VALUE = 0.25, 1.25, 5.0

# Rejection-candle trades (stop, target and dollar limit are the Pine inputs)
STOP_BUFFER_ATR, MIN_STOP_ATR, TARGET_R, MAX_STOP_USD = 0.25, 1.0, 1.0, 50
SIGNAL_START, SIGNAL_END, FLAT_BY = 570, 930, 960   # minutes after midnight New York: 09:30, 15:30, 16:00
