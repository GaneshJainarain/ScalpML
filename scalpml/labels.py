"""What happened AFTER a touch. The only file allowed to look at the future."""
import numpy as np

from scalpml import config as c


def label_touch(m, i, side, top, bot, atr):
    """Return (label, minute index where it was decided).

    m: dict of 1-minute arrays (time, high, low, close, bar_end), i: the touch minute.
    side: +1 support (price came from above), -1 resistance.
    Multiplying prices by side turns a resistance into a support, so one set of rules is enough.
    """
    near, far = (top, bot) if side == 1 else (-bot, -top)
    bounce_at = near + c.MOVE_ATR * atr
    break_at = far - c.MOVE_ATR * atr
    through_at = far - c.BREAK_BUFFER * atr
    back_at = near if c.FULL_RETURN else far
    end = m["time"][i] + np.timedelta64(c.MAX_MINUTES + 1, "m")  # the touch minute ends 1 min after its start

    # The touch minute may itself end a 5m bar that closed through: already known, so start from there
    through = bool(m["bar_end"][i]) and side * m["close"][i] < through_at
    j = i
    while j + 1 < len(m["time"]) and m["time"][j + 1] < end:
        j += 1
        best = m["high"][j] if side == 1 else -m["low"][j]
        worst = m["low"][j] if side == 1 else -m["high"][j]
        close = side * m["close"][j]
        if not through:
            if best >= bounce_at:
                return "bounce", j
            if m["bar_end"][j] and close < through_at:
                through = True
                if close <= break_at:
                    return "break", j
        else:
            if worst <= break_at:
                return "break", j
            if m["bar_end"][j] and close >= back_at:
                return "fakeout", j
    return "nothing", j
