from __future__ import annotations

import math


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return 'unknown'
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f'{hours}h{minutes:02d}m{secs:02d}s'
    if minutes:
        return f'{minutes}m{secs:02d}s'
    return f'{secs}s'
