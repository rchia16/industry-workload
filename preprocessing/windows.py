"""Windows never cross recording, condition or quality boundaries."""

import numpy as np


DEFAULT_WINDOWS = ((20, 5), (60, 15), (120, 30))


def window_starts(start, end, duration, stride):
    if not np.isfinite([start, end, duration, stride]).all():
        raise ValueError("Window parameters must be finite")
    if duration < 4 or not 0 < stride <= duration or end < start:
        raise ValueError("Require duration >= 4, 0 < stride <= duration, end >= start")
    count = int(np.floor((end - start - duration + 1e-8) / stride)) + 1
    return start + np.arange(max(0, count)) * stride


def continuous_runs(times, fs):
    """Return half-open sample bounds; reject nonfinite or reversing clocks."""
    times = np.asarray(times, float)
    if fs <= 0 or not len(times) or not np.isfinite(times).all():
        raise ValueError("Invalid sample timestamps/rate")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Timestamp reset or duplicate")
    edges = np.r_[0, np.flatnonzero(np.diff(times) > 3 / fs) + 1, len(times)]
    return list(zip(edges[:-1], edges[1:]))


def valid_eeg_slice(raw, start, duration, channels=None):
    fs = float(raw.info["sfreq"])
    left, size = round(start * fs), round(duration * fs)
    if left < 0 or left + size > raw.n_times:
        raise ValueError("Incomplete EEG window")
    for onset, length, description in zip(
        raw.annotations.onset, raw.annotations.duration, raw.annotations.description
    ):
        onset = onset - raw.first_time
        if description.lower().startswith("bad") and onset < start + duration and onset + length > start:
            raise ValueError("EEG window intersects BAD annotation")
    values = raw.get_data(picks=channels, start=left, stop=left + size)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite EEG")
    return values
