"""Shared offline features, with explicit units and duration gates.

Definitions and scientific limitations are recorded in FEATURE_EVIDENCE.md.
These are a new shared feature version, separate from ds003838 reproduction.
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, welch

from preprocessing.ppg_reference import filtered_window, FS


VERSION = "shared_offline_v1"
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def eeg_features(values, fs, channels):
    """Log power in uV² per named electrode; no invented missing electrodes."""
    values = np.asarray(values, float)
    if values.ndim != 2 or len(channels) != len(values) or values.shape[1] < round(4 * fs):
        raise ValueError("EEG requires channels x time and at least four seconds")
    if not np.isfinite(values).all() or len(set(channels)) != len(channels):
        raise ValueError("Invalid EEG values or duplicate channel names")
    f, psd = welch(values * 1e6, fs=fs, nperseg=round(4 * fs),
                   noverlap=round(2 * fs), axis=-1)
    result = {}
    for band, (low, high) in BANDS.items():
        mask = (f >= low) & (f < high)
        powers = trapezoid(psd[:, mask], f[mask], axis=-1)
        for channel, power in zip(channels, powers):
            result[f"eeg_{band}_{channel}_db"] = float(10 * np.log10(max(power, 1e-30)))
    return result


def interval_features(times, duration):
    """PRV from adjacent detected pulses; never bridge rejected intervals."""
    times = np.asarray(times, float)
    if len(times) < 6 or np.any(np.diff(times) <= 0):
        raise ValueError("Fewer than six ordered pulses")
    intervals = np.diff(times)
    valid = (intervals >= .4) & (intervals <= 2)
    if valid.any():
        median = np.median(intervals[valid])
        valid &= abs(intervals - median) <= .2 * median
    if valid.mean() < .8 or intervals[valid].sum() < .8 * duration:
        raise ValueError("PRV requires 80% valid interval and temporal coverage")
    differences = np.diff(intervals)[valid[:-1] & valid[1:]] * 1000
    if len(differences) < 8:
        raise ValueError("Fewer than eight adjacent valid interval pairs")
    ms = intervals[valid] * 1000
    result = {"rate_bpm": float(60000 / np.median(ms)),
              "interval_mean_ms": float(ms.mean())}
    # Short-window reproducibility features remain in ppg_reference.py.
    # Shared PRV features are conservatively gated at a measured minute.
    if duration >= 60:
        result.update(rmssd_ms=float(np.sqrt(np.mean(differences**2))),
                      sdnn_ms=float(np.std(ms, ddof=1)))
    return result


def ppg_features(values, fs, duration, sign=1, extended=False):
    if len(values) != round(duration * fs):
        raise ValueError("PPG duration/sample count mismatch")
    filtered = filtered_window(values, fs) * sign
    peaks, _ = find_peaks(filtered, distance=round(.4 * FS),
                         prominence=max(.25 * np.std(filtered), 1e-12))
    result = interval_features(peaks / FS, duration)
    if extended and duration >= 60:
        intervals = np.diff(peaks / FS)
        # Extended spectral estimates require all detected intervals to pass QC.
        median = np.median(intervals)
        if (np.any((intervals < .4) | (intervals > 2))
                or np.any(abs(intervals - median) > .2 * median)):
            raise ValueError("Extended PRV requires uninterrupted valid intervals")
        differences = np.diff(intervals) * 1000
        result["pnn50_percent"] = float(100 * np.mean(abs(differences) > 50))
        if duration < 120:
            return result
        times = peaks[1:] / FS
        if times[-1] - times[0] < 10/.15:
            raise ValueError("HF requires at least ten cycles at 0.15 Hz")
        grid = np.arange(times[0], times[-1], .25)
        tachogram = np.interp(grid, times, intervals * 1000)
        f, power = welch(tachogram, fs=4, nperseg=len(tachogram), detrend="linear")
        mask = (f >= .15) & (f <= .4)
        result["hf_power_ms2"] = float(trapezoid(power[mask], f[mask]))
    return result
