"""Reference bounded-window PPG equations and measured-rest calibration."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfilt_zi, sosfiltfilt


VERSION = "ppg_stream_v1"
FS = 64
WINDOW = 20
STRIDE = 5
BASELINE = 60
FEATURES = (
    "hr_bpm_median", "rmssd_ms", "sdnn_ms", "pnn50",
    "crest_time_mean_s", "pulse_amplitude_mean",
)
LOG_FEATURES = (1, 2, 5)
FEATURE_SETS = {"timing": FEATURES[:5], "timing_amplitude": FEATURES}
SOS = butter(2, [0.5, 5], btype="bandpass", fs=FS, output="sos")
ZI = sosfilt_zi(SOS)
PAD = 15


def filtered_window(values, fs):
    """Resample one complete window, then filter with fixed reflected padding."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if fs <= 10 or len(x) < 32 or not np.isfinite(x).all():
        raise ValueError("PPG requires fs > 10 and at least 32 finite samples")
    if np.ptp(x) <= 1e-8:
        raise ValueError("Flat PPG")
    # Remove sensor DC before the resampler's zero padding. Otherwise a large
    # ADC offset produces edge transients that dwarf the actual pulse signal.
    x = x - np.median(x)
    ratio = Fraction(FS / float(fs)).limit_denominator(10000)
    y = resample_poly(x, ratio.numerator, ratio.denominator)
    return sosfiltfilt(SOS, y, padlen=PAD)


def polarity(windows):
    derivative = np.concatenate([np.diff(x) for x in windows])
    falling, rising = np.percentile(derivative, [1, 99])
    return -1 if -falling > 1.2 * rising else 1


def pulse_features(filtered, sign=1):
    """Explicitly defined features; the MATLAB implementation is identical.

    A light three-sample smoother locates candidate peaks. Candidates need a
    preceding rise of 0.25 window SD; strongest-first suppression imposes a
    400 ms minimum separation. Rate/PRV use only 400--2000 ms intervals.
    """
    x = np.asarray(filtered, dtype=float) * sign
    y = np.convolve(x, np.ones(3) / 3, mode="same")
    distance = 26  # round(0.4 * 64)
    candidates = np.flatnonzero(
        (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])
    ) + 1
    threshold = np.std(x) * 0.25
    candidates = [
        i for i in candidates
        if y[i] - np.min(y[max(0, i - distance):i + 1]) >= threshold
    ]
    peaks = []
    for i in sorted(candidates, key=lambda j: (-y[j], j)):
        if all(abs(i - j) >= distance for j in peaks):
            peaks.append(i)
    peaks = np.array(sorted(peaks), dtype=int)
    values = np.full(len(FEATURES), np.nan)
    intervals = np.diff(peaks) / FS
    valid = (intervals >= 0.4) & (intervals <= 2)
    if len(peaks) < 5 or valid.sum() < 4:
        return values
    ibi = intervals[valid] * 1000
    differences = np.diff(intervals)[valid[:-1] & valid[1:]] * 1000
    values[0] = 60000 / np.median(ibi)
    values[1] = np.sqrt(np.mean(differences ** 2)) if len(differences) else np.nan
    values[2] = np.std(ibi, ddof=1)
    values[3] = np.mean(np.abs(differences) > 50) if len(differences) else np.nan
    amplitudes, crests = [], []
    for previous, peak in zip(peaks[:-1], peaks[1:]):
        if not 0.4 <= (peak - previous) / FS <= 2:
            continue
        foot = previous + np.argmin(y[previous:peak + 1])
        amplitudes.append(y[peak] - y[foot])
        crests.append((peak - foot) / FS)
    if amplitudes:
        values[4] = np.mean(crests)
        values[5] = np.mean(amplitudes)

    return values


def calculate_spo2(raw: np.ndarray, fs: float = FS) -> float:
    """Exploratory MAXREFDES117-style estimate from raw [red, IR] counts.

    Keep the optical DC offsets intact. The fixed polynomial has no HAL-specific
    oximeter calibration. Return NaN for windows without usable pulse ratios.
    """
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError("SpO2 requires paired red and IR samples")
    if not np.isfinite(fs) or fs <= 10:
        raise ValueError("SpO2 requires a sampling rate above 10 Hz")
    if len(raw) < 4 or not np.isfinite(raw).all() or np.any(raw <= 0):
        return np.nan

    # Scale the four-sample (25 Hz) moving average to the acquisition rate.
    # A valid convolution index is the start of the kernel in the raw signal.
    ir = raw[:, 1]
    width = round(0.16 * fs)
    if len(ir) < width:
        return np.nan
    smooth = np.convolve(ir.mean() - ir, np.ones(width) / width, mode="valid")
    candidates = find_peaks(smooth, distance=0.4 * fs, prominence=0.25 * smooth.std())[0]
    valleys = [i + np.argmin(ir[i:i + width]) for i in candidates]

    ratios = []
    for left, right in zip(valleys, valleys[1:]):
        span = right - left
        if not 0.4 * fs <= span <= 2 * fs:
            continue
        beat = raw[left:right + 1]
        # Each wavelength can peak at a different time between the IR valleys.
        peak = np.argmax(beat, axis=0)
        dc = beat[peak, [0, 1]]
        baseline = beat[0] + (beat[-1] - beat[0]) * (peak / span)
        ac = dc - baseline
        if np.any(ac <= 0):
            continue
        red_ratio, ir_ratio = ac / dc
        ratio = red_ratio / ir_ratio
        if 0.02 < ratio < 1.84:
            ratios.append(ratio)

    if len(ratios) < 2:
        return np.nan
    ratio = np.median(ratios)
    spo2 = -45.060 * ratio**2 + 30.354 * ratio + 94.845
    return float(np.clip(spo2, 0, 100))


def calibrate(values, fs):
    if len(values) != round(BASELINE * fs):
        raise ValueError("Calibration requires exactly 60 seconds")
    windows = [
        filtered_window(values[round(i * fs):round((i + WINDOW) * fs)], fs)
        for i in range(0, BASELINE, WINDOW)
    ]
    sign = polarity(windows)
    features = np.array([pulse_features(x, sign) for x in windows])
    if not np.isfinite(features[:, 0]).all():
        raise ValueError("Calibration requires valid pulses in all rest windows")
    baseline = np.array([
        np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan
        for col in features.T
    ])
    return baseline, sign


def normalize(features, baseline):
    x, reference = np.asarray(features, float), np.asarray(baseline, float)
    output = x - reference
    output[..., 3] *= 100  # fraction -> percentage-point difference
    output[..., 4] *= 1000  # seconds -> milliseconds
    for i in LOG_FEATURES:
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.log(x[..., i]) - np.log(reference[..., i])
        output[..., i] = np.where(
            (x[..., i] > 0) & (reference[..., i] > 0), value, np.nan,
        )
    return np.where(np.isfinite(output), output, np.nan)


