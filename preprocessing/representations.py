"""EEG representations for preprocessed, QC-checked windows (channels x time in volts)."""

from fractions import Fraction

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import resample_poly, welch

RATE = 128
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
WAVELET = "db4"
LEVELS = 5
BOUNDARY = "periodization"
DETAILS = ["a5", "d5", "d4", "d3", "d2", "d1"]


def wavelet(x, channels):
    import pywt

    if pywt.dwt_max_level(x.shape[-1], WAVELET) < LEVELS:
        raise ValueError("Window too short for five-level db4")
    # Avoid repeated mirrored edge transients dominating A5 on short EEG windows.
    bands = pywt.wavedec(x, WAVELET, level=LEVELS, mode=BOUNDARY, axis=-1)
    return {
        f"eeg_wavelet_{name}_{channel}": float(energy)
        for name, coefficients in zip(DETAILS, bands)
        for channel, energy in zip(channels, np.sum(coefficients**2, axis=-1))
    }


def fourier(x, channels):
    frequencies, psd = welch(x, fs=RATE, nperseg=4 * RATE, noverlap=2 * RATE, axis=-1)
    result = {}
    for name, (low, high) in BANDS.items():
        mask = (frequencies >= low) & (frequencies <= high)
        power = trapezoid(psd[:, mask], frequencies[mask], axis=-1)
        for channel, value in zip(channels, power):
            result[f"eeg_fourier_{name}_{channel}"] = float(value)
    return result


EXTRACTORS = {"fourier": fourier, "wavelet": wavelet}
REPRESENTATIONS = ("standard", *EXTRACTORS, "fusion")


def components(names):
    return list(
        dict.fromkeys(part for name in names for part in (EXTRACTORS if name == "fusion" else [name]))
    )


def settings(names):
    config = {"sample_rate_hz": RATE, "units": "uV", "resampling": "polyphase"}
    if "wavelet" in names:
        config["wavelet"] = dict(family=WAVELET, levels=LEVELS, mode=BOUNDARY, statistic="energy")
    if "fourier" in names:
        config["fourier"] = dict(bands_hz=BANDS, welch_seconds=4, overlap_seconds=2)
    return config


def comparison_features(values, fs, channels, names):
    if len(channels) != len(values) or len(set(channels)) != len(channels):
        raise ValueError("Invalid EEG channel names")
    ratio = Fraction(RATE / float(fs)).limit_denominator(10000)
    x = resample_poly(values * 1e6, ratio.numerator, ratio.denominator, axis=-1)
    if x.shape[-1] < 4 * RATE:
        raise ValueError("EEG requires at least four seconds")
    result = {}
    for name in names:
        if name in EXTRACTORS:
            result.update(EXTRACTORS[name](x, channels))
    return result


def representation(column):
    if not column.startswith("eeg_"):
        return None
    prefix = column.split("_", 2)[1]
    return prefix if prefix in EXTRACTORS else "standard"
