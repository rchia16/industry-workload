"""Shared offline features, with explicit units and duration gates.

Definitions and scientific limitations are recorded in FEATURE_EVIDENCE.md.
These are a new shared feature version, separate from ds003838 reproduction.
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, welch

from preprocessing.ppg_reference import FS, calculate_spo2, filtered_window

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


# Local-window features for the experiment CLI. No measured reference period.
def scalp_features(x, fs, channels, representations=("standard",)):
    from preprocessing.representations import comparison_features
    from preprocessing.window_eeg import preprocess

    x = preprocess(x.T, fs, {"reference": "average" if len(channels) > 1 else "none"})
    if np.max(np.abs(x)) > 0.001 or np.max(x.std(axis=1)) < 1e-9:
        raise ValueError("Flat EEG or amplitude above 1 mV")
    result = {}
    if set(representations) - {"standard"}:
        result.update(comparison_features(x, fs, channels, representations))
    if "standard" not in representations:
        return result
    result.update(eeg_features(x, fs, channels))
    f, psd = welch(x, fs, nperseg=round(4 * fs), axis=1)
    regional_power = {}
    for region, indices in {
        "global": list(range(len(channels))),
        "frontal": [i for i, c in enumerate(channels) if c.upper().startswith(("F", "AF"))],
        "posterior": [i for i, c in enumerate(channels) if c.upper().startswith(("P", "O", "TP"))],
    }.items():
        if not indices:
            continue
        power = psd[indices].mean(axis=0)
        p = power[(f >= 1) & (f < 30)]
        if p.sum() <= 0:
            continue
        p = p[p > 0] / p.sum()
        result[f"eeg_{region}_entropy"] = -np.sum(p * np.log(p))
        alpha = (f >= 8) & (f < 13)
        result[f"eeg_{region}_alpha_peak_hz"] = f[alpha][power[alpha].argmax()]
        bands = {}
        for band, (lo, hi) in BANDS.items():
            mask = (f >= lo) & (f < hi)
            bands[band] = trapezoid(power[mask], f[mask])
        regional_power[region] = bands
        for band, value in bands.items():
            result[f"eeg_{region}_relative_{band}"] = value / max(sum(bands.values()), 1e-30)
        result[f"eeg_{region}_theta_alpha"] = bands["theta"] / max(bands["alpha"], 1e-30)
    if {"frontal", "posterior"} <= regional_power.keys():
        theta = float(10 * np.log10(max(regional_power["frontal"]["theta"] * 1e12, 1e-30)))
        alpha = float(10 * np.log10(max(regional_power["posterior"]["alpha"] * 1e12, 1e-30)))
        result.update(eeg_frontal_theta_db=theta, eeg_posterior_alpha_db=alpha,
                      eeg_frontal_theta_posterior_alpha_db=theta - alpha)
    return result


def cardiac_features(x, fs, duration, sensor, *, short_optical=False):
    from scipy.signal import butter, peak_widths, sosfiltfilt

    from preprocessing.ppg_entropy import waveform_entropy
    from preprocessing.ppg_reference import polarity, pulse_features

    if sensor == "ecg":
        filtered = sosfiltfilt(butter(3, (5, 25), fs=fs, btype="bandpass", output="sos"), x)
        peaks = find_peaks(abs(filtered), distance=0.4 * fs,
                           prominence=2 * filtered.std())[0]
        result = interval_features(peaks / fs, duration)
    else:
        filtered = filtered_window(x, fs)
        filtered *= polarity([filtered])
        peaks, properties = find_peaks(filtered, distance=0.4 * FS, prominence=0.25 * filtered.std())
        if short_optical:
            # Measure waveform shape without estimating intervals or PRV.
            if len(peaks) < 3:
                raise ValueError("Short PPG morphology requires at least three peaks")
            return {
                "width_s": np.median(peak_widths(filtered, peaks)[0]) / FS,
                "prominence": np.median(properties["prominences"]),
            }
        result = interval_features(peaks / FS, duration)
        result["crest_s"], result["amplitude"] = pulse_features(filtered)[4:]
        result["width_s"] = np.median(peak_widths(filtered, peaks)[0]) / FS
        result.update({k.removeprefix("ppg_"): v for k, v in waveform_entropy(filtered).items()})
        fs = FS
    if duration >= 60:
        intervals = np.diff(peaks) / fs
        valid = (intervals >= 0.4) & (intervals <= 2)
        valid &= abs(intervals - np.median(intervals[valid])) <= 0.2 * np.median(intervals[valid])
        adjacent = np.diff(intervals)[valid[:-1] & valid[1:]]
        result["pnn50_percent"] = 100 * np.mean(abs(adjacent) > 0.05)
    return result


def sensor_features(sensor, values, fs, duration, channels, representations=("standard",)):
    """A bounded window of [samples, channels] in source units (EEG in volts)."""
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite samples")
    if sensor == "spo2":
        if list(channels) != ["red", "ir"]:
            raise ValueError("SpO2 requires red and IR channels in that order")
        estimate = calculate_spo2(values, fs)
        if not np.isfinite(estimate):
            raise ValueError("Insufficient valid red/IR pulse ratios for SpO2")
        return {"spo2_percent": estimate}
    x = values[:, 0]
    if sensor == "eeg":
        return scalp_features(values, fs, channels, representations)
    if sensor in ("ppg", "red", "ecg"):
        short_optical = duration < 10 and (sensor, tuple(channels)) in {
            ("ppg", ("ir",)), ("red", ("red",))
        }
        features = cardiac_features(x, fs, duration, sensor, short_optical=short_optical)
    elif sensor in ("acc", "gyro", "wrist"):
        from preprocessing.motion import IMU_FS, motion_filter

        xyz = motion_filter(values, fs) if fs >= IMU_FS else values
        magnitude = np.linalg.norm(xyz, axis=1)
        derivative = np.diff(xyz, axis=0) * min(fs, IMU_FS)
        features = dict(
            mean=magnitude.mean(),
            sd=magnitude.std(),
            rms=np.sqrt(np.mean(magnitude**2)),
            derivative_rms=np.sqrt(np.mean(np.sum(derivative**2, axis=1))),
        )
    elif sensor == "quat":
        norms = np.linalg.norm(values, axis=1)
        if np.any(norms < 1e-8):
            raise ValueError("Invalid quaternion")
        q = values / norms[:, None]
        angles = 2 * np.arccos(np.clip(abs((q[:-1] * q[1:]).sum(axis=1)), 0, 1))
        features = dict(path_rad=angles.sum(), speed_rad_s=angles.mean() * fs)
    else:
        features = dict(mean=x.mean(), sd=x.std(), slope=np.polyfit(np.arange(len(x)) / fs, x, 1)[0])
        if sensor == "eda":
            from scipy.ndimage import uniform_filter1d

            tonic = uniform_filter1d(x, size=round(fs * 4))
            features.update(tonic_mean=tonic.mean(), phasic_sd=(x - tonic).std())
        if sensor == "eog":
            peaks = find_peaks(abs(x - np.median(x)), prominence=max(3 * x.std(), 1e-8), distance=0.25 * fs)[
                0
            ]
            features["blink_candidates_min"] = len(peaks) * 60 / duration
    return {f"{sensor}_{k}": v for k, v in features.items()}
