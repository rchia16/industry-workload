"""Fixed EEG processing within one partition; no fitted target parameters."""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

HAL_EE225_STREAM = "EE225-3000602-300304_on_DESKTOP-PVV8TUC"


def hal_voltage_scale(stream_info, indices):
    """Resolve HAL units, including the identified EE225 export header defect.

    This acquisition exports microvolt-valued samples under a ``Volt`` header.
    Match its exact identity, never signal amplitudes or participant IDs.
    Other devices continue to use their declared units.
    """
    channels = stream_info["desc"][0]["channels"][0]["channel"]
    declared = [channels[i].get("unit", [""])[0] for i in indices]
    effective = declared.copy()
    name = stream_info["name"][0]
    repaired = name == HAL_EE225_STREAM
    if repaired:
        effective = ["uV" if unit.casefold() in ["v", "volt", "volts"] else unit for unit in effective]
    scales = {
        "v": 1.0,
        "volt": 1.0,
        "volts": 1.0,
        "uv": 1e-6,
        "µv": 1e-6,
        "μv": 1e-6,
        "microvolt": 1e-6,
        "microvolts": 1e-6,
    }
    if any(unit.casefold() not in scales for unit in effective):
        raise ValueError(f"Unknown EEG units: {declared}")
    return np.asarray([scales[unit.casefold()] for unit in effective]), dict(
        stream_name=name,
        declared_units=declared,
        effective_units=effective,
        voltage_scale=[scales[unit.casefold()] for unit in effective],
        unit_header_correction=repaired,
    )


def hal_sample_clock(times, declared_fs, stream_name):
    """Repair the HAL regular EEG clock using timestamps, never signal values.

    One EE225 export contains 1024 samples per one-second packet under a 500-Hz
    header. XDF reconstructs implicit timestamps at that incorrect header rate.
    The first explicit timestamp of each packet remains a valid clock anchor.
    Require at least 32 packet anchors and consistent 1024-Hz packet rates before
    correcting this known device. Preserve genuine gaps after reconstruction.
    """
    times = np.asarray(times, dtype=float).copy()
    fs = float(declared_fs)
    if not np.isfinite(fs) or fs <= 0 or len(times) < 2:
        raise ValueError("Invalid EEG sampling rate or timestamp count")
    packet_starts = np.r_[0, np.flatnonzero(np.diff(times) < -0.05) + 1]
    rate_corrected = False
    if stream_name == HAL_EE225_STREAM and np.isclose(fs, 500) and len(packet_starts) >= 32:
        elapsed = np.diff(times[packet_starts])
        with np.errstate(divide="ignore", invalid="ignore"):
            packet_rates = np.diff(packet_starts) / elapsed
        consistent = np.isfinite(packet_rates) & (np.abs(packet_rates / 1024.0 - 1) < 0.03)
        if consistent.mean() > 0.9 and abs(np.median(packet_rates[consistent]) / 1024.0 - 1) < 0.005:
            fs = 1024.0
            rate_corrected = True
            for start, stop in zip(packet_starts, np.r_[packet_starts[1:], len(times)]):
                times[start:stop] = times[start] + np.arange(stop - start) / fs
    # Retain discontinuities rather than fitting through missing data or resets.
    finite = np.isfinite(times)
    boundaries = np.flatnonzero((np.abs(np.diff(times)) > 0.05) | ~finite[:-1] | ~finite[1:]) + 1
    starts, stops = np.r_[0, boundaries], np.r_[boundaries, len(times)]
    durations, intervals = 0.0, 0
    for start, stop in zip(starts, stops):
        count = stop - start
        if count < 2:
            continue
        clock = times[start:stop]
        index = np.arange(count) - (count - 1) / 2
        center = clock.mean()
        slope = np.dot(index, clock - center) / (count * (count**2 - 1) / 12)
        if slope > 0:
            times[start:stop] = center + slope * index
            intervals += count - 1
            durations += slope * (count - 1)
    return (
        times,
        fs,
        dict(
            reported_nominal_sfreq=float(declared_fs),
            nominal_sfreq=fs,
            effective_sfreq=intervals / durations if durations > 0 else fs,
            rate_header_correction=rate_corrected,
            timestamp_processing="packet-anchor rate repair if verified; segment-wise linear clock regression; breaks > 50 ms retained",
            timestamp_segments=[[int(a), int(b - 1)] for a, b in zip(starts, stops)],
        ),
    )


def preprocess(values, fs, settings=None):
    settings = settings or {}
    unknown = set(settings) - {"bandpass", "reference", "line_frequency"}
    if unknown:
        raise ValueError(f"Unsupported EEG preprocessing settings: {sorted(unknown)}")
    low, high = settings.get("bandpass", [1.0, 45.0])
    if not 0 < low < high < fs / 2:
        raise ValueError(f"EEG bandpass {low}-{high} is incompatible with {fs} Hz")
    x = np.asarray(values, dtype=float)
    if settings.get("reference") == "average":
        x = x - x.mean(axis=0, keepdims=True)
    elif settings.get("reference") not in [None, "none"]:
        raise ValueError("Reference must be none or average")
    line = settings.get("line_frequency", 50.0)
    if line and line < fs / 2:
        b, a = iirnotch(line, 30, fs)
        x = filtfilt(b, a, x, axis=-1)
    return sosfiltfilt(butter(4, [low, high], fs=fs, btype="bandpass", output="sos"), x, axis=-1)
