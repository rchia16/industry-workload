"""HAL stream ingestion with named channels, units and synchronized XDF clocks."""

from pathlib import Path

import mne
import numpy as np

from datasets.hal_markers import (
    TASKS,
    participant_id,
    recording_identity,
    task_intervals,
)
from preprocessing.windows import continuous_runs


def read_streams(path, baseline=False, motion=False, *, requested=None, audit=None):
    import pyxdf
    if audit is None:
        audit = []
    metadata = pyxdf.resolve_streams(str(path))
    kinds = ["ppg"] + ([] if baseline else ["eeg"])
    if motion:
        kinds += ["accelerometer", "gyroscope"]
    if requested is not None:
        kinds = sorted(requested)
    ids = []
    for kind in kinds:
        matches = [s for s in metadata if s["type"].lower() == kind]
        if not matches and requested is not None:
            continue
        if len(matches) != 1:
            raise ValueError(f"Expected one {kind} stream in {path}")
        ids.append(matches[0]["stream_id"])
    if not baseline:
        markers = [s for s in metadata if s["type"].lower() == "markers"
                   and "nback" in s["name"].lower()]
        if len(markers) != 1:
            raise ValueError(f"Expected one n-back marker stream in {path}")
        ids.append(markers[0]["stream_id"])
    if not ids:
        raise ValueError("No requested XDF streams")
    streams, _ = pyxdf.load_xdf(str(path), select_streams=ids,
                              dejitter_timestamps=False, synchronize_clocks=True, verbose=False)
    output, bounds = {}, []
    for stream in streams:
        info = stream["info"]
        kind = info["type"][0].lower()
        if kind == "markers":
            bounds = task_intervals(stream["time_stamps"], [v[0] for v in stream["time_series"]])
            continue
        channels = info["desc"][0]["channels"][0]["channel"]
        labels = [c["label"][0] for c in channels]
        units = [c.get("unit", [""])[0] for c in channels]
        values = np.asarray(stream["time_series"], float)
        fs = float(info["nominal_srate"][0])
        times = np.asarray(stream["time_stamps"], float)
        if values.ndim != 2 or values.shape != (len(times), len(labels)) or len(set(labels)) != len(labels):
            raise ValueError(f"Ambiguous channel layout: {path}")
        if requested is not None and kind == "eeg":
            from preprocessing.window_eeg import hal_sample_clock, hal_voltage_scale
            indices = [i for i, label in enumerate(labels) if label.lower() != "trigger"]
            scale, units_info = hal_voltage_scale(info, indices)
            values = values[:, indices] * scale
            labels = [labels[i] for i in indices]
            times, fs, clock = hal_sample_clock(times, fs, info["name"][0])
            audit.append(dict(status="acquisition", **units_info, **clock))
        elif kind == "eeg":
            scales = {"uv": 1e-6, "µv": 1e-6, "μv": 1e-6, "v": 1., "mv": 1e-3}
            if any(unit.lower() not in scales for unit in units):
                raise ValueError(f"Unknown EEG units: {units}")
            values *= np.array([scales[unit.lower()] for unit in units])
        elif kind == "ppg":
            lower = [label.lower() for label in labels]
            if lower.count("red") != 1 or lower.count("ir") != 1:
                raise ValueError("Expected unique red and IR PPG channels")
            values = values[:, [lower.index("red"), lower.index("ir")]]
            labels = ["red", "ir"]
        elif kind in ("accelerometer", "gyroscope"):
            wanted = ["ax", "ay", "az"] if kind == "accelerometer" else ["gx", "gy", "gz"]
            if set(labels) != set(wanted):
                raise ValueError(f"Unknown motion axes: {labels}")
            expected = "m/s^2" if kind == "accelerometer" else "rad/s"
            if any(unit != expected for unit in units):
                raise ValueError(f"Unknown motion units: {units}")
            values = values[:, [labels.index(name) for name in wanted]]
        if kind == "quaternion" and set(labels) != {"qw", "qx", "qy", "qz"}:
            raise ValueError("Unknown orientation axes")
        if requested is not None and kind == "eeg" and np.any(np.diff(times) <= 0):
            # Discard ambiguous overlapping packet spans and preserve the resulting gap.
            keep = np.ones(len(times), dtype=bool)
            for i in np.flatnonzero(np.diff(times) <= 0):
                keep &= (times < times[i+1]-1/fs) | (times > times[i]+1/fs)
            times, values = times[keep], values[keep]
            audit.append(dict(status="discarded_overlap", samples=int((~keep).sum())))
        try:
            continuous_runs(times, fs)
        except ValueError as error:
            if requested is None:
                raise
            audit.append(dict(status="stream_rejected", sensor=kind, reason=str(error)))
            continue
        output[kind] = {"values": values, "times": times, "fs": fs, "channels": labels,
                        "max_gap_seconds": max(3 / fs, .02) if kind in ("accelerometer", "gyroscope") else 3 / fs}
    return output, bounds


def eeg_raw(stream, first, last):
    """Regularize a gap-free run; use a named montage, not untyped coordinates."""
    t = stream["times"][first:last]
    v = stream["values"][first:last]
    fs = stream["fs"]
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fs)) + 1) / fs
    data = np.array([np.interp(grid, t, col) for col in v.T])
    raw = mne.io.RawArray(data, mne.create_info(stream["channels"], fs, "eeg"), verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="raise", verbose="ERROR")
    return raw, float(t[0])


def recordings(root, subjects=None):
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(root)
    for folder in sorted(root.iterdir()):
        subject = participant_id(folder.name)
        if not folder.is_dir() or not subject or (subjects and subject not in subjects):
            continue
        baseline = folder / "baseline.xdf"
        if not baseline.exists():
            baseline = folder / "basline.xdf"
        paths = sorted(p for task in TASKS for p in (folder / task / "xdf").glob("*.xdf")
                       if "backup" not in p.name.lower() and p.stem.lower() != "baseline")
        for path in paths:
            _, task, condition = recording_identity(path)
            if condition != "level1":
                yield subject, task, condition, path, baseline
