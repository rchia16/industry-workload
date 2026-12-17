"""Align Pupil Core samples with ds003838 digit events, one participant at a time."""

from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd


def pupil_clock(subject_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return matched pupil timestamps and signal onsets as clock anchors."""
    subject = subject_dir.name
    pupil_events = pd.read_csv(subject_dir / "pupil" / f"{subject}_task-memory_events.tsv", sep="\t")
    event_path = next(
        (
            path
            for path in (
                subject_dir / "eeg" / f"{subject}_task-memory_events.tsv",
                subject_dir / "ecg" / f"{subject}_task-memory_events.tsv",
            )
            if path.is_file()
        ),
        None,
    )
    if event_path is None:
        return np.array([float(pupil_events["timestamp"].iloc[0])]), np.array([0.0])
    signal_events = pd.read_csv(event_path, sep="\t")
    pupil_events["code"] = pd.to_numeric(pupil_events["label"], errors="coerce")
    pupil_events = pupil_events.dropna(subset=["code"]).copy()
    pupil_events["code"] = pupil_events["code"].astype(int)
    signal_events["code"] = pd.to_numeric(signal_events["value"], errors="coerce")
    signal_events = signal_events.dropna(subset=["code"]).copy()
    signal_events["code"] = signal_events["code"].astype(int)
    # Repeated digit codes make occurrence-based pairing unsafe when one
    # modality omits events. Match the ordered code sequences instead.
    matcher = SequenceMatcher(
        None,
        pupil_events["code"].tolist(),
        signal_events["code"].tolist(),
        autojunk=False,
    )
    pupil_positions = []
    signal_positions = []
    for block in matcher.get_matching_blocks():
        pupil_positions.extend(range(block.a, block.a + block.size))
        signal_positions.extend(range(block.b, block.b + block.size))
    if len(pupil_positions) < 2:
        raise ValueError(f"Cannot align pupil timestamps for {subject}")
    timestamps = pupil_events["timestamp"].to_numpy(float)[pupil_positions]
    onsets = signal_events["onset"].to_numpy(float)[signal_positions]
    if np.any(np.diff(timestamps) <= 0) or np.any(np.diff(onsets) <= 0):
        raise ValueError(f"Pupil and EEG/ECG event order disagrees for {subject}")
    return timestamps, onsets


def pupil_relative_seconds(
    timestamps: pd.Series,
    event_timestamps: np.ndarray,
    event_onsets: np.ndarray,
) -> np.ndarray:
    """Use the nearest shared event to handle pauses and clock resets."""
    values = pd.to_numeric(timestamps, errors="coerce").to_numpy(float)
    right = np.searchsorted(event_timestamps, values)
    left = np.clip(right - 1, 0, len(event_timestamps) - 1)
    right = np.clip(right, 0, len(event_timestamps) - 1)
    nearest = np.where(
        np.abs(values - event_timestamps[left]) <= np.abs(values - event_timestamps[right]),
        left,
        right,
    )
    return values - event_timestamps[nearest] + event_onsets[nearest]


def pupil_only_windows(subject_dir: Path) -> pd.DataFrame:
    """Label participants whose only recorded physiology is pupillometry."""
    events = pd.read_csv(
        subject_dir / "pupil" / f"{subject_dir.name}_task-memory_events.tsv",
        sep="\t",
    )
    origin = float(events["timestamp"].iloc[0])
    rows = []
    for event in events.itertuples(index=False):
        code = str(event.label)
        if code.startswith("50") and len(code) == 6:
            condition, position, length = "control", int(code[2:4]), int(code[4:6])
        elif code.startswith("60") and len(code) == 7:
            condition = "memory"
            position, length = int(code[2:4]), int(code[4:6])
        else:
            continue
        rows.append(
            {
                "subject": subject_dir.name,
                "task": "memory",
                "condition": condition,
                "workload_level": length,
                "digit_position": position,
                "onset": float(event.timestamp) - origin,
                "duration": 4.0,
            }
        )
    if not rows:
        raise ValueError(f"No pupil digit events for {subject_dir.name}")
    return pd.DataFrame(rows)


def eye_streams(folder, path, sensors):
    anchors, onsets = pupil_clock(folder)
    columns = [
        "pupil_timestamp",
        "gaze_timestamp",
        "diameter_3d",
        "confidence",
        "blink",
        "gaze_norm_pos_x",
        "gaze_norm_pos_y",
        "eye_id",
    ]
    # Some TSVs exceed 2 GB. Bound parser memory, retaining only numeric sensor fields.
    chunks = pd.read_csv(path, sep="\t", usecols=columns, na_values="n/a", chunksize=50000)
    data = pd.concat(chunks, ignore_index=True)
    streams = {}
    for name, stamp, fields in (
        ("pupil", "pupil_timestamp", ["diameter_3d", "confidence", "blink", "eye_id"]),
        ("gaze", "gaze_timestamp", ["gaze_norm_pos_x", "gaze_norm_pos_y"]),
    ):
        if name not in sensors:
            continue
        selected = data.dropna(subset=[stamp])
        t = pupil_relative_seconds(selected[stamp], anchors, onsets)
        order = np.argsort(t)
        streams[name] = (t[order], selected[fields].to_numpy(float)[order], 120, fields)
    return streams


def eye_features(name, t, values, duration):
    if len(t) < 2 or np.ptp(t) < duration * 0.8:
        raise ValueError("Incomplete eye tracking")
    if name == "gaze":
        valid = values[np.isfinite(values).all(axis=1)]
        if len(valid) < 0.5 * len(t):
            raise ValueError("Insufficient valid gaze")
        return dict(
            gaze_dispersion=np.linalg.norm(valid.std(axis=0)),
            gaze_x_mean=valid[:, 0].mean(),
            gaze_y_mean=valid[:, 1].mean(),
        )
    diameter, confidence, blink, eye = values.T
    good = (confidence > 0.6) & (diameter > 0) & (blink != 1) & np.isfinite(diameter)
    stats = []
    for side in (0, 1):
        mask = good & (eye == side)
        if mask.sum() >= duration * 60 and np.ptp(t[mask]) >= 0.8 * duration:
            stats.append(
                [
                    diameter[mask].mean(),
                    diameter[mask].std(),
                    np.polyfit(t[mask] - t[0], diameter[mask], 1)[0],
                ]
            )
    if not stats:
        raise ValueError("Insufficient confident pupil samples")
    mean, sd, slope = np.mean(stats, axis=0)
    times = t[blink == 1]
    count = int(len(times) > 0) + np.sum(np.diff(times) > 0.1)
    return dict(
        pupil_mean_mm=mean, pupil_sd_mm=sd, pupil_slope_mm_s=slope, pupil_blinks_min=count * 60 / duration
    )
