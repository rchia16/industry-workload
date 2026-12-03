from __future__ import annotations
from pathlib import Path
from typing import Any
from datasets.cog import COG_COLUMNS
import numpy as np
import pandas as pd
import mne
from zipfile import ZipFile
from preprocessing.eeg import RecordingQualityError


UNIVE_CHANNELS = ("TP9", "AF7", "AF8", "TP10")
# Source folder, task, condition, workload level. The source spells arithmetic
# "arithmetix"; keep that spelling only at the archive boundary.
UNIVE_RECORDINGS = (
    ("relaxation_video", "resting-state", "relaxation-video", None),
    ("eye_closing", "resting-state", "eyes-closed", None),
    ("arithmetix_easy", "arithmetic", "easy", 0),
    ("arithmetix_hard", "arithmetic", "hard", 2),
    ("sudoku_easy", "sudoku", "easy", 0),
    ("sudoku_hard", "sudoku", "hard", 2),
    ("n_back_easy", "n-back", "easy", 0),
    ("n_back_hard", "n-back", "hard", 2),
    ("stroop_easy", "stroop", "easy", 0),
    ("stroop_hard", "stroop", "hard", 2),
)
UNIVE_COLUMNS = (*COG_COLUMNS, "archive_path", "member_prefix")
UNIVE_SFREQ = 256.0

def load_unive_raw(row: pd.Series):
    """Read one task-split Muse recording from a UNIVE archive into MNE.

    The labeled Series contain raw microvolt values indexed by the original
    256 Hz sample numbers. Short missing spans are interpolated; longer spans
    are also filled so MNE can filter the signal, but are marked BAD with a
    one-second margin so they never become training or analysis epochs.
    """
    archive_path = Path(row["archive_path"])
    prefix = str(row["member_prefix"])
    channels = []
    indices = []
    with ZipFile(archive_path) as archive:
        for name in UNIVE_CHANNELS:
            member = f"{prefix}/muse_{name}_RAW.pickle"
            try:
                with archive.open(member) as stream:
                    series = pd.read_pickle(stream)
            except KeyError as exc:
                raise FileNotFoundError(
                    f"UNIVE EEG channel not found: {archive_path}::{member}"
                ) from exc
            if not isinstance(series, pd.Series):
                raise ValueError(f"Expected a pandas Series in {member}")
            if not pd.api.types.is_integer_dtype(series.index.dtype):
                raise RecordingQualityError(
                    "loading", f"non-integer EEG sample index in {member}"
                )
            try:
                index = series.index.to_numpy(dtype=np.int64)
                values = series.to_numpy(dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise RecordingQualityError(
                    "loading", f"non-numeric EEG or sample index in {member}"
                ) from exc
            if len(index) < 2 or len(index) != len(values):
                raise RecordingQualityError(
                    "loading", f"empty or mismatched EEG samples in {member}"
                )
            if not np.isfinite(values).all():
                raise RecordingQualityError(
                    "loading", f"non-finite EEG samples in {member}"
                )
            differences = np.diff(index)
            if np.any(differences <= 0):
                raise RecordingQualityError(
                    "loading", f"EEG sample indices are not strictly increasing in {member}"
                )
            span = int(index[-1] - index[0] + 1)
            if span > 2 * len(index):
                raise RecordingQualityError(
                    "loading", f"more than half the EEG sample timeline is missing in {member}"
                )
            indices.append(index)
            channels.append(values)

    first = max(int(index[0]) for index in indices)
    last = min(int(index[-1]) for index in indices)
    if last - first + 1 < int(UNIVE_SFREQ * 4):
        raise RecordingQualityError(
            "loading", f"fewer than four seconds overlap across EEG channels in {prefix}"
        )
    timeline = np.arange(first, last + 1)
    data = np.array(
        [np.interp(timeline, index, values) for index, values in zip(indices, channels)]
    ) * 1e-6
    info = mne.create_info(list(UNIVE_CHANNELS), UNIVE_SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")

    gaps = []
    duration = len(timeline) / UNIVE_SFREQ
    for index in indices:
        for position in np.flatnonzero(np.diff(index) > 3):
            start = max(0.0, (index[position] + 1 - first) / UNIVE_SFREQ - 1.0)
            stop = min(duration, (index[position + 1] - first) / UNIVE_SFREQ + 1.0)
            if stop > start:
                gaps.append((start, stop))
    if gaps:
        merged = []
        for start, stop in sorted(gaps):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
            else:
                merged.append((start, stop))
        raw.set_annotations(
            mne.Annotations(
                [start for start, _ in merged],
                [stop - start for start, stop in merged],
                ["BAD_gap"] * len(merged),
            )
        )
    return raw


def load_unive_dset(m_dir, preload: bool = False) -> pd.DataFrame:
    """Index controlled UNIVE task segments in the two source ZIP archives.

    By default, ``eeg`` is ``None`` and the archive references stay in the
    table. ``load_unive_raw(row)`` materializes one recording at a time;
    ``preload=True`` fills the EEG column for small interactive subsets.
    """
    root = Path(m_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"UNIVE directory not found: {root}")
    archives = sorted(root.glob("UNIVERSE_*.zip"))
    if not archives:
        raise FileNotFoundError(f"No UNIVE ZIP archives found in: {root}")

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for archive_path in archives:
        with ZipFile(archive_path) as archive:
            members = set(archive.namelist())
            subjects = set()
            for name in members:
                parts = name.split("/")
                if len(parts) > 2 and parts[0] == "UNIVERSE" and parts[1].startswith("UN_"):
                    subjects.add(parts[1])
            subjects = sorted(subjects)
            for subject in subjects:
                for lab in ("Lab1", "Lab2"):
                    base = f"UNIVERSE/{subject}/{lab}"
                    label_member = f"{base}/Task_Labels.csv"
                    if label_member not in members:
                        continue
                    with archive.open(label_member) as stream:
                        labels = pd.read_csv(stream)
                    if "Task" not in labels.columns:
                        raise ValueError(
                            f"UNIVE task labels lack Task: {archive_path}::{label_member}"
                        )
                    if labels["Task"].duplicated().any():
                        raise ValueError(
                            f"Duplicate UNIVE task labels: {archive_path}::{label_member}"
                        )
                    behavior = labels.set_index("Task").to_dict(orient="index")
                    for folder, task, condition, workload in UNIVE_RECORDINGS:
                        prefix = f"{base}/Labeled/{folder}"
                        eeg_members = [
                            f"{prefix}/muse_{name}_RAW.pickle"
                            for name in UNIVE_CHANNELS
                        ]
                        if not any(member in members for member in eeg_members):
                            continue
                        key = (subject, lab, folder)
                        if key in seen:
                            raise ValueError(f"Duplicate UNIVE recording across archives: {key}")
                        seen.add(key)
                        if not all(member in members for member in eeg_members):
                            missing = [member for member in eeg_members if member not in members]
                            raise FileNotFoundError(
                                "UNIVE recording has missing EEG channels: "
                                + ", ".join(missing)
                            )
                        label_task = "video_baseline" if folder == "relaxation_video" else folder
                        label = behavior.get(label_task)
                        rows.append(
                            {
                                "dataset": "UNIVE",
                                "subject": subject,
                                "session": lab,
                                "task": task,
                                "condition": condition,
                                "workload_level": workload,
                                "sfreq": UNIVE_SFREQ,
                                "eeg": None,
                                "behavioral": label,
                                "eeg_path": f"{archive_path}::{eeg_members[0]}",
                                "behavioral_path": (
                                    f"{archive_path}::{label_member}"
                                    if label is not None else None
                                ),
                                "archive_path": str(archive_path),
                                "member_prefix": prefix,
                            }
                        )

    if not rows:
        raise FileNotFoundError(f"No controlled UNIVE EEG task segments found in: {root}")
    dataframe = pd.DataFrame(rows, columns=UNIVE_COLUMNS)
    dataframe["workload_level"] = dataframe["workload_level"].astype("Int64")
    if preload:
        dataframe["eeg"] = [load_unive_raw(row) for _, row in dataframe.iterrows()]
    return dataframe


