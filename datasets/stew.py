from __future__ import annotations
from pathlib import Path
from typing import Any
from datasets.cog import COG_COLUMNS
import numpy as np
import pandas as pd
import mne
import re


STEW_CHANNELS = (
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
)
STEW_CONDITIONS = (("lo", "eyes-open-rest"), ("hi", "multitasking"))
STEW_SFREQ = 128.0
STEW_COLUMNS = (*COG_COLUMNS, "workload_rating")
def load_stew_raw(row: pd.Series):
    """Read one STEW text recording into a 14-channel MNE Raw object."""
    path = Path(row["eeg_path"])
    if not path.is_file():
        raise FileNotFoundError(f"STEW EEG recording not found: {path}")
    try:
        samples = np.loadtxt(path, dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"Could not parse STEW EEG recording {path}: {exc}") from exc
    if samples.ndim != 2 or samples.shape[1] != len(STEW_CHANNELS):
        raise ValueError(
            f"Expected 14 EEG columns in {path}, got shape {samples.shape}"
        )
    if not np.isfinite(samples).all():
        raise ValueError(f"STEW EEG recording contains non-finite samples: {path}")

    info = mne.create_info(STEW_CHANNELS, STEW_SFREQ, ch_types="eeg")
    return mne.io.RawArray(samples.T * 1e-6, info, verbose="ERROR")


def load_stew_dset(m_dir, preload: bool = False) -> pd.DataFrame:
    """Index STEW rest and SIMKAP recordings without loading samples by default.

    The ``lo`` and ``hi`` filename suffixes identify the rest and task phases,
    not the subject's rating-based workload class. Three subjects have EEG but
    no rating; their recordings remain in the table with missing labels.
    """
    root = Path(m_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"STEW directory not found: {root}")
    ratings_path = root / "ratings.txt"
    if not ratings_path.is_file():
        raise FileNotFoundError(f"STEW ratings file not found: {ratings_path}")

    ratings_table = pd.read_csv(
        ratings_path,
        header=None,
        names=("subject", "lo", "hi"),
        skipinitialspace=True,
    )
    if ratings_table.empty or ratings_table.isna().any().any():
        raise ValueError(f"Missing or malformed STEW ratings in {ratings_path}")
    if ratings_table["subject"].duplicated().any():
        raise ValueError(f"Duplicate STEW subject ratings in {ratings_path}")
    for column in ("subject", "lo", "hi"):
        values = pd.to_numeric(ratings_table[column], errors="raise")
        if (values != values.astype(int)).any():
            raise ValueError(f"STEW {column} values must be integers")
        ratings_table[column] = values.astype(int)
    if not all(ratings_table[column].between(1, 9).all() for column in ("lo", "hi")):
        raise ValueError(f"STEW workload ratings must be between 1 and 9: {ratings_path}")
    ratings = ratings_table.set_index("subject")[["lo", "hi"]].to_dict("index")

    subjects: set[int] = set()
    for path in root.glob("sub*_*.txt"):
        match = re.fullmatch(r"sub(\d{2})_(lo|hi)\.txt", path.name)
        if match is None:
            raise ValueError(f"Unexpected STEW recording filename: {path}")
        subjects.add(int(match.group(1)))
    if not subjects:
        raise FileNotFoundError(f"No STEW EEG recordings found in: {root}")
    unknown_ratings = set(ratings) - subjects
    if unknown_ratings:
        raise ValueError(f"STEW ratings lack EEG recordings for subjects: {sorted(unknown_ratings)}")

    rows: list[dict[str, Any]] = []
    for subject in sorted(subjects):
        for suffix, condition in STEW_CONDITIONS:
            eeg_path = root / f"sub{subject:02d}_{suffix}.txt"
            if not eeg_path.is_file():
                raise FileNotFoundError(f"STEW EEG recording not found: {eeg_path}")
            rating = ratings.get(subject, {}).get(suffix)
            rows.append(
                {
                    "dataset": "STEW",
                    "subject": f"sub{subject:02d}",
                    "session": "ses-1",
                    "task": "simkap",
                    "condition": condition,
                    "workload_level": (rating - 1) // 3 if rating is not None else None,
                    "sfreq": STEW_SFREQ,
                    "eeg": None,
                    "behavioral": None,
                    "eeg_path": str(eeg_path),
                    "behavioral_path": str(ratings_path),
                    "workload_rating": rating,
                }
            )

    dataframe = pd.DataFrame(rows, columns=STEW_COLUMNS)
    dataframe["workload_level"] = dataframe["workload_level"].astype("Int64")
    dataframe["workload_rating"] = dataframe["workload_rating"].astype("Int64")
    if preload:
        dataframe["eeg"] = [load_stew_raw(row) for _, row in dataframe.iterrows()]
    return dataframe


