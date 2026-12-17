from __future__ import annotations

from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

COG_RECORDINGS = (
    ("zeroBACK.set", "n-back", "0-back", 0, "0-Back.mat"),
    ("oneBACK.set", "n-back", "1-back", 1, "1-Back.mat"),
    ("twoBACK.set", "n-back", "2-back", 2, "2-Back.mat"),
    ("MATBeasy.set", "matb", "easy", 0, "MATB_Easy.mat"),
    ("MATBmed.set", "matb", "medium", 1, "MATB_Med.mat"),
    ("MATBdiff.set", "matb", "difficult", 2, "MATB_Diff.mat"),
    ("PVT.set", "pvt", "pvt", None, "PVT.mat"),
    ("Flanker.set", "flanker", "flanker", None, "Flanker.mat"),
    ("RS_Beg_EC.set", "resting-state", "beginning-eyes-closed", None, None),
    ("RS_Beg_EO.set", "resting-state", "beginning-eyes-open", None, None),
    ("RS_End_Ec.set", "resting-state", "end-eyes-closed", None, None),
    ("RS_End_EO.set", "resting-state", "end-eyes-open", None, None),
)

COG_COLUMNS = (
    "dataset",
    "subject",
    "session",
    "task",
    "condition",
    "workload_level",
    "sfreq",
    "eeg",
    "behavioral",
    "eeg_path",
    "behavioral_path",
)

# The EDF files contain these 16 documented scalp derivations followed by 16
# anonymous ``Add_lead`` signals.  Without channel identities or sensor types,
# the anonymous signals cannot be assigned a montage or interpreted reliably.
def load_eeglab(fname, preload: bool = False):
    """Load an EEGLAB ``.set``/``.fdt`` pair with MNE.

    The reader preserves EEGLAB annotations, channel types, and digitized
    electrode coordinates. Data are memory-mapped/lazy by default.
    """
    path = Path(fname).expanduser()
    if path.suffix.lower() != ".set":
        raise ValueError(f"Expected an EEGLAB .set file, got: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"EEGLAB .set file not found: {path}")

    companion = path.with_suffix(".fdt")
    if not companion.is_file():
        raise FileNotFoundError(
            f"EEGLAB data companion not found for {path.name}: {companion}"
        )

    try:
        raw = mne.io.read_raw_eeglab(path, preload=preload, verbose="ERROR")
    except Exception as exc:
        raise ValueError(f"Could not read EEGLAB recording {path}: {exc}") from exc

    channel_types = dict(zip(raw.ch_names, raw.get_channel_types()))
    ecg_updates = {
        name: "ecg"
        for name, channel_type in channel_types.items()
        if name.casefold().startswith("ecg") and channel_type != "ecg"
    }
    if ecg_updates:
        raw.set_channel_types(ecg_updates, on_unit_change="ignore", verbose="ERROR")
    return raw


def _convert_mat_value(value: Any) -> Any:
    """Recursively convert MATLAB containers into ordinary Python objects."""
    if isinstance(value, pd.DataFrame):
        return value

    if isinstance(value, dict):
        return {key: _convert_mat_value(item) for key, item in value.items()}

    if isinstance(value, np.void):
        if value.dtype.names is None:
            return value.item()
        return {
            field: _convert_mat_value(value[field])
            for field in value.dtype.names
        }

    if isinstance(value, np.ndarray):
        if value.dtype.names is not None:
            converted = [_convert_mat_value(item) for item in value.flat]
            if value.size == 1:
                return converted[0]
            result = np.empty(value.shape, dtype=object)
            result.flat[:] = converted
            return result

        if value.dtype == object:
            converted = [_convert_mat_value(item) for item in value.flat]
            if value.size == 1:
                return converted[0]
            result = np.empty(value.shape, dtype=object)
            result.flat[:] = converted
            return np.squeeze(result)

        squeezed = np.squeeze(value)
        if squeezed.ndim == 0:
            return squeezed.item()
        return squeezed

    if isinstance(value, np.generic):
        return value.item()

    return value


def load_mat(fname):
    """Load and simplify a COG-BCI behavioural MATLAB file.

    MATLAB tables decoded by :mod:`matio` remain DataFrames. Singleton
    structured arrays become dictionaries, scalar arrays become Python
    scalars, and trial vectors/numeric matrices remain NumPy arrays.
    """
    import matio
    path = Path(fname).expanduser()
    if path.suffix.lower() != ".mat":
        raise ValueError(f"Expected a MATLAB .mat file, got: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"MATLAB file not found: {path}")

    try:
        loaded = matio.load_from_mat(path)
    except Exception as exc:
        raise ValueError(f"Could not read MATLAB file {path}: {exc}") from exc

    if not isinstance(loaded, dict):
        raise ValueError(
            f"Unsupported MATLAB content in {path}: expected variables dictionary"
        )
    return _convert_mat_value(loaded)


def _directory_sort_key(path: Path) -> tuple[str, int | str]:
    prefix, _, suffix = path.name.rpartition("-")
    try:
        suffix_value: int | str = int(suffix.lstrip("S"))
    except ValueError:
        suffix_value = suffix
    return prefix, suffix_value


def load_cog_dset(m_dir, preload: bool = False) -> pd.DataFrame:
    """Load the COG-BCI dataset as one row per continuous recording.

    Parameters
    ----------
    m_dir : path-like
        COG-BCI root containing ``sub-*`` directories.
    preload : bool
        Whether MNE should load every EEG sample into memory. The default is
        deliberately ``False`` because the complete dataset exceeds 100 hours.
    """
    root = Path(m_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"COG-BCI directory not found: {root}")

    subject_dirs = sorted(
        (path for path in root.glob("sub-*") if path.is_dir()),
        key=_directory_sort_key,
    )
    if not subject_dirs:
        raise FileNotFoundError(f"No COG-BCI subject directories found in: {root}")

    rows: list[dict[str, Any]] = []
    expected_sessions = ("ses-S1", "ses-S2", "ses-S3")

    for subject_dir in subject_dirs:
        for session_name in expected_sessions:
            session_dir = subject_dir / session_name
            if not session_dir.is_dir():
                raise FileNotFoundError(
                    f"Expected COG-BCI session directory not found: {session_dir}"
                )

            eeg_dir = session_dir / "eeg"
            behavioral_dir = session_dir / "behavioral"
            if not eeg_dir.is_dir():
                raise FileNotFoundError(f"EEG directory not found: {eeg_dir}")
            if not behavioral_dir.is_dir():
                raise FileNotFoundError(
                    f"Behavioural directory not found: {behavioral_dir}"
                )

            behavioral_cache: dict[str, Any] = {}
            for _, _, _, _, behavioral_name in COG_RECORDINGS:
                if behavioral_name is None or behavioral_name in behavioral_cache:
                    continue
                behavioral_path = behavioral_dir / behavioral_name
                if not behavioral_path.is_file():
                    raise FileNotFoundError(
                        "Expected COG-BCI behavioural file not found: "
                        f"{behavioral_path}"
                    )
                behavioral_cache[behavioral_name] = load_mat(behavioral_path)

            for eeg_name, task, condition, workload, behavioral_name in COG_RECORDINGS:
                eeg_path = eeg_dir / eeg_name
                raw = load_eeglab(eeg_path, preload=preload)

                behavioral_path = (
                    behavioral_dir / behavioral_name
                    if behavioral_name is not None
                    else None
                )
                rows.append(
                    {
                        "dataset": "COG-BCI",
                        "subject": subject_dir.name,
                        "session": session_name,
                        "task": task,
                        "condition": condition,
                        "workload_level": workload,
                        "sfreq": float(raw.info["sfreq"]),
                        "eeg": raw,
                        "behavioral": (
                            behavioral_cache[behavioral_name]
                            if behavioral_name is not None
                            else None
                        ),
                        "eeg_path": str(eeg_path),
                        "behavioral_path": (
                            str(behavioral_path)
                            if behavioral_path is not None
                            else None
                        ),
                    }
                )

    dataframe = pd.DataFrame(rows, columns=COG_COLUMNS)
    dataframe["workload_level"] = dataframe["workload_level"].astype("Int64")
    return dataframe


def load_epoch_windows(manifest_path, cache_dir, dataset="cog"):
    """Original 70 band-major COG/STEW features, including all COG recordings."""
    from preprocessing.epoch_features import (
        STEW_EEG_CHANNELS,
        _cache_paths,
        _extract_recording_cache,
    )
    manifest_path, cache_dir = Path(manifest_path), Path(cache_dir)
    manifest = pd.read_pickle(manifest_path) if manifest_path.suffix == ".pkl" else pd.read_csv(manifest_path)
    excluded = {f"sub-{i:02d}" for i in (*range(18, 25), 27)}
    if dataset == "cog":
        manifest = manifest[~manifest.subject.isin(excluded)]
    frames = []
    for row in manifest.to_dict("records"):
        path = (manifest_path.parent / row["epochs_path"]).resolve()
        _extract_recording_cache(path, cache_dir, STEW_EEG_CHANNELS)
        _, powers, starts, _ = _cache_paths(path, cache_dir)
        features = np.load(powers).reshape(-1, 70)
        times = np.load(starts)
        identity = f"{row['subject']}__{row['session']}__{row['task']}__{row['condition']}"
        frame = pd.DataFrame(features, columns=[f"feature_{i}" for i in range(70)])
        for key in ("subject", "session", "task", "condition"):
            frame[key] = row[key]
        frame["recording_id"] = identity
        frame["sample_id"] = [f"{identity}__{i}" for i in range(len(times))]
        frame["start"], frame["duration"], frame["dataset"] = times, 4., dataset
        frames.append(frame)
    if not frames:
        raise ValueError("No eligible COG epoch recordings")
    return pd.concat(frames, ignore_index=True)


