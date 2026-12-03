"""Prepared feature tables with explicit metadata and feature definitions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED = {"dataset", "subject", "session", "recording_id", "task", "condition",
            "label", "label_source", "sample_id", "start", "duration"}
SIGNAL_COLUMNS = {"eeg_signal", "eeg_sfreq", "eeg_channels"}


def validate_table(data, features):
    missing = REQUIRED - set(data.columns)
    if missing or data.empty:
        raise ValueError(f"Empty table or missing metadata: {sorted(missing)}")
    if data[list(REQUIRED)].isna().any().any():
        raise ValueError("Required metadata contain missing values")
    if data.sample_id.duplicated().any() or not set(data.label).issubset({0, 1}):
        raise ValueError("Duplicate sample IDs or nonbinary targets")
    if (data.duration < 4).any() or not np.isfinite(data[["start", "duration"]]).all().all():
        raise ValueError("Invalid window boundaries")
    if not features or set(features) - set(data.columns):
        raise ValueError("Missing or empty feature definitions")
    if set(features) & (REQUIRED | SIGNAL_COLUMNS):
        raise ValueError("Metadata cannot be predictor features")
    for feature in features:
        pd.to_numeric(data[feature], errors="raise")


def load_table(path):
    path = Path(path).expanduser().resolve()
    data = pd.read_csv(path, dtype={"subject": str, "session": str})
    if "eeg_signal" in data:
        data["eeg_signal"] = [str((path.parent / value).resolve()) for value in data.eeg_signal]
    schema = json.loads(path.with_suffix(".json").read_text())
    validate_table(data, schema["features"])
    for name in ("subject", "recording_id", "sample_id"):
        # Idempotent namespacing supports prepared tables copied between repos.
        data[name] = [value if str(value).startswith(f"{dataset}:") else f"{dataset}:{value}"
                      for dataset, value in zip(data.dataset, data[name])]
    return data, schema


def save_table(data, path, feature_version, parameters):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    features = [name for name in data if name.startswith(("eeg_", "ppg_", "red_", "imu_"))
                and name not in SIGNAL_COLUMNS]
    validate_table(data, features)
    data.to_csv(path, index=False)
    path.with_suffix(".json").write_text(json.dumps({
        "feature_version": feature_version, "features": features,
        "parameters": parameters,
    }, indent=2) + "\n")


class EEGWindowDataset:
    """Load prepared voltage arrays lazily and apply training-channel statistics."""

    def __init__(self, data, mean, scale):
        self.data = data.reset_index(drop=True)
        self.mean, self.scale = mean, scale

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        import torch
        row = self.data.iloc[index]
        values = np.load(row.eeg_signal)
        x = ((values - self.mean[:, None]) / self.scale[:, None]).astype(np.float32)
        return torch.from_numpy(x[None]), torch.tensor(int(row.label), dtype=torch.long)
