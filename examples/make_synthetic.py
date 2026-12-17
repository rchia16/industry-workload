"""Create a small deterministic fixture, not research performance evidence."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from datasets.dataset import save_table


def make_table():
    rng = np.random.default_rng(42)
    rows = []
    for subject in range(8):
        for task in ("task_a", "task_b", "task_c"):
            for label in (0, 1):
                recording = f"synthetic:s{subject}:{task}:{label}"
                for window in range(6):
                    rows.append(
                        {
                            "dataset": "synthetic",
                            "subject": f"synthetic:s{subject}",
                            "session": "session",
                            "task": task,
                            "condition": str(label),
                            "label": label,
                            "label_source": "synthetic",
                            "recording_id": recording,
                            "sample_id": f"{recording}:{window}",
                            "start": window * 15.0,
                            "duration": 60.0,
                            "eeg_theta_Fz_db": rng.normal() + label,
                            "ppg_rate_bpm": rng.normal(70, 3) + label * 3,
                            "ppg_rmssd_ms": rng.uniform(15, 40) - label * 2,
                        }
                    )
    return pd.DataFrame(rows)


def workload_table():
    """Small three-condition fixture with two independent rest visits per person."""
    data = make_table()
    data["level"] = data.label.map({0: "low", 1: "high"})
    rest = data[(data.label == 0) & (data.task != "task_c")].copy()
    rest["session"] = rest.task.map({"task_a": "visit1", "task_b": "visit2"})
    rest["task"] = rest["level"] = rest["condition"] = "rest"
    rest["recording_id"] += "_rest"
    rest["sample_id"] += "_rest"
    table = pd.concat([data, rest], ignore_index=True)
    table["interval_start"] = 0.0
    table["interval_end"] = 135.0
    return table.drop(columns=["label", "label_source"])


def comparison_table():
    """Make small synthetic EEG recordings and extract the real comparison features."""
    from preprocessing.features import sensor_features

    rng = np.random.default_rng(42)
    rows = []
    rate = 128
    time = np.arange(120 * rate) / rate
    for i in range(5):
        person = f"s{i}"
        gain = rng.uniform(0.8, 1.4)
        for session, task in (("1", "task_a"), ("2", "task_b")):
            for level, amplitude in (("rest", 0.6), ("low", 0.85), ("high", 1.0)):
                identity = f"demo:{person}:{session}:{level}"
                x = rng.normal(size=(len(time), 2))
                x[:, 0] += amplitude * np.sin(2 * np.pi * 6 * time)
                x[:, 1] += np.sin(2 * np.pi * 10 * time)
                x *= gain * 1e-6
                for start in range(0, 111, 5):
                    features = sensor_features(
                        "eeg",
                        x[start * rate : (start + 10) * rate],
                        rate,
                        10,
                        ["Fz", "Pz"],
                        ["standard", "fourier", "wavelet"],
                    )
                    rows.append(
                        dict(
                            dataset="synthetic",
                            subject=person,
                            session=session,
                            task="rest" if level == "rest" else task,
                            condition=level,
                            level=level,
                            recording_id=identity,
                            sample_id=f"{identity}:{start}",
                            start=start,
                            duration=10,
                            interval_start=0,
                            interval_end=120,
                            **features,
                        )
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--workload", action="store_true", help="Include rest and calibration intervals")
    mode.add_argument(
        "--comparison",
        action="store_true",
        help="Simulate EEG for the wavelet comparison (requires PyWavelets)",
    )
    args = parser.parse_args()
    if args.workload or args.comparison:
        import json

        args.output.parent.mkdir(parents=True, exist_ok=True)
        data = comparison_table() if args.comparison else workload_table()
        data.to_csv(args.output, index=False)
        args.output.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    feature_version="window_v2",
                    features=[c for c in data if c.startswith(("eeg_", "ppg_"))],
                    parameters=dict(synthetic=True),
                )
            )
        )
        sys.exit(0)
    save_table(make_table(), args.output, "shared_offline_v1", {"synthetic": True})
