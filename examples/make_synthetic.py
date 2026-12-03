"""Create a small deterministic fixture, not research performance evidence."""

import argparse
from pathlib import Path
import sys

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
                    rows.append({
                        "dataset": "synthetic", "subject": f"synthetic:s{subject}",
                        "session": "session", "task": task, "condition": str(label),
                        "label": label, "label_source": "synthetic",
                        "recording_id": recording, "sample_id": f"{recording}:{window}",
                        "start": window * 15., "duration": 60.,
                        "eeg_theta_Fz_db": rng.normal() + label,
                        "ppg_rate_bpm": rng.normal(70, 3) + label * 3,
                        "ppg_rmssd_ms": rng.uniform(15, 40) - label * 2,
                    })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    save_table(make_table(), args.output, "shared_offline_v1", {"synthetic": True})
