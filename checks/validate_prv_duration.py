"""Compare nested 60/120s PRV with measured 300s references.

NPZ keys: values [recordings, samples], fs scalar, subjects [recordings].
Do not use subject recordings from the test set to select feature definitions.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from preprocessing.features import ppg_features
from preprocessing.windows import window_starts


def compare(values, fs, subjects, sign=1):
    rows = []
    if len(values) != len(subjects):
        raise ValueError("Need one participant ID per recording")
    for recording, (signal, subject) in enumerate(zip(values, subjects)):
        if len(signal) < round(300*fs):
            raise ValueError("Every reference must contain 300 measured seconds")
        signal = signal[:round(300*fs)]
        reference = ppg_features(signal, fs, 300, sign)
        for duration in (60, 120):
            for start in window_starts(0, 300, duration, duration*.25):
                try:
                    result = ppg_features(signal[round(start*fs):round((start+duration)*fs)],
                                          fs, duration, sign)
                    for feature in ("interval_mean_ms", "rmssd_ms", "sdnn_ms"):
                        rows.append({"subject": str(subject), "recording": recording,
                                     "duration": duration, "start": start, "feature": feature,
                                     "short": result[feature], "reference": reference[feature],
                                     "difference": result[feature]-reference[feature], "status": "ok"})
                except ValueError as error:
                    rows.append({"subject": str(subject), "recording": recording,
                                 "duration": duration, "start": start, "status": str(error)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sign", choices=(-1, 1), type=int, default=1)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        paired = compare(data["values"], float(data["fs"]), data["subjects"], args.sign)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.output_dir / "paired_estimates.csv", index=False)
    # Average nested, overlapping measurements within each participant first.
    valid = paired[paired.status.eq("ok")]
    people = valid.groupby(["subject", "duration", "feature"])[["difference", "short", "reference"]].mean()
    people.to_csv(args.output_dir / "participant_agreement.csv")
    rows = []
    for (duration, feature), group in people.reset_index().groupby(["duration", "feature"]):
        bias = group.difference.mean()
        sd = group.difference.std(ddof=1)
        rows.append({"duration": duration, "feature": feature, "participants": len(group),
                     "bias": bias, "loa_low": bias-1.96*sd, "loa_high": bias+1.96*sd})
    pd.DataFrame(rows).to_csv(args.output_dir / "agreement_summary.csv", index=False)
