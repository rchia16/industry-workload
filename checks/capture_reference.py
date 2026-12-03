"""Capture deterministic numerical references from the original or new repo.

Run from the repository being measured; --migrated selects new import paths.
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
import torch

from datasets.ds003838 import ppg_pulses
from datasets.ds003838_long import eeg_features, ppg_features
from models.eegnet import EEGNet
from trainer import fit_ds003838_classifier, transform_handcrafted


def capture(migrated=False):
    if migrated:
        from preprocessing.ppg_reference import pulse_features, filtered_window, calibrate
        from preprocessing.epoch_features import _extract_recording_cache, _cache_paths, STEW_EEG_CHANNELS
    else:
        from datasets.ppg_stream import pulse_features, filtered_window, calibrate
        from datasets.dataset import _extract_recording_cache, _cache_paths, STEW_EEG_CHANNELS
    output = {}
    fs = 250
    t = np.arange(120 * fs) / fs
    signal = np.sin(2 * np.pi * 1.2 * t) + .2 * np.sin(2 * np.pi * 2.4 * t)
    eeg = np.array([2e-6*np.sin(2*np.pi*6*t)] +
                   [1e-6*np.sin(2*np.pi*10*t)]*5)
    pulses = ppg_pulses(signal, fs)
    for seconds in (20, 60, 120):
        output[f"eeg_{seconds}"] = eeg_features(eeg[:, :seconds*fs], fs, eeg[:, :3*fs])
        output[f"ppg_{seconds}"] = ppg_features(pulses, 0, seconds, 0)
    output["ppg_reference"] = pulse_features(filtered_window(signal[:20*fs], fs)).tolist()
    baseline, sign = calibrate(signal[:60*fs], fs)
    output["calibration"] = baseline.tolist() + [sign]
    random = np.random.default_rng(42)
    frame = pd.DataFrame([
        {"subject": f"s{s}", "label": label,
         "a": random.normal() + label, "b": random.normal() - label}
        for s in range(6) for label in (0, 1) for _ in range(8)])
    fitted = fit_ds003838_classifier(frame, ("a", "b"), "logistic_regression",
                                    3, 42, 1, quick=True, n_classes=2, probabilities=True)
    output["classifier"] = fitted["classifier"].predict_proba(
        transform_handcrafted(frame, fitted["preprocessing"], fitted["k"])).tolist()
    import mne
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        raw = random.normal(size=(4, len(STEW_EEG_CHANNELS), 1000))*1e-6
        epochs = mne.EpochsArray(raw, mne.create_info(STEW_EEG_CHANNELS, 250, "eeg"), verbose="ERROR")
        path = directory / "reference-epo.fif"
        epochs.save(path, verbose="ERROR")
        _extract_recording_cache(path, directory, STEW_EEG_CHANNELS)
        output["cog_epoch_features"] = np.load(_cache_paths(path, directory)[1]).tolist()
    features = random.normal(size=(96, 70))
    windows = pd.DataFrame([
        {"subject": f"s{s}", "task": task, "condition": condition}
        for s in range(6) for task, conditions in (("n-back", ("0-back", "2-back")),
                                                   ("matb", ("easy", "difficult")))
        for condition in conditions for _ in range(4)])
    feature_columns = [f"feature_{i}" for i in range(70)]
    combined = pd.concat([windows, pd.DataFrame(features, columns=feature_columns)], axis=1)
    held_out = windows.subject.eq("s0")
    if migrated:
        from trainer import train_cog_specialists
        specialists = train_cog_specialists(combined[~held_out])
    else:
        from trainer import make_classical_models
        specialists = {}
        for name, task, low, high in (("nback", "n-back", "0-back", "2-back"),
                                      ("matb", "matb", "easy", "difficult")):
            selected = ~held_out & windows.task.eq(task) & windows.condition.isin((low, high))
            model = make_classical_models(42, 1, 2)["logistic_regression"]
            model.fit(features[selected], windows.loc[selected, "condition"].eq(high).astype(int))
            specialists[name] = model
    output["cog_specialists"] = {
        name: model.predict_proba(features[held_out])[:, 1].tolist()
        for name, model in specialists.items()}
    torch.manual_seed(42)
    model = EEGNet(2, n_channels=6)
    model.eval()
    with torch.no_grad():
        output["eegnet"] = model(torch.randn(2, 1, 6, 1000)).tolist()
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migrated", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(capture(args.migrated), indent=2) + "\n")
