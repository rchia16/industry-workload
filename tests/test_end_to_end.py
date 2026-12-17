import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from datasets.dataset import save_table
from examples.make_synthetic import make_table


def test_relocated_training_export_and_replay(tmp_path):
    original = Path(__file__).resolve().parents[1]
    package = tmp_path / "relocated"
    shutil.copytree(original, package, ignore=shutil.ignore_patterns(
        "__pycache__", ".pytest_cache", "checkpoints", "*.joblib", ".git", ".aws", ".agents",
        ".codex", ".venv", "data", "results", "dist"))
    data = tmp_path / "fixture.csv"
    frame = make_table()
    longer = frame.copy()
    longer["duration"] = 120
    longer["sample_id"] += "_120"
    save_table(pd.concat([frame, longer], ignore_index=True), data,
               "shared_offline_v1", {"synthetic": True})
    output = tmp_path / "results"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "inputs": [str(data)], "output_dir": str(output),
        "duration": 60, "modality": "eeg_ppg", "protocol": "subject",
        "model": "logistic_regression", "quick": True, "max_folds": 1,
        "comparison_durations": [60, 120],
    }))
    subprocess.run([sys.executable, "main.py", "--config", str(config)], cwd=package, check=True)
    model = next(output.glob("folds/*/model.joblib"))
    replay = tmp_path / "replay.csv"
    subprocess.run([sys.executable, "predict.py", "--model", str(model),
                    "--input", str(data), "--output", str(replay)], cwd=package, check=True)
    expected = pd.read_csv(output / "predictions.csv").set_index("sample_id")
    actual = pd.read_csv(replay).set_index("sample_id").loc[expected.index]
    np.testing.assert_allclose(actual.probability, expected.probability, rtol=1e-12)
    assert (output / "summary.csv").exists()
    assert (output / "splits.json").exists()
    assert json.loads((output / "resolved_config.json").read_text())["partial_run"]
    subprocess.run([sys.executable, "main.py", "--help"], cwd=package, check=True)


def test_metadata_cannot_be_selected_as_feature(tmp_path):
    from datasets.dataset import validate_table
    with pytest.raises(ValueError, match="Metadata"):
        validate_table(make_table(), ["label"])


@pytest.mark.parametrize("modality", ["ppg", "spo2", "dual_ppg", "eeg_ppg", "ppg_imu"])
def test_legacy_hal_spo2_selection_and_replay(tmp_path, monkeypatch, modality):
    import joblib

    from datasets.dataset import read_experiment
    from main import legacy_experiment
    from predict import main as predict

    frame = make_table()
    frame["dataset"] = "hal"
    frame["red_rate_bpm"] = frame.ppg_rate_bpm
    frame["imu_motion"] = frame.start
    frame["spo2_percent"] = 97 - frame.label + frame.start * 0.001
    frame["spo2_baseline_change_pp"] = frame.spo2_percent - 98
    path = tmp_path / "prepared.csv"
    save_table(frame, path, "shared_offline_v1", {"calibration": "rest"})
    _, schema = read_experiment(path)
    spo2 = {"spo2_percent", "spo2_baseline_change_pp"}
    assert {c for c, family in schema["families"].items() if family == "spo2"} == spo2

    config = tmp_path / "config.json"
    output = tmp_path / modality
    config.write_text(json.dumps(dict(inputs=[str(path)], output_dir=str(output),
                                      modality=modality, duration=60, quick=True, max_folds=1)))
    legacy_experiment(config)
    model = next(output.glob("folds/*/model.joblib"))
    fitted = joblib.load(model)["fitted"]
    selected = set(fitted["selected_features"])
    assert selected & spo2 == (set() if modality == "ppg" else spo2)
    if modality == "spo2":
        assert selected == spo2

    replay = tmp_path / "replay.csv"
    monkeypatch.setattr(sys, "argv", ["predict.py", "--model", str(model), "--input", str(path),
                                     "--output", str(replay)])
    predict()
    expected = pd.read_csv(output / "predictions.csv").set_index("sample_id")
    actual = pd.read_csv(replay).set_index("sample_id").loc[expected.index]
    np.testing.assert_allclose(actual.probability, expected.probability, rtol=1e-12)


def test_historical_cog_training_and_replay(tmp_path):
    import mne
    from preprocessing.epoch_features import STEW_EEG_CHANNELS
    root = Path(__file__).resolve().parents[1]
    fs = 250
    t = np.arange(1000)/fs
    rows = []
    for subject in range(3):
        for task, conditions in (("n-back", ("0-back", "2-back")), ("matb", ("easy", "difficult"))):
            for label, condition in enumerate(conditions):
                values = np.tile((1+label)*1e-6*np.sin(2*np.pi*6*t), (4, 14, 1))
                path = tmp_path / f"s{subject}_{task}_{condition}-epo.fif"
                mne.EpochsArray(values, mne.create_info(STEW_EEG_CHANNELS, fs, "eeg"),
                                verbose="ERROR").save(path, verbose="ERROR")
                rows.append({"subject": f"s{subject}", "session": "session", "task": task,
                             "condition": condition, "epochs_path": path.name})
    manifest = tmp_path / "manifest.pkl"
    pd.DataFrame(rows).to_pickle(manifest)
    config = tmp_path / "cog.json"
    output = tmp_path / "cog"
    config.write_text(json.dumps({"reproduction": "cog_soft_vote", "manifest": str(manifest),
                                  "output_dir": str(output), "smoothing_seconds": 60}))
    subprocess.run([sys.executable, str(root / "main.py"), "--config", str(config)],
                   cwd=root, check=True)
    model = output / "folds/s0/specialists.joblib"
    replay = tmp_path / "cog_replay.csv"
    subprocess.run([sys.executable, str(root / "predict.py"), "--model", str(model),
                    "--input", str(manifest), "--output", str(replay)], cwd=root, check=True)
    expected = pd.read_csv(output / "all_recording_predictions.csv")
    expected = expected[expected.subject == "s0"].set_index("sample_id")
    actual = pd.read_csv(replay).set_index("sample_id").loc[expected.index]
    np.testing.assert_allclose(actual.probability, expected.probability, rtol=1e-12)
    assert "probability_moving_average" in actual
    stew = pd.DataFrame(rows)
    stew = stew[stew.task == "matb"].copy()
    stew["task"] = "simkap"
    stew["condition"] = stew.condition.map({"easy": "eyes-open-rest", "difficult": "multitasking"})
    stew_manifest = tmp_path / "stew.pkl"
    stew.to_pickle(stew_manifest)
    transfer = tmp_path / "transfer"
    transfer_config = tmp_path / "transfer.json"
    transfer_config.write_text(json.dumps({
        "reproduction": "cog_stew_transfer", "cog_manifest": str(manifest),
        "stew_manifest": str(stew_manifest), "output_dir": str(transfer)}))
    subprocess.run([sys.executable, str(root / "main.py"), "--config", str(transfer_config)],
                   cwd=root, check=True)
    result = pd.read_csv(transfer / "predictions.csv")
    assert set(result.dataset) == {"cog", "stew"}
    assert np.isfinite(result.probability).all()
