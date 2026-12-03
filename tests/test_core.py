import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))

import numpy as np
import pandas as pd
import pytest

from capture_reference import capture
from datasets.splits import make_folds
from preprocessing.features import eeg_features, interval_features
from preprocessing.windows import window_starts, continuous_runs, valid_eeg_slice
from trainer import fit_classifier
from evaluator import predict_ds003838_probabilities
from evaluator import smooth_probabilities


def table():
    random = np.random.default_rng(42)
    return pd.DataFrame([
        {"dataset": f"d{s%2}", "subject": f"s{s}", "task": f"t{task}",
         "sample_id": f"{s}_{task}_{label}_{i}", "label": label,
         "eeg_signal_db": random.normal() + label, "eeg_other_db": random.normal()}
        for s in range(6) for task in range(3) for label in (0, 1) for i in range(6)])


def test_reference_numerical_parity():
    path = Path(__file__).parent / "reference.json"
    assert path.exists(), "Capture original references before running parity tests"
    expected, actual = json.loads(path.read_text()), capture(migrated=True)
    assert expected.keys() == actual.keys()
    for name in expected:
        if isinstance(expected[name], dict):
            assert expected[name].keys() == actual[name].keys()
            for feature in expected[name]:
                np.testing.assert_allclose(actual[name][feature], expected[name][feature],
                                           rtol=1e-7, atol=1e-9, equal_nan=True)
        else:
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-7, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("protocol", ["subject", "task", "task_subject", "dataset"])
def test_group_isolation(protocol):
    data = table()
    for _, train, test in make_folds(data, protocol):
        a, b = data.iloc[train], data.iloc[test]
        assert not set(a.sample_id) & set(b.sample_id)
        if protocol in ("subject", "task_subject"):
            assert not set(a.subject) & set(b.subject)
        if protocol in ("task", "task_subject"):
            assert not set(a.task) & set(b.task)
        if protocol == "dataset":
            assert not set(a.dataset) & set(b.dataset)


def test_training_does_not_use_test_values():
    data = table()
    training = data[data.subject != "s0"].reset_index(drop=True)
    config = {"quick": True, "inner_folds": 3}
    fitted = fit_classifier(training, ("eeg_signal_db", "eeg_other_db"), config)
    mean = fitted["preprocessing"]["scaler"].mean_.copy()
    test = data[data.subject == "s0"].copy()
    test["eeg_signal_db"] = 1e8
    p = predict_ds003838_probabilities(test, fitted)
    assert p.shape == (len(test), 2)
    np.testing.assert_array_equal(mean, fitted["preprocessing"]["scaler"].mean_)
    ids = set(training.sample_id)
    for fold in fitted["inner_folds"]:
        assert set(fold["train_samples"]) <= ids
        assert set(fold["validation_samples"]) <= ids


@pytest.mark.parametrize("duration,stride", [(60, 15), (120, 30)])
def test_long_windows_boundaries(duration, stride):
    np.testing.assert_array_equal(window_starts(10, 10 + 2*duration, duration, stride),
                                  10 + np.arange(5) * stride)
    assert len(window_starts(0, duration-.01, duration, stride)) == 0
    np.testing.assert_array_equal(window_starts(0, duration, duration, stride), [0])


def test_prv_gates_and_known_intervals():
    times = np.arange(0, 120, 1.)
    result = interval_features(times, 120)
    assert result["rate_bpm"] == 60
    assert result["rmssd_ms"] == 0 and result["sdnn_ms"] == 0
    assert "rmssd_ms" not in interval_features(times[:20], 20)
    with pytest.raises(ValueError, match="coverage"):
        interval_features(times[:30], 120)


def test_spectrum_and_timestamp_outages():
    fs = 250
    t = np.arange(60*fs)/fs
    result = eeg_features(np.array([2e-6*np.sin(2*np.pi*6*t)]), fs, ["Fz"])
    assert result["eeg_theta_Fz_db"] == pytest.approx(10*np.log10(2), abs=.01)
    runs = continuous_runs(np.r_[np.arange(10)/fs, 1+np.arange(10)/fs], fs)
    assert runs == [(0, 10), (10, 20)]
    with pytest.raises(ValueError, match="reset"):
        continuous_runs([0, .004, .002], fs)


def test_smoothing_does_not_cross_recordings_or_rejected_gaps():
    data = pd.DataFrame({
        "dataset": ["d"]*5, "subject": ["s"]*5, "recording_id": ["a", "a", "a", "b", "b"],
        "start": [0, 15, 60, 0, 15], "duration": [60]*5,
        "probability": [0., 1., 1., .5, .5]})
    result = smooth_probabilities(data, 60)
    assert result.probability_moving_average.iloc[1] == .5
    assert result.probability_moving_average.iloc[2] == 1.
    assert result.probability_ema.iloc[3] == .5


def test_extended_hf_gate_and_five_minute_comparison():
    from preprocessing.features import ppg_features
    from validate_prv_duration import compare
    fs = 200
    t = np.arange(300*fs)/fs
    signal = np.sin(2*np.pi*1.2*t)
    short = ppg_features(signal[:60*fs], fs, 60, extended=True)
    long = ppg_features(signal[:120*fs], fs, 120, extended=True)
    assert "hf_power_ms2" not in short and "hf_power_ms2" in long
    agreement = compare(signal[None], fs, ["participant"])
    assert set(agreement.duration) == {60, 120}
    assert agreement.status.eq("ok").all()


def test_macro_f1_averages_both_classes():
    from evaluator import participant_metrics
    data = pd.DataFrame({"fold": ["f"]*4, "dataset": ["d"]*4, "subject": ["s"]*4,
                         "task": ["t"]*4, "label": [0, 0, 0, 1], "probability": [0.]*4})
    assert participant_metrics(data).macro_f1.iloc[0] == pytest.approx(3/7)
    from evaluator import participant_bootstrap
    mean, low, high = participant_bootstrap([.75])
    assert mean == .75 and np.isnan(low) and np.isnan(high)
