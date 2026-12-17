"""Regression checks for matched feature and participant comparisons."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from datasets.dataset import read_experiment
from datasets.splits import reserve_baselines
from examples.make_synthetic import workload_table
from experiments import tuning_folds
from main import main
from preprocessing.features import sensor_features
from preprocessing.personalization import (
    References,
    _ridge,
    continual,
    personalize,
    predicted_moments,
)
from preprocessing.representations import wavelet


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["main.py", *map(str, args)])
    main()


@pytest.fixture
def demo(tmp_path):
    data = workload_table()
    data["duration"] = 10
    data["start"] = data.start / 15 * 5
    data["interval_end"] = 35
    data["eeg_fourier_theta_Fz"] = data.eeg_theta_Fz_db * 2
    data["eeg_wavelet_d4_Fz"] = data.eeg_theta_Fz_db**2
    data["eeg_wavelet_d3_Fz"] = data.ppg_rate_bpm / 10
    path = tmp_path / "features.csv"
    data.to_csv(path, index=False)
    path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                feature_version="window_v2",
                features=[c for c in data if c.startswith(("eeg_", "ppg_"))],
                parameters={"synthetic": True},
            )
        )
    )
    return path


@pytest.mark.parametrize("rate", [128, 250, 512, 1024])
def test_known_bands_and_unchanged_standard_features(rate):
    t = np.arange(4 * rate) / rate
    x = np.sin(2 * np.pi * 10 * t)[:, None] * 1e-6
    standard = sensor_features("eeg", x, rate, 4, ["Fz"])
    values = sensor_features("eeg", x, rate, 4, ["Fz"], ["standard", "fourier", "wavelet"])
    assert {k: values[k] for k in standard} == standard
    assert len(values) == len(standard) + 11
    for prefix, expected in (("eeg_wavelet_", "d3"), ("eeg_fourier_", "alpha")):
        assert max((k for k in values if k.startswith(prefix)), key=values.get) == prefix + expected + "_Fz"
    assert values["eeg_fourier_alpha_Fz"] == pytest.approx(0.5, abs=0.03)
    with pytest.raises(ValueError, match="short"):
        wavelet(np.zeros((1, 64)), ["Fz"])


def test_raw_preset_cache_and_families(tmp_path, monkeypatch):
    import prepare_datasets.windows as prep

    path = tmp_path / "recording"
    path.touch()
    monkeypatch.setattr(prep, "recordings", lambda *args: [("P01", "1", "x", "low", path, "")])
    t = np.arange(256 * 8) / 256
    x = np.sin(2 * np.pi * 6 * t)[:, None] * 1e-6
    monkeypatch.setattr(prep, "load_recording", lambda *a: ({"eeg": (t, x, 256, ["Fz"])}, [(0, 8, "low")]))
    out = tmp_path / "prepared"
    args = ["prepare", "--input", tmp_path, "--dataset", "hal", "--output", out, "--eeg-comparison"]
    cli(monkeypatch, *args)
    data, schema = read_experiment(out)
    assert set(data.start) == {0, 2, 4}
    assert schema["families"]["eeg_wavelet_d4_Fz"] == "eeg_wavelet_d4"
    assert "PyWavelets" in schema["packages"] and schema["comparison"]["sample_rate_hz"] == 128
    assert schema["comparison"]["wavelet"]["mode"] == "periodization"
    cli(monkeypatch, *args)
    assert json.loads((out / "audit.json").read_text())[0]["reused"]
    with pytest.raises(FileExistsError, match="settings changed"):
        cli(monkeypatch, *args, "--representations", "fourier")


def test_channel_energy_conservation():
    x = np.random.default_rng(42).normal(size=(2, 512))
    values = wavelet(x, ["Fz", "Cz"])
    for channel, row in zip(["Fz", "Cz"], x):
        assert sum(v for k, v in values.items() if k.endswith(channel)) == pytest.approx(row @ row)


def test_rejected_windows_consume_baseline_and_shared_rest_is_excluded(demo):
    data, _ = read_experiment(demo)
    for duration in (10, 15):
        reasons = []
        frame, reference = reserve_baselines(data, data.start.gt(0), "cross-subject", duration, reasons)
        assert frame.empty and reference.empty and len(reasons) == 8
    data = data[data.session.ne("visit2")]
    reasons = []
    frame, _ = reserve_baselines(data, data.start.ge(0), "cross-task", 15, reasons)
    assert frame.empty and all("independent rest" in row["reason"] for row in reasons)
    data = data[data.level.ne("rest")]
    frame, _ = reserve_baselines(data, data.start.ge(0), "cross-subject", 15, [])
    assert frame.empty


def test_subject_rest_calibration_isolation_and_paired_deltas(demo, tmp_path, monkeypatch):
    out = tmp_path / "calibrated"
    cli(
        monkeypatch,
        "run",
        "--data",
        demo,
        "--output",
        out,
        "--protocol",
        "subject-calibration",
        "--calibration-seconds",
        10,
        15,
        "--target",
        "rest-high",
        "--baseline-seconds",
        15,
        "--personalization",
        "none",
        "blc",
        "blcpred",
        "continual",
        "personal",
        "blaug",
        "--representations",
        "fourier",
        "wavelet",
        "fusion",
        "--max-folds",
        1,
        "--models",
        "ridge",
    )
    data = pd.read_csv(demo).set_index("sample_id")
    splits = json.loads((out / "splits.json").read_text())
    assert len(splits) == 3
    for split in splits:
        assert split["test"] == splits[0]["test"]
        reference = data.loc[split["target_baseline"] + split["source_baseline"]]
        assert len(reference) == 16
        assert (reference.start + reference.duration <= 15).all()
        other = data.loc[split["source"] + split["calibration"] + split["test"]]
        assert (other[other.recording_id.isin(reference.recording_id)].start >= 15).all()
        if split["seconds"]:
            labelled = data.loc[split["calibration"]]
            assert labelled.query('level == "rest"').start.min() == 15
            for row in labelled.itertuples():
                test = data.loc[split["test"]]
                assert (test[test.recording_id.eq(row.recording_id)].start >= row.start + row.duration).all()
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary.personalization) == {"none", "blc", "blaug", "blcpred", "continual"}
    assert set(pd.read_csv(out / "retrospective.csv").personalization) == {"personal"}
    assert len(summary) == 45
    assert summary.query("seconds > 0").delta.notna().all()
    assert summary.query("representation == 'wavelet'").fourier_delta.notna().all()
    assert summary.query("personalization != 'none'").personalization_delta.notna().all()
    assert (
        summary.query("representation == 'fusion' and personalization == 'blaug'").feature_count.eq(9).all()
    )
    assert (summary[["training_seconds", "prediction_seconds"]] > 0).all().all()
    pred = pd.read_csv(out / "predictions.csv")
    assert pred.sample_id.value_counts().eq(54).all()


def test_task_calibration_independent_references_and_modalities(demo, tmp_path, monkeypatch):
    out = tmp_path / "task"
    cli(
        monkeypatch,
        "run",
        "--data",
        demo,
        "--output",
        out,
        "--protocol",
        "task-calibration",
        "--calibration-seconds",
        10,
        "--target",
        "low-high",
        "rest-high",
        "--baseline-seconds",
        15,
        "--personalization",
        "blc",
        "--representations",
        "wavelet",
        "--modalities",
        "ppg",
        "eeg+ppg",
        "--max-folds",
        1,
        "--models",
        "ridge",
    )
    data = pd.read_csv(demo).set_index("sample_id")
    splits = json.loads((out / "splits.json").read_text())
    assert {s["adaptation"] for s in splits} == {"zero-shot", "individual", "pooled"}
    for s in splits:
        source = data.loc[s["source_baseline"] + s["source"]]
        held = data.loc[s["target_baseline"] + s["calibration"] + s["test"]]
        assert set(source.recording_id).isdisjoint(held.recording_id)
        assert len(s["target_baseline"]) == (2 if s["adaptation"] == "individual" else 16)
        if s["target"] == "low-high":
            assert "rest" not in set(data.loc[s["test"]].level)
    assert set(pd.read_csv(out / "summary.csv").representation) == {"non-eeg", "wavelet"}


def test_batched_ridge_matches_sklearn():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, 4, 12, 2))
    y[..., 1] = np.abs(y[..., 1]) + 1
    q = x[:, :3]
    result = _ridge(x, y, q)
    for i in range(len(x)):
        scale = StandardScaler().fit(x[i])
        expected = Ridge().fit(scale.transform(x[i]), y[i]).predict(scale.transform(q[i]))
        np.testing.assert_allclose(result[i], expected)


def test_cross_fitting_and_inner_validation_isolation(demo):
    data, _ = read_experiment(demo)
    data, reserved = reserve_baselines(data, data.start.ge(0), "cross-subject", 15, [])
    source = data[data.subject.ne("synthetic:s0") & data.level.ne("rest")].copy()
    target = data[data.subject.eq("synthetic:s0") & data.level.ne("rest")].copy()
    refs = References.for_fold(reserved, source, target)
    columns = ["eeg_theta_Fz_db"]

    def run():
        return personalize(source, source.iloc[:0], target, refs, columns, "blcpred", 42)

    a, b, _ = run()
    target.loc[target.index[-1], columns] = 99999
    a2, b2, _ = run()
    pd.testing.assert_frame_equal(a, a2)
    pd.testing.assert_frame_equal(b.iloc[:-1], b2.iloc[:-1])
    moments, _ = predicted_moments(source, refs, columns, 42)
    person = "synthetic:s1"
    source.loc[source.subject.eq(person), columns] = -9999
    changed, _ = predicted_moments(source, refs, columns, 42)
    pd.testing.assert_series_equal(moments[0].loc[person], changed[0].loc[person])
    inner, valid = tuning_folds(source, a, refs, columns, "blcpred", 42)[0]
    source.loc[valid.index, columns] = 99999
    repeat, _ = tuning_folds(source, a, refs, columns, "blcpred", 42)[0]
    pd.testing.assert_frame_equal(inner, repeat)


def test_continual_predicts_before_update_and_reorders(demo):
    data, _ = read_experiment(demo)
    person = data[data.subject.eq("synthetic:s0")]
    baseline = person[person.level.eq("rest")].iloc[:2]
    rows = person[person.level.eq("low")].iloc[:6].copy()
    col = "eeg_theta_Fz_db"
    actual = continual(rows.sample(frac=1, random_state=1), baseline, [col]).sort_index()
    expected = (rows[col].iloc[0] - baseline[col].mean()) / baseline[col].std(ddof=0)
    assert actual[col].iloc[0] == pytest.approx(expected)
    rows.loc[rows.index[-1], col] = 1e6
    repeat = continual(rows, baseline, [col])
    np.testing.assert_allclose(actual[col].iloc[:-1], repeat[col].iloc[:-1])


def test_explore_predicted_tuning_ablation_and_replay(demo, tmp_path, monkeypatch):
    args = [
        "explore",
        "--data",
        demo,
        "--representations",
        "wavelet",
        "--personalization",
        "blcpred",
        "--baseline-seconds",
        15,
        "--max-folds",
        1,
        "--models",
        "ridge",
        "--tune",
        "--analysis",
        "ablation",
        "univariate",
        "top-k",
        "--top-k",
        1,
    ]
    cli(monkeypatch, *args, "--output", tmp_path / "a")
    cli(monkeypatch, "explore", "--config", tmp_path / "a/config.json", "--output", tmp_path / "b")
    assert (tmp_path / "a/predictions.csv").read_bytes() == (tmp_path / "b/predictions.csv").read_bytes()
    metrics = pd.read_csv(tmp_path / "a/participant_metrics.csv")
    assert {"all", "top-1", "without-eeg_wavelet_d4", "only-eeg_wavelet_d3_Fz"} <= set(metrics.subset)
