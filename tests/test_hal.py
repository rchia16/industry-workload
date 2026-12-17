from argparse import Namespace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from datasets.dataset import read_experiment
from datasets.hal import read_streams, eeg_raw
from main import main
from preprocessing.features import sensor_features
from preprocessing.motion import bounded_samples
from preprocessing.ppg_reference import calculate_spo2
from prepare_datasets.prepare import prepare_hal
from trainer import fit_classifier


def optical_samples(t, ratio):
    # Maxima of 50k and 100k counts, with a known (red AC/DC) / (IR AC/DC).
    pulse = (1 - np.cos(2 * np.pi * t)) / 2
    return np.column_stack([50000 - 1000 * ratio * pulse, 100000 - 2000 * pulse])


def estimate(ratio):
    return -45.060 * ratio**2 + 30.354 * ratio + 94.845


@pytest.mark.parametrize("fs", [25, 64, 200])
def test_spo2_preserves_dc_and_uses_interior_peaks(fs):
    raw = optical_samples(np.arange(4 * fs) / fs, 0.6)
    assert calculate_spo2(raw, fs) == pytest.approx(estimate(0.6))
    assert calculate_spo2(raw * [2, 0.5], fs) == pytest.approx(estimate(0.6))
    assert np.isnan(calculate_spo2(raw - raw.mean(axis=0), fs))
    assert np.isnan(calculate_spo2(raw[:3], fs))
    assert np.isnan(calculate_spo2(optical_samples(np.arange(4 * fs) / fs, 2), fs))
    raw[0, 0] = np.nan
    assert np.isnan(calculate_spo2(raw, fs))
    with pytest.raises(ValueError, match="paired"):
        calculate_spo2(raw[:, :1], fs)


def test_invalid_ratio_does_not_disable_single_wavelength_features():
    fs = 100
    raw = optical_samples(np.arange(20 * fs) / fs, 2)
    with pytest.raises(ValueError, match="pulse ratios"):
        sensor_features("spo2", raw, fs, 20, ["red", "ir"])
    for i, sensor in enumerate(("red", "ppg")):
        features = sensor_features(sensor, raw[:, [i]], fs, 20, [sensor])
        assert features[sensor + "_rate_bpm"] == pytest.approx(60)
        assert all(key.startswith(sensor + "_") for key in features)


def test_unavailable_rest_change_is_excluded_from_legacy_fit():
    from examples.make_synthetic import make_table

    frame = make_table()
    frame["spo2_percent"] = 98 - frame.label
    frame["spo2_baseline_change_pp"] = np.nan
    fitted = fit_classifier(frame, ("spo2_percent", "spo2_baseline_change_pp"), {"quick": True})
    assert fitted["selected_features"] == ["spo2_percent"]
    assert fitted["k"] == 1
    with pytest.raises(ValueError, match="No usable training features"):
        fit_classifier(frame, ("spo2_baseline_change_pp",), {"quick": True})


def stream(kind, labels, units, values, fs=250):
    return {"info": {"type": [kind], "nominal_srate": [str(fs)],
                     "desc": [{"channels": [{"channel": [
                         {"label": [label], "unit": [unit]} for label, unit in zip(labels, units)
                     ]}]}]},
            "time_series": values, "time_stamps": np.arange(len(values))/fs}


def test_named_eeg_units_and_ambiguous_streams(monkeypatch):
    eeg = stream("EEG", ["Fz", "Pz"], ["uV", "uV"], np.ones((100, 2))*10)
    ppg = stream("PPG", ["red", "ir"], ["counts"]*2, np.ones((100, 2)))
    marker = {"info": {"type": ["Markers"]}, "time_stamps": [],
              "time_series": []}
    metadata = [{"type": name, "name": name if name != "Markers" else "nBack",
                 "stream_id": index} for index, name in enumerate(("EEG", "PPG", "Markers"))]
    fake = SimpleNamespace(resolve_streams=lambda path: metadata,
                           load_xdf=lambda *a, **kw: ([eeg, ppg, marker], {}))
    monkeypatch.setitem(sys.modules, "pyxdf", fake)
    result, _ = read_streams("fixture.xdf")
    np.testing.assert_allclose(result["eeg"]["values"], 10e-6)
    eeg["info"]["desc"][0]["channels"][0]["channel"][0]["unit"] = ["unknown"]
    with pytest.raises(ValueError, match="units"):
        read_streams("fixture.xdf")
    metadata.append(metadata[0])
    with pytest.raises(ValueError, match="Expected one eeg"):
        read_streams("fixture.xdf")


def test_eeg_montage_and_window_gaps():
    t = np.arange(2500)/250
    signal = {"values": np.ones((len(t), 2))*1e-6, "times": t, "fs": 250,
              "channels": ["Fz", "Pz"]}
    raw, origin = eeg_raw(signal, 0, len(t))
    assert origin == 0 and raw.get_montage() is not None
    keep = np.ones(len(t), bool)
    keep[500:525] = False
    with pytest.raises(ValueError, match="gap"):
        bounded_samples({**signal, "values": signal["values"][keep], "times": t[keep]}, 0, 10)


@pytest.mark.parametrize("calibration,rest_ratio", [("rest", 0.7), ("rest", 2), ("none", None)])
def test_hal_long_windows_have_matched_features(monkeypatch, tmp_path, calibration, rest_ratio):
    import datasets.hal as hal
    import prepare_datasets.prepare as preparation
    fs = 250
    t = np.arange(300*fs)/fs
    eeg = {"values": np.column_stack([np.sin(2*np.pi*6*t), np.sin(2*np.pi*10*t)])*1e-6,
           "times": t+100, "fs": fs, "channels": ["Fz", "Pz"]}
    pt = np.arange(300*200)/200
    ppg = {"values": optical_samples(pt, np.where(pt < 150, 0.6, 0.9)),
           "times": pt+100, "fs": 200, "channels": ["red", "ir"]}
    monkeypatch.setattr(hal, "recordings", lambda *args: [
        ("P01", "n_back", "level0", Path("source.xdf"), Path("rest.xdf"))])

    def read(path, **kw):
        if kw.get("baseline"):
            assert calibration == "rest"
            rt = np.arange(65*100)/100
            rest = {**ppg, "values": optical_samples(rt, rest_ratio), "times": rt, "fs": 100}
            return {"ppg": rest}, []
        return {"ppg": ppg, "eeg": eeg}, [(102, 390, "complete")]

    monkeypatch.setattr(hal, "read_streams", read)
    monkeypatch.setattr(preparation, "clean_cached", lambda raw, *args: (raw, {}))
    args = Namespace(input=tmp_path, subjects=None, motion=False, channels=None,
                     durations=[60, 120], ica_decim=10, extended_prv=False,
                     calibration=calibration, ppg_sign=1)
    audit = []
    rows = prepare_hal(args, audit)
    assert rows
    assert rows[0]["spo2_percent"] == pytest.approx(estimate(0.6))
    assert rows[-1]["spo2_percent"] == pytest.approx(estimate(0.9))
    if rest_ratio == 2:
        assert audit[0]["spo2_percent"] is None
    elif calibration == "rest":
        assert audit[0]["spo2_percent"] == pytest.approx(estimate(rest_ratio))
    assert {row["duration"] for row in rows} == {60, 120}
    for row in rows:
        assert row["start"] >= 102 and row["start"] + row["duration"] <= 390
        assert all(key in row for key in ("eeg_theta_Fz_db", "ppg_rmssd_ms", "red_rmssd_ms"))
        if rest_ratio == 2:
            assert np.isnan(row["spo2_baseline_change_pp"])
        elif calibration == "rest":
            assert row["spo2_baseline_change_pp"] == pytest.approx(row["spo2_percent"] - estimate(rest_ratio))
        else:
            assert "spo2_baseline_change_pp" not in row
    for duration in (60, 120):
        starts = [row["start"] for row in rows if row["duration"] == duration]
        np.testing.assert_allclose(np.diff(starts), duration*.25)


def test_hal_spo2_preparation_to_calibrated_exploration(monkeypatch, tmp_path):
    for i in range(1, 5):
        folder = tmp_path / f"P{i:02d}"
        xdf = folder / "nBack" / "xdf"
        xdf.mkdir(parents=True)
        (folder / "baseline.xdf").touch()
        for level in (0, 2):
            (xdf / f"P{i}_level{level}.xdf").touch()

    def load(path, select_streams, **kwargs):
        t = np.arange(60 * 100 + 1) / 100
        ratio = 0.7 if "baseline" in path else 0.6 if "level0" in path else 0.9
        raw = optical_samples(t, ratio + 0.001 * t)
        ppg = stream("PPG", ["IR", "Red"], ["counts"] * 2, raw[:, ::-1], fs=100)
        if "baseline" in path:
            assert select_streams == [1]
            return [ppg], {}
        assert select_streams == [1, 2]
        markers = {"info": {"type": ["Markers"]}, "time_stamps": [0, 60],
                   "time_series": [["Start Block 1"], ["End Block 1"]]}
        return [ppg, markers], {}

    metadata = [dict(type="PPG", name="ppg", stream_id=1),
                dict(type="Markers", name="nBack", stream_id=2)]
    fake = SimpleNamespace(resolve_streams=lambda path: metadata, load_xdf=load)
    monkeypatch.setitem(sys.modules, "pyxdf", fake)

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["main.py", *map(str, args)])
        main()

    prepared = tmp_path / "prepared"
    cli("prepare", "--dataset", "hal", "--input", tmp_path, "--output", prepared,
        "--sensors", "ppg", "red", "--stride", 10)
    data, schema = read_experiment(prepared)
    assert schema["families"]["spo2_percent"] == "spo2"
    assert data.groupby("level").spo2_percent.count().to_dict() == {"high": 20, "low": 20, "rest": 20}
    assert data.loc[data.level.eq("low"), "spo2_percent"].min() > data.loc[
        data.level.eq("high"), "spo2_percent"].max()

    output = tmp_path / "explore"
    cli("explore", "--data", prepared, "--output", output, "--max-folds", 1,
        "--features", "ppg_rate_bpm", "red_rate_bpm", "spo2",
        "--modalities", "ppg+red+spo2", "--analysis", "ranking", "univariate", "ablation", "top-k",
        "--top-k", 1, "--personalization", "none", "blc", "blcpred", "blaug", "continual")
    ranking = pd.read_csv(output / "feature_rankings.csv")
    assert set(ranking[ranking.feature == "spo2_percent"].personalization) == {
        "none", "blc", "blcpred", "blaug", "continual"
    }
    assert {"spo2_percent__rest_mean", "spo2_percent__rest_sd"} <= set(ranking.feature)
    summary = pd.read_csv(output / "summary.csv")
    assert {"only-spo2_percent", "without-spo2", "top-1", "all"} <= set(summary.subset)
    assert summary.query("personalization == 'blaug' and subset == 'without-spo2'").feature_count.item() == 6
    split = json.loads((output / "splits.json").read_text())[0]
    assert len(split["target_baseline"]) == 2
    assert not set(split["target_baseline"]) & set(split["test"] + split["source"])
