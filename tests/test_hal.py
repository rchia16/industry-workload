from argparse import Namespace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from datasets.hal import read_streams, eeg_raw
from preprocessing.motion import bounded_samples
from prepare_datasets.prepare import prepare_hal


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


def test_hal_long_windows_have_matched_features(monkeypatch, tmp_path):
    import datasets.hal as hal
    import prepare_datasets.prepare as preparation
    fs = 250
    t = np.arange(300*fs)/fs
    eeg = {"values": np.column_stack([np.sin(2*np.pi*6*t), np.sin(2*np.pi*10*t)])*1e-6,
           "times": t+100, "fs": fs, "channels": ["Fz", "Pz"]}
    pt = np.arange(300*200)/200
    ppg = {"values": np.column_stack([np.sin(2*np.pi*1.2*pt)]*2),
           "times": pt+100, "fs": 200, "channels": ["red", "ir"]}
    rest = {**ppg, "values": ppg["values"][:65*200],
            "times": np.arange(65*200)/200}
    monkeypatch.setattr(hal, "recordings", lambda *args: [
        ("P01", "n_back", "level0", Path("source.xdf"), Path("rest.xdf"))])
    monkeypatch.setattr(hal, "read_streams", lambda path, **kw:
                        ({"ppg": rest}, []) if kw.get("baseline") else
                        ({"ppg": ppg, "eeg": eeg}, [(102, 390, "complete")]))
    monkeypatch.setattr(preparation, "clean_cached", lambda raw, *args: (raw, {}))
    args = Namespace(input=tmp_path, subjects=None, motion=False, channels=None,
                     durations=[60, 120], ica_decim=10, extended_prv=False)
    rows = prepare_hal(args, [])
    assert rows
    assert {row["duration"] for row in rows} == {60, 120}
    for row in rows:
        assert row["start"] >= 102 and row["start"] + row["duration"] <= 390
        assert all(key in row for key in ("eeg_theta_Fz_db", "ppg_rmssd_ms", "red_rmssd_ms"))
    for duration in (60, 120):
        starts = [row["start"] for row in rows if row["duration"] == duration]
        np.testing.assert_allclose(np.diff(starts), duration*.25)
