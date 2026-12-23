"""Verify local SNIRF preparation and the published N-back holdout."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from datasets.ds009191 import sidecars, window_features
from main import main


def make_record(root, subject, split, task="nback"):
    relative = f"{subject}/ses-1/nirs/{subject}_ses-1_task-{task}_nirs.snirf"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    channels, events, optodes = sidecars(path)
    channels.write_text(
        "name\tsource\tdetector\twavelength_nominal\n"
        "S1-D1-905.0-sum\tS1\tD1\t905\n"
        "S1-D1-690.0-mean\tS1\tD1\t690\n"
        "S1-D1-690.0-sum\tS1\tD1\t690\n"
        "S1-D2-690.0-sum\tS1\tD2\t690\n"
        "S1-D2-905.0-sum\tS1\tD2\t905\n"
    )
    optodes.write_text("name\tx\ty\tz\nS1\t0\t60\t0\nD1\t20\t60\t0\nD2\t1\t60\t0\n")
    low, high = ("1-Back", "2-Back") if task == "nback" else ("Easy", "Hard")
    events.write_text(f"onset\tduration\ttrial_type\n0\t4\tRest\n4\t8\t{low}\n12\t8\t{high}\n")
    import h5py

    t = np.arange(0, 21, 0.2)
    with h5py.File(path, "w") as file:
        group = file.create_group("nirs/data1")
        group["time"] = t
        group["dataTimeSeries"] = np.column_stack(
            [10 * np.exp(t / 50), np.zeros(len(t)), 20 * np.exp(t / 100),
             np.zeros(len(t)), np.zeros(len(t))]
        )
    manifest = root / "recordings" / f"{split}.parquet"
    row = pd.DataFrame([dict(participant_id=subject, session_id="ses-1", task=task, split=split,
                             snirf_file=relative, snirf_size=path.stat().st_size,
                             channels_size=channels.stat().st_size)])
    if manifest.exists():
        row = pd.concat([pd.read_parquet(manifest), row], ignore_index=True)
    row.to_parquet(manifest)
    return path


def test_published_cli_resumes_download_and_matches_timing(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    pytest.importorskip("pyarrow")

    root = tmp_path / "raw"
    (root / "recordings").mkdir(parents=True)
    make_record(root, "sub-a", "train")
    make_record(root, "sub-b", "validation")
    holdout = make_record(root, "sub-c", "test")
    payload = holdout.read_bytes()
    holdout.write_bytes(payload[:100])
    table = tmp_path / "table"
    report = tmp_path / "report"

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["main.py", *map(str, args)])
        main()

    prepare = ("prepare", "--dataset", "ds009191", "--input", root, "--output", table, "--window", 4)
    cli(*prepare)
    data = pd.read_csv(table / "features.csv")
    assert set(data.published_split) == {"train", "validation"}
    assert set(data.condition) == {"1-Back", "2-Back"}
    assert data.groupby("subject").start.apply(list).tolist() == [[4, 8, 12, 16]] * 2
    np.testing.assert_allclose(data.fnirs_690_slope, 0.01)
    np.testing.assert_allclose(data.fnirs_905_slope, 0.02)
    audit = json.loads((table / "audit.json").read_text())
    assert any(row["published_split"] == "test" and row["events"][0]["status"] == "incomplete" for row in audit)

    cli("run", "--data", table, "--protocol", "published-split", "--modalities", "fnirs", "--output", report)
    pred = pd.read_csv(report / "predictions.csv")
    assert set(pred.subject) == {"sub-b"}
    assert set(pred.modality) == {"fnirs", "timing"}
    assert set(pred[pred.modality.eq("fnirs")].sample_id) == set(pred[pred.modality.eq("timing")].sample_id)
    assert json.loads((report / "config.json").read_text())["partial_run"]

    holdout.write_bytes(payload)
    cli(*prepare)
    audit = json.loads((table / "audit.json").read_text())
    assert {row["subject"] for row in audit if row["reused"]} == {"sub-a", "sub-b"}
    cli("run", "--data", table, "--protocol", "published-split", "--modalities", "fnirs",
        "--evaluation-split", "test", "--output", tmp_path / "test")
    assert set(pd.read_csv(tmp_path / "test" / "predictions.csv").subject) == {"sub-c"}


def test_window_rejects_signal_gap_and_unpaired_values():
    times = np.arange(40) / 10
    values = np.zeros((len(times), 1, 2))
    values[15, 0, 1] = np.nan
    with pytest.raises(ValueError, match="No valid paired"):
        window_features((times, values, 10, (690, 905)), 0, 4)
    keep = (times < 1) | (times > 2)
    with pytest.raises(ValueError, match="signal gap"):
        window_features((times[keep], values[keep], 10, (690, 905)), 0, 4)


def test_published_cross_task_uses_task_local_rest(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    pytest.importorskip("pyarrow")
    root = tmp_path / "raw"
    (root / "recordings").mkdir(parents=True)
    for subject, split in (("sub-a", "train"), ("sub-b", "validation"), ("sub-c", "test")):
        for task in ("nback", "intelligence"):
            make_record(root, subject, split, task)

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["main.py", *map(str, args)])
        main()

    table, report = tmp_path / "features", tmp_path / "report"
    cli("prepare", "--dataset", "ds009191", "--input", root, "--output", table, "--window", 4,
        "--tasks", "nback", "intelligence", "--include-task-rest")
    cli("run", "--data", table, "--protocol", "published-cross-task", "--modalities", "fnirs",
        "--target", "low-high", "rest-high", "--output", report)
    data = pd.read_csv(table / "features.csv").set_index("sample_id")
    folds = json.loads((report / "splits.json").read_text())
    assert {(row["target"], row["fold"]) for row in folds} == {
        (target, task) for target in ("low-high", "rest-high") for task in ("nback", "intelligence")
    }
    for row in folds:
        source, held = data.loc[row["source"]], data.loc[row["test"]]
        assert set(source.subject) == {"sub-a"}
        assert set(held.subject) == {"sub-b"}
        assert set(source.task) == {"nback", "intelligence"} - {row["fold"]}
        assert set(held.task) == {row["fold"]}
        assert not set(source.recording_id) & set(held.recording_id)
        if row["target"] == "rest-high":
            assert source.level.eq("rest").any() and held.level.eq("rest").any()

    pred = pd.read_csv(report / "predictions.csv")
    for _, group in pred.groupby(["target", "fold"]):
        assert set(group[group.modality.eq("fnirs")].sample_id) == set(group[group.modality.eq("timing")].sample_id)
