"""Experiments use unique physical intervals and participant-level inference."""

import json
import sys
from threading import Barrier, get_ident

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

from datasets.dataset import read_experiment
from datasets.splits import calibration_partition, experiment_folds
from examples.make_synthetic import workload_table
from experiments import run_folds
from main import main
from preprocessing.features import sensor_features
from trainer import MODEL_NAMES, training_features


@pytest.fixture
def windows(tmp_path):
    data = workload_table()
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


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["main.py", *map(str, args)])
    main()


def test_fold_workers_overlap_and_write_on_coordinator():
    coordinator = get_ident()
    barrier = Barrier(2, timeout=10)
    writes = []

    def evaluate(job, write):
        assert get_ident() != coordinator
        assert all(pool["num_threads"] == 1 for pool in threadpool_info() if pool["user_api"] == "openmp")
        barrier.wait()
        write(job[-1]["split"], "predictions.csv")

    def write_csv(split, filename):
        assert get_ident() == coordinator
        writes.append((split, filename))

    jobs = [(({"target": "low-high", "fold": name},), []) for name in ("one", "two")]
    assert len(list(run_folds(jobs, 2, 0, evaluate, write_csv))) == 2
    assert writes == [(0, "predictions.csv"), (1, "predictions.csv")]


@pytest.mark.parametrize("protocol", ["cross-subject", "cross-task-subject"])
def test_threaded_subject_folds_match_serial(windows, tmp_path, monkeypatch, protocol):
    serial, threaded = (tmp_path / name for name in ("serial", "threaded"))
    for output, jobs in ((serial, 1), (threaded, 2)):
        cli(monkeypatch, "run", "--data", windows, "--output", output, "--protocol", protocol,
            "--target", "low-high", "rest-high", "--max-folds", 3, "--fold-jobs", jobs)

    def splits(path):
        return json.loads((path / "splits.json").read_text())

    assert len(splits(serial)) == 6
    assert splits(serial) == splits(threaded)
    for name in ("predictions.csv", "participant_metrics.csv", "exclusions.csv", "summary.csv"):
        a, b = [pd.read_csv(folder / name) for folder in (serial, threaded)]
        timing = [column for column in a if column.endswith((
            "transform_seconds", "training_seconds", "prediction_seconds"
        ))]
        pd.testing.assert_frame_equal(a.drop(columns=timing), b.drop(columns=timing), atol=1e-12)


@pytest.mark.parametrize(
    ("options", "message"),
    [(["--fold-jobs", "0"], "must be positive"),
     (["--fold-jobs", "2", "--jobs", "2"], "requires --jobs 1"),
     (["--fold-jobs", "2", "--protocol", "cross-task"], "requires cross-subject or cross-task-subject")],
)
def test_invalid_fold_jobs(windows, monkeypatch, options, message):
    with pytest.raises(ValueError, match=message):
        cli(monkeypatch, "run", "--data", windows, "--dry-run", *options)


@pytest.mark.parametrize(
    "protocol",
    ["cross-subject", "cross-task", "cross-task-subject", "subject-calibration", "task-calibration"],
)
@pytest.mark.parametrize("level", ["low", "rest"])
def test_experiment_splits(windows, protocol, level):
    data, _ = read_experiment(windows)
    data = data[data.level.isin([level, "high"])].copy()
    data["label"] = data.level.eq("high").astype(int)
    data["usable"] = True
    folds = list(experiment_folds(data, protocol, [60, 75], ["pooled", "individual"], []))
    assert folds
    for name, src, cal, test, arm, seconds in folds:
        a, b, c = data.loc[src], data.loc[cal], data.loc[test]
        assert not set(a.recording_id) & set(c.recording_id)
        assert not set(b.sample_id) & set(c.sample_id)
        if "subject" in protocol:
            assert not set(a.subject) & set(c.subject)
        if "task" in protocol:
            assert not set(a[a.level.ne("rest")].task) & set(c[c.level.ne("rest")].task)
        if seconds:
            for row in b.itertuples():
                other = c[c.recording_id.eq(row.recording_id)]
                assert (other.start >= row.start + row.duration).all()
    if protocol == "task-calibration":
        assert {f[4] for f in folds} == {"zero-shot", "pooled", "individual"}
        for name in set(f[0] for f in folds):
            expected = set(next(f[3] for f in folds if f[0] == name))
            for arm in ("pooled", "individual"):
                for seconds in (60, 75):
                    actual = {i for f in folds if f[0] == name and f[4:] == (arm, seconds) for i in f[3]}
                    assert expected == actual


def test_shared_rest_and_rejected_prefix(windows):
    data, _ = read_experiment(windows)
    data = data[data.level.ne("low") & data.session.ne("visit2")].copy()
    data["label"] = data.level.eq("high").astype(int)
    data["usable"] = data.start.gt(0)
    skipped = []
    assert not list(experiment_folds(data, "cross-task", [], [], skipped))
    assert any("independent rest" in r["reason"] for r in skipped)
    calibration, test = calibration_partition(data, [60])
    assert calibration[60].empty
    assert not test.empty


def test_all_models_and_calibration(windows, tmp_path, monkeypatch):
    out = tmp_path / "models"
    cli(
        monkeypatch,
        "run",
        "--data",
        windows,
        "--output",
        out,
        "--models",
        "all",
        "--max-folds",
        1,
        "--protocol",
        "subject-calibration",
        "--calibration-seconds",
        60,
    )
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary.model) == set(MODEL_NAMES)
    assert set(summary.adaptation) == {"zero-shot", "individual"}
    pred = pd.read_csv(out / "predictions.csv")
    assert set(pred.score_type) == {"probability", "margin"}
    assert (out / "report.html").exists()
    assert pred.groupby(["model", "adaptation"]).sample_id.nunique().nunique() == 1
    assert summary.participants.eq(1).all()


def test_exploration_config_and_dry_run(windows, tmp_path, monkeypatch):
    output = tmp_path / "explore"
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            dict(
                data=str(windows),
                output=str(output),
                protocol="cross-task",
                max_folds=1,
                modalities=["eeg", "ppg", "eeg+ppg"],
                analysis=["top-k", "univariate", "ablation", "ranking"],
                top_k=[1],
            )
        )
    )
    cli(monkeypatch, "explore", "--config", cfg, "--dry-run")
    assert not output.exists()
    cli(monkeypatch, "explore", "--config", cfg, "--target", "rest-high", "--models", "ridge", "--tune")
    pred = pd.read_csv(output / "predictions.csv")
    assert pred.groupby(["modality", "subset"]).sample_id.nunique().nunique() == 1
    assert {"only-ppg_rate_bpm", "without-eeg_theta", "top-1", "all"} <= set(pred.subset)
    assert (output / "feature_rankings.csv").exists()
    assert set(pred.level) == {"rest", "high"}
    with pytest.raises(FileExistsError):
        cli(monkeypatch, "explore", "--config", cfg)


def test_ranking_and_selection(windows, tmp_path, monkeypatch):
    data, schema = read_experiment(windows)
    data["label"] = data.level.eq("high").astype(int)
    test = data.subject.eq("synthetic:s1")
    fit = training_features(data[~test], schema["features"])
    data.loc[test, schema["features"]] = 1e9
    repeat = training_features(data[~test], schema["features"])
    np.testing.assert_array_equal(fit["ranking"], repeat["ranking"])
    with pytest.raises(ValueError, match="Unknown features"):
        cli(monkeypatch, "run", "--data", windows, "--features", "label", "--dry-run")
    with pytest.raises(ValueError, match="Unavailable sensors"):
        cli(monkeypatch, "run", "--data", windows, "--modalities", "eog", "--dry-run")


def test_bounded_features():
    fs = 250
    t = np.arange(fs * 60) / fs
    pulse = np.sin(2 * np.pi * t)
    for name in ("ppg", "red"):
        short = sensor_features(name, pulse[: fs * 20, None], fs, 20, [])
        assert name + "_rmssd_ms" not in short
        long = sensor_features(name, pulse[:, None], fs, 60, [])
        assert long[name + "_rate_bpm"] == pytest.approx(60, abs=1)
        assert name + "_rmssd_ms" in long
    q = np.tile([1.0, 0, 0, 0], (len(t), 1))
    q[2::3] *= -1
    assert sensor_features("quat", q, fs, 60, [])["quat_path_rad"] == 0


def test_duplicate_physical_windows_and_conflicting_labels(windows):
    data = pd.read_csv(windows)
    data.loc[1, "start"] = data.loc[0, "start"]
    data.to_csv(windows, index=False)
    with pytest.raises(ValueError, match="Duplicate physical"):
        read_experiment(windows)
    data.loc[1, "start"] = 15
    data.loc[1, "level"] = "high"
    data.to_csv(windows, index=False)
    with pytest.raises(ValueError, match="Overlapping condition"):
        read_experiment(windows)


def test_sensor_coverage_alignment_and_determinism(windows, tmp_path, monkeypatch):
    data = pd.read_csv(windows)
    data["dataset"] = "universe"
    data.loc[data.start.eq(0), ["ppg_rate_bpm", "ppg_rmssd_ms"]] = np.nan
    data.to_csv(windows, index=False)
    base = ["run", "--data", windows, "--modalities", "eeg", "ppg", "eeg+ppg", "--max-folds", 1]
    with pytest.raises(ValueError, match="task-relative"):
        cli(monkeypatch, *base, "--dry-run")
    schema = json.loads(windows.with_suffix(".json").read_text())
    schema["parameters"]["unive_pairing"] = "task-relative"
    windows.with_suffix(".json").write_text(json.dumps(schema))
    cli(monkeypatch, *base, "--output", tmp_path / "a")
    cli(monkeypatch, "run", "--config", tmp_path / "a/config.json", "--output", tmp_path / "b")
    assert (tmp_path / "a/predictions.csv").read_bytes() == (tmp_path / "b/predictions.csv").read_bytes()
    pred = pd.read_csv(tmp_path / "a/predictions.csv")
    assert pred.start.min() == 15
    assert pred.groupby("sample_id").modality.nunique().eq(3).all()


def test_prepare_cache_and_missing_sensors(tmp_path, monkeypatch):
    import prepare_datasets.windows as prep

    raw = tmp_path / "source"
    raw.mkdir()
    source = raw / "example"
    source.write_text("test")
    record = ("P01", "1", "n_back", "low", source, "")
    monkeypatch.setattr(prep, "recordings", lambda *args: [record])
    calls = []

    def load(*args):
        calls.append(1)
        t = np.arange(80) / 4
        return {"temp": (t, t[:, None], 4, ["temperature"])}, [(0, 20, "low")]

    monkeypatch.setattr(prep, "load_recording", load)
    out = tmp_path / "prepared"
    cmd = ["prepare", "--dataset", "universe", "--input", raw, "--output", out, "--sensors", "temp", "eda"]
    cli(monkeypatch, *cmd, "--dry-run")
    assert not out.exists()
    cli(monkeypatch, *cmd)
    cli(monkeypatch, *cmd)
    assert len(calls) == 1
    audit = json.loads((out / "audit.json").read_text())
    assert audit[0]["reused"] and audit[0]["events"][0]["sensor"] == "eda"
    data, schema = read_experiment(out)
    assert len(data) == 1 and "temp_mean" in schema["features"]
    assert data.temp_slope.iloc[0] == pytest.approx(1)
    source.write_text("new contents")
    cli(monkeypatch, *cmd)
    assert len(calls) == 2
    with pytest.raises(FileExistsError, match="settings changed"):
        cli(monkeypatch, *cmd, "--stride", 20)


def test_lightweight_entrypoint_in_relocated_directory(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    standalone = tmp_path / "copy"
    shutil.copytree(
        root,
        standalone,
        ignore=shutil.ignore_patterns(
            "data",
            "results",
            "checkpoints",
            "__pycache__",
            ".venv",
            ".pytest_cache",
            ".ruff_cache",
            ".git",
            ".aws",
            ".agents",
            ".codex",
            "dist",
        ),
    )
    cmd = [sys.executable, "-B"]
    subprocess.run(
        cmd + ["examples/make_synthetic.py", "--workload", "--output", "data/test.csv"],
        cwd=standalone,
        check=True,
    )
    script = """
import sys,runpy
runpy.run_path('main.py',run_name='__main__')
for package in ('torch','xgboost','mne','pyxdf','matio','h5py','matplotlib'):
    assert package not in sys.modules, package
"""
    subprocess.run(
        cmd
        + [
            "-c",
            script,
            "run",
            "--data",
            "data/test.csv",
            "--output",
            "results",
            "--protocol",
            "cross-subject",
            "--max-folds",
            "1",
        ],
        cwd=standalone,
        check=True,
    )
    assert (standalone / "results/report.html").is_file()


def test_acquisition_metadata_and_clock():
    from preprocessing.window_eeg import (
        HAL_EE225_STREAM,
        hal_sample_clock,
        hal_voltage_scale,
    )

    info = dict(name=[HAL_EE225_STREAM], desc=[dict(channels=[dict(channel=[dict(unit=["Volt"])])])])
    scale, metadata = hal_voltage_scale(info, [0])
    assert scale[0] == 1e-6 and metadata["unit_header_correction"]
    timestamps = (np.arange(40)[:, None] + np.arange(1024)[None, :] / 500).ravel()
    corrected, fs, metadata = hal_sample_clock(timestamps, 500, HAL_EE225_STREAM)
    assert fs == 1024 and metadata["rate_header_correction"]
    np.testing.assert_allclose(np.diff(corrected), 1 / fs)


def test_inspect_reports_both_targets(windows, monkeypatch, capsys):
    cli(monkeypatch, "inspect", "--data", windows)
    text = capsys.readouterr().out
    assert "low-high | paired participants 8" in text
    assert "rest-high | paired participants 8" in text
    assert "eeg_theta_Fz_db" in text and "ppg_rate_bpm" in text
