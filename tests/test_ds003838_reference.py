from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datasets.ds003838 import ppg_pulses, select_targets
from datasets.ds003838_long import (
    ANALYSES, WINDOWS, condition_runs, eeg_features, feature_columns,
    ppg_features, sample_windows, write_feasibility,
)


def trials(lengths=(5, 5, 5, 5, 9, 13)):
    result, start = [], 10.0
    for index, length in enumerate(lengths):
        result.append({"trial_id": index, "length": length, "condition": "memory",
                       "onsets": [start + 2 * position for position in range(length)]})
        start += 3 * length + 13
    return result


def test_continuous_windows_preserve_boundaries_overlap_and_unique_ids():
    events = trials()
    windows = sample_windows(events, 600, "memory")
    runs = {run["trial_id"]: run for run in condition_runs(events, 600)}
    for (_, analysis), group in windows.groupby(["trial_id", "analysis"]):
        duration, shift = WINDOWS[ANALYSES.index(analysis)]
        run = runs[group.trial_id.iloc[0]]
        assert (group.start >= run["start"]).all()
        assert (group.start + group.duration <= run["end"] + 1e-8).all()
        np.testing.assert_allclose(np.diff(group.start), shift)
        assert (group.duration == duration).all()
        assert group.window_number.is_unique
    assert not ((windows.target == 5) & (windows.duration == 120)).any()
    assert ((windows.target == 5) & (windows.duration == 60)).any()
    # Different-condition baseline excluded at the run boundary.
    assert runs["run-0-3"]["end"] <= events[4]["onsets"][0] - 3


def test_passive_control_breaks_runs_and_final_trial_does_not_absorb_recording_tail():
    events = trials((5, 5, 5))
    events[1]["condition"] = "control"
    runs = condition_runs(events, 1000)
    assert [run["trial_id"] for run in runs] == ["run-0-0", "run-2-2"]
    assert runs[-1]["end"] == events[-1]["onsets"][-1] + 16
    windows = sample_windows(events, 1000, "memory")
    assert set(windows.duration) == {20}


def test_rest_support_counts_nonoverlapping_blocks_not_shifts():
    windows = sample_windows([], 243, "rest")
    assert len(windows[windows.duration == 20]) == 23
    assert windows[windows.duration == 20].trial_id.nunique() == 12
    assert set(windows.target) == {0}


@pytest.mark.parametrize("duration", [20, 40, 60, 120])
def test_duration_specific_features_have_correct_units_and_no_metadata(duration):
    sfreq = 100
    time = np.arange((duration + 15) * sfreq) / sfreq
    values = np.sin(2 * np.pi * (1.2 * time + 0.03 * np.sin(2 * np.pi * 0.2 * time)))
    pulses = ppg_pulses(values, sfreq)
    ppg = ppg_features(pulses, 8, duration, 5)
    assert set(ppg) == set(feature_columns("ppg", duration))
    assert 1 < ppg["ppg_rmssd_ms"] < 100
    assert 750 < ppg["ppg_interval_mean_ms"] < 950
    assert ("ppg_sdnn_ms" in ppg) == (duration >= 40)
    assert ("ppg_hf_power_ms2" in ppg) == (duration >= 60)
    if duration >= 40:
        selected = pulses[(pulses.start >= 8) & (pulses.end <= 8 + duration) & (pulses.previous_time >= 8)]
        expected = np.std(selected.time - selected.previous_time, ddof=1) * 1000
        assert ppg["ppg_sdnn_ms"] == pytest.approx(expected)
    eeg_time = np.arange(duration * sfreq) / sfreq
    eeg_values = np.vstack([np.sin(2 * np.pi * 6 * eeg_time),
                           *[np.sin(2 * np.pi * 11 * eeg_time) for _ in range(5)]])
    eeg = eeg_features(eeg_values, sfreq, eeg_values[:, :3 * sfreq])
    assert set(eeg) == set(feature_columns("eeg", duration))
    assert eeg["eeg_posterior_alpha_peak_hz"] == pytest.approx(11)
    assert all(np.isfinite(value) for value in (*eeg.values(), *ppg.values()))
    assert not set(feature_columns("eeg_ppg", duration)) & {"subject", "duration", "target", "shift"}


def test_prv_rejects_low_coverage():
    time = np.arange(14000) / 100
    pulses = ppg_pulses(np.sin(2 * np.pi * 1.2 * time), 100)
    pulses = pulses[~pulses.time.between(20, 60)]
    with pytest.raises(ValueError, match="coverage"):
        ppg_features(pulses, 8, 120, 5)


def test_infeasible_duration_does_not_remove_other_duration_cohorts(tmp_path):
    rows = []
    for subject in range(6):
        for length in (0, 5, 9, 13):
            for run in range(2):
                rows.append({"subject": f"sub-{subject}", "analysis": "continuous_20s",
                             "target": length, "trial_id": f"run-{length}-{run}"})
    data = pd.DataFrame(rows)
    feasible = write_feasibility(data, tmp_path, 2, 3, 2, ["digit_5_9_13", "rest_5_13"])
    assert feasible == [("continuous_20s", "digit_5_9_13"), ("continuous_20s", "rest_5_13")]
    chosen, _ = select_targets(data, "continuous_20s", "digit_5_9_13", 2)
    assert chosen.subject.nunique() == 6


