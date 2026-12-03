"""Continuous same-condition windows and duration-specific handcrafted features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

WINDOWS = ((20, 10), (40, 20), (60, 30), (120, 60))
ANALYSES = tuple(f"continuous_{duration}s" for duration, _ in WINDOWS)
SUPPORTED_ANALYSES = ("continuous_4s", "continuous_10s") + ANALYSES
EXTRA_EEG = tuple(f"eeg_{roi}_{stat}_{band}" for roi in ("frontal", "posterior")
                  for stat in ("log", "relative") for band in ("delta", "theta", "alpha", "beta")
                  if (roi, band) not in (("frontal", "theta"), ("posterior", "alpha"))) + (
    "eeg_frontal_spectral_entropy", "eeg_posterior_spectral_entropy",
    "eeg_posterior_alpha_peak_hz", "eeg_theta_log_power_sd", "eeg_alpha_log_power_sd",
    "eeg_theta_log_power_slope", "eeg_alpha_log_power_slope",
)
EXTRA_PPG = ("ppg_pwa_median_log", "ppg_pwa_iqr_relative", "ppg_width_cv", "ppg_crest_cv",
             "ppg_hr_slope", "ppg_interval_mean_ms", "ppg_rmssd_ms")


def feature_columns(modality: str, duration: float) -> tuple[str, ...]:
    from datasets.ds003838 import EEG_FEATURES, PPG_FEATURES
    if modality not in ("eeg", "ppg", "eeg_ppg"):
        raise ValueError(f"Unknown modality: {modality}")
    eeg = EEG_FEATURES + tuple(name for name in EXTRA_EEG if duration >= 20 or "log_power_" not in name)
    ppg = PPG_FEATURES
    if duration >= 10:
        ppg += tuple(name for name in EXTRA_PPG if duration >= 20 or name != "ppg_rmssd_ms")
    if duration >= 40:
        ppg += ("ppg_sdnn_ms",)
    if duration >= 60:
        ppg += ("ppg_pnn50_percent", "ppg_hf_power_ms2")
    return eeg if modality == "eeg" else ppg if modality == "ppg" else eeg + ppg


def condition_runs(trials: list[dict], recording_duration: float) -> list[dict]:
    """Merge only adjacent memory trials of equal length; never join cut segments.

    Stop three seconds before the next different trial's first digit, excluding
    its baseline. Cap the final trial at its encoding/retention/recall/ITI end.
    Recall and intervening pauses remain part of this broader condition target.
    """
    runs = []
    index = 0
    while index < len(trials):
        first = trials[index]
        if first["condition"] != "memory":
            index += 1
            continue
        following = index + 1
        while (following < len(trials) and trials[following]["condition"] == "memory"
               and trials[following]["length"] == first["length"]):
            following += 1
        last = trials[following - 1]
        # One-second digit event, 3-s retention, length+2-s recall, 5-s ITI.
        protocol_end = last["onsets"][-1] + 1 + 3 + last["length"] + 2 + 5
        end = min(recording_duration, protocol_end)
        if following < len(trials):
            end = min(end, trials[following]["onsets"][0] - 3)
        runs.append({"trial_id": f"run-{first['trial_id']}-{last['trial_id']}",
                     "sequence_length": first["length"], "start": first["onsets"][0],
                     "end": end, "baseline_start": first["onsets"][0] - 3})
        index = following
    return runs


def sample_windows(trials: list[dict], recording_duration: float, task: str, window_pairs=WINDOWS) -> pd.DataFrame:
    if not window_pairs or any(duration < 4 or shift <= 0 or shift > duration for duration, shift in window_pairs):
        raise ValueError("Continuous windows require duration >= 4 and 0 < shift <= duration")
    runs = condition_runs(trials, recording_duration) if task == "memory" else [
        {"trial_id": "rest", "sequence_length": 0, "start": 3.0,
         "end": recording_duration, "baseline_start": 0.0}]
    rows = []
    for run in runs:
        for duration, shift in window_pairs:
            for number, start in enumerate(np.arange(run["start"], run["end"] - duration + 1e-8, shift)):
                trial_id = run["trial_id"] if task == "memory" else f"rest-{duration}-{int((start - 3) // duration)}"
                rows.append({"trial_id": trial_id, "sequence_length": run["sequence_length"],
                             "baseline_start": run["baseline_start"], "baseline_duration": 3.0,
                             "task": task, "analysis": f"continuous_{duration}s", "digit_position": 0,
                             "target": run["sequence_length"], "start": float(start),
                             "duration": float(duration), "shift": float(shift), "window_number": number})
    return pd.DataFrame(rows, columns=("trial_id", "sequence_length", "baseline_start", "baseline_duration",
                                      "task", "analysis", "digit_position", "target", "start", "duration",
                                      "shift", "window_number"))


def eeg_features(values: np.ndarray, sfreq: float, baseline: np.ndarray | None) -> dict[str, float]:
    from datasets.ds003838 import eeg_features as short_features, _powers
    result = short_features(values, sfreq, baseline)
    frequencies, psd = welch(values, fs=sfreq, nperseg=round(4 * sfreq),
                             noverlap=round(2 * sfreq), axis=-1)
    for roi, indices in (("frontal", [0]), ("posterior", list(range(1, 6)))):
        spectrum = psd[indices].mean(axis=0)
        mask = (frequencies >= 1) & (frequencies <= 30)
        total = trapezoid(spectrum[mask], frequencies[mask])
        for band, low, high in (("delta", 1, 4), ("theta", 4, 8), ("alpha", 9, 14), ("beta", 14, 30)):
            band_mask = (frequencies >= low) & (frequencies <= high)
            power = trapezoid(spectrum[band_mask], frequencies[band_mask])
            if (roi, band) not in (("frontal", "theta"), ("posterior", "alpha")):
                result[f"eeg_{roi}_log_{band}"] = float(np.log(max(power, np.finfo(float).tiny)))
                result[f"eeg_{roi}_relative_{band}"] = float(power / total)
        probabilities = spectrum[mask] / spectrum[mask].sum()
        positive = probabilities > 0
        result[f"eeg_{roi}_spectral_entropy"] = float(
            -(probabilities[positive] * np.log(probabilities[positive])).sum() / np.log(len(probabilities)))
        if roi == "posterior":
            alpha_mask = (frequencies >= 9) & (frequencies <= 14)
            result["eeg_posterior_alpha_peak_hz"] = float(frequencies[alpha_mask][np.argmax(spectrum[alpha_mask])])
    if values.shape[1] / sfreq < 20:
        return result
    block = round(4 * sfreq)
    powers = np.array([_powers(values[:, start:start + block], sfreq)[:2]
                       for start in range(0, values.shape[1] - block + 1, block)])
    for index, band in enumerate(("theta", "alpha")):
        log_power = np.log(np.maximum(powers[:, index], np.finfo(float).tiny))
        result[f"eeg_{band}_log_power_sd"] = float(log_power.std(ddof=1))
        result[f"eeg_{band}_log_power_slope"] = float(np.polyfit(np.arange(len(log_power)) * 4, log_power, 1)[0])
    return result


def ppg_features(pulses: pd.DataFrame, start: float, duration: float, baseline_start: float) -> dict[str, float]:
    from datasets.ds003838 import ppg_window_features
    if duration < 10:
        return ppg_window_features(pulses, start, duration, baseline_start)
    selected = pulses[(pulses.start >= start) & (pulses.end <= start + duration)].copy()
    if len(selected) < 5:
        raise ValueError("Fewer than five complete PPG pulses")
    selected = selected[selected.previous_time >= start].reset_index(drop=True)
    intervals = (selected.time - selected.previous_time).to_numpy()
    minimum = 10 if duration >= 20 else 4
    if len(intervals) < minimum:
        raise ValueError(f"Fewer than {minimum} within-window PPG intervals")
    valid = np.abs(intervals - np.median(intervals)) <= 0.2 * np.median(intervals)
    if valid.sum() < minimum:
        raise ValueError(f"Fewer than {minimum} valid within-window PPG intervals")
    if valid.mean() < 0.8 or (duration >= 20 and intervals[valid].sum() < 0.8 * duration):
        raise ValueError("PPG interval quality/coverage below 80 percent")
    # RMSSD/pNN50 use genuinely adjacent intervals, never bridge rejected beats.
    adjacent = valid[1:] & valid[:-1] & np.isclose(
        selected.previous_time.to_numpy()[1:], selected.time.to_numpy()[:-1], atol=1e-6)
    differences = np.diff(intervals)[adjacent] * 1000
    if duration >= 20 and len(differences) < 8:
        raise ValueError("Fewer than eight adjacent valid PPG interval pairs")
    result = ppg_window_features(pulses, start, duration, baseline_start, prediction_pulses=selected[valid])
    amplitude = selected.amplitude.to_numpy()[valid]
    result.update(ppg_pwa_median_log=float(np.log(np.median(amplitude))),
                  ppg_pwa_iqr_relative=float(np.diff(np.percentile(amplitude, [25, 75]))[0] / np.median(amplitude)),
                  ppg_width_cv=float(selected.width.to_numpy()[valid].std(ddof=1) / selected.width.to_numpy()[valid].mean()),
                  ppg_crest_cv=float(selected.crest.to_numpy()[valid].std(ddof=1) / selected.crest.to_numpy()[valid].mean()),
                  ppg_hr_slope=float(np.polyfit(selected.time.to_numpy()[valid] - start, 60 / intervals[valid], 1)[0]),
                  ppg_interval_mean_ms=float(intervals[valid].mean() * 1000))
    if duration >= 20:
        result["ppg_rmssd_ms"] = float(np.sqrt(np.mean(differences ** 2)))
    if duration >= 40:
        result["ppg_sdnn_ms"] = float(intervals[valid].std(ddof=1) * 1000)
    if duration >= 60:
        result["ppg_pnn50_percent"] = float(100 * np.mean(np.abs(differences) > 50))
        times = selected.time.to_numpy()[valid]
        # Avoid a spectral estimate interpolated across long missing stretches.
        if np.diff(times).max() > 3:
            raise ValueError("PPG gap exceeds three seconds for HF spectrum")
        regular_time = np.arange(times[0], times[-1], 0.25)
        tachogram = np.interp(regular_time, times, intervals[valid] * 1000)
        frequencies, psd = welch(tachogram, fs=4, nperseg=min(len(tachogram), 240), detrend="linear")
        mask = (frequencies >= 0.15) & (frequencies <= 0.4)
        result["ppg_hf_power_ms2"] = float(trapezoid(psd[mask], frequencies[mask]))
    return result


def write_feasibility(data: pd.DataFrame, output, min_runs: int, outer_folds: int, inner_folds: int, schemes, analyses=ANALYSES):
    """Record absent classes and insufficient cohorts rather than relabel them."""
    import json
    from datasets.ds003838 import select_targets, CLASS_TARGETS
    rows, feasible = [], []
    for analysis in analyses:
        for scheme in schemes:
            selected, _ = select_targets(data, analysis, scheme, min_runs)
            subjects = selected.subject.nunique()
            enough = subjects >= outer_folds and subjects - int(np.ceil(subjects / outer_folds)) >= inner_folds
            if enough:
                feasible.append((analysis, scheme))
            targets = CLASS_TARGETS[scheme]
            counts = {str(target): int(((data.analysis == analysis) & (data.target == target)).sum()) for target in targets}
            rows.append({"analysis": analysis, "class_scheme": scheme, "eligible_participants": subjects,
                         "minimum_distinct_condition_runs": min_runs, "class_window_counts": json.dumps(counts),
                         "status": "feasible" if enough else "unavailable",
                         "reason": "" if enough else "Missing class windows or too few participants with sufficient independent condition runs"})
    pd.DataFrame(rows).to_csv(output / "window_feasibility.csv", index=False)
    return feasible
