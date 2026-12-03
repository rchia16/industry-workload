"""Event-aligned, paired EEG/PPG features for the ds003838 digit-span task."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import butter, find_peaks, peak_widths, sosfiltfilt, welch

from preprocessing.eeg import RecordingQualityError, clean_eeg_recording

ANALYSES = ("trial", "sequence_windows", "accumulated_windows")
CLASS_TARGETS = {"digit_5_9_13": (5, 9, 13), "rest_5_13": (0, 5, 13), "rest_5_9_13": (0, 5, 9, 13)}
SCHEMES = tuple(CLASS_TARGETS)
MODALITIES = ("eeg", "ppg", "eeg_ppg")
EEG_CHANNELS = ("Fz", "P1", "P2", "Pz", "P3", "P4")
EEG_FEATURES = (
    "eeg_log_theta", "eeg_log_alpha", "eeg_log_theta_alpha",
    "eeg_theta_baseline_change", "eeg_alpha_baseline_change",
    "eeg_relative_theta", "eeg_relative_alpha",
    "eeg_theta_temporal_change", "eeg_alpha_temporal_change",
)
PPG_FEATURES = (
    "ppg_log_pwa", "ppg_pwa_baseline_percent", "ppg_pwa_cv",
    "ppg_log_pwa_slope", "ppg_hr_mean", "ppg_hr_baseline_change",
    "ppg_pulse_width_mean", "ppg_crest_time_mean",
)
DIGIT = re.compile(r"^(memory|control)\s+(\d+)/(\d+)", re.I)


def parse_trials(events: pd.DataFrame) -> list[dict]:
    """Group ordered digit events; correctness annotations never become labels."""
    trials = []
    current = None
    previous = -np.inf
    for row in events.itertuples(index=False):
        match = DIGIT.match(str(row.trial_type))
        if not match:
            continue
        condition, position, length = match.groups()
        position, length, onset = int(position), int(length), float(row.onset)
        if not np.isfinite(onset) or onset <= previous:
            raise ValueError("Digit onsets must be finite and strictly increasing")
        previous = onset
        if length not in (5, 9, 13):
            raise ValueError(f"Unsupported sequence length: {length}")
        if position == 1:
            if current is not None and len(current["onsets"]) != current["length"]:
                raise ValueError("Incomplete digit sequence before next trial")
            current = {"trial_id": len(trials), "condition": condition.lower(),
                       "length": length, "onsets": []}
            trials.append(current)
        if (current is None or current["length"] != length
                or current["condition"] != condition.lower()
                or position != len(current["onsets"]) + 1):
            raise ValueError("Digit position/condition/length disagrees within trial")
        current["onsets"].append(onset)
    if not trials or len(trials[-1]["onsets"]) != trials[-1]["length"]:
        raise ValueError("No complete trials or incomplete final sequence")
    return trials


def aligned_trials(eeg_events: pd.DataFrame, ppg_events: pd.DataFrame) -> list[dict]:
    eeg, ppg = parse_trials(eeg_events), parse_trials(ppg_events)
    if len(eeg) != len(ppg):
        raise ValueError("EEG and PPG trial counts disagree")
    for first, second in zip(eeg, ppg):
        if (first["condition"] != second["condition"] or first["length"] != second["length"]
                or not np.allclose(first["onsets"], second["onsets"], atol=0.002, rtol=0)):
            raise ValueError("EEG and PPG digit events are not synchronized within 2 ms")
    return eeg


def sample_windows(trials: list[dict], rest_duration: float | None = None) -> pd.DataFrame:
    rows = []
    for trial in trials:
        if trial["condition"] != "memory":
            continue
        first, last = trial["onsets"][0], trial["onsets"][-1]
        common = {"trial_id": str(trial["trial_id"]), "sequence_length": trial["length"],
                  "baseline_start": first - 3, "baseline_duration": 3.0,
                  "task": "memory"}
        rows.append({**common, "analysis": "trial", "digit_position": trial["length"],
                     "target": trial["length"], "start": last - 5, "duration": 6.0})
        for position, onset in enumerate(trial["onsets"], 1):
            if onset - 3 < first:
                continue
            window = {**common, "digit_position": position, "start": onset - 3,
                      "duration": 4.0}
            rows.append({**window, "analysis": "sequence_windows", "target": trial["length"]})
            if position in (5, 9, 13):
                rows.append({**window, "analysis": "accumulated_windows", "target": position})
    if rest_duration is not None:
        for analysis in ANALYSES:
            duration = 6.0 if analysis == "trial" else 4.0
            for number, start in enumerate(np.arange(3.0, rest_duration - duration + 1e-8, duration)):
                rows.append({"trial_id": f"rest-{duration:g}-{number}", "sequence_length": 0,
                             "baseline_start": start - 3, "baseline_duration": 3.0,
                             "task": "rest", "analysis": analysis, "digit_position": 0,
                             "target": 0, "start": start, "duration": duration})
    return pd.DataFrame(rows)


def _powers(values: np.ndarray, sfreq: float) -> tuple[float, float, float, float]:
    # values: [six ROI channels, time]; average powers, never waveforms.
    frequencies, psd = welch(values, fs=sfreq, nperseg=int(round(2 * sfreq)),
                             noverlap=int(round(sfreq)), axis=-1)
    def power(channels, low, high):
        mask = (frequencies >= low) & (frequencies <= high)
        return float(trapezoid(psd[channels][:, mask], frequencies[mask], axis=-1).mean())
    return power([0], 4, 8), power(list(range(1, 6)), 9, 14), power([0], 1, 30), power(list(range(1, 6)), 1, 30)


def eeg_features(values: np.ndarray, sfreq: float, baseline: np.ndarray | None) -> dict[str, float]:
    theta, alpha, frontal_total, posterior_total = _powers(values, sfreq)
    if min(theta, alpha, frontal_total, posterior_total) <= 0:
        raise ValueError("EEG band powers must be positive")
    base_theta, base_alpha = (np.nan, np.nan) if baseline is None else _powers(baseline, sfreq)[:2]
    early = _powers(values[:, :int(2 * sfreq)], sfreq)
    late = _powers(values[:, -int(2 * sfreq):], sfreq)
    return dict(zip(EEG_FEATURES, (
        np.log(theta), np.log(alpha), np.log(theta / alpha),
        np.log(theta / base_theta) if base_theta > 0 else np.nan,
        np.log(alpha / base_alpha) if base_alpha > 0 else np.nan,
        theta / frontal_total, alpha / posterior_total,
        np.log(late[0] / early[0]) if min(late[0], early[0]) > 0 else np.nan,
        np.log(late[1] / early[1]) if min(late[1], early[1]) > 0 else np.nan,
    )))


def ppg_pulses(values: np.ndarray, sfreq: float) -> pd.DataFrame:
    """Detect on the full filtered record; retain complete trough-to-trough pulses."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or sfreq <= 16:
        raise ValueError("PPG must be finite and sampled above 16 Hz")
    filtered = sosfiltfilt(butter(4, (0.3, 8.0), fs=sfreq, btype="bandpass", output="sos"), values)
    prominence = max(np.std(filtered) * 0.2, np.finfo(float).tiny)
    peaks, _ = find_peaks(filtered, distance=int(0.3 * sfreq), prominence=prominence)
    widths = peak_widths(filtered, peaks, rel_height=0.5)[0] / sfreq
    rows = []
    for index in range(1, len(peaks) - 1):
        previous, peak, following = peaks[index - 1:index + 2]
        left = previous + np.argmin(filtered[previous:peak])
        right = peak + 1 + np.argmin(filtered[peak + 1:following])
        amplitude = filtered[peak] - filtered[left]
        interval = (peak - previous) / sfreq
        if amplitude > 0 and 0.3 <= interval <= 1.5:
            rows.append({"start": left / sfreq, "end": right / sfreq, "time": peak / sfreq,
                         "previous_time": previous / sfreq,
                         "amplitude": amplitude, "hr": 60 / interval,
                         "width": widths[index], "crest": (peak - left) / sfreq})
    return pd.DataFrame(rows, columns=("start", "end", "time", "previous_time", "amplitude", "hr", "width", "crest"))


def ppg_window_features(pulses: pd.DataFrame, start: float, duration: float,
                        baseline_start: float, prediction_pulses: pd.DataFrame | None = None) -> dict[str, float]:
    candidates = pulses if prediction_pulses is None else prediction_pulses
    selected = candidates[(candidates.start >= start) & (candidates.end <= start + duration)]
    if len(selected) < 3:
        raise ValueError("Fewer than three complete PPG pulses")
    baseline = pulses[(pulses.start >= baseline_start) & (pulses.end <= baseline_start + 3)]
    amplitude = selected.amplitude.to_numpy()
    mean = amplitude.mean()
    baseline_valid = len(baseline) >= 2
    return dict(zip(PPG_FEATURES, (
        np.log(mean), 100 * (mean / baseline.amplitude.mean() - 1) if baseline_valid else np.nan,
        amplitude.std(ddof=1) / mean,
        np.polyfit(selected.time - selected.time.iloc[0], np.log(amplitude), 1)[0],
        selected.hr.mean(), selected.hr.mean() - baseline.hr.mean() if baseline_valid else np.nan,
        selected.width.mean(), selected.crest.mean(),
    )))


def feature_columns(modality: str) -> tuple[str, ...]:
    if modality not in MODALITIES:
        raise ValueError(f"Unknown modality: {modality}")
    return EEG_FEATURES if modality == "eeg" else PPG_FEATURES if modality == "ppg" else EEG_FEATURES + PPG_FEATURES


def select_targets(data: pd.DataFrame, analysis: str, scheme: str,
                   min_samples: int = 6) -> tuple[pd.DataFrame, tuple[str, ...]]:
    from datasets.ds003838_long import SUPPORTED_ANALYSES as LONG_ANALYSES
    if analysis not in ANALYSES + LONG_ANALYSES or scheme not in SCHEMES:
        raise ValueError("Unknown ds003838 analysis or class scheme")
    targets = CLASS_TARGETS[scheme]
    names = tuple({0: "rest", 5: "low_5", 9: "medium_9", 13: "high_13"}[value] for value in targets)
    selected = data[(data.analysis == analysis) & data.target.isin(targets)].copy()
    selected["label"] = selected.target.map({value: i for i, value in enumerate(targets)}).astype(int)
    counts = selected.groupby(["subject", "label"]).trial_id.nunique().unstack(fill_value=0).reindex(columns=range(len(targets)), fill_value=0)
    eligible = counts.index[(counts >= min_samples).all(axis=1)]
    return selected[selected.subject.isin(eligible)].reset_index(drop=True), names


def _slice(raw, start: float, duration: float, channels: tuple[str, ...]) -> np.ndarray | None:
    sfreq = float(raw.info["sfreq"])
    first, last = int(round(start * sfreq)), int(round((start + duration) * sfreq))
    if first < 0 or last > raw.n_times:
        return None
    # Baselines and predictions use the same annotation rejection rule.
    for annotation in raw.annotations:
        if (annotation["description"].lower().startswith("bad")
                and annotation["onset"] < start + duration
                and annotation["onset"] + annotation["duration"] > start):
            return None
    return raw.get_data(picks=list(channels), start=first, stop=last)


def _signature(paths: list[Path], ica_decim: int, max_trials: int | None) -> str:
    sources = []
    for path in paths:
        if path.is_file():
            stat = path.stat()
            sources.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    code = [Path(__file__), Path(__file__).parents[1] / "preprocess.py",
            Path(__file__).parents[1] / "digitalsignalprocessing.py"]
    digest = hashlib.sha256(json.dumps([sources, ica_decim, max_trials]).encode())
    for path in code:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare_features(input_dir: str | Path, cache_dir: str | Path, subjects=None,
                     ica_decim: int = 10, max_trials: int | None = None,
                     long_windows: bool = False, continuous_windows=None) -> pd.DataFrame:
    """Cache each paired recording independently so interrupted preparation resumes."""
    root, output = Path(input_dir), Path(cache_dir)
    if long_windows and max_trials is not None:
        raise ValueError("--max-trials cannot be used with continuous long windows: removing trials would hide condition boundaries")
    if long_windows:
        from datasets.ds003838_long import sample_windows as long_sample_windows
        from datasets.ds003838_long import eeg_features as long_eeg_features, ppg_features as long_ppg_features
        from datasets.ds003838_long import feature_columns as long_feature_columns
        from datasets.ds003838_long import WINDOWS
        continuous_windows = WINDOWS if continuous_windows is None else tuple(continuous_windows)
        all_columns = long_feature_columns("eeg_ppg", max(duration for duration, _ in continuous_windows))
    else:
        all_columns = EEG_FEATURES + PPG_FEATURES
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    output.mkdir(parents=True, exist_ok=True)
    selected = None if subjects is None else {s if s.startswith("sub-") else f"sub-{s}" for s in subjects}
    subject_dirs = [p for p in sorted(root.glob("sub-*")) if selected is None or p.name in selected]
    if selected and selected - {p.name for p in subject_dirs}:
        raise ValueError("Requested subjects not found")
    frames, audits = [], []
    for subject_dir in subject_dirs:
        subject = subject_dir.name
        paths = {(task, modality): subject_dir / modality / f"{subject}_task-{task}_{modality}.set"
                 for task in ("memory", "rest") for modality in ("eeg", "ecg")}
        if not all(p.is_file() for p in paths.values()):
            audits.append({"subject": subject, "status": "excluded", "reason": "paired raw payloads unavailable"})
            continue
        event_paths = [subject_dir / m / f"{subject}_task-memory_events.tsv" for m in ("eeg", "ecg")]
        trials = aligned_trials(*(pd.read_csv(p, sep="\t") for p in event_paths))
        memory = [t for t in trials if t["condition"] == "memory"]
        if max_trials is not None:
            # Balanced, explicit debug subset; never mistaken for the full benchmark.
            keep = {t["trial_id"] for length in (5, 9, 13)
                    for t in [t for t in memory if t["length"] == length][:max_trials]}
            trials = [t for t in trials if t["trial_id"] in keep]
        for task in ("rest", "memory"):
            eeg_path, ppg_path = paths[task, "eeg"], paths[task, "ecg"]
            source_files = [eeg_path, ppg_path, *event_paths]
            source_files += [p.with_suffix(".fdt") for p in (eeg_path, ppg_path)]
            source_files += [subject_dir / modality / f"{subject}_task-{task}_channels.tsv" for modality in ("eeg", "ecg")]
            signature = _signature(source_files, ica_decim, max_trials)
            if long_windows:
                signature = hashlib.sha256((signature + json.dumps(continuous_windows)).encode()
                                           + Path(__file__).with_name("ds003838_long.py").read_bytes()).hexdigest()
            target, audit_path = output / f"{subject}_{task}.csv", output / f"{subject}_{task}.json"
            if target.is_file() and audit_path.is_file() and json.loads(audit_path.read_text()).get("signature") == signature:
                frames.append(pd.read_csv(target, dtype={"trial_id": str}))
                audits.append(json.loads(audit_path.read_text()))
                print(f"[{subject} {task}] reused features", flush=True)
                continue
            print(f"[{subject} {task}] cleaning continuous EEG and detecting PPG pulses", flush=True)
            eeg = mne.io.read_raw_eeglab(eeg_path, preload=False, verbose="ERROR")
            # Only named BIDS EEG channels participate in the average reference.
            channels_path = subject_dir / "eeg" / f"{subject}_task-{task}_channels.tsv"
            channels = pd.read_csv(channels_path, sep="\t")
            eeg.pick(channels.loc[channels.type.str.upper() == "EEG", "name"].tolist())
            eeg.set_channel_types({name: "eeg" for name in eeg.ch_names}, verbose="ERROR")
            if set(EEG_CHANNELS) - set(eeg.ch_names):
                audits.append({"subject": subject, "task": task, "status": "excluded", "reason": "required EEG ROI channels missing"})
                continue
            if max_trials is not None and task == "memory":
                eeg.crop(tmax=min(eeg.times[-1], max(t["onsets"][-1] for t in trials) + 4))
            eeg.load_data()
            try:
                cleaned, qc = clean_eeg_recording(eeg, ica_decim=ica_decim)
            except RecordingQualityError as exc:
                audits.append({"subject": subject, "task": task, "status": "excluded", "reason": str(exc)})
                continue
            del eeg
            ppg = mne.io.read_raw_eeglab(ppg_path, preload=False, verbose="ERROR")
            if "PPG" not in ppg.ch_names:
                raise ValueError(f"PPG channel missing: {ppg_path}")
            ppg_sfreq = float(ppg.info["sfreq"])
            pulses = ppg_pulses(ppg.get_data(picks=["PPG"])[0], ppg_sfreq)
            duration = min(cleaned.n_times / cleaned.info["sfreq"], ppg.n_times / ppg_sfreq)
            windows = (long_sample_windows(trials, duration, task, continuous_windows) if long_windows
                       else sample_windows(trials, duration if task == "rest" else None))
            windows = windows[windows.task == task]
            rows, excluded, excluded_by_duration = [], {}, {}
            # Sequence and accumulated rows at the same instant share extracted features.
            extracted = {}
            for window in windows.to_dict("records"):
                key = (window["start"], window["duration"], window["baseline_start"])
                if key not in extracted:
                    reason = None
                    values = _slice(cleaned, window["start"], window["duration"], EEG_CHANNELS)
                    if values is None or window["start"] + window["duration"] > duration:
                        extracted[key] = None
                        reason = "incomplete_or_bad_eeg"
                    else:
                        baseline = _slice(cleaned, window["baseline_start"], 3.0, EEG_CHANNELS)
                        try:
                            if long_windows:
                                features = long_eeg_features(values, cleaned.info["sfreq"], baseline)
                                features.update(long_ppg_features(pulses, window["start"], window["duration"], window["baseline_start"]))
                            else:
                                features = eeg_features(values, cleaned.info["sfreq"], baseline)
                                features.update(ppg_window_features(pulses, window["start"], window["duration"], window["baseline_start"]))
                        except ValueError as exc:
                            reason = str(exc)
                            features = None
                        extracted[key] = features
                    if reason is not None:
                        excluded[reason] = excluded.get(reason, 0) + 1
                        by_duration = excluded_by_duration.setdefault(f"{window['duration']:g}s", {})
                        by_duration[reason] = by_duration.get(reason, 0) + 1
                if extracted[key] is not None:
                    window_id = window.get("window_number", window["digit_position"])
                    rows.append({"subject": subject, "sample_id": f"{subject}-{task}-{window['analysis']}-{window['trial_id']}-{window_id}",
                                 **window, **extracted[key]})
            frame = pd.DataFrame(rows, columns=("subject", "sample_id", *windows.columns, *all_columns))
            temporary = target.with_suffix(".partial.csv")
            frame.to_csv(temporary, index=False)
            temporary.replace(target)
            audit = {"subject": subject, "task": task, "status": "prepared", "signature": signature,
                     "source_eeg": str(eeg_path.resolve()), "source_ppg": str(ppg_path.resolve()),
                     "samples": len(frame), "excluded_windows": excluded,
                     "excluded_by_duration": excluded_by_duration,
                     "retained_by_duration": {f"{seconds:g}s": int(count) for seconds, count in frame.groupby("duration").size().items()}, "qc": qc}
            audit_path.write_text(json.dumps(audit, indent=2, default=str))
            frames.append(frame)
            audits.append(audit)
            print(f"[{subject} {task}] retained {len(frame)} analysis samples", flush=True)
            del cleaned, ppg, pulses
    (output / "preprocessing_qc.json").write_text(json.dumps(audits, indent=2, default=str))
    if not frames or not any(len(frame) for frame in frames):
        raise ValueError("No paired ds003838 samples survived preparation; inspect preprocessing_qc.json")
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(output / "features.csv", index=False)
    return result
