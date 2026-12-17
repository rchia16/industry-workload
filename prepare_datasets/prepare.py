"""
Prepare continuous EEG/PPG windows and a quality/feasibility audit.

HAL_ROOT = /data/raqchia/datasets/raw/hal-mwl
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

# Direct script execution uses only this standalone repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from datasets.dataset import save_table
from preprocessing.eeg import clean_eeg_recording, RecordingQualityError
from preprocessing.features import eeg_features, ppg_features, VERSION
from preprocessing.windows import window_starts, valid_eeg_slice, continuous_runs


COG_DUPLICATES = {f"sub-{i:02d}" for i in (*range(18, 25), 27)}

DEFAULT_PPG_FS = 64


def clean_cached(raw, source, args, suffix=""):
    """Resume continuous cleaning only when source, code and settings match."""
    import mne
    path = Path(str(source).split("::")[0])
    sources = [path, path.with_suffix(".fdt")]
    signature = {
        "source": str(source), "run": suffix, "ica_decim": args.ica_decim,
        "sparse": args.dataset == "unive",
        "sources": [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sources if p.is_file()],
        "code": {name: hashlib.sha256((Path(__file__).resolve().parents[1] /
                  "preprocessing" / name).read_bytes()).hexdigest() for name in ("eeg.py", "dsp.py")},
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = args.output.parent / "cleaned_cache"
    cache.mkdir(exist_ok=True)
    fif, metadata_path = cache / f"{key}_raw.fif", cache / f"{key}.json"
    if fif.exists() and metadata_path.exists():
        return mne.io.read_raw_fif(fif, preload=False, verbose="ERROR"), json.loads(metadata_path.read_text())["qc"]
    cleaned, qc = clean_eeg_recording(raw, ica_decim=args.ica_decim,
                                      sparse_eeg=args.dataset == "unive")
    cleaned.save(fif, overwrite=True, fmt="double", verbose="ERROR")
    metadata_path.write_text(json.dumps({"signature": signature, "qc": qc}, default=str, indent=2))
    return cleaned, qc


def save_signal(row, values, fs, args, channels):
    if not getattr(args, "save_eeg", False):
        return
    name = hashlib.sha256(row["sample_id"].encode()).hexdigest() + ".npy"
    signal_dir = args.output.parent / "signals"
    signal_dir.mkdir(exist_ok=True)
    np.save(signal_dir / name, values.astype(np.float32))
    row["eeg_signal"] = f"signals/{name}"
    row["eeg_sfreq"] = fs
    row["eeg_channels"] = json.dumps(list(channels))


def metadata(dataset, subject, session, task, condition, label, source, start, duration):
    recording = f"{dataset}:{subject}:{session}:{task}:{condition}:{source}"
    return dict(dataset=dataset, subject=f"{dataset}:{subject}", session=str(session),
                recording_id=recording, task=task, condition=condition, label=label,
                label_source="condition_endpoints" if dataset != "stew" else "rest_vs_simkap",
                sample_id=f"{recording}:{start:.6f}:{duration:g}", start=start, duration=duration,
                source=str(source), quality_status="accepted")


def add_windows(raw, record, args, audit, ppg=None, baseline=None):
    rows = []
    cleaned, qc = clean_cached(raw, record["source"], args)
    audit.append({"source": record["source"], "status": "eeg_cleaned", "qc": qc})
    channels = args.channels or cleaned.copy().pick("eeg").ch_names
    if set(channels) - set(cleaned.ch_names):
        raise ValueError("Requested EEG channels missing")
    end = cleaned.n_times / cleaned.info["sfreq"]
    if ppg is not None:
        end = min(end, len(ppg) / DEFAULT_PPG_FS)
    for duration in args.durations:
        accepted_before = len(rows)
        starts = window_starts(0, end, duration, duration * .25)
        if not len(starts):
            audit.append({"source": record["source"], "duration": duration, "status": "too_short"})
        for start in starts:
            try:
                values = valid_eeg_slice(cleaned, start, duration, channels)
                features = eeg_features(values, cleaned.info["sfreq"], channels)
                if ppg is not None:
                    ppg_window = ppg[
                        round(start*DEFAULT_PPG_FS):round((start+duration)*DEFAULT_PPG_FS)
                    ]
                    p = ppg_features(ppg_window,
                                     DEFAULT_PPG_FS, duration,
                                     sign=baseline[1],
                                     extended=args.extended_prv)

                    features.update({f"ppg_{key}": value for key, value in p.items()})
                    if args.calibration == "rest":
                        features["ppg_rate_baseline_change_bpm"] = p["rate_bpm"] - baseline[0][0]
                row = metadata(**record, start=float(start), duration=duration)
                save_signal(row, values, cleaned.info["sfreq"], args, channels)
                rows.append({**row, **features})
            except ValueError as error:
                audit.append({"source": record["source"], "duration": duration,
                              "start": float(start), "status": "rejected", "reason": str(error)})
        audit.append({**record, "duration": duration, "status": "duration_summary",
                      "candidate_windows": len(starts), "accepted_windows": len(rows)-accepted_before})
    return rows


def prepare_public(args, audit):
    if args.dataset == "cog":
        from datasets.cog import load_cog_dset
        records = load_cog_dset(args.input)
        records = records[~records.subject.isin(COG_DUPLICATES)]
    elif args.dataset == "stew":
        from datasets.stew import load_stew_dset
        records = load_stew_dset(args.input)
    else:
        from datasets.unive import load_unive_dset
        records = load_unive_dset(args.input)
    if args.subjects:
        records = records[records.subject.isin(args.subjects)]
    if records.empty:
        raise ValueError("No requested recordings found")
    if args.epochs_only:
        from prepare_datasets.epochs import prepare_recordings
        from preprocessing.eeg import signal_processing
        if args.dataset == "cog":
            loader, processor = None, signal_processing
        elif args.dataset == "stew":
            from datasets.stew import load_stew_raw
            loader, processor = load_stew_raw, signal_processing
        else:
            from datasets.unive import load_unive_raw
            from functools import partial
            loader, processor = load_unive_raw, partial(signal_processing, sparse_eeg=True)
        result = prepare_recordings(records, args.output.parent, args.output.name,
                                    processor=processor, raw_loader=loader)
        if result["skipped_quality"]:
            raise ValueError("Epoch preparation skipped recordings; inspect preprocessing_qc.csv")
        return None
    baselines = {}
    if args.dataset == "unive" and args.unive_pairing == "task-relative":
        from datasets.unive_ppg import discover_unive_segments, read_unive_bvp
        from preprocessing.ppg_reference import calibrate
        segments = discover_unive_segments(args.input, args.subjects)
        for segment in segments if args.calibration == "rest" else []:
            if segment.context in ("Lab1", "Lab2") and segment.condition == "rest":
                values = read_unive_bvp(segment)
                if len(values) >= 60 * DEFAULT_PPG_FS:
                    try:
                        baseline, sign = calibrate(
                            values[:60 * DEFAULT_PPG_FS], DEFAULT_PPG_FS)
                        baseline[0] = ppg_features(
                            values[:60 * DEFAULT_PPG_FS], DEFAULT_PPG_FS, 60, sign
                        )["rate_bpm"]
                        baselines[(segment.subject, segment.context)] = (baseline, sign)
                    except ValueError as error:
                        audit.append({"source": segment.member, "status": "invalid_baseline", "reason": str(error)})
        by_segment = {(s.subject, s.context, s.source_condition): s for s in segments}
    rows = []
    for _, record in records.iterrows():
        if args.dataset == "cog":
            if record.task not in ("n-back", "matb") or record.workload_level not in (0, 2):
                continue
            raw, label = record.eeg, int(record.workload_level == 2)
        elif args.dataset == "stew":
            from datasets.stew import load_stew_raw
            raw, label = load_stew_raw(record), int(record.condition == "multitasking")
        else:
            from datasets.unive import load_unive_raw
            if pd.isna(record.workload_level) or record.workload_level not in (0, 2):
                continue
            raw, label = load_unive_raw(record), int(record.workload_level == 2)
        ppg, reference = None, None
        if args.dataset == "unive" and args.unive_pairing == "task-relative":
            reference = (baselines.get((record.subject, record.session)) if args.calibration == "rest"
                         else (np.full(6, np.nan), args.ppg_sign))
            segment = by_segment.get((record.subject, record.session, Path(record.member_prefix).name))
            if reference is None or segment is None:
                audit.append({"source": record.eeg_path, "status": "missing_paired_ppg_or_baseline"})
                continue
            ppg = read_unive_bvp(segment)
        info = dict(dataset=args.dataset, subject=record.subject, session=record.session,
                    task=record.task, condition=record.condition, label=label, source=record.eeg_path)
        try:
            rows.extend(add_windows(raw, info, args, audit, ppg, reference))
        except (RecordingQualityError, ValueError) as error:
            audit.append({"source": record.eeg_path, "status": "recording_rejected", "reason": str(error)})
        print(f"Prepared {record.subject} {record.task} {record.condition}", flush=True)
    return rows


def prepare_hal(args, audit):
    from datasets.hal import recordings, read_streams, eeg_raw
    from preprocessing.motion import bounded_samples, imu_features, normalize_imu, IMU_FEATURES
    from preprocessing.ppg_reference import calibrate, calculate_spo2
    rows, references = [], {}
    use_rest = getattr(args, "calibration", "rest") == "rest"
    candidates = recordings(args.input, args.subjects)
    if getattr(args, "max_recordings", None):
        from itertools import islice
        candidates = islice(candidates, args.max_recordings)
    for subject, task, condition, source, rest in candidates:
        try:
            if subject not in references and not use_rest:
                references[subject] = {
                    name: (np.full(6, np.nan), args.ppg_sign) for name in ("red", "ir")
                }
            if subject not in references:
                streams, _ = read_streams(rest, baseline=True, motion=args.motion)
                rest_ppg = streams["ppg"]
                rest_fs = rest_ppg["fs"]
                times = rest_ppg["times"]
                reference = None
                for a, b in continuous_runs(times, rest_fs):
                    for start in window_starts(times[a], times[b-1] + 1/rest_fs, 60, 5):
                        try:
                            samples = bounded_samples(rest_ppg, start, 60)
                            ref = {"red": calibrate(samples[:, 0], rest_fs),
                                   "ir": calibrate(samples[:, 1], rest_fs)}
                            for index, name in enumerate(("red", "ir")):
                                ref[name][0][0] = ppg_features(
                                    samples[:, index], rest_fs, 60, ref[name][1])["rate_bpm"]
                            if args.motion:
                                acc = bounded_samples(streams["accelerometer"], start, 60)
                                gyro = bounded_samples(streams["gyroscope"], start, 60)
                                ref["gyro_bias"] = gyro.mean(axis=0)
                                ref["imu"] = imu_features(acc, streams["accelerometer"]["fs"],
                                                          gyro, streams["gyroscope"]["fs"], ref["gyro_bias"])
                            ref["spo2"] = calculate_spo2(samples, rest_fs)
                            reference = ref
                            audit.append({"subject": subject, "source": str(rest),
                                          "status": "baseline_ok", "start": float(start), "duration": 60,
                                          "spo2_percent": ref["spo2"] if np.isfinite(ref["spo2"]) else None})
                            break
                        except ValueError:
                            continue
                    if reference is not None:
                        break
                if reference is None:
                    raise ValueError("No valid joint measured 60-second rest")
                references[subject] = reference
            reference = references[subject]
            streams, bounds = read_streams(source, motion=args.motion)
            ppg_fs = streams["ppg"]["fs"]
            for first, last in continuous_runs(streams["eeg"]["times"], streams["eeg"]["fs"]):
                raw, origin = eeg_raw(streams["eeg"], first, last)
                cleaned, qc = clean_cached(raw, source, args, f"{first}:{last}")
                audit.append({"source": str(source), "status": "eeg_cleaned", "qc": qc})
                channels = args.channels or cleaned.ch_names
                stop = origin + cleaned.n_times / cleaned.info["sfreq"]
                for begin, end, status in bounds:
                    for duration in args.durations:
                        accepted_before = len(rows)
                        starts = window_starts(max(origin, begin), min(stop, end), duration, duration * .25)
                        if not len(starts):
                            audit.append({"source": str(source), "duration": duration, "status": "too_short"})
                        for start in starts:
                            try:
                                values = valid_eeg_slice(cleaned, start-origin, duration, channels)
                                features = eeg_features(values, cleaned.info["sfreq"], channels)
                                ppg = bounded_samples(streams["ppg"], start, duration)
                                for channel, prefix in ((0, "red_"), (1, "ppg_")):
                                    name = "red" if channel == 0 else "ir"
                                    p = ppg_features(ppg[:, channel], ppg_fs, duration,
                                                     reference[name][1], args.extended_prv)
                                    features.update({prefix + key: value for key, value in p.items()})
                                    if use_rest:
                                        features[prefix + "rate_baseline_change_bpm"] = p["rate_bpm"] - reference[name][0][0]
                                spo2 = calculate_spo2(ppg, ppg_fs)
                                features["spo2_percent"] = spo2
                                if use_rest:
                                    features["spo2_baseline_change_pp"] = spo2 - reference["spo2"]
                                if not np.isfinite(spo2):
                                    audit.append({"source": str(source), "duration": duration,
                                                  "start": float(start), "status": "spo2_unavailable"})
                                if args.motion:
                                    a, g = streams["accelerometer"], streams["gyroscope"]
                                    motion = imu_features(bounded_samples(a, start, duration), a["fs"],
                                                          bounded_samples(g, start, duration), g["fs"],
                                                          reference["gyro_bias"])
                                    # Rate-normalize integrated angular path for comparability to 60s rest.
                                    motion[3] /= duration
                                    base = reference["imu"].copy()
                                    base[3] /= 60
                                    features.update(dict(zip(("imu_" + name for name in IMU_FEATURES),
                                                             normalize_imu(motion, base))))
                                row = metadata("hal", subject, "session", task, condition,
                                               int(condition == "level2"), str(source), float(start), duration)
                                save_signal(row, values, cleaned.info["sfreq"], args, channels)
                                rows.append({**row, **features})
                            except ValueError as error:
                                audit.append({"source": str(source), "duration": duration, "start": float(start),
                                              "status": "window_rejected", "reason": str(error)})
                        audit.append({"subject": subject, "task": task, "condition": condition,
                                      "source": str(source), "duration": duration, "status": "duration_summary",
                                      "candidate_windows": len(starts),
                                      "accepted_windows": len(rows)-accepted_before})
        except (ValueError, FileNotFoundError, RecordingQualityError) as error:
            audit.append({"source": str(source), "status": "recording_rejected", "reason": str(error)})
        print(f"Prepared HAL {subject} {task} {condition}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cog", "stew", "unive", "hal", "ds003838"), required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--durations", nargs="+", type=int, default=[20, 60, 120])
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--max-recordings", type=int,
                        help="HAL smoke limit; marks preparation as partial")
    parser.add_argument("--channels", nargs="+")
    parser.add_argument("--ica-decim", type=int, default=10)
    parser.add_argument("--extended-prv", action="store_true")
    parser.add_argument("--calibration", choices=("rest", "none"), default="rest")
    parser.add_argument("--ppg-sign", type=int, choices=(-1, 1), default=1,
                        help="Fixed source polarity for uncalibrated PPG")
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--save-eeg", action="store_true")
    parser.add_argument("--epochs-only", action="store_true",
                        help="Reproduce original 4-second EEG epochs; --output is the manifest .pkl path")
    parser.add_argument("--unive-pairing", choices=("none", "task-relative"), default="none")
    args = parser.parse_args()
    if not args.input.is_dir() or any(d < 4 for d in args.durations) or args.ica_decim < 1:
        parser.error("Input must exist; durations >= 4 and ICA decimation >= 1")
    if len(args.durations) != len(set(args.durations)):
        parser.error("Duplicate window durations")
    if args.max_recordings is not None and (args.max_recordings < 1 or args.dataset != "hal"):
        parser.error("--max-recordings must be positive and applies only to HAL")
    if args.epochs_only and (args.dataset not in ("cog", "stew", "unive") or args.output.suffix != ".pkl"):
        parser.error("--epochs-only requires COG, STEW or UNIVE and a .pkl output")
    if args.motion and (args.dataset != "hal" or args.calibration != "rest"):
        parser.error("Motion features require HAL and measured rest calibration")
    if args.dataset == "ds003838" and (args.calibration != "rest" or args.save_eeg or args.channels):
        parser.error("ds003838 reproduction preserves its original baseline/ROI and does not export EEG arrays")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit, rows = [], []
    try:
        if args.dataset == "ds003838":
            from datasets.ds003838 import prepare_features
            data = prepare_features(args.input, args.output.parent / "ds003838_cache",
                                    subjects=args.subjects, ica_decim=args.ica_decim,
                                    long_windows=True, continuous_windows=[(d, d*.25) for d in args.durations])
            data = data[data.target.isin((5, 13))].copy()
            for row in data.to_dict("records"):
                info = metadata("ds003838", row["subject"], "session", "memory",
                                str(row["target"]), int(row["target"] == 13),
                                str(args.input / row["subject"]), row["start"], row["duration"])
                rows.append({**row, **info})
            version = "ds003838_reference_v1"
        else:
            rows = prepare_hal(args, audit) if args.dataset == "hal" else prepare_public(args, audit)
            version = VERSION
            if args.epochs_only:
                return
        if not rows:
            raise ValueError("No windows accepted; inspect audit")
        data = pd.DataFrame(rows)
        parameters = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        parameters["partial_run"] = bool(args.subjects or args.max_recordings)
        save_table(data, args.output, version, parameters)
        data.groupby(["dataset", "subject", "task", "condition", "duration"]).size().rename(
            "accepted_windows").to_csv(args.output.with_suffix(".feasibility.csv"))
        summaries = [row for row in audit if row["status"] == "duration_summary"]
        if summaries:
            pd.DataFrame(summaries).to_csv(args.output.with_suffix(".coverage.csv"), index=False)
        cohorts = []
        for duration in args.durations:
            for task in sorted(data.task.unique()):
                selected = data[data.duration.eq(duration) & data.task.eq(task)]
                counts = selected.groupby("subject").label.nunique()
                cohorts.append({"duration": duration, "task": task,
                                "accepted_windows": len(selected),
                                "participants_with_both_classes": int(counts.eq(2).sum()),
                                "status": "available" if counts.eq(2).any() else "unavailable",
                                "reason": "" if counts.eq(2).any() else "No participant has both endpoint classes"})
        pd.DataFrame(cohorts).to_csv(args.output.with_suffix(".cohorts.csv"), index=False)
    finally:
        args.output.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
