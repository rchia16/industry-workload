"""Local sensor inventory and recording clocks for the window experiment CLI."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

SENSORS = {
    "ds003838": ("eeg", "ecg", "ppg", "pupil", "gaze"),
    "ds009191": ("fnirs",),
    "cog": ("eeg", "ecg"),
    "universe": ("eeg", "ppg", "eda", "temp", "hr", "acc", "gyro", "wrist"),
    "hal": ("eeg", "eog", "ppg", "red", "spo2", "acc", "gyro", "quat"),
}
MUSE = {"eeg", "acc", "gyro"}


def recordings(dataset, root, subjects, rest="open"):
    """Yield subject, session, task, condition, source file and ZIP prefix."""
    if dataset == "ds009191":
        from datasets.ds009191 import inventory

        yield from sorted(inventory(root, subjects)[0])
        return
    if dataset == "universe":
        from datasets.unive import UNIVE_RECORDINGS

        for archive in sorted(root.glob("UNIVERSE_*.zip")):
            with ZipFile(archive) as z:
                bases = sorted(
                    {p.split("/Labeled/")[0] for p in z.namelist() if "/Labeled/" in p and "/Lab" in p}
                )
                prefixes = {p.rsplit("/", 1)[0] for p in z.namelist() if p.endswith(".pickle")}
            for base in bases:
                subject, session = base.split("/")[-2:]
                if subjects and subject not in subjects:
                    continue
                for folder, task, _, level in UNIVE_RECORDINGS:
                    if folder == "eye_closing":
                        continue
                    prefix = f"{base}/Labeled/{folder}"
                    if prefix in prefixes:
                        yield (
                            subject,
                            session,
                            task,
                            {0: "low", 2: "high", None: "rest"}[level],
                            archive,
                            prefix,
                        )
        return
    if dataset == "hal":
        from datasets.hal import recordings as hal_recordings

        seen = set()
        for person, task, condition, path, baseline in hal_recordings(root, subjects):
            if not person.startswith("P"):
                continue
            if person not in seen and baseline.is_file():
                yield person, "1", "rest", "rest", baseline, ""
            seen.add(person)
            yield person, "1", task, "low" if condition == "level0" else "high", path, ""
        return
    for folder in sorted(root.glob("sub-*")):
        if subjects and folder.name not in subjects:
            continue
        if dataset == "cog":
            from datasets.cog import COG_RECORDINGS
            from prepare_datasets.prepare import COG_DUPLICATES

            if folder.name in COG_DUPLICATES:
                continue
            for session in sorted(folder.glob("ses-*")):
                for name, task, condition, level, _ in COG_RECORDINGS:
                    if level not in (0, 2) and not condition.endswith("eyes-" + rest):
                        continue
                    path = session / "eeg" / name
                    if path.is_file():
                        yield (
                            folder.name,
                            session.name,
                            task,
                            {0: "low", 2: "high", None: "rest"}[level],
                            path,
                            "",
                        )
        else:
            for task in ("rest", "memory"):
                yield folder.name, "1", task, task, folder, ""


def hal_streams(path, sensors, rest, audit):
    from datasets.hal import read_streams

    kinds = {
        "eeg": "eeg",
        "eog": "eeg",
        "ppg": "ppg",
        "red": "ppg",
        "spo2": "ppg",
        "acc": "accelerometer",
        "gyro": "gyroscope",
        "quat": "quaternion",
    }
    raw, bounds = read_streams(path, baseline=rest, requested={kinds[s] for s in sensors}, audit=audit)
    streams = {}
    for name in sorted(sensors):
        if kinds[name] not in raw:
            continue
        item = raw[kinds[name]]
        labels = item["channels"]
        if name == "eeg":
            picks = [i for i, c in enumerate(labels) if c.upper() != "EOG"]
        elif name == "spo2":
            # Keep both raw wavelengths on the same XDF clock.
            picks = [labels.index("red"), labels.index("ir")]
        elif name in ("eog", "ppg", "red"):
            wanted = {"eog": "eog", "ppg": "ir", "red": "red"}[name]
            picks = [i for i, c in enumerate(labels) if c.lower() == wanted]
        else:
            picks = list(range(len(labels)))
        if picks:
            streams[name] = (item["times"], item["values"][:, picks], item["fs"], [labels[i] for i in picks])
    if not streams:
        raise ValueError("No requested HAL signals")
    if rest:
        bounds = [
            (min(s[0][0] for s in streams.values()), max(s[0][-1] for s in streams.values()), "baseline")
        ]
    return streams, bounds


def universe_streams(path, prefix, sensors):
    specs = {
        "eeg": (["muse_" + c + "_RAW" for c in ("TP9", "AF7", "AF8", "TP10")], 256, 1e-6),
        "acc": (["muse_ACC_" + a for a in "XYZ"], 256, 9.80665),
        "gyro": (["muse_GYRO_" + a for a in "XYZ"], 256, np.pi / 180),
        "wrist": (["e4_ACC_" + a for a in "XYZ"], 32, 1.0),
        "ppg": (["e4_BVP"], 64, 1.0),
        "temp": (["e4_TEMP"], 4, 1.0),
        "eda": (["e4_EDA"], 4, 1.0),
        "hr": (["e4_HR"], 1, 1.0),
    }
    streams = {}
    with ZipFile(path) as z:
        for name in sorted(sensors):
            keys, rate, scale = specs[name]
            series = []
            try:
                for key in keys:
                    with z.open(f"{prefix}/{key}.pickle") as f:
                        series.append(pd.read_pickle(f))
            except KeyError:
                continue
            data = pd.concat(series, axis=1, join="inner")
            if data.empty or not pd.api.types.is_integer_dtype(data.index):
                continue
            labels = [key.split("_")[1] for key in keys] if name == "eeg" else keys
            streams[name] = (data.index.to_numpy(float), data.to_numpy(float) * scale, rate, labels)
    original = streams.copy()
    for name, (indices, x, fs, labels) in original.items():
        muse = name in MUSE
        # Preserve within-device offsets, align device origins only by explicit opt-in.
        origin = min(s[0][0] for k, s in original.items() if (k in MUSE) == muse)
        streams[name] = ((indices - origin) / (256 if muse else 64), x, fs, labels)
    return streams


def raw_streams(raw, sensors):
    streams = {}
    for name in sorted(sensors):
        labels = [
            c
            for c, kind in zip(raw.ch_names, raw.get_channel_types())
            if (name == "eeg" and kind == "eeg" and not c.lower().startswith("ecg"))
            or (name == "ecg" and c.lower().startswith("ecg"))
            or (name == "ppg" and c.upper() == "PPG")
        ]
        if labels:
            streams[name] = (None, raw, raw.info["sfreq"], labels)
    return streams


def digit_streams(folder, task, sensors, audit, files):
    import h5py
    import mne

    from datasets.ds003838 import aligned_trials, parse_trials
    from datasets.ds003838_long import condition_runs
    from datasets.pupil import eye_streams, pupil_only_windows

    streams, events = {}, []
    stem = f"{folder.name}_task-{task}"
    for kind, wanted in (("eeg", {"eeg"}), ("ecg", {"ecg", "ppg"})):
        path = folder / kind / f"{stem}_{kind}.set"
        if path.is_file() and sensors & wanted:
            # MNE loads embedded .set arrays eagerly even with preload=False.
            if h5py.is_hdf5(path):
                h = files.enter_context(h5py.File(path, "r", rdcc_nbytes=16 * 1024**2))
                group = h.get("EEG", h)
                fs = float(group["srate"][0, 0])
                labels = [bytes(h[ref][:]).decode("utf-16-le") for ref in group["chanlocs/labels"][:].ravel()]
                if group["data"].shape != (int(group["pnts"][0, 0]), len(labels)):
                    raise ValueError("Invalid embedded EEGLAB channel layout")
                for name in sorted(sensors & wanted):
                    if name == "eeg" or name.upper() in labels:
                        streams[name] = (None, group["data"], fs, labels)
            else:
                raw = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
                streams.update(raw_streams(raw, sensors & wanted))
            if task == "memory":
                events.append(pd.read_csv(path.with_name(stem + "_events.tsv"), sep="\t"))
    pupil = folder / "pupil" / f"{stem}_pupil.tsv"
    if sensors & {"gaze", "pupil"} and pupil.is_file():
        try:
            streams.update(eye_streams(folder, pupil, sensors))
        except ValueError as error:
            audit.append({"status": "eye_alignment_failed", "reason": str(error)})
    if not streams:
        raise ValueError("No requested digit-span signals")
    end = recording_end(streams)
    if task == "rest":
        return streams, [(0.0, end, "rest")]
    if not events:
        for kind in ("eeg", "ecg"):
            path = folder / kind / f"{stem}_events.tsv"
            if path.exists():
                events.append(pd.read_csv(path, sep="\t"))
                break
    if not events:
        frame = pupil_only_windows(folder)
        frame["trial_type"] = (
            frame.condition + " " + frame.digit_position.astype(str) + "/" + frame.workload_level.astype(str)
        )
        events.append(frame)
    trials = aligned_trials(*events) if len(events) == 2 else parse_trials(events[0])
    bounds = [
        (r["start"], r["end"], "low" if r["sequence_length"] == 5 else "high")
        for r in condition_runs(trials, end)
        if r["sequence_length"] in (5, 13)
    ]
    return streams, bounds


def recording_end(streams):
    if not streams:
        raise ValueError("No usable sensor streams")
    return max(
        (x.n_times if hasattr(x, "n_times") else x.shape[0]) / fs if t is None else t[-1] + 1 / fs
        for t, x, fs, _ in streams.values()
    )


def load_recording(dataset, path, prefix, task, level, sensors, audit, files, include_task_rest=False):
    if dataset == "ds009191":
        from datasets.ds009191 import load_recording as load_fnirs

        return load_fnirs(path, audit, task, include_task_rest)
    if dataset == "ds003838":
        return digit_streams(path, task, sensors, audit, files)
    if dataset == "hal":
        streams, bounds = hal_streams(path, sensors, level == "rest", audit)
        return streams, [(a, b, level) for a, b, _ in bounds]
    if dataset == "universe":
        streams = universe_streams(path, prefix, sensors)
    else:
        from datasets.cog import load_eeglab

        streams = raw_streams(load_eeglab(path), sensors)
    return streams, [(0.0, recording_end(streams), level)]
