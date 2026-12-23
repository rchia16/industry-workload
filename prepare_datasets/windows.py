"""Extract one recording at a time. Retain rejected windows for calibration accounting."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from datasets.dataset import feature_family
from datasets.recordings import SENSORS, load_recording, recordings
from preprocessing.features import sensor_features
from preprocessing.representations import components, settings
from preprocessing.windows import valid_eeg_slice, window_starts


def extract(sensor, stream, start, duration, representations=("standard",)):
    if sensor == "fnirs":
        from datasets.ds009191 import window_features

        return window_features(stream, start, duration)
    times, x, fs, channels = stream
    if times is None and not hasattr(x, "get_data"):
        left, size = round(start * fs), round(duration * fs)
        if left < 0 or left + size > x.shape[0]:
            raise ValueError("Incomplete embedded EEGLAB window")
        values = x[left : left + size].astype(float) * 1e-6
        if sensor != "eeg":
            values = values[:, [channels.index(sensor.upper())]]
    elif times is None:
        values = valid_eeg_slice(x, start, duration, channels).T
    else:
        a, b = np.searchsorted(times, [start - 1e-8, start + duration - 1e-8])
        t, values = times[a:b], x[a:b]
        if sensor in ("pupil", "gaze"):
            from datasets.pupil import eye_features

            return eye_features(sensor, t, values, duration)
        limit = max(3 / fs, 0.02) if sensor in ("gyro", "acc", "quat") else 3 / fs
        if (
            len(t) < 0.95 * duration * fs
            or t[0] - start > 2 / fs
            or start + duration - t[-1] > 2 / fs
            or np.any(np.diff(t) > limit)
        ):
            raise ValueError("Incomplete window or signal gap")
        if not np.isclose(t, start + np.arange(len(t)) / fs, atol=1e-6, rtol=0).all() or len(t) != round(
            duration * fs
        ):
            grid = start + np.arange(round(duration * fs)) / fs
            values = np.column_stack([np.interp(grid, t, v) for v in values.T])
    return sensor_features(sensor, values, fs, duration, channels, representations)


def recording_rows(args, record, audit, files):
    subject, session, task, condition, path, prefix = record
    streams, bounds = load_recording(
        args.dataset, path, prefix, task, condition, set(args.sensors), audit, files,
        **({"include_task_rest": True} if getattr(args, "include_task_rest", False) else {}),
    )
    for name in sorted(set(args.sensors) - streams.keys()):
        audit.append(dict(sensor=name, status="missing"))
    if "eeg" in streams:
        audit.append(dict(sensor="eeg", input_rate_hz=float(streams["eeg"][2])))
    if not bounds:
        raise ValueError("No usable condition intervals")
    for sensor, (times, _, _, _) in list(streams.items()):
        if times is not None and (not np.isfinite(times).all() or np.any(np.diff(times) < 0)):
            audit.append(dict(sensor=sensor, status="invalid_timestamps"))
            del streams[sensor]
    identity = f"{args.dataset}:{subject}:{session}:{prefix or path.name}"
    if args.dataset in ("ds003838", "hal"):
        identity += ":" + task
    rows = []
    for left, right, level in bounds:
        if args.dataset == "ds009191":
            from datasets.ds009191 import CONDITIONS

            condition = CONDITIONS[task][level]
        starts = window_starts(left, right, args.window, args.stride)
        if not len(starts):
            audit.append(dict(status="too_short", start=left, end=right))
        for start in starts:
            row = dict(
                dataset=args.dataset,
                subject=subject,
                session=session,
                task=task,
                condition=condition,
                level=level,
                recording_id=identity,
                interval_start=left,
                interval_end=right,
                start=start,
                duration=args.window,
                sample_id=f"{identity}:{start:.7f}:{args.window:g}",
            )
            for sensor, stream in sorted(streams.items()):
                try:
                    row.update(extract(sensor, stream, start, args.window, args.representations))
                except ValueError as error:
                    audit.append(dict(status="rejected", sensor=sensor, start=start, reason=str(error)))
            rows.append(row)
    return rows


def cache_key(record, args, code):
    *_, path, prefix = record
    sources = [path]
    if path.is_dir():
        sources = sorted(p for p in path.glob("*/*") if p.is_file())
    elif path.suffix == ".set":
        sources.append(path.with_suffix(".fdt"))
    elif args.dataset == "ds009191":
        from datasets.ds009191 import sidecars

        sources.extend(sidecars(path))
    signature = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in sources if p.is_file()]
    key = [
        code,
        list(record[:4]),
        signature,
        prefix,
        args.sensors,
        args.window,
        args.stride,
        args.representations,
    ]
    if args.dataset == "ds009191":
        key.append(getattr(args, "include_task_rest", False))
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def prepare(args):
    if not args.input.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {args.input}")
    if getattr(args, "include_task_rest", False) and args.dataset != "ds009191":
        raise ValueError("--include-task-rest requires ds009191")
    available = SENSORS[args.dataset]
    if args.sensors == ["all"]:
        args.sensors = list(available)
    elif args.dataset == "hal" and {"red", "ppg"} <= set(args.sensors) and "spo2" not in args.sensors:
        args.sensors = [*args.sensors, "spo2"]
    args.representations = components(args.representations)
    comparison = bool(set(args.representations) - {"standard"})
    if comparison and "eeg" not in args.sensors:
        raise ValueError("EEG representations require the eeg sensor")
    if set(args.sensors) - set(available):
        raise ValueError(f"Supported sensors for {args.dataset}: {' '.join(available)}")
    if not 0 < args.stride <= args.window or args.window < 4 or not np.isfinite(args.window):
        raise ValueError("Require window >= 4 and 0 < stride <= window")
    published = coverage = None
    audit = []
    if args.dataset == "ds009191":
        from datasets.ds009191 import CONDITIONS, inventory

        tasks = args.tasks or ["nback"]
        if set(tasks) - CONDITIONS.keys():
            raise ValueError("ds009191 supports --tasks nback intelligence")
        published, audit, coverage = inventory(args.input, args.subjects, tasks)
        sources = sorted(published)
        for split, counts in coverage.items():
            print(f"{split}: {counts['ready']}/{counts['expected']} ds009191 recordings ready", flush=True)
    else:
        sources = list(recordings(args.dataset, args.input, args.subjects, args.rest))
    if args.tasks and published is None:
        sources = [r for r in sources if r[2] in args.tasks or r[3] == "rest"]
        missing = set(args.tasks) - {r[2] for r in sources}
        if missing:
            raise ValueError(f"No recordings for requested tasks: {sorted(missing)}")
    if not sources and published is None:
        raise ValueError("No matching recordings")
    print(f"{len(sources)} recordings, sensors: {' '.join(args.sensors)}", flush=True)
    if args.dry_run:
        return
    params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    if not params.get("include_task_rest"):
        params.pop("include_task_rest", None)
    existing = args.output / "features.json"
    if existing.exists() and json.loads(existing.read_text())["parameters"] != params:
        raise FileExistsError("Preparation settings changed. Use a new output directory.")
    cache = args.output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    from importlib.metadata import PackageNotFoundError, version

    packages = {name: version(name) for name in ("numpy", "pandas", "scipy")}
    if published is not None:
        packages.update({name: version(name) for name in ("h5py", "pyarrow")})
    if "wavelet" in args.representations:
        try:
            packages["PyWavelets"] = version("PyWavelets")
        except PackageNotFoundError as error:
            raise ValueError("Wavelet extraction needs PyWavelets. Install requirements-raw.txt.") from error
    extraction = settings(args.representations) if comparison else {}
    code = hashlib.sha256(json.dumps(packages).encode())
    code.update(json.dumps(extraction).encode())
    for folder in ("datasets", "preprocessing", "prepare_datasets"):
        for p in sorted((root / folder).glob("*.py")):
            if p.name not in ("dataset.py", "splits.py", "personalization.py"):
                code.update(p.read_bytes())
    frames = []
    for i, record in enumerate(sources, 1):
        subject, session, task, level, path, prefix = record
        key = cache_key(record, args, code.hexdigest())
        saved = cache / (key + ".json")
        log = []
        reused = saved.exists()
        if reused:
            batch, log = json.loads(saved.read_text())
        else:
            try:
                with ExitStack() as files:
                    batch = recording_rows(args, record, log, files)
            except (ValueError, OSError) as error:
                batch = []
                log.append(dict(status="recording_rejected", reason=str(error)))
            if batch:
                temp = saved.with_suffix(".partial")
                temp.write_text(json.dumps([batch, log], default=float))
                temp.replace(saved)
        if published is not None:
            split = published[record]
            audit_entry = {"published_split": split}
            if any(any(key.startswith("fnirs_") for key in row) for row in batch):
                coverage[split]["prepared"] += 1
            batch = [dict(row, published_split=split) for row in batch]
        else:
            audit_entry = {}
        print(f"{i}/{len(sources)} {subject} {session} {task} {level}: {len(batch)} windows", flush=True)
        audit.append(
            dict(
                subject=subject,
                session=session,
                task=task,
                source=str(path),
                prefix=prefix,
                signature=key,
                reused=reused,
                candidates=len(batch),
                events=log,
                **audit_entry,
            )
        )
        if batch:
            frames.append(pd.DataFrame(batch))
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    (args.output / "audit.json").write_text(json.dumps(audit, default=float, indent=2))
    columns = [c for c in data if c.split("_")[0] in args.sensors and data[c].notna().any()]
    if not columns or data.sample_id.duplicated().any():
        raise ValueError("No usable features or duplicate windows, inspect audit.json")
    schema = dict(
        feature_version="window_v2",
        features=columns,
        parameters=params,
        families={c: feature_family(c) for c in columns},
        packages=packages,
        comparison=extraction,
        code_sha256=code.hexdigest(),
    )
    if coverage is not None:
        schema["published_split_coverage"] = coverage
    temp = args.output / "features.partial"
    data.to_csv(temp, index=False)
    temp.replace(args.output / "features.csv")
    (args.output / "features.json").write_text(json.dumps(schema, indent=2))
    print(f"Saved {len(columns)} features in {args.output}")
