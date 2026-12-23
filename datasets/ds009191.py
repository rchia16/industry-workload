"""Local N-back recordings from the Cognitive Aging TD-fNIRS release."""

import numpy as np
import pandas as pd

CONDITIONS = {
    "nback": {"low": "1-Back", "high": "2-Back", "rest": "Rest"},
    "intelligence": {"low": "Easy", "high": "Hard", "rest": "Rest"},
}
SPLITS = ("train", "validation", "test")
WAVELENGTHS = (690, 905)


def sidecars(path):
    stem = path.name.removesuffix("_nirs.snirf")
    return (
        path.with_name(stem + "_channels.tsv"),
        path.with_name(stem + "_events.tsv"),
        path.with_name(stem.rsplit("_task-", 1)[0] + "_optodes.tsv"),
    )


def inventory(root, subjects, tasks=("nback",)):
    import pyarrow.parquet as parquet

    columns = ("task", "participant_id", "session_id", "split", "snirf_file", "snirf_size", "channels_size")
    records, pending, membership, coverage = {}, [], {}, {}
    seen = set()
    for split in SPLITS:
        manifest = root / "recordings" / f"{split}.parquet"
        if not manifest.is_file():
            raise FileNotFoundError(f"ds009191 requires the local recordings manifest: {manifest}")
        table = parquet.read_table(manifest, columns=list(columns), filters=[("task", "in", list(tasks))])
        coverage[split] = {"expected": table.num_rows, "ready": 0, "prepared": 0}
        for row in table.to_pylist():
            subject, session, task = row["participant_id"], row["session_id"], row["task"]
            if (
                row["split"] != split or membership.setdefault(subject, split) != split
                or not subject.startswith("sub-") or not session.startswith("ses-")
                or not subject[4:].isalnum() or not session[4:].isalnum()
            ):
                raise ValueError(f"Inconsistent ds009191 manifest assignment for {subject}, {session}")
            name = f"{subject}_{session}_task-{task}_nirs.snirf"
            relative = f"{subject}/{session}/nirs/{name}"
            if row["snirf_file"] != relative or relative in seen:
                raise ValueError(f"Unexpected or duplicate ds009191 recording path: {row['snirf_file']}")
            seen.add(relative)
            if subjects and subject not in subjects:
                continue
            path = root / relative
            expected = dict(zip((path, *sidecars(path)), (row["snirf_size"], row["channels_size"], None, None)))
            events = []
            for source, size in expected.items():
                try:
                    local_size = source.stat().st_size if source.is_file() else 0
                except FileNotFoundError:
                    local_size = 0
                if not local_size or (size is not None and local_size != size):
                    events.append(dict(source=str(source), status="incomplete" if local_size else "missing"))
            if events:
                pending.append(dict(subject=subject, session=session, task=task, source=str(path),
                                    published_split=split, candidates=0, events=events))
                continue
            records[(subject, session, task, task, path, "")] = split
            coverage[split]["ready"] += 1
    return records, pending, coverage


def read_tsv(path, columns):
    try:
        return pd.read_csv(path, sep="\t", usecols=columns)
    except ValueError as error:
        raise ValueError(f"Invalid sidecar {path.name}: {error}") from error


def paired_columns(channels, optodes):
    positions = optodes.set_index("name", verify_integrity=True)[["x", "y", "z"]]
    sums = channels.loc[channels.name.str.endswith("-sum", na=False)].copy()
    sources = positions.reindex(sums.source).to_numpy(float)
    detectors = positions.reindex(sums.detector).to_numpy(float)
    if not np.isfinite(sources).all() or not np.isfinite(detectors).all():
        raise ValueError("Missing or invalid optode coordinates")
    distance = np.linalg.norm(sources - detectors, axis=1)
    sums = sums.loc[(sources[:, 1] > 50) & (distance >= 15) & (distance <= 40)]
    sums = sums[sums.wavelength_nominal.isin(WAVELENGTHS)]
    pairs = sums.assign(column=sums.index).pivot(
        index=["source", "detector"], columns="wavelength_nominal", values="column"
    ).reindex(columns=WAVELENGTHS).dropna()
    if pairs.empty:
        raise ValueError("No paired prefrontal photon-count channels")
    return pairs.to_numpy(dtype=int)


def load_recording(path, audit, task="nback", include_task_rest=False):
    import h5py

    channel_path, event_path, optode_path = sidecars(path)
    channels = read_tsv(channel_path, ("name", "source", "detector", "wavelength_nominal"))
    optodes = read_tsv(optode_path, ("name", "x", "y", "z"))
    pairs = paired_columns(channels, optodes)
    with h5py.File(path, "r") as file:
        try:
            group = file["nirs/data1"]
            times = np.asarray(group["time"], dtype=float)
            signal = group["dataTimeSeries"]
        except KeyError as error:
            raise ValueError(f"Missing SNIRF dataset: {error}") from error
        if times.ndim != 1 or len(times) < 2 or signal.shape != (len(times), len(channels)):
            raise ValueError("SNIRF shape disagrees with timestamps or channel sidecar")
        steps = np.diff(times)
        if not np.isfinite(times).all() or np.any(steps <= 0):
            raise ValueError("Invalid SNIRF timestamps")
        fs = float(1 / np.median(steps))
        # h5py requires increasing column indices. Restore pair and wavelength order after reading.
        indices, inverse = np.unique(pairs.flatten(), return_inverse=True)
        values = np.asarray(signal[:, indices], dtype=float)[:, inverse].reshape(len(times), -1, 2)
    valid = np.isfinite(values) & (values > 0)
    logged = np.full(values.shape, np.nan)
    np.log(values, out=logged, where=valid)
    counts = valid.sum(axis=0)
    means = np.divide(np.nansum(logged, axis=0), counts, out=np.zeros(counts.shape), where=counts > 0)
    logged -= means
    audit.append(dict(sensor="fnirs", input_rate_hz=fs, selected_channel_pairs=len(pairs)))

    events = read_tsv(event_path, ("onset", "duration", "trial_type")).sort_values("onset")
    levels = {label: level for level, label in CONDITIONS[task].items() if level != "rest" or include_task_rest}
    bounds = []
    previous_end = -np.inf
    for row in events.itertuples(index=False):
        start, duration = float(row.onset), float(row.duration)
        end = start + duration
        if not np.isfinite([start, end]).all() or duration <= 0 or start < previous_end - 1e-7:
            raise ValueError("Invalid or overlapping task event intervals")
        previous_end = end
        if row.trial_type in levels:
            if start < times[0] - 1e-7 or end > times[-1] + 1 / fs + 1e-7:
                raise ValueError("Task event extends outside the SNIRF recording")
            bounds.append((start, end, levels[row.trial_type]))
    if not {"low", "high"} <= {level for _, _, level in bounds}:
        raise ValueError(f"{task} recording requires both workload endpoints")
    return {"fnirs": (times, logged, fs, WAVELENGTHS)}, bounds


def window_features(stream, start, duration):
    times, values, fs, wavelengths = stream
    left, right = np.searchsorted(times, [start - 1e-8, start + duration - 1e-8])
    t = times[left:right]
    if (
        len(t) < max(2, 0.95 * duration * fs) or t[0] - start > 2 / fs
        or start + duration - t[-1] > 2 / fs or np.any(np.diff(t) > 3 / fs)
    ):
        raise ValueError("Incomplete fNIRS window or signal gap")
    values = values[left:right]
    observed = np.isfinite(values).all(axis=(0, 2))
    if not observed.any():
        raise ValueError("No valid paired fNIRS channels in window")
    values = values[:, observed]
    centered_time = t - t.mean()
    summaries = {
        "mean": values.mean(axis=0),
        "sd": values.std(axis=0),
        "slope": np.einsum("t,tpw->pw", centered_time, values) / (centered_time @ centered_time),
    }
    return {f"fnirs_{wave}_{stat}": float(np.median(summary[:, i]))
            for stat, summary in summaries.items() for i, wave in enumerate(wavelengths)}
