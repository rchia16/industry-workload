"""Explicit group holdouts; all indices refer to rows of the supplied table."""

import numpy as np
from sklearn.model_selection import KFold


def make_folds(data, protocol="subject", seed=42, n_splits=None):
    if protocol not in ("subject", "task", "task_subject", "dataset"):
        raise ValueError(f"Unknown protocol: {protocol}")
    folds = []
    if protocol == "subject":
        groups = np.array(sorted(data.subject.unique()))
        if n_splits is None:
            assignments = [(groups[groups != group], [group]) for group in groups]
        else:
            if len(groups) < n_splits or n_splits < 2:
                raise ValueError("Insufficient participants for inner folds")
            assignments = [(groups[a], groups[b]) for a, b in
                           KFold(n_splits, shuffle=True, random_state=seed).split(groups)]
        for train, test in assignments:
            folds.append(("subject_" + "_".join(test),
                          data.subject.isin(train).to_numpy(),
                          data.subject.isin(test).to_numpy()))
    elif protocol in ("task", "dataset"):
        column = "task" if protocol == "task" else "dataset"
        for group in sorted(data[column].unique()):
            test = data[column].eq(group).to_numpy()
            folds.append((f"{column}_{group}", ~test, test))
    else:
        for task in sorted(data.task.unique()):
            for subject in sorted(data.subject.unique()):
                test = (data.task.eq(task) & data.subject.eq(subject)).to_numpy()
                train = (~data.task.eq(task) & ~data.subject.eq(subject)).to_numpy()
                if test.any():
                    folds.append((f"{task}_{subject}", train, test))
    if not folds:
        raise ValueError("No folds available")
    result = []
    for name, train, test in folds:
        if not train.any() or not test.any():
            raise ValueError(f"{name}: empty training or test split")
        if set(data.loc[train, "label"]) != {0, 1} or set(data.loc[test, "label"]) != {0, 1}:
            raise ValueError(f"{name}: training and test must each contain both classes")
        if set(data.loc[train, "sample_id"]) & set(data.loc[test, "sample_id"]):
            raise ValueError(f"{name}: sample overlap")
        if protocol in ("subject", "task_subject"):
            assert not set(data.loc[train, "subject"]) & set(data.loc[test, "subject"])
        if protocol in ("task", "task_subject"):
            assert not set(data.loc[train, "task"]) & set(data.loc[test, "task"])
        result.append((name, np.flatnonzero(train), np.flatnonzero(test)))
    return result


def reserve_baselines(data, usable, protocol, seconds, exclusions):
    """Remove an initial rest prefix before class selection and labelled time accounting."""
    separate = protocol in ("cross-task", "task-calibration")
    rest = data[data.level.eq("rest")].sort_values(["subject", "session", "recording_id", "start"])
    records = rest.drop_duplicates("recording_id")
    first = records.groupby("subject").head(1)
    last = records.groupby("subject").tail(1)
    shared = set()
    if separate:
        shared = set(first[first.recording_id.isin(last.recording_id)].subject)
        for person in sorted(shared):
            exclusions.append(
                dict(subject=person, reason="Need independent rest recordings for baseline transfer")
            )
        first = first[~first.subject.isin(shared)]
        last = last[~last.subject.isin(shared)]
    selected = first.recording_id
    if separate:
        selected = np.union1d(selected, last.recording_id)
    chosen = rest[rest.recording_id.isin(selected)].copy()
    chosen["side"] = "both"
    if separate:
        chosen["side"] = np.where(chosen.recording_id.isin(last.recording_id), "target", "source")
    cutoffs = chosen.groupby("recording_id").interval_start.min() + seconds
    cutoff = chosen.recording_id.map(cutoffs)
    reference = chosen[(chosen.start + chosen.duration <= cutoff + 1e-7) & usable.loc[chosen.index]]
    counts = reference.groupby(["subject", "side"]).size()
    enough = counts[counts >= 2].groupby(level=0).size()
    eligible = enough[enough == (2 if separate else 1)].index
    for person in sorted(set(data.subject) - set(eligible) - shared):
        exclusions.append(
            dict(subject=person, reason=f"Need two usable initial rest windows per side in {seconds:g}s")
        )
    cutoff = data.recording_id.map(cutoffs)
    keep = data.subject.isin(eligible) & (cutoff.isna() | (data.start >= cutoff - 1e-7))
    remaining = data[keep].copy()
    # The labelled rest budget starts after the prefix, even for overlapping strides.
    remaining["interval_start"] = np.fmax(remaining.interval_start, cutoff.loc[keep])
    if separate:
        remaining["target_rest"] = remaining.recording_id.isin(last.recording_id)
    return remaining, reference[reference.subject.isin(eligible)]


def calibration_partition(target, budgets):
    """Reserve physical time before QC. A window must fit wholly on one side."""
    required = {"interval_start", "interval_end"}
    if required - set(target):
        raise ValueError("Calibration needs interval metadata. Prepare a window_v2 table.")
    if min(budgets) < target.duration.max():
        raise ValueError("Every calibration budget must cover at least one window per class")
    keys = ["subject", "label", "session", "recording_id", "interval_start"]
    # XDF task clocks share absolute timestamps. Other recordings use session and file order.
    order = keys if not target.dataset.eq("hal").all() else keys[:3] + ["interval_start", "recording_id"]
    intervals = target[keys + ["interval_end"]].drop_duplicates(keys).sort_values(order)
    lengths = intervals.interval_end - intervals.interval_start
    intervals = intervals.assign(length=lengths)
    intervals["offset"] = intervals.groupby(["subject", "label"]).length.cumsum() - lengths
    offsets = target[keys].merge(intervals[keys + ["offset"]], on=keys, how="left", validate="m:1")
    offset = offsets.offset.to_numpy()
    start = offset + target.start - target.interval_start
    calibration = {b: target[(start + target.duration <= b + 1e-7) & target.usable] for b in budgets}
    test = start >= max(budgets) - 1e-7
    # A digit-span run can include several adjacent trials sharing a baseline.
    test &= ~((target.dataset == "ds003838") & (target.task == "memory") & (offset < max(budgets) - 1e-7))
    return calibration, target[test & target.usable]


def both_classes(rows):
    counts = rows.groupby("subject").label.nunique()
    return set(counts[counts == 2].index)


def published_folds(data, split, exclusions, cross_task=False):
    """Hold out published participants and, optionally, a task."""
    tasks = sorted(data.loc[data.level.eq("high"), "task"].unique())
    if cross_task and len(tasks) < 2:
        exclusions.append(dict(reason="Published task transfer requires two workload tasks"))
        return
    for task in tasks if cross_task else [None]:
        fold = task or split
        source = data.published_split.eq("train")
        target = data.published_split.eq(split)
        if task is not None:
            source &= data.task.isin(set(tasks) - {task})
            target &= data.task.eq(task)
        train = data[source & data.usable]
        held = data[target & data.usable]
        train = train[train.subject.isin(both_classes(train))]
        held = held[held.subject.isin(both_classes(held))]
        for selected, rows in ((source, train), (target, held)):
            for subject in sorted(set(data.loc[selected, "subject"]) - set(rows.subject)):
                exclusions.append(dict(fold=fold, subject=subject, reason="Missing usable classes"))
        if train.empty or held.empty:
            exclusions.append(dict(fold=fold, reason=f"Need usable participants in train and {split}"))
            continue
        if set(train.subject) & set(held.subject) or set(train.recording_id) & set(held.recording_id):
            raise ValueError("Published fold shares participants or recordings across train and evaluation")
        yield fold, train.index, [], held.index, "zero-shot", 0


def experiment_folds(data, protocol, budgets, adaptation, exclusions):
    """Hold out people or tasks. Keep the same tests for every adaptation arm."""
    if data.empty:
        return
    by_task = protocol in ("cross-task", "cross-task-subject", "task-calibration")
    by_person = protocol in ("cross-subject", "cross-task-subject", "subject-calibration")
    rest = data.level.eq("rest")
    tasks = sorted(data.loc[~rest, "task"].unique()) if by_task else [None]
    subjects = sorted(data.subject.unique()) if by_person else [None]
    if by_task and len(tasks) < 2:
        exclusions.append(dict(reason="Task transfer requires at least two labelled task families"))
        return
    for task in tasks:
        for person in subjects:
            name = "_".join(str(v) for v in (task, person) if v is not None)
            source = data.subject.ne(person) if by_person else data.subject.notna()
            target = data.subject.eq(person) if by_person else data.subject.notna()
            if by_task:
                source &= data.task.ne(task) & ~rest
                target &= data.task.eq(task)
                if rest.any():
                    if by_person:
                        source |= rest & data.subject.ne(person)
                        target |= rest & data.subject.eq(person)
                    elif "target_rest" in data:
                        source |= rest & ~data.target_rest
                        target |= rest & data.target_rest
                    else:
                        # Never split a shared rest recording into two task references.
                        recordings = (
                            data[rest]
                            .sort_values(["subject", "session", "recording_id"])
                            .drop_duplicates(["subject", "recording_id"])
                        )
                        count = recordings.groupby("subject").recording_id.transform("size")
                        last = recordings[count >= 2].groupby("subject").tail(1)
                        independent = data.subject.isin(last.subject)
                        later = data.recording_id.isin(last.recording_id)
                        source |= rest & independent & ~later
                        target |= rest & independent & later
                        for s in sorted(set(data.subject) - set(last.subject)):
                            exclusions.append(
                                dict(fold=name, subject=s, reason="Need independent rest recordings")
                            )
            train = data[source & data.usable]
            train = train[train.subject.isin(both_classes(train))]
            held = data[target]
            if train.empty or held.empty:
                exclusions.append(dict(fold=name, reason="No paired source classes or no target data"))
                continue
            if set(train.recording_id) & set(held.recording_id):
                raise ValueError(f"{name}: source and target share a physical recording")
            calibration = {}
            test = held[held.usable]
            if protocol.endswith("-calibration"):
                calibration, test = calibration_partition(held, budgets)
            eligible = both_classes(test)
            for samples in calibration.values():
                eligible &= both_classes(samples)
            for s in sorted(set(held.subject) - eligible):
                exclusions.append(
                    dict(fold=name, subject=s, reason="Insufficient test or calibration classes after QC")
                )
            if not eligible:
                continue
            test = test[test.subject.isin(eligible)]
            yield name, train.index, [], test.index, "zero-shot", 0
            for seconds, rows in calibration.items():
                rows = rows[rows.subject.isin(eligible)]
                if not by_person and "pooled" in adaptation:
                    yield name, train.index, rows.index, test.index, "pooled", seconds
                if by_person or "individual" in adaptation:
                    for s in sorted(eligible):
                        yield (
                            name,
                            train.index,
                            rows[rows.subject.eq(s)].index,
                            test[test.subject.eq(s)].index,
                            "individual",
                            seconds,
                        )
