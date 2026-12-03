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
