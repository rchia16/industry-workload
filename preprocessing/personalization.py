"""Participant transformations on a single fold, before classifier preprocessing."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

BASELINE_METHODS = ("blaug", "blc", "blcpred", "continual")
METHODS = ("none", *BASELINE_METHODS, "personal")


@dataclass
class References:
    source: pd.DataFrame
    target: pd.DataFrame

    @classmethod
    def for_fold(cls, reserved, source, target):
        if reserved.empty:
            return cls(reserved, reserved)
        return cls(
            reserved[reserved.subject.isin(source.subject) & reserved.side.ne("target")],
            reserved[reserved.subject.isin(target.subject) & reserved.side.ne("source")],
        )


def moments(frame, columns):
    groups = frame.groupby("subject")[columns]
    return groups.mean(), groups.std(ddof=0).where(groups.count() >= 2)


def _transform(frame, columns, stats, augment=False):
    mean, sd = (stat.loc[frame.subject].set_axis(frame.index) for stat in stats)
    if augment:
        return pd.concat([frame, mean.add_suffix("__rest_mean"), sd.add_suffix("__rest_sd")], axis=1)
    values = (frame[columns] - mean) / sd.mask(sd <= 0, 1.0)
    return pd.concat([frame.drop(columns=columns), values], axis=1)


def _ridge(x, y, query):
    """Independent two-input ridge regressions per feature, vectorized over features.

    Input shape is (features, people, 2) for mean and SD. Keep regressions
    separate so univariate runs and ablations cannot use other feature groups.
    """
    valid = np.isfinite(x).all(axis=-1, keepdims=True) & np.isfinite(y).all(axis=-1, keepdims=True)
    count = valid.sum(axis=1, keepdims=True).clip(min=1)
    x_mean = np.where(valid, x, 0).sum(axis=1, keepdims=True) / count
    y_mean = np.where(valid, y, 0).sum(axis=1, keepdims=True) / count
    x = np.where(valid, x - x_mean, 0)
    y = np.where(valid, y - y_mean, 0)
    scale = np.sqrt((x**2).sum(axis=1, keepdims=True) / count)
    scale[scale == 0] = 1
    x /= scale
    xt = x.transpose(0, 2, 1)
    weights = np.linalg.solve(xt @ x + np.eye(2), xt @ y)
    prediction = ((query - x_mean) / scale) @ weights + y_mean
    prediction[~valid.any(axis=(1, 2))] = np.nan
    # An extrapolated negative SD is physically invalid. Use source mean SD.
    prediction[..., 1] = np.where(prediction[..., 1] > 0, prediction[..., 1], y_mean[..., 1])
    return prediction


def predicted_moments(source, refs, columns, seed):
    """Cross-fit training parameters and predict target parameters from rest alone."""
    people = np.sort(source.subject.unique())
    if len(people) < 2:
        raise ValueError("blcpred requires at least two source participants")
    held = np.sort(refs.target.subject.unique())

    def tensor(frame, index):
        return np.stack([v.loc[index].to_numpy(dtype=float).T for v in moments(frame, columns)], axis=-1)

    def unpack(values, index):
        return tuple(pd.DataFrame(a.T, index=index, columns=columns) for a in np.moveaxis(values, -1, 0))

    x, y = tensor(refs.source, people), tensor(source, people)
    fitted = np.empty_like(y)
    for train, valid in KFold(min(5, len(people)), shuffle=True, random_state=seed).split(people):
        fitted[:, valid] = _ridge(x[:, train], y[:, train], x[:, valid])
    predicted = _ridge(x, y, tensor(refs.target, held))
    return unpack(fitted, people), unpack(predicted, held)


def continual(frame, reference, columns):
    """Normalize using prior observations only, then update Welford moments."""
    order = ["session", "recording_id", "start"]
    if frame.dataset.eq("hal").all():
        order = ["session", "start", "recording_id"]
    values = frame[columns].astype(float).copy()
    for person, group in frame.groupby("subject"):
        initial = reference.loc[reference.subject.eq(person), columns]
        count = initial.count().to_numpy(dtype=float)
        mean = initial.mean().fillna(0).to_numpy(dtype=float, copy=True)
        m2 = initial.var(ddof=0).fillna(0).to_numpy(dtype=float) * count
        ordered = group.sort_values(order, kind="stable")
        x = ordered[columns].to_numpy(dtype=float)
        result = np.empty_like(x)
        for i, row in enumerate(x):
            sd = np.sqrt(np.maximum(m2, 0) / np.maximum(count, 1))
            result[i] = np.where(count >= 2, (row - mean) / np.where(sd > 0, sd, 1), np.nan)
            finite = np.isfinite(row)
            count += finite
            delta = np.where(finite, row - mean, 0)
            mean += delta / np.maximum(count, 1)
            m2 += delta * np.where(finite, row - mean, 0)
        values.loc[ordered.index] = result
    return pd.concat([frame.drop(columns=columns), values], axis=1)


def personalize(source, calibration, test, refs, columns, method, seed):
    """Return transformed training and evaluation frames and the expanded columns."""
    if method == "none":
        return pd.concat([source, calibration]), test, columns
    target = pd.concat([calibration, test])
    expanded = columns.copy()
    if method == "continual":
        a = continual(source, refs.source, columns)
        # A later labelled prefix must never incorporate earlier evaluation samples.
        b = continual(calibration, refs.target, columns)
        held = continual(target, refs.target, columns).loc[test.index]
        return pd.concat([a, b]), held, expanded
    if method == "blcpred":
        source_stats, target_stats = predicted_moments(source, refs, columns, seed)
    elif method == "personal":
        source_stats, target_stats = moments(source, columns), moments(target, columns)
    elif method in ("blc", "blaug"):
        source_stats, target_stats = moments(refs.source, columns), moments(refs.target, columns)
    else:
        raise ValueError(f"Unknown personalization method: {method}")
    augment = method == "blaug"
    if augment:
        expanded.extend(c + suffix for suffix in ("__rest_mean", "__rest_sd") for c in columns)
    a = _transform(source, columns, source_stats, augment)
    b = _transform(target, columns, target_stats, augment)
    return pd.concat([a, b.loc[calibration.index]]), b.loc[test.index], expanded
