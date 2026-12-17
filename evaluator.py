"""Predictions and participant-level classification statistics."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


def predict_ds003838_probabilities(data, fitted):
    if "state_dict" in fitted:
        return predict_eegnet(data, fitted)
    from trainer import transform_handcrafted
    values = transform_handcrafted(data, fitted["preprocessing"], fitted["k"])
    if fitted.get("calibrator") is not None:
        margins = fitted["classifier"].decision_function(values)
        return fitted["calibrator"].predict_proba(margins.reshape(-1, 1))
    return fitted["classifier"].predict_proba(values)


def predict_eegnet(data, fitted):
    import torch
    from torch.utils.data import DataLoader

    from datasets.dataset import EEGWindowDataset
    from models.eegnet import EEGNet
    if (not {"eeg_channels", "eeg_sfreq"} <= set(data)
            or not data.eeg_channels.eq(fitted["channels"]).all()
            or not data.eeg_sfreq.eq(fitted["sfreq"]).all()):
        raise ValueError("EEG channel order or sampling rate differs from model")
    model = EEGNet(2, n_channels=fitted["shape"][0], n_samples=fitted["shape"][1])
    model.load_state_dict(fitted["state_dict"])
    model.eval()
    output = []
    loader = DataLoader(EEGWindowDataset(data, fitted["mean"], fitted["scale"]), batch_size=32)
    with torch.no_grad():
        for values, _ in loader:
            if tuple(values.shape[-2:]) != tuple(fitted["shape"]):
                raise ValueError("EEG input channel/sample shape differs from model")
            output.append(torch.softmax(model(values), dim=1).numpy())
    return np.concatenate(output)


def participant_metrics(predictions):
    rows = []
    for key, group in predictions.groupby(["fold", "dataset", "subject", "task"], sort=True):
        row = dict(zip(("fold", "dataset", "subject", "task"), key))
        y, p = group.label.to_numpy(int), group.probability.to_numpy(float)
        if set(y) != {0, 1}:
            rows.append({**row, "status": "missing_class", "n_windows": len(y)})
            continue
        rows.append({**row, "status": "ok", "n_windows": len(y),
                     "balanced_accuracy": balanced_accuracy_score(y, p >= .5),
                     "macro_f1": f1_score(y, p >= .5, average="macro"),
                     "roc_auc": roc_auc_score(y, p),
                     "brier": brier_score_loss(y, p)})
    return pd.DataFrame(rows)


def participant_bootstrap(values, seed=42, iterations=2000):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return (float("nan"),) * 3
    if len(values) == 1:
        return float(values[0]), float("nan"), float("nan")
    random = np.random.default_rng(seed)
    draws = random.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), *np.percentile(draws, [2.5, 97.5]).tolist()


def smooth_probabilities(predictions, seconds):
    """Add display-only causal smoothing; recording boundaries and gaps reset."""
    from collections import deque
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Smoothing seconds must be positive")
    result = predictions.reset_index(drop=True).copy()
    result["probability_ema"] = np.nan
    result["probability_moving_average"] = np.nan
    for _, group in result.groupby(["dataset", "subject", "recording_id"], sort=False):
        history, state, previous = deque(), None, None
        for index in group.sort_values("start", kind="stable").index:
            row = result.loc[index]
            shift = row.get("shift", row.duration*.25)
            accepted = row.get("quality_status", "accepted") == "accepted"
            if not accepted or not np.isfinite(row.probability):
                history.clear()
                state, previous = None, None
                continue
            if previous is None or not np.isclose(row.start-previous, shift):
                history.clear()
                state = None
            alpha = 1 - np.exp(-shift/seconds)
            state = row.probability if state is None else alpha*row.probability + (1-alpha)*state
            history.append((row.start, row.probability))
            while history and history[0][0] <= row.start-seconds:
                history.popleft()
            result.loc[index, "probability_ema"] = state
            result.loc[index, "probability_moving_average"] = np.mean([value for _, value in history])
            previous = row.start
    return result


def evaluate_experiment(fitted, test, columns):
    """Keep native decision scores separate from positive-class probabilities."""
    from time import perf_counter

    from sklearn.metrics import confusion_matrix

    start = perf_counter()
    pred = test[["sample_id", "subject", "session", "recording_id", "task", "level", "start", "label"]].copy()
    pred["prediction"] = fitted.predict(test[columns])
    if hasattr(fitted, "predict_proba"):
        pred["score"] = fitted.predict_proba(test[columns])[:, 1]
        pred["score_type"] = "probability"
    else:
        pred["score"] = fitted.decision_function(test[columns])
        pred["score_type"] = "margin"
    prediction_seconds = perf_counter() - start
    metrics = []
    for subject, person in pred.groupby("subject"):
        for task in sorted(person.loc[person.level.ne("rest"), "task"].unique()):
            # A single held-out rest prediction can serve multiple task summaries.
            group = person[person.task.eq(task) | person.level.eq("rest")]
            y, result = group.label, group.prediction
            tn, fp, fn, tp = confusion_matrix(y, result, labels=[0, 1]).ravel()
            row = dict(
                subject=subject,
                task=task,
                windows=len(group),
                prediction_seconds=prediction_seconds,
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
            )
            if y.nunique() < 2:
                metrics.append(dict(**row, status="missing_class"))
                continue
            metrics.append(
                dict(
                    **row,
                    status="ok",
                    accuracy=(y == result).mean(),
                    balanced_accuracy=balanced_accuracy_score(y, result),
                    macro_f1=f1_score(y, result, average="macro"),
                    roc_auc=roc_auc_score(y, group.score),
                    sensitivity=tp / (tp + fn),
                    specificity=tn / (tn + fp),
                )
            )
    return pred, metrics
