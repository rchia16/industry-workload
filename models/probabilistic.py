"""Binary probability models, training-only calibration, and causal time filters.

The existing classifiers stay in trainer.py. This module owns the additional
methods and their subject-grouped validation; it never reads raw signals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit, logsumexp
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

NATIVE_MODELS = ("logistic_regression", "lda", "svm", "xgboost")
BASE_MODELS = (*NATIVE_MODELS, "gaussian_process", "voting_ensemble")
CALIBRATIONS = ("native", "sigmoid", "isotonic")
SMOOTHING = ("none", "ema", "hmm")


def variant_name(model, calibration="native", smoothing="none"):
    return f"{model}__{calibration}__{smoothing}"


def comparison_variants():
    """A small comparison covering each method without a full cross product."""
    return ([(name, "native", "none") for name in (*NATIVE_MODELS, "voting_ensemble")]
            + [("logistic_regression", method, "none") for method in ("sigmoid", "isotonic")]
            + [("logistic_regression", "sigmoid", method) for method in ("ema", "hmm")]
            + [("gaussian_process", method, "none") for method in ("native", "sigmoid")])


def clipped(probabilities):
    return np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)


def subject_weights(data):
    return 1 / data.groupby("subject")["subject"].transform("size").to_numpy()


def subject_log_loss(data, probabilities):
    valid = data.label.notna().to_numpy() & np.isfinite(probabilities)
    scores = data.loc[valid, ["subject", "label"]].copy()
    scores["loss"] = -(scores.label.to_numpy() * np.log(clipped(probabilities[valid]))
                       + (1 - scores.label.to_numpy()) * np.log1p(-clipped(probabilities[valid])))
    return float(scores.groupby("subject").loss.mean().mean())


def fit_calibration(data, probabilities, method, seed):
    valid = data.label.notna().to_numpy()
    rows, p = data.loc[valid], clipped(probabilities[valid])
    if method == "native":
        return None
    if method == "sigmoid":
        model = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
        model.fit(logit(p).reshape(-1, 1), rows.label.to_numpy(dtype=int), sample_weight=subject_weights(rows))
    elif method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        model.fit(p, rows.label.to_numpy(dtype=int), sample_weight=subject_weights(rows))
    else:
        raise ValueError(f"Unknown calibration: {method}")
    return model


def calibrate(probabilities, model):
    p = np.asarray(probabilities, dtype=float).copy()
    valid = np.isfinite(p)
    if model is not None and valid.any():
        if isinstance(model, IsotonicRegression):
            p[valid] = model.predict(clipped(p[valid]))
        else:
            p[valid] = model.predict_proba(logit(clipped(p[valid])).reshape(-1, 1))[:, 1]
    return p


def fit_emissions(data, probabilities):
    """Supervised emissions keep hidden states tied to the binary class IDs."""
    means, variances = [], []
    for label in (0, 1):
        rows = data[data.label == label]
        values = logit(clipped(probabilities[data.label.to_numpy() == label]))
        weights = subject_weights(rows)
        mean = float(np.average(values, weights=weights))
        means.append(mean)
        variances.append(max(float(np.average((values - mean) ** 2, weights=weights)), 1e-3))
    return {"means": means, "variances": variances}


def temporal_filter(data, probabilities, method="none", parameter=None, emissions=None):
    """Filter source chronology, restoring the caller's row order afterwards.

    Labels, trial IDs, and constructed plot positions deliberately play no role.
    Non-finite/rejected rows break a sequence, as do non-20-second time gaps.
    """
    if method not in SMOOTHING:
        raise ValueError(f"Unknown smoothing: {method}")
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(data),) or np.any(np.isfinite(p) & ((p < 0) | (p > 1))):
        raise ValueError("Expected one probability in [0, 1] per window")
    if method == "none":
        return p.copy()
    if parameter is None or not 0 < parameter <= 1:
        raise ValueError("Temporal filter parameter must be in (0, 1]")
    if method == "hmm" and emissions is None:
        raise ValueError("HMM filtering requires fitted training emissions")
    frame = data.reset_index(drop=True).copy()
    recording = "source_task" if "source_task" in frame else "task"
    result = np.full(len(frame), np.nan)
    if method == "hmm":
        means, variances = np.asarray(emissions["means"]), np.asarray(emissions["variances"])
        transition = np.array([[parameter, 1 - parameter], [1 - parameter, parameter]])
        with np.errstate(divide="ignore"):
            log_transition = np.log(transition)
    for _, group in frame.groupby(["subject", recording], sort=False):
        previous_time, state = None, None
        for position in group.sort_values("start", kind="stable").index:
            time = float(frame.loc[position, "start"])
            accepted = "status" not in frame or frame.loc[position, "status"] == "accepted"
            if not accepted or not np.isfinite(p[position]) or not np.isfinite(time):
                previous_time, state = None, None
                continue
            if previous_time is None or not np.isclose(time - previous_time, 20, atol=1e-6, rtol=0):
                state = None
            if method == "ema":
                state = p[position] if state is None else parameter * p[position] + (1 - parameter) * state
                result[position] = state
            else:
                prior = np.log([0.5, 0.5]) if state is None else logsumexp(state[:, None] + log_transition, axis=0)
                value = logit(clipped(p[position]))
                emission = -0.5 * (np.log(2 * np.pi * variances) + (value - means) ** 2 / variances)
                state = prior + emission
                state -= logsumexp(state)
                result[position] = np.exp(state[1])
            previous_time = time
    return result


def fit_gaussian_process(train, columns, inner_folds, seed, quick=False):
    from trainer import (balance_subject_classes, fit_handcrafted_preprocessing,
                         subject_folds, transform_handcrafted)

    folds = subject_folds(train.subject, inner_folds, seed)
    sizes = [len(columns)] if quick else sorted({min(3, len(columns)), min(5, len(columns)), len(columns)})
    prepared = []
    for number, (training, validation) in enumerate(folds):
        training = balance_subject_classes(train[train.subject.isin(training)], seed + number, 2)
        validation = train[train.subject.isin(validation)]
        prepared.append((training, validation, fit_handcrafted_preprocessing(training, columns)))
    results = []
    for k in sizes:
        for scale in ([1] if quick else [1, 3, 10]):
            scores = []
            for training, validation, preprocessing in prepared:
                model = GaussianProcessClassifier(RBF(scale), optimizer=None, random_state=seed)
                model.fit(transform_handcrafted(training, preprocessing, k), training.label.to_numpy(dtype=int))
                p = model.predict_proba(transform_handcrafted(validation, preprocessing, k))[:, 1]
                for _, rows in validation.groupby("subject", sort=True):
                    positions = validation.index.get_indexer(rows.index)
                    scores.append(subject_log_loss(rows, p[positions]))
            results.append({"k": k, "parameters": {"length_scale": scale}, "log_loss": float(np.mean(scores))})
    best = min(results, key=lambda row: row["log_loss"])
    training = balance_subject_classes(train, seed, 2)
    preprocessing = fit_handcrafted_preprocessing(training, columns)
    model = GaussianProcessClassifier(RBF(best["parameters"]["length_scale"]), optimizer=None, random_state=seed)
    model.fit(transform_handcrafted(training, preprocessing, best["k"]), training.label.to_numpy(dtype=int))
    return {"classifier": model, "preprocessing": preprocessing, "k": best["k"], "parameters": best["parameters"],
            "selected_features": [columns[i] for i in preprocessing["ranking"][:best["k"]]],
            "inner_log_loss": best["log_loss"], "tuning_results": results, "inner_subject_folds": folds}


def base_probabilities(data, fitted):
    from evaluator import predict_ds003838_probabilities
    if "members" in fitted:
        return np.mean([predict_ds003838_probabilities(data, member)[:, 1]
                        for member in fitted["members"].values()], axis=0)
    return predict_ds003838_probabilities(data, fitted)[:, 1]


def probability_stages(data, fitted, raw=None):
    if raw is None:
        raw = base_probabilities(data, fitted["base"])
    calibrated = calibrate(raw, fitted["probability_calibrator"])
    final = temporal_filter(data, calibrated, fitted["effective_smoothing"], fitted["parameter"], fitted["emissions"])
    return raw, calibrated, final


def fit_variants(data, columns, variants, targets, inner_folds=3, seed=42, n_jobs=1, quick=False, native=None):
    """Fit variants with cached base fits shared across calibration/filter choices.

    An assessment fold excludes its validation subjects from all fitting, including
    base-model tuning. Calibration/emissions are fitted on a second, grouped
    cross-fit within that assessment fold's training subjects.
    """
    from trainer import fit_ds003838_classifier, subject_folds

    data = data.reset_index(drop=True).copy()
    data["label"] = data.target.map({targets[0]: 0, 13: 1})
    subjects = tuple(sorted(data.subject.unique()))
    assessment = subject_folds(subjects, inner_folds, seed)
    needs_postprocessing = any(cal != "native" or smooth == "hmm" for _, cal, smooth in variants)
    if needs_postprocessing and min(len(t) for t, _ in assessment) < 3:
        raise ValueError("Calibration/filter validation needs at least three training subjects in every inner fold; increase cohort size")
    cache, prediction_cache = {}, {}
    native = native or {}

    def fit_base(training_subjects, model):
        key = (tuple(sorted(training_subjects)), model)
        if key not in cache:
            training = data[data.subject.isin(training_subjects) & data.label.notna()].copy()
            training["label"] = training.label.astype(int)
            if key[0] == subjects and model in native:
                fitted = native[model]
            elif model == "voting_ensemble":
                fitted = {"members": {name: fit_base(training_subjects, name) for name in NATIVE_MODELS}}
            elif model == "gaussian_process":
                fitted = fit_gaussian_process(training, columns, min(inner_folds, len(training_subjects)), seed, quick)
            else:
                fitted = fit_ds003838_classifier(training, columns, model, min(inner_folds, len(training_subjects)),
                                                 seed, n_jobs, quick=quick, n_classes=2, probabilities=True)
            cache[key] = fitted
        return cache[key]

    def predict(training_subjects, validation_subjects, model):
        key = (tuple(sorted(training_subjects)), tuple(sorted(validation_subjects)), model)
        if key not in prediction_cache:
            rows = data[data.subject.isin(validation_subjects)].copy()
            prediction_cache[key] = (rows, base_probabilities(rows, fit_base(training_subjects, model)))
        return prediction_cache[key]

    def cross_fit(pool, model):
        parts, probabilities = [], []
        # Three folds keep at least two participants for base-model tuning even
        # when an assessment fold contains only three training participants.
        for training, validation in subject_folds(pool, max(3, min(inner_folds, len(pool))), seed):
            rows, p = predict(training, validation, model)
            parts.append(rows)
            probabilities.append(p)
        return pd.concat(parts, ignore_index=True), np.concatenate(probabilities)

    output = {}
    # Caching these preparations avoids repeated grouped cross-fitting per filter.
    preparation = {}
    for model, calibration, smoothing in variants:
        if model not in BASE_MODELS or calibration not in CALIBRATIONS or smoothing not in SMOOTHING:
            raise ValueError("Unknown probability variant")
        print(f"[probability] fitting {variant_name(model, calibration, smoothing)}", flush=True)
        candidates = [None] if smoothing == "none" else [None, *([0.1, 0.3, 0.5, 1.0] if smoothing == "ema" else [0.8, 0.9, 0.95])]
        scores = {parameter: [] for parameter in candidates}
        if calibration != "native" or smoothing != "none":
            for training, validation in assessment:
                key = (tuple(training), model, calibration)
                if key not in preparation:
                    calibrator, emissions = None, None
                    if calibration != "native" or smoothing == "hmm":
                        cal_rows, cal_p = cross_fit(training, model)
                        calibrator = fit_calibration(cal_rows, cal_p, calibration, seed)
                        if smoothing == "hmm":
                            emissions = fit_emissions(cal_rows, calibrate(cal_p, calibrator))
                    rows, p = predict(training, validation, model)
                    preparation[key] = rows, calibrate(p, calibrator), emissions
                rows, p, emissions = preparation[key]
                # The same calibration may have been prepared by the EMA variant.
                if smoothing == "hmm" and emissions is None:
                    cal_rows, cal_p = cross_fit(training, model)
                    emissions = fit_emissions(cal_rows, calibrate(cal_p, fit_calibration(cal_rows, cal_p, calibration, seed)))
                    preparation[key] = rows, p, emissions
                for parameter in candidates:
                    filtered = temporal_filter(rows, p, "none" if parameter is None else smoothing, parameter, emissions)
                    # Append each subject separately so unequal fold sizes cannot change weighting.
                    for _, subject_rows in rows.groupby("subject", sort=True):
                        positions = rows.index.get_indexer(subject_rows.index)
                        scores[parameter].append(subject_log_loss(subject_rows, filtered[positions]))
            best = min(candidates, key=lambda parameter: np.mean(scores[parameter]))
            calibrator, emissions = None, None
            if calibration != "native" or smoothing == "hmm":
                cal_rows, cal_p = cross_fit(subjects, model)
                calibrator = fit_calibration(cal_rows, cal_p, calibration, seed)
                if smoothing == "hmm":
                    emissions = fit_emissions(cal_rows, calibrate(cal_p, calibrator))
        else:
            best, calibrator, emissions = None, None, None
        name = variant_name(model, calibration, smoothing)
        output[name] = {"base": fit_base(subjects, model), "model": model, "calibration": calibration,
                        "smoothing": smoothing, "effective_smoothing": "none" if best is None else smoothing,
                        "parameter": best, "probability_calibrator": calibrator, "emissions": emissions,
                        "training_subjects": list(subjects), "assessment_folds": assessment,
                        "validation_log_loss": [{"parameter": p, "log_loss": float(np.mean(s))} for p, s in scores.items() if s],
                        "targets": list(targets), "columns": columns, "seed": seed}
    return output


def prediction_columns(data, fitted):
    """Return probability stages and the ensemble majority-vote decision."""
    from evaluator import predict_ds003838_probabilities
    from trainer import majority_vote

    accepted = np.ones(len(data), dtype=bool) if "status" not in data else data.status.eq("accepted").to_numpy()
    raw = np.full(len(data), np.nan)
    if accepted.any():
        raw[accepted] = base_probabilities(data.loc[accepted], fitted["base"])
    raw, calibrated, final = probability_stages(data, fitted, raw)
    output = pd.DataFrame({"p_high_13_raw": raw, "p_high_13_calibrated": calibrated,
                           "p_high_13": final, "p_negative": 1 - final}, index=data.index)
    probability_prediction = np.where(np.isfinite(final), final >= 0.5, np.nan)
    output["probability_prediction"] = probability_prediction
    output["prediction"] = probability_prediction
    if fitted["model"] == "voting_ensemble":
        output["mean_probability_prediction"] = probability_prediction
        output["majority_vote_prediction"] = np.nan
    if fitted["model"] == "voting_ensemble" and accepted.any():
        members = fitted["base"]["members"]
        votes = []
        for name in NATIVE_MODELS:
            p = predict_ds003838_probabilities(data.loc[accepted], members[name])[:, 1]
            output.loc[accepted, f"p_high_13_{name}"] = p
            output.loc[accepted, f"vote_{name}"] = p >= 0.5
            votes.append(p >= 0.5)
        priority = sorted(range(len(NATIVE_MODELS)), key=lambda i: (-members[NATIVE_MODELS[i]]["inner_balanced_accuracy"], i))
        decisions = majority_vote(np.column_stack(votes), priority, 2)
        output.loc[accepted, "majority_vote_prediction"] = decisions
        output.loc[accepted, "prediction"] = decisions
    output["calibration"] = fitted["calibration"]
    output["smoothing"] = fitted["smoothing"]
    output["effective_smoothing"] = fitted["effective_smoothing"]
    output["filter_parameter"] = np.nan if fitted["parameter"] is None else float(fitted["parameter"])
    return output
