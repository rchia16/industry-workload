"""Matched experiments on prepared feature tables."""

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits

from datasets.dataset import matched_coverage, select_modalities, select_target
from datasets.splits import experiment_folds, published_folds, reserve_baselines
from evaluator import evaluate_experiment
from preprocessing.personalization import BASELINE_METHODS, References, personalize
from reporting import append_csv, experiment_report, save_settings
from trainer import (
    MODEL_NAMES,
    feature_subsets,
    fit_experiment,
    subject_folds,
    training_features,
)


def run_experiment(data, schema, args):
    cross_task = args.protocol == "published-cross-task"
    published = args.protocol == "published-split" or cross_task
    if published != (data.dataset.iloc[0] == "ds009191"):
        raise ValueError("Published protocols are required for ds009191 and available only for ds009191")
    if published:
        if set(args.personalization) != {"none"}:
            raise ValueError("Published protocols require --personalization none")
        if not cross_task and set(args.target) != {"low-high"}:
            raise ValueError("published-split requires --target low-high")
        args.evaluation_split = args.evaluation_split or "validation"
    elif getattr(args, "evaluation_split", None):
        raise ValueError("--evaluation-split requires a published protocol")
    if args.protocol.endswith("calibration") and schema["feature_version"] != "window_v2":
        raise ValueError("Calibration requires interval metadata. Re-prepare from raw data.")
    if args.models == ["all"]:
        args.models = list(MODEL_NAMES)
    if set(args.models) - set(MODEL_NAMES):
        raise ValueError(f"Choose models from {' '.join(MODEL_NAMES)}")
    if args.seed < 0 or args.seed >= 2**32:
        raise ValueError("Seed must be between 0 and 4294967295")
    if args.jobs < 1 or (args.max_folds is not None and args.max_folds < 1):
        raise ValueError("Jobs and fold limits must be positive")
    fold_jobs = getattr(args, "fold_jobs", 1)
    if fold_jobs < 1:
        raise ValueError("--fold-jobs must be positive")
    if fold_jobs > 1:
        if args.protocol not in ("cross-subject", "cross-task-subject"):
            raise ValueError("--fold-jobs > 1 requires cross-subject or cross-task-subject")
        if args.jobs != 1:
            raise ValueError("--fold-jobs > 1 requires --jobs 1")
    if args.dry_run:
        fold_jobs = 1
    if any(k <= 0 for k in getattr(args, "top_k", [])):
        raise ValueError("--top-k values must be positive")
    if not all(0 < t < float("inf") for t in args.calibration_seconds):
        raise ValueError("Calibration budgets must be finite and positive")
    if not 0 < args.baseline_seconds < float("inf"):
        raise ValueError("Baseline duration must be finite and positive")
    args.calibration_seconds = sorted(set(args.calibration_seconds))
    args.personalization = list(dict.fromkeys(args.personalization))
    modalities = select_modalities(data, schema, args)
    coverage = matched_coverage(data, modalities)
    initial_skips = []
    reserved = data.iloc[:0]
    candidates = data
    if set(args.personalization) & set(BASELINE_METHODS):
        if schema["feature_version"] != "window_v2":
            raise ValueError("Rest personalization requires window_v2 interval metadata")
        candidates, reserved = reserve_baselines(
            data, coverage.all(axis=1), args.protocol, args.baseline_seconds, initial_skips
        )
    if args.protocol.endswith("calibration") and min(args.calibration_seconds) < data.duration.max():
        raise ValueError("Every calibration budget must cover at least one window per class")
    output = args.output
    if not args.dry_run:
        save_settings(data, schema, args)
    metrics, exclusions = [], []
    fits = split_count = 0
    for target in dict.fromkeys(args.target):
        skipped, seen = initial_skips.copy(), set()
        frame = select_target(candidates, coverage, target, skipped)
        fold_skips = []
        folds = (published_folds(frame, args.evaluation_split, fold_skips, cross_task=cross_task) if published else
                 experiment_folds(frame, args.protocol, args.calibration_seconds, args.adaptation, fold_skips))

        def jobs():
            for name, source, calibration, test, arm, seconds in folds:
                if args.max_folds and len(seen) >= args.max_folds and name not in seen:
                    break
                seen.add(name)
                training, labelled, held = frame.loc[source], frame.loc[calibration], frame.loc[test]
                refs = References.for_fold(reserved, training, held)
                info = dict(target=target, protocol=args.protocol, fold=name, adaptation=arm, seconds=seconds)
                preceding_skips = fold_skips.copy()
                fold_skips.clear()
                yield (training, labelled, held, refs, info), preceding_skips

        def write_csv(frame, filename):
            append_csv(frame, output / filename)

        def evaluate(job, write):
            return fit_fold(job, modalities, schema, args, published, write)

        try:
            for job, preceding_skips, result in run_folds(jobs(), fold_jobs, split_count, evaluate, write_csv):
                training, labelled, held, refs, info = job
                count, rows, fold_exclusions = result
                if not args.dry_run:
                    with (output / "splits.json").open("a") as stream:
                        stream.write("[\n" if not split_count else ",\n")
                        json.dump(
                            dict(
                                **info,
                                source=training.sample_id.tolist(),
                                source_baseline=refs.source.sample_id.tolist(),
                                target_baseline=refs.target.sample_id.tolist(),
                                calibration=labelled.sample_id.tolist(),
                                test=held.sample_id.tolist(),
                            ),
                            stream,
                        )
                split_count += 1
                fits += count
                metrics.extend(rows)
                skipped.extend(preceding_skips)
                skipped.extend(fold_exclusions)
        except BaseException:
            if not args.dry_run:
                finish_splits(output, split_count)
            raise
        skipped.extend(fold_skips)
        if not seen and not skipped:
            skipped.append(dict(reason="No eligible folds"))
        for entry in skipped:
            print("Skipped", entry)
            exclusions.append({"target": target, **entry})
    print(f"{fits} outer classifier fits across {split_count} train/test splits")
    if not args.dry_run:
        finish_splits(output, split_count)
        experiment_report(output, metrics, exclusions, args.seed)
    if not fits or (not args.dry_run and not any(row["status"] == "ok" for row in metrics)):
        raise ValueError("No feasible experiment. Check sensor, task, class and calibration coverage.")


def finish_splits(output, split_count):
    with (output / "splits.json").open("a") as stream:
        stream.write("]\n" if split_count else "[]\n")


def run_folds(jobs, workers, first_split, evaluate, write_csv):
    """Run a bounded number of folds and emit results in split order."""
    def numbered_jobs():
        for split, (job, preceding_skips) in enumerate(jobs, first_split):
            yield (*job[:-1], dict(split=split, **job[-1])), preceding_skips

    pending_jobs = numbered_jobs()
    if workers == 1:
        for job, preceding_skips in pending_jobs:
            yield job, preceding_skips, evaluate(job, write_csv)
        return

    def buffered_evaluation(job):
        chunks = []
        result = evaluate(job, lambda frame, filename: chunks.append((frame, filename)))
        return result, chunks

    # OpenMP's thread limit is local to each worker. The CLI limits BLAS globally.
    pool = ThreadPoolExecutor(max_workers=workers, initializer=threadpool_limits, initargs=(1, "openmp"))
    try:
        pending = deque((job, skips, pool.submit(buffered_evaluation, job))
                        for job, skips in islice(pending_jobs, workers))
        while pending:
            job, skips, future = pending.popleft()
            try:
                result, chunks = future.result()
            except Exception as error:
                info = job[-1]
                error.add_note(f"Worker failed in {info['target']} fold {info['fold']}")
                raise
            for frame, filename in chunks:
                write_csv(frame, filename)
            yield job, skips, result
            for next_job, next_skips in islice(pending_jobs, 1):
                pending.append((next_job, next_skips, pool.submit(buffered_evaluation, next_job)))
    finally:
        pool.shutdown(cancel_futures=True)


def fit_fold(job, modalities, schema, args, published, write_csv):
    training, labelled, held, refs, info = job
    person = f" {held.subject.iloc[0]}" if info["adaptation"] == "individual" and args.protocol == "task-calibration" else ""
    print(
        f"{info['target']} {info['fold']} {info['adaptation']}{person} {info['seconds']:g}s | "
        f"source {len(training)}, calibration {len(labelled)}, test {len(held)}",
        flush=True,
    )
    fits, metrics, skipped = 0, [], []
    for (modality, representation), columns in modalities.items():
        for method in args.personalization:
            group = dict(**info, modality=modality, representation=representation, personalization=method)
            try:
                count, results = compare_models(
                    training, labelled, held, refs, columns, schema, args, group, skipped, write_csv
                )
            except ValueError as error:
                skipped.append(dict(**group, reason=str(error)))
                continue
            fits += count
            metrics.extend(results)
    if published and fits:
        fits += 1
        if not args.dry_run:
            metrics.extend(timing_baseline(training, held, args, info, write_csv))
    return fits, metrics, skipped


def timing_baseline(train, held, args, info, write_csv):
    from sklearn.tree import DecisionTreeClassifier

    start = perf_counter()
    params = dict(max_depth=4, class_weight="balanced", random_state=args.seed)
    model = DecisionTreeClassifier(**params).fit(train[["start"]], train.label)
    training_seconds = perf_counter() - start
    pred, metrics = evaluate_experiment(model, held, ["start"])
    run = dict(**info, modality="timing", representation="non-eeg", personalization="none",
               subset="all", model="tree")
    write_csv(pred.assign(**run), "predictions.csv")
    return [dict(**run, **row, tuned=json.dumps(params), feature_count=1,
                 training_seconds=training_seconds, transform_seconds=0.0) for row in metrics]


def tuning_folds(source, transformed, refs, columns, method, seed):
    """Share source-only inner folds across all classifier and feature comparisons."""
    pairs = []
    for train_ids, valid_ids in subject_folds(source.subject, 3, seed):
        train = source[source.subject.isin(train_ids)]
        valid = source[source.subject.isin(valid_ids)]
        if method == "blcpred":
            # The outer cross-fitted estimates may depend on inner validation people.
            inner_refs = References(
                refs.source[refs.source.subject.isin(train_ids)],
                refs.source[refs.source.subject.isin(valid_ids)],
            )
            a, b, _ = personalize(train, train.iloc[:0], valid, inner_refs, columns, method, seed)
        else:
            # All other transformations are participant-local or the identity.
            a, b = transformed.loc[train.index], transformed.loc[valid.index]
        pairs.append((a, b))
    return pairs


def compare_models(source, calibration, test, refs, columns, schema, args, info, skipped, write_csv):
    """Transform once per fold, representation and method. Stream model predictions."""
    method = info["personalization"]
    metadata = [
        "dataset",
        "sample_id",
        "subject",
        "session",
        "recording_id",
        "task",
        "level",
        "start",
        "label",
    ]
    start = perf_counter()
    train, held, expanded = personalize(
        source[metadata + columns],
        calibration[metadata + columns],
        test[metadata + columns],
        refs,
        columns,
        method,
        args.seed,
    )
    ranked = [c for c in expanded if train[c].notna().any()]
    if not ranked or not held[ranked].notna().any().any():
        raise ValueError("No usable features after personalization")
    if args.tune and source.subject.nunique() < 3:
        raise ValueError("Tuning requires three source participants")
    inner = None
    if args.tune and not args.dry_run:
        inner = tuning_folds(source[metadata + columns], train, refs, columns, method, args.seed)
    transform_seconds = perf_counter() - start
    families = {
        c: schema["families"][c.removesuffix("__rest_mean").removesuffix("__rest_sd")] for c in expanded
    }
    if args.command == "explore" and not args.dry_run:
        prep = training_features(train, ranked)
        ranked = [prep["columns"][i] for i in prep["ranking"]]
        ranking = pd.DataFrame(
            dict(feature=ranked, rank=range(1, len(ranked) + 1), score=prep["scores"][prep["ranking"]])
        )
        write_csv(ranking.assign(**info), "feature_rankings.csv")
    metrics = []
    fits = 0
    for subset, features in feature_subsets(ranked, families, args):
        for model in dict.fromkeys(args.models):
            run = dict(**info, subset=subset, model=model)
            if model == "knn" and not args.tune and len(train) < 5:
                skipped.append(dict(**run, reason="KNN needs five training windows"))
                continue
            if args.dry_run:
                fits += 1
                continue
            try:
                start = perf_counter()
                fitted, params = fit_experiment(
                    train, features, model, args, inner, expanded if subset.startswith("top-") else features
                )
                training_seconds = perf_counter() - start
                pred, rows = evaluate_experiment(fitted, held, features)
            except ValueError as error:
                skipped.append(dict(**run, reason=str(error)))
                continue
            fits += 1
            write_csv(pred.assign(**run), "predictions.csv")
            for row in rows:
                metrics.append(
                    dict(
                        **run,
                        **row,
                        tuned=json.dumps(params),
                        feature_count=len(features),
                        training_seconds=training_seconds,
                        transform_seconds=transform_seconds,
                    )
                )
    return fits, metrics
