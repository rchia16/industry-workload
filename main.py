"""Load prepared features, split groups, fit, evaluate and save each fold."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from datasets.dataset import load_table
from datasets.splits import make_folds
from evaluator import predict_ds003838_probabilities, smooth_probabilities
from reporting import write_report
from trainer import fit_classifier, make_classical_models, train_cog_specialists
from utils import safe_name, set_seed


def parse_args():
    import sys

    from datasets.recordings import SENSORS
    from preprocessing.personalization import METHODS
    from preprocessing.representations import REPRESENTATIONS
    from trainer import MODEL_NAMES

    parser = argparse.ArgumentParser(description="Prepare and compare mental workload experiments.")
    parser.add_argument("--config", type=Path, help="Existing JSON experiment (legacy interface)")
    commands = parser.add_subparsers(dest="command")
    prep = commands.add_parser("prepare", help="Extract local window features")
    prep.add_argument("--dataset", choices=SENSORS, required=True)
    prep.add_argument("--input", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--window", type=float, help="Window length in seconds (default 20)")
    prep.add_argument(
        "--eeg-comparison",
        action="store_true",
        help="Default to EEG Fourier + wavelet, 4 s windows and 2 s stride",
    )
    prep.add_argument("--representations", nargs="+", choices=REPRESENTATIONS)
    prep.add_argument("--stride", type=float, help="Seconds, default a quarter window")
    prep.add_argument("--sensors", nargs="+", help="Sensor names or all (default)")
    prep.add_argument("--include-task-rest", action="store_true", help="Include annotated ds009191 rest blocks")
    prep.add_argument("--rest", choices=["open", "closed"], default="open", help="COG eye condition")
    prep.add_argument("--unive-pairing", choices=["none", "task-relative"], default="none")
    commands.add_parser("inspect", help="List coverage and feasible experiments")
    for command in ("run", "explore"):
        p = commands.add_parser(command, help="Compare models" if command == "run" else "Explore features")
        p.add_argument("--config", type=Path, help="JSON defaults, command-line flags take precedence")
        p.add_argument("--output", type=Path)
        p.add_argument("--target", nargs="+", choices=["low-high", "rest-high"], default=["low-high"])
        p.add_argument(
            "--protocol",
            choices=[
                "cross-subject",
                "cross-task",
                "cross-task-subject",
                "subject-calibration",
                "task-calibration",
                "published-split",
                "published-cross-task",
            ],
            default="cross-subject",
        )
        p.add_argument("--evaluation-split", choices=["validation", "test"],
                       help="Published holdout to evaluate (default validation)")
        p.add_argument(
            "--adaptation", nargs="+", choices=["pooled", "individual"], default=["pooled", "individual"]
        )
        p.add_argument("--calibration-seconds", type=float, nargs="+", default=[20.0])
        p.add_argument("--modalities", nargs="+", default=["eeg"],
                       help="Combine sensors with +. HAL full_fusion selects eeg+ppg+red+spo2+acc+gyro")
        p.add_argument(
            "--representations",
            nargs="+",
            choices=REPRESENTATIONS,
            help="Compare EEG feature sets on matched windows",
        )
        p.add_argument(
            "--personalization",
            nargs="+",
            choices=METHODS,
            default=["none"],
            help="personal uses all target data and is retrospective only",
        )
        p.add_argument(
            "--baseline-seconds",
            type=float,
            default=30,
            help="Initial rest time reserved per person and side",
        )
        p.add_argument("--features", nargs="+", help="Exact feature names or feature families")
        p.add_argument(
            "--models",
            "--model",
            nargs="+",
            default=["logistic"],
            help="Choose all or " + ", ".join(MODEL_NAMES),
        )
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--max-folds", type=int)
        p.add_argument("--jobs", type=int, default=1)
        if command == "run":
            p.add_argument("--fold-jobs", type=int, default=1, help="Concurrent subject holdout folds")
        p.add_argument("--tune", action="store_true", help="Three-fold training-participant tuning")
        if command == "explore":
            p.add_argument(
                "--analysis",
                choices=["univariate", "ablation", "ranking", "top-k"],
                nargs="+",
                default=["ranking"],
            )
            p.add_argument("--top-k", type=int, nargs="+", default=[5, 10, 20])
    for name, p in commands.choices.items():
        p.add_argument("--subjects", nargs="+")
        p.add_argument("--tasks", nargs="+", help="Limit task families (rest retained)")
        if name != "prepare":
            p.add_argument("--data", type=Path, help="Prepared directory or CSV with companion JSON")
            p.add_argument("--window", type=float, help="Window length for a multi-duration table")
        if name != "inspect":
            p.add_argument("--dry-run", action="store_true")
    argv = sys.argv[1:]
    argv = [item for arg in argv for item in (arg.split("=", 1) if arg.startswith("--config=") else [arg])]
    if argv and argv[0] in ("run", "explore") and "--config" in argv:
        position = argv.index("--config")
        if position + 1 >= len(argv):
            parser.error("--config requires a file")
        defaults = json.loads(Path(argv[position + 1]).read_text())
        if not isinstance(defaults, dict):
            parser.error("Config must be a JSON object")
        flags = []
        for key, value in defaults.items():
            if (
                key
                in (
                    "command",
                    "config",
                    "dataset",
                    "feature_version",
                    "input_sha256",
                    "schema_sha256",
                    "packages",
                    "unive_pairing",
                    "partial_run",
                )
                or value is None
                or value is False
            ):
                continue
            flags.append("--" + key.replace("_", "-"))
            if value is not True:
                flags.extend(map(str, value if isinstance(value, list) else [value]))
        argv = [argv[0], *flags, *argv[1:]]
    args = parser.parse_args(argv)
    if not args.command:
        if not args.config:
            parser.print_help()
            parser.exit()
    elif args.command == "prepare":
        args.representations = args.representations or (
            ["fourier", "wavelet"] if args.eeg_comparison else ["standard"]
        )
        args.sensors = args.sensors or (["eeg"] if args.eeg_comparison else ["all"])
        if args.window is None:
            args.window = 4 if args.eeg_comparison else 20
        if args.stride is None:
            args.stride = (args.window if args.dataset == "ds009191"
                           else args.window / (2 if args.eeg_comparison else 4))
    elif not args.data:
        parser.error("--data is required")
    elif args.command != "inspect" and not args.output and not args.dry_run:
        parser.error("--output is required")
    return args


def main():
    from threadpoolctl import threadpool_limits

    from datasets.dataset import read_experiment

    args = parse_args()
    if not args.command:
        return legacy_experiment(args.config)
    with threadpool_limits(limits=1):
        if args.command == "prepare":
            from prepare_datasets.windows import prepare

            return prepare(args)
        data, schema = read_experiment(args.data)
        if args.subjects:
            data = data[
                data.subject.str.split(":").str[-1].isin(args.subjects) | data.subject.isin(args.subjects)
            ]
        if args.tasks:
            missing = set(args.tasks) - set(data.task)
            if missing:
                raise ValueError(f"Unknown tasks: {sorted(missing)}. Use inspect to list tasks.")
            selected = data.task.isin(args.tasks)
            if data.dataset.iloc[0] != "ds009191":
                selected |= data.level.eq("rest")
            data = data[selected]
        if args.window is not None:
            data = data[data.duration.eq(args.window)]
        if data.empty:
            raise ValueError("No windows for this selection")
        if args.command == "inspect":
            from datasets.dataset import inspect_table

            return inspect_table(data, schema)
        from experiments import run_experiment

        run_experiment(data, schema, args)


def legacy_experiment(config_path):
    config_path = config_path.expanduser().resolve()
    config = json.loads(config_path.read_text())
    if config.get("max_folds") is not None and config["max_folds"] < 1:
        raise ValueError("max_folds must be positive")
    if config.get("inner_folds", 3) < 2 or config.get("n_jobs", 1) == 0:
        raise ValueError("inner_folds must be >= 2 and n_jobs cannot be zero")
    seed = config.setdefault("seed", 42)
    set_seed(seed)
    output = Path(config["output_dir"]).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "resolved_config.json").exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    if config.get("reproduction") == "cog_stew_transfer":
        from datasets.cog import load_epoch_windows
        frames = []
        for dataset in ("cog", "stew"):
            frame = load_epoch_windows(config[dataset + "_manifest"],
                                       output / "cache" / dataset, dataset)
            if dataset == "cog":
                frame = frame[frame.task.eq("matb") & frame.condition.isin(("easy", "difficult"))]
            else:
                frame = frame[frame.condition.isin(("eyes-open-rest", "multitasking"))]
            frame = frame.copy()
            frame["label"] = frame.condition.isin(("difficult", "multitasking")).astype(int)
            frame["subject"] = dataset + ":" + frame.subject.astype(str)
            frames.append(frame)
        data = pd.concat(frames, ignore_index=True)
        columns = [f"feature_{i}" for i in range(70)]
        predictions, assignments = [], []
        for target in ("cog", "stew"):
            training, test = data[data.dataset != target], data[data.dataset == target].copy()
            if set(training.label) != {0, 1} or set(test.label) != {0, 1}:
                raise ValueError("Transfer requires both endpoint classes in each dataset")
            model = make_classical_models(seed, 1, 2)["logistic_regression"]
            model.fit(training[columns].to_numpy(), training.label)
            test["probability"] = model.predict_proba(test[columns].to_numpy())[:, 1]
            test["fold"] = target
            predictions.append(test.drop(columns=columns))
            joblib.dump({"classifier": model, "feature_order": columns,
                         "training_participants": sorted(training.subject.unique()),
                         "config": config}, output / f"transfer_to_{target}.joblib")
            assignments.append({"fold": target, "train_subjects": sorted(training.subject.unique()),
                                "test_subjects": sorted(test.subject.unique())})
        predictions = pd.concat(predictions, ignore_index=True)
        if config.get("smoothing_seconds"):
            predictions["shift"] = 2.
            predictions = smooth_probabilities(predictions, config["smoothing_seconds"])
        write_report(predictions, output, seed)
        (output / "resolved_config.json").write_text(json.dumps(config, indent=2))
        (output / "splits.json").write_text(json.dumps(assignments, indent=2))
        return
    if config.get("reproduction") == "cog_soft_vote":
        from datasets.cog import load_epoch_windows
        data = load_epoch_windows(config["manifest"], config.get("cache_dir", output / "cache"))
        columns = [f"feature_{i}" for i in range(70)]
        all_predictions, assignments = [], []
        for subject in sorted(data.subject.unique()):
            train = data[data.subject != subject]
            test = data[data.subject == subject].copy()
            members = train_cog_specialists(train, seed)
            for name, model in members.items():
                test["p_" + name] = model.predict_proba(test[columns].to_numpy())[:, 1]
            test["probability"] = (test.p_nback + test.p_matb) / 2
            test["fold"] = subject
            all_predictions.append(test.drop(columns=columns))
            folder = output / "folds" / safe_name(subject)
            folder.mkdir(parents=True)
            joblib.dump({"members": members, "feature_order": columns,
                         "training_participants": sorted(train.subject.unique()),
                         "config": config}, folder / "specialists.joblib")
            assignments.append({"fold": subject, "train_samples": train.sample_id.tolist(),
                                "test_samples": test.sample_id.tolist()})
        predictions = pd.concat(all_predictions, ignore_index=True)
        if config.get("smoothing_seconds"):
            predictions["shift"] = 2.
            predictions = smooth_probabilities(predictions, config["smoothing_seconds"])
        predictions.to_csv(output / "all_recording_predictions.csv", index=False)
        endpoints = ((predictions.task.eq("n-back") & predictions.condition.isin(("0-back", "2-back")))
                     | (predictions.task.eq("matb") & predictions.condition.isin(("easy", "difficult"))))
        scored = predictions[endpoints].copy()
        scored["label"] = scored.condition.isin(("2-back", "difficult")).astype(int)
        write_report(scored, output, seed)
        (output / "resolved_config.json").write_text(json.dumps(config, indent=2))
        (output / "splits.json").write_text(json.dumps(assignments, indent=2))
        return
    tables, definitions = [], []
    for path in config["inputs"]:
        data, schema = load_table(path)
        tables.append(data)
        definitions.append(schema)
    if len({definition["feature_version"] for definition in definitions}) != 1:
        raise ValueError("Cannot transfer between incompatible feature versions")
    data = pd.concat(tables, ignore_index=True)
    if data.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs across input tables")
    if config.get("tasks"):
        data = data[data.task.isin(config["tasks"])].reset_index(drop=True)
    duration = config.get("duration", 20)
    if config.get("comparison_durations"):
        durations = config["comparison_durations"]
        if duration not in durations:
            raise ValueError("Selected duration must be in comparison_durations")
        common = data[data.duration.isin(durations)].groupby(["recording_id", "start"]).duration.nunique()
        keys = set(common[common == len(set(durations))].index)
        data = data[[key in keys for key in zip(data.recording_id, data.start)]].copy()
        data[["dataset", "subject", "recording_id", "start", "duration"]].to_csv(
            output / "duration_comparison_cohort.csv", index=False)
    data = data[data.duration.eq(duration)].reset_index(drop=True)
    if data.empty:
        raise ValueError("No windows for requested duration/tasks; inspect preparation audits")
    if data.dataset.nunique() > 1 and data.label_source.nunique() > 1 and not config.get("allow_condition_transfer"):
        raise ValueError("Different target meanings require explicit allow_condition_transfer=true")
    prefixes = {"eeg": ("eeg_",), "ppg": ("ppg_",), "spo2": ("spo2_",),
                "dual_ppg": ("ppg_", "red_"), "eeg_ppg": ("eeg_", "ppg_", "red_"),
                "imu": ("imu_",), "ppg_imu": ("ppg_", "red_", "imu_")}
    modality = config.get("modality", "eeg")
    if config.get("model") == "eegnet" and modality != "eeg":
        raise ValueError("EEGNet supports EEG-only inputs")
    if modality not in prefixes:
        raise ValueError(f"Unsupported modality: {modality}")
    if modality != "eeg" and len({schema.get("parameters", {}).get("calibration", "none")
                                  for schema in definitions}) != 1:
        raise ValueError("Do not mix resting-calibrated and uncalibrated inputs")
    shared = set.intersection(*(set(schema["features"]) for schema in definitions))
    # Dual-wavelength models can also use the joint estimate. Keep older
    # tables and single-wavelength transfers eligible without SpO2.
    included = prefixes[modality]
    if "red_" in included and "ppg_" in included:
        included += ("spo2_",)
    columns = sorted(name for name in shared if name.startswith(included))
    if config.get("features"):
        columns = config["features"]
        if set(columns) - shared:
            raise ValueError("Requested features are not shared across inputs")
    required_prefixes = ("eeg_", "ppg_") if modality == "eeg_ppg" else prefixes[modality]
    if not columns or any(not any(name.startswith(prefix) for name in columns)
                          for prefix in required_prefixes):
        raise ValueError("Requested modalities do not have shared features across inputs")
    # Eligibility follows documented duration gates, never held-out coverage.
    if definitions[0]["feature_version"] == "shared_offline_v1" and duration < 60:
        columns = [name for name in columns if not name.endswith(
            ("rmssd_ms", "sdnn_ms", "pnn50_percent", "hf_power_ms2"))]
    elif definitions[0]["feature_version"] == "ds003838_reference_v1":
        from datasets.ds003838_long import feature_columns
        columns = [name for name in columns if name in feature_columns("eeg_ppg", duration)]
    if not columns:
        raise ValueError("No eligible features at this duration")
    folds = make_folds(data, config.get("protocol", "subject"), seed)
    config.update(feature_columns=columns, feature_version=definitions[0]["feature_version"],
                  partial_run=bool(config.get("quick") or config.get("max_folds")),
                  source_config=str(config_path))
    input_manifest = []
    for path in config["inputs"]:
        path = Path(path).expanduser().resolve()
        input_manifest.append({
            "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "schema_sha256": hashlib.sha256(path.with_suffix(".json").read_bytes()).hexdigest(),
        })
    (output / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2))
    config["packages"] = {name: version(name) for name in
                          ("numpy", "scipy", "pandas", "scikit-learn", "torch", "mne")}
    (output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "splits.json").write_text(json.dumps([
        {"fold": name, "train_samples": data.iloc[train].sample_id.tolist(),
         "test_samples": data.iloc[test].sample_id.tolist()}
        for name, train, test in folds], indent=2) + "\n")
    all_predictions = []
    for number, (name, train, test) in enumerate(folds):
        if config.get("max_folds") and number >= config["max_folds"]:
            break
        print(f"Training {name}: {len(train)} train, {len(test)} test windows", flush=True)
        fitted = fit_classifier(data.iloc[train].reset_index(drop=True), tuple(columns), config)
        predictions = data.iloc[test].drop(columns=list(shared), errors="ignore").copy()
        predictions["probability"] = predict_ds003838_probabilities(data.iloc[test], fitted)[:, 1]
        predictions["prediction"] = (predictions.probability >= .5).astype(int)
        predictions["fold"] = name
        artifact = {"format_version": 1, "fitted": fitted, "config": config,
                    "labels": {"0": "source_low", "1": "source_high"},
                    "training_participants": sorted(data.iloc[train].subject.unique()),
                    "duration": duration, "feature_version": definitions[0]["feature_version"]}
        artifact["input_definitions"] = definitions
        fold_dir = output / "folds" / (safe_name(name) + "_" + hashlib.sha256(name.encode()).hexdigest()[:8])
        fold_dir.mkdir(parents=True)
        joblib.dump(artifact, fold_dir / "model.joblib")
        predictions.to_csv(fold_dir / "predictions.csv", index=False)
        (fold_dir / "inner_splits.json").write_text(json.dumps(fitted["inner_folds"], indent=2))
        all_predictions.append(predictions)
    if not all_predictions:
        raise ValueError("No folds executed")
    predictions = pd.concat(all_predictions, ignore_index=True)
    if config.get("smoothing_seconds"):
        predictions = smooth_probabilities(predictions, config["smoothing_seconds"])
    write_report(predictions, output, seed)


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as error:
        raise SystemExit(f"Missing {error.name}. Install requirements-raw.txt for preparation "
                         "or requirements.txt for legacy experiments.") from error
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise SystemExit(str(error)) from error
