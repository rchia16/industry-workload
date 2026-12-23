"""Prepared feature tables with explicit metadata and feature definitions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {"dataset", "subject", "session", "recording_id", "task", "condition",
            "label", "label_source", "sample_id", "start", "duration"}
SIGNAL_COLUMNS = {"eeg_signal", "eeg_sfreq", "eeg_channels"}
PHYSIOLOGICAL_EEG = {"eeg_frontal_theta_db", "eeg_posterior_alpha_db",
                     "eeg_frontal_theta_posterior_alpha_db"}


def validate_table(data, features):
    missing = REQUIRED - set(data.columns)
    if missing or data.empty:
        raise ValueError(f"Empty table or missing metadata: {sorted(missing)}")
    if data[list(REQUIRED)].isna().any().any():
        raise ValueError("Required metadata contain missing values")
    if data.sample_id.duplicated().any() or not set(data.label).issubset({0, 1}):
        raise ValueError("Duplicate sample IDs or nonbinary targets")
    if (data.duration < 4).any() or not np.isfinite(data[["start", "duration"]]).all().all():
        raise ValueError("Invalid window boundaries")
    if not features or set(features) - set(data.columns):
        raise ValueError("Missing or empty feature definitions")
    if set(features) & (REQUIRED | SIGNAL_COLUMNS):
        raise ValueError("Metadata cannot be predictor features")
    for feature in features:
        pd.to_numeric(data[feature], errors="raise")


def load_table(path):
    path = Path(path).expanduser().resolve()
    data = pd.read_csv(path, dtype={"subject": str, "session": str})
    if "eeg_signal" in data:
        data["eeg_signal"] = [str((path.parent / value).resolve()) for value in data.eeg_signal]
    schema = json.loads(path.with_suffix(".json").read_text())
    validate_table(data, schema["features"])
    for name in ("subject", "recording_id", "sample_id"):
        # Idempotent namespacing supports prepared tables copied between repos.
        data[name] = [value if str(value).startswith(f"{dataset}:") else f"{dataset}:{value}"
                      for dataset, value in zip(data.dataset, data[name])]
    return data, schema


def save_table(data, path, feature_version, parameters):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    features = [name for name in data if name.startswith(("eeg_", "ppg_", "red_", "spo2_", "imu_"))
                and name not in SIGNAL_COLUMNS]
    validate_table(data, features)
    data.to_csv(path, index=False)
    path.with_suffix(".json").write_text(json.dumps({
        "feature_version": feature_version, "features": features,
        "parameters": parameters,
    }, indent=2) + "\n")


class EEGWindowDataset:
    """Load prepared voltage arrays lazily and apply training-channel statistics."""

    def __init__(self, data, mean, scale):
        self.data = data.reset_index(drop=True)
        self.mean, self.scale = mean, scale

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        import torch
        row = self.data.iloc[index]
        values = np.load(row.eeg_signal)
        x = ((values - self.mean[:, None]) / self.scale[:, None]).astype(np.float32)
        return torch.from_numpy(x[None]), torch.tensor(int(row.label), dtype=torch.long)


def feature_family(column):
    sensor, _, name = column.partition("_")
    if sensor == "eeg":
        if column in PHYSIOLOGICAL_EEG:
            return "eeg_physiological"
        if name.startswith(("wavelet_", "fourier_")):
            return "_".join(column.split("_")[:3])
        for key in ("relative", "entropy", "peak", "theta_alpha", "delta", "theta", "alpha", "beta"):
            if key in name:
                return "eeg_" + key
    if sensor in ("ppg", "ecg", "red"):
        if "entropy" in name:
            return sensor + "_entropy"
        if any(key in name for key in ("width", "amplitude", "crest", "pwa")):
            return sensor + "_morphology"
        return sensor + "_timing"
    return sensor


def validate_intervals(data):
    if data.duplicated(["recording_id", "start", "duration"]).any():
        raise ValueError("Duplicate physical window")
    if data.groupby("recording_id")[["subject", "session", "task"]].nunique().gt(1).any().any():
        raise ValueError("Recording ID reused across subjects, sessions or tasks")
    intervals = data[["recording_id", "interval_start", "interval_end", "level"]].drop_duplicates()
    intervals = intervals.sort_values(["recording_id", "interval_start"])
    previous = intervals.groupby("recording_id").interval_end.shift()
    if (intervals.interval_start < previous - 1e-7).any():
        raise ValueError("Overlapping condition intervals in one recording")


def read_experiment(path):
    """Read either the three-condition window table or a legacy binary table."""
    from datasets.recordings import SENSORS

    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "features.csv"
    schema = json.loads(path.with_suffix(".json").read_text())
    if schema["feature_version"] != "window_v2":
        data, schema = load_table(path)
        data["level"] = data.label.map({0: "low", 1: "high"})
        if data.label_source.eq("rest_vs_simkap").any():
            raise ValueError("STEW has no low/high task endpoints")
    else:
        data = pd.read_csv(path, dtype={"subject": str, "session": str})
        required = (REQUIRED - {"label", "label_source"}) | {"level", "interval_start", "interval_end"}
        if required - set(data) or data[list(required)].isna().any().any():
            raise ValueError("Missing window or interval metadata")
        if not data.level.isin(["low", "high", "rest"]).all():
            raise ValueError("Unknown workload level")
        times = data[["interval_start", "start", "duration", "interval_end"]]
        if (
            not np.isfinite(times).all().all()
            or (data.duration < 4).any()
            or (data.start < data.interval_start - 1e-6).any()
            or (data.start + data.duration > data.interval_end + 1e-6).any()
        ):
            raise ValueError("Invalid recording interval boundaries")
    if data.empty or data.dataset.nunique() != 1 or data.sample_id.duplicated().any():
        raise ValueError("Expected unique windows from one dataset")
    sensors = set().union(*SENSORS.values(), {"imu"})
    columns = schema["features"]
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Empty or duplicate feature list")
    for column in columns:
        if (
            column not in data
            or column in SIGNAL_COLUMNS
            or column.split("_")[0] not in sensors
            or "_" not in column
        ):
            raise ValueError(f"Invalid feature column: {column}")
        if not pd.api.types.is_numeric_dtype(data[column]):
            data[column] = pd.to_numeric(data[column], errors="raise")
    data = data.replace([np.inf, -np.inf], np.nan)
    if schema["feature_version"] == "window_v2":
        validate_intervals(data)
    if data.dataset.iloc[0] == "ds009191":
        from datasets.ds009191 import CONDITIONS, SPLITS

        if (
            "published_split" not in data or not data.published_split.isin(SPLITS).all()
            or data.groupby("subject").published_split.nunique().gt(1).any()
            or not data.condition.eq(pd.Series(
                [CONDITIONS.get(task, {}).get(level) for task, level in zip(data.task, data.level)],
                index=data.index,
            )).all()
        ):
            raise ValueError("Invalid ds009191 conditions or published participant splits")
    schema["families"] = {c: feature_family(c) for c in columns}
    return data, schema


def inspect_table(data, schema):
    from preprocessing.representations import representation

    print("Dataset", data.dataset.iloc[0], " | Feature version", schema["feature_version"])
    reps = {representation(c) for c in schema["features"]} - {None}
    if reps:
        print("EEG representations", " ".join(sorted(reps)))
    print("Participants", " ".join(sorted(data.subject.unique())))
    print("Window counts before sensor selection")
    print(data.groupby(["duration", "task", "level"]).size().to_string())
    if "published_split" in data:
        print("Published split coverage (participants / windows)")
        print(data.groupby("published_split").agg(participants=("subject", "nunique"),
                                                 windows=("subject", "size")).to_string())
    for sensor in sorted({c.split("_")[0] for c in schema["features"]}):
        columns = [c for c in schema["features"] if c.startswith(sensor + "_")]
        usable = data[columns].notna().any(axis=1)
        subset = data[usable]
        print(f"\n{sensor} | {len(subset)} windows | {subset.subject.nunique()} people")
        for family in sorted({schema["families"][c] for c in columns}):
            print(" ", family, " ".join(c for c in columns if schema["families"][c] == family))
        contrasts = [("low-high", "low")]
        if subset.level.eq("rest").any() or "published_split" not in data:
            contrasts.append(("rest-high", "rest"))
        for target, level in contrasts:
            rows = subset[subset.level.isin([level, "high"])]
            people = rows.groupby("subject")["level"].nunique().eq(2).sum()
            if "published_split" in data:
                print(f"  {target} | paired participants {people}")
                continue
            tasks = rows.loc[rows.level == "high", "task"].nunique()
            if level == "low":
                tasks = rows.groupby("task")["level"].nunique().eq(2).sum()
            independent = rows[rows.level.eq("rest")].groupby("subject").recording_id.nunique().ge(2).sum()
            transfer = tasks >= 2 and (level == "low" or independent > 0)
            print(f"  {target} | paired participants {people} | task transfer candidate {transfer}")
    if "published_split" in data:
        print("Use run --dry-run --protocol published-split --modalities fnirs to check validation feasibility.")
    else:
        print("Use run --dry-run to check exact fold and calibration feasibility.")


def select_modalities(data, schema, args):
    from datasets.recordings import MUSE
    from preprocessing.representations import components, representation

    columns = schema["features"]
    # Existing tables may include columns for several window durations.
    if (
        data.duration.nunique() == 1
        and schema["feature_version"] == "shared_offline_v1"
        and data.duration.iloc[0] < 60
    ):
        columns = [
            c for c in columns if not c.endswith(("rmssd_ms", "sdnn_ms", "pnn50_percent", "hf_power_ms2"))
        ]
    families = schema["families"]
    if args.features:
        unknown = set(args.features) - set(columns) - set(families.values())
        if unknown:
            raise ValueError(f"Unknown features or families: {sorted(unknown)}")
        columns = [c for c in columns if c in args.features or families[c] in args.features]
    else:
        columns = [c for c in columns if c not in PHYSIOLOGICAL_EEG]
    if data.duration.nunique() != 1:
        raise ValueError("Choose one --window length per comparison")
    available = sorted({c.split("_")[0] for c in columns})
    modalities = args.modalities if args.modalities != ["all"] else available
    selected = {}
    for modality in modalities:
        if modality == "full_fusion":
            if data.dataset.iloc[0] != "hal":
                raise ValueError("full_fusion requires HAL data")
            sensors = {"eeg", "ppg", "red", "spo2", "acc", "gyro"}
        else:
            sensors = set(modality.split("+"))
        missing = sensors - set(available)
        if missing:
            raise ValueError(f"Unavailable sensors for {modality}: {' '.join(sorted(missing))}. "
                             f"Available: {' '.join(available)}. Check preparation audit.json.")
        if (
            data.dataset.iloc[0] in ("universe", "unive")
            and sensors & MUSE
            and sensors - MUSE
            and schema["parameters"].get("unive_pairing") != "task-relative"
        ):
            raise ValueError("UNIVERSE cross-device fusion requires prepare --unive-pairing task-relative")
        cols = [c for c in columns if c.split("_")[0] in sensors]
        if "eeg" not in sensors:
            selected[modality, "non-eeg"] = cols
            continue
        available_reps = {representation(c) for c in cols} - {None}
        defaults = ["standard"] if "standard" in available_reps else sorted(available_reps)
        for name in args.representations or defaults:
            required = set(components([name]))
            if required - available_reps:
                raise ValueError(f"Missing EEG features for {name}. Prepare with --representations {name}.")
            selected[modality, name] = [c for c in cols if representation(c) in required | {None}]
    if args.representations and all(rep == "non-eeg" for _, rep in selected):
        raise ValueError("EEG representations require an EEG modality")
    return selected


def matched_coverage(data, modalities):
    """Require at least one value from every selected sensor and EEG representation."""
    from preprocessing.representations import representation

    groups = {}
    for columns in modalities.values():
        for c in columns:
            key = representation(c) or c.split("_")[0]
            groups.setdefault(key, set()).add(c)
    return pd.DataFrame({k: data[sorted(cols)].notna().any(axis=1) for k, cols in groups.items()})


def select_target(data, coverage, target, exclusions):
    negative = target.split("-")[0]
    frame = data[data.level.isin([negative, "high"])].copy()
    frame["label"] = frame.level.eq("high").astype(int)
    available = coverage.loc[frame.index]
    frame["usable"] = available.all(axis=1)
    for sensor, usable in available.items():
        levels = set(frame.loc[usable, "level"])
        if levels != {negative, "high"}:
            exclusions.append(
                dict(modality=sensor, reason=f"Missing {negative} or high windows for {sensor}")
            )
    return frame
