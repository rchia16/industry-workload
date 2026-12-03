"""Preprocess each task/condition recording into its own resumable FIF file."""

from __future__ import annotations

import json
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from preprocessing.eeg import RecordingQualityError, signal_processing


BASE_MANIFEST_COLUMNS = (
    "dataset",
    "subject",
    "session",
    "task",
    "condition",
    "workload_level",
    "epochs_path",
)
OPTIONAL_MANIFEST_COLUMNS = (
    "cohort", "workload_rating", "trial", "start_sample",
    "trial_count", "segment_duration",
)


def safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))


def _recording_id(row: pd.Series) -> str:
    recording_id = "/".join(
        str(row[name]) for name in ("subject", "session", "task", "condition")
    )
    if "trial" in row.index:
        recording_id += f"/trial-{int(row['trial']):02d}"
    return recording_id


def _epoch_path(row: pd.Series, output_dir: Path) -> Path:
    filename = "_".join(
        safe_name(row[name])
        for name in ("subject", "session", "task", "condition")
    )
    if "trial" in row.index:
        filename += f"_trial-{int(row['trial']):02d}"
    filename += "-epo.fif"
    return output_dir / "epochs" / filename


def _manifest_columns(recordings: pd.DataFrame) -> tuple[str, ...]:
    optional = tuple(
        name for name in OPTIONAL_MANIFEST_COLUMNS if name in recordings.columns
    )
    return (*BASE_MANIFEST_COLUMNS, *optional)


def _manifest_row(
    row: pd.Series,
    epoch_path: Path,
    output_dir: Path,
    columns: tuple[str, ...],
) -> dict:
    values = {
        "dataset": row["dataset"],
        "subject": row["subject"],
        "session": row["session"],
        "task": row["task"],
        "condition": row["condition"],
        "workload_level": row["workload_level"],
        "epochs_path": str(epoch_path.relative_to(output_dir)),
    }
    for name in OPTIONAL_MANIFEST_COLUMNS:
        if name in columns:
            values[name] = row[name]
    return values


def _metadata(row: pd.Series, index: int) -> dict:
    values = {
        "recording_id": _recording_id(row),
        "recording_index": int(index),
        "dataset": str(row["dataset"]),
        "subject": str(row["subject"]),
        "session": str(row["session"]),
        "task": str(row["task"]),
        "condition": str(row["condition"]),
    }
    if "cohort" in row.index:
        values["cohort"] = str(row["cohort"])
    if "workload_rating" in row.index:
        rating = row["workload_rating"]
        values["workload_rating"] = None if pd.isna(rating) else int(rating)
    for name in ("trial", "start_sample"):
        if name in row.index:
            values[name] = int(row[name])
    if "trial_count" in row.index:
        values["trial_count"] = int(row["trial_count"])
    if "segment_duration" in row.index:
        values["segment_duration"] = float(row["segment_duration"])
    return values


def _csv_value(value):
    if isinstance(value, (list, tuple, set, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def _write_qc(qc_rows: dict[str, dict], path: Path) -> None:
    rows = [
        {key: _csv_value(value) for key, value in row.items()}
        for row in qc_rows.values()
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_manifest(
    manifest_rows: dict[str, dict],
    path: Path,
    columns: tuple[str, ...],
) -> None:
    pd.DataFrame(manifest_rows.values(), columns=columns).to_pickle(path)


def _append_failure(
    path: Path,
    metadata: dict,
    stage: str,
    exception: Exception,
) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **metadata,
        "stage": stage,
        "exception_type": type(exception).__name__,
        "message": str(exception),
        "traceback": traceback.format_exc(),
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def _load_previous_qc(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    dataframe = pd.read_csv(path)
    if "recording_id" not in dataframe:
        return {}
    return {
        str(row["recording_id"]): row.dropna().to_dict()
        for _, row in dataframe.iterrows()
    }


def prepare_recordings(
    recordings: pd.DataFrame,
    output_dir: str | Path,
    manifest_name: str,
    processor: Callable = signal_processing,
    raw_loader: Callable | None = None,
) -> dict[str, int]:
    """Clean recordings separately, keeping task and condition in each output row."""
    output_path = Path(output_dir).expanduser()
    epochs_dir = output_path / "epochs"
    manifest_path = output_path / manifest_name
    qc_path = output_path / "preprocessing_qc.csv"
    failures_path = output_path / "preprocessing_failures.jsonl"
    columns = _manifest_columns(recordings)
    output_path.mkdir(parents=True, exist_ok=True)
    epochs_dir.mkdir(parents=True, exist_ok=True)

    qc_rows = _load_previous_qc(qc_path)
    manifest_rows: dict[str, dict] = {}
    for _, row in recordings.iterrows():
        epoch_path = _epoch_path(row, output_path)
        if epoch_path.exists():
            manifest_rows[_recording_id(row)] = _manifest_row(
                row, epoch_path, output_path, columns
            )

    summary = {"processed": 0, "existing": 0, "skipped_quality": 0}
    total = len(recordings)
    for position, (index, row) in enumerate(recordings.iterrows(), start=1):
        metadata = _metadata(row, index)
        recording_id = metadata["recording_id"]
        epoch_path = _epoch_path(row, output_path)

        if epoch_path.exists():
            print(f"[{position}/{total}] Already exists: {epoch_path.name}")
            summary["existing"] += 1
            qc_rows[recording_id] = {
                **qc_rows.get(recording_id, {}),
                **metadata,
                "status": "existing_unvalidated",
                "stage": "resume",
                "epochs_path": str(epoch_path.relative_to(output_path)),
            }
            _write_qc(qc_rows, qc_path)
            _write_manifest(manifest_rows, manifest_path, columns)
            continue

        print(f"[{position}/{total}] Processing {epoch_path.name}")
        stage = "loading" if raw_loader is not None else "preprocessing"
        try:
            raw = raw_loader(row) if raw_loader is not None else row["eeg"]
            stage = "preprocessing"
            epochs, qc = processor(raw, return_qc=True)
            stage = "saving"
            epochs.save(epoch_path, overwrite=False)
        except RecordingQualityError as exc:
            summary["skipped_quality"] += 1
            qc_rows[recording_id] = {
                **metadata,
                "status": "skipped_quality",
                "stage": exc.stage,
                "message": str(exc),
                **exc.qc,
            }
            _append_failure(failures_path, metadata, exc.stage, exc)
            _write_qc(qc_rows, qc_path)
            _write_manifest(manifest_rows, manifest_path, columns)
            print(f"[{position}/{total}] Quality skip: {exc}")
            continue
        except Exception as exc:
            qc_rows[recording_id] = {
                **metadata,
                "status": "fatal_error",
                "stage": stage,
                "message": str(exc),
            }
            _append_failure(failures_path, metadata, stage, exc)
            _write_qc(qc_rows, qc_path)
            _write_manifest(manifest_rows, manifest_path, columns)
            raise

        summary["processed"] += 1
        manifest_rows[recording_id] = _manifest_row(
            row, epoch_path, output_path, columns
        )
        qc_rows[recording_id] = {
            **metadata,
            "status": "processed",
            "stage": "complete",
            "epochs_path": str(epoch_path.relative_to(output_path)),
            **qc,
        }
        _write_qc(qc_rows, qc_path)
        _write_manifest(manifest_rows, manifest_path, columns)

    summary["manifest_rows"] = len(manifest_rows)
    print(
        "Finished: "
        f"{summary['processed']} processed, {summary['existing']} existing, "
        f"{summary['skipped_quality']} quality-skipped; "
        f"{summary['manifest_rows']} manifest rows."
    )
    print(f"Manifest written to: {manifest_path}")
    print(f"QC audit written to: {qc_path}")
    return summary


__all__ = ["_epoch_path", "prepare_recordings", "safe_name"]
