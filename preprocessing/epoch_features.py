from __future__ import annotations
from pathlib import Path
from typing import Sequence
from collections import OrderedDict
import hashlib
import json
import numpy as np
import mne
from scipy.integrate import trapezoid

STEW_EEG_CHANNELS = (
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
)
EEG_BANDS = OrderedDict(
    delta=(1.0, 4.0),
    theta=(4.0, 8.0),
    alpha=(8.0, 13.0),
    beta=(13.0, 30.0),
    gamma=(30.0, 40.0),
)
def _cache_key(epoch_path: Path) -> str:
    digest = hashlib.sha1(str(epoch_path.resolve()).encode("utf-8")).hexdigest()[:12]
    return f"{epoch_path.stem}-{digest}"


def _cache_paths(epoch_path: Path, cache_dir: Path) -> tuple[Path, Path, Path, Path]:
    key = _cache_key(epoch_path)
    return (
        cache_dir / f"{key}-raw.npy",
        cache_dir / f"{key}-power.npy",
        cache_dir / f"{key}-starts.npy",
        cache_dir / f"{key}.json",
    )


def _cache_is_current(
    epoch_path: Path,
    metadata_path: Path,
    channels: Sequence[str],
) -> bool:
    if not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    stat = epoch_path.stat()
    return (
        metadata.get("source_size") == stat.st_size
        and metadata.get("source_mtime_ns") == stat.st_mtime_ns
        and metadata.get("channels") == list(channels)
        and metadata.get("bands") == {key: list(value) for key, value in EEG_BANDS.items()}
    )


def _extract_recording_cache(
    epoch_path: Path,
    cache_dir: Path,
    channels: Sequence[str],
) -> None:
    raw_path, power_path, starts_path, metadata_path = _cache_paths(
        epoch_path, cache_dir
    )
    arrays_exist = all(path.is_file() for path in (raw_path, power_path, starts_path))
    if arrays_exist and _cache_is_current(epoch_path, metadata_path, channels):
        return

    epochs = mne.read_epochs(epoch_path, preload=True, verbose="ERROR")
    missing = [name for name in channels if name not in epochs.ch_names]
    if missing:
        raise ValueError(
            f"{epoch_path} is missing common EEG channels: {', '.join(missing)}"
        )
    sfreq = float(epochs.info["sfreq"])
    if not np.isclose(sfreq, 250.0):
        raise ValueError(f"Expected 250 Hz epochs, got {sfreq:g} Hz in {epoch_path}")
    if not np.isclose(epochs.tmax - epochs.tmin + 1.0 / sfreq, 4.0):
        raise ValueError(f"Expected four-second epochs in {epoch_path}")

    raw_uv = (
        epochs.get_data(picks=list(channels), copy=True) * 1e6
    ).astype(np.float32)
    if not np.isfinite(raw_uv).all():
        raise ValueError(f"Non-finite EEG samples in {epoch_path}")

    window = np.hanning(raw_uv.shape[-1]).astype(np.float32)
    scale = sfreq * np.sum(window.astype(np.float64) ** 2)
    transformed = np.fft.rfft(raw_uv * window, axis=-1)
    psd = (np.abs(transformed) ** 2 / scale).astype(np.float64)
    if raw_uv.shape[-1] % 2 == 0:
        psd[..., 1:-1] *= 2.0
    else:
        psd[..., 1:] *= 2.0
    frequencies = np.fft.rfftfreq(raw_uv.shape[-1], d=1.0 / sfreq)
    powers = []
    for index, (_, (low, high)) in enumerate(EEG_BANDS.items()):
        mask = (frequencies >= low) & (
            (frequencies <= high) if index == len(EEG_BANDS) - 1 else (frequencies < high)
        )
        band_power = trapezoid(psd[..., mask], frequencies[mask], axis=-1)
        powers.append(10.0 * np.log10(np.maximum(band_power, np.finfo(float).tiny)))
    power_db = np.stack(powers, axis=1).astype(np.float32)
    starts = (epochs.events[:, 0] / sfreq).astype(np.float32)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(raw_path, raw_uv)
    np.save(power_path, power_db)
    np.save(starts_path, starts)
    stat = epoch_path.stat()
    metadata_path.write_text(
        json.dumps(
            {
                "source": str(epoch_path),
                "source_size": stat.st_size,
                "source_mtime_ns": stat.st_mtime_ns,
                "channels": list(channels),
                "bands": {key: list(value) for key, value in EEG_BANDS.items()},
                "shape": list(raw_uv.shape),
                "sfreq": sfreq,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


