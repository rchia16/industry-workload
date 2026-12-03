"""Original label-blind EEG cleaning, with numerical behaviour preserved."""
from __future__ import annotations
from typing import Any
import numpy as np
import mne
import warnings
from preprocessing.dsp import (
    annotate_amplitude_artifacts,
    apply_ica,
    autoreject_epochs,
    bandpass_filter_eeg,
    detect_flat_channels,
    detect_ica_ecg_components,
    detect_ica_eog_components,
    detect_noisy_channels_by_variance,
    fit_ica,
    interpolate_bad_channels,
    make_fixed_length_epochs,
    mark_bad_channels,
    notch_filter_eeg,
    rereference_eeg,
    resample_eeg,
    set_standard_montage,
)


class RecordingQualityError(RuntimeError):
    """Expected per-recording quality failure with stage and QC context."""

    def __init__(self, stage: str, message: str, qc: dict[str, Any] | None = None):
        self.stage = stage
        self.qc = {} if qc is None else qc
        super().__init__(f"{stage}: {message}")


def _quality_failure(stage: str, message: str, qc: dict[str, Any]):
    qc["failure_stage"] = stage
    raise RecordingQualityError(stage, message, qc)


def _record_captured_warnings(qc: dict[str, Any], caught) -> None:
    messages = [str(item.message) for item in caught]
    qc["warnings"] = messages
    qc["ecg_detection_unavailable"] = any(
        message.startswith("ECG component detection was skipped")
        or message.startswith("ECG component detection returned no finite scores")
        for message in messages
    )
    qc["eog_detection_unavailable"] = any(
        message.startswith("EOG component detection was skipped")
        or message.startswith("EOG component detection returned no finite scores")
        for message in messages
    )


def _has_usable_eeg_positions(raw, eeg_picks) -> bool:
    """Return whether every EEG channel has finite, spatially varied positions."""
    montage = raw.get_montage()
    if montage is None:
        return False

    channel_positions = montage.get_positions()["ch_pos"]
    positions = []
    for index in eeg_picks:
        position = channel_positions.get(raw.ch_names[index])
        if position is None:
            return False
        positions.append(position)

    position_array = np.asarray(positions, dtype=float)
    if position_array.shape != (len(eeg_picks), 3):
        return False
    if not np.isfinite(position_array).all():
        return False
    if np.linalg.norm(np.ptp(position_array, axis=0)) <= 1e-6:
        return False
    if len(position_array) >= 3:
        centered = position_array - position_array.mean(axis=0)
        if np.linalg.matrix_rank(centered) < 2:
            return False
    return True


def _is_interpolation_geometry_error(exc: Exception) -> bool:
    message = str(exc).casefold()
    return any(
        phrase in message
        for phrase in (
            "array must not contain infs or nans",
            "svd did not converge",
        )
    )


def _clean_eeg_recording(
    raw, qc: dict[str, Any], sparse_eeg: bool = False,
    ecg_reject_by_annotation: bool = True,
    reject_amplitude_epochs: bool = True,
    ica_decim: int | None = None,
):
    """Implementation for :func:`signal_processing` with mutable QC state."""
    if not isinstance(raw, mne.io.BaseRaw):
        raise TypeError(f"Expected an MNE Raw object, got {type(raw).__name__}")

    eeg_picks = mne.pick_types(raw.info, eeg=True)
    if len(eeg_picks) == 0:
        _quality_failure("input", "recording contains no EEG channels", qc)

    sfreq = float(raw.info["sfreq"])
    if not np.isfinite(sfreq) or sfreq <= 0:
        _quality_failure("input", f"invalid sampling frequency: {sfreq}", qc)
    duration = float(raw.n_times / sfreq)
    qc.update(
        {
            "input_duration_sec": duration,
            "input_sfreq": sfreq,
            "n_input_channels": len(raw.ch_names),
            "n_eeg_channels": len(eeg_picks),
            "n_ecg_channels": len(mne.pick_types(raw.info, ecg=True)),
            "n_eog_channels": len(mne.pick_types(raw.info, eog=True)),
        }
    )
    if duration < 4.0:
        _quality_failure(
            "input",
            f"recording is shorter than one four-second epoch ({duration:.3f} s)",
            qc,
        )
    if not np.isfinite(raw.get_data(picks=eeg_picks)).all():
        _quality_failure("input", "EEG data contain NaN or infinite values", qc)

    qc["source_montage_usable"] = _has_usable_eeg_positions(raw, eeg_picks)
    qc["used_standard_montage"] = not qc["source_montage_usable"]
    qc["montage_fallback_reason"] = None
    if qc["used_standard_montage"]:
        qc["montage_fallback_reason"] = "missing_or_unusable_source_positions"
        warnings.warn(
            "Source EEG coordinates are missing or unusable; using the "
            "standard_1020 montage for spatial preprocessing.",
            RuntimeWarning,
            stacklevel=2,
        )
        raw = set_standard_montage(raw)
    else:
        raw = raw.copy()
    if not _has_usable_eeg_positions(raw, eeg_picks):
        _quality_failure(
            "montage",
            "EEG positions remain unusable after standard-montage fallback",
            qc,
        )

    raw = notch_filter_eeg(raw, freqs=50)
    raw = bandpass_filter_eeg(raw, l_freq=1, h_freq=40)

    flat = detect_flat_channels(raw)
    noisy = detect_noisy_channels_by_variance(raw)
    detected_bads = sorted(set(raw.info["bads"] + flat + noisy))
    eeg_names = {raw.ch_names[index] for index in eeg_picks}
    eeg_bads = sorted(eeg_names.intersection(detected_bads))
    qc["flat_channels"] = flat
    qc["noisy_channels"] = noisy
    qc["bad_channels"] = detected_bads
    if len(eeg_bads) >= len(eeg_picks):
        _quality_failure("bad_channels", "all EEG channels were marked bad", qc)
    if sparse_eeg and len(eeg_bads) > 1:
        _quality_failure(
            "bad_channels",
            "more than one of four EEG channels was marked bad",
            qc,
        )

    raw = mark_bad_channels(raw, detected_bads)
    if raw.info["bads"]:
        try:
            raw = interpolate_bad_channels(raw)
        except (ValueError, np.linalg.LinAlgError) as exc:
            if not _is_interpolation_geometry_error(exc):
                raise
            if qc["used_standard_montage"]:
                _quality_failure(
                    "interpolation",
                    f"standard-montage interpolation failed: {exc}",
                    qc,
                )
            warnings.warn(
                "Measured EEG coordinates could not support spline "
                "interpolation; retrying with the standard_1020 montage.",
                RuntimeWarning,
                stacklevel=2,
            )
            qc["used_standard_montage"] = True
            qc["montage_fallback_reason"] = "measured_interpolation_failed"
            raw = set_standard_montage(raw)
            if not _has_usable_eeg_positions(raw, eeg_picks):
                _quality_failure(
                    "montage",
                    "EEG positions are unusable for interpolation",
                    qc,
                )
            try:
                raw = interpolate_bad_channels(raw)
            except (ValueError, np.linalg.LinAlgError) as retry_exc:
                if _is_interpolation_geometry_error(retry_exc):
                    _quality_failure(
                        "interpolation",
                        f"standard-montage interpolation failed: {retry_exc}",
                        qc,
                    )
                raise

    raw = rereference_eeg(raw, ref_channels="average")
    raw = annotate_amplitude_artifacts(raw)

    if not np.isfinite(raw.get_data(picks="eeg")).all():
        _quality_failure(
            "cleaning",
            "EEG data became non-finite during filtering or interpolation",
            qc,
        )

    bad_annotation_duration = sum(
        float(duration)
        for duration, description in zip(
            raw.annotations.duration,
            raw.annotations.description,
        )
        if str(description).lower().startswith("bad")
    )
    qc["n_annotations"] = len(raw.annotations)
    qc["bad_annotation_duration_sec"] = bad_annotation_duration
    clean_samples = raw.get_data(
        picks="eeg",
        reject_by_annotation="omit",
    ).shape[1]
    qc["clean_samples_for_ica"] = clean_samples
    minimum_clean_samples = max(len(eeg_picks) * 2, int(round(sfreq * 4.0)))
    if clean_samples < minimum_clean_samples:
        _quality_failure(
            "ica_fit",
            f"only {clean_samples} clean samples remain for ICA; "
            f"at least {minimum_clean_samples} are required",
            qc,
        )

    ica = fit_ica(raw) if ica_decim is None else fit_ica(raw, decim=ica_decim)
    qc["ica_decim"] = ica_decim
    qc["ica_components"] = int(ica.n_components_)
    artifact_components: set[int] = set()

    eog_picks = mne.pick_types(raw.info, eog=True)
    if len(eog_picks):
        eog_channels = [raw.ch_names[index] for index in eog_picks]
        eog_components, _ = detect_ica_eog_components(
            ica,
            raw,
            ch_name=eog_channels,
        )
        artifact_components.update(eog_components)
        qc["eog_components"] = sorted(set(int(value) for value in eog_components))
    else:
        qc["eog_components"] = []

    ecg_picks = mne.pick_types(raw.info, ecg=True)
    ecg_detected: set[int] = set()
    qc["ecg_detection_reject_by_annotation"] = ecg_reject_by_annotation
    if len(ecg_picks):
        for index in ecg_picks:
            annotation_option = (
                {} if ecg_reject_by_annotation
                else {"reject_by_annotation": False}
            )
            ecg_components, _ = detect_ica_ecg_components(
                ica,
                raw,
                ch_name=raw.ch_names[index],
                **annotation_option,
            )
            artifact_components.update(ecg_components)
            ecg_detected.update(int(value) for value in ecg_components)
    qc["ecg_components"] = sorted(ecg_detected)
    qc["ica_excluded_components"] = sorted(artifact_components)

    raw = apply_ica(raw, ica, exclude=sorted(artifact_components))
    raw = resample_eeg(raw, target_sfreq=250)
    qc["amplitude_annotations_for_ica"] = int(
        np.sum(raw.annotations.description == "BAD_amplitude")
    )
    qc["reject_amplitude_epochs"] = reject_amplitude_epochs
    if not reject_amplitude_epochs:
        raw = raw.copy()
        raw.set_annotations(
            raw.annotations[raw.annotations.description != "BAD_amplitude"]
        )

    return raw


def clean_eeg_recording(raw, ica_decim: int | None = None, sparse_eeg: bool = False):
    """Return label-blind cleaned continuous EEG and its quality audit.

    The ds003838 feature workflow supplies its own event-aligned windows.
    Existing callers of signal_processing retain their original epoching.
    """
    qc: dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cleaned = _clean_eeg_recording(raw, qc, ica_decim=ica_decim, sparse_eeg=sparse_eeg)
    qc["warnings"] = [str(item.message) for item in caught]
    return cleaned, qc


def _run_signal_processing(
    raw, qc: dict[str, Any], sparse_eeg: bool = False,
    ecg_reject_by_annotation: bool = True,
    reject_amplitude_epochs: bool = True,
):
    raw = _clean_eeg_recording(
        raw, qc, sparse_eeg=sparse_eeg,
        ecg_reject_by_annotation=ecg_reject_by_annotation,
        reject_amplitude_epochs=reject_amplitude_epochs,
    )
    epochs = make_fixed_length_epochs(raw, duration=4.0, overlap=2.0)
    qc["epochs_before_autoreject"] = len(epochs)
    if len(epochs) == 0:
        _quality_failure(
            "epoching",
            "all fixed-length epochs overlap BAD annotations",
            qc,
        )

    if sparse_eeg:
        epochs_clean, autoreject_model = autoreject_epochs(
            epochs, n_interpolate=[1]
        )
    else:
        epochs_clean, autoreject_model = autoreject_epochs(epochs)
    qc["autoreject_applied"] = autoreject_model is not None
    qc["autoreject_cv"] = (
        min(10, len(epochs)) if autoreject_model is not None else None
    )
    qc["epochs_after_autoreject"] = len(epochs_clean)
    if len(epochs_clean) == 0:
        _quality_failure(
            "autoreject",
            "AutoReject removed every surviving epoch",
            qc,
        )
    return epochs_clean


def signal_processing(
    raw, return_qc: bool = False, sparse_eeg: bool = False,
    ecg_reject_by_annotation: bool = True,
    reject_amplitude_epochs: bool = True,
):
    """Clean and epoch one recording without combining tasks or conditions.

    Existing digitized electrode locations are retained. A standard montage is
    only supplied for datasets that have no montage of their own. All
    filtering, channel screening, interpolation, and referencing operate on
    EEG picks, leaving ECG/EOG channels untouched.

    Set ``return_qc=True`` to also return an audit dictionary. Warnings are
    captured into that dictionary in audit mode; the default behavior remains
    returning only the cleaned Epochs object and emitting warnings normally.
    For four-channel EEG, ``sparse_eeg=True`` limits interpolation to one
    channel, including AutoReject's per-epoch interpolation.
    ``ecg_reject_by_annotation=False`` lets ECG detection use annotated
    filtering context around short trials; ICA fitting and final epochs still
    reject those annotations.
    ``reject_amplitude_epochs=False`` keeps amplitude annotations for ICA
    fitting, then lets AutoReject judge the final epochs instead.
    """
    qc: dict[str, Any] = {}
    if not return_qc:
        return _run_signal_processing(
            raw, qc, sparse_eeg=sparse_eeg,
            ecg_reject_by_annotation=ecg_reject_by_annotation,
            reject_amplitude_epochs=reject_amplitude_epochs,
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            epochs = _run_signal_processing(
                raw, qc, sparse_eeg=sparse_eeg,
                ecg_reject_by_annotation=ecg_reject_by_annotation,
                reject_amplitude_epochs=reject_amplitude_epochs,
            )
        except RecordingQualityError as exc:
            _record_captured_warnings(exc.qc, caught)
            raise

    _record_captured_warnings(qc, caught)
    return epochs, qc


