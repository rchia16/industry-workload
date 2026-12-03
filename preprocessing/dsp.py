"""MNE cleaning operations used by the offline EEG preprocessing path.

MNE stores EEG in volts; thresholds expressed in microvolts are converted here.
Whole-recording cleaning is label-blind and is not a causal live pipeline.
"""

from __future__ import annotations

import warnings
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

import mne
from mne.preprocessing import ICA

def set_standard_montage(
    raw,
    montage: str = "standard_1020",
    on_missing: str = "warn",
):
    """Assign standard electrode coordinates to an MNE Raw object.

    A montage is required for spatial operations such as bad-channel
    interpolation and scalp topographies.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG recording.
    montage : str
        Name of an MNE built-in montage, e.g. ``"standard_1020"``.
    on_missing : {"raise", "warn", "ignore"}
        What to do when channel names in ``raw`` are not found in the montage.

    Returns
    -------
    mne.io.BaseRaw
        Copy of the recording with montage information assigned.
    """
    out = raw.copy()
    montage_obj = mne.channels.make_standard_montage(montage)
    out.set_montage(montage_obj, on_missing=on_missing)
    return out


def notch_filter_eeg(
    raw,
    freqs: Union[float, Sequence[float]] = 50.0,
    method: str = "fir",
    picks: str = "eeg",
):
    """Remove mains interference with an MNE notch filter.

    For Australian recordings, 50 Hz is the usual mains frequency. Include
    harmonics (e.g. 100 Hz) only when they fall inside the retained bandwidth.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG recording.
    freqs : float or sequence of float
        Frequencies to remove in Hz.
    method : str
        MNE notch-filter method, usually ``"fir"``.
    picks : str
        Channels to filter; ``"eeg"`` is the usual choice.

    Returns
    -------
    mne.io.BaseRaw
        Filtered copy.
    """
    out = raw.copy().load_data()
    freqs = np.atleast_1d(freqs).astype(float)
    out.notch_filter(freqs=freqs, picks=picks, method=method)
    return out


def bandpass_filter_eeg(
    raw,
    l_freq: Optional[float] = 1.0,
    h_freq: Optional[float] = 40.0,
    method: str = "fir",
    phase: str = "zero",
    picks: str = "eeg",
):
    """Band-pass EEG using MNE's zero-phase offline filtering by default.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG recording.
    l_freq : float or None
        High-pass edge in Hz. Set to ``None`` for no high-pass filtering.
    h_freq : float or None
        Low-pass edge in Hz. Set to ``None`` for no low-pass filtering.
    method : str
        MNE filtering method, usually ``"fir"``.
    phase : str
        ``"zero"`` is appropriate for most offline analyses. Use a causal
        filter separately for true online/real-time applications.
    picks : str
        Channel type to filter.

    Returns
    -------
    mne.io.BaseRaw
        Filtered copy.
    """
    out = raw.copy().load_data()
    out.filter(
        l_freq=l_freq,
        h_freq=h_freq,
        picks=picks,
        method=method,
        phase=phase,
    )
    return out


def rereference_eeg(
    raw,
    ref_channels: Union[str, Sequence[str]] = "average",
    projection: bool = False,
):
    """Rereference EEG channels.

    Average reference is common for multichannel EEG, but mastoid/reference
    channels can be supplied explicitly when required by the acquisition setup.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG recording.
    ref_channels : "average" or sequence of str
        Reference definition accepted by ``Raw.set_eeg_reference``.
    projection : bool
        If True, add average-reference projection instead of immediately
        applying the reference.

    Returns
    -------
    mne.io.BaseRaw
        Rereferenced copy.
    """
    out = raw.copy().load_data()
    out.set_eeg_reference(ref_channels=ref_channels, projection=projection)
    return out


def detect_flat_channels(
    raw,
    min_std_uv: float = 0.1,
    picks: str = "eeg",
) -> List[str]:
    """Identify nearly flat EEG channels using their temporal standard deviation.

    This is a simple screening utility, not a replacement for a comprehensive
    bad-channel algorithm such as PREP / PyPREP.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG recording.
    min_std_uv : float
        Channels with standard deviation below this threshold (microvolts) are
        flagged as flat.
    picks : str
        Channel type to inspect.

    Returns
    -------
    list of str
        Names of channels flagged as flat.
    """
    data = raw.get_data(picks=picks)
    ch_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]

    std_uv = np.std(data, axis=1) * 1e6
    return [name for name, std in zip(ch_names, std_uv) if std < min_std_uv]


def detect_noisy_channels_by_variance(
    raw,
    z_threshold: float = 5.0,
    picks: str = "eeg",
) -> List[str]:
    """Flag channels with unusually high log-variance.

    The function computes channel variances, log-transforms them, and uses a
    robust median/MAD z-score. It is useful as a quick QC screen but should not
    be considered a full automated bad-channel solution.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG recording.
    z_threshold : float
        Robust z-score above which a channel is marked noisy.
    picks : str
        Channel type to inspect.

    Returns
    -------
    list of str
        Names of channels flagged as high-variance/noisy.
    """
    data = raw.get_data(picks=picks)
    pick_idx = mne.pick_types(raw.info, eeg=True)
    ch_names = [raw.ch_names[i] for i in pick_idx]

    log_var = np.log(np.var(data, axis=1) + np.finfo(float).eps)
    median = np.median(log_var)
    mad = np.median(np.abs(log_var - median))

    # 1.4826 scales MAD to approximate standard deviation for Gaussian data.
    robust_sigma = 1.4826 * mad
    if robust_sigma == 0:
        return []

    robust_z = (log_var - median) / robust_sigma
    return [name for name, z in zip(ch_names, robust_z) if z > z_threshold]


def mark_bad_channels(raw, bad_channels: Sequence[str]):
    """Add channel names to ``raw.info['bads']`` without duplicating entries."""
    out = raw.copy()
    existing = set(out.info.get("bads", []))
    existing.update(bad_channels)
    out.info["bads"] = sorted(existing)
    return out


def interpolate_bad_channels(
    raw,
    reset_bads: bool = False,
    mode: str = "accurate",
):
    """Interpolate channels already listed in ``raw.info['bads']``.

    Electrode positions must be available, so assign a montage first.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Recording with bad channel names in ``raw.info['bads']``.
    reset_bads : bool
        Whether to remove the channel names from the bad-channel list after
        interpolation. Keeping them marked can be useful for audit/QC.
    mode : str
        Interpolation mode used by MNE.

    Returns
    -------
    mne.io.BaseRaw
        Interpolated copy.
    """
    out = raw.copy().load_data()
    out.interpolate_bads(reset_bads=reset_bads, mode=mode)
    return out


def annotate_amplitude_artifacts(
    raw,
    peak_uv: float = 250.0,
    min_duration: float = 0.02,
    picks: str = "eeg",
    description: str = "BAD_amplitude",
):
    """Annotate intervals where any EEG channel exceeds an amplitude threshold.

    This is a deliberately simple detector for extreme artefacts such as large
    movements, electrode pops, or saturation. It is useful before ICA so such
    transients do not dominate the decomposition.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG recording.
    peak_uv : float
        Absolute amplitude threshold in microvolts.
    min_duration : float
        Minimum contiguous duration, in seconds, to annotate.
    picks : str
        Channel type to inspect.
    description : str
        Annotation label.

    Returns
    -------
    mne.io.BaseRaw
        Copy with annotations added.
    """
    out = raw.copy()
    data = out.get_data(picks=picks)
    sfreq = float(out.info["sfreq"])

    threshold_v = peak_uv * 1e-6
    bad_mask = np.any(np.abs(data) >= threshold_v, axis=0)

    onsets, durations = _boolean_mask_to_segments(bad_mask, sfreq)
    keep = durations >= min_duration

    if np.any(keep):
        new_annotations = mne.Annotations(
            onset=onsets[keep],
            duration=durations[keep],
            description=[description] * int(np.sum(keep)),
        )
        out.set_annotations(out.annotations + new_annotations)

    return out


def _boolean_mask_to_segments(mask: np.ndarray, sfreq: float) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a boolean sample mask into segment onset and duration arrays."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not np.any(mask):
        return np.array([], dtype=float), np.array([], dtype=float)

    padded = np.concatenate([[False], mask, [False]])
    edges = np.diff(padded.astype(int))
    starts = np.where(edges == 1)[0]
    stops = np.where(edges == -1)[0]

    onsets = starts / sfreq
    durations = (stops - starts) / sfreq
    return onsets.astype(float), durations.astype(float)


def fit_ica(
    raw,
    n_components: Union[int, float, None] = 0.99,
    method: str = "fastica",
    random_state: int = 42,
    max_iter: Union[int, str] = "auto",
    reject_by_annotation: bool = True,
    decim: Optional[int] = None,
):
    """Fit ICA to continuous EEG.

    It is usually preferable to fit ICA after basic filtering and after gross
    artefactual intervals have been annotated. Bad annotations can then be
    excluded from the decomposition via ``reject_by_annotation=True``.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preprocessed continuous EEG.
    n_components : int, float or None
        Number of ICA components or fraction of explained variance.
    method : str
        ICA algorithm supported by MNE, e.g. ``"fastica"`` or ``"picard"``.
        Picard requires the optional ``python-picard`` package.
    random_state : int
        Reproducibility seed.
    max_iter : int or "auto"
        Maximum ICA iterations.
    reject_by_annotation : bool
        Exclude intervals marked BAD while fitting.
    decim : int or None
        Optional temporal decimation during ICA fitting to speed computation.

    Returns
    -------
    mne.preprocessing.ICA
        Fitted ICA object.
    """
    ica = ICA(
        n_components=n_components,
        method=method,
        random_state=random_state,
        max_iter=max_iter,
    )
    ica.fit(
        raw,
        picks="eeg",
        reject_by_annotation=reject_by_annotation,
        decim=decim,
    )
    return ica


def detect_ica_eog_components(
    ica,
    raw,
    ch_name: Optional[Union[str, Sequence[str]]] = None,
    threshold: Union[str, float] = "auto",
) -> Tuple[List[int], np.ndarray]:
    """Identify ICA components correlated with EOG activity.

    An EOG channel should be supplied when available. MNE may also accept EEG
    channels near the eyes depending on the dataset and analysis design.
    """
    try:
        inds, scores = ica.find_bads_eog(
            raw,
            ch_name=ch_name,
            threshold=threshold,
        )
    except (ValueError, RuntimeError) as exc:
        if not _is_unusable_auxiliary_signal_error(exc):
            raise
        warnings.warn(
            f"EOG component detection was skipped because the EOG signal was "
            f"unusable: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return [], np.array([], dtype=float)
    return _validated_artifact_scores("EOG", inds, scores)


def _is_unusable_auxiliary_signal_error(exc: Exception) -> bool:
    """Recognize MNE/scipy failures caused by an unusable ECG/EOG signal."""
    message = str(exc).casefold()
    data_quality_phrases = (
        "all epochs were dropped",
        "array must not contain infs or nans",
        "constant input",
        "input contains nan",
        "at least one array to concatenate",
        "no ecg events",
        "no eog events",
        "not enough",
        "zero-size array",
    )
    return any(phrase in message for phrase in data_quality_phrases)


def _validated_artifact_scores(
    signal_name: str,
    indices: Iterable[int],
    scores,
) -> Tuple[List[int], np.ndarray]:
    """Return artifact results, or an audited empty result for invalid scores."""
    score_array = np.asarray(scores)
    if score_array.size == 0 or not np.isfinite(score_array).any():
        warnings.warn(
            f"{signal_name} component detection returned no finite scores; "
            "continuing without excluding components for this signal.",
            RuntimeWarning,
            stacklevel=2,
        )
        return [], score_array
    return [int(index) for index in indices], score_array


def detect_ica_ecg_components(
    ica,
    raw,
    ch_name: Optional[str] = None,
    threshold: Union[str, float] = "auto",
    method: str = "ctps",
    reject_by_annotation: Optional[bool] = None,
) -> Tuple[List[int], np.ndarray]:
    """Identify ICA components associated with ECG/cardiac artefact.

    CTPS normally provides robust heartbeat-locked detection. Some recordings
    have no ECG events or too few usable events, however. MNE can then fail
    while constructing its internal epochs or while concatenating epochs that
    were all dropped. In those specific cases, retry continuous ECG
    correlation. This does not alter annotations or the rejection rules used
    by ICA fitting and final epoch creation.
    """
    annotation_option = (
        {} if reject_by_annotation is None
        else {"reject_by_annotation": reject_by_annotation}
    )
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All epochs were dropped!",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=r"epochs\._get_data\(\) can't run because this "
                r"Epochs-object is empty.*",
                category=RuntimeWarning,
            )
            inds, scores = ica.find_bads_ecg(
                raw,
                ch_name=ch_name,
                threshold=threshold,
                method=method,
                **annotation_option,
            )
    except (TypeError, ValueError, RuntimeError) as exc:
        no_ctps_events = (
            isinstance(exc, TypeError)
            and "events should be a NumPy array of integers" in str(exc)
        )
        all_ctps_epochs_dropped = (
            isinstance(exc, ValueError)
            and "at least one array to concatenate" in str(exc)
        )
        unusable_ctps_signal = isinstance(exc, RuntimeError) and (
            _is_unusable_auxiliary_signal_error(exc)
        )
        if method != "ctps" or not (
            no_ctps_events or all_ctps_epochs_dropped or unusable_ctps_signal
        ):
            raise
        warnings.warn(
            "CTPS ECG detection produced no usable heartbeat epochs; falling "
            "back to continuous ECG correlation.",
            RuntimeWarning,
            stacklevel=2,
        )
        try:
            inds, scores = ica.find_bads_ecg(
                raw,
                ch_name=ch_name,
                threshold=threshold,
                method="correlation",
                **annotation_option,
            )
        except (ValueError, RuntimeError) as fallback_exc:
            if not _is_unusable_auxiliary_signal_error(fallback_exc):
                raise
            warnings.warn(
                "ECG component detection was skipped because the correlation "
                f"fallback could not use the ECG signal: {fallback_exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return [], np.array([], dtype=float)
    return _validated_artifact_scores("ECG", inds, scores)


def apply_ica(
    raw,
    ica,
    exclude: Optional[Iterable[int]] = None,
):
    """Remove selected ICA components from a copy of the continuous recording."""
    out = raw.copy().load_data()

    if exclude is not None:
        ica.exclude = sorted(set(int(i) for i in exclude))

    ica.apply(out)
    return out


def resample_eeg(raw, target_sfreq: float, npad: Union[str, int] = "auto"):
    """Resample continuous EEG using MNE's anti-aliased resampling routine."""
    out = raw.copy().load_data()
    out.resample(sfreq=target_sfreq, npad=npad)
    return out


def make_fixed_length_epochs(
    raw,
    duration: float = 4.0,
    overlap: float = 2.0,
    reject_by_annotation: bool = True,
    preload: bool = True,
    baseline=None,
):
    """Create fixed-length sliding EEG epochs from continuous data.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous EEG recording.
    duration : float
        Epoch/window length in seconds.
    overlap : float
        Overlap between adjacent windows in seconds. For 4-s windows with a
        2-s stride, use ``duration=4`` and ``overlap=2``.
    reject_by_annotation : bool
        Drop epochs overlapping annotations whose description starts with BAD.
    preload : bool
        Load epoch data into memory.
    baseline : tuple or None
        Baseline correction interval. For continuous workload classification,
        ``None`` is usually appropriate.

    Returns
    -------
    mne.Epochs
        Fixed-length epochs.
    """
    if overlap < 0 or overlap >= duration:
        raise ValueError("overlap must satisfy 0 <= overlap < duration")

    epochs = mne.make_fixed_length_epochs(
        raw,
        duration=duration,
        overlap=overlap,
        preload=preload,
        reject_by_annotation=reject_by_annotation,
    )

    # MNE's helper does not expose baseline in all versions; apply if requested.
    if baseline is not None:
        epochs.apply_baseline(baseline)

    return epochs


def autoreject_epochs(
    epochs,
    random_state: int = 42,
    n_jobs: int = 1,
    verbose: bool = False,
    cv: int = 10,
    n_interpolate: Optional[Sequence[int]] = None,
):
    """Clean epoched EEG with the optional AutoReject package.

    AutoReject learns channel/epoch rejection and interpolation thresholds from
    the data. In machine-learning experiments, fit adaptive preprocessing only
    on the appropriate training data to avoid information leakage.

    ``cv`` is automatically reduced when annotation rejection leaves fewer
    epochs than requested folds. With only one surviving epoch, cross-validation
    is impossible, so the epoch is retained unchanged with a warning.
    ``n_interpolate`` can limit how many channels AutoReject repairs per epoch;
    the default retains AutoReject's own choices.

    Returns
    -------
    cleaned_epochs : mne.Epochs
        Cleaned epoch object.
    autoreject_model : autoreject.AutoReject or None
        Fitted AutoReject object for inspection/reuse, or ``None`` when only
        one epoch survived and cleaning had to be skipped.
    """
    n_epochs = len(epochs)
    if n_epochs == 0:
        raise ValueError("AutoReject cannot clean an empty Epochs object")
    if cv < 2:
        raise ValueError("cv must be at least 2")
    if n_epochs == 1:
        warnings.warn(
            "Only one epoch survived annotation rejection; retaining it "
            "without AutoReject because cross-validation is impossible.",
            RuntimeWarning,
            stacklevel=2,
        )
        return epochs.copy(), None

    try:
        from autoreject import AutoReject
    except ImportError as exc:
        raise ImportError(
            "AutoReject is required for autoreject_epochs(). Install it with "
            "`pip install autoreject`."
        ) from exc

    options = {} if n_interpolate is None else {"n_interpolate": list(n_interpolate)}
    ar = AutoReject(
        cv=min(cv, n_epochs),
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
        **options,
    )
    cleaned_epochs = ar.fit_transform(epochs)
    return cleaned_epochs, ar


