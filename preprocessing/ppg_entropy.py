"""CogWear-inspired entropy features on quality-gated wrist PPG waveforms."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks, resample_poly
from scipy.spatial import cKDTree
from scipy.special import digamma, entr

ENTROPY = (
    "ppg_kl_entropy",
    "ppg_multiscale_entropy",
    "ppg_approximate_entropy",
    "ppg_attention_entropy",
    "ppg_entropy_rate",
    "ppg_sample_entropy",
)
ENTROPY_VERSION = "waveform-entropy-v1"


def _sample_entropy(x, radius):
    short = cKDTree(sliding_window_view(x, 2)[:-1])
    long = cKDTree(sliding_window_view(x, 3))
    n = long.n
    a = long.count_neighbors(long, radius, p=np.inf) - n
    b = short.count_neighbors(short, radius, p=np.inf) - n
    return np.log(b / a) if a > 0 else np.nan


def _approximate_entropy(x, radius):
    terms = []
    for m in (2, 3):
        embedded = sliding_window_view(x, m)
        tree = cKDTree(embedded)
        counts = tree.query_ball_point(embedded, radius, p=np.inf, return_length=True)
        terms.append(np.log(counts / len(embedded)).mean())
    return terms[0] - terms[1]


def _discrete_entropy(symbols):
    _, counts = np.unique(symbols, axis=0, return_counts=True)
    return entr(counts / counts.sum()).sum() if len(counts) else np.nan


def _attention_entropy(x):
    peaks, troughs = find_peaks(x)[0], find_peaks(-x)[0]
    extrema = np.sort(np.r_[peaks, troughs])
    is_peak = np.isin(extrema, peaks)
    intervals = np.diff(extrema)
    groups = [
        np.diff(peaks),
        np.diff(troughs),
        intervals[is_peak[:-1] & ~is_peak[1:]],
        intervals[~is_peak[:-1] & is_peak[1:]],
    ]
    return (
        np.mean([_discrete_entropy(group) for group in groups if len(group) >= 2])
        if len(extrema) >= 5
        else np.nan
    )


def waveform_entropy(filtered):
    """Summarize a 64 Hz filtered window at 16 Hz using fixed estimator settings."""
    values = np.asarray(filtered, dtype=float)
    if len(values) < 640 or not np.isfinite(values).all() or np.ptp(values) <= 1e-8:
        return {}
    x = resample_poly(values, 1, 4)
    sd = x.std()
    if len(x) < 160 or not np.isfinite(sd) or sd <= 1e-8:
        return {}
    x = (x - x.mean()) / sd
    radius = 0.2
    embedded = sliding_window_view(x, 2)
    distance = cKDTree(embedded).query(embedded, k=2)[0][:, 1]
    # A fixed numerical floor keeps repeated digitized samples finite.
    kl = digamma(len(embedded)) - digamma(1) + np.log(np.pi) + 2 * np.log(np.maximum(distance, 1e-8)).mean()
    sample = _sample_entropy(x, radius)
    scales = [sample]
    for scale in (2, 3):
        coarse = x[: len(x) // scale * scale].reshape(-1, scale).mean(axis=1)
        scales.append(_sample_entropy(coarse, radius))
    bins = np.digitize(x, np.quantile(x, [0.25, 0.5, 0.75]))
    rate = _discrete_entropy(sliding_window_view(bins, 3)) - _discrete_entropy(
        sliding_window_view(bins, 2)[:-1]
    )
    values = (kl, np.mean(scales), _approximate_entropy(x, radius), _attention_entropy(x), rate, sample)
    return dict(zip(ENTROPY, values))
