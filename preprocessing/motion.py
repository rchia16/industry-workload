"""Optional head-motion features, preserved from the HAL experiment."""
from fractions import Fraction
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

IMU_FS = 50
IMU_SOS = butter(2, 5, fs=IMU_FS, output="sos")
IMU_FEATURES = (
    "gyro_speed_rms_rad_s", "gyro_speed_sd_rad_s", "gyro_speed_p95_rad_s",
    "gyro_angular_path_rad", "acc_centered_rms_m_s2", "acc_norm_sd_m_s2",
    "acc_jerk_rms_m_s3", "gyro_derivative_rms_rad_s2",
    "acc_low_frequency_fraction", "acc_centroid_hz", "acc_spectral_entropy",
    "gyro_low_frequency_fraction", "gyro_centroid_hz", "gyro_spectral_entropy",
)
IMU_EPS = np.array([1e-4]*4 + [1e-3]*4)
def bounded_samples(stream, start, duration):
    """Interpolate only samples inside this window; reject gaps and resets."""
    fs, times, values = stream["fs"], stream["times"], stream["values"]
    if fs <= 10:
        raise ValueError("A HAL signal sampling rate must exceed 10 Hz")
    end = start + duration
    select = (times >= start) & (times < end)
    t, v = times[select], values[select]
    if (len(t) < round(duration*fs*.95) or not np.isfinite(v).all()
            or not np.isfinite(t).all() or len(t) < 2
            or t[0]-start > 2/fs or end-t[-1] > 2/fs
            or np.any(np.diff(t) <= 0)
            or np.any(np.diff(t) > stream.get("max_gap_seconds", 3/fs))):
        raise ValueError("Incomplete window, timestamp reset, missing samples or signal gap")
    query = start + np.arange(round(duration*fs))/fs
    return np.column_stack([np.interp(query, t, v[:, j]) for j in range(v.shape[1])])


def motion_filter(values, source_fs):
    """Bounded 50-Hz resampling and 5-Hz low-pass, with sensor DC preserved."""
    output = []
    ratio = Fraction(IMU_FS / source_fs).limit_denominator(10000)
    for x in np.asarray(values, float).T:
        center = np.mean(x)
        y = resample_poly(x-center, ratio.numerator, ratio.denominator)
        output.append(sosfiltfilt(IMU_SOS, y, padlen=15) + center)
    return np.column_stack(output)


def spectrum_features(values):
    """Sum three axis powers; fixed .1–3 Hz band is an engineering adaptation."""
    values = values-values.mean(axis=0)
    n = len(values)
    taper = .5-.5*np.cos(2*np.pi*np.arange(n)/n)  # periodic Hann
    power = np.sum(abs(np.fft.rfft(values*taper[:, None], axis=0))**2, axis=1)
    frequency = np.fft.rfftfreq(n, 1/IMU_FS)
    keep = (frequency >= .1) & (frequency <= 3)
    frequency, power = frequency[keep], power[keep]
    total = power.sum()
    if total <= 1e-20:
        return np.zeros(3)
    probability = power/total
    positive = probability > 0
    return np.array([
        probability[frequency <= .5].sum(),
        (probability*frequency).sum(),
        -np.sum(probability[positive]*np.log(probability[positive]))/np.log(len(power)),
    ])


def imu_features(accel, accel_fs, gyro, gyro_fs, gyro_bias):
    a = motion_filter(accel, accel_fs)
    g = motion_filter(np.asarray(gyro)-gyro_bias, gyro_fs)
    centered = a-a.mean(axis=0)
    speed = np.linalg.norm(g, axis=1)
    ordered = np.sort(speed)
    # MATLAB-compatible linear interpolation between zero-based order statistics.
    index = .95*(len(speed)-1)
    lower = int(np.floor(index))
    p95 = ordered[lower] + (index-lower)*(ordered[min(lower+1, len(speed)-1)]-ordered[lower])
    return np.r_[
        np.sqrt(np.mean(speed**2)), np.std(speed), p95,
        np.trapezoid(speed, dx=1/IMU_FS),
        np.sqrt(np.mean(np.sum(centered**2, axis=1))),
        np.std(np.linalg.norm(a, axis=1)),
        np.sqrt(np.mean(np.sum((np.diff(a, axis=0)*IMU_FS)**2, axis=1))),
        np.sqrt(np.mean(np.sum((np.diff(g, axis=0)*IMU_FS)**2, axis=1))),
        spectrum_features(centered), spectrum_features(g),
    ]


def normalize_imu(features, baseline):
    result = features-baseline
    result[:8] = np.log((features[:8]+IMU_EPS)/(baseline[:8]+IMU_EPS))
    return result


