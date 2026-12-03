# Feature definitions and evidence

Literature supports candidate measurements under specified conditions. It does
not establish that every feature is robust across the datasets, sensors, tasks
or participants in this package. Generalisation must be measured using held-out
participants, tasks and datasets.

## Shared offline version

`shared_offline_v1` is a new, explicit feature path. It is not numerically
interchangeable with the historical ds003838 or COG epoch paths.

| Feature | Definition / units | Duration | Status |
|---|---|---|---|
| Named-channel EEG band power | Welch PSD of EEG in µV; integrate delta [1,4), theta [4,8), alpha [8,13), beta [13,30) Hz; output 10 log10(power/1 µV²) | ≥4 s; measured over the entire 20/60/120 s window | Baseline features; theta/alpha have workload evidence; other bands are comparator features |
| Pulse rate | 60000 / median(valid pulse intervals in ms) | ≥20 s default | Baseline |
| Mean pulse interval | Mean valid interval, ms | ≥20 s default | Baseline |
| PRV RMSSD | sqrt(mean((IPI[i+1]−IPI[i])²)), ms; only genuinely adjacent valid pairs | ≥60 s | Baseline candidate; source/sensor-specific validation required |
| PRV SDNN | Sample standard deviation of valid IPI, ms | ≥60 s | Duration-dependent baseline candidate; compare equal durations |
| Rest-relative pulse rate | Task pulse rate minus rate measured in one 60 s rest, bpm | Task ≥20 s, separate rest 60 s | Optional calibrated experiment; no rest labels used in training |
| pNN50 | 100 × fraction of adjacent valid IPI differences exceeding 50 ms | ≥60 s; `--extended-prv` | Additional candidate, off by default |
| HF PRV power | Linear-detrended IPI tachogram, interpolated at 4 Hz; full-window Welch PSD integrated over 0.15–0.4 Hz, ms² | ≥120 s, measured span ≥10/0.15 s; `--extended-prv` | Exploratory; not a direct measurement of vagal tone |

EEG Welch uses four-second Hann segments with two-second overlap. These fixed
PSD settings are engineering choices; the full window supplies additional
segments. No electrode or brain region is invented when a channel is absent.
Cross-dataset EEG models use only explicitly shared named-channel features.

The pulse path resamples the bounded window to 64 Hz and applies the preserved
0.5–5 Hz filter. Peaks require 0.4 s separation and prominence of 0.25 window SD.
Intervals must be 0.4–2 s and within 20% of the median eligible interval.
At least 80% of intervals and 80% of temporal coverage must survive, with at
least eight genuinely adjacent interval pairs. These QC thresholds are fixed
engineering choices, not literature-derived guarantees. Rejected intervals are
never joined to manufacture successive differences. Extended spectra require
every detected interval to pass QC; no rejected-beat gap is interpolated.

Rest calibration selects polarity using the preserved reference detector, then
computes reference rate with the shared estimator. Uncalibrated preparation
uses a fixed, explicit source polarity and emits no rest-relative feature.
The calibrated and uncalibrated tables must be evaluated separately.

PPG amplitude, pulse width and crest morphology are not in the shared baseline:
sensor placement, gain and pulse shape can affect them. The historical
reproduction path retains its original morphology features.

## Primary sources and limits

1. [Gevins et al., 1997](https://doi.org/10.1093/cercor/7.4.374),
   *High-resolution EEG mapping of cortical activation related to working
   memory*. This experiment motivates frontal theta and alpha measurements
   under working-memory demand. It does not validate all bands, electrodes,
   window lengths or cross-task models in this implementation.
2. [Primary alpha-desynchronization experiment, 2003](https://pubmed.ncbi.nlm.nih.gov/14665414/),
   *Sensitivity of human EEG alpha band desynchronization to different working
   memory components and increasing levels of memory load*. Task components
   matter; do not impose a universal alpha-to-workload relationship.
3. [Muñoz et al., 2015](https://pubmed.ncbi.nlm.nih.gov/26414314/),
   *Validity of (Ultra-)Short Recordings for Heart Rate Variability Measurements*.
   Supports evaluating duration-specific RMSSD/SDNN against longer references.
   This is ECG evidence, not proof that PPG PRV equals ECG HRV.
4. [Sensors 2022, 22, 7995](https://doi.org/10.3390/s22207995),
   *Validity of Ultra-Short-Term HRV Analysis Using PPG—A Preliminary Study*.
   PPG/ECG and duration agreement depend on feature and acquisition settings.
   Its 90 s/330 s recordings do not establish universal 60 s accuracy or
   equivalence during motion and mental workload.
5. [ESC/NASPE Task Force, 1996](https://doi.org/10.1161/01.CIR.93.5.1043),
   *Heart rate variability: standards of measurement, physiological
   interpretation and clinical use*. Frequency-domain interpretation depends
   on recording duration and stationarity. This package conservatively gates
   the optional full HF band at 120 s and does not expose LF/HF, VLF or
   nonlinear complexity measures as shared defaults.

## Reproduction and motion features

`ds003838_reference_v1` preserves the original Fz/posterior ROI power,
morphology, temporal statistics and duration-gated PRV equations, including
historical HF estimates at 60 s. Those historical duration gates remain for
reproduction; they do not inherit the more conservative shared-path claims.

COG soft voting preserves the original four-second, five-band, 14-channel
band-major FFT features and balanced logistic regression specialists. Its
optional 60 s probability smoothing is not a 60 s physiological feature window.

IMU features are optional exploratory head-motion covariates. See the retained
`HAL_IMU_RESEARCH.md` for primary experiments and adaptations. Shared preparation
divides integrated angular path by window duration before comparison with
the 60 s rest reference. It therefore differs from the historical 20 s IMU
experiment; keep results and model artifacts separate.

## Duration agreement checks

`checks/validate_prv_duration.py` compares nested measured 60/120 s estimates
with a measured 300 s reference when available. It saves accepted/rejected
windows, participant averages, bias and descriptive limits of agreement.
It does not manufacture five-minute references or equate a high correlation
with interchangeability. Predefine acceptable errors on training/development
data; do not select features or thresholds using the final held-out cohort.

No dataset-specific five-minute agreement study or full generalisation
benchmark has been completed as part of the refactor smoke checks.
