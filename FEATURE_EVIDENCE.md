# Feature definitions and evidence

Literature supports candidate measurements under specified conditions. It does
not establish that every feature is robust across the datasets, sensors, tasks
or participants in this package. Generalisation must be measured using held-out
participants, tasks and datasets.

## Local experiment CLI, window_v2

`main.py prepare` computes the following exploratory features on bounded
windows. This version uses no fitted whole-recording cleaning, ICA, or
participant rest reference. It uses the repository's fixed EEG preprocessing,
power equations, pulse interval QC, waveform entropy and motion functions.
The earlier versions below retain their own cleaning and reference rules.
Avoid pooling feature versions. These engineering choices need validation
on each sensor and task.

| Sensor | Computation and units |
|---|---|
| EEG | Average reference across available EEG channels, 50 Hz notch and 1–45 Hz bandpass. Reject windows above 1 mV absolute or with all channel SDs below 1 nV. Per-channel log powers use the shared Welch bands below. |
| EEG regions | Mean PSD for all electrodes, frontal names starting F/AF, and posterior names starting P/O/TP. Relative power divides by summed four-band power. Also theta/alpha, peak frequency in [8,13) Hz and Shannon entropy of normalised [1,30) Hz bins in nats. Regions vary with montage. |
| ECG | Peaks of the absolute 5–25 Hz filtered signal with prominence two SD and 400 ms spacing. Report bpm and mean RR in ms. This is an exploratory detector. Inspect interval coverage before interpretation. |
| PPG and red PPG | Filter and resample as below. Estimate polarity per window using the derivative tails. Use 400 ms minimum peak spacing and 0.25 SD prominence. Report bpm, mean pulse interval, median half-prominence width in seconds and reference pulse detector mean rise time in seconds and amplitude in input units. |
| HAL SpO₂ | Estimate `spo2_percent` from synchronous, positive raw red and IR counts. See the [estimator and limitations](#hal-spo₂-estimate). |
| ECG and pulse intervals | Apply the shared interval gates below. At 60 s or longer add RMSSD and SDNN in ms and percentage of adjacent accepted intervals differing by over 50 ms. Never bridge rejected beats. ECG HRV and pulse-derived PRV have separate columns. |
| Pulse waveform entropy | From 10 s, downsample to 16 Hz and standardise each waveform. Compute sample and approximate entropy with dimensions 2/3 and radius 0.2, mean sample entropy over scales 1–3, nearest-neighbour differential entropy, extrema timing entropy and discrete entropy rate. See `preprocessing/ppg_entropy.py`. |
| Pupil | Use shared event anchors and the closest anchor for clock conversion. For each eye require at least 60 valid samples per second of window duration spanning 80% of the window, positive 3D diameter, confidence >0.6 and no blink. Average per-eye means, SDs (mm) and linear slopes (mm/s). Group blink flags separated by at most 100 ms and report events/min. |
| Gaze | Require tracking spanning 80% of the window and at least half of samples finite. Mean normalised x and y coordinates and Euclidean norm of their SDs. |
| EDA, temperature, device HR, EOG | Mean, SD and linear slope per second in source units (EOG converted to V). For EDA add mean four-second moving average and SD of residuals. For EOG count absolute median-centred peaks of prominence at least 3 SD or 10 nV and 250 ms spacing, per minute. This is a blink proxy. |
| Motion | Magnitude mean, SD, RMS and RMS vector derivative per second. Use the existing 50 Hz resampling and 5 Hz low-pass for head motion. HAL and Muse use m/s² and rad/s. Wrist accelerometer uses raw 32 Hz source counts. |
| Orientation | Normalise quaternions and sum twice the arccosine of absolute consecutive dot products in radians. Mean angular speed in rad/s. |

Regular timestamped signals require at least 95% sample count, edge coverage
within two sampling periods and gaps at most three periods (motion allows
at least 20 ms). Interpolation stays inside a window. The ds003838 reader
uses embedded EEGLAB samples in source order, checks aligned digit events
when both EEG and cardiovascular data are used, and excludes controls and
9-digit trials. Pupillometry is only available during the task. HAL uses
marker-bounded blocks and the repository's exact EE225 device corrections.
Overlapping EEG packet spans are removed, retaining a gap. See the
recording audit for individual corrections, rejected windows and missing
sensors. Trigger channels and responses are excluded.

A window must have a finite feature in every requested sensor for matched
comparisons. Remove entirely unavailable training columns. Impute occasional
missing feature values with training medians. Rank by the F statistic on
participant-centred class means. Fit scaling and classifiers only on the
assigned source and, where applicable, labelled calibration rows.
The class-weighted models use their estimator's balancing options. KNN
and MLP use the observed training frequencies. Feature ablation differences
can reflect correlated features. Results do not establish sensor causality.

## Comparison representations and personalization

The comparison adapts [Abinaya and Dinakaran (2026)](https://doi.org/10.1016/j.bspc.2026.110812)
and their [wavelet toolkit](https://github.com/abinaya-g/mwl-wavelet-toolkit).
The experiments here use the local datasets, condition definitions, preprocessing,
window durations and labelled-time budgets. Published accuracy figures do
not carry over to these experiments.

Both EEG representations start from the same filtered, quality-checked window
in microvolts. Polyphase resampling with anti-alias filtering brings each
channel to 128 Hz inside that window. Standard features retain the original
sample rate. The input rates are recorded in the audit. The settings and
library versions are saved with the feature table.

* **Fourier** integrates a Welch PSD using 4 s Hann windows and 50% overlap.
  The trapezoidal integrals include both endpoints for 1–4, 4–8, 8–13,
  13–30 and 30–45 Hz. Power is in µV² on a linear scale.
* **Wavelet** sums squared coefficients for each channel from a five-level
  db4 discrete wavelet transform. At 128 Hz the approximate bands for A5,
  D5, D4, D3, D2 and D1 are 0–2, 2–4, 4–8, 8–16, 16–32 and 32–64 Hz.
  Filter responses overlap and the 1–45 Hz preprocessing limits both
  extremes. Periodized boundaries avoid repeatedly mirroring edge
  transients. For lengths divisible by 32, the six energies sum to the
  sampled window's squared norm. Energy depends on window duration.
* **Fusion** concatenates those eleven values per electrode. A requested
  non-EEG feature set is appended once. Matched runs require data in each
  requested representation and sensor.

The participant methods adapt [Tervonen et al. (2026), Section 3.1](https://link.springer.com/article/10.1007/s11257-026-09444-w).
All fitted transformations operate inside outer folds. Reference windows
must lie entirely inside the reserved rest prefix. Overlapping windows
are correlated. Two usable windows can be insufficient for a stable
variance estimate even when the method can run.

* `blaug` appends baseline mean and population SD to each feature. Its
  derived columns stay in the parent feature family for ablation.
  `blc` subtracts the mean and divides by the population SD. Constant
  features use a unit divisor. Missing estimates are imputed downstream
  from classifier training data.
* `blcpred` predicts the mean and SD over the source classification windows
  from rest means and SDs. Each feature has a separate two-input, two-output
  Ridge fit with standardized inputs and penalty 1. It uses at most five
  grouped folds for source predictions. The final fit uses all source
  participants for target predictions. A nonpositive predicted SD falls back
  to the mean source SD. Inner participant validation refits the regressions
  from its own training people. Target labels and target task statistics
  never enter the regression.
* `continual` uses Welford updates on finite observations. Each window is
  normalized before updating the state. Source and target streams are
  independent. Labelled calibration rows are transformed without any test
  windows. For evaluation, calibration observations enter the stream only
  when reached in the simulated order. Within sessions the order follows
  the HAL clock or recording name then sample start for other datasets.
* `personal` estimates statistics from each participant's entire source or
  target partition, including test windows on the target side. It is a
  transductive comparison. Interpret it separately from prospective methods.

Hyperparameter selection uses only source participants. The final classifier
is fit from scratch on the source plus the requested labelled calibration
windows. Each labelled budget is measured in physical seconds per person
and class. The largest budget fixes the common test set. Time spent
collecting the separate baseline must also be counted for deployment.

## HAL SpO₂ estimate

Both preparation paths use the same adaptation of the
[MAXREFDES117 algorithm](https://github.com/sparkfun/SparkFun_MAX3010x_Sensor_Library/blob/master/src/spo2_algorithm.cpp).
Within each window, smooth inverted IR over 160 ms and locate valleys with
at least 400 ms separation and 0.25 SD prominence. Refine each location to
the minimum raw IR count within that smoothing interval. For each pair of
valleys 0.4–2 s apart, find each wavelength's maximum count (DC) and subtract
the line between its endpoint counts at the peak time to obtain AC.

Use positive amplitudes and ratios `R = (AC_red/DC_red) / (AC_ir/DC_ir)`
strictly between 0.02 and 1.84. Apply `-45.060 R² + 30.354 R + 94.845` to
the median of at least two valid ratios and clip to 0–100%. Invalid windows
have a missing estimate. The two-ratio minimum and pulse detection settings
are engineering choices. The independent pulse interval gates apply to
timing features. Motion and poor optical contact can affect the estimate.

The window CLI uses the same reserved rest rows and fold-specific
personalization as other features. Shared offline preparation optionally
subtracts the participant's estimate from the same 60 s rest used for pulse
rate. An unavailable rest estimate leaves only the change missing. Neither
procedure fits the polynomial. The [manufacturer's calibration guidance](https://www.analog.com/en/resources/technical-articles/guidelines-for-spo2-measurement--maxim-integrated.html)
requires paired reference measurements to determine device coefficients.
HAL estimates here remain exploratory and have no clinical validation.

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
