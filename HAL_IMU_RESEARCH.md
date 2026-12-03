# HAL headset IMU feature rationale and experiment

The experiment owner confirmed that the BNO085 was mounted on the head/headset.
HAL records three-axis acceleration in m/s² at nominally 250 Hz and three-axis
angular velocity in rad/s at nominally 200 Hz. The MAX30102 PPG stream provides
red and infrared channels at nominally 200 Hz. XDF metadata state that these
streams share a Pico sample clock mapped to LSL time. Recorded synchronized
timestamps, rather than sample indices across streams, define alignment.

This is a **HAL-only** experiment. No public examples or pretrained classifier
weights enter it. The previous HAL result supplies an audited task-window
index; features are recomputed from raw private recordings. Windows remain
20 seconds with a 5-second stride. Binary conditions are filename level 0
versus level 2 within n-back, spatial n-back, and pooled tasks.

## Evidence and limits

1. **Lubetzky et al. (2022), Journal of Motor Behavior 54:466–479.**
   [Postural Control under Cognitive Load: Evidence of Increased Automaticity
   Revealed by Center-of-Pressure and Head Kinematics](https://cris.technion.ac.il/en/publications/postural-control-under-cognitive-load-evidence-of-increased-autom-2/).
   DOI: 10.1080/00222895.2021.2013768.
   In a standing, serial-subtraction experiment with 23 young adults, head
   path and velocity increased while variance decreased under cognitive
   loading. This motivates complementary magnitude and variability measures,
   rather than assuming that every motion statistic rises with load.
   **Adaptation:** HAL angular-speed RMS, SD, percentile and integrated angular
   path summarize gyroscope data; they do not reproduce position-based head
   path or translation velocity from that study.

2. **Carey and Balasubramaniam (2025), Experimental Brain Research 243:54.**
   [Influence of cognitive demand and auditory noise on postural dynamics](https://escholarship.org/uc/item/83m125fg).
   DOI: 10.1007/s00221-025-06998-w.
   Their modified n-back experiment varied cognitive difficulty and auditory
   noise and examined postural sway and its frequency structure. This
   motivates testing movement power distribution as well as amplitude.
   **Adaptation:** HAL uses spectra of head acceleration and angular velocity,
   not force-platform center of pressure. The .1–3 Hz analysis band, .5 Hz
   boundary, spectral centroid and normalized spectral entropy are explicitly
   engineering choices for a 20-second window, not a published HAL biomarker
   or a claimed reproduction of the paper's frequency decomposition.

3. **Varas-Diaz, Kannan and Bhatt (2020), Brain Sciences 10:388.**
   [Effect of Mental Fatigue on Postural Sway in Healthy Older Adults and
   Stroke Populations](https://www.mdpi.com/2076-3425/10/6/388).
   DOI: 10.3390/brainsci10060388.
   An inertial-sensor study assessed acceleration RMS and jerk in single-
   and dual-task balance conditions around sustained mental fatigue.
   **Adaptation:** this supports considering movement magnitude and smoothness,
   but fatigue, older/stroke cohorts and lower-back sway differ from HAL
   workload and headset motion. HAL's acceleration-jerk RMS and angular
   acceleration RMS are exploratory head-motion analogues, not the paper's
   integrated center-of-mass jerk measure.

4. **Mitra, Knight and Munn (2013), Journal of Experimental Psychology:
   Human Perception and Performance 39:323–328.**
   [Divergent effects of cognitive load on quiet stance and task-linked postural
   coordination](https://pubmed.ncbi.nlm.nih.gov/23127476/).
   DOI: 10.1037/a0030588.
   Cognitive/postural effects depended on the motor task and its goals.
   This motivates separate HAL task results and caution about interpreting
   orienting, response movements and task-specific behavior as workload.

5. **Kucukosmanoglu et al. (2025), Research Square preprint.**
   [Multimodal Classification of Cognitive Workload Using Eye-Tracking,
   ECG, and Head Motion Data in Simulated Military Missions](https://doi.org/10.21203/rs.3.rs-7285350/v1).
   The authors combine head IMU with physiological measurements and report
   modality comparisons and participant-independent evaluation.
   **Status and adaptation:** this is a preprint, not peer-reviewed validation
   of HAL. It motivates a multimodal ablation experiment, not transferring
   its reported accuracy, particular features, or task labels to HAL.

The first four sources are primary peer-reviewed experiments; the fifth is
supporting primary preprint evidence. These sources motivate hypotheses and
feature families. They do **not** establish that any individual HAL IMU feature
is a specific or monotonic marker of cognitive workload. We use no eye/head
coupling, vestibulo-ocular reflex, center-of-pressure, or absolute-position
measure because the required measurements are not present.

## Exact preprocessing and features

All calculations use samples inside the completed window. Samples are
interpolated on each stream's nominal-rate grid with endpoint holding of at
most two sample periods. Nonfinite values, timestamp reversals, gaps exceeding
three nominal PPG periods or one 50-Hz IMU target interval (20 ms, with at
least three source periods allowed), and incomplete windows are rejected.
The initial timing audit found 13–14 ms accelerometer intervals among otherwise
regular samples, so three nominal 250-Hz periods (12 ms) incorrectly rejected
routine source timing jitter. The 20-ms IMU rule is fixed before classification
and is not tuned against accuracy. Multi-second outages are still excluded.
The same accepted
windows enter every ablation.

Each IMU axis is centered by its mean, anti-alias resampled to 50 Hz using
the default SciPy polyphase Kaiser FIR, filtered with a second-order 5 Hz
Butterworth low-pass and reflected padding of 15 samples, then has its mean
restored. Filtering is local to a window, with no following-window samples.
All modalities share one valid contiguous 60-second quiet-rest interval.
Gyroscope bias is its three-axis rest mean. PPG baselines and pulse polarity
are fitted independently for red and infrared, using the established common
PPG implementation (64 Hz, .5–5 Hz).

Let `a` be the filtered acceleration vector, `g` the filtered bias-corrected
angular velocity, `c = a - mean(a)` within the window, and `s = ||g||`.
RMS and SD use population conventions; percentiles use linear interpolation
at zero-based rank `.95*(N-1)`.

| Feature | Raw definition | Units | Evidence family |
|---|---|---|---|
| gyro_speed_rms_rad_s | `sqrt(mean(s²))` | rad/s | movement magnitude; source 1 adaptation |
| gyro_speed_sd_rad_s | `std(s)` | rad/s | variability; source 1 adaptation |
| gyro_speed_p95_rad_s | 95th percentile of `s` | rad/s | robust movement intensity; source 1 adaptation |
| gyro_angular_path_rad | trapezoidal integral of `s` | rad | angular travel; source 1 adaptation |
| acc_centered_rms_m_s2 | `sqrt(mean(||c||²))` | m/s² | acceleration magnitude; sources 1,3 adaptation |
| acc_norm_sd_m_s2 | `std(||a||)` | m/s² | variability; sources 1,3 adaptation |
| acc_jerk_rms_m_s3 | `sqrt(mean(||50*diff(a)||²))` | m/s³ | smoothness; source 3 adaptation |
| gyro_derivative_rms_rad_s2 | `sqrt(mean(||50*diff(g)||²))` | rad/s² | rotational smoothness; source 3 adaptation |
| acc_low_frequency_fraction | .1–.5 Hz / .1–3 Hz axis-summed power | fraction | frequency organization; source 2 adaptation |
| acc_centroid_hz | power-weighted frequency over .1–3 Hz | Hz | frequency organization; source 2 adaptation |
| acc_spectral_entropy | normalized entropy of that power distribution | dimensionless | exploratory spectral complexity; source 2 adaptation |
| gyro_low_frequency_fraction | same band fraction for angular velocity | fraction | frequency organization; source 2 adaptation |
| gyro_centroid_hz | same centroid for angular velocity | Hz | frequency organization; source 2 adaptation |
| gyro_spectral_entropy | same spectral entropy for angular velocity | dimensionless | exploratory spectral complexity; source 2 adaptation |

For spectra, subtract each axis mean, apply a periodic Hann taper, compute a
real FFT, and sum squared magnitudes across axes. Use bins .1 through 3 Hz,
inclusive. Divide each retained power by their sum. A band with total power
at most `1e-20` has all three spectral summaries set to zero. Entropy uses
natural logarithms and divides by `log(number_of_band_bins)`. The 20-second
window has .05 Hz resolution; very-low-frequency dynamics cannot be inferred.

This design is invariant to a fixed orthogonal rotation of sensor axes.
Acceleration centering removes a constant gravity vector; changing head
orientation can still change the gravity contribution. It is **not** a
gravity-free linear-acceleration or integrated-displacement estimate.
Angular path is total absolute angular travel, not net yaw or position.
These choices avoid unvalidated anatomical axis labels and drift-prone
integration of acceleration into head position.

The IMU rest baseline is the median of the three nonoverlapping 20-second
rest feature vectors. The first eight positive features use
`log((value+epsilon)/(rest+epsilon))`, with `epsilon=1e-4` for the first four
angular features and `1e-3` for the next four features in their stated units.
The six spectral features subtract their rest median. Epsilons are fixed
engineering constants, never fitted to workload labels. PPG retains its
existing HR difference, log PRV/amplitude ratios, pNN50 percentage-point
difference and crest-time millisecond difference. Every feature is subsequently
imputed and standardized using training data only.

## Evaluation and interpretation

The four matched ablations are infrared PPG, red+infrared PPG, IMU, and fusion.
Each is evaluated with logistic regression, shrinkage LDA, SVM and XGBoost.
Core versus expanded feature sets and hyperparameters are selected in
participant-held-out inner folds. Outer LOSO holds the participant out of
all tasks. Sampling seeds, inner partitions, subject/class balancing and test
windows are identical across modalities. SVM probability calibration uses
inner held-out subjects only. The pooled task is not an unseen-task test.

The fusion model may exploit genuine movement changes, motion artifact in
PPG, or workload-correlated interaction with the task. Task-stratified results,
IMU-only controls and paired fusion-minus-control comparisons expose some
of these alternatives; they cannot establish a causal workload mechanism.
Family rankings and participant bootstrap intervals are exploratory and are
not corrected for selecting among several families/feature sets. Final models
fit all eligible subjects and have no new independent accuracy estimate.
