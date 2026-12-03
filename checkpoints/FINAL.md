# Delivery checkpoint

The standalone package is complete in `industry-workload/`. Copy that entire
directory to a new destination. Raw data, derived private recordings, trained
models and machine environments are not required package contents.

## Architecture and migration

The original repository combines dataset readers, preprocessing, experiments,
training and plotting across large scripts and several entry points.
The package exposes preparation followed by one explicit experiment entry
point, `main.py`, with dataset loading in `datasets/`, models in `models/`,
training in `trainer.py`, evaluation in `evaluator.py`, and shared helpers in
`utils/`. `predict.py` handles saved-model replay.

`preprocess.py` responsibilities were separated into dataset readers and EEG
cleaning. Signal processing, PPG references and epoch features retain their
numerical operations while shedding unused readers and helpers. Training and
evaluation no longer depend on plotting scripts. Duplicate signal readers,
pass-through exports and unrelated experimental workflows were omitted;
no registry, factory or generic runner was introduced. No original source
files were removed or edited: all 139 inventoried files match their original
hashes in `source_preservation.json`.

See [the migration map](../MIGRATION.md) for exact responsibilities retained
and excluded. The original ds003838 equations, COG epoch feature ordering,
specialist classifier calculations and EEGNet architecture/state keys are
preserved. The shared feature schema, duration gates, quarter-window strides,
HAL synchronization and new EEGNet training path are explicit new behavior,
not claims of identical historical benchmark scores. Historical artifacts
with other feature schemas are not automatically compatible.

## Final verification

All 29 standalone checks passed in the Torch container:

| Checkpoint | Result | Evidence |
|---|---|---|
| Core, numerical references and neural smoke test | 23 passed | [Core report](20261203T065729Z_core.json) |
| HAL stream, timing and feature checks | 3 passed | [HAL report](20261203T065741Z_hal.json) |
| Relocated package, training, export and replay | 3 passed | [End-to-end report](20261203T065746Z_end_to_end.json) |
| Real HAL P01, two recordings | Exit 0 | [Real-data report](20261203T065826Z_hal_real.json) |

Golden references were captured from the original implementation, including
ds003838 EEG/PPG features at 20/60/120 seconds, PPG filtering/calibration,
classifier probabilities, COG epoch features and specialist probabilities,
and EEGNet forward outputs. Floating-point comparisons use tolerances
appropriate to the checked quantity; the main reference comparisons use
relative tolerance 1e-7 and absolute tolerance 1e-9.

The original baseline suite recorded 281 passed, two failed and one skipped.
The failures concern an existing analysis fixture's linear/dB feature
expectations and a ds007554 exploratory regression expectation. These were
recorded before migration and are not represented as repaired.

Checkpoint JSON files retain commands, outputs, exit codes and source hashes.
Earlier failed checkpoints remain available as development history.

## Duration and scientific limits

Preparation supports 20/60/120-second windows with respective 5/15/30-second
shifts. Windows remain within recording, condition and continuous valid data.
Feature definitions, primary literature, units and duration limits are in
[FEATURE_EVIDENCE.md](../FEATURE_EVIDENCE.md).

The real HAL smoke run retained:

| Condition | 20 seconds | 60 seconds | 120 seconds |
|---|---:|---:|---:|
| Spatial n-back level 0 | 14 | 2 | 0 |
| Spatial n-back level 2 | 3 | 0 | 0 |

Consequently 60- and 120-second classification cohorts are unavailable in
this limited sample. Longer recordings are never manufactured by joining
conditions or crossing rejected intervals. This is preparation verification,
not evidence of generalization or a completed participant-level benchmark.

PPG-derived interval variability is PRV and is not assumed equivalent to ECG
HRV. Duration requirements are conservative eligibility rules, not proof of
validity for every population or task. The five-minute reference comparison
utility was smoke-tested; a measured-data duration validation study remains
to be run. Quality thresholds are engineering choices requiring sensitivity
analysis. UNIVE PPG pairing remains explicitly opt-in because task-relative
alignment does not establish a shared acquisition clock.

## Runtime and delivery

The initial sandbox Singularity launch failure was resolved by running the
authorized container checks outside the sandbox. All required imports and
final checks passed. No additions to the shared Torch image were required.
The observed runtime includes mounted user Python packages; the dependency
file documents what a separate installation needs.

Private HAL-derived files stayed under `/tmp`, outside this package. No full
dataset benchmark or claim of achieved cross-task/cross-subject robustness
is included. `SHA256SUMS` records the delivered regular files and can be
checked after copying.
