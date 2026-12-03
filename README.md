# Industry workload

EEG and PPG workload classification across participants, tasks and datasets.
Read `main.py` to follow the application: load prepared features, define folds,
train, predict, export and report.

This is an offline research implementation. Software checks and selected
numerical parity do not establish robust workload performance. Full benchmark
training and dataset-specific feature validation remain research runs.

## Setup and quick example

Use Python 3.11:

```bash
pip install -r requirements.txt
python examples/make_synthetic.py --output data/synthetic.csv
python main.py --config configs/synthetic.json
```

The synthetic example runs one participant fold and is marked partial. Its
scores are not scientific evidence. The verified runtime is the provided
Torch image with the user's mounted Python packages:

```bash
singularity exec /data/raqchia/containers/torch.sif \
    python main.py --config configs/synthetic.json
```

That image path is an example, not a source default. The agent sandbox could
not launch it; execution outside the sandbox worked without image additions.
See `checkpoints/00-environment.md` for the recorded environment.

## Prepare datasets

```bash
python prepare_datasets/prepare.py \
    --dataset cog --input /path/to/cog-bci --output data/cog/features.csv
python prepare_datasets/prepare.py \
    --dataset ds003838 --input /path/to/ds003838 --output data/ds003838/features.csv
python prepare_datasets/prepare.py \
    --dataset hal --input /path/to/hal-mwl --output data/hal/features.csv
python prepare_datasets/prepare.py \
    --dataset unive --input /path/to/UNIVE --unive-pairing task-relative \
    --output data/unive/features.csv
python prepare_datasets/prepare.py \
    --dataset stew --input /path/to/stew --output data/stew/features.csv
```

Defaults: 20 s / 5 s stride, **60 s / 15 s stride**, **120 s / 30 s stride**.
Windows stay inside continuous recordings and valid conditions/marker bounds.
Gaps, BAD EEG intervals and poor PPG are excluded. Short trials are never
concatenated to manufacture a long window.

| Dataset | Default target | Modalities and limits |
|---|---|---|
| COG | 0/2-back; MATB easy/difficult | EEG. Its ECG channel is not PPG. Known duplicate participant IDs are excluded. |
| ds003838 | Span 5/13 | Paired EEG/PPG; original feature equations and baseline handling |
| UNIVE | Easy/hard Lab tasks | EEG; optional task-relative EEG/PPG pairing |
| HAL | Level 0/2 n-back and spatial n-back | EEG, IR and red PPG; optional IMU |
| STEW | Rest/SIMKAP | EEG condition target, not measured low/high workload |

UNIVE has no shared EEG/PPG clock in this path. The explicit
`--unive-pairing task-relative` option assumes labelled segments begin at the
same task boundary; it does not establish sample-level synchronization.
Without it, UNIVE preparation is EEG-only. HAL uses synchronized XDF timestamps.

Outputs include the CSV, feature definitions/preparation parameters (`.json`),
quality audit (`.audit.json`), retained counts (`.feasibility.csv`) and
class/duration availability (`.cohorts.csv`). The shared path also records
candidate/accepted coverage (`.coverage.csv`). ds003838 retains original
preparation audits in `ds003838_cache/`.

Cleaned continuous EEG is cached with source statistics, code hashes and
cleaning settings. Distinct experiments should use distinct output locations.

Preparation options:

- `--subjects ...`: restrict the cohort; marks preparation partial.
- `--durations 60 120`: choose durations, with quarter-window strides.
- `--channels ...`: choose output EEG channels after full-recording cleaning.
- `--calibration rest`: default, measured 60 s rest for PPG polarity and rate
  reference. `--calibration none --ppg-sign 1`: fixed source polarity, no
  rest-relative feature. Evaluate modes separately.
- `--extended-prv`: additional pNN50 and, at 120 s, HF PRV candidates.
- `--motion`: optional HAL covariates; requires rest calibration.
- `--save-eeg`: save voltage arrays for EEGNet on COG/STEW/UNIVE/HAL.
  ds003838 reproduction does not export neural arrays.
- `--max-recordings 2`: HAL-only smoke limit; marks preparation partial.

See `FEATURE_EVIDENCE.md` for equations, quality gates, duration requirements,
primary literature and limits. PPG interval variability is PRV; it is not
assumed equivalent to ECG HRV.

## Train and evaluate

Edit a JSON configuration and run:

```bash
python main.py --config configs/hal_subject.json
python main.py --config configs/cog_task_subject.json
python main.py --config configs/unive_task_subject.json
python main.py --config configs/cross_dataset.json
```

Select `inputs`, `output_dir`, `duration`, `modality`, `protocol` and `model`.
Use a fresh output directory; existing run configurations are protected.

Protocols: `subject`, `task`, `task_subject`, `dataset`. Joint holdout excludes
the test participant across every task and the test task across all training
participants. Preprocessing/model selection use training data. Outer and
inner sample assignments are saved.

Inner validation defaults to the same axes. COG has only two labelled task
families, so its joint-holdout example explicitly uses `inner_protocol: subject`
after the outer task is removed. The two-dataset COG/STEW example also uses
participant inner selection. These weaker selection settings are recorded;
the outer test remains held out. Insufficient groups/classes fail explicitly.

Models: `logistic_regression` (default), `lda`, `svm`, `xgboost`, `naive_bayes`,
`knn`, `eegnet`. SVM probability calibration uses group-held-out margins.
`quick` and `max_folds` are partial-run settings.

Modalities: `eeg`, `ppg` (IR for HAL), `dual_ppg`, `eeg_ppg`, `imu`, `ppg_imu`.
Paired preparation uses matched accepted windows. Compare ablations using the
same prepared table and folds.

Cross-dataset experiments require a compatible feature version and shared
named features. Shared features and ds003838 reproduction features are
incompatible. Electrodes and target meanings are not silently remapped.
COG/STEW transfer explicitly sets `allow_condition_transfer: true` because
rest/task and task-difficulty endpoints have different meanings.

Optional configuration:

- `tasks`, `features`: select tasks or explicit predictor columns.
- `inner_folds`, `seed`, `n_jobs`: tuning and reproducibility.
- `comparison_durations: [20, 60, 120]`: restrict to common recording/start
  points available at every duration before selecting the run duration. Use
  the same setting across comparison runs; the matched cohort is saved.
- `smoothing_seconds: 60`: separate EMA and trailing moving-average columns,
  reset at recording boundaries and rejected gaps. Primary scores remain
  unsmoothed. This is not a longer physiological feature window.

EEGNet requires `--save-eeg` preparation; see `configs/eegnet.json`. Its visible
Adam loop selects a checkpoint using held-out groups. Channel normalization
uses gradient-training arrays only. `device` accepts `cpu`, `cuda`, `auto`;
Singularity GPU execution requires `--nv`.
Use the same explicit channel order across recordings, for example
`--channels Fz Pz P3 P4` for COG. Neural inference verifies channel order,
sampling rate and sample shape.

## Results and inference

Runs retain resolved configuration, input checksums, splits, fold models,
predictions, participant/task metrics, participant-bootstrap intervals and a
plot. Task scores are averaged within each participant before resampling
people. Missing-class participant/task rows are marked unscored. Overlapping
windows do not create independent participants.

```bash
python predict.py --model results/RUN/folds/FOLD/model.joblib \
    --input data/DATASET/features_at_one_duration.csv --output results/replay.csv
```

Input tables require their companion JSON schema. Inference selects the saved
model's duration and rejects inputs without any matching windows.
Models retain feature order, fitted transforms, labels, input definitions,
configuration and package versions. Load only trusted joblib/pickle files.

## Earlier EEG experiments

To reproduce the original four-second epoch path:

```bash
python prepare_datasets/prepare.py --dataset cog --input /path/to/cog-bci \
    --epochs-only --output data/cog_epochs/cog_epochs.pkl
python main.py --config configs/cog_soft_vote.json
```

This retains the original band-major 70-feature representation and balanced
logistic-regression N-back/MATB specialists. It scores all retained recordings;
rest/PVT/Flanker outputs are predictions, not validated workload labels.

`configs/cog_stew_reproduction.json` runs source-only COG-MATB/STEW transfer
using original epoch features. Prepare STEW with `--epochs-only` or supply an
existing epoch manifest. Replay migrated epoch models with
`predict.py --input MANIFEST --dataset cog` (or `stew`). Other historical
artifact schemas still require their original tooling.

## Checkpoints

```bash
python3 checks/environment.py --container /path/to/torch.sif
python3 checks/verify.py --container /path/to/torch.sif --stage all
```

Stages: `core`, `hal`, `end_to_end`. Reports are retained and failures stop the
sequence. An optional real-data smoke check stores private derivatives outside
the source package:

```bash
python3 checks/verify.py --container /path/to/torch.sif --stage hal_real \
    --hal-root /path/to/hal-mwl --subject P01 \
    --work-dir /tmp/industry-workload-hal-smoke
```

The numerical reference was captured from the original implementation. Only
recapture it intentionally, using `checks/capture_reference.py` from that
checkout. It covers features, classifier probabilities and EEGNet outputs.

For measured five-minute PPG references:

```bash
python checks/validate_prv_duration.py \
    --input reference_recordings.npz --output-dir results/duration_agreement
```

NPZ keys: `values` [recordings, samples], scalar `fs`, `subjects` string array.
Agreement outputs do not establish universal equivalence or classification
robustness. No full benchmark or five-minute agreement study is claimed.

If a container import fails, stop, document the required addition, then retry;
do not silently substitute a host environment. The original suite had 281
passes, two existing exploratory-analysis failures and one skip. It was not
relabeled as green.

## Copy

From the parent checkout, when the destination does not already exist:

```bash
cp -a industry-workload ~/projects/industry-workload
```

Keep `tests`, `checks` and `checkpoints`. Data, caches, virtual environments
and bulk models are excluded. See `MIGRATION.md`, `FEATURE_EVIDENCE.md` and
`checkpoints/FINAL.md`.
