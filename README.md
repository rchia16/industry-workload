# Mental workload experiments

Run offline classification experiments on ds003838, UNIVERSE, COG-BCI and HAL.
Copy this directory to a local computer and run commands from it. Python 3.11
and a CPU are sufficient. Use your own local, trusted copies of recordings.

## Try it in five minutes

Create a virtual environment, activate it, and run the synthetic example.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cli.txt
python examples/make_synthetic.py --workload --output data/demo/features.csv
python main.py inspect --data data/demo
python main.py run --data data/demo --models logistic ridge \
    --modalities eeg ppg eeg+ppg --target low-high rest-high \
    --protocol cross-subject --output results/demo
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1` and put
each command on one line. Open `results/demo/report.html`. The synthetic
data test the software only. Each experiment needs a fresh results directory.
Use `python main.py run --help` for the full option list.

## Try wavelets and personalization

The second demo generates synthetic EEG, extracts real features and compares
three representations across all six normalization choices. It uses five
simulated people with two tasks and two rest visits each.

```bash
python -m pip install -r requirements-raw.txt
python examples/make_synthetic.py --comparison --output data/comparison/features.csv
python main.py run --config configs/wavelet_comparison.json --dry-run
python main.py run --config configs/wavelet_comparison.json
```

Open `results/comparison/report.html`. The [example config](configs/wavelet_comparison.json)
uses rest versus high workload and 20, 40 and 60 seconds of labels **per
class**. Change `--data`, `--output`, `--target low-high` or `--models rf logistic`
on the command line to reuse it. See [comparison options](#compare-eeg-features-and-personalization).

## Prepare local recordings

Install the raw readers once. Preparing all available sensors is the default.
Select a few participants or a subset of sensors for a quick pilot.

```bash
python -m pip install -r requirements-raw.txt
python main.py prepare --dataset ds003838 --input data/raw/ds003838 \
    --output data/digits --subjects sub-032 sub-033
python main.py prepare --dataset universe --input data/raw/UNIVE \
    --unive-pairing task-relative --output data/universe
python main.py prepare --dataset cog --input data/raw/cog-bci \
    --sensors eeg ecg --output data/cog
python main.py prepare --dataset hal --input data/raw/hal-mwl \
    --window 20 --stride 5 --output data/hal
python main.py inspect --data data/hal
```

| Dataset and local layout | Low / high tasks | Rest | Sensor names |
|---|---|---|---|
| `ds003838` with downloaded BIDS payloads in `sub-*` | `memory` spans 5 / 13, continuous same-condition runs including recall | Eyes closed | `eeg ecg ppg pupil gaze` |
| `ds009191` with BIDS payloads and published `recordings/*.parquet` manifests | `nback` 1-Back / 2-Back, optional `intelligence` Easy / Hard | Annotated task rest with `--include-task-rest` | `fnirs` |
| `universe` with the original `UNIVERSE_*.zip` files | Lab easy / hard in `arithmetic n-back stroop sudoku` | Relaxation video | Muse `eeg acc gyro`, E4 wrist `ppg eda temp hr wrist` |
| `cog` with extracted `sub-*/ses-S*/eeg` files | `n-back` 0 / 2 and `matb` easy / difficult | Beginning and end eyes open, or `--rest closed` | `eeg ecg` |
| `hal` with local participant XDF folders `P01`, etc. | `n_back spatial_n_back` levels 0 / 2 | Participant baseline | `eeg eog ppg red spo2 acc gyro quat` |

HAL requires separately authorised local access. Pilots and backups are excluded.
COG retains the historical duplicate-ID exclusions. UNIVERSE uses controlled
Lab visits only. Its archives contain Python pickles, so use trusted originals.
Muse and E4 do not share a verified clock. Combining them requires the explicit
task-relative assumption shown above. HAL uses synchronized XDF timestamps.
EOG is present only on some HAL systems. HAL `ppg` selects infrared and `red`
selects the second wavelength. Device HR is a derived signal.

HAL preparation computes `spo2_percent` from both raw wavelengths with
`--sensors all`, `--sensors ppg red` or `--sensors spo2`. Re-prepare older
tables in a fresh directory. The filtered pulse features lack the DC levels
needed to reconstruct the estimate. Treat SpO₂ as an exploratory feature.
The fixed coefficients have no HAL-specific oximeter calibration.

Default windows are 20 s with a quarter-window stride. Set `--stride 20` for
non-overlapping 20 s windows. Use `--tasks` to select task families. Rest is
retained. Preparation writes `features.csv`, its required `features.json`
sidecar, `audit.json` and a per-recording cache. Repeating the same command
reuses compatible cached recordings. Change the output directory when changing
preparation settings. Preserve the CSV and JSON together when sharing tables.
Both raw and prepared data can contain participant identifiers.

### Cognitive Aging TD-fNIRS N-back

Place the three published `recordings/{train,validation,test}.parquet` manifests
from the [Cognitive Aging dataset card](https://huggingface.co/datasets/KernelCo/cognitive-aging)
in the local [OpenNeuro ds009191](https://openneuro.org/datasets/ds009191) BIDS root.
Preparation only needs the locally complete N-back recordings. Run the same
command again as more files arrive. The audit lists missing files, size
mismatches, and rejected recordings. The feature schema tracks coverage by split.

```bash
python main.py prepare --dataset ds009191 --input /projects/BLVMob/industry-workload/data/ds009191-raw \
    --tasks nback --output data/ds009191
python main.py inspect --data data/ds009191
python main.py run --data data/ds009191 --protocol published-split \
    --modalities fnirs --models logistic --output results/ds009191-validation
```

The labels encode 1-Back versus 2-Back task difficulty. By default, preparation
uses non-overlapping 20 s windows inside the annotated blocks. The features pool
the mean, standard deviation, and slope of recording-centered log photon counts
over paired prefrontal channels at 690 and 905 nm with 15–40 mm separation.
Centering uses the full recording, so these optical summaries are retrospective.
Validation and test both fit on published training participants. Use
`--evaluation-split test` with a fresh output directory for final evaluation.
The report includes a decision tree fitted only on elapsed time on the same
windows, since the block schedule can predict the label.

### Cross-task workload benchmark

```bash
bash scripts/cross_task_benchmark.sh --dry-run
bash scripts/cross_task_benchmark.sh --pilot
bash scripts/cross_task_benchmark.sh
```

The runner uses eight-second non-overlapping windows and separate logistic
models for each dataset. The default run includes UNIVERSE, COG, and digit span.
UNIVERSE holds out one of arithmetic, N-back, Stroop, or Sudoku and the test
participant. COG holds out N-back or MATB and the test participant.
Digit span uses held-out participants for span 5 versus 13 and rest versus 13.
COG uses eyes-open rest and digit span uses eyes-closed rest.

Use `bash scripts/cross_task_benchmark.sh --fold-jobs 4` to fit up to four
EEG holdout folds concurrently. Preparation still runs one recording at a
time. The default is one fold worker, and optional ds009191 uses serial
published-split evaluation. Reports are written in fold order.

Add ds009191 to the benchmark with `bash scripts/cross_task_benchmark.sh --with-fnirs`.
Add `--dry-run` to preview the commands. The fNIRS benchmark holds out N-back or
intelligence, evaluates on the published validation participants, and uses
annotated task rest. To resume preparation as more recordings arrive, rerun with
the same output root and profile (`--pilot` or full). Cached preparation is
reused for unchanged recordings, and the benchmark writes a new run report.

The EEG models use frontal theta log power, posterior alpha log power and
their log power ratio. The TD-fNIRS report also includes the elapsed-time
baseline. Look for `comparison.csv`, the run logs and the dataset reports under
`/projects/BLVMob/industry-workload/results/cross-task-benchmark/runs`.
Prepared data are cached under the same benchmark root. Set `BENCHMARK_PYTHON`
to use a different Python executable, or `BENCHMARK_OUTPUT` to use a different
output root. The raw data roots can be overridden with `BENCHMARK_UNIVERSE_INPUT`,
`BENCHMARK_FNIRS_INPUT`, `BENCHMARK_COG_INPUT`, and `BENCHMARK_DIGIT_INPUT`.

## Compare models and sensors

```bash
python main.py run --data data/hal --target low-high rest-high \
    --protocol cross-subject --modalities eeg ppg eeg+ppg \
    --models all --output results/hal

python main.py run --data data/universe --tasks arithmetic n-back \
    --protocol cross-task-subject --modalities eeg eda eeg+eda \
    --models logistic ridge --output results/unseen_people_tasks
```

The defaults are `low-high`, `cross-subject`, `eeg`, `logistic`, seed 42 and
one worker. Use `--dry-run` to preview outer fits without writing results,
`--max-folds 1` for a partial run or `--subjects` to restrict the whole cohort.
`--models` accepts `logistic svm rf knn lda ridge mlp tree rbf-svm` or `all`.
The two SVMs use linear and RBF kernels respectively. The MLP has one 32-unit
hidden layer, a 500-iteration cap and a 0.001 convergence tolerance. Fixed settings are in `trainer.py`. Optional `--tune` selects
parameters by participant-averaged balanced accuracy on three inner source-participant
folds. It requires at least three source participants. RBF SVM, tuning and large
univariate sweeps can be slow. `--jobs` affects forest and KNN workers.
For `run --protocol cross-subject` or `cross-task-subject`, use `--fold-jobs N`
to run outer folds concurrently. Use `--jobs 1` with multiple fold workers.

Combine sensors with `+` to concatenate features. Separate choices with
spaces to compare them on matched windows. `--modalities all` compares
individual sensors on their intersection. A sensor absent from one class,
such as pupil in ds003838 rest, makes that matched contrast unavailable.
Run a separate command with a smaller sensor set to study a larger cohort.

For HAL, `full_fusion` selects `eeg+ppg+red+spo2+acc+gyro` in one model.
Rebuild older four-second tables in a fresh directory if they lack PPG or red.
For HAL windows under 10 seconds, each wavelength contributes median peak
width and prominence when at least three peaks are detected. These windows
omit pulse interval and variability features. SpO₂ has a separate quality check.

```bash
python main.py prepare --dataset hal --input data/raw/hal-mwl \
    --window 4 --stride 2 --sensors eeg ppg red spo2 acc gyro \
    --output data/hal-4s-full-fusion
python main.py run --data data/hal-4s-full-fusion --target low-high \
    --protocol subject-calibration --modalities full_fusion \
    --calibration-seconds 4 10 20 40 60 120 240 --output results/hal-4s-full-fusion
```

| Protocol | Source and test data |
|---|---|
| `cross-subject` | Hold out each participant across the selected tasks |
| `published-split` | Train on published ds009191 training participants and score the selected holdout |
| `published-cross-task` | Train on published ds009191 training participants on the other task and score the selected holdout on the held-out task |
| `cross-task` | Hold out each task, allowing participants seen on other tasks |
| `cross-task-subject` | Exclude the test participant and test task from every source row |
| `subject-calibration` | Hold out a participant, then add their labelled prefix to source training |
| `task-calibration` | Hold out a task, then add labelled prefixes pooled across participants or individually |

Task transfer requires at least two task families. For rest versus high,
a person shared across source and target needs independent rest recordings.
Use the latest rest recording for testing and earlier ones for training.
Joint person/task holdout uses disjoint people's rest. Rest predictions are
shared across applicable task summaries within a fold. Skip reasons are logged.

## Compare EEG features and personalization

Prepare once with the desired EEG representations. The default `standard`
keeps the existing handcrafted features. The following example adds both
comparison representations and also records PPG features.

```bash
python main.py prepare --dataset hal --input data/raw/hal \
    --sensors eeg ppg --representations standard fourier wavelet \
    --window 20 --stride 5 --output data/hal-comparison

python main.py run --data data/hal-comparison --protocol subject-calibration \
    --target rest-high --modalities eeg --models rf logistic ridge \
    --representations fourier wavelet fusion \
    --personalization none blaug blc blcpred continual \
    --baseline-seconds 60 --calibration-seconds 20 40 60 \
    --output results/personalization

python main.py explore --data data/hal-comparison --target low-high \
    --representations wavelet --analysis ranking ablation --models ridge \
    --output results/wavelet-groups
```

For a short EEG-only comparison, add `--eeg-comparison` to `prepare` for
Fourier and wavelet features using 4 s windows every 2 s. Explicit options
override these defaults. The two representations share quality checks and
a 128 Hz sampling rate. `fourier` contains five Welch band powers and
`wavelet` contains six db4 energies per channel. `fusion` joins the two sets
without duplicating columns in the saved table. Compare sensors with
`--modalities eeg ppg eeg+ppg`. Non-EEG-only runs appear once per
personalization method. Use `inspect` to find families such as
`eeg_wavelet_d3`. Older tables need fresh preparation to add wavelet features.

| `--personalization` | Data used for each person |
|---|---|
| `none` (default) | Standard training pipeline without participant normalization |
| `blaug` | Append each feature's rest mean and standard deviation |
| `blc` | Centre and scale each feature by its rest statistics |
| `blcpred` | Predict normalization parameters from rest using source-only Ridge regression. Requires two or more source participants |
| `continual` | Initialize with rest, normalize each window using the preceding observations, then update |
| `personal` | Use the entire evaluation partition including future windows. Retrospective reference only, reported in `retrospective.csv` |

These methods also operate on non-EEG features. Requesting any rest-based
method reserves the first `--baseline-seconds` (default 30) of the first
rest recording **for all methods in that comparison**. Each person needs
at least two usable windows inside this prefix. With a 20 s window and
5 s stride, 30 s contains up to three windows. Increase the duration if
the initial data fail quality checks. Rejected windows still consume time.

Every window touching the reserved prefix is excluded from classification.
For rest versus high, labelled rest time starts after this prefix. The
high-workload budget is unchanged. Compare `none` in the same invocation
for a matched control. Zero-shot here means zero labelled target seconds.
A baseline method can still require unlabelled rest observations.

When holding out a task for people also in training, baseline methods use
independent recordings even for low versus high. The first rest supplies
source baseline statistics and the last rest supplies target statistics.
Use `none` alone for low versus high task transfer on single-rest datasets.
Single-person holdout can use one rest recording per participant.
Acquisition order may be unavailable across files. A baseline selected by
recording name can be from a later visit. Treat results as offline simulations.
See [method details and sources](FEATURE_EVIDENCE.md#comparison-representations-and-personalization).

## Calibration and feature exploration

```bash
python main.py run --data data/cog --protocol subject-calibration \
    --calibration-seconds 20 40 --target low-high --output results/personal

python main.py run --data data/universe --protocol task-calibration \
    --target rest-high --calibration-seconds 20 40 60 \
    --adaptation pooled individual --models logistic ridge --output results/adaptation

python main.py explore --data data/cog --modalities eeg ecg eeg+ecg \
    --analysis ranking univariate ablation top-k --top-k 5 10 20 \
    --model logistic --output results/features

python main.py explore --data data/hal --modalities ppg+red+spo2 \
    --personalization none blc --baseline-seconds 60 \
    --analysis ranking univariate ablation top-k --top-k 5 10 \
    --output results/hal_spo2
```

For HAL, `ppg+red` keeps the two single-channel feature sets. Add `+spo2`
to include the joint estimate, or use `--modalities spo2` alone. Check
`feature_rankings.csv` for `spo2_percent` and `summary.csv` for
`only-spo2_percent` and `without-spo2`. Ablation removes the whole `spo2`
family, including any rest statistics added by `blaug`.

Use `--features` with exact names or families printed by `inspect`.
Exploration includes a full-feature control, training-only participant-centred
F rankings, single-feature fits, leave-one-family-out fits and ranked subsets.
Treat the resulting comparisons as exploratory. Use independent evaluation
for a final model selected after examining these results.

Calibration is a retrospective simulation. Each budget (default 20 s) applies
per participant and class, across selected tasks. It must cover a window.
Reservation follows session and recording order, then within-recording time.
HAL uses its XDF clock. When acquisition order is unavailable, filename order
is a deterministic proxy. Count time in eligible intervals once before window
quality filtering. Reject windows crossing the cutoff and exclude the remaining
part of any touched digit-span run. Failed windows consume budget. The largest
budget fixes the test set for every refit and its zero-shot control. Both classes
must remain in every budget and in evaluation. Pooling uses one refit per task.
Individual adaptation adds only the scored person's calibration to the source.

## Read and reproduce results

Open `report.html` for comparisons, calibration curves and held-out task
tables. `summary.csv` averages tasks within each person and then people.
The primary metric is balanced accuracy with 2,000 participant bootstrap draws.
Calibration deltas are paired with the zero-shot score. `participant_metrics.csv`
contains confusion counts, accuracy, macro F1, AUROC, sensitivity and specificity.
Check `exclusions.csv` and missing-class statuses. The number of people governs
uncertainty even when windows overlap. Target labels represent experimental
conditions. Rest differences can reflect eye state, movement or task engagement.

`predictions.csv` labels margins and probabilities separately. `splits.json`
lists source and target baseline IDs separately from source, labelled calibration and test sample IDs. Exploration saves
`feature_rankings.csv`. `config.json` records settings, hashes and versions.
The summary contains the mean feature count, transformation, training and
prediction times in seconds, and paired differences in balanced accuracy.
`delta` subtracts the zero-labelled control, `personalization_delta` subtracts
`none` and `fourier_delta` subtracts `fourier`. Each comparison matches all
other settings, participant, task and fold. Blank differences indicate a
control or a missing matched comparator. The report separates retrospective
results. Detailed prediction and participant files retain the method names.

Repeat with the same subcommand, overriding flags after the JSON defaults.

```bash
python main.py run --config results/demo/config.json --output results/replay
```

Use `main.py` for arguments, `experiments.py` for matched comparisons, `datasets/` for readers and holdouts,
`preprocessing/` for feature equations, `trainer.py` for fitting and
`evaluator.py` for scoring. See [feature definitions](FEATURE_EVIDENCE.md).
Run `python -m pytest -q tests/test_experiments.py tests/test_personalization.py`
with pytest and the raw preparation requirements to check the CLI. The legacy
suite also needs `requirements.txt`. Its frozen EEGNet numerical reference was
generated with PyTorch 2.5.1. Use that version for the parity test.

## Earlier experiments

Existing `python main.py --config ...` and `prepare_datasets/prepare.py`
commands retain their original processing and model export. Use
`python -m pip install -r requirements.txt` for those experiments. Older
binary tables can supply low/high comparisons. New calibration requires
interval metadata from `prepare`. Avoid interpreting historical rest-referenced
features as a zero-reference condition.

### Earlier dataset preparation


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

| Dataset  | Default target                      | Modalities and limits                                                          |
| ---      | ---                                 | ---                                                                            |
| COG      | 0/2-back; MATB easy/difficult       | EEG. Its ECG channel is not PPG. Known duplicate participant IDs are excluded. |
| ds003838 | Span 5/13                           | Paired EEG/PPG; original feature equations and baseline handling               |
| UNIVE    | Easy/hard Lab tasks                 | EEG; optional task-relative EEG/PPG pairing                                    |
| HAL      | Level 0/2 n-back and spatial n-back | EEG, IR and red PPG; optional IMU                                              |
| STEW     | Rest/SIMKAP                         | EEG condition target, not measured low/high workload                           |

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

### Train and evaluate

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

Legacy modalities include `eeg`, `ppg` (IR for HAL), `spo2`, `dual_ppg`,
`eeg_ppg`, `imu` and `ppg_imu`. The three dual-wavelength configurations
(`dual_ppg`, `eeg_ppg`, `ppg_imu`) include shared SpO₂ columns as candidates.
HAL adds `spo2_percent` in both calibration modes and
`spo2_baseline_change_pp` (task minus the measured 60 s rest in percentage
points) with `--calibration rest`. The saved model's `fitted.selected_features`
lists the columns used after fold-specific ranking and selection.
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

### Results and inference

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

### Earlier EEG experiments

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

### Checkpoints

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

## Sharing the software

A standalone copy needs the source, configuration, requirements and examples
in this folder. The tests and checks contain synthetic references. Historical
checkpoint logs are optional. Exclude raw files, cached participant data,
results and virtual environments when distributing the code. The included
SHA256SUMS can be checked with `sha256sum -c SHA256SUMS`.
