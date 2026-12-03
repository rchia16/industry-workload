# Migration map

The parent repository is unchanged. Source hashes record its current working
files, including uncommitted changes, rather than only Git HEAD.

| Original responsibility | Standalone location |
|---|---|
| Large preprocess.py with all readers and cleaning | datasets/cog.py, unive.py, stew.py; preprocessing/eeg.py |
| digitalsignalprocessing.py | preprocessing/dsp.py, numerical operations preserved |
| Dataset-specific benchmarks and training inside plotting scripts | main.py, trainer.py, evaluator.py, reporting.py |
| ds003838 event alignment and ROI/long features | datasets/ds003838.py, ds003838_long.py, reference equations preserved |
| COG/STEW epoch power cache | preprocessing/epoch_features.py, original FFT and order preserved |
| COG specialists and source-only COG/STEW transfer | Reproduction configurations in main.py |
| UNIVE PPG archive discovery | datasets/unive_ppg.py; legacy features omitted from shared path |
| HAL markers and streams | datasets/hal_markers.py, hal.py |
| Original bounded PPG filtering/calibration | preprocessing/ppg_reference.py, reference calculations preserved |
| HAL motion | preprocessing/motion.py; shared duration normalization is a new adaptation |
| Multiple inference scripts | predict.py for new artifacts and migrated epoch artifacts |
| Regression, extra datasets, one-off figures, MATLAB | Excluded |

## Deliberate new behaviour

The shared feature path is versioned separately. It uses named-channel Welch
EEG powers and conservative PRV duration gates. HAL EEG and synchronized
fusion are new. UNIVE pairing requires explicit task-relative alignment.
Calibrated and uncalibrated tables are separate. Unsupported combinations fail.

ds003838 reference equations retain their original numerical behaviour; the
new preparation command uses quarter-window strides. Original 50% stride
constants remain in the reference module and retained tests.

EEGNet architecture/state keys are preserved. New training consumes prepared
voltage arrays with gradient-training-only normalization. Scores are not
claimed identical to the original epoch-based sampling/adaptation benchmark.

## Verification and exclusions

Golden checks cover ds003838 features, reference PPG filter/calibration,
original classifier probabilities, COG epoch powers and specialist
probabilities, and EEGNet forward outputs.

Two original analysis tests were already failing. The ds007554 workflow is
outside the selected scope; exploratory data_analysis.py reporting is replaced
by explicit participant-level reporting. Those failures were recorded, not
silently changed to passes.

No original source files were deleted. The package omits obsolete entry
points, regression trainers, unused readers, pass-through exports, duplicated
signal readers and bulk generated artifacts.
