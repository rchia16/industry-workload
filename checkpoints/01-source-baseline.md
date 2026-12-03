# Checkpoint 01: original source baseline

Status: **baseline captured; full original suite is not green**.

The Torch container works when launched outside the agent sandbox.
No container changes are needed. Scientific migration has not started.

## Command and result

Run from the original repository, outside the execution sandbox:

```bash
singularity exec /data/raqchia/containers/torch.sif \
    python -m pytest -q tests
```

Exit status: 1.
Result: **281 passed, 2 failed, 1 skipped**, 64 warnings, 150.48 seconds.

The skipped test's reason was not included by this command; do not interpret
the skip as a passed check.

An additional `--maxfail=1` run reproduced the first failure:
53 passed, 1 failed, 12 warnings, 18.61 seconds.

## Existing failures

1. `tests/test_data_analysis.py::test_statistics_and_plots_are_separate_for_each_task`
   expects 14 omnibus rows but receives 4. The synthetic fixture supplies
   dB-valued power columns, while the current default `PLOT_METRICS` includes
   five linear-power columns that the fixture does not supply. The function
   filters missing metrics, leaving two metrics across two tasks.
2. `tests/test_ds007554_analysis.py::test_regressions_use_subject_means_and_split_task_figures`
   looks for a regression row named `frontal_theta_db`; the generated table
   has no such row and `.iloc[0]` raises `IndexError`. This is in the ds007554
   exploratory workflow, which is outside the selected package dataset scope.

These failures precede the refactor. Do not change algorithms merely to force
the original suite to pass. During migration, align retained test fixtures
with the intended feature interfaces and explicitly omit tests for excluded
workflows. Do not claim the original suite passed.

## Resumption

The environment gate is cleared. The baseline checkpoint must account for
these two existing failures before declaring any migrated suite green.
Keep original files intact and preserve the baseline comparison.

Dependencies resolved by the container include packages under both its
`/opt/conda` environment and the user's mounted Python site directory
(`/home/raqchia/.local/lib/python3.11/site-packages`, visible in test tracebacks).
The successful environment report therefore describes this effective runtime;
it does not establish that the image alone contains every dependency.
Record this distinction in the final reproducibility documentation.
