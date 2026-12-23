#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python_bin=${BENCHMARK_PYTHON:-python3.11}
output=${BENCHMARK_OUTPUT:-/projects/BLVMob/industry-workload/results/cross-task-benchmark}
fnirs_input=${BENCHMARK_FNIRS_INPUT:-/projects/BLVMob/industry-workload/data/ds009191-raw}
cog_input=${BENCHMARK_COG_INPUT:-/projects/BLVMob/opensource/cog-bci}
digit_input=${BENCHMARK_DIGIT_INPUT:-/projects/BLVMob/opensource/ds003838}
dry_run=false
include_fnirs=false
fold_jobs=1
profile=full
fnirs_subjects=()
cog_subjects=()
digit_subjects=()
while (($#)); do
    case "$1" in
        --dry-run) dry_run=true ;;
        --with-fnirs) include_fnirs=true ;;
        --fold-jobs)
            if [[ ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then
                printf '%s\n' '--fold-jobs requires a positive integer' >&2
                exit 2
            fi
            fold_jobs=$2
            shift
            ;;
        --pilot)
            profile=pilot
            fnirs_subjects=(--subjects sub-000af87d sub-01088fcf sub-04c27da7 sub-0b0ce980)
            cog_subjects=(--subjects sub-01 sub-02 sub-03)
            digit_subjects=(--subjects sub-032 sub-033 sub-034)
            ;;
        --help) printf 'Usage: %s [--dry-run] [--pilot] [--with-fnirs] [--fold-jobs N]\n' "$0"; exit 0 ;;
        *) printf 'Unknown option %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done

prepared="$output/prepared/$profile"
if "$dry_run"; then
    run_dir="$output/runs/PREVIEW"
else
    "$python_bin" -c 'import h5py, mne, pandas, pyarrow, sklearn'
    mkdir -p -- "$output/runs" "$prepared"
    exec {preparation_lock}>"$prepared/.lock"
    flock "$preparation_lock"
    run_dir=$(mktemp -d "$output/runs/$(date -u +%Y%m%dT%H%M%SZ)-$profile.XXXXXX")
fi
eeg_features=(--features eeg_frontal_theta_db eeg_posterior_alpha_db eeg_frontal_theta_posterior_alpha_db)

execute() {
    if "$dry_run"; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

benchmark() {
    local dataset=$1 input=$2 sensor=$3 protocol=$4
    shift 4
    local table="$prepared/$dataset"
    local -a features=() evaluation=("$python_bin")
    if [[ $sensor == eeg ]]; then
        features=("${eeg_features[@]}" --fold-jobs "$fold_jobs")
        if ((fold_jobs > 1)); then
            evaluation=(env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 "$python_bin")
        fi
    fi
    execute "$python_bin" main.py prepare --dataset "$dataset" --input "$input" \
        --output "$table" --window 8 --stride 8 --sensors "$sensor" "$@" &&
    execute "$python_bin" main.py inspect --data "$table" &&
    execute "${evaluation[@]}" main.py run --data "$table" --protocol "$protocol" \
        --target low-high rest-high --modalities "$sensor" --models logistic --seed 42 \
        --output "$run_dir/$dataset" "${features[@]}"
}

benchmark_datasets=()
record_run() {
    local dataset=$1
    benchmark_datasets+=("$dataset")
    if "$dry_run"; then
        benchmark "$@"
    else
        benchmark "$@" > "$run_dir/$dataset.log" 2>&1
    fi
}

status=0
if "$include_fnirs"; then
    record_run ds009191 "$fnirs_input" fnirs published-cross-task --tasks nback intelligence \
        --include-task-rest "${fnirs_subjects[@]}" || status=1
fi
universe_input=${BENCHMARK_UNIVERSE_INPUT:-/projects/BLVMob/opensource/UNIVE}
record_run universe "$universe_input" eeg cross-task-subject \
    --tasks arithmetic n-back stroop sudoku || status=1
record_run cog "$cog_input" eeg cross-task-subject --tasks n-back matb "${cog_subjects[@]}" || status=1
record_run ds003838 "$digit_input" eeg cross-subject "${digit_subjects[@]}" || status=1
execute "$python_bin" -m scripts.cross_task_summary "$run_dir" "${benchmark_datasets[@]}" || status=1
printf 'Benchmark output %s\n' "$run_dir"
exit "$status"
