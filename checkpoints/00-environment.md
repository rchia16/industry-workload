# Checkpoint 00: Torch environment

Status: **passed outside the execution sandbox**.

## Successful retry

The user confirmed the container worked in their shell. On retry, the same
probe passed when executed outside the agent filesystem/security sandbox.
The sandboxed attempt still failed. No container additions or host runtime
repairs were necessary. The earlier diagnosis below describes the restricted
execution environment, not a broken container installation.

Successful report: `environment/20261203T061812549990Z.json`.
Python 3.11.10, Torch 2.5.1+cu121, MNE 1.9.0, NumPy 2.3.0,
SciPy 1.16.3, scikit-learn 1.7.2, pyxdf 1.17.0 and all other probed
dependencies imported successfully. Original baseline tests are the next gate.

## Failure

The initial implementation attempt used:

```bash
singularity exec /data/raqchia/containers/torch.sif \
    python -c 'import sys; print(sys.version)'
```

Singularity CE 4.2.2 exited with status 255 before Python started:

```text
INFO:    Mounting image with FUSE.
fuse: device not found, try 'modprobe fuse' first
WARNING: squashfuse mount failed, falling back to extraction
INFO:    Converting SIF file to temporary sandbox...
FATAL:   while preparing image: extraction failed:
root filesystem extraction failed: extract command failed:
ERROR  : No setuid installation found, for unprivileged installation use:
./mconfig --without-suid
```

`singularity buildcfg` identifies version 4.2.2, installed under
`/usr/local/singularityce-4.2.2`, with `SINGULARITY_SUID_INSTALL=1`.
`/dev/fuse` is absent in this execution environment.

## Initial diagnosis (superseded by successful retry)

This is a **host/runtime failure**, not a verified missing Torch-image package.
No Python package additions can yet be specified because Python cannot start.

The runtime administrator needs to provide a working Singularity execution path
in this environment: permitted FUSE support and device access, or a supported
non-FUSE execution configuration. The extraction fallback's setuid installation
error also needs diagnosis; changing build flags alone is not a verified fix.
Do not alter the shared image or host security configuration automatically.

If execution moves to a host where this container already works, run the same
probe there before resuming. Once Python starts, the retained probe checks
scientific dependencies and records exact import errors and installed versions.
Any needed package additions must then be documented before proceeding.

## Work retained

- Standard-library environment probe and per-attempt JSON output.
- Accepted package scope and long-window requirements in the README.
- Source inventory with content hashes and working-tree status.
- Initial runtime failure and the repeatable retry command.

No scientific code has been migrated, no algorithms changed, no model training
run, and no scientific tests passed. The directory is not ready for delivery as
a completed repository.

## Retry and resume

```bash
cd /home/raqchia/projects/eeg-mwl/industry-workload
python3 checks/environment.py --container /data/raqchia/containers/torch.sif
```

The implementation session retried this probe once. It failed with the same
runtime errors and container exit status 255; the launcher returned status 1.
The full result is retained in
`environment/20261203T060122207366Z.json`.
Remain paused until the runtime is repaired. After repair, retry
the probe first; if dependencies fail, document required additions and remain
at this checkpoint until the probe passes.

Then continue in order:

1. Baseline: run relevant original tests and capture deterministic reference
   features, predictions and source hashes.
2. Migration: move dataset reading and shared preprocessing; verify parity.
3. Training: consolidate fitting, evaluation and leakage-safe split definitions.
4. Long windows: add duration/stride support, feasibility and evidence-based
   feature gates with synthetic and available real-data checks.
5. HAL: add offline EEG, synchronized fusion and matched modality checks.
6. Delivery: verify end-to-end inference and execution after relocation.

Preserve reports at every checkpoint. Stop at any required failed check and
record limitations. Do not substitute the host scientific environment or claim
unrun full benchmarks as validated.
