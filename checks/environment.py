"""Check the Torch environment and retain the complete result for each attempt."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess


PROBE = """
import importlib
import importlib.metadata
import json
import sys

packages = {
    "numpy": "numpy", "scipy": "scipy", "pandas": "pandas",
    "mne": "mne", "autoreject": "autoreject", "torch": "torch",
    "sklearn": "scikit-learn", "joblib": "joblib", "pyxdf": "pyxdf",
    "pytest": "pytest", "matplotlib": "matplotlib", "h5py": "h5py",
    "matio": "mat-io", "pyarrow": "pyarrow", "seaborn": "seaborn",
    "statsmodels": "statsmodels", "tabulate": "tabulate",
    "threadpoolctl": "threadpoolctl", "xgboost": "xgboost",
}
versions, failures = {}, {}
for module, distribution in packages.items():
    try:
        importlib.import_module(module)
        versions[distribution] = importlib.metadata.version(distribution)
    except Exception as error:
        failures[distribution] = f"{type(error).__name__}: {error}"
print(json.dumps({"python": sys.version, "versions": versions,
                  "import_failures": failures}, indent=2))
sys.exit(1 if failures else 0)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    output = Path(__file__).resolve().parents[1] / "checkpoints" / "environment"
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    command = ["singularity", "exec", str(args.container), "python", "-c", PROBE]
    report = {
        "started_at": started.isoformat(),
        "command": command,
        "shell_command": " ".join(shlex.quote(part) for part in command),
        "container": str(args.container),
    }
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True,
                                timeout=args.timeout, check=False)
        report.update(exit_code=result.returncode, stdout=result.stdout,
                      stderr=result.stderr)
    except subprocess.TimeoutExpired as error:
        def decoded(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        report.update(exit_code=124, stdout=decoded(error.stdout),
                      stderr=decoded(error.stderr), error="Container probe timed out")
    except OSError as error:
        report.update(exit_code=127, stdout="", stderr=str(error))

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["status"] = "passed" if report["exit_code"] == 0 else "failed"
    path = output / f"{started.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Environment checkpoint {report['status']}: {path}")
    if report["stderr"]:
        print(report["stderr"])
    if report["stdout"]:
        print(report["stdout"])
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
