"""Run one or all package checkpoints in Torch, retaining stdout and status."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--stage", choices=("core", "hal", "hal_real", "end_to_end", "all"), default="all")
    parser.add_argument("--hal-root", type=Path)
    parser.add_argument("--subject")
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tests = {"core": ["tests/test_core.py", "tests/test_ds003838_reference.py", "tests/test_eegnet.py"],
             "hal": ["tests/test_hal.py"], "end_to_end": ["tests/test_end_to_end.py"]}
    if args.stage == "hal_real" and not all((args.hal_root, args.subject, args.work_dir)):
        parser.error("hal_real requires --hal-root, --subject and --work-dir")
    for stage in tests if args.stage == "all" else [args.stage]:
        started = datetime.now(timezone.utc)
        if stage == "hal_real":
            command = ["singularity", "exec", args.container, "python",
                       "prepare_datasets/prepare.py", "--dataset", "hal",
                       "--input", str(args.hal_root.resolve()), "--subjects", args.subject,
                       "--max-recordings", "2", "--output", str(args.work_dir.resolve() / "features.csv"),
                       "--durations", "20", "60", "120"]
        else:
            command = ["singularity", "exec", args.container, "python", "-m", "pytest",
                       "-q", "-rs", *tests[stage]]
        result = subprocess.run(command, cwd=str(root), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, universal_newlines=True)
        path = root / "checkpoints" / (started.strftime("%Y%m%dT%H%M%SZ") + "_" + stage + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "stage": stage, "command": command, "started_at": started.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "exit_code": result.returncode, "output": result.stdout,
            "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in root.rglob("*.py") if "__pycache__" not in str(p)},
        }
        if stage == "hal_real" and result.returncode == 0:
            with (args.work_dir / "features.feasibility.csv").open() as stream:
                report["retained_windows"] = list(csv.DictReader(stream))
            with (args.work_dir / "features.cohorts.csv").open() as stream:
                report["duration_cohorts"] = list(csv.DictReader(stream))
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(result.stdout)
        print("Report: " + str(path))
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
