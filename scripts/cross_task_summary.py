"""Summarize the fixed benchmark by dataset, contrast and held-out task."""

import json
import sys
from pathlib import Path

import pandas as pd

from evaluator import participant_bootstrap

BENCHMARKS = {
    "ds009191": ("published-cross-task", ("nback", "intelligence"), ("fnirs", "timing")),
    "universe": ("cross-task-subject", ("arithmetic", "n-back", "stroop", "sudoku"), ("eeg",)),
    "cog": ("cross-task-subject", ("n-back", "matb"), ("eeg",)),
    "ds003838": ("cross-subject", ("memory",), ("eeg",)),
}
LEGACY_DATASETS = ("ds009191", "cog", "ds003838")


def summarize(root, datasets=LEGACY_DATASETS):
    rows = []
    for dataset in datasets:
        protocol, tasks, modalities = BENCHMARKS[dataset]
        folder = root / dataset
        config_path = folder / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        score_path = folder / "participant_metrics.csv"
        scores = pd.read_csv(score_path) if score_path.is_file() else None
        for contrast in ("low-high", "rest-high"):
            for task in tasks:
                for modality in modalities:
                    row = dict(
                        dataset=dataset, protocol=protocol, contrast=contrast, modality=modality,
                        source_task=" + ".join(other for other in tasks if other != task) or task,
                        held_out_task=task if len(tasks) > 1 else "",
                        evaluation_task=task, evaluation_split=config.get("evaluation_split"),
                        window_seconds=config.get("window", 8),
                        partial_run=config.get("partial_run", True), status="unavailable",
                        participants=0, windows=0, balanced_accuracy=None, ci_low=None, ci_high=None,
                    )
                    if scores is not None:
                        eligible = scores[
                            scores.target.eq(contrast) & scores.task.eq(task)
                            & scores.modality.eq(modality) & scores.status.eq("ok")
                        ]
                        if not eligible.empty:
                            people = eligible.groupby("subject").balanced_accuracy.mean()
                            mean, low, high = participant_bootstrap(people, config["seed"])
                            row.update(status="ok", participants=len(people), windows=int(eligible.windows.sum()),
                                       balanced_accuracy=mean, ci_low=low, ci_high=high)
                    rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "comparison.csv", index=False)
    return frame.status.eq("ok").all()


if __name__ == "__main__":
    raise SystemExit(0 if summarize(Path(sys.argv[1]), sys.argv[2:] or LEGACY_DATASETS) else 1)
