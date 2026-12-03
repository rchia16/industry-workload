"""Small reproducible tables and plots; uncertainty resamples participants."""

import json
import numpy as np
import pandas as pd

from evaluator import participant_bootstrap, participant_metrics


def write_report(predictions, output, seed):
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics = participant_metrics(predictions)
    metrics.to_csv(output / "participant_task_metrics.csv", index=False)
    valid = metrics[metrics.status == "ok"]
    rows = []
    for dataset, group in valid.groupby("dataset"):
        people = group.groupby("subject")[["balanced_accuracy", "macro_f1", "roc_auc", "brier"]].mean()
        for metric in people:
            mean, low, high = participant_bootstrap(people[metric], seed)
            rows.append({"dataset": dataset, "metric": metric, "mean": mean,
                         "ci_low": low, "ci_high": high, "participants": len(people)})
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    (output / "report.json").write_text(json.dumps({
        "evaluation_unit": "participant",
        "task_aggregation": "mean within each participant before bootstrap",
        "bootstrap_iterations": 2000,
        "unscored_participant_task_rows": int((metrics.status != "ok").sum()),
        "windows": len(predictions),
    }, indent=2) + "\n")
    if rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        shown = [row for row in rows if row["metric"] == "balanced_accuracy"]
        fig, ax = plt.subplots(figsize=(6, 4))
        means = np.array([row["mean"] for row in shown])
        ax.bar([row["dataset"] for row in shown], means)
        intervals = [(index, row) for index, row in enumerate(shown) if np.isfinite(row["ci_low"])]
        if intervals:
            ax.errorbar([index for index, _ in intervals], [row["mean"] for _, row in intervals],
                        yerr=[[row["mean"]-row["ci_low"] for _, row in intervals],
                              [row["ci_high"]-row["mean"] for _, row in intervals]],
                        fmt="none", color="black")
        ax.axhline(.5, color="gray", linestyle="--")
        ax.set(ylabel="Participant mean balanced accuracy", ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(output / "balanced_accuracy.png", dpi=150)
        plt.close(fig)
