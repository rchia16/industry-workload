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
            rows.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "mean": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "participants": len(people),
                }
            )
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    (output / "report.json").write_text(
        json.dumps(
            {
                "evaluation_unit": "participant",
                "task_aggregation": "mean within each participant before bootstrap",
                "bootstrap_iterations": 2000,
                "unscored_participant_task_rows": int((metrics.status != "ok").sum()),
                "windows": len(predictions),
            },
            indent=2,
        )
        + "\n"
    )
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
            ax.errorbar(
                [index for index, _ in intervals],
                [row["mean"] for _, row in intervals],
                yerr=[
                    [row["mean"] - row["ci_low"] for _, row in intervals],
                    [row["ci_high"] - row["mean"] for _, row in intervals],
                ],
                fmt="none",
                color="black",
            )
        ax.axhline(0.5, color="gray", linestyle="--")
        ax.set(ylabel="Participant mean balanced accuracy", ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(output / "balanced_accuracy.png", dpi=150)
        plt.close(fig)


METRICS = ["balanced_accuracy", "accuracy", "macro_f1", "roc_auc", "sensitivity", "specificity"]
GROUPS = [
    "target",
    "protocol",
    "modality",
    "representation",
    "personalization",
    "model",
    "subset",
    "adaptation",
    "seconds",
]
COSTS = ["feature_count", "transform_seconds", "training_seconds", "prediction_seconds"]


def append_csv(frame, path):
    frame.to_csv(path, index=False, mode="a", header=not path.exists())


def paired_scores(valid):
    """Match on person, task and outer fold before averaging any scores."""
    valid = valid.copy()
    keys = GROUPS + ["subject", "task", "fold"]
    for col, control, omit, name in (
        ("adaptation", "zero-shot", ["adaptation", "seconds"], "delta"),
        ("personalization", "none", ["personalization"], "personalization_delta"),
        ("representation", "fourier", ["representation"], "fourier_delta"),
    ):
        pair = [k for k in keys if k not in omit]
        base = valid.loc[valid[col].eq(control), pair + ["balanced_accuracy"]]
        valid = valid.merge(
            base.rename(columns={"balanced_accuracy": "control"}), on=pair, how="left", validate="m:1"
        )
        valid[name] = (valid.balanced_accuracy - valid.pop("control")).where(valid[col].ne(control))
    return valid


def experiment_report(output, metrics, exclusions, seed):
    from html import escape

    pd.DataFrame(exclusions).reindex(columns=GROUPS + ["fold", "subject", "reason"]).to_csv(
        output / "exclusions.csv", index=False
    )
    scores = pd.DataFrame(metrics)
    if scores.empty:
        return
    scores.to_csv(output / "participant_metrics.csv", index=False)
    valid = scores[scores.status.eq("ok")]
    if valid.empty:
        return
    # Each person gets one vote, even with multiple tasks or overlapping windows.
    valid = paired_scores(valid)
    deltas = ["delta", "personalization_delta", "fourier_delta"]
    people = valid.groupby(GROUPS + ["subject"], as_index=False)[METRICS + deltas].mean()
    costs = valid.drop_duplicates(GROUPS + ["split"]).groupby(GROUPS)[COSTS].mean()
    rows = []
    for key, block in people.groupby(GROUPS):
        row = dict(zip(GROUPS, key))
        row.update(participants=len(block), **block[METRICS].mean().to_dict(), **costs.loc[key].to_dict())
        _, row["ci_low"], row["ci_high"] = participant_bootstrap(block.balanced_accuracy, seed)
        for name in deltas:
            count = "paired_participants" if name == "delta" else name + "_participants"
            row[count] = block[name].notna().sum()
            row[name], row[name + "_low"], row[name + "_high"] = participant_bootstrap(block[name], seed)
        rows.append(row)
    summary = pd.DataFrame(rows)
    reference = summary[summary.personalization.eq("personal")]
    summary = summary[summary.personalization.ne("personal")]
    summary.to_csv(output / "summary.csv", index=False)
    if not reference.empty:
        reference.to_csv(output / "retrospective.csv", index=False)
    valid = valid[valid.personalization.ne("personal")]
    config = json.loads((output / "config.json").read_text())
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
    <title>Workload experiments</title><style>
    body{font:15px system-ui;margin:3%;color:#15364a}h1,h2{color:#114e53}
    table{border-collapse:collapse;font-size:14px}th,td{padding:6px;border:1px solid #dae4ec}
    th{background:#eaf3f2;position:sticky;top:0}tr:nth-child(even){background:#f5f8fa}
    .scroll{overflow:auto;max-height:68vh}td{font-variant-numeric:tabular-nums;white-space:nowrap}
    svg{display:block}small{color:#365465}summary{cursor:pointer;margin:1em 0}
    h2{margin-top:1.6em}p{max-width:78ch}
    </style><h1>Mental workload experiments</h1>""",
        f"<p>{escape(config['dataset'])} / {escape(config['protocol'])} / {config['window']} s windows</p>",
        (
            "<p>Each participant has equal weight. Intervals use a 95% participant bootstrap. "
            "Each difference subtracts the named control on matched participants and tasks. "
            "Positive differences favour the row. Calibration is simulated retrospectively.</p>"
        ),
        f"<p>{len(exclusions)} exclusions, {scores.status.ne('ok').sum()} unscored participant/task rows. See exclusions.csv and participant_metrics.csv for coverage.</p>",
    ]
    if set(config["personalization"]) - {"personal", "none"}:
        parts.append(
            f"<p>All arms exclude the initial {config['baseline_seconds']:g} seconds of reserved rest per participant and side. Zero-shot means zero labelled target seconds.</p>"
        )
    if "continual" in config["personalization"] and config["dataset"] != "hal":
        parts.append(
            "<p>Continual normalization uses session and recording name order as a proxy for acquisition order.</p>"
        )
    if config["partial_run"]:
        parts.append("<strong>Partial run or synthetic example. Check cohort coverage.</strong>")
    if config["feature_version"] != "window_v2":
        parts.append(
            "<p>Legacy binary table. Check the preparation settings for prior baseline calibration.</p>"
        )
    if config.get("unive_pairing") == "task-relative":
        parts.append("<p>UNIVERSE uses assumed task-relative device alignment.</p>")

    def table(frame):
        html = frame.to_html(index=False, border=0, na_rep="—", float_format=lambda x: f"{x:.3f}")
        return '<div class="scroll">' + html + "</div>"

    def overview(frame):
        keys = [k for k in GROUPS if k != "protocol" and (k != "subset" or frame.subset.ne("all").any())]
        metrics = ["participants", "balanced_accuracy", "ci_low", "ci_high"]
        differences = {
            "delta": "vs zero-shot",
            "personalization_delta": "vs none",
            "fourier_delta": "vs Fourier",
        }
        fields = keys + metrics + [k for k in differences if frame[k].notna().any()]
        return table(frame[fields].rename(columns={**differences, "balanced_accuracy": "balanced accuracy"}))

    full = summary[summary.subset.eq("all")]
    if not full.empty:
        parts.append("<h2>Classifier and sensor comparison</h2>")
        parts.append(overview(full))
        parts.append(
            "<details><summary>All metrics, paired intervals and mean timings in seconds</summary>"
            + table(full)
            + "</details>"
        )
    if not reference.empty:
        parts.append(
            "<h2>Retrospective reference only</h2><p>Personal normalization uses future target windows. Excluded from deployment comparisons.</p>"
        )
        parts.append(overview(reference))
    if not full.empty and config["protocol"].endswith("calibration"):
        parts.append(
            "<h2>Calibration curves</h2><small>Labelled seconds per class versus balanced accuracy (0–1)</small>"
        )
        for key, block in full.groupby(["target", "modality", "representation", "personalization", "model"]):
            parts.append("<p>" + escape(" / ".join(key)) + "</p>")
            start = block[block.adaptation.eq("zero-shot")]
            for arm, group in block[block.seconds.gt(0)].groupby("adaptation"):
                points = pd.concat([start, group]).sort_values("seconds")
                x = 20 + 320 * points.seconds / points.seconds.max()
                y = 108 - 100 * points.balanced_accuracy
                line = " ".join(f"{a},{b}" for a, b in zip(x, y))
                parts.append(
                    f'{escape(arm)}<svg width="370" height="135"><path d="M20 58H340" stroke="#ccc"/>'
                    f'<polyline fill="none" stroke="teal" stroke-width="2" points="{line}"/>'
                )
                for a, b, s in zip(x, y, points.seconds):
                    parts.append(f'<circle cx="{a}" cy="{b}" r="3"/><text x="{a - 8}" y="128">{s:g}</text>')
                parts.append("</svg>")
    if not full.empty and "task" in config["protocol"]:
        parts.append(
            "<h2>Task transfer</h2><p>Each column holds out one task. All other selected tasks supply the source data.</p>"
        )
        matrix = valid[valid.subset.eq("all")].pivot_table(
            index=GROUPS, columns="task", values="balanced_accuracy"
        )
        parts.append(table(matrix.reset_index()))
    if config["command"] == "explore" and not summary.empty:
        parts.append("<h2>Exploratory comparisons</h2>")
        parts.append(overview(summary[summary.subset.ne("all")]))
        ranks = pd.read_csv(output / "feature_rankings.csv")
        ranks = ranks[ranks.personalization.ne("personal")]
        mean = ranks.groupby(
            ["target", "modality", "representation", "personalization", "adaptation", "seconds", "feature"],
            as_index=False,
        )["rank"].mean()
        parts.append("<h2>Mean training rank</h2>" + table(mean.sort_values("rank")))
    parts.append("</html>")
    (output / "report.html").write_text("\n".join(parts), encoding="utf-8")
    print(full[GROUPS + ["participants", "balanced_accuracy"]].to_string(index=False))


def save_settings(data, schema, args):
    import hashlib
    from importlib.metadata import version

    output = args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty results directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    params = schema.get("parameters", {})
    path = args.data / "features.csv" if args.data.is_dir() else args.data
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    config.update(
        dataset=data.dataset.iloc[0],
        window=float(data.duration.iloc[0]),
        feature_version=schema["feature_version"],
        input_sha256=digest,
        schema_sha256=hashlib.sha256(path.with_suffix(".json").read_bytes()).hexdigest(),
        packages={p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy")},
        unive_pairing=params.get("unive_pairing"),
        partial_run=bool(
            args.subjects
            or args.max_folds
            or params.get("subjects")
            or params.get("partial_run")
            or params.get("synthetic")
            or any(count["prepared"] < count["expected"]
                   for count in schema.get("published_split_coverage", {}).values())
        ),
    )
    (output / "config.json").write_text(json.dumps(config, default=str, indent=2))
