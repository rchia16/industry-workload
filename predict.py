"""Predict prepared windows using a trusted saved model artifact."""

import argparse
from pathlib import Path

import joblib

from datasets.dataset import load_table
from evaluator import predict_ds003838_probabilities, smooth_probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", choices=("cog", "stew"), default="cog",
                        help="Source dataset for historical epoch-model replay")
    args = parser.parse_args()
    artifact = joblib.load(args.model)
    if "feature_order" in artifact:
        from datasets.cog import load_epoch_windows
        data = load_epoch_windows(args.input, args.output.parent / "epoch_cache", args.dataset)
        values = data[artifact["feature_order"]].to_numpy()
        result = data.drop(columns=artifact["feature_order"]).copy()
        if "members" in artifact:
            for name, model in artifact["members"].items():
                result["p_" + name] = model.predict_proba(values)[:, 1]
            result["probability"] = (result.p_nback + result.p_matb)/2
        else:
            result["probability"] = artifact["classifier"].predict_proba(values)[:, 1]
        result["prediction"] = (result.probability >= .5).astype(int)
        if artifact["config"].get("smoothing_seconds"):
            result["shift"] = 2.
            result = smooth_probabilities(result, artifact["config"]["smoothing_seconds"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        return
    data, schema = load_table(args.input)
    if schema["feature_version"] != artifact["feature_version"]:
        raise ValueError("Model/input feature versions differ")
    data = data[data.duration.eq(artifact["duration"])].reset_index(drop=True)
    if data.empty:
        raise ValueError("No input windows match the saved model duration")
    columns = artifact["config"]["feature_columns"]
    if set(columns) - set(schema["features"]):
        raise ValueError("Model feature definitions missing from input")
    result = data.drop(columns=schema["features"]).copy()
    result["probability"] = predict_ds003838_probabilities(data, artifact["fitted"])[:, 1]
    result["prediction"] = (result.probability >= .5).astype(int)
    if artifact["config"].get("smoothing_seconds"):
        result = smooth_probabilities(result, artifact["config"]["smoothing_seconds"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
