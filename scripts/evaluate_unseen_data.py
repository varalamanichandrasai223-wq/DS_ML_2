
"""EcoTwin chronological unseen traffic data evaluation."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "datasets" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

VOLUME_COLUMNS = [
    f"V{i:02d}" for i in range(96)
]

SPLITS = {
    "train": 20,
    "validation": 5,
    "test": 5,
    "holdout": 6
}


# -------------------------------------------------
# Read daily Parquet files efficiently
# -------------------------------------------------

def load_split(split):

    files = sorted(
        (PROCESSED / split).glob("scats_*.parquet")
    )

    if len(files) != SPLITS[split]:

        raise ValueError(
            f"{split}: expected {SPLITS[split]} files, "
            f"found {len(files)}"
        )

    records = []

    for path in files:

        date = pd.to_datetime(
            path.stem.split("_")[-1],
            format="%Y%m%d"
        )

        frame = pd.read_parquet(
            path,
            columns=VOLUME_COLUMNS
        )

        values = frame.to_numpy(
            dtype=np.float64,
            na_value=np.nan
        )

        valid = (
            np.isfinite(values)
            & (values >= 0)
        )

        counts = valid.sum(axis=0)

        totals = np.where(
            valid,
            values,
            0
        ).sum(axis=0)

        means = np.divide(
            totals,
            counts,
            out=np.full(96, np.nan),
            where=counts > 0
        )

        day_type = (
            "weekday"
            if date.day_of_week < 5
            else "weekend"
        )

        for interval in range(96):

            records.append({
                "split": split,

                "date": date.strftime("%Y-%m-%d"),

                "day_type": day_type,

                "interval": interval,

                "time": (
                    f"{interval // 4:02d}:"
                    f"{(interval % 4) * 15:02d}"
                ),

                "observed_volume": means[interval],

                "valid_detectors": int(
                    counts[interval]
                ),

                "coverage_pct": (
                    100 * counts[interval] / len(frame)
                )
            })

        print(
            f"Loaded {split}: "
            f"{date.date()} | "
            f"Detectors: {len(frame):,}"
        )

    result = pd.DataFrame(records)

    if result["observed_volume"].isna().any():

        raise ValueError(
            f"{split}: interval without valid observations"
        )

    return result


# -------------------------------------------------
# Train only on November 1-20
# -------------------------------------------------

def fit_models(training):

    baseline = float(
        training["observed_volume"].mean()
    )

    profiles = (
        training.groupby(
            ["day_type", "interval"]
        )["observed_volume"]
        .mean()
        .rename("dynamic_prediction")
        .reset_index()
    )

    if len(profiles) != 192:

        raise ValueError(
            "Incomplete training profiles"
        )

    return baseline, profiles


# -------------------------------------------------
# Generate predictions
# -------------------------------------------------

def predict(data, baseline, profiles):

    result = data.merge(
        profiles,
        on=["day_type", "interval"],
        how="left",
        validate="many_to_one"
    )

    if result["dynamic_prediction"].isna().any():

        raise ValueError(
            "Missing dynamic prediction"
        )

    result["constant_prediction"] = baseline

    result["dynamic_error"] = (
        result["observed_volume"]
        - result["dynamic_prediction"]
    )

    result["constant_error"] = (
        result["observed_volume"]
        - result["constant_prediction"]
    )

    return result


# -------------------------------------------------
# Evaluation metrics
# -------------------------------------------------

def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    error = actual - predicted

    absolute_error = np.abs(error)

    squared_error = error ** 2

    denominator = float(
        np.abs(actual).sum()
    )

    total_variation = float(
        ((actual - actual.mean()) ** 2).sum()
    )

    return {
        "observations": len(actual),

        "mae": float(
            absolute_error.mean()
        ),

        "rmse": float(
            np.sqrt(squared_error.mean())
        ),

        "wape_pct": (
            100 * float(absolute_error.sum())
            / denominator
            if denominator > 0 else None
        ),

        "r2": (
            1 - float(squared_error.sum())
            / total_variation
            if total_variation > 0 else None
        ),

        "mean_prediction_bias": float(
            (predicted - actual).mean()
        )
    }


def evaluate(data):

    records = []

    for split in [
        "validation",
        "test",
        "holdout"
    ]:

        group = data[
            data["split"] == split
        ]

        for model in [
            "constant",
            "dynamic"
        ]:

            metrics = calculate_metrics(
                group["observed_volume"],
                group[f"{model}_prediction"]
            )

            records.append({
                "split": split,
                "model": model,
                **metrics
            })

    return pd.DataFrame(records)


# -------------------------------------------------
# Daily prediction performance
# -------------------------------------------------

def evaluate_daily(data):

    records = []

    for (split, date), group in data.groupby(
        ["split", "date"]
    ):

        for model in [
            "constant",
            "dynamic"
        ]:

            metrics = calculate_metrics(
                group["observed_volume"],
                group[f"{model}_prediction"]
            )

            records.append({
                "split": split,
                "date": date,
                "day_type": group["day_type"].iloc[0],
                "model": model,
                **metrics
            })

    return pd.DataFrame(records)


# -------------------------------------------------
# Scientific visualizations
# -------------------------------------------------

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Generated: {filename}")


def generate_figures(data, metrics, daily):

    splits = [
        "validation",
        "test",
        "holdout"
    ]

    # GRAPH 35-37:
    # Observed and predicted traffic profiles

    for index, split in enumerate(
        splits,
        start=35
    ):

        group = data[
            data["split"] == split
        ]

        plt.figure(figsize=(13, 6))

        for column, label in [
            ("observed_volume", "Observed"),
            ("dynamic_prediction", "Dynamic model"),
            ("constant_prediction", "Constant model")
        ]:

            profile = (
                group.groupby("interval")[column]
                .mean()
            )

            plt.plot(
                profile.index / 4,
                profile.values,
                linewidth=2,
                label=label
            )

        plt.xlabel("Hour of day")

        plt.ylabel(
            "Vehicles counted per detector per 15 min"
        )

        plt.title(
            f"EcoTwin - {split.title()} Predictions"
        )

        plt.xticks(range(0, 25, 2))
        plt.grid(alpha=0.25)
        plt.legend()

        save_figure(
            f"{index}_{split}_prediction.png"
        )

    # GRAPH 38-40:
    # Error metric comparisons

    for index, metric in enumerate(
        ["mae", "rmse", "wape_pct"],
        start=38
    ):

        x = np.arange(len(splits))

        width = 0.35

        plt.figure(figsize=(10, 6))

        for offset, model in [
            (-width / 2, "constant"),
            (width / 2, "dynamic")
        ]:

            values = [
                float(
                    metrics.loc[
                        (metrics["split"] == split)
                        & (metrics["model"] == model),
                        metric
                    ].iloc[0]
                )
                for split in splits
            ]

            plt.bar(
                x + offset,
                values,
                width,
                label=model.title()
            )

        plt.xticks(
            x,
            [s.title() for s in splits]
        )

        plt.ylabel(metric.upper())

        plt.title(
            f"EcoTwin - {metric.upper()} Comparison"
        )

        plt.legend()
        plt.grid(axis="y", alpha=0.2)

        save_figure(
            f"{index}_{metric}_comparison.png"
        )

    # GRAPH 41:
    # Daily prediction errors

    plt.figure(figsize=(13, 6))

    for model in [
        "constant",
        "dynamic"
    ]:

        group = daily[
            daily["model"] == model
        ].sort_values("date")

        plt.plot(
            group["date"],
            group["mae"],
            marker="o",
            label=model.title()
        )

    plt.xticks(rotation=45)
    plt.ylabel("Daily MAE")
    plt.title("EcoTwin - Unseen Daily Prediction Error")
    plt.legend()
    plt.grid(alpha=0.25)

    save_figure(
        "41_daily_prediction_error.png"
    )

    # GRAPH 42:
    # Actual versus predicted values

    actual = data["observed_volume"]

    predicted = data["dynamic_prediction"]

    maximum = max(
        float(actual.max()),
        float(predicted.max())
    )

    plt.figure(figsize=(8, 8))

    for split in splits:

        group = data[
            data["split"] == split
        ]

        plt.scatter(
            group["observed_volume"],
            group["dynamic_prediction"],
            alpha=0.4,
            s=15,
            label=split.title()
        )

    plt.plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
        label="Perfect prediction"
    )

    plt.xlabel("Observed mean detector volume")
    plt.ylabel("Predicted mean detector volume")
    plt.title("EcoTwin - Actual vs Predicted")
    plt.legend()
    plt.grid(alpha=0.2)

    save_figure(
        "42_actual_vs_predicted.png"
    )


# -------------------------------------------------
# Main evaluation
# -------------------------------------------------

def main():

    print("=" * 65)
    print("ECOTWIN - UNSEEN DATA EVALUATION")
    print("=" * 65)

    training = load_split("train")

    baseline, profiles = fit_models(training)

    print(
        f"\nTraining reference mean: "
        f"{baseline:.4f}"
    )

    profiles.to_csv(
        REPORTS / "evaluation_training_profiles.csv",
        index=False
    )

    predictions = []

    for split in [
        "validation",
        "test",
        "holdout"
    ]:

        observed = load_split(split)

        predictions.append(
            predict(
                observed,
                baseline,
                profiles
            )
        )

    data = pd.concat(
        predictions,
        ignore_index=True
    )

    metrics = evaluate(data)

    daily = evaluate_daily(data)

    data.to_csv(
        REPORTS / "unseen_predictions.csv",
        index=False
    )

    metrics.to_csv(
        REPORTS / "unseen_evaluation_metrics.csv",
        index=False
    )

    daily.to_csv(
        REPORTS / "unseen_daily_metrics.csv",
        index=False
    )

    summary = {}

    for split in [
        "validation",
        "test",
        "holdout"
    ]:

        constant = metrics.loc[
            (metrics["split"] == split)
            & (metrics["model"] == "constant")
        ].iloc[0].to_dict()

        dynamic = metrics.loc[
            (metrics["split"] == split)
            & (metrics["model"] == "dynamic")
        ].iloc[0].to_dict()

        baseline_mae = float(
            constant["mae"]
        )

        dynamic_mae = float(
            dynamic["mae"]
        )

        improvement = (
            100 * (baseline_mae - dynamic_mae)
            / baseline_mae
            if baseline_mae > 0 else None
        )

        summary[split] = {
            "constant": constant,

            "dynamic": dynamic,

            "mae_improvement_pct": improvement
        }

    output = {
        "training_days": 20,

        "validation_days": 5,

        "test_days": 5,

        "holdout_days": 6,

        "training_interval_records": len(training),

        "unseen_interval_records": len(data),

        "constant_reference_volume": baseline,

        "training_profiles": len(profiles),

        "evaluation_target":
            "Mean volume per valid detector per 15 minutes",

        "model_fitted_on_training_only": True,

        "imputation_applied": False,

        "physical_detector_mapping": False,

        "generated_figures": 8,

        "summary": summary
    }

    with (
        REPORTS / "unseen_evaluation_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            allow_nan=False
        )

    generate_figures(
        data,
        metrics,
        daily
    )

    print("\n" + "=" * 65)
    print("UNSEEN DATA EVALUATION RESULTS")
    print("=" * 65)

    print(
        metrics.to_string(index=False)
    )

    for split, result in summary.items():

        improvement = result[
            "mae_improvement_pct"
        ]

        if improvement is not None:

            print(
                f"{split.upper()} "
                f"MAE improvement: "
                f"{improvement:.2f}%"
            )

    print(
        "\nUnseen data evaluation completed."
    )


if __name__ == "__main__":
    main()
