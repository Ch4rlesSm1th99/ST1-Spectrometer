
"""
ST1 Spectrometer: diagnostic and model-performance figures.

Normal usage:
    python software/plot_results.py

Synthetic plotting test:
    python software/plot_results.py --demo

Optional raw measurement / calibration comparison:
    python software/plot_results.py --example-sample-id OJ_050_01

Real outputs:
    report/figures/

Synthetic demonstration outputs:
    report/figures/synthetic_demo/

The --demo figures are NOT experimental results.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

CHANNELS = (
    "f1", "f2", "fz", "f3", "f4", "f5",
    "fy", "fxl", "f6", "f7", "f8", "nir"
)

FEATURE_SETS = ("transmission", "scattering", "combined")
MODES = ("transmission", "scattering")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate ST1 spectrometer report figures."
    )
    parser.add_argument(
        "--metrics", type=Path,
        default=ROOT / "models/model_metrics.csv"
    )
    parser.add_argument(
        "--predictions", type=Path,
        default=ROOT / "models/test_predictions.csv"
    )
    parser.add_argument(
        "--features", type=Path,
        default=ROOT / "experiments/processed/features.csv"
    )
    parser.add_argument(
        "--qc", type=Path,
        default=ROOT / "experiments/processed/feature_qc.csv"
    )
    parser.add_argument(
        "--run-manifest", type=Path,
        default=ROOT / "experiments/metadata/run_manifest.csv"
    )
    parser.add_argument(
        "--example-sample-id",
        type=str, default=None,
        help="Plot one real sample with matching dark/water runs."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Use synthetic demonstration data; no real files needed."
    )
    return parser.parse_args()


def load_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    df = pd.read_csv(path)

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} missing columns: {sorted(missing)}"
        )

    return df


def save_figure(fig, output_dir, filename, demo=False):
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    if demo:
        fig.text(
            0.50, 0.50,
            "SYNTHETIC DEMO - NOT REAL RESULTS",
            ha="center", va="center",
            rotation=25, fontsize=21,
            alpha=0.12, weight="bold"
        )

    destination = output_dir / filename
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {destination.name}")


def plot_model_comparison(metrics, output_dir, demo):
    required = (
        "feature_set",
        "classification_accuracy",
        "regression_mae",
    )
    if any(col not in metrics for col in required):
        raise ValueError("Model metrics are missing required columns.")

    table = metrics.set_index("feature_set")

    if not set(FEATURE_SETS).issubset(table.index):
        raise ValueError("Not all three feature sets are present.")

    table = table.loc[list(FEATURE_SETS)]

    accuracy = pd.to_numeric(
        table["classification_accuracy"], errors="coerce"
    )
    mae = pd.to_numeric(
        table["regression_mae"], errors="coerce"
    )

    if accuracy.isna().any() or mae.isna().any():
        raise ValueError("Invalid numerical model metrics.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    names = ["Transmission", "Scattering", "Combined"]

    bars = axes[0].bar(names, accuracy.to_numpy())
    axes[0].set(
        title="Juice classification",
        ylabel="Held-out accuracy",
        ylim=(0, 1.05),
    )

    for bar, value in zip(bars, accuracy):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{value:.1%}",
            ha="center", fontsize=9
        )

    bars = axes[1].bar(names, mae.to_numpy())
    axes[1].set(
        title="Concentration regression",
        ylabel="Held-out MAE (percentage points)",
    )

    axes[1].set_ylim(0, max(1, mae.max() * 1.20))

    for bar, value in zip(bars, mae):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(0.1, mae.max() * 0.025),
            f"{value:.2f}",
            ha="center", fontsize=9
        )

    for ax in axes:
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    fig.suptitle("Comparison of optical feature sets")

    save_figure(
        fig, output_dir, "model_comparison.png", demo
    )


def plot_confusion_matrices(predictions, output_dir, demo):
    classes = sorted(
        set(predictions["true_juice_type"].astype(str))
        | set(predictions["predicted_juice_type"].astype(str))
    )

    class_index = {
        label: index for index, label in enumerate(classes)
    }

    for feature_set in FEATURE_SETS:
        subset = predictions.loc[
            predictions["feature_set"] == feature_set
        ]

        if subset.empty:
            raise ValueError(
                f"No predictions for feature set: {feature_set}"
            )

        matrix = np.zeros(
            (len(classes), len(classes)), dtype=int
        )

        for _, row in subset.iterrows():
            true_i = class_index[str(row["true_juice_type"])]
            pred_i = class_index[str(row["predicted_juice_type"])]
            matrix[true_i, pred_i] += 1

        size = max(6, 0.65 * len(classes) + 3)
        fig, ax = plt.subplots(figsize=(size, size))

        image = ax.imshow(matrix, cmap="Blues")

        ax.set_xticks(range(len(classes)), labels=classes)
        ax.set_yticks(range(len(classes)), labels=classes)

        plt.setp(
            ax.get_xticklabels(),
            rotation=45, ha="right", rotation_mode="anchor"
        )

        ax.set(
            xlabel="Predicted juice",
            ylabel="True juice",
            title=f"Confusion matrix - {feature_set}"
        )

        for i in range(len(classes)):
            for j in range(len(classes)):
                value = matrix[i, j]
                ax.text(
                    j, i, str(value),
                    ha="center", va="center",
                    color=(
                        "white"
                        if value > matrix.max() / 2
                        else "black"
                    ),
                    fontsize=9
                )

        fig.colorbar(
            image, ax=ax, fraction=0.046, pad=0.04,
            label="Number of samples"
        )

        save_figure(
            fig, output_dir,
            f"confusion_{feature_set}.png", demo
        )


def plot_regression_predictions(predictions, output_dir, demo):
    for feature_set in FEATURE_SETS:
        subset = predictions.loc[
            predictions["feature_set"] == feature_set
        ]

        actual = pd.to_numeric(
            subset["true_fraction_pct"], errors="coerce"
        ).to_numpy(dtype=float)

        predicted = pd.to_numeric(
            subset["predicted_fraction_pct"], errors="coerce"
        ).to_numpy(dtype=float)

        if (
            len(actual) == 0
            or not np.isfinite(actual).all()
            or not np.isfinite(predicted).all()
        ):
            raise ValueError(
                f"Invalid regression predictions: {feature_set}"
            )

        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))

        lower = min(0, actual.min(), predicted.min())
        upper = max(100, actual.max(), predicted.max())
        padding = max(3, (upper - lower) * 0.04)

        fig, ax = plt.subplots(figsize=(6.5, 5.5))

        ax.scatter(actual, predicted, alpha=0.75, s=45)
        ax.plot(
            [lower, upper], [lower, upper],
            linestyle="--", color="gray",
            label="Perfect prediction"
        )

        ax.set(
            xlim=(lower - padding, upper + padding),
            ylim=(lower - padding, upper + padding),
            xlabel="True concentration (%)",
            ylabel="Predicted concentration (%)",
            title=f"Concentration prediction - {feature_set}"
        )
        ax.text(
            0.04, 0.96,
            f"MAE = {mae:.2f} pp\nRMSE = {rmse:.2f} pp",
            transform=ax.transAxes,
            ha="left", va="top",
            bbox={
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "lightgray"
            }
        )
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right")

        save_figure(
            fig, output_dir,
            f"regression_{feature_set}.png", demo
        )


def plot_optical_profiles(features, output_dir, demo):
    if "juice_type" not in features:
        raise ValueError(
            "Feature dataset requires the juice_type column."
        )

    configurations = [
        (
            "transmission",
            [f"trans_A_{ch}" for ch in CHANNELS],
            "Apparent absorbance",
        ),
        (
            "scattering",
            [f"scatter_{ch}" for ch in CHANNELS],
            "Excess scattering signal (counts)",
        ),
    ]

    for mode, columns, ylabel in configurations:
        if not set(columns).issubset(features.columns):
            print(f"Skipping {mode} profiles: missing columns.")
            continue

        fig, ax = plt.subplots(figsize=(10, 5.5))
        x = np.arange(len(CHANNELS))

        for flavour, group in features.groupby("juice_type"):
            numeric = group[columns].apply(
                pd.to_numeric, errors="coerce"
            )
            profile = numeric.mean(axis=0).to_numpy(dtype=float)

            ax.plot(
                x, profile, marker="o",
                markersize=4, linewidth=1.5,
                label=str(flavour)
            )

        ax.set_xticks(x, labels=[c.upper() for c in CHANNELS])
        ax.set(
            xlabel="AS7343 optical channel (categorical order)",
            ylabel=ylabel,
            title=f"Mean {mode} profile by juice type"
        )
        ax.grid(alpha=0.25)
        ax.legend(
            title="Juice type",
            bbox_to_anchor=(1.02, 1),
            loc="upper left", fontsize=9
        )

        save_figure(
            fig, output_dir,
            f"profiles_{mode}.png", demo
        )


def plot_quality_control(qc, output_dir, demo):
    required = {"mode", "channel", "status"}

    if not required.issubset(qc.columns):
        print("Skipping QC figure: required columns missing.")
        return

    data = qc.copy()
    data["flagged"] = (
        data["status"].astype(str).str.lower() != "ok"
    )

    table = (
        data.groupby(["mode", "channel"])["flagged"]
        .mean()
        .unstack()
        .reindex(index=list(MODES), columns=list(CHANNELS))
    )

    matrix = table.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11, 3.8))
    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        vmin=0, vmax=1, cmap="magma", aspect="auto"
    )

    ax.set_xticks(
        range(len(CHANNELS)),
        labels=[c.upper() for c in CHANNELS]
    )
    ax.set_yticks(
        range(2), labels=["Transmission", "Scattering"]
    )
    ax.set_title("Fraction of channel measurements flagged by QC")

    for i in range(2):
        for j in range(len(CHANNELS)):
            if np.isfinite(matrix[i, j]):
                ax.text(
                    j, i, f"{matrix[i, j]:.0%}",
                    ha="center", va="center",
                    fontsize=8,
                    color=(
                        "black" if matrix[i, j] > 0.65
                        else "white"
                    )
                )

    fig.colorbar(
        image, ax=ax, label="Fraction flagged",
        fraction=0.025, pad=0.03
    )

    save_figure(fig, output_dir, "channel_qc.png", demo)


def plot_raw_calibrations(
    run_manifest_path, sample_id, output_dir, demo
):
    manifest = load_csv(
        run_manifest_path,
        {
            "sample_id", "session_id", "calibration_id",
            "mode", "condition", "status", "csv_path"
        }
    )

    manifest = manifest.fillna("")

    valid = manifest.loc[
        manifest["status"] == "complete"
    ]

    samples = valid.loc[
        (valid["condition"] == "sample")
        & (valid["sample_id"] == sample_id)
    ]

    if len(samples) != 2 or set(samples["mode"]) != set(MODES):
        raise ValueError(
            f"Expected exactly two paired sample runs for {sample_id}."
        )

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    for ax, mode in zip(axes, MODES):
        sample_run = samples.loc[
            samples["mode"] == mode
        ].iloc[0]

        session_id = sample_run["session_id"]
        calibration_id = sample_run["calibration_id"]

        for condition in ("dark", "reference", "sample"):
            if condition == "sample":
                run = sample_run
            else:
                matching = valid.loc[
                    (valid["session_id"] == session_id)
                    & (valid["calibration_id"] == calibration_id)
                    & (valid["mode"] == mode)
                    & (valid["condition"] == condition)
                ]

                if len(matching) != 1:
                    raise ValueError(
                        f"Missing or ambiguous {mode} "
                        f"{condition} calibration."
                    )

                run = matching.iloc[0]

            raw_path = Path(run["csv_path"])

            if not raw_path.is_absolute():
                raw_path = ROOT / raw_path

            raw = load_csv(
                raw_path, set(CHANNELS) | {"saturated_any"}
            )

            saturated = (
                raw["saturated_any"].astype(str)
                .str.lower().isin(["true", "1", "yes"])
            )

            usable = raw.loc[~saturated]

            if usable.empty:
                raise ValueError(
                    f"No usable raw readings: {raw_path}"
                )

            means = (
                usable[list(CHANNELS)]
                .apply(pd.to_numeric, errors="coerce")
                .mean(axis=0)
            )

            ax.plot(
                range(len(CHANNELS)),
                means.to_numpy(dtype=float),
                marker="o", label=condition.capitalize()
            )

        ax.set_xticks(
            range(len(CHANNELS)),
            labels=[c.upper() for c in CHANNELS]
        )
        ax.set(
            title=f"{mode.capitalize()} measurements",
            ylabel="Raw sensor counts"
        )
        ax.grid(alpha=0.25)
        ax.legend()

    axes[-1].set_xlabel(
        "AS7343 optical channel (categorical order)"
    )

    fig.suptitle(
        f"Raw sample and calibration measurements: {sample_id}"
    )

    save_figure(
        fig, output_dir,
        f"raw_calibration_{sample_id}.png", demo
    )


def generate_demo_data():
    """Create reproducible synthetic data for plotting tests."""

    rng = np.random.default_rng(2026)
    flavours = ("apple", "orange", "pineapple")
    concentrations = (25, 50, 75, 100)

    feature_rows = []
    qc_rows = []

    for i in range(24):
        flavour_index = i % len(flavours)
        flavour = flavours[flavour_index]
        concentration = concentrations[(i // 3) % 4]
        sample_id = f"DEMO_{i + 1:03d}"

        row = {
            "sample_id": sample_id,
            "juice_type": flavour,
            "fraction_pct": concentration,
        }

        for j, channel in enumerate(CHANNELS):
            row[f"trans_A_{channel}"] = (
                0.12 + 0.08 * flavour_index
                + 0.002 * concentration
                + 0.012 * j
                + rng.normal(0, 0.015)
            )

            row[f"scatter_{channel}"] = (
                12 + 10 * flavour_index
                + 0.20 * concentration
                + 1.5 * j
                + rng.normal(0, 2)
            )

            for mode in MODES:
                flagged = (
                    (mode == "transmission"
                     and channel == "f8" and i % 7 == 0)
                    or
                    (mode == "scattering"
                     and channel == "f2" and i % 9 == 0)
                )

                qc_rows.append({
                    "sample_id": sample_id,
                    "mode": mode,
                    "channel": channel,
                    "status": (
                        "weak_reference" if flagged else "ok"
                    ),
                })

        feature_rows.append(row)

    features = pd.DataFrame(feature_rows)
    predictions_rows = []
    metric_rows = []

    for set_index, feature_set in enumerate(FEATURE_SETS):
        rows = []

        for i, sample in features.iterrows():
            true_label = sample["juice_type"]
            actual = float(sample["fraction_pct"])

            wrong = (
                i % (5 + set_index * 2) == 0
            )

            predicted_label = (
                flavours[(flavours.index(true_label) + 1) % 3]
                if wrong else true_label
            )

            predicted_concentration = (
                actual + rng.normal(
                    0, 11 - set_index * 3
                )
            )

            rows.append({
                "sample_id": sample["sample_id"],
                "feature_set": feature_set,
                "true_juice_type": true_label,
                "predicted_juice_type": predicted_label,
                "true_fraction_pct": actual,
                "predicted_fraction_pct": predicted_concentration,
            })

        subset = pd.DataFrame(rows)
        predictions_rows.extend(rows)

        actual = subset["true_fraction_pct"].to_numpy()
        predicted = subset["predicted_fraction_pct"].to_numpy()

        metric_rows.append({
            "feature_set": feature_set,
            "classification_accuracy": np.mean(
                subset["true_juice_type"]
                == subset["predicted_juice_type"]
            ),
            "regression_mae": np.mean(
                np.abs(actual - predicted)
            ),
        })

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(predictions_rows),
        features,
        pd.DataFrame(qc_rows),
    )


def main():
    args = parse_args()

    if args.output_dir is None:
        output_dir = ROOT / "report" / "figures"
        if args.demo:
            output_dir = output_dir / "synthetic_demo"
    else:
        output_dir = args.output_dir

    if args.demo:
        print("\nSYNTHETIC DEMONSTRATION MODE")
        print("These figures are not experimental results.\n")
        metrics, predictions, features, qc = generate_demo_data()
    else:
        metrics = load_csv(
            args.metrics,
            {
                "feature_set", "classification_accuracy",
                "regression_mae"
            }
        )

        predictions = load_csv(
            args.predictions,
            {
                "feature_set", "true_juice_type",
                "predicted_juice_type",
                "true_fraction_pct", "predicted_fraction_pct"
            }
        )

        features = (
            pd.read_csv(args.features)
            if args.features.is_file() else None
        )
        qc = (
            pd.read_csv(args.qc)
            if args.qc.is_file() else None
        )

    print("=== ST1 Spectrometer Plot Generation ===")

    plot_model_comparison(metrics, output_dir, args.demo)
    plot_confusion_matrices(predictions, output_dir, args.demo)
    plot_regression_predictions(
        predictions, output_dir, args.demo
    )

    if features is not None:
        plot_optical_profiles(
            features, output_dir, args.demo
        )
    else:
        print("No features.csv: optical profiles skipped.")

    if qc is not None:
        plot_quality_control(qc, output_dir, args.demo)
    else:
        print("No feature_qc.csv: QC figure skipped.")

    if args.example_sample_id and not args.demo:
        plot_raw_calibrations(
            args.run_manifest,
            args.example_sample_id,
            output_dir,
            args.demo,
        )

    print(f"\nAll available figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
