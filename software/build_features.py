
"""
Build calibrated ML features from AS7343 experiment CSV files.

Inputs:
    experiments/metadata/sample_manifest.csv
    experiments/metadata/run_manifest.csv
    experiments/raw/<session_id>/*.csv

Outputs:
    experiments/processed/features.csv
    experiments/processed/feature_qc.csv

Each physical sample becomes one ML row containing:
    - 12 transmission apparent-absorbance features
    - 12 water-blank-subtracted scattering features

Invalid features are left missing and documented in the QC report.
"""

import argparse
import csv
import math
import re
import statistics

from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

CHANNELS = (
    "f1", "f2", "fz", "f3", "f4", "f5",
    "fy", "fxl", "f6", "f7", "f8", "nir"
)

MODES = ("transmission", "scattering")

RUN_COLUMNS = {
    "run_id", "session_id", "sample_id", "calibration_id",
    "mode", "condition", "csv_path", "requested_samples",
    "completed_samples", "status"
}

SAMPLE_COLUMNS = {
    "sample_id", "juice_type", "fraction_pct"
}

RAW_COLUMNS = (
    set(CHANNELS)
    | {
        "sample",
        "run_id", "session_id", "sample_id",
        "calibration_id", "mode", "condition",
        "requested_gain", "integration_us", "measurement_ms",
        "saturated_any", "gain_1", "gain_2", "gain_3"
    }
)

FEATURE_COLUMNS = (
    ["sample_id", "preparation_id", "batch_id", "replicate_id", "dilution_group",
     "juice_type", "fraction_pct",
     "session_id", "calibration_id"]
    + [f"trans_A_{ch}" for ch in CHANNELS]
    + [f"scatter_{ch}" for ch in CHANNELS]
    + ["n_trans_readings", "n_scatter_readings",
       "trans_valid_channels", "scatter_valid_channels",
       "qc_status"]
)

QC_COLUMNS = [
    "sample_id", "mode", "channel", "status",
    "net_reference_counts", "reference_noise_counts",
    "feature_value", "sample_sd", "reference_sd", "dark_sd",
    "sample_mean", "reference_mean", "dark_mean",
    "dark_corrected_sample_counts", "sample_signal_se", "transmittance"
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate calibrated AS7343 ML features."
    )

    parser.add_argument(
        "--sample-manifest", type=Path,
        default=ROOT / "experiments/metadata/sample_manifest.csv"
    )
    parser.add_argument(
        "--run-manifest", type=Path,
        default=ROOT / "experiments/metadata/run_manifest.csv"
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "experiments/processed/features.csv"
    )
    parser.add_argument(
        "--qc-output", type=Path,
        default=ROOT / "experiments/processed/feature_qc.csv"
    )
    parser.add_argument(
        "--min-valid-readings", type=int, default=10
    )
    parser.add_argument(
        "--min-net-reference", type=float, default=10.0,
        help="Minimum dark-corrected reference signal in counts."
    )
    parser.add_argument(
        "--min-reference-snr", type=float, default=5.0,
        help="Minimum reference signal-to-noise ratio."
    )
    parser.add_argument(
        "--allow-incomplete", action="store_true",
        help="Skip samples without a complete pair of optical runs."
    )

    parser.add_argument("--session-id", default="juice_20261213",
                        help="Restrict processing to this experimental session.")
    parser.add_argument("--discard-first", type=int, default=1,
                        help="Number of initial spectra excluded from each run.")
    parser.add_argument("--max-readings", type=int, default=10,
                        help="Use this many post-warm-up readings; 0 uses all.")
    args = parser.parse_args()
    if args.discard_first < 0 or args.max_readings < 0:
        parser.error("Reading limits must be nonnegative.")

    if args.min_valid_readings < 2:
        parser.error("--min-valid-readings must be at least 2.")

    for name in ("min_net_reference", "min_reference_snr"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive.")

    if args.output.resolve() == args.qc_output.resolve():
        parser.error("Feature and QC output paths must differ.")

    return args


def read_table(path, required):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])

        missing = required - columns
        if missing:
            raise ValueError(
                f"{path}: missing columns {sorted(missing)}"
            )

        return list(reader)


def save_table(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def is_saturated(row):
    def flag(value):
        return str(value).strip().lower() in ("true", "1", "yes")

    return (
        flag(row["saturated_any"])
        or any(flag(row[f"saturated_{i}"]) for i in range(1, 4))
    )


def sensor_settings(row):
    return tuple(
        float(row[name])
        for name in (
            "requested_gain",
            "integration_us",
            "measurement_ms",
            "gain_1", "gain_2", "gain_3"
        )
    )


def summarise_run(manifest_row, min_valid, discard_first=0, max_readings=0):
    """Load and summarise one complete acquisition CSV."""

    raw_path = Path(manifest_row["csv_path"])
    if not raw_path.is_absolute():
        raw_path = ROOT / raw_path

    raw = read_table(
        raw_path,
        RAW_COLUMNS | {"saturated_1", "saturated_2", "saturated_3"}
    )

    if not raw:
        raise ValueError(f"Empty acquisition file: {raw_path}")

    requested = int(manifest_row["requested_samples"])
    completed = int(manifest_row["completed_samples"])

    if completed != requested or len(raw) != completed:
        raise ValueError(
            f"Incomplete or inconsistent acquisition: {raw_path}"
        )

    if [int(row["sample"]) for row in raw] != list(range(1, completed + 1)):
        raise ValueError(f"Nonconsecutive spectrum indices: {raw_path}")

    values = {ch: [] for ch in CHANNELS}
    settings = None
    excluded = 0

    for i, row in enumerate(raw):
        for field in (
            "run_id", "session_id", "sample_id",
            "calibration_id", "mode", "condition"
        ):
            if row[field] != manifest_row[field]:
                raise ValueError(
                    f"Metadata mismatch in {raw_path}: {field}"
                )

        current = sensor_settings(row)

        if not all(math.isfinite(x) for x in current):
            raise ValueError(f"Invalid sensor settings: {raw_path}")

        if settings is None:
            settings = current
        elif settings != current:
            raise ValueError(
                f"Sensor settings changed within run: {raw_path}"
            )

        # Validate metadata and settings for the entire file, even unused rows.
        if i < discard_first or (max_readings and i >= discard_first + max_readings):
            continue

        if is_saturated(row):
            excluded += 1
            continue

        try:
            counts = {
                ch: float(row[ch]) for ch in CHANNELS
            }
        except (ValueError, TypeError):
            excluded += 1
            continue

        if any(
            not math.isfinite(v) or v < 0
            for v in counts.values()
        ):
            excluded += 1
            continue

        for ch, value in counts.items():
            values[ch].append(value)

    n_valid = len(values[CHANNELS[0]])

    if n_valid < min_valid:
        raise ValueError(
            f"Only {n_valid} usable readings in {raw_path}; "
            f"required {min_valid}."
        )

    return {
        "mean": {
            ch: statistics.mean(values[ch])
            for ch in CHANNELS
        },
        "sd": {
            ch: statistics.stdev(values[ch])
            for ch in CHANNELS
        },
        "n": n_valid,
        "excluded": excluded,
        "settings": settings,
    }


def absorbance(sample, dark, reference):
    """Return apparent absorbance for valid positive signals."""

    sample_signal = sample - dark
    reference_signal = reference - dark

    if sample_signal <= 0 or reference_signal <= 0:
        return None

    return -math.log10(sample_signal / reference_signal)


def compatible_settings(sample, dark, reference):
    return (
        sample["settings"]
        == dark["settings"]
        == reference["settings"]
    )


def build_features(args):
    run_rows = read_table(
        args.run_manifest, RUN_COLUMNS
    )

    run_rows = [r for r in run_rows if r["session_id"] == args.session_id]

    if not args.sample_manifest.is_file() or args.sample_manifest.stat().st_size == 0:
        # The measured IDs encode the original dilution labels.
        samples = []
        pattern = re.compile(r"(B[12])_([A-Za-z]+)_(\d{3})_(R\d{2})")
        for sid in sorted({r["sample_id"] for r in run_rows
                           if r["condition"] == "sample" and r["status"] == "complete"}):
            match = pattern.fullmatch(sid)
            if not match:
                raise ValueError(f"Cannot infer sample metadata: {sid}")
            batch, juice, fraction, replicate = match.groups()
            juice = "Blackcurrant" if juice.lower() == "blackcurrent" else juice.capitalize()
            if juice not in {"Apple", "Blackcurrant", "Cranberry", "Orange", "Pineapple"}:
                raise ValueError(f"Unexpected juice type: {juice}")
            samples.append({
                "sample_id": sid, "juice_type": juice,
                "fraction_pct": int(fraction), "batch_id": batch,
                "replicate_id": replicate, "preparation_id": "",
                "dilution_group": f"{batch}_{juice}_{fraction}",
            })
        if not samples:
            raise ValueError("No complete sample runs found for selected session.")
        # Keep original empty input intact; derived metadata is auditable.
        derived_path = args.output.parent / "sample_manifest_derived.csv"
        save_table(derived_path, list(samples[0]), samples)
        print(f"Derived sample labels: {derived_path}")
    else:
        samples = read_table(args.sample_manifest, SAMPLE_COLUMNS)
    if not samples:
        raise ValueError("Sample manifest is empty.")

    sample_ids = [r["sample_id"] for r in samples]

    if any(not sid for sid in sample_ids):
        raise ValueError("Sample manifest contains a blank sample_id.")

    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample IDs in sample manifest.")

    # Index successful runs without relying on filenames.
    sample_runs = defaultdict(list)
    calibrations = {}

    for run in run_rows:
        if run["status"] != "complete":
            continue

        condition = run["condition"]
        mode = run["mode"]

        if mode not in MODES:
            continue

        if condition == "sample":
            sample_runs[run["sample_id"]].append(run)

        elif condition in ("dark", "reference"):
            key = (
                run["session_id"],
                run["calibration_id"],
                mode,
                condition,
            )

            if key in calibrations:
                raise ValueError(
                    f"Multiple calibration runs found for {key}. "
                    "Use a unique calibration ID for each set."
                )

            calibrations[key] = run

    unknown_ids = set(sample_runs) - set(sample_ids)
    if unknown_ids:
        raise ValueError(
            f"Measured samples missing from sample manifest: "
            f"{sorted(unknown_ids)}"
        )

    cache = {}

    def get_summary(run):
        key = run["run_id"]

        if not key:
            raise ValueError("Complete run has no run_id.")

        if key not in cache:
            cache[key] = summarise_run(
                run, args.min_valid_readings, args.discard_first, args.max_readings
            )

        return cache[key]

    feature_rows = []
    qc_rows = []
    skipped = 0

    for sample_meta in samples:
        sample_id = sample_meta["sample_id"]
        runs = sample_runs.get(sample_id, [])

        if len(runs) != 2 or {r["mode"] for r in runs} != set(MODES):
            if args.allow_incomplete and len(runs) < 2:
                print(f"Skipping incomplete sample: {sample_id}")
                skipped += 1
                continue

            raise ValueError(
                f"{sample_id}: expected exactly one complete "
                "transmission and one complete scattering run."
            )

        paired = {r["mode"]: r for r in runs}

        session_ids = {r["session_id"] for r in runs}
        calibration_ids = {r["calibration_id"] for r in runs}

        if len(session_ids) != 1 or len(calibration_ids) != 1:
            raise ValueError(
                f"{sample_id}: optical runs have mismatched "
                "session or calibration IDs."
            )

        session_id = next(iter(session_ids))
        calibration_id = next(iter(calibration_ids))

        if not calibration_id:
            raise ValueError(
                f"{sample_id}: calibration_id is missing."
            )

        try:
            fraction = float(sample_meta["fraction_pct"])
        except (TypeError, ValueError):
            raise ValueError(
                f"{sample_id}: invalid concentration label."
            )

        if not math.isfinite(fraction) or not 0 <= fraction <= 100:
            raise ValueError(
                f"{sample_id}: fraction_pct must be 0-100."
            )

        if not sample_meta["juice_type"].strip():
            raise ValueError(f"{sample_id}: juice_type is missing.")

        output = {
            "sample_id": sample_id,
            "preparation_id": sample_meta.get("preparation_id", ""),
            "batch_id": sample_meta.get("batch_id", ""),
            "replicate_id": sample_meta.get("replicate_id", ""),
            "dilution_group": sample_meta.get("dilution_group", ""),
            "juice_type": sample_meta["juice_type"],
            "fraction_pct": fraction,
            "session_id": session_id,
            "calibration_id": calibration_id,
        }

        counts = {}
        needs_review = False

        for mode in MODES:
            run = paired[mode]
            sample = get_summary(run)

            def calibration(condition):
                key = (
                    session_id, calibration_id, mode, condition
                )
                if key not in calibrations:
                    raise ValueError(
                        f"{sample_id}: missing {condition} "
                        f"calibration for {mode}."
                    )
                return get_summary(calibrations[key])

            dark = calibration("dark")
            reference = calibration("reference")

            if not compatible_settings(sample, dark, reference):
                raise ValueError(
                    f"{sample_id}: sample, dark and reference "
                    f"settings differ in {mode}."
                )

            counts[mode] = 0

            if sample["excluded"]:
                needs_review = True

            for ch in CHANNELS:
                s = sample["mean"][ch]
                d = dark["mean"][ch]
                w = reference["mean"][ch]

                reference_net = w - d
                reference_noise = math.hypot(
                    dark["sd"][ch], reference["sd"][ch]
                )

                status = "ok"
                sample_signal_se = math.hypot(
                    sample["sd"][ch] / math.sqrt(sample["n"]),
                    dark["sd"][ch] / math.sqrt(dark["n"])
                )
                transmittance = None

                if mode == "transmission":
                    if (
                        reference_net < args.min_net_reference
                        or reference_net
                        < args.min_reference_snr * reference_noise
                    ):
                        value = None
                        status = "weak_reference"

                    elif s - d <= 0:
                        value = None
                        status = "nonpositive_sample_signal"

                    elif s - d < 3 * sample_signal_se:
                        value = None
                        status = "low_sample_signal"

                    else:
                        transmittance = (s - d) / reference_net
                        value = absorbance(s, d, w)
                        if value < 0:
                            status = "negative_absorbance"

                    output[f"trans_A_{ch}"] = (
                        round(value, 8) if value is not None else ""
                    )

                else:
                    # Excess side scatter relative to water.
                    # Matched dark offsets cancel algebraically.
                    value = (s - d) - (w - d)

                    output[f"scatter_{ch}"] = round(value, 8)

                    # Low contrast is informative, not automatically
                    # invalid: water can scatter very little light.
                    uncertainty = math.hypot(
                        sample["sd"][ch] / math.sqrt(sample["n"]),
                        reference["sd"][ch]
                        / math.sqrt(reference["n"])
                    )

                    if abs(value) < 3 * uncertainty:
                        status = "low_scattering_contrast"

                if value is not None:
                    counts[mode] += 1

                if status != "ok":
                    needs_review = True

                qc_rows.append({
                    "sample_id": sample_id,
                    "mode": mode,
                    "channel": ch,
                    "status": status,
                    "net_reference_counts": round(reference_net, 6),
                    "reference_noise_counts": round(
                        reference_noise, 6
                    ),
                    "feature_value": (
                        round(value, 8)
                        if value is not None else ""
                    ),
                    "sample_sd": round(sample["sd"][ch], 6),
                    "reference_sd": round(
                        reference["sd"][ch], 6
                    ),
                    "dark_sd": round(dark["sd"][ch], 6),
                    "sample_mean": s,
                    "reference_mean": w,
                    "dark_mean": d,
                    "dark_corrected_sample_counts": s - d,
                    "sample_signal_se": sample_signal_se,
                    "transmittance": transmittance if transmittance is not None else "",
                })

        output["n_trans_readings"] = get_summary(
            paired["transmission"]
        )["n"]

        output["n_scatter_readings"] = get_summary(
            paired["scattering"]
        )["n"]

        output["trans_valid_channels"] = counts["transmission"]
        output["scatter_valid_channels"] = counts["scattering"]
        output["qc_status"] = (
            "review" if needs_review else "pass"
        )

        feature_rows.append(output)

    if not feature_rows:
        raise ValueError("No complete sample pairs were available.")

    save_table(args.output, FEATURE_COLUMNS, feature_rows)
    save_table(args.qc_output, QC_COLUMNS, qc_rows)

    print("\nFeature engineering completed.")
    print(f"Physical samples processed: {len(feature_rows)}")
    print(f"Incomplete samples skipped: {skipped}")
    print(f"Feature dataset: {args.output}")
    print(f"Quality-control report: {args.qc_output}")


def main():
    args = parse_args()
    build_features(args)


if __name__ == "__main__":
    main()
