
"""
Coordinate paired transmission and 90-degree scattering measurements.

Runs on the Raspberry Pi, using acquire_spectrum.py for sensor access.

Examples:
    python software/run_sample.py --kind sample \
        --session-id session_01 \
        --calibration-id cal_01 \
        --sample-id OJ_050_01

    python software/run_sample.py --kind sample \
        --session-id test_01 \
        --calibration-id cal_01 \
        --sample-id test_001 --dry-run
"""

import argparse
import csv
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

from acquire_spectrum import (
    PROJECT_ROOT,
    DEFAULT_OUTPUT_DIR,
    VALID_GAINS,
    acquire_run,
    confirm_illumination,
    valid_identifier,
)


DEFAULT_MANIFEST = (
    PROJECT_ROOT / "experiments" / "metadata" / "run_manifest.csv"
)

MODES = ("transmission", "scattering")

MANIFEST_COLUMNS = [
    "recorded_utc",
    "run_id",
    "session_id",
    "sample_id",
    "calibration_id",
    "condition",
    "mode",
    "csv_path",
    "requested_samples",
    "completed_samples",
    "status",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run paired AS7343 optical measurements."
    )

    parser.add_argument(
        "--kind",
        required=True,
        choices=("sample", "reference", "dark"),
        help="Measurement condition."
    )
    parser.add_argument(
        "--session-id",
        type=valid_identifier,
        required=True
    )
    parser.add_argument(
        "--calibration-id",
        type=valid_identifier,
        required=True
    )
    parser.add_argument(
        "--sample-id",
        type=valid_identifier,
        default=None
    )

    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument(
        "--gain", type=float,
        choices=VALID_GAINS, default=1024
    )
    parser.add_argument(
        "--integration-us", type=float, default=27800
    )
    parser.add_argument(
        "--measurement-ms", type=float, default=33.0
    )
    parser.add_argument(
        "--timeout-s", type=float, default=5.0
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST
    )
    parser.add_argument("--notes", default="")

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the workflow without reading the sensor."
    )

    args = parser.parse_args()

    if args.kind == "sample" and not args.sample_id:
        parser.error("--sample-id is required for sample runs.")

    if args.kind != "sample" and args.sample_id:
        parser.error(
            "--sample-id must only be used for sample runs."
        )

    if args.samples < 1:
        parser.error("--samples must be positive.")

    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be finite and non-negative.")

    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--timeout-s must be finite and positive.")

    if not math.isfinite(args.integration_us):
        parser.error("--integration-us must be finite.")

    if not 2.78 <= args.integration_us <= 182187.3:
        parser.error("--integration-us is outside the valid range.")

    if not math.isfinite(args.measurement_ms):
        parser.error("--measurement-ms must be finite.")

    if not 2.78 <= args.measurement_ms <= 711.68:
        parser.error("--measurement-ms is outside the valid range.")

    if args.measurement_ms <= args.integration_us / 1000:
        parser.error("Measurement time must exceed integration time.")

    return args


def make_acquisition_args(args, mode):
    """Construct the arguments expected by acquire_run()."""

    label = (
        args.sample_id if args.kind == "sample"
        else f"{args.kind}_{args.calibration_id}"
    )

    return argparse.Namespace(
        mode=mode,
        condition=args.kind,
        sample_id=args.sample_id,
        session_id=args.session_id,
        calibration_id=args.calibration_id,
        label=label,
        notes=args.notes,
        samples=args.samples,
        interval=args.interval,
        gain=args.gain,
        integration_us=args.integration_us,
        measurement_ms=args.measurement_ms,
        timeout_s=args.timeout_s,
        output_dir=args.output_dir,
        skip_led_confirmation=False,
    )


def save_manifest_record(path, record):
    """Append one finished or failed acquisition to the manifest."""

    path.parent.mkdir(parents=True, exist_ok=True)

    exists = path.exists() and path.stat().st_size > 0

    if exists:
        with path.open("r", newline="", encoding="utf-8") as file:
            existing_columns = next(csv.reader(file), [])

        if existing_columns != MANIFEST_COLUMNS:
            raise ValueError(
                "Existing run manifest has an incompatible schema."
            )

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=MANIFEST_COLUMNS
        )

        if not exists:
            writer.writeheader()

        writer.writerow(record)


def portable_path(filename):
    """Prefer project-relative paths for cross-platform analysis."""

    if not filename:
        return ""

    path = Path(filename).resolve()

    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def make_manifest_record(args, mode, result=None, error=""):
    result = result or {}

    return {
        "recorded_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="milliseconds"),
        "run_id": result.get("run_id", ""),
        "session_id": args.session_id,
        "sample_id": args.sample_id or "",
        "calibration_id": args.calibration_id,
        "condition": args.kind,
        "mode": mode,
        "csv_path": portable_path(result.get("csv_path")),
        "requested_samples": args.samples,
        "completed_samples": result.get("completed", 0),
        "status": result.get("status", "failed"),
        "error": error,
    }


def describe_setup(args):
    if args.kind == "sample":
        return (
            f"Insert the physical sample '{args.sample_id}' "
            "into the cuvette holder."
        )

    if args.kind == "reference":
        return (
            "Insert the water-filled reference cuvette "
            "into the holder."
        )

    return (
        "Prepare the dark measurement. Both external LEDs "
        "must remain off."
    )


def main():
    args = parse_args()

    print("\n=== ST1 Spectrometer Experiment Controller ===")
    print(f"Session: {args.session_id}")
    print(f"Condition: {args.kind}")
    print(f"Calibration: {args.calibration_id}")
    print(f"Sample: {args.sample_id or 'N/A'}")
    print(f"Readings per mode: {args.samples}")
    print(f"Measurement modes: {', '.join(MODES)}")
    print(f"\n{describe_setup(args)}")

    if args.dry_run:
        print("\nDRY RUN — no sensor measurements will be taken.")
        for mode in MODES:
            print(f"Would acquire: {args.kind} / {mode}")
        print("No files or manifest entries created.")
        return 0

    try:
        input("\nPress Enter when the cuvette/setup is ready: ")

        for mode in MODES:
            acquisition_args = make_acquisition_args(args, mode)

            print(f"\n--- {mode.upper()} ---")

            # Uses the existing manual illumination prompt.
            confirm_illumination(acquisition_args)

            try:
                result = acquire_run(acquisition_args)

                record = make_manifest_record(
                    args, mode, result=result
                )

            except Exception as exc:
                record = make_manifest_record(
                    args, mode, error=str(exc)
                )

                save_manifest_record(args.manifest, record)
                print(f"\nAcquisition failed: {exc}", file=sys.stderr)
                return 1

            save_manifest_record(args.manifest, record)

            if result["status"] != "complete":
                print("Run incomplete. Remaining mode skipped.")
                return 1

            print(f"Recorded {mode} successfully.")

    except KeyboardInterrupt:
        print("\nExperiment cancelled.")
        return 130

    print("\n=== Experiment completed ===")
    print("Both optical measurements have been recorded.")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
