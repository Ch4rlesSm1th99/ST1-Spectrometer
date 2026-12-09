
"""
AS7343 spectral acquisition for the ST1 spectrophotometer.

Supports ambient measurements, transmission, 90-degree scattering,
dark calibration, and water-reference measurements.

The two external illumination LEDs are controlled manually for now.

All acquisitions are saved as timestamped CSV files.
"""

import argparse
import csv
import math
import re
import sys
import time
import uuid

from contextlib import suppress
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "raw"

CHANNEL_BANKS = {
    "f1": 2,
    "f2": 1,
    "fz": 0,
    "f3": 1,
    "f4": 1,
    "f5": 2,
    "fy": 0,
    "fxl": 0,
    "f6": 1,
    "f7": 2,
    "f8": 2,
    "nir": 0,
}

VALID_GAINS = (
    0.5, 1, 2, 4, 8, 16, 32,
    64, 128, 256, 512, 1024, 2048
)


def valid_identifier(value):
    """Validate identifiers used in CSV metadata and filenames."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError(
            "Use 1-64 letters, numbers, underscores or hyphens; "
            "the first character must be a letter or number."
        )
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="Acquire AS7343 spectra and save labelled CSV data."
    )

    # Experiment identity
    parser.add_argument(
        "--mode",
        choices=("ambient", "transmission", "scattering"),
        default="ambient",
        help="Optical measurement geometry."
    )
    parser.add_argument(
        "--condition",
        choices=("ambient", "sample", "reference", "dark"),
        default="ambient",
        help="Type of optical measurement."
    )
    parser.add_argument(
        "--sample-id",
        type=valid_identifier,
        default=None,
        help="Unique physical sample identifier."
    )
    parser.add_argument(
        "--session-id",
        type=valid_identifier,
        default=None,
        help="Identifier grouping one experimental session."
    )
    parser.add_argument(
        "--calibration-id",
        type=valid_identifier,
        default=None,
        help="Identifier linking runs to a calibration set."
    )
    parser.add_argument(
        "--label",
        type=valid_identifier,
        default=None,
        help="Optional descriptive filename label."
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Additional experimental notes."
    )

    # Acquisition settings
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of full spectral acquisitions (default: 20)."
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Minimum time between acquisition starts, in seconds."
    )
    parser.add_argument(
        "--gain",
        type=float,
        choices=VALID_GAINS,
        default=1024,
        help="Sensor gain multiplier (default: 1024)."
    )
    parser.add_argument(
        "--integration-us",
        type=float,
        default=27800,
        help="Integration time in microseconds."
    )
    parser.add_argument(
        "--measurement-ms",
        type=float,
        default=33.0,
        help="Measurement time per readout cycle in milliseconds."
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=5.0,
        help="Hardware acquisition timeout in seconds."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root directory for raw CSV files."
    )
    parser.add_argument(
        "--skip-led-confirmation",
        action="store_true",
        help="Skip the manual external LED confirmation prompt."
    )

    args = parser.parse_args()

    # Validate numerical settings
    if args.samples < 1:
        parser.error("--samples must be at least 1.")

    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be finite and non-negative.")

    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--timeout-s must be finite and positive.")

    if not math.isfinite(args.integration_us):
        parser.error("--integration-us must be finite.")

    if not 2.78 <= args.integration_us <= 182187.3:
        parser.error("--integration-us is outside the supported range.")

    if not math.isfinite(args.measurement_ms):
        parser.error("--measurement-ms must be finite.")

    if not 2.78 <= args.measurement_ms <= 711.68:
        parser.error("--measurement-ms must be between 2.78 and 711.68.")

    if args.measurement_ms <= args.integration_us / 1000:
        parser.error("Measurement time must exceed integration time.")

    # Maintain backward-compatible ambient measurements
    if args.mode == "ambient" or args.condition == "ambient":
        if (args.mode, args.condition) != ("ambient", "ambient"):
            parser.error(
                "Ambient mode and ambient condition must be used together."
            )
    else:
        if args.session_id is None:
            parser.error("--session-id is required for optical experiments.")

        if args.condition == "sample" and args.sample_id is None:
            parser.error("--sample-id is required for sample measurements.")

    if args.session_id is None:
        args.session_id = "exploratory"

    if args.label is None:
        args.label = args.condition

    return args


def fieldnames():
    """Define the common CSV schema for all optical modes."""
    fields = [
        "run_id",
        "session_id",
        "sample_id",
        "calibration_id",
        "mode",
        "condition",
        "label",
        "sample",
        "timestamp_utc",
        "elapsed_s",
        "acquisition_duration_s",
        "notes",
        "external_led_control",
        "requested_gain",
        "integration_us",
        "measurement_ms",
        "driver_version",
    ]

    fields.extend(CHANNEL_BANKS)

    for i in range(1, 4):
        fields.extend([
            f"vis_tl_{i}",
            f"vis_br_{i}",
            f"gain_{i}",
            f"saturated_{i}",
        ])

    fields.append("saturated_any")
    return fields


def make_record(args, run_id, sample, timestamp,
                elapsed, duration, banks, driver_version):
    """Convert the AS7343 three-bank output into one CSV row."""

    if len(banks) != 3:
        raise ValueError(
            f"Expected 3 measurement banks, received {len(banks)}."
        )

    record = {
        "run_id": run_id,
        "session_id": args.session_id,
        "sample_id": args.sample_id or "",
        "calibration_id": args.calibration_id or "",
        "mode": args.mode,
        "condition": args.condition,
        "label": args.label,
        "sample": sample,
        "timestamp_utc": timestamp,
        "elapsed_s": round(elapsed, 5),
        "acquisition_duration_s": round(duration, 5),
        "notes": args.notes,
        "external_led_control": "manual_unverified",
        "requested_gain": args.gain,
        "integration_us": args.integration_us,
        "measurement_ms": args.measurement_ms,
        "driver_version": driver_version,
    }

    for channel, bank_index in CHANNEL_BANKS.items():
        record[channel] = banks[bank_index][channel]

    for index, bank in enumerate(banks, start=1):
        record[f"vis_tl_{index}"] = bank["vis_tl"]
        record[f"vis_br_{index}"] = bank["vis_br"]
        record[f"gain_{index}"] = bank["gain"]
        record[f"saturated_{index}"] = bank["saturated"]

    record["saturated_any"] = any(
        bank["saturated"] for bank in banks
    )

    return record


def confirm_illumination(args):
    """Prompt for the correct external LED state."""

    if args.mode == "ambient" or args.skip_led_confirmation:
        return

    if args.condition == "dark":
        instruction = "Switch BOTH external LEDs OFF."
    elif args.mode == "transmission":
        instruction = (
            "Switch transmission LED ON and scattering LED OFF."
        )
    else:
        instruction = (
            "Switch scattering LED ON and transmission LED OFF."
        )

    print(f"\nRequired illumination: {instruction}")
    input("Confirm the setup, then press Enter (Ctrl+C to cancel): ")


def configure_sensor(sensor, args):
    """Apply acquisition settings to the physical AS7343."""

    sensor.stop_measurement()
    sensor.set_channels(18)
    sensor.set_gain(args.gain)
    sensor.set_measurement_time(args.measurement_ms)
    sensor.set_integration_time(args.integration_us)

    # Disable the breakout board's built-in illumination LEDs.
    # This does not control our two external optical sources.
    sensor.set_illumination_led(False)


def acquire_run(args, sensor=None):
    """
    Acquire one complete experimental run.

    Can be called directly by run_sample.py in future.
    Returns a summary containing the output path and run status.
    """

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    try:
        driver_version = version("pimoroni-as7343")
    except PackageNotFoundError:
        driver_version = "unknown"

    own_sensor = sensor is None

    if own_sensor:
        # Delayed import lets --help and syntax checks work on Windows.
        from as7343 import AS7343
        sensor = AS7343()

    output_path = None
    completed = 0
    status = "complete"

    try:
        configure_sensor(sensor, args)

        output_dir = args.output_dir / args.session_id
        output_dir.mkdir(parents=True, exist_ok=True)

        filename = (
            f"{args.label}_{args.mode}_{args.condition}_"
            f"{args.sample_id or 'calibration'}_{run_id}.csv"
        )
        output_path = output_dir / filename

        print(f"\nRun ID: {run_id}")
        print(f"Session: {args.session_id}")
        print(f"Sample: {args.sample_id or 'N/A'}")
        print(f"Mode: {args.mode}")
        print(f"Condition: {args.condition}")
        print(f"Samples: {args.samples}")
        print(f"Output: {output_path}\n")

        start = time.monotonic()

        with output_path.open(
            "x", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=fieldnames()
            )
            writer.writeheader()

            try:
                for i in range(args.samples):
                    target = start + i * args.interval
                    remaining = target - time.monotonic()

                    if remaining > 0:
                        time.sleep(remaining)

                    timestamp = datetime.now(
                        timezone.utc
                    ).isoformat(timespec="milliseconds")

                    acquisition_start = time.monotonic()
                    banks = sensor.get_data(timeout=args.timeout_s)
                    acquisition_end = time.monotonic()

                    record = make_record(
                        args=args,
                        run_id=run_id,
                        sample=i + 1,
                        timestamp=timestamp,
                        elapsed=acquisition_start - start,
                        duration=acquisition_end - acquisition_start,
                        banks=banks,
                        driver_version=driver_version,
                    )

                    writer.writerow(record)
                    file.flush()
                    completed += 1

                    print(
                        f"[{completed:03d}/{args.samples:03d}] "
                        f"F3={record['f3']} "
                        f"F6={record['f6']} "
                        f"FZ={record['fz']} "
                        f"Saturated={record['saturated_any']}"
                    )

            except KeyboardInterrupt:
                status = "interrupted"
                print("\nAcquisition interrupted.")

            except Exception:
                status = "failed"
                print(
                    f"\nAcquisition failed after {completed} readings.",
                    file=sys.stderr
                )
                raise

    finally:
        with suppress(Exception):
            sensor.stop_measurement()

    print(f"\nRun status: {status}")
    print(f"Saved {completed} complete spectra.")
    print(f"CSV: {output_path}")

    return {
        "run_id": run_id,
        "session_id": args.session_id,
        "sample_id": args.sample_id,
        "mode": args.mode,
        "condition": args.condition,
        "csv_path": str(output_path),
        "completed": completed,
        "status": status,
    }


def main():
    args = parse_args()
    confirm_illumination(args)
    result = acquire_run(args)

    if result["status"] != "complete":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
