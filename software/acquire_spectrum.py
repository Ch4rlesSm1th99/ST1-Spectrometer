
"""
AS7343 spectral data acquisition.

Runs on a Raspberry Pi connected to an AS7343 over I2C.
Records all 12 wavelength-selective channels, broadband
channels, acquisition timing, and sensor settings to CSV.

Example:
    python software/acquire_spectrum.py \
        --label ambient --samples 20 --interval 1
"""

import argparse
import csv
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "raw"

# Each channel is read from one of three measurement cycles.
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

VALID_GAINS = [
    0.5, 1, 2, 4, 8, 16, 32,
    64, 128, 256, 512, 1024, 2048
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Acquire AS7343 spectral data and save to CSV."
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of complete spectral acquisitions (default: 20)."
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Minimum seconds between acquisition starts (default: 1)."
    )

    parser.add_argument(
        "--label",
        type=str,
        default="ambient",
        help="Experiment label, e.g. dark, reference, juice_10pct."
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
        help="Integration time in microseconds (default: 27800)."
    )

    parser.add_argument(
        "--measurement-ms",
        type=float,
        default=33.0,
        help="Measurement time per sensor cycle in ms (default: 33)."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory in which CSV files will be stored."
    )

    parser.add_argument(
        "--notes",
        type=str,
        default="",
        help="Optional description of experimental conditions."
    )

    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be at least 1.")

    if not 0 <= args.interval < float("inf"):
        parser.error("--interval must be finite and non-negative.")

    if not 2.78 <= args.integration_us <= 182187.3:
        parser.error("--integration-us must be between 2.78 and 182187.3.")

    if not 2.78 <= args.measurement_ms <= 711.68:
        parser.error("--measurement-ms must be between 2.78 and 711.68.")

    if args.measurement_ms <= args.integration_us / 1000:
        parser.error("Measurement time must exceed integration time.")

    import re

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.label):
        parser.error(
            "--label may contain only letters, numbers, hyphens "
            "and underscores, and must begin with a letter or number."
        )

    return args


def make_fieldnames():
    fields = [
        "sample",
        "timestamp_utc",
        "elapsed_s",
        "acquisition_duration_s",
        "label",
        "notes",
        "requested_gain",
        "integration_us",
        "measurement_ms",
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


def make_record(sample, timestamp, elapsed, duration, banks, args):
    if len(banks) != 3:
        raise RuntimeError(
            f"Expected 3 AS7343 measurement cycles, got {len(banks)}."
        )

    record = {
        "sample": sample,
        "timestamp_utc": timestamp,
        "elapsed_s": round(elapsed, 4),
        "acquisition_duration_s": round(duration, 4),
        "label": args.label,
        "notes": args.notes,
        "requested_gain": args.gain,
        "integration_us": args.integration_us,
        "measurement_ms": args.measurement_ms,
    }

    for channel, bank_index in CHANNEL_BANKS.items():
        record[channel] = banks[bank_index][channel]

    for i, bank in enumerate(banks, start=1):
        record[f"vis_tl_{i}"] = bank["vis_tl"]
        record[f"vis_br_{i}"] = bank["vis_br"]
        record[f"gain_{i}"] = bank["gain"]
        record[f"saturated_{i}"] = bank["saturated"]

    record["saturated_any"] = any(
        bank["saturated"] for bank in banks
    )

    return record


def main():
    args = parse_args()

    # Import here so --help works on computers without the sensor.
    from as7343 import AS7343

    print("\nInitialising AS7343...")

    sensor = AS7343()

    try:
        sensor.stop_measurement()
        sensor.set_channels(18)
        sensor.set_gain(args.gain)
        sensor.set_measurement_time(args.measurement_ms)
        sensor.set_integration_time(args.integration_us)

        # Use external illumination for the spectroscopy experiments.
        sensor.set_illumination_led(False)

        args.output_dir.mkdir(parents=True, exist_ok=True)

        filename = (
            f"{args.label}_"
            f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}.csv"
        )

        output_path = args.output_dir / filename

        print(f"Experiment: {args.label}")
        print(f"Samples: {args.samples}")
        print(f"Interval: {args.interval} s")
        print(f"Gain: {args.gain}x")
        print(f"Integration: {args.integration_us} us")
        print(f"Output: {output_path}\n")

        completed = 0
        start = time.monotonic()

        with output_path.open(
            "x", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=make_fieldnames()
            )
            writer.writeheader()

            try:
                for sample in range(args.samples):
                    # Schedule start times, accounting for acquisition.
                    target_time = start + sample * args.interval
                    remaining = target_time - time.monotonic()

                    if remaining > 0:
                        time.sleep(remaining)

                    timestamp = datetime.now(
                        timezone.utc
                    ).isoformat(timespec="milliseconds")

                    acquisition_start = time.monotonic()

                    banks = sensor.get_data()

                    acquisition_end = time.monotonic()

                    record = make_record(
                        sample=sample + 1,
                        timestamp=timestamp,
                        elapsed=acquisition_start - start,
                        duration=acquisition_end - acquisition_start,
                        banks=banks,
                        args=args
                    )

                    writer.writerow(record)
                    file.flush()

                    completed += 1

                    print(
                        f"[{completed:03d}/{args.samples:03d}] "
                        f"F3={record['f3']:>6}  "
                        f"F6={record['f6']:>6}  "
                        f"FZ={record['fz']:>6}  "
                        f"Sat={record['saturated_any']}"
                    )

            except KeyboardInterrupt:
                print("\nAcquisition interrupted by user.")

        print(f"\nSaved {completed} measurements.")
        print(f"CSV file: {output_path}")

    finally:
        with suppress(Exception):
            sensor.stop_measurement()


if __name__ == "__main__":
    main()
