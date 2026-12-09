
"""
End-to-end test of build_features.py using synthetic AS7343 data.

No hardware required.
All synthetic files are stored in a temporary directory.
"""

import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

CHANNELS = [
    "f1", "f2", "fz", "f3", "f4", "f5",
    "fy", "fxl", "f6", "f7", "f8", "nir"
]


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)

        sample_manifest = folder / "sample_manifest.csv"
        run_manifest = folder / "run_manifest.csv"
        features_path = folder / "features.csv"
        qc_path = folder / "feature_qc.csv"

        save_csv(sample_manifest, [{
            "sample_id": "TEST_001",
            "juice_type": "orange",
            "fraction_pct": "50",
            "preparation_id": "prep_001",
            "batch_id": "batch_001",
            "notes": "SYNTHETIC TEST ONLY",
        }])

        manifest_rows = []

        # Dark, water-reference and juice-sample signals.
        # Transmission: (510-10)/(1010-10) = 0.5
        # Scattering:   (55-10)-(30-10) = 25
        measurements = {
            "transmission": {
                "dark": 10,
                "reference": 1010,
                "sample": 510,
            },
            "scattering": {
                "dark": 10,
                "reference": 30,
                "sample": 55,
            },
        }

        for mode, conditions in measurements.items():
            for condition, intensity in conditions.items():
                run_id = f"{mode}_{condition}"
                sample_id = (
                    "TEST_001" if condition == "sample" else ""
                )

                raw_path = folder / f"{run_id}.csv"
                raw_rows = []

                for index in range(5):
                    row = {
                        "run_id": run_id,
                        "session_id": "test_session",
                        "sample_id": sample_id,
                        "calibration_id": "test_cal",
                        "mode": mode,
                        "condition": condition,
                        "requested_gain": 1024,
                        "integration_us": 27800,
                        "measurement_ms": 33,
                        "gain_1": 1024,
                        "gain_2": 1024,
                        "gain_3": 1024,
                        "saturated_1": False,
                        "saturated_2": False,
                        "saturated_3": False,
                        "saturated_any": False,
                    }

                    for channel in CHANNELS:
                        row[channel] = intensity

                    raw_rows.append(row)

                save_csv(raw_path, raw_rows)

                manifest_rows.append({
                    "run_id": run_id,
                    "session_id": "test_session",
                    "sample_id": sample_id,
                    "calibration_id": "test_cal",
                    "condition": condition,
                    "mode": mode,
                    "csv_path": str(raw_path.resolve()),
                    "requested_samples": 5,
                    "completed_samples": 5,
                    "status": "complete",
                })

        save_csv(run_manifest, manifest_rows)

        command = [
            sys.executable,
            str(ROOT / "software/build_features.py"),
            "--sample-manifest", str(sample_manifest),
            "--run-manifest", str(run_manifest),
            "--output", str(features_path),
            "--qc-output", str(qc_path),
        ]

        print("Running synthetic end-to-end test...\n")

        subprocess.run(command, check=True, cwd=ROOT)

        with features_path.open(newline="") as file:
            features = list(csv.DictReader(file))

        with qc_path.open(newline="") as file:
            qc = list(csv.DictReader(file))

        assert len(features) == 1
        assert len(qc) == 24

        sample = features[0]

        assert sample["sample_id"] == "TEST_001"
        assert sample["juice_type"] == "orange"
        assert float(sample["fraction_pct"]) == 50

        expected_absorbance = math.log10(2)

        for channel in CHANNELS:
            measured = float(sample[f"trans_A_{channel}"])
            assert math.isclose(
                measured, expected_absorbance, abs_tol=1e-7
            )

            scatter = float(sample[f"scatter_{channel}"])
            assert math.isclose(scatter, 25, abs_tol=1e-7)

        assert int(sample["trans_valid_channels"]) == 12
        assert int(sample["scatter_valid_channels"]) == 12
        assert sample["qc_status"] == "pass"
        assert all(row["status"] == "ok" for row in qc)

        print("\nALL SYNTHETIC TESTS PASSED!")
        print("Sample ID:", sample["sample_id"])
        print("Classification label:", sample["juice_type"])
        print("Regression label:", sample["fraction_pct"])
        print("Transmission F1:", sample["trans_A_f1"])
        print("Scattering F1:", sample["scatter_f1"])
        print("Valid optical features: 24/24")
        print("QC records:", len(qc))


if __name__ == "__main__":
    main()
