# ST1-Spectrometer

A low-cost multimodal spectrophotometer developed for ST1: Principles of Sensing, as part of the MRes in Sensor Technologies and Applications at the University of Cambridge.

The instrument combines transmission and scattering spectroscopy using a single AS7343 multispectral sensor and two independently controlled LEDs. Lightweight machine learning models are used to classify juice types and estimate concentrations.

<p align="center">
  <img src="report/figures/fig01_instrument.png" width="750"
       alt="CAD design and assembled spectrophotometer">
</p>

## Documentation

The complete report, including the instrument design, experimental evaluation, bill of materials, assembly instructions, wiring diagrams and calibration procedure, is available [here](documentation/ST1_Spectrophotometer.pdf).

## Repository structure

```text
ST1-Spectrometer/
├── documentation/
│   ├── assembly_instructions_figures/
│   └── ST1_Spectrophotometer.pdf
├── experiments/
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── hardware/
│   └── cad/
├── models/
├── report/
│   ├── assets/
│   └── figures/
├── software/
│   ├── acquire_spectrum.py
│   ├── run_sample.py
│   ├── build_features.py
│   ├── train_models.py
│   ├── generate_figures.py
│   └── plot_results.py
├── tests/
├── requirements-pi.txt
├── requirements-analysis.txt
├── ST1_stage1_README.txt
├── ST1_ml_README.txt
└── LICENSE
```

- `documentation/` — Full report and assembly illustrations.
- `experiments/` — Raw spectral measurements, processed datasets and metadata.
- `hardware/` — OpenSCAD design files and printable STL models.
- `models/` — Machine learning evaluation outputs.
- `report/` — Original image assets and experimental figures.
- `software/` — Acquisition, preprocessing, training and plotting scripts.
- `tests/` — Feature engineering tests.

Additional instructions are available in the [preprocessing guide](ST1_stage1_README.txt) and [machine learning guide](ST1_ml_README.txt).

## Licence

See [LICENSE](LICENSE).