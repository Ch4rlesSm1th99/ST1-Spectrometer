ST1 stage 1 — tested against the uploaded experimental archive.

Extract into the ST1-Spectrometer project root. The only existing source file
replaced is software/build_features.py (back it up first). All original raw
files and the original run/sample manifests are unchanged.

From project root:
  python software/build_features.py

Default: juice_20261213; discard spectrum 1; use spectra 2–11 per run
(including calibration); require 10 usable spectra. For sensitivity analysis,
use --max-readings 0 with separate --output and --qc-output paths.

The sample manifest in the supplied archive is empty; the script derives
labels from measured IDs and saves a separate sample_manifest_derived.csv.
Preparation IDs remain blank because actual independent preparation
identities are unknown. dilution_group is a conservative grouping proxy
(batch, juice, concentration), not evidence of independent preparations.

Transmission: apparent absorbance -log10((S-D)/(W-D)).
Water net reference >=10 counts and >=5 times quadrature SD of reference
and dark; positive sample net signal and >=3 times quadrature SE of
sample and dark. The latter is a heuristic screening rule, not a validated
limit of detection; serial correlation may reduce effective sample count.
Negative absorbance is retained and flagged. Scattering: S-W counts;
negative/low-contrast values retained and flagged (threshold 3 times
quadrature SE of sample and water). No drift correction can be validated
from the single calibration set. No clipping or missing-value imputation
has been applied at this stage.

features.csv, feature_qc.csv and sample_manifest_derived.csv are generated
by the revised script. master_raw.csv and run_qc.csv are additional
audit exports generated during review of the uploaded ZIP, not generated
by build_features.py. master_raw.csv includes all raw spectra (including
discarded readings and calibration runs) and a primary-window flag.

Archive CRC test passed; main session 328 complete runs, 162 paired
sample IDs, 4 calibration runs, 5348 raw spectra, no flagged saturation.
All main-session run IDs, metadata, counts and indices checked.
162 x 24 candidate spectral feature matrix; one transmission channel
(NIR) is entirely missing owing to weak reference. No sample has zero
usable transmission channels. ML not yet trained.
