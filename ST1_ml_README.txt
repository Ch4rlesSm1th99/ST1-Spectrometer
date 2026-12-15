ST1 machine-learning baseline -- verified on the stage-1 features.csv.

Install: back up software/train_models.py, then replace it with this file.
Run from the project root: python software/train_models.py
Requires numpy, pandas, scikit-learn >=1.2 (SimpleImputer keep_empty_features), joblib.

Figure 5: pooled five-class experiment. A seeded 20% group holdout within
 each batch/juice stratum gives 131 train and 31 test sample IDs (59 and 13
 dilution groups). Group = batch, juice and concentration, a conservative
 proxy for unknown independent preparation IDs. The test groups are fixed
 before fitting, and never used for imputation, scaling or parameter tuning.
Figure 6: four shared classes. Seeded 25% group holdout in B1 gives 49 B1
 train and 27 B1 test IDs; the SAME fitted models are evaluated on all 68
 B2 IDs. This isolates training-set size and model from the test-domain
 comparison, but test class/concentration distributions differ. The pooled
 experiment is separate and uses B2, so B2 is not globally unseen.

For each experiment, compare 11 transmission (NIR removed for weak water
 reference), 12 scattering and 23 combined spectral features. No label,
 batch, run duration, QC status or replicate ID used as a predictor.
Training-only three-fold stratified group CV: multinomial logistic
 regression (C = 0.1, 1, 10, balanced accuracy selection) and ridge
 regression (alpha = 0.1, 1, 10, 100, MAE selection). Median imputation
 and standardisation are inside the model pipeline. Predictions are not
 clipped. The baseline regressors use spectra only, not true juice labels.
Dummy comparison: training-majority class and training-median concentration.

Outputs: models/{model_metrics,test_predictions,split_assignments,
 per_juice_metrics}.csv, training_metadata.json and six fitted .joblib
 files. The cross-batch equivalent is in models/cross_batch/. All nine
 result rows are in models/all_experiment_metrics.csv. Run locally to
 create compatible model binaries; none are supplied in this package.

Limitations: only two preparation batches; preparation age and person
 confounded, differences in concentration grids, dilution grouping is not
 verified independence. Small test groups and one fixed split; no formal
 significance claim. Shared calibration; no external reference validation.
Expected numerical results (reference_metrics.csv) generated on sklearn
 1.8.0; small software-version differences may occur. Do not adjust the
 seed or hyperparameters to improve held-out results.
