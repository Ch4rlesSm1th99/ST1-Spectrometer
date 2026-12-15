"""ST1: dilution-group-disjoint modality ablation and batch-transfer evaluation.
Run from project root: python software/train_models.py
Figure 5: five classes, pooled batches, grouped holdout.
Figure 6: four shared classes, one B1-trained model evaluated on held-out B1
and all B2 samples. Separate experiments, not a global untouched B2 test.
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent

CHANNELS = (
    "f1", "f2", "fz", "f3", "f4", "f5",
    "fy", "fxl", "f6", "f7", "f8", "nir"
)

# NIR transmission is excluded a priori: its water reference failed QC.
TRANSMISSION = [f"trans_A_{ch}" for ch in CHANNELS if ch != "nir"]
SCATTERING = [f"scatter_{ch}" for ch in CHANNELS]

FEATURE_SETS = {
    "transmission": TRANSMISSION,
    "scattering": SCATTERING,
    "combined": TRANSMISSION + SCATTERING,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'experiments/processed/features.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'models')
    parser.add_argument('--test-size', type=float, default=.20)
    parser.add_argument('--within-test-size', type=float, default=.25)
    parser.add_argument('--cv-folds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not (0 < args.test_size < .5 and 0 < args.within_test_size < .5):
        parser.error('Test fractions must be between 0 and 0.5.')
    if args.cv_folds < 2:
        parser.error('At least two CV folds are required.')
    return args


def load_dataset(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature dataset not found: {path}\n"
            "Run build_features.py after collecting measurements, "
            "or use a clearly labelled synthetic test dataset."
        )

    df = pd.read_csv(path, dtype={
        "sample_id": str,
        "juice_type": str,
        "preparation_id": str,
        "batch_id": str,
    })

    required = {
        "sample_id",
        "juice_type",
        "fraction_pct",
        *TRANSMISSION,
        *SCATTERING,
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Feature dataset missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Feature dataset is empty.")

    for column in ("sample_id", "juice_type"):
        if (
            df[column].isna().any()
            or df[column].astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"Missing values in {column}.")

        df[column] = df[column].str.strip()

    if df["sample_id"].duplicated().any():
        raise ValueError(
            "Duplicate sample IDs detected. "
            "Each physical sample must have one feature row."
        )

    df["fraction_pct"] = pd.to_numeric(
        df["fraction_pct"], errors="coerce"
    )

    if (
        not np.isfinite(df["fraction_pct"].to_numpy()).all()
        or not df["fraction_pct"].between(0, 100).all()
    ):
        raise ValueError(
            "Concentrations must be numeric percentages from 0 to 100."
        )

    for feature in TRANSMISSION + SCATTERING:
        df[feature] = pd.to_numeric(
            df[feature], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    for name, columns in (
        ("transmission", TRANSMISSION),
        ("scattering", SCATTERING),
    ):
        empty_rows = df[columns].notna().sum(axis=1) == 0

        if empty_rows.any():
            bad_ids = df.loc[empty_rows, "sample_id"].tolist()
            raise ValueError(
                f"Samples with no usable {name} channels: {bad_ids}. "
                "Review the feature QC report."
            )

    if df["juice_type"].nunique() < 2:
        raise ValueError(
            "At least two juice classes are required for classification."
        )

    return df


def make_cv_splits(y_train, groups_train, args):
    """Create explicit folds for both ML tasks."""

    all_classes = set(y_train)

    # Try multiple reproducible shuffles, because small grouped
    # datasets can otherwise place a rare class in one fold.
    for offset in range(100):
        cv = StratifiedGroupKFold(
            n_splits=args.cv_folds,
            shuffle=True,
            random_state=args.seed + offset,
        )

        folds = list(cv.split(
            np.zeros((len(y_train), 1)),
            y_train,
            groups_train,
        ))

        if all(
            set(y_train[train]) == all_classes
            and set(y_train[valid]) == all_classes
            and not (
                set(groups_train[train])
                & set(groups_train[valid])
            )
            for train, valid in folds
        ):
            return folds

    raise ValueError(
        "Could not construct valid stratified group CV folds. "
        "More independent groups per flavour may be necessary."
    )


def make_pipeline(model):
    """
    Fit imputation and scaling only on each training fold.
    """

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def fit_classifier(X, y, folds):
    pipeline = make_pipeline(
        LogisticRegression(
            solver="lbfgs",
            max_iter=3000,
        )
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "model__C": [0.1, 1.0, 10.0],
        },
        cv=folds,
        scoring="balanced_accuracy",
        refit=True,
        n_jobs=1,
        error_score="raise",
    )

    search.fit(X, y)
    return search


def fit_regressor(X, y, folds):
    pipeline = make_pipeline(Ridge())

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "model__alpha": [0.1, 1.0, 10.0, 100.0],
        },
        cv=folds,
        scoring="neg_mean_absolute_error",
        refit=True,
        n_jobs=1,
        error_score="raise",
    )

    search.fit(X, y)
    return search


def finite_metric(value):
    return round(float(value), 6) if math.isfinite(value) else None


def validate_groups(df):
    required = {'dilution_group', 'batch_id', 'juice_type', 'fraction_pct'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing metadata: {required - set(df.columns)}')
    if df[list(required)].isna().any().any():
        raise ValueError('Missing grouping metadata')
    for column in ('batch_id', 'dilution_group'):
        if df[column].astype(str).str.strip().eq('').any():
            raise ValueError(f'Blank {column}')
    keys = ['batch_id', 'juice_type', 'fraction_pct']
    if (df.groupby('dilution_group')[keys].nunique() > 1).any().any():
        raise ValueError('Inconsistent dilution group')
    if (df.groupby(keys)['dilution_group'].nunique() != 1).any():
        raise ValueError('Same batch/juice/concentration assigned multiple groups')
    if set(df.batch_id) != {'B1', 'B2'}:
        raise ValueError('Expected B1 and B2')


def grouped_holdout(df, fraction, seed, cv_folds):
    """Sample entire dilution groups within each batch/juice stratum.

    The number of held-out groups is rounded half up. No spectra, model
    results or predicted values are consulted to choose the split.
    """
    rng = np.random.default_rng(seed)
    test_groups = []
    for (_, _), stratum in df.groupby(['batch_id', 'juice_type'], sort=True):
        groups = np.array(sorted(stratum.dilution_group.unique()))
        n = max(1, int(np.floor(fraction * len(groups) + .5)))
        if len(groups) - n < cv_folds:
            raise ValueError('Too few training groups in a batch/juice stratum')
        test_groups.extend(rng.choice(groups, n, replace=False).tolist())
    is_test = df.dilution_group.isin(test_groups).to_numpy()
    train_idx = np.flatnonzero(~is_test)
    test_idx = np.flatnonzero(is_test)
    assert not set(df.iloc[train_idx].dilution_group) & set(df.iloc[test_idx].dilution_group)
    return train_idx, test_idx


def run_experiment(df, train_idx, test_sets, output, args, experiment):
    """Fit each modality once; evaluate on all named test sets."""
    output.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    train = df.iloc[train_idx]
    labels = sorted(train.juice_type.unique())
    y_class = train.juice_type.to_numpy()
    y_reg = train.fraction_pct.to_numpy(dtype=float)
    groups = train.dilution_group.to_numpy()
    folds = make_cv_splits(y_class, groups, args)
    # Save full split and fold assignments for reproducibility.
    assignment = df[['sample_id', 'batch_id', 'juice_type', 'fraction_pct', 'dilution_group']].copy()
    assignment['split'] = ''
    assignment['cv_validation_fold'] = -1
    assignment.loc[train_idx, 'split'] = 'train'
    for k, (fit, valid) in enumerate(folds):
        assert not set(groups[fit]) & set(groups[valid])
        assignment.loc[train_idx[valid], 'cv_validation_fold'] = k
    for name, idx in test_sets.items():
        test = df.iloc[idx]
        assert not set(train.dilution_group) & set(test.dilution_group)
        assert not set(train.sample_id) & set(test.sample_id)
        assert set(test.juice_type) == set(labels)
        assert assignment.loc[idx, 'split'].eq('').all()
        assignment.loc[idx, 'split'] = name
    assert assignment.split.ne('').all()
    assignment.to_csv(output/'split_assignments.csv', index=False)
    majority = train.juice_type.value_counts().sort_index().idxmax()
    median = float(np.median(y_reg))
    seen = set(zip(train.juice_type, train.fraction_pct))
    metrics, predictions, per_juice = [], [], []
    for feature_set, columns in FEATURE_SETS.items():
        class_search = fit_classifier(train[columns], y_class, folds)
        reg_search = fit_regressor(train[columns], y_reg, folds)
        classifier, regressor = class_search.best_estimator_, reg_search.best_estimator_
        joblib.dump(classifier, output/f'classifier_{feature_set}.joblib')
        joblib.dump(regressor, output/f'regressor_{feature_set}.joblib')
        for evaluation, idx in test_sets.items():
            test = df.iloc[idx]
            yt = test.juice_type.to_numpy()
            yr = test.fraction_pct.to_numpy(dtype=float)
            pc = classifier.predict(test[columns])
            pr = regressor.predict(test[columns])  # no label-informed clipping
            row = dict(experiment=experiment, evaluation=evaluation, feature_set=feature_set,
                       n_features=len(columns), n_train=len(train), n_test=len(test),
                       n_train_groups=train.dilution_group.nunique(), n_test_groups=test.dilution_group.nunique(),
                       classification_accuracy=accuracy_score(yt, pc),
                       classification_balanced_accuracy=balanced_accuracy_score(yt, pc),
                       classification_macro_f1=f1_score(yt, pc, average='macro', labels=labels, zero_division=0),
                       regression_mae=mean_absolute_error(yr, pr),
                       regression_rmse=math.sqrt(mean_squared_error(yr, pr)),
                       regression_r2=r2_score(yr, pr),
                       cv_balanced_accuracy=class_search.best_score_,
                       cv_regression_mae=-reg_search.best_score_,
                       best_logistic_C=class_search.best_params_['model__C'],
                       best_ridge_alpha=reg_search.best_params_['model__alpha'],
                       dummy_accuracy=accuracy_score(yt, np.repeat(majority, len(test))),
                       dummy_macro_f1=f1_score(yt, np.repeat(majority, len(test)), average='macro', labels=labels, zero_division=0),
                       dummy_regression_mae=mean_absolute_error(yr, np.repeat(median, len(test))))
            metrics.append(row)
            for i, (_, sample) in enumerate(test.iterrows()):
                predictions.append(dict(experiment=experiment, evaluation=evaluation,
                                        feature_set=feature_set, sample_id=sample.sample_id,
                                        batch_id=sample.batch_id, group_id=sample.dilution_group,
                                        true_juice_type=yt[i], predicted_juice_type=pc[i],
                                        true_fraction_pct=yr[i], predicted_fraction_pct=pr[i],
                                        concentration_seen_in_training=(yt[i], yr[i]) in seen))
            for juice in labels:
                mask = yt == juice
                per_juice.append(dict(experiment=experiment, evaluation=evaluation, feature_set=feature_set,
                                      juice_type=juice, n_test=int(mask.sum()),
                                      classification_recall=accuracy_score(yt[mask], pc[mask]),
                                      regression_mae=mean_absolute_error(yr[mask], pr[mask])))
            print(f'{experiment:12s} {evaluation:12s} {feature_set:12s} '
                  f'n={len(test):3d} Acc={row["classification_accuracy"]:.3f} '
                  f'F1={row["classification_macro_f1"]:.3f} '
                  f'MAE={row["regression_mae"]:.2f} pp R2={row["regression_r2"]:.3f}')
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(output/'model_metrics.csv', index=False, float_format='%.8g')
    pd.DataFrame(predictions).to_csv(output/'test_predictions.csv', index=False, float_format='%.8g')
    pd.DataFrame(per_juice).to_csv(output/'per_juice_metrics.csv', index=False, float_format='%.8g')
    metadata = dict(experiment=experiment, created_utc=datetime.now(timezone.utc).isoformat(),
                    input_file=str(args.input), seed=args.seed, cv_folds=args.cv_folds,
                    test_size_requested=(args.test_size if experiment=='pooled' else args.within_test_size),
                    group_column='dilution_group', group_definition='batch/juice/concentration; proxy, not verified independent preparation',
                    split_rule='Within each batch/juice stratum, randomly hold out rounded fraction of groups; seed fixed before fitting.',
                    n_train=len(train), n_train_groups=int(train.dilution_group.nunique()),
                    n_test={k:len(v) for k,v in test_sets.items()}, juice_classes=labels,
                    feature_sets=FEATURE_SETS, sklearn_version=sklearn.__version__,
                    selection={'classifier':'training CV balanced accuracy', 'regressor':'training CV negative MAE'},
                    preprocessing='training-fold median imputation and standardisation; NIR transmission excluded for weak blank; no prediction clipping',
                    batch_transfer_note='same B1 training subset for held-out B1 and all B2; B2 is not globally unseen across the separate pooled experiment')
    (output/'training_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metrics_df


def main():
    args = parse_args()
    df = load_dataset(args.input).sort_values('sample_id').reset_index(drop=True)
    validate_groups(df)
    # Figure 5: independent dilution groups, but both preparation batches represented.
    train, test = grouped_holdout(df, args.test_size, args.seed, args.cv_folds)
    pooled = run_experiment(df, train, {'test':test}, args.output_dir, args, 'pooled')
    # Figure 6: compare held-out B1 with B2 using exactly the same fitted B1 models.
    shared = set(df.loc[df.batch_id=='B1','juice_type']) & set(df.loc[df.batch_id=='B2','juice_type'])
    transfer = df[df.juice_type.isin(shared)].reset_index(drop=True)
    b1_idx = np.flatnonzero(transfer.batch_id.eq('B1'))
    b2_idx = np.flatnonzero(transfer.batch_id.eq('B2'))
    tr, te = grouped_holdout(transfer.iloc[b1_idx], args.within_test_size, args.seed, args.cv_folds)
    cross = run_experiment(transfer, b1_idx[tr], {'within_B1':b1_idx[te], 'cross_B2':b2_idx},
                           args.output_dir/'cross_batch', args, 'batch_transfer')
    pd.concat([pooled, cross], ignore_index=True).to_csv(args.output_dir/'all_experiment_metrics.csv', index=False, float_format='%.8g')
    print('Saved trained models, metrics, predictions and split assignments to', args.output_dir)


if __name__ == '__main__':
    main()
