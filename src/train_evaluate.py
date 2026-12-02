"""Model comparison, holdout evaluation and feature-importance extraction.

Protocol
--------
1. Load -> validate -> featurise (``src/data_loader.py``, ``src/features.py``).
2. 80/20 train/test split, ``random_state=42``. The test set is untouched until
   a single model has been chosen.
3. Compare Linear Regression (baseline), Random Forest and Gradient Boosting
   with 5-fold cross-validation on the TRAINING data only.
4. Pick the model with the lowest mean CV RMSE, refit it on the full training
   set, and score it once on the holdout set (RMSE, MAE, R^2).
5. Report impurity-based and permutation feature importances.

Leakage control: imputation and scaling are steps inside each ``Pipeline``, so
cross-validation refits them on every training fold and the holdout set only
ever sees statistics learned from training data.

Usage (from the repository root)::

    python -m src.train_evaluate
    python src/train_evaluate.py --data-path /path/to/Concrete_Data.xls
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):  # launched as `python src/train_evaluate.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import PROJECT_ROOT, DataLoadError, load_concrete_data  # noqa: E402
from src.features import AnomalyReport, prepare_modeling_data  # noqa: E402

logger = logging.getLogger(__name__)

RANDOM_STATE: Final[int] = 42
TEST_SIZE: Final[float] = 0.20
CV_FOLDS: Final[int] = 5
N_PERMUTATION_REPEATS: Final[int] = 30
DEFAULT_OUTPUT_DIR: Final[Path] = PROJECT_ROOT / "reports"
DEFAULT_MODEL_DIR: Final[Path] = PROJECT_ROOT / "models"


@dataclass
class ExperimentResult:
    """Everything produced by one run of the experiment."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    anomaly_report: AnomalyReport
    n_duplicates_dropped: int
    cv_results: pd.DataFrame
    best_model_name: str
    best_model: Pipeline
    holdout_metrics: dict[str, float]
    y_pred: pd.Series
    feature_importances: pd.DataFrame


def build_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Return the candidate models as unfitted Pipelines.

    Every pipeline starts with a median imputer (a no-op on the published
    dataset, which has no missing values, but it keeps the pipeline safe for
    new data and demonstrates leakage-free preprocessing). Only the linear model
    gets a scaler: tree ensembles split on thresholds and are invariant to
    monotonic rescaling of features.

    No hyperparameter search is performed; the settings are reasonable defaults
    so that the comparison reflects model families, not tuning effort.
    """
    median_imputer = SimpleImputer(strategy="median")
    return {
        # total_binder is an exact linear combination of three raw columns, so the
        # design matrix is rank-deficient. LinearRegression (least squares via SVD)
        # returns the minimum-norm solution: predictions are unaffected, but
        # individual coefficients are not interpretable. Fine for a baseline.
        "Linear Regression": Pipeline(
            [
                ("imputer", clone(median_imputer)),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", clone(median_imputer)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=500, n_jobs=-1, random_state=random_state
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("imputer", clone(median_imputer)),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=500,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.8,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """RMSE and MAE (both in MPa) and the coefficient of determination R^2."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cross_validate_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Score every model with K-fold CV on the training data.

    All models see identical folds (same seeded ``KFold``), so differences are
    paired and not an artefact of different splits. Because the imputer/scaler
    are Pipeline steps, they are re-fit on each training fold.

    Returns:
        Frame indexed by model name, sorted by mean CV RMSE (best first), with
        the mean and the fold-to-fold standard deviation (ddof=1) of each metric.
    """
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    rows = []
    for name, pipeline in models.items():
        logger.info("Cross-validating %s (%d folds)...", name, n_splits)
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring, error_score="raise"
        )
        rmse, mae, r2 = (
            -scores["test_rmse"],
            -scores["test_mae"],
            scores["test_r2"],
        )
        rows.append(
            {
                "model": name,
                "cv_rmse_mean": rmse.mean(),
                "cv_rmse_std": rmse.std(ddof=1),
                "cv_mae_mean": mae.mean(),
                "cv_mae_std": mae.std(ddof=1),
                "cv_r2_mean": r2.mean(),
                "cv_r2_std": r2.std(ddof=1),
            }
        )
    return pd.DataFrame(rows).set_index("model").sort_values("cv_rmse_mean")


def compute_feature_importances(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    n_repeats: int = N_PERMUTATION_REPEATS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Impurity-based and permutation feature importances for a fitted Pipeline.

    * ``impurity_importance``: the tree model's built-in mean-decrease-in-impurity
      (NaN for non-tree models). Computed on training data and biased toward
      continuous, high-cardinality features.
    * ``permutation_rmse_increase_*``: how much holdout RMSE (MPa) rises when one
      feature is shuffled. Model-agnostic and measured on unseen data, so rows
      are sorted by it.

    Caveat: cement, water, total_binder and the two ratios are strongly related,
    so importance is shared among them. Read these as a group, not one by one.
    """
    estimator = model.named_steps["model"]
    impurity = pd.Series(dtype=float)
    if hasattr(estimator, "feature_importances_"):
        names = model[:-1].get_feature_names_out()
        impurity = pd.Series(estimator.feature_importances_, index=names)

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": X_test.columns,
            "impurity_importance": X_test.columns.map(impurity),
            "permutation_rmse_increase_mean": perm.importances_mean,
            "permutation_rmse_increase_std": perm.importances_std,
        }
    )
    return table.sort_values(
        "permutation_rmse_increase_mean", ascending=False
    ).reset_index(drop=True)


def run_experiment(
    *,
    data_path: str | Path | None = None,
    refresh: bool = False,
    drop_duplicates: bool = True,
    random_state: int = RANDOM_STATE,
) -> ExperimentResult:
    """Run the full load -> featurise -> split -> CV -> holdout -> importance flow."""
    raw = load_concrete_data(local_path=data_path, refresh=refresh)
    X, y, report = prepare_modeling_data(raw, drop_duplicates=drop_duplicates)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=random_state
    )

    models = build_models(random_state)
    cv_results = cross_validate_models(models, X_train, y_train, random_state=random_state)

    # Select on CV only. Scoring all candidates on the holdout set would turn the
    # test set into a second validation set and bias the final estimate upward.
    best_name = str(cv_results.index[0])
    best_model = clone(models[best_name]).fit(X_train, y_train)
    y_pred = pd.Series(best_model.predict(X_test), index=X_test.index, name="predicted")
    holdout = regression_metrics(y_test, y_pred)

    importances = compute_feature_importances(
        best_model, X_test, y_test, random_state=random_state
    )
    return ExperimentResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        anomaly_report=report,
        n_duplicates_dropped=report.n_duplicate_rows if drop_duplicates else 0,
        cv_results=cv_results,
        best_model_name=best_name,
        best_model=best_model,
        holdout_metrics=holdout,
        y_pred=y_pred,
        feature_importances=importances,
    )


def to_markdown_table(df: pd.DataFrame, float_fmt: str = "{:.3f}") -> str:
    """Render a DataFrame (index included) as a GitHub-flavoured Markdown table."""

    def fmt(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return "-" if np.isnan(value) else float_fmt.format(value)
        return str(value)

    frame = df.reset_index()
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = [
        "| " + " | ".join(fmt(v) for v in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def _cv_display_table(cv_results: pd.DataFrame) -> pd.DataFrame:
    """Format CV results as 'mean +/- std' strings for the console / README."""

    def pm(mean: str, std: str) -> pd.Series:
        return cv_results[mean].map("{:.3f}".format) + " ± " + cv_results[std].map(
            "{:.3f}".format
        )

    return pd.DataFrame(
        {
            "CV RMSE (MPa)": pm("cv_rmse_mean", "cv_rmse_std"),
            "CV MAE (MPa)": pm("cv_mae_mean", "cv_mae_std"),
            "CV R²": pm("cv_r2_mean", "cv_r2_std"),
        }
    )


def print_report(result: ExperimentResult, *, top_n: int = 12) -> None:
    """Print console output formatted so tables can be pasted straight into the README."""
    bar = "=" * 72
    n_train, n_test = len(result.X_train), len(result.X_test)
    print(bar)
    print("CONCRETE COMPRESSIVE STRENGTH - MODELING PIPELINE")
    print(bar)
    print(
        f"Python {platform.python_version()} | scikit-learn {sklearn.__version__} | "
        f"numpy {np.__version__} | pandas {pd.__version__}"
    )
    print(
        f"Split: {1 - TEST_SIZE:.0%}/{TEST_SIZE:.0%} (random_state={RANDOM_STATE}) | "
        f"CV: {CV_FOLDS}-fold KFold(shuffle=True) on training data only"
    )
    print(
        f"Rows: train={n_train}, test={n_test} "
        f"(exact duplicates dropped before split: {result.n_duplicates_dropped})"
    )
    print(f"Features ({result.X_train.shape[1]}): {', '.join(result.X_train.columns)}")

    print("\n--- Data-quality report (raw data) ---")
    print(result.anomaly_report.format())

    print("\n--- 5-fold cross-validation (training set), sorted by RMSE ---")
    print(to_markdown_table(_cv_display_table(result.cv_results)))

    print(f"\nSelected model (lowest mean CV RMSE): {result.best_model_name}")

    print("\n--- Holdout test-set performance (evaluated once) ---")
    metrics = result.holdout_metrics
    holdout_table = pd.DataFrame(
        {"RMSE (MPa)": [metrics["rmse"]], "MAE (MPa)": [metrics["mae"]], "R²": [metrics["r2"]]},
        index=pd.Index([result.best_model_name], name="model"),
    )
    print(to_markdown_table(holdout_table))

    print(f"\n--- Feature importances (top {top_n}, sorted by permutation importance) ---")
    shown = result.feature_importances.head(top_n).set_index("feature")
    shown = shown.rename(
        columns={
            "impurity_importance": "impurity",
            "permutation_rmse_increase_mean": "perm. ΔRMSE (MPa)",
            "permutation_rmse_increase_std": "± std",
        }
    )
    print(to_markdown_table(shown, float_fmt="{:.4f}"))


def save_artifacts(
    result: ExperimentResult, output_dir: Path, model_dir: Path
) -> list[Path]:
    """Write metrics, predictions, importances and the fitted model to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    cv_path = output_dir / "cv_results.csv"
    result.cv_results.to_csv(cv_path)

    importance_path = output_dir / "feature_importances.csv"
    result.feature_importances.to_csv(importance_path, index=False)

    predictions_path = output_dir / "test_predictions.csv"
    pd.DataFrame(
        {
            "actual": result.y_test,
            "predicted": result.y_pred,
            "residual": result.y_test - result.y_pred,
        }
    ).to_csv(predictions_path, index_label="row_id")

    metrics_path = output_dir / "holdout_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "best_model": result.best_model_name,
                "holdout": result.holdout_metrics,
                "n_train": len(result.X_train),
                "n_test": len(result.X_test),
                "n_duplicates_dropped": result.n_duplicates_dropped,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "cv_folds": CV_FOLDS,
                "versions": {
                    "python": platform.python_version(),
                    "scikit-learn": sklearn.__version__,
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                },
            },
            indent=2,
        )
        + "\n"
    )

    model_path = model_dir / "best_model.joblib"
    joblib.dump(result.best_model, model_path)
    return [cv_path, importance_path, predictions_path, metrics_path, model_path]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate concrete compressive-strength models."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Local CSV/Excel file to use instead of downloading from UCI.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore the cached dataset and download it again.",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep exact duplicate rows (default: drop them before the split).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        result = run_experiment(
            data_path=args.data_path,
            refresh=args.refresh,
            drop_duplicates=not args.keep_duplicates,
        )
    except (DataLoadError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    print_report(result)
    saved = save_artifacts(result, args.output_dir, args.model_dir)
    print("\nSaved artifacts:")
    for path in saved:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
