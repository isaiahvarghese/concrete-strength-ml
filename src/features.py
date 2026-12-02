"""Physics-informed feature engineering and physical-plausibility checks.

Design rule: everything in this module is a *stateless, row-wise* transform.
Nothing here learns a statistic (mean, median, scale) from the data, so it
cannot leak information from the test set. Anything that does learn from data
(imputation, scaling) lives inside the scikit-learn ``Pipeline`` in
``src/train_evaluate.py`` and is fit on training folds only.

Run ``python -m src.features`` from the repository root for a quick report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)

# Cementitious materials: portland cement plus the two supplementary
# cementitious materials (SCMs) in this dataset, ground-granulated blast-furnace
# slag and fly ash.
BINDER_COLUMNS: Final[tuple[str, ...]] = ("cement", "blast_furnace_slag", "fly_ash")
# All seven mixture ingredients (kg per m^3 of concrete); age is excluded.
COMPONENT_COLUMNS: Final[tuple[str, ...]] = (
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
)

TOTAL_BINDER: Final[str] = "total_binder"
WATER_CEMENT_RATIO: Final[str] = "water_cement_ratio"
WATER_BINDER_RATIO: Final[str] = "water_binder_ratio"
LOG_AGE: Final[str] = "log_age"
ENGINEERED_FEATURES: Final[tuple[str, ...]] = (
    TOTAL_BINDER,
    WATER_CEMENT_RATIO,
    WATER_BINDER_RATIO,
    LOG_AGE,
)
MODEL_FEATURES: Final[tuple[str, ...]] = (*FEATURE_COLUMNS, *ENGINEERED_FEATURES)

# Heuristic plausibility bounds. Violations are reported as warnings, never
# silently "fixed": an unusual value is a prompt to inspect, not to delete.
WC_TYPICAL_RANGE: Final[tuple[float, float]] = (0.20, 1.00)
FRESH_DENSITY_RANGE_KG_M3: Final[tuple[float, float]] = (2000.0, 2700.0)
MAX_PLAUSIBLE_STRENGTH_MPA: Final[float] = 150.0


@dataclass(frozen=True)
class AnomalyReport:
    """Outcome of the data-quality and physical-plausibility checks.

    Attributes:
        n_rows: Number of rows inspected.
        missing_by_column: Count of NaNs per column (only columns with any).
        n_duplicate_rows: Rows identical to an earlier row in every column.
        errors: Physically impossible conditions (e.g. negative mass); the
            pipeline refuses to continue when any are present.
        warnings: Unusual but possible conditions; kept in the data and reported.
    """

    n_rows: int
    missing_by_column: dict[str, int]
    n_duplicate_rows: int
    errors: dict[str, int]
    warnings: dict[str, int]

    @property
    def n_missing_total(self) -> int:
        """Total number of missing cells."""
        return sum(self.missing_by_column.values())

    @property
    def has_errors(self) -> bool:
        """True if any physically impossible condition was found."""
        return bool(self.errors)

    def format(self) -> str:
        """Human-readable multi-line summary."""

        def fmt(counts: dict[str, int]) -> str:
            return ", ".join(f"{key}={n}" for key, n in counts.items()) or "none"

        return "\n".join(
            [
                f"Rows inspected          : {self.n_rows}",
                f"Missing values (cells)  : {self.n_missing_total} ({fmt(self.missing_by_column)})",
                f"Exact duplicate rows    : {self.n_duplicate_rows}",
                f"Physically impossible   : {fmt(self.errors)}",
                f"Unusual (kept, inspect) : {fmt(self.warnings)}",
            ]
        )


def _record(bucket: dict[str, int], label: str, mask: pd.Series) -> None:
    """Store the number of True entries in ``mask`` under ``label`` if non-zero."""
    count = int(mask.sum())
    if count:
        bucket[label] = count


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise ratio that yields NaN (not inf) where the denominator <= 0."""
    return numerator / denominator.where(denominator > 0)


def check_physical_anomalies(df: pd.DataFrame) -> AnomalyReport:
    """Screen a raw frame for missing values and physically implausible rows.

    Impossible conditions (``errors``): negative ingredient mass, non-positive
    water (concrete cannot be mixed or hydrate without it), non-positive age or
    non-positive measured strength.

    Unusual conditions (``warnings``): zero cement (the water/cement ratio is
    undefined), water/cement outside a typical range, total ingredient mass per
    m^3 outside the range of real fresh concrete, and implausibly high strength.

    Missing values are only *reported* here. Imputation learns a statistic and
    therefore belongs inside the cross-validated Pipeline.
    """
    missing = df.isna().sum()
    missing_by_column = {col: int(n) for col, n in missing.items() if n > 0}

    errors: dict[str, int] = {}
    warnings: dict[str, int] = {}

    # NaN compares False in every inequality below, so missing cells are never
    # miscounted as violations.
    for col in COMPONENT_COLUMNS:
        _record(errors, f"negative_{col}", df[col] < 0)
    for col in ("water", "age", TARGET_COLUMN):
        _record(errors, f"non_positive_{col}", df[col] <= 0)

    _record(warnings, "zero_cement", df["cement"] == 0)

    wc = _safe_ratio(df["water"], df["cement"])
    low, high = WC_TYPICAL_RANGE
    _record(warnings, f"water_cement_outside_{low:g}-{high:g}", (wc < low) | (wc > high))

    # The seven ingredients are given per m^3 of finished concrete, so they
    # should sum to roughly the fresh density (~2200-2500 kg/m^3).
    total_mass = df[list(COMPONENT_COLUMNS)].sum(axis=1, skipna=False)
    d_low, d_high = FRESH_DENSITY_RANGE_KG_M3
    _record(
        warnings,
        f"total_mass_outside_{d_low:g}-{d_high:g}_kg_m3",
        (total_mass < d_low) | (total_mass > d_high),
    )
    _record(
        warnings,
        f"strength_above_{MAX_PLAUSIBLE_STRENGTH_MPA:g}_MPa",
        df[TARGET_COLUMN] > MAX_PLAUSIBLE_STRENGTH_MPA,
    )

    return AnomalyReport(
        n_rows=len(df),
        missing_by_column=missing_by_column,
        n_duplicate_rows=int(df.duplicated().sum()),
        errors=errors,
        warnings=warnings,
    )


def add_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append domain-specific features to a frame in the canonical schema.

    New columns
    -----------
    total_binder : cement + blast-furnace slag + fly ash (kg/m^3)
        The reactive, cementitious fraction. Strength comes from hydration (and
        pozzolanic / slag reactions) producing calcium-silicate-hydrate gel, so
        the *total* binder available to react is more informative than cement
        alone in a dataset where slag and fly ash partly replace cement.

    water_cement_ratio : water / cement (dimensionless)
        Abrams' law (1918): f_c ~ A / B^(w/c). Mixing water beyond what hydration
        consumes leaves capillary pores behind, and porosity governs strength, so
        strength falls roughly exponentially as w/c rises. It is the single most
        important mixture parameter in concrete design. NaN where cement is zero.

    water_binder_ratio : water / total_binder (dimensionless)
        Extension of Abrams' w/c to mixes containing SCMs; it keeps the
        porosity argument valid when part of the cement is replaced.

    log_age : ln(age in days)
        Hydration kinetics make strength gain roughly proportional to log-time at
        moderate ages. The log transform is irrelevant to tree models but gives
        the linear baseline a fair chance.

    Missing inputs propagate to NaN (``skipna=False``) so the Pipeline imputer,
    not this function, decides how to fill them.

    Returns:
        A copy of ``df`` with the four engineered columns appended.
    """
    out = df.copy()
    out[TOTAL_BINDER] = out[list(BINDER_COLUMNS)].sum(axis=1, skipna=False)
    out[WATER_CEMENT_RATIO] = _safe_ratio(out["water"], out["cement"])
    out[WATER_BINDER_RATIO] = _safe_ratio(out["water"], out[TOTAL_BINDER])
    # Non-positive ages are rejected upstream; .where() keeps log() warning-free.
    out[LOG_AGE] = np.log(out["age"].where(out["age"] > 0))
    return out


def prepare_modeling_data(
    raw: pd.DataFrame, *, drop_duplicates: bool = True
) -> tuple[pd.DataFrame, pd.Series, AnomalyReport]:
    """Validate, clean and featurise the raw frame for modeling.

    Steps: (1) run the anomaly checks and refuse physically impossible data;
    (2) optionally drop exact duplicate rows; (3) add engineered features.

    Duplicates are removed *before* the train/test split on purpose: an identical
    row landing on both sides of the split would let the model "predict" a test
    point it has memorised, inflating the holdout score. Removing exact copies is
    a data-cleaning step, not a learned statistic, so it is not itself leakage.

    Args:
        raw: Frame in the canonical schema from ``load_concrete_data``.
        drop_duplicates: Drop rows identical in every column (keep the first).

    Returns:
        ``(X, y, report)``: float feature matrix with ``MODEL_FEATURES`` columns,
        the strength target in MPa, and the anomaly report for the raw data.

    Raises:
        ValueError: If physically impossible values are present.
    """
    report = check_physical_anomalies(raw)
    logger.debug("Data-quality report:\n%s", report.format())
    if report.has_errors:
        raise ValueError(
            "Physically impossible values detected; fix the data first: "
            f"{report.errors}"
        )

    data = raw
    if drop_duplicates and report.n_duplicate_rows:
        data = raw.drop_duplicates().reset_index(drop=True)
        logger.info(
            "Dropped %d exact duplicate rows (%d -> %d).",
            report.n_duplicate_rows,
            len(raw),
            len(data),
        )

    engineered = add_physical_features(data)
    X = engineered[list(MODEL_FEATURES)].astype(float)
    y = engineered[TARGET_COLUMN].astype(float)
    return X, y, report


if __name__ == "__main__":
    from src.data_loader import load_concrete_data

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    features, target, anomaly_report = prepare_modeling_data(load_concrete_data())
    print(anomaly_report.format())
    print("\nEngineered feature summary:")
    print(features[list(ENGINEERED_FEATURES)].describe().round(3).to_string())
