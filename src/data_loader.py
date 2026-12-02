"""Data acquisition and structural validation for the UCI Concrete dataset.

Source
------
Yeh, I-C. (1998). "Modeling of strength of high-performance concrete using
artificial neural networks." Cement and Concrete Research, 28(12), 1797-1808.
UCI Machine Learning Repository, dataset id 165.

The dataset holds 1,030 laboratory concrete mixtures described by seven
mixture components (kg per m^3 of concrete), curing age (days) and the
measured compressive strength (MPa).

Loading strategy (first success wins)
-------------------------------------
1. ``local_path`` argument, if supplied (offline / air-gapped use).
2. Cached CSV in ``data/raw/`` written by a previous run.
3. The ``ucimlrepo`` package (``fetch_ucirepo(id=165)``).
4. Direct download of the UCI archive / Excel file.

Whatever the source, column names are normalised to a short, stable schema so
every downstream module relies on the same identifiers.

Scope note: this module only checks *structure* (schema, dtypes, non-empty).
Physical-plausibility checks live in ``src/features.py``.
"""

from __future__ import annotations

import io
import logging
import re
import urllib.request
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UCI_DATASET_ID: Final[int] = 165
FALLBACK_URLS: Final[tuple[str, ...]] = (
    "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.xls",
)
DOWNLOAD_TIMEOUT_S: Final[int] = 30
EXPECTED_N_ROWS: Final[int] = 1030

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_PATH: Final[Path] = (
    PROJECT_ROOT / "data" / "raw" / "concrete_compressive_strength.csv"
)

# Canonical schema. Mixture components are kg per m^3, age is days, strength is MPa.
FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
)
TARGET_COLUMN: Final[str] = "compressive_strength"
RAW_COLUMNS: Final[tuple[str, ...]] = (*FEATURE_COLUMNS, TARGET_COLUMN)

# The UCI Excel file uses long names ("Cement (component 1)(kg in a m^3 mixture)")
# while ucimlrepo uses short ones ("Cement"). Keyword matching handles both.
# Order matters: the first pattern that matches a column name wins.
_COLUMN_PATTERNS: Final[tuple[tuple[str, str], ...]] = (
    ("blast_furnace_slag", r"blast|slag"),
    ("fly_ash", r"fly"),
    ("superplasticizer", r"superplast"),
    ("coarse_aggregate", r"coarse"),
    ("fine_aggregate", r"fine"),
    ("compressive_strength", r"strength"),
    ("water", r"\bwater\b"),
    ("age", r"\bage\b"),
    ("cement", r"cement"),
)


class DataLoadError(RuntimeError):
    """Raised when the dataset cannot be obtained from any source."""


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to the canonical schema and coerce them to numeric.

    Args:
        df: Raw frame from any source (ucimlrepo, UCI Excel file, cached CSV).

    Returns:
        A new frame containing exactly ``RAW_COLUMNS`` in canonical order.

    Raises:
        ValueError: If a canonical column is missing, two source columns map to
            the same canonical name, or a column cannot be converted to numbers.
    """
    mapping: dict[str, str] = {}
    for original in df.columns:
        key = str(original).strip().lower()
        for canonical, pattern in _COLUMN_PATTERNS:
            if re.search(pattern, key):
                mapping[original] = canonical
                break

    renamed = df.rename(columns=mapping)
    if renamed.columns.duplicated().any():
        dupes = renamed.columns[renamed.columns.duplicated()].tolist()
        raise ValueError(f"Ambiguous column mapping, duplicated names: {dupes}")

    missing = [col for col in RAW_COLUMNS if col not in renamed.columns]
    if missing:
        raise ValueError(
            f"Missing expected columns {missing}. Found: {list(df.columns)}"
        )

    # errors="raise": a stray string in a numeric column must fail loudly rather
    # than silently becoming NaN and being imputed later.
    return renamed[list(RAW_COLUMNS)].apply(pd.to_numeric, errors="raise")


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Check schema, dtypes and basic sanity; return ``df`` unchanged if valid.

    Raises:
        ValueError: On missing columns, an empty frame, non-numeric dtypes or
            infinite values. A row count different from the published 1,030 only
            logs a warning, because a local copy may legitimately be a subset.
    """
    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty.")

    non_numeric = [
        col for col in RAW_COLUMNS if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns: {non_numeric}")
    if np.isinf(df[list(RAW_COLUMNS)].to_numpy(dtype=float)).any():
        raise ValueError("Dataset contains infinite values.")

    if len(df) != EXPECTED_N_ROWS:
        logger.warning(
            "Expected %d rows (published dataset) but found %d.",
            EXPECTED_N_ROWS,
            len(df),
        )
    return df


def _read_local(path: Path) -> pd.DataFrame:
    """Read a user-supplied CSV or Excel file."""
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xls", ".xlsx"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type '{suffix}' (use .csv, .xls or .xlsx).")


def _fetch_via_ucimlrepo() -> pd.DataFrame:
    """Fetch the dataset through the ``ucimlrepo`` package."""
    from ucimlrepo import fetch_ucirepo  # local import keeps the package optional

    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    return pd.concat([dataset.data.features, dataset.data.targets], axis=1)


def _download(url: str, timeout: int = DOWNLOAD_TIMEOUT_S) -> bytes:
    """Download ``url`` and return the response body."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "concrete-strength-ml/1.0"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return response.read()


def _fetch_via_url(url: str) -> pd.DataFrame:
    """Download a UCI zip archive or Excel file and parse it into a frame."""
    payload = _download(url)
    if url.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            members = [
                name
                for name in archive.namelist()
                if name.lower().endswith((".xls", ".xlsx"))
            ]
            if not members:
                raise ValueError(f"No Excel file inside archive {url}")
            payload = archive.read(members[0])
    return pd.read_excel(io.BytesIO(payload))


def fetch_from_uci() -> pd.DataFrame:
    """Obtain the dataset from UCI, trying ucimlrepo first, then direct URLs.

    Returns:
        A validated frame in the canonical schema.

    Raises:
        DataLoadError: If every source fails; the message lists each failure and
            explains the manual fallback.
    """
    sources: list[tuple[str, Callable[[], pd.DataFrame]]] = [
        ("ucimlrepo", _fetch_via_ucimlrepo),
        *[(url, partial(_fetch_via_url, url)) for url in FALLBACK_URLS],
    ]
    failures: list[str] = []
    for name, fetcher in sources:
        try:
            df = validate_dataset(standardize_columns(fetcher()))
        except Exception as exc:  # noqa: BLE001 - network, import and parse errors alike
            failures.append(f"  - {name}: {type(exc).__name__}: {exc}")
            logger.warning("Source '%s' failed (%s); trying next source.", name, exc)
            continue
        logger.info("Loaded dataset from %s (%d rows).", name, len(df))
        return df

    raise DataLoadError(
        "Could not obtain the dataset from any source:\n"
        + "\n".join(failures)
        + "\nManual fallback: download the file from "
        "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength "
        "and re-run with --data-path /path/to/Concrete_Data.xls"
    )


def _write_cache(df: pd.DataFrame, cache_path: Path) -> None:
    """Best-effort cache write; a read-only filesystem must not abort the run."""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        logger.info("Cached dataset at %s", cache_path)
    except OSError as exc:
        logger.warning("Could not write cache file %s (%s).", cache_path, exc)


def load_concrete_data(
    *,
    local_path: str | Path | None = None,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load the concrete dataset in the canonical schema.

    Args:
        local_path: Optional CSV/Excel file to use instead of any download.
        cache_path: Where the standardised CSV is cached after the first download.
        refresh: Ignore the cache and download again.

    Returns:
        DataFrame with columns ``FEATURE_COLUMNS`` + ``compressive_strength``.

    Raises:
        DataLoadError: If the dataset cannot be downloaded and no local copy exists.
        ValueError: If a supplied or cached file fails validation.
    """
    if local_path is not None:
        df = validate_dataset(standardize_columns(_read_local(Path(local_path))))
        logger.info("Loaded dataset from %s (%d rows).", local_path, len(df))
        return df

    cache = Path(cache_path)
    if cache.is_file() and not refresh:
        try:
            df = validate_dataset(standardize_columns(pd.read_csv(cache)))
        except ValueError as exc:
            logger.warning("Cached file unusable (%s); downloading again.", exc)
        else:
            logger.info("Loaded cached dataset from %s (%d rows).", cache, len(df))
            return df

    df = fetch_from_uci()
    _write_cache(df, cache)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    frame = load_concrete_data()
    print(frame.head())
    print(f"\nShape: {frame.shape}")
