"""Data loading, validation, cleaning, and labelling utilities for the Amazon Review Sentiment Analyzer.

This module provides a pipeline of functions that handle every stage of raw-data
ingestion — from reading a CSV file off disk, through schema validation and
missing-value removal, to down-sampling and binary sentiment labelling.  Each
function is designed to be composable so that callers can mix and match steps as
needed.

Typical usage::

    from pathlib import Path
    from data_loader import load_dataset, validate_dataset, clean_missing_values, sample_and_label

    df = load_dataset(Path("data/reviews.csv"))
    validate_dataset(df, ["Text", "Score"])
    df = clean_missing_values(df)
    df = sample_and_label(df, sample_size=50000, neutral_score=3,
                          positive_threshold=3, random_state=42)
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load a CSV dataset from the given file path.

    Reads the CSV located at *data_path* into a :class:`pandas.DataFrame`.
    Malformed rows are silently skipped via ``on_bad_lines='skip'`` so that a
    handful of corrupt records do not prevent the rest of the data from being
    loaded.

    Args:
        data_path: Absolute or relative :class:`~pathlib.Path` pointing to the
            CSV file to load.

    Returns:
        A :class:`pandas.DataFrame` containing the successfully parsed rows.

    Raises:
        FileNotFoundError: If *data_path* does not point to an existing file.
            The error is logged before being re-raised so that upstream callers
            can handle it as they see fit.
    """
    logger.info("Loading dataset from '%s' …", data_path)
    try:
        df: pd.DataFrame = pd.read_csv(data_path, on_bad_lines="skip")
    except FileNotFoundError:
        logger.error("Dataset file not found at '%s'.", data_path)
        raise

    logger.info(
        "Dataset loaded successfully — shape: %s  (rows=%d, cols=%d)",
        df.shape,
        df.shape[0],
        df.shape[1],
    )
    return df


def validate_dataset(df: pd.DataFrame, required_columns: List[str]) -> None:
    """Validate that a DataFrame contains all required columns.

    This is a lightweight schema check that ensures the downstream pipeline
    will not fail with a confusing :class:`KeyError` later on.

    Args:
        df: The :class:`pandas.DataFrame` to validate.
        required_columns: An ordered list of column names that **must** be
            present in *df*.

    Raises:
        ValueError: If one or more columns listed in *required_columns* are
            absent from *df*.  The error message enumerates all missing
            columns.
    """
    logger.info("Validating dataset for required columns: %s", required_columns)
    existing_columns = set(df.columns)
    missing_columns: List[str] = [
        col for col in required_columns if col not in existing_columns
    ]

    if missing_columns:
        error_msg = (
            f"The dataset is missing the following required column(s): "
            f"{missing_columns}.  Available columns: {list(df.columns)}"
        )
        logger.error(error_msg)
        raise ValueError(error_msg)

    logger.info("Dataset validation passed — all required columns are present.")


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows that contain any null / NaN values.

    A copy of the DataFrame is returned so that the original data is never
    mutated.  The number of dropped rows and the remaining null count are
    logged for auditability.

    Args:
        df: The :class:`pandas.DataFrame` to clean.

    Returns:
        A new :class:`pandas.DataFrame` with all rows containing null values
        removed.
    """
    initial_row_count: int = len(df)
    logger.info(
        "Cleaning missing values — initial row count: %d", initial_row_count
    )

    df_cleaned: pd.DataFrame = df.dropna()
    dropped_count: int = initial_row_count - len(df_cleaned)
    remaining_nulls: int = int(df_cleaned.isnull().sum().sum())

    logger.info(
        "Dropped %d row(s) containing null values.  Remaining null count: %d",
        dropped_count,
        remaining_nulls,
    )
    return df_cleaned


def sample_and_label(
    df: pd.DataFrame,
    sample_size: int,
    neutral_score: int,
    positive_threshold: int,
    random_state: int,
) -> pd.DataFrame:
    """Down-sample the dataset and create a binary sentiment label.

    The function performs the following steps in order:

    1. **Sample** — draw *sample_size* rows uniformly at random (reproducible
       via *random_state*).
    2. **Select** — keep only the ``'Text'`` and ``'Score'`` columns.
    3. **Filter** — remove rows whose ``Score`` equals *neutral_score* (these
       are considered ambiguous and are excluded from binary classification).
    4. **Label** — create a ``'Sentiment'`` column where a value of ``1``
       indicates a positive review (``Score > positive_threshold``) and ``0``
       indicates a negative review.

    Args:
        df: The source :class:`pandas.DataFrame`.  Must contain at least
            ``'Text'`` and ``'Score'`` columns.
        sample_size: Number of rows to sample.  If *sample_size* exceeds the
            number of available rows the sample is capped to the DataFrame
            length.
        neutral_score: Score value to exclude (e.g. ``3``).
        positive_threshold: Scores **strictly greater** than this value are
            labelled positive (``1``); all others are labelled negative
            (``0``).
        random_state: Seed for the random-number generator to ensure
            reproducibility.

    Returns:
        A new :class:`pandas.DataFrame` with columns ``['Text', 'Score',
        'Sentiment']``.
    """
    logger.info(
        "Sampling %d rows (random_state=%d) and generating sentiment labels …",
        sample_size,
        random_state,
    )

    # Cap sample size to avoid ValueError when n > len(df).
    effective_sample_size: int = min(sample_size, len(df))
    if effective_sample_size < sample_size:
        logger.warning(
            "Requested sample_size (%d) exceeds available rows (%d).  "
            "Capping to %d.",
            sample_size,
            len(df),
            effective_sample_size,
        )

    df_sampled: pd.DataFrame = df.sample(
        n=effective_sample_size, random_state=random_state
    )

    # Keep only the columns we need.
    df_sampled = df_sampled[["Text", "Score"]]

    # Remove neutral reviews.
    df_sampled = df_sampled[df_sampled["Score"] != neutral_score]
    logger.info(
        "Removed neutral reviews (Score == %d).  Remaining rows: %d",
        neutral_score,
        len(df_sampled),
    )

    # Binary sentiment label.
    df_sampled["Sentiment"] = (
        df_sampled["Score"].apply(lambda s: 1 if s > positive_threshold else 0)
    )

    logger.info(
        "Labelling complete — final shape: %s  |  Positive: %d  |  Negative: %d",
        df_sampled.shape,
        int((df_sampled["Sentiment"] == 1).sum()),
        int((df_sampled["Sentiment"] == 0).sum()),
    )
    return df_sampled
