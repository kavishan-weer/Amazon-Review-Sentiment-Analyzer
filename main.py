"""
Amazon Review Sentiment Analyzer — CLI Entry Point.

This module serves as the command-line interface for the Amazon Review
Sentiment Analyzer project.  It exposes two subcommands:

* **train** — run the full ML pipeline (load → clean → feature-extract →
  train → evaluate → save).
* **predict** — classify a single review using a previously trained model.

Usage:
    python main.py train --data Reviews.csv
    python main.py train --data Reviews.csv --sample-size 50000
    python main.py predict --review "This product is amazing!"
    python main.py predict --review "Terrible quality." --model models/model.pkl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NoReturn

import pandas as pd
from sklearn.model_selection import train_test_split

from config import Config
from src.data_loader import (
    clean_missing_values,
    load_dataset,
    sample_and_label,
    validate_dataset,
)
from src.feature_engineer import FeatureEngineer
from src.model import SentimentModel
from src.predictor import ReviewPredictor
from src.preprocessor import TextPreprocessor
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pipeline Functions
# ---------------------------------------------------------------------------


def train_pipeline(args: argparse.Namespace) -> None:
    """Execute the full training pipeline.

    The pipeline comprises the following stages:

    1. **Load** the raw CSV dataset.
    2. **Validate** that required columns are present.
    3. **Clean** missing values.
    4. **Sample & Label** — down-sample and binarise the review scores.
    5. **Preprocess** — apply text cleaning to the review column.
    6. **Split** — create train / test partitions.
    7. **Vectorise** — fit a TF-IDF vectorizer on training data.
    8. **Train** — fit a Logistic Regression classifier.
    9. **Evaluate** — print accuracy and a classification report.
    10. **Save** — persist the trained model and vectorizer to disk.

    Args:
        args: Parsed CLI arguments.  Expected attributes:

            * ``data`` (*str*) — path to the input CSV file.
            * ``sample_size`` (*int*) — number of rows to sample.

    Raises:
        SystemExit: On any unrecoverable error during the pipeline.
    """
    config = Config()

    # ── 1. Load dataset ──────────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("  STEP 1/8 — Loading dataset from %s", args.data)
    logger.info("═" * 60)
    try:
        df: pd.DataFrame = load_dataset(args.data)
        logger.info("Dataset loaded — %d rows, %d columns.", *df.shape)
    except Exception as exc:
        logger.error("Failed to load dataset: %s", exc)
        sys.exit(1)

    # ── 2. Validate dataset ──────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("  STEP 2/8 — Validating dataset schema")
    logger.info("═" * 60)
    try:
        required_columns: list[str] = ["Text", "Score"]
        validate_dataset(df, required_columns)
        logger.info("Validation passed — required columns present.")
    except Exception as exc:
        logger.error("Dataset validation failed: %s", exc)
        sys.exit(1)

    # ── 3. Clean missing values ──────────────────────────────────────
    logger.info("═" * 60)
    logger.info("  STEP 3/8 — Cleaning missing values")
    logger.info("═" * 60)
    try:
        df = clean_missing_values(df)
        logger.info("Cleaning complete — %d rows remaining.", len(df))
    except Exception as exc:
        logger.error("Cleaning failed: %s", exc)
        sys.exit(1)

    # ── 4. Sample & label ────────────────────────────────────────────
    logger.info("═" * 60)
    logger.info(
        "  STEP 4/8 — Sampling %s rows & binarising labels",
        args.sample_size,
    )
    logger.info("═" * 60)
    try:
        df = sample_and_label(
            df,
            sample_size=args.sample_size,
            neutral_score=config.NEUTRAL_SCORE,
            positive_threshold=config.POSITIVE_THRESHOLD,
            random_state=config.RANDOM_STATE,
        )
        logger.info(
            "Sampled dataset — %d rows.  Label distribution:\n%s",
            len(df),
            df["Sentiment"].value_counts().to_string(),
        )
    except Exception as exc:
        logger.error("Sampling / labelling failed: %s", exc)
        sys.exit(1)

    # ── 5. Preprocess text ───────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("  STEP 5/8 — Preprocessing review text")
    logger.info("═" * 60)
    try:
        preprocessor = TextPreprocessor()
        df = preprocessor.preprocess_column(
            df, column="Text", output_column="Cleaned_Text"
        )
        logger.info("Text preprocessing complete.")
    except Exception as exc:
        logger.error("Preprocessing failed: %s", exc)
        sys.exit(1)

    # ── 6. Train / test split ────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("  STEP 6/8 — Splitting into train / test sets")
    logger.info("═" * 60)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            df["Cleaned_Text"],
            df["Sentiment"],
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
        )
        logger.info(
            "Split complete — train: %d, test: %d.", len(X_train), len(X_test)
        )
    except Exception as exc:
        logger.error("Train/test split failed: %s", exc)
        sys.exit(1)

    # ── 7. Feature extraction (TF-IDF) ──────────────────────────────
    logger.info("═" * 60)
    logger.info(
        "  STEP 7/8 — Vectorising text (TF-IDF, max_features=%s)",
        config.MAX_FEATURES,
    )
    logger.info("═" * 60)
    try:
        feature_engineer = FeatureEngineer(max_features=config.MAX_FEATURES)
        X_train_vec = feature_engineer.fit_transform(X_train)
        X_test_vec = feature_engineer.transform(X_test)
        logger.info(
            "Vectorisation complete — feature matrix shape: %s.",
            X_train_vec.shape,
        )
    except Exception as exc:
        logger.error("Feature extraction failed: %s", exc)
        sys.exit(1)

    # ── 8. Train model ───────────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("  STEP 8/8 — Training Logistic Regression model")
    logger.info("═" * 60)
    try:
        model = SentimentModel(max_iter=config.MAX_ITER)
        model.train(X_train_vec, y_train)
        logger.info("Model training complete.")
    except Exception as exc:
        logger.error("Model training failed: %s", exc)
        sys.exit(1)

    # ── 9. Evaluate ──────────────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("  Evaluating model on test set")
    logger.info("═" * 60)
    try:
        results = model.evaluate(
            X_test_vec, y_test, target_names=config.TARGET_NAMES
        )
        accuracy = results["accuracy"]
        report = results["report_str"]
        logger.info("Accuracy: %.4f", accuracy)
        logger.info("Classification Report:\n%s", report)
        print(f"\n✅ Model Accuracy: {accuracy:.4f}")
        print(f"\n📊 Classification Report:\n{report}")
    except Exception as exc:
        logger.error("Evaluation failed: %s", exc)
        sys.exit(1)

    # ── 10. Save artefacts ───────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("  Saving model and vectorizer")
    logger.info("═" * 60)
    try:
        model_dir = Path(config.MODEL_DIR)
        model_dir.mkdir(parents=True, exist_ok=True)

        model.save(config.MODEL_PATH)
        feature_engineer.save(config.VECTORIZER_PATH)

        logger.info("Model saved to      : %s", config.MODEL_PATH)
        logger.info("Vectorizer saved to : %s", config.VECTORIZER_PATH)
        print(f"\n💾 Model saved to       : {config.MODEL_PATH}")
        print(f"💾 Vectorizer saved to  : {config.VECTORIZER_PATH}")
    except Exception as exc:
        logger.error("Saving artefacts failed: %s", exc)
        sys.exit(1)

    logger.info("🎉 Training pipeline completed successfully!")


def predict_pipeline(args: argparse.Namespace) -> None:
    """Run sentiment prediction on a single review.

    Loads a previously-trained model and vectorizer, then predicts the
    sentiment of the review text provided via the CLI.

    Args:
        args: Parsed CLI arguments.  Expected attributes:

            * ``review`` (*str*) — the raw review text to classify.
            * ``model`` (*str*) — path to the saved model file.
            * ``vectorizer`` (*str*) — path to the saved vectorizer file.

    Raises:
        SystemExit: If model loading or prediction fails.
    """
    logger.info("═" * 60)
    logger.info("  Sentiment Prediction")
    logger.info("═" * 60)

    try:
        predictor = ReviewPredictor(
            model_path=Path(args.model),
            vectorizer_path=Path(args.vectorizer),
        )
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Could not initialise predictor: %s", exc)
        sys.exit(1)

    try:
        result = predictor.predict_and_display(args.review)
    except ValueError as exc:
        logger.error("Prediction error: %s", exc)
        sys.exit(1)

    # Print a user-friendly summary to stdout.
    print("\n" + "=" * 50)
    print("  Sentiment Analysis Result")
    print("=" * 50)
    print(f"  Review     : {result['original_review']}")
    print(f"  Cleaned    : {result['cleaned_review']}")
    print(f"  Sentiment  : {result['emoji']}  {result['sentiment']}")
    print(f"  Confidence : {result['confidence']:.2f}%")
    print("=" * 50 + "\n")


# ---------------------------------------------------------------------------
# CLI Setup
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for the CLI.

    Returns:
        A fully-configured :class:`argparse.ArgumentParser` with ``train``
        and ``predict`` subcommands.
    """
    config = Config()

    parser = argparse.ArgumentParser(
        prog="Amazon Review Sentiment Analyzer",
        description=(
            "Train a sentiment classifier on Amazon product reviews or "
            "predict the sentiment of a single review."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py train --data Reviews.csv\n"
            "  python main.py train --data Reviews.csv --sample-size 50000\n"
            '  python main.py predict --review "This product is amazing!"\n'
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands",
    )

    # ── train ─────────────────────────────────────────────────────────
    train_parser = subparsers.add_parser(
        "train",
        help="Train the sentiment analysis model.",
    )
    train_parser.add_argument(
        "--data",
        type=str,
        default=config.DATA_PATH,
        help=(
            "Path to the CSV file containing Amazon reviews. "
            f"(default: {config.DATA_PATH})"
        ),
    )
    train_parser.add_argument(
        "--sample-size",
        type=int,
        default=config.SAMPLE_SIZE,
        help=(
            "Number of rows to sample from the dataset. "
            f"(default: {config.SAMPLE_SIZE})"
        ),
    )

    # ── predict ───────────────────────────────────────────────────────
    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict sentiment for a single review.",
    )
    predict_parser.add_argument(
        "--review",
        type=str,
        required=True,
        help="The review text to analyse.",
    )
    predict_parser.add_argument(
        "--model",
        type=str,
        default=config.MODEL_PATH,
        help=(
            "Path to the saved model file. "
            f"(default: {config.MODEL_PATH})"
        ),
    )
    predict_parser.add_argument(
        "--vectorizer",
        type=str,
        default=config.VECTORIZER_PATH,
        help=(
            "Path to the saved vectorizer file. "
            f"(default: {config.VECTORIZER_PATH})"
        ),
    )

    return parser


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate pipeline.

    Raises:
        SystemExit: With code ``1`` on unrecoverable errors, or code ``2``
            when no subcommand is supplied.
    """
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(2)

    logger.info("Amazon Review Sentiment Analyzer started.")
    logger.info("Command: %s", args.command)

    if args.command == "train":
        train_pipeline(args)
    elif args.command == "predict":
        predict_pipeline(args)
    else:
        parser.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
