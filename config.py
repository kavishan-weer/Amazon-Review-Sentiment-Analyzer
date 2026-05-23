# -*- coding: utf-8 -*-
"""
config.py — Centralized Configuration for the Amazon Review Sentiment Analyzer.

This module defines all project-wide settings, hyperparameters, and file paths
using a frozen dataclass. By consolidating configuration here, we eliminate
magic numbers scattered across modules and make the project easy to tune.

Usage:
    from config import Config
    cfg = Config()
    print(cfg.SAMPLE_SIZE)   # 21000
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class Config:
    """Immutable project configuration.

    Attributes:
        PROJECT_ROOT (Path): Absolute path to the project root directory.
        DATA_PATH (Path): Default path to the Reviews CSV dataset.
        MODEL_DIR (Path): Directory where trained model artifacts are saved.
        MODEL_PATH (Path): Path to the serialized model file.
        VECTORIZER_PATH (Path): Path to the serialized TF-IDF vectorizer.
        SAMPLE_SIZE (int): Number of reviews to sample from the full dataset.
        TEST_SIZE (float): Fraction of data reserved for the test split.
        RANDOM_STATE (int): Seed for reproducible random operations.
        MAX_FEATURES (int): Maximum number of TF-IDF features to extract.
        MAX_ITER (int): Maximum iterations for Logistic Regression convergence.
        POSITIVE_THRESHOLD (int): Score above which a review is labeled positive.
        NEUTRAL_SCORE (int): Score value to exclude (neutral reviews).
        TARGET_NAMES (List[str]): Human-readable names for the sentiment classes.
    """

    # ── Project Paths ─────────────────────────────────────────────────────────
    PROJECT_ROOT: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    DATA_PATH: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "Reviews.csv")
    MODEL_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "models")
    MODEL_PATH: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "models" / "sentiment_model.joblib"
    )
    VECTORIZER_PATH: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "models" / "tfidf_vectorizer.joblib"
    )

    # ── Data Sampling ─────────────────────────────────────────────────────────
    SAMPLE_SIZE: int = 21_000
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42

    # ── Feature Engineering ───────────────────────────────────────────────────
    MAX_FEATURES: int = 5_000

    # ── Model Hyperparameters ─────────────────────────────────────────────────
    MAX_ITER: int = 1_000

    # ── Sentiment Labeling ────────────────────────────────────────────────────
    POSITIVE_THRESHOLD: int = 3      # Scores > 3 → positive
    NEUTRAL_SCORE: int = 3           # Score == 3 is excluded as ambiguous

    # ── Display ───────────────────────────────────────────────────────────────
    TARGET_NAMES: List[str] = field(default_factory=lambda: ["Negative", "Positive"])
