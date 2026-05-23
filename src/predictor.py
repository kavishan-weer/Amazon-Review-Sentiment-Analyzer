"""
Predictor module for the Amazon Review Sentiment Analyzer.

Provides a high-level interface for predicting the sentiment of individual
product reviews using a pre-trained model and vectorizer.

Example:
    >>> from pathlib import Path
    >>> predictor = ReviewPredictor(
    ...     model_path=Path("models/sentiment_model.pkl"),
    ...     vectorizer_path=Path("models/tfidf_vectorizer.pkl"),
    ... )
    >>> result = predictor.predict("This product is amazing!")
    >>> print(result['sentiment'])
    'POSITIVE'
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from src.feature_engineer import FeatureEngineer
from src.model import SentimentModel
from src.preprocessor import TextPreprocessor
from utils.logger import get_logger

logger = get_logger(__name__)


class ReviewPredictor:
    """High-level interface for predicting sentiment of individual reviews.

    This class orchestrates the full prediction pipeline by combining a
    :class:`TextPreprocessor`, a :class:`FeatureEngineer` (TF-IDF vectorizer),
    and a :class:`SentimentModel` to transform raw review text into a
    structured sentiment prediction.

    Attributes:
        model (SentimentModel): The loaded sentiment classification model.
        feature_engineer (FeatureEngineer): The loaded TF-IDF vectorizer.
        preprocessor (TextPreprocessor): Text cleaning utility.

    Example:
        >>> predictor = ReviewPredictor(
        ...     model_path=Path("models/sentiment_model.pkl"),
        ...     vectorizer_path=Path("models/tfidf_vectorizer.pkl"),
        ... )
        >>> result = predictor.predict_and_display("Great quality!")
    """

    # Sentiment label mapping keyed by predicted class index.
    _SENTIMENT_MAP: Dict[int, Dict[str, str]] = {
        1: {"label": "POSITIVE", "emoji": "😊"},
        0: {"label": "NEGATIVE", "emoji": "😡"},
    }

    def __init__(self, model_path: Path, vectorizer_path: Path) -> None:
        """Initialise the predictor by loading a saved model and vectorizer.

        Args:
            model_path: Filesystem path to the persisted
                :class:`SentimentModel` pickle file.
            vectorizer_path: Filesystem path to the persisted
                :class:`FeatureEngineer` pickle file.

        Raises:
            FileNotFoundError: If either *model_path* or *vectorizer_path*
                does not exist on disk.
            RuntimeError: If loading the model or vectorizer fails for any
                other reason.
        """
        model_path = Path(model_path)
        vectorizer_path = Path(vectorizer_path)

        if not model_path.exists():
            logger.error("Model file not found: %s", model_path)
            raise FileNotFoundError(f"Model file not found: {model_path}")

        if not vectorizer_path.exists():
            logger.error("Vectorizer file not found: %s", vectorizer_path)
            raise FileNotFoundError(
                f"Vectorizer file not found: {vectorizer_path}"
            )

        try:
            logger.info("Loading sentiment model from %s …", model_path)
            self.model: SentimentModel = SentimentModel.load(model_path)

            logger.info("Loading TF-IDF vectorizer from %s …", vectorizer_path)
            self.feature_engineer: FeatureEngineer = FeatureEngineer.load(
                vectorizer_path
            )

            self.preprocessor: TextPreprocessor = TextPreprocessor()

            logger.info(
                "ReviewPredictor initialised successfully — "
                "model and vectorizer loaded."
            )
        except (FileNotFoundError, EOFError, ImportError) as exc:
            logger.error("Failed to load model artefacts: %s", exc)
            raise RuntimeError(
                f"Failed to load model artefacts: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, review: str) -> Dict[str, object]:
        """Predict the sentiment of a single review string.

        The review is cleaned via :class:`TextPreprocessor`, vectorised with
        the loaded :class:`FeatureEngineer`, and classified by the loaded
        :class:`SentimentModel`.

        Args:
            review: Raw review text to analyse.

        Returns:
            A dictionary containing the following keys:

            * ``original_review`` (*str*) – the verbatim input text.
            * ``cleaned_review`` (*str*) – the preprocessed version.
            * ``sentiment`` (*str*) – ``'POSITIVE'`` or ``'NEGATIVE'``.
            * ``confidence`` (*float*) – prediction confidence as a
              percentage (0–100).
            * ``emoji`` (*str*) – ``'😊'`` for positive, ``'😡'`` for
              negative.

        Raises:
            ValueError: If *review* is empty or contains only whitespace
                after preprocessing.
        """
        if not review or not review.strip():
            logger.error("Received empty or blank review text.")
            raise ValueError("Review text must not be empty or blank.")

        # 1. Clean the review text.
        cleaned_review: str = self.preprocessor.clean_text(review)
        logger.debug("Cleaned review: '%s'", cleaned_review)

        # 2. Vectorise using the fitted TF-IDF feature engineer.
        features = self.feature_engineer.transform(pd.Series([cleaned_review]))

        # 3. Predict class label and obtain probability estimates.
        predictions, probabilities = self.model.predict(features)
        prediction: int = int(predictions[0])
        confidence: float = round(float(probabilities[0].max()) * 100, 2)

        # 4. Map numeric prediction to human-readable output.
        sentiment_info = self._SENTIMENT_MAP.get(
            int(prediction),
            {"label": "UNKNOWN", "emoji": "❓"},
        )

        result: Dict[str, object] = {
            "original_review": review,
            "cleaned_review": cleaned_review,
            "sentiment": sentiment_info["label"],
            "confidence": confidence,
            "emoji": sentiment_info["emoji"],
        }

        logger.debug("Prediction result: %s", result)
        return result

    def predict_and_display(self, review: str) -> Dict[str, object]:
        """Predict sentiment and log a human-friendly summary.

        This is a convenience wrapper around :meth:`predict` that
        additionally logs the result in a formatted, emoji-enriched style
        suitable for CLI output.

        Args:
            review: Raw review text to analyse.

        Returns:
            The same dictionary returned by :meth:`predict`.
        """
        result = self.predict(review)

        logger.info(
            "\n"
            "╔══════════════════════════════════════════╗\n"
            "║        Sentiment Analysis Result         ║\n"
            "╠══════════════════════════════════════════╣\n"
            "║  Review   : %.30s…\n"
            "║  Sentiment: %s %s\n"
            "║  Confidence: %.2f%%\n"
            "╚══════════════════════════════════════════╝",
            result["original_review"],
            result["emoji"],
            result["sentiment"],
            result["confidence"],
        )

        return result
