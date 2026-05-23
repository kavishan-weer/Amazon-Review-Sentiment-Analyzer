"""Model module for the Amazon Review Sentiment Analyzer.

This module provides the :class:`SentimentModel` class, which wraps a
scikit-learn :class:`~sklearn.linear_model.LogisticRegression` classifier
for multi-class sentiment prediction.  It supports training, evaluation
(with accuracy, classification report, and confusion matrix), single-call
prediction with probabilities, and model persistence via :mod:`joblib`.

Typical usage::

    from src.model import SentimentModel

    model = SentimentModel(max_iter=1000)
    model.train(X_train, y_train)
    results = model.evaluate(X_test, y_test, target_names=["negative", "neutral", "positive"])
    model.save(Path("models/sentiment_model.joblib"))

    # Later …
    model = SentimentModel.load(Path("models/sentiment_model.joblib"))
    predictions, probabilities = model.predict(X_new)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.logger import get_logger

logger = get_logger(__name__)


class SentimentModel:
    """Logistic Regression sentiment classifier with persistence.

    This class encapsulates a
    :class:`~sklearn.linear_model.LogisticRegression` model and exposes
    convenience methods for training, evaluation, prediction, and
    serialisation.

    Attributes:
        model (LogisticRegression): The underlying scikit-learn classifier.
        max_iter (int): Maximum number of iterations for the solver.
    """

    def __init__(self, max_iter: int = 1000) -> None:
        """Initialise the SentimentModel with a Logistic Regression classifier.

        Args:
            max_iter: Maximum number of iterations for the optimisation
                solver.  Defaults to ``1000``.
        """
        self.max_iter: int = max_iter
        self.model: LogisticRegression = LogisticRegression(
            max_iter=max_iter
        )
        logger.info(
            "SentimentModel initialised with max_iter=%d", max_iter
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Fit the logistic-regression model on the training data.

        Args:
            X_train: Feature matrix of shape ``(n_samples, n_features)``.
                May be a dense :class:`numpy.ndarray` or a
                :class:`scipy.sparse.spmatrix`.
            y_train: Target label array of shape ``(n_samples,)``.

        Raises:
            ValueError: If *X_train* and *y_train* have incompatible
                shapes.
        """
        logger.info(
            "Training started – X_train shape: %s, y_train shape: %s",
            getattr(X_train, "shape", "unknown"),
            getattr(y_train, "shape", "unknown"),
        )
        self.model.fit(X_train, y_train)
        logger.info("Training completed successfully.")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        target_names: Optional[List[str]] = None,
    ) -> Dict[str, object]:
        """Evaluate the model on a held-out test set.

        The method computes accuracy, a full classification report (both as
        a human-readable string and a dictionary), a confusion matrix, and
        the raw predictions.

        Args:
            X_test: Feature matrix of shape ``(n_samples, n_features)``.
                May be a dense :class:`numpy.ndarray` or a
                :class:`scipy.sparse.spmatrix`.
            y_test: True label array of shape ``(n_samples,)``.
            target_names: Optional list of display names for the target
                classes, used in the classification report.

        Returns:
            A dictionary with the following keys:

            - ``'accuracy'`` (*float*): Overall accuracy score.
            - ``'report_str'`` (*str*): Classification report as a
              formatted string.
            - ``'report_dict'`` (*dict*): Classification report as a
              nested dictionary (via ``output_dict=True``).
            - ``'confusion_matrix'`` (*numpy.ndarray*): Confusion matrix
              of shape ``(n_classes, n_classes)``.
            - ``'predictions'`` (*numpy.ndarray*): Predicted labels for
              *X_test*.

        Raises:
            ValueError: If *X_test* and *y_test* have incompatible shapes.
        """
        logger.info("Evaluating model on %d samples …", len(y_test))

        predictions: np.ndarray = self.model.predict(X_test)
        acc: float = accuracy_score(y_test, predictions)

        report_str: str = classification_report(
            y_test, predictions, target_names=target_names, zero_division=0
        )
        report_dict: Dict = classification_report(
            y_test,
            predictions,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )
        conf_matrix: np.ndarray = confusion_matrix(y_test, predictions)

        logger.info("=" * 50)
        logger.info("Model Accuracy: %.4f", acc)
        logger.info("=" * 50)
        logger.info("Classification Report:\n%s", report_str)

        return {
            "accuracy": acc,
            "report_str": report_str,
            "report_dict": report_dict,
            "confusion_matrix": conf_matrix,
            "predictions": predictions,
        }

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions and class probabilities for *X*.

        Args:
            X: Feature matrix of shape ``(n_samples, n_features)``.  May
                be a dense :class:`numpy.ndarray` or a
                :class:`scipy.sparse.spmatrix`.

        Returns:
            A tuple ``(predictions, probabilities)`` where:

            - *predictions* is a :class:`numpy.ndarray` of shape
              ``(n_samples,)`` with the predicted class labels.
            - *probabilities* is a :class:`numpy.ndarray` of shape
              ``(n_samples, n_classes)`` with the predicted class
              probabilities.

        Raises:
            sklearn.exceptions.NotFittedError: If the model has not been
                trained yet.
        """
        predictions: np.ndarray = self.model.predict(X)
        probabilities: np.ndarray = self.model.predict_proba(X)
        logger.info(
            "Prediction complete for %d samples.", predictions.shape[0]
        )
        return predictions, probabilities

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        """Persist the trained model to disk using :mod:`joblib`.

        Parent directories are created automatically if they do not exist.

        Args:
            path: Destination file path (e.g.
                ``models/sentiment_model.joblib``).

        Raises:
            OSError: If the file cannot be written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SentimentModel":
        """Load a previously saved model from disk.

        A new :class:`SentimentModel` instance is returned with the loaded
        model attached; the ``max_iter`` attribute is inferred from the
        loaded model's configuration.

        Args:
            path: Path to the saved model file.

        Returns:
            A :class:`SentimentModel` instance with the loaded model.

        Raises:
            FileNotFoundError: If *path* does not exist.
        """
        path = Path(path)
        if not path.exists():
            logger.error("Model file not found: %s", path)
            raise FileNotFoundError(f"Model file not found: {path}")

        loaded_model: LogisticRegression = joblib.load(path)
        logger.info("Model loaded from %s", path)

        max_iter: int = getattr(loaded_model, "max_iter", 1000)
        instance = cls(max_iter=max_iter)
        instance.model = loaded_model
        return instance
