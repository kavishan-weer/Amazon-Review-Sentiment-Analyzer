"""Feature engineering module for the Amazon Review Sentiment Analyzer.

This module provides the :class:`FeatureEngineer` class, a convenience wrapper
around scikit-learn's :class:`~sklearn.feature_extraction.text.TfidfVectorizer`.
It supports fitting, transforming, and persisting TF-IDF feature matrices so
that the same vectoriser can be reused across training and inference pipelines.

Typical usage::

    from src.feature_engineer import FeatureEngineer

    fe = FeatureEngineer(max_features=5000)
    X_train = fe.fit_transform(train_texts)
    X_test  = fe.transform(test_texts)
    fe.save(Path("models/vectorizer.joblib"))

    # Later …
    fe = FeatureEngineer.load(Path("models/vectorizer.joblib"))
    X_new = fe.transform(new_texts)
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import joblib
import pandas as pd
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """TF-IDF feature extraction wrapper with persistence support.

    This class encapsulates a :class:`~sklearn.feature_extraction.text.TfidfVectorizer`,
    providing a simplified interface for fitting on training corpora,
    transforming unseen text, and saving / loading the fitted vectoriser
    to / from disk.

    Attributes:
        vectorizer (TfidfVectorizer): The underlying scikit-learn vectoriser.
        max_features (int): Maximum number of features (vocabulary size) to
            retain during fitting.
    """

    def __init__(self, max_features: int = 5000) -> None:
        """Initialise the FeatureEngineer with a TF-IDF vectoriser.

        Args:
            max_features: The maximum number of features (unique tokens)
                the vectoriser should retain, ordered by term-frequency
                across the corpus.  Defaults to ``5000``.
        """
        self.max_features: int = max_features
        self.vectorizer: TfidfVectorizer = TfidfVectorizer(
            max_features=max_features
        )
        logger.info(
            "FeatureEngineer initialised with max_features=%d", max_features
        )

    # ------------------------------------------------------------------
    # Core transform helpers
    # ------------------------------------------------------------------

    def fit_transform(self, texts: pd.Series) -> scipy.sparse.spmatrix:
        """Fit the vectoriser on *texts* and return the TF-IDF matrix.

        This method should be called **once** on the training corpus.  It
        learns the vocabulary and IDF weights and simultaneously transforms
        the input texts into a sparse TF-IDF matrix.

        Args:
            texts: A :class:`pandas.Series` of raw text documents to fit on
                and transform.

        Returns:
            A sparse matrix of shape ``(n_documents, max_features)``
            containing the TF-IDF feature representation.

        Raises:
            ValueError: If *texts* is empty or contains no valid documents.
        """
        if texts is None or texts.empty:
            logger.error("Cannot fit_transform on empty or None texts.")
            raise ValueError("The 'texts' Series must not be empty or None.")

        logger.info("Fitting TF-IDF vectoriser on %d documents …", len(texts))
        matrix: scipy.sparse.spmatrix = self.vectorizer.fit_transform(texts)
        logger.info(
            "fit_transform complete – matrix shape: %s", matrix.shape
        )
        return matrix

    def transform(self, texts: pd.Series) -> scipy.sparse.spmatrix:
        """Transform *texts* using the already-fitted vectoriser.

        The vectoriser **must** have been fitted (via :meth:`fit_transform` or
        loaded from disk) before calling this method.

        Args:
            texts: A :class:`pandas.Series` of raw text documents to
                transform.

        Returns:
            A sparse matrix of shape ``(n_documents, max_features)``
            containing the TF-IDF feature representation.

        Raises:
            ValueError: If *texts* is empty or ``None``.
            sklearn.exceptions.NotFittedError: If the vectoriser has not
                been fitted yet.
        """
        if texts is None or (isinstance(texts, pd.Series) and texts.empty):
            logger.error("Cannot transform empty or None texts.")
            raise ValueError("The 'texts' Series must not be empty or None.")

        logger.info("Transforming %d documents …", len(texts))
        matrix: scipy.sparse.spmatrix = self.vectorizer.transform(texts)
        logger.info("transform complete – matrix shape: %s", matrix.shape)
        return matrix

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        """Persist the fitted vectoriser to disk using :mod:`joblib`.

        Parent directories are created automatically if they do not exist.

        Args:
            path: Destination file path (e.g. ``models/vectorizer.joblib``).

        Raises:
            OSError: If the file cannot be written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, path)
        logger.info("Vectoriser saved to %s", path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FeatureEngineer":
        """Load a previously saved vectoriser from disk.

        A new :class:`FeatureEngineer` instance is returned with the loaded
        vectoriser attached; the ``max_features`` attribute is inferred from
        the loaded vectoriser's configuration.

        Args:
            path: Path to the saved vectoriser file.

        Returns:
            A :class:`FeatureEngineer` instance with the loaded vectoriser.

        Raises:
            FileNotFoundError: If *path* does not exist.
        """
        path = Path(path)
        if not path.exists():
            logger.error("Vectoriser file not found: %s", path)
            raise FileNotFoundError(
                f"Vectoriser file not found: {path}"
            )

        loaded_vectorizer: TfidfVectorizer = joblib.load(path)
        logger.info("Vectoriser loaded from %s", path)

        # Reconstruct a FeatureEngineer wrapping the loaded vectoriser.
        max_features = (
            loaded_vectorizer.max_features
            if loaded_vectorizer.max_features is not None
            else 5000
        )
        instance = cls(max_features=max_features)
        instance.vectorizer = loaded_vectorizer
        return instance
