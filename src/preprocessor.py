"""Text preprocessing pipeline for the Amazon Review Sentiment Analyzer.

This module provides the :class:`TextPreprocessor` class, which encapsulates a
complete NLP text-cleaning pipeline built on top of `NLTK`_.  The pipeline
removes non-alphabetic characters, converts text to lowercase, strips English
stop-words, and lemmatises the remaining tokens.

NLTK resources are downloaded lazily — only when they cannot be found on the
local file-system — so repeated instantiations of the preprocessor incur no
network overhead.

Typical usage::

    from preprocessor import TextPreprocessor

    preprocessor = TextPreprocessor()
    cleaned = preprocessor.clean_text("This product is GREAT!!! 10/10")
    # => "product great"

    import pandas as pd
    df = pd.DataFrame({"Text": ["I love it!", "Terrible quality."]})
    df = preprocessor.preprocess_column(df)
    # df now contains a 'Cleaned_Text' column

.. _NLTK:
   https://www.nltk.org/
"""

from __future__ import annotations

import re
from typing import Set

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from utils.logger import get_logger

logger = get_logger(__name__)


class TextPreprocessor:
    """NLP text preprocessing pipeline using NLTK.

    On initialisation the class ensures that the required NLTK data packages
    (``punkt_tab``, ``stopwords``, and ``wordnet``) are available, downloading
    them only when they are missing.  It then exposes two public methods:

    * :meth:`clean_text` — clean and normalise a single string.
    * :meth:`preprocess_column` — apply :meth:`clean_text` to an entire
      :class:`pandas.DataFrame` column.

    Attributes:
        stop_words: A :class:`set` of English stop-words sourced from NLTK.
        lemmatizer: An instance of :class:`~nltk.stem.WordNetLemmatizer`.
    """

    # The NLTK resources required by this preprocessor, expressed as
    # ``nltk.data.find`` compatible resource paths.
    _REQUIRED_RESOURCES: list[str] = [
        "tokenizers/punkt_tab",
        "corpora/stopwords",
        "corpora/wordnet",
    ]

    def __init__(self) -> None:
        """Initialise the preprocessor and ensure NLTK resources are present.

        Each resource listed in :pyattr:`_REQUIRED_RESOURCES` is looked up via
        :func:`nltk.data.find`.  If a :class:`LookupError` is raised the
        resource is downloaded automatically.  This avoids redundant downloads
        on subsequent instantiations.
        """
        logger.info("Initialising TextPreprocessor …")
        self._ensure_nltk_resources()

        self.stop_words: Set[str] = set(stopwords.words("english"))
        self.lemmatizer: WordNetLemmatizer = WordNetLemmatizer()

        logger.info(
            "TextPreprocessor ready — %d stop-words loaded.",
            len(self.stop_words),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ensure_nltk_resources(self) -> None:
        """Download any NLTK resources that are not already present.

        Iterates over :pyattr:`_REQUIRED_RESOURCES` and calls
        :func:`nltk.data.find` for each.  A missing resource triggers a
        one-time :func:`nltk.download` call for the corresponding package.
        """
        for resource_path in self._REQUIRED_RESOURCES:
            # Derive the download name from the resource path.
            # e.g. "tokenizers/punkt_tab" → "punkt_tab"
            package_name: str = resource_path.split("/")[-1]
            try:
                nltk.data.find(resource_path)
                logger.debug("NLTK resource '%s' already available.", package_name)
            except LookupError:
                logger.info("Downloading missing NLTK resource '%s' …", package_name)
                nltk.download(package_name, quiet=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean_text(self, text: str) -> str:
        """Clean and normalise a single text string.

        The cleaning pipeline performs the following steps in order:

        1. **Remove non-alphabetic characters** — every character that is not
           an ASCII letter or whitespace is stripped via a regular expression.
        2. **Lower-case** — the entire string is converted to lowercase.
        3. **Tokenise** — the string is split on whitespace into individual
           words.
        4. **Stop-word removal** — tokens present in the NLTK English
           stop-words list are discarded.
        5. **Lemmatisation** — each remaining token is reduced to its
           dictionary form using :class:`~nltk.stem.WordNetLemmatizer`.

        Args:
            text: The raw text string to clean.

        Returns:
            A single space-joined string of cleaned, lemmatised tokens.  If the
            input is empty or contains only non-alphabetic characters, an empty
            string is returned.
        """
        # Step 1: Remove non-alphabetic characters.
        text = re.sub(r"[^a-zA-Z\s]", "", text)

        # Step 2: Convert to lowercase.
        text = text.lower()

        # Step 3: Tokenise on whitespace.
        words: list[str] = text.split()

        # Steps 4 & 5: Remove stop-words and lemmatise.
        cleaned_words: list[str] = [
            self.lemmatizer.lemmatize(word)
            for word in words
            if word not in self.stop_words
        ]

        return " ".join(cleaned_words)

    def preprocess_column(
        self,
        df: pd.DataFrame,
        column: str = "Text",
        output_column: str = "Cleaned_Text",
    ) -> pd.DataFrame:
        """Apply :meth:`clean_text` to a DataFrame column.

        A new column named *output_column* is added to *df* containing the
        cleaned version of each value in *column*.  The original column is
        left untouched.

        Args:
            df: The :class:`pandas.DataFrame` containing the text data.
            column: Name of the source column to preprocess.  Defaults to
                ``'Text'``.
            output_column: Name of the new column that will hold the cleaned
                text.  Defaults to ``'Cleaned_Text'``.

        Returns:
            The same :class:`pandas.DataFrame` with the additional
            *output_column*.

        Raises:
            KeyError: If *column* does not exist in *df*.
        """
        logger.info(
            "Starting text preprocessing on column '%s' (%d rows) …",
            column,
            len(df),
        )

        if column not in df.columns:
            error_msg = (
                f"Column '{column}' not found in DataFrame.  "
                f"Available columns: {list(df.columns)}"
            )
            logger.error(error_msg)
            raise KeyError(error_msg)

        df[output_column] = df[column].apply(self.clean_text)

        logger.info(
            "Text preprocessing complete — output column '%s' added "
            "(%d rows processed).",
            output_column,
            len(df),
        )
        return df
