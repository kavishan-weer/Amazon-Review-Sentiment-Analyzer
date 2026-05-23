# -*- coding: utf-8 -*-
"""
src — Core package for the Amazon Review Sentiment Analyzer.

This package contains the modular pipeline components:
    - data_loader:       Dataset ingestion, validation, and sampling
    - preprocessor:      NLP text cleaning and lemmatization
    - feature_engineer:  TF-IDF vectorization
    - model:             Logistic Regression training and evaluation
    - predictor:         High-level prediction interface
"""

__version__ = "1.0.0"
__author__ = "Kavishan Weerasinghe"
