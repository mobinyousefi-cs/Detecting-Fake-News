#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: Detecting Fake News with Python and Machine Learning
File: features.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-06
Updated: 2025-11-06
License: MIT License (see LICENSE file for details)

Description:
Feature extraction utilities based on TF-IDF vectorization for news text.

Usage:
    from fake_news_detector.features import build_tfidf

Notes:
- You can change vectorizer hyperparameters via `config`.
=================================================================================================================
"""
from __future__ import annotations

from typing import Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

from . import config


def build_tfidf(
    X_train,
    X_test,
) -> Tuple["scipy.sparse.spmatrix", "scipy.sparse.spmatrix", TfidfVectorizer]:
    """Fit a TfidfVectorizer on training data and transform train and test.

    Parameters
    ----------
    X_train, X_test:
        Iterable collections of raw text documents.

    Returns
    -------
    X_train_tfidf, X_test_tfidf, vectorizer
    """

    vectorizer = TfidfVectorizer(
        max_df=config.TFIDF_MAX_DF,
        min_df=config.TFIDF_MIN_DF,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        max_features=config.TFIDF_MAX_FEATURES,
        stop_words="english",
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, vectorizer
