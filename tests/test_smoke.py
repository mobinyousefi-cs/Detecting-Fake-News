#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: Detecting Fake News with Python and Machine Learning
File: test_smoke.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-06
Updated: 2025-11-06
License: MIT License (see LICENSE file for details)

Description:
Basic smoke tests to verify that the package imports and core functions run
on minimal synthetic data.

Usage:
    pytest tests/test_smoke.py

Notes:
- These tests do not depend on the external dataset.
=================================================================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fake_news_detector import __version__
from fake_news_detector.data import prepare_text_and_labels, train_test_split_news
from fake_news_detector.features import build_tfidf
from fake_news_detector.model import evaluate_classifier, train_classifier


def test_version_string() -> None:
    assert isinstance(__version__, str)
    assert __version__


def test_small_training_pipeline() -> None:
    # Construct a tiny synthetic dataset
    df = pd.DataFrame(
        {
            "title": [
                "Real news 1",
                "Fake news 1",
                "Real news 2",
                "Fake news 2",
            ],
            "text": [
                "This is a genuine story about real events.",
                "This is a made up story with no real facts.",
                "Another authentic article with trustworthy content.",
                "Completely fabricated events described here.",
            ],
            "label": ["REAL", "FAKE", "REAL", "FAKE"],
        }
    )

    X_train, X_test, y_train, y_test = train_test_split_news(df, test_size=0.5, random_state=0)
    X_train_tfidf, X_test_tfidf, vectorizer = build_tfidf(X_train, X_test)

    assert X_train_tfidf.shape[0] == len(X_train)
    assert X_test_tfidf.shape[0] == len(X_test)
    assert vectorizer.vocabulary_

    clf = train_classifier(X_train_tfidf, y_train)
    acc, cm = evaluate_classifier(clf, X_test_tfidf, y_test)

    assert 0.0 <= acc <= 1.0
    assert cm.shape == (2, 2)
