#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: Detecting Fake News with Python and Machine Learning
File: model.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-06
Updated: 2025-11-06
License: MIT License (see LICENSE file for details)

Description:
Model training, evaluation, and persistence for the fake news detector.

Usage:
    from fake_news_detector.model import train_classifier, evaluate_classifier

Notes:
- Uses PassiveAggressiveClassifier as a strong linear baseline for text data.
=================================================================================================================
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


ClassifierType = PassiveAggressiveClassifier


def train_classifier(X_train, y_train) -> ClassifierType:
    """Train a PassiveAggressiveClassifier on the given TF-IDF features.

    Parameters
    ----------
    X_train:
        Training feature matrix.
    y_train:
        Training labels.

    Returns
    -------
    classifier:
        Trained classifier instance.
    """

    clf = PassiveAggressiveClassifier(max_iter=1000, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf


def evaluate_classifier(
    classifier: ClassifierType,
    X_test,
    y_test,
) -> Tuple[float, "numpy.ndarray"]:
    """Evaluate a trained classifier on a test set.

    Parameters
    ----------
    classifier:
        Trained classifier.
    X_test:
        Test features.
    y_test:
        True labels for test set.

    Returns
    -------
    accuracy:
        Accuracy score on the test set.
    cm:
        Confusion matrix as a 2D numpy array.
    """

    y_pred = classifier.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    return acc, cm


def save_artifact(obj, path: Path | str) -> None:
    """Persist a Python object (model or vectorizer) to disk using joblib."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, target)


def load_artifact(path: Path | str):
    """Load a previously persisted model or vectorizer from disk."""

    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Artifact not found at {target!s}")
    return joblib.load(target)


def predict_text(
    classifier: ClassifierType,
    vectorizer,
    text: str,
):
    """Predict the label (REAL / FAKE) for a single piece of news text."""

    features = vectorizer.transform([text])
    pred = classifier.predict(features)[0]
    return str(pred)
