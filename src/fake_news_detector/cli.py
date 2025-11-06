#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: Detecting Fake News with Python and Machine Learning
File: cli.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-06
Updated: 2025-11-06
License: MIT License (see LICENSE file for details)

Description:
Command-line interface (CLI) for training, evaluating, and using the fake news
classifier.

Usage:
    python -m fake_news_detector.cli --help
    fake-news-detector train --data-path ./data/news.csv

Notes:
- The console script entry point in `pyproject.toml` points to `main:main`.
=================================================================================================================
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import click

from . import config
from .data import load_dataset, train_test_split_news
from .features import build_tfidf
from .model import (
    evaluate_classifier,
    load_artifact,
    predict_text,
    save_artifact,
    train_classifier,
)


@click.group()
@click.version_option(package_name="fake-news-detector")
def app() -> None:
    """Fake news detection pipeline using TF-IDF + PassiveAggressiveClassifier."""


@app.command()
@click.option(
    "--data-path",
    type=click.Path(exists=True, path_type=Path),
    default=config.DEFAULT_DATA_PATH,
    show_default=True,
    help="Path to the CSV dataset (news.csv).",
)
@click.option(
    "--test-size",
    type=float,
    default=config.DEFAULT_TEST_SIZE,
    show_default=True,
    help="Fraction of the dataset reserved for the test set.",
)
@click.option(
    "--random-state",
    type=int,
    default=config.DEFAULT_RANDOM_STATE,
    show_default=True,
    help="Random seed for train/test split.",
)
@click.option(
    "--model-path",
    type=click.Path(path_type=Path),
    default=config.DEFAULT_MODEL_PATH,
    show_default=True,
    help="Where to store the trained model.",
)
@click.option(
    "--vectorizer-path",
    type=click.Path(path_type=Path),
    default=config.DEFAULT_VECTORIZER_PATH,
    show_default=True,
    help="Where to store the fitted TfidfVectorizer.",
)
def train(
    data_path: Path,
    test_size: float,
    random_state: int,
    model_path: Path,
    vectorizer_path: Path,
) -> None:
    """Train a fake news classifier on the provided dataset."""

    click.echo(f"Loading dataset from: {data_path!s}")
    df = load_dataset(data_path)

    click.echo("Splitting dataset into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split_news(
        df, test_size=test_size, random_state=random_state
    )

    click.echo("Building TF-IDF features...")
    X_train_tfidf, X_test_tfidf, vectorizer = build_tfidf(X_train, X_test)

    click.echo("Training PassiveAggressiveClassifier...")
    clf = train_classifier(X_train_tfidf, y_train)

    click.echo("Evaluating on test set...")
    acc, cm = evaluate_classifier(clf, X_test_tfidf, y_test)

    click.echo(f"Test accuracy: {acc:.4f}")
    click.echo("Confusion matrix (rows: true, cols: predicted):")
    click.echo(cm)

    click.echo(f"Saving model to: {model_path!s}")
    save_artifact(clf, model_path)

    click.echo(f"Saving vectorizer to: {vectorizer_path!s}")
    save_artifact(vectorizer, vectorizer_path)

    click.echo("Training complete.")


@app.command()
@click.option(
    "--data-path",
    type=click.Path(exists=True, path_type=Path),
    default=config.DEFAULT_DATA_PATH,
    show_default=True,
    help="Path to the CSV dataset (news.csv).",
)
@click.option(
    "--model-path",
    type=click.Path(exists=True, path_type=Path),
    default=config.DEFAULT_MODEL_PATH,
    show_default=True,
    help="Path to the trained model file.",
)
@click.option(
    "--vectorizer-path",
    type=click.Path(exists=True, path_type=Path),
    default=config.DEFAULT_VECTORIZER_PATH,
    show_default=True,
    help="Path to the fitted TfidfVectorizer.",
)
@click.option(
    "--test-size",
    type=float,
    default=config.DEFAULT_TEST_SIZE,
    show_default=True,
    help="Fraction of the dataset reserved for the test set.",
)
@click.option(
    "--random-state",
    type=int,
    default=config.DEFAULT_RANDOM_STATE,
    show_default=True,
    help="Random seed for train/test split.",
)
def evaluate(
    data_path: Path,
    model_path: Path,
    vectorizer_path: Path,
    test_size: float,
    random_state: int,
) -> None:
    """Evaluate an existing model on a fresh train/test split."""

    click.echo(f"Loading dataset from: {data_path!s}")
    df = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split_news(
        df, test_size=test_size, random_state=random_state
    )

    click.echo("Recomputing TF-IDF features using existing vectorizer...")
    vectorizer = load_artifact(vectorizer_path)
    X_test_tfidf = vectorizer.transform(X_test)

    click.echo("Loading trained model...")
    clf = load_artifact(model_path)

    acc, cm = evaluate_classifier(clf, X_test_tfidf, y_test)

    click.echo(f"Test accuracy: {acc:.4f}")
    click.echo("Confusion matrix (rows: true, cols: predicted):")
    click.echo(cm)


@app.command(name="predict-text")
@click.option(
    "--model-path",
    type=click.Path(exists=True, path_type=Path),
    default=config.DEFAULT_MODEL_PATH,
    show_default=True,
    help="Path to the trained model file.",
)
@click.option(
    "--vectorizer-path",
    type=click.Path(exists=True, path_type=Path),
    default=config.DEFAULT_VECTORIZER_PATH,
    show_default=True,
    help="Path to the fitted TfidfVectorizer.",
)
@click.option(
    "--text",
    type=str,
    default=None,
    help="Optional text to classify. If omitted, text is read from stdin.",
)
def predict_text_cmd(
    model_path: Path,
    vectorizer_path: Path,
    text: Optional[str],
) -> None:
    """Predict whether a piece of news text is REAL or FAKE."""

    if text is None:
        click.echo("Enter news text (end with Ctrl+D / Ctrl+Z):")
        text = click.get_text_stream("stdin").read().strip()

    if not text:
        raise click.UsageError("No text provided for prediction.")

    clf = load_artifact(model_path)
    vectorizer = load_artifact(vectorizer_path)

    label = predict_text(clf, vectorizer, text)
    click.echo(f"Predicted label: {label}")
