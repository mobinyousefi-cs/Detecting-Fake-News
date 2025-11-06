#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: Detecting Fake News with Python and Machine Learning
File: data.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-06
Updated: 2025-11-06
License: MIT License (see LICENSE file for details)

Description:
Data loading and splitting utilities for the fake news dataset.

Usage:
    from fake_news_detector.data import load_dataset, train_test_split_news

Notes:
- Expects a CSV file with columns ["id" (optional), "title", "text", "label"].
- Returns pandas DataFrames / Series for downstream processing.
=================================================================================================================
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """Load the news dataset from a CSV file.

    Parameters
    ----------
    path:
        Optional path to the CSV file. If not provided, ``config.DEFAULT_DATA_PATH``
        is used.

    Returns
    -------
    pandas.DataFrame
        The loaded dataset.
    """

    csv_path = Path(path) if path is not None else config.DEFAULT_DATA_PATH

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path!s}. Make sure the file exists."
        )

    df = pd.read_csv(csv_path)

    expected_columns = {"title", "text", "label"}
    missing = expected_columns.difference(df.columns)
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(sorted(missing))
        )

    return df


def prepare_text_and_labels(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Combine title and text into a single text field and return labels.

    The combined text is ``"<title>\n\n<text>"`` for each row.

    Parameters
    ----------
    df:
        Input DataFrame containing at least ``title``, ``text``, and ``label``.

    Returns
    -------
    text:
        Series of combined title + text.
    labels:
        Series of labels (REAL / FAKE).
    """

    text = (df["title"].fillna("") + "\n\n" + df["text"].fillna("")).astype(str)
    labels = df["label"].astype(str)
    return text, labels


def train_test_split_news(
    df: pd.DataFrame,
    test_size: float | None = None,
    random_state: int | None = None,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split dataset into train and test sets.

    Parameters
    ----------
    df:
        Input dataset ``DataFrame``.
    test_size:
        Fraction of samples to allocate to the test set. If ``None``,
        ``config.DEFAULT_TEST_SIZE`` is used.
    random_state:
        Random seed for reproducibility. If ``None``,
        ``config.DEFAULT_RANDOM_STATE`` is used.

    Returns
    -------
    X_train, X_test, y_train, y_test
        Train/test splits for combined text and labels.
    """

    if test_size is None:
        test_size = config.DEFAULT_TEST_SIZE
    if random_state is None:
        random_state = config.DEFAULT_RANDOM_STATE

    text, labels = prepare_text_and_labels(df)

    X_train, X_test, y_train, y_test = train_test_split(
        text,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    return X_train, X_test, y_train, y_test
