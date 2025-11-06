#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: Detecting Fake News with Python and Machine Learning
File: config.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-06
Updated: 2025-11-06
License: MIT License (see LICENSE file for details)

Description:
Central configuration for paths and default hyperparameters used across the
fake news detection pipeline.

Usage:
    from fake_news_detector import config
    data_path = config.DEFAULT_DATA_PATH

Notes:
- Values here are *defaults* and can be overridden via CLI arguments.
=================================================================================================================
"""
from __future__ import annotations

from pathlib import Path

# Base directories
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

# Default file paths
DEFAULT_DATA_PATH: Path = DATA_DIR / "news.csv"
DEFAULT_MODEL_PATH: Path = ARTIFACTS_DIR / "model.joblib"
DEFAULT_VECTORIZER_PATH: Path = ARTIFACTS_DIR / "vectorizer.joblib"

# Training configuration
DEFAULT_TEST_SIZE: float = 0.2
DEFAULT_RANDOM_STATE: int = 42

# TF-IDF parameters (tuned for a reasonable baseline)
TFIDF_MAX_DF: float = 0.7
TFIDF_MIN_DF: int = 5
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
TFIDF_MAX_FEATURES: int | None = None
