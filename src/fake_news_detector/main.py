#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: Detecting Fake News with Python and Machine Learning
File: main.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-06
Updated: 2025-11-06
License: MIT License (see LICENSE file for details)

Description:
Entrypoint for the fake news detector console application.

Usage:
    python -m fake_news_detector.main --help
    fake-news-detector train --data-path ./data/news.csv

Notes:
- The console script defined in `pyproject.toml` points here.
=================================================================================================================
"""
from __future__ import annotations

from .cli import app


def main() -> None:
    """Entry point used by the `fake-news-detector` console script."""

    app(standalone_mode=True)


if __name__ == "__main__":  # pragma: no cover
    main()
