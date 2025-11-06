# Detecting Fake News with Python and Machine Learning

This repository contains a clean, production‑ready implementation of a **fake news detection** pipeline using Python and classical machine learning.

The project follows a modern Python packaging layout (`src/`‑based) and uses:

- **pandas** for data handling
- **scikit‑learn** for feature extraction and the **PassiveAggressiveClassifier**
- **TF‑IDF** for transforming raw news text into numerical features
- A small, testable, and extensible codebase suitable for research and teaching

---

## Project Goals

- Load and preprocess a labeled news dataset (REAL / FAKE)
- Train a **TfidfVectorizer + PassiveAggressiveClassifier** pipeline
- Evaluate the model with accuracy and confusion matrix
- Expose a simple **command‑line interface (CLI)** to train, evaluate, and run predictions on new text

This design lets you:

- Reuse the pipeline in other projects
- Swap models or vectorizers easily
- Integrate into larger systems (APIs, dashboards, etc.)

---

## Repository Structure

```text
fake-news-detector/
├── .github/
│   └── workflows/
│       └── ci.yml          # CI: Ruff, Black, pytest
├── .editorconfig           # Consistent editor settings
├── .gitignore              # Git ignore rules
├── LICENSE                 # MIT License
├── pyproject.toml          # Project metadata & dependencies (PEP 621)
├── README.md               # You are here
├── src/
│   └── fake_news_detector/
│       ├── __init__.py     # Package metadata
│       ├── config.py       # Paths and configuration constants
│       ├── data.py         # Dataset loading and splitting
│       ├── features.py     # TF-IDF feature extraction
│       ├── model.py        # Model training, persistence, evaluation
│       ├── cli.py          # Click-based command-line interface
│       └── main.py         # Entrypoint used by the console script
└── tests/
    └── test_smoke.py       # Basic smoke tests
```

---

## Dataset

The original tutorial dataset is provided as a CSV file (commonly called `news.csv`). You can download it from the link in the original project description or upload your own dataset with the same schema:

- `id` – unique identifier (optional but supported)
- `title` – news title
- `text` – news body
- `label` – `REAL` or `FAKE`

After downloading, place the file at:

```text
./data/news.csv
```

You may also specify a custom path at runtime via CLI options.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mobinyousefi-cs/fake-news-detector.git
cd fake-news-detector
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\\Scripts\\activate
```

### 3. Install the project in editable mode

```bash
pip install -e .
```

This will install the package and all dependencies defined in `pyproject.toml`.

---

## Command-Line Usage

After installation, a console script named `fake-news-detector` becomes available:

```bash
fake-news-detector --help
```

You should see available commands:

- `train` – train a model on a dataset and save artifacts
- `evaluate` – evaluate a trained model on a hold‑out test set
- `predict-text` – predict label for a single text input

### 1. Train the model

```bash
fake-news-detector train \
    --data-path ./data/news.csv \
    --model-path ./artifacts/model.joblib \
    --vectorizer-path ./artifacts/vectorizer.joblib
```

Options:

- `--data-path` (default: `./data/news.csv`)
- `--test-size` (default: `0.2`)
- `--random-state` (default: `42`)
- `--model-path` and `--vectorizer-path` control where artifacts are stored.

### 2. Evaluate the model

```bash
fake-news-detector evaluate \
    --data-path ./data/news.csv \
    --model-path ./artifacts/model.joblib \
    --vectorizer-path ./artifacts/vectorizer.joblib
```

The command prints:

- Accuracy score
- Confusion matrix

### 3. Predict on a single news text

```bash
fake-news-detector predict-text \
    --model-path ./artifacts/model.joblib \
    --vectorizer-path ./artifacts/vectorizer.joblib
```

You will be prompted to enter text in the terminal. The tool will output `REAL` or `FAKE`.

You can also pass the text directly:

```bash
echo "Some news headline and text..." \
  | fake-news-detector predict-text \
      --model-path ./artifacts/model.joblib \
      --vectorizer-path ./artifacts/vectorizer.joblib
```

---

## Development

### Run tests

```bash
pytest
```

### Code style & linting

This repository is preconfigured with **Black** and **Ruff**. The CI workflow enforces:

- Formatting with Black
- Linting with Ruff
- Tests with pytest

You can run them locally:

```bash
ruff check src tests
black src tests
pytest
```

---

## Extending the Project

You can easily:

- Replace `PassiveAggressiveClassifier` with another linear model (e.g., `LinearSVC`, `LogisticRegression`)
- Use a different vectorizer (e.g., `HashingVectorizer`, `CountVectorizer`)
- Add advanced preprocessing (stopwords, lemmatization, language detection)
- Integrate this package into a FastAPI / Django / Flask backend

The modular structure (`data.py`, `features.py`, `model.py`, `cli.py`) is designed to make such changes straightforward.

---

## License

This project is released under the **MIT License**. See the `LICENSE` file for details.

