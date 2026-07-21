# House Price Prediction

A small machine learning project that predicts California house prices. It downloads and explores the California Housing dataset, then trains Linear Regression and Random Forest models.

## Setup

From this folder, run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
PYTHONPATH=.. python main.py
```

This downloads the data, creates a few charts, trains both models, and saves the results in `models/` and `reports/`.

To predict a price with the trained Random Forest model:

```bash
PYTHONPATH=.. python -m src.predict
```

The models are compared using MAE, RMSE, and R². In the saved results, Random Forest performs best with an R² score of about `0.81`.
