"""
train.py — trains GradientBoostingRegressor on miami_rent_data.csv
and saves model artifacts to models/.
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

FEATURES = [
    "bedrooms", "bathrooms", "sqft", "year_built",
    "amenities_score", "median_income", "pop_density",
    "walk_score", "zip_encoded",
]
TARGET = "monthly_rent"
DATA_PATH = "data/miami_rent_data.csv"
MODEL_PATH = "models/rent_model.pkl"
ENCODER_PATH = "models/zip_encoder.pkl"
METRICS_PATH = "models/metrics.json"


def load_and_prepare(path=DATA_PATH):
    df = pd.read_csv(path)
    df["zip_code"] = df["zip_code"].astype(str)
    le = LabelEncoder()
    df["zip_encoded"] = le.fit_transform(df["zip_code"])
    return df, le


def train(df):
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        min_samples_leaf=4, subsample=0.8, random_state=42,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {
        "r2": round(float(r2_score(y_test, preds)), 4),
        "mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    return model, metrics


def save_artifacts(model, le, metrics):
    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved encoder -> {ENCODER_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


def main(dry_run=False):
    df, le = load_and_prepare()
    model, metrics = train(df)
    print(f"R2={metrics['r2']}  MAE=${metrics['mae']}")
    if not dry_run:
        save_artifacts(model, le, metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(dry_run=args.dry_run)
