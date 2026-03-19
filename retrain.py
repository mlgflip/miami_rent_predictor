"""
retrain.py — CLI script for retraining the Miami rent model.

Usage:
    python retrain.py                         # retrain on existing data
    python retrain.py --source synthetic      # regenerate synthetic data first
    python retrain.py --dry-run               # evaluate only, no save
    python retrain.py --source hud            # placeholder for HUD data fetch
    python retrain.py --source rentcast       # placeholder for Rentcast API
    python retrain.py --source zillow         # placeholder for Zillow feed

Cron example (monthly refresh on the 1st at 2am):
    0 2 1 * * cd /path/to/miami_rent_predictor && python retrain.py >> logs/retrain.log 2>&1
"""
import argparse
import json
import logging
import os
import pickle
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ── paths ─────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "miami_rent_data.csv"
MODEL_PATH = BASE / "models" / "rent_model.pkl"
ENCODER_PATH = BASE / "models" / "zip_encoder.pkl"
METRICS_PATH = BASE / "models" / "metrics.json"
BACKUP_DIR = BASE / "models" / "backups"
LOG_DIR = BASE / "logs"
LOG_PATH = LOG_DIR / "retrain.log"

FEATURES = [
    "bedrooms", "bathrooms", "sqft", "year_built",
    "amenities_score", "median_income", "pop_density",
    "walk_score", "zip_encoded",
]
TARGET = "monthly_rent"

# ── regression thresholds ─────────────────────────────────────────────────────
R2_DROP_LIMIT = 0.05
MAE_RISE_LIMIT = 200.0


def setup_logging():
    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH),
            logging.StreamHandler(),
        ],
    )


def load_previous_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


def backup_models():
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for src in [MODEL_PATH, ENCODER_PATH, METRICS_PATH]:
        if src.exists():
            dst = BACKUP_DIR / f"{src.stem}_{ts}{src.suffix}"
            shutil.copy2(src, dst)
            logging.info(f"Backed up {src.name} → {dst.name}")


def fetch_data(source):
    if source == "existing":
        logging.info(f"Loading existing data from {DATA_PATH}")
        return pd.read_csv(DATA_PATH)
    if source == "synthetic":
        logging.info("Regenerating synthetic data...")
        subprocess.run(
            ["python", str(BASE / "data" / "generate_data.py")], check=True
        )
        return pd.read_csv(DATA_PATH)
    if source == "zillow":
        logging.info("Fetching Zillow ZORI data...")
        subprocess.run(
            ["python3", str(BASE / "data" / "fetch_zillow.py")], check=True
        )
        logging.info("Regenerating training data with ZORI base rents...")
        subprocess.run(
            ["python3", str(BASE / "data" / "generate_data.py")], check=True
        )
        return pd.read_csv(DATA_PATH)

    if source in ("hud", "rentcast"):
        logging.warning(
            f"Source '{source}' not yet implemented — falling back to existing data"
        )
        return pd.read_csv(DATA_PATH)
    raise ValueError(f"Unknown source: {source}")


def train(df):
    df = df.copy()
    df["zip_code"] = df["zip_code"].astype(str)
    le = LabelEncoder()
    df["zip_encoded"] = le.fit_transform(df["zip_code"])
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
        "trained_at": datetime.now().isoformat(),
    }
    return model, le, metrics


def regression_check(old, new):
    r2_drop = old["r2"] - new["r2"]
    mae_rise = new["mae"] - old["mae"]
    if r2_drop > R2_DROP_LIMIT:
        logging.error(f"REGRESSION: R² dropped {r2_drop:.4f} (limit {R2_DROP_LIMIT})")
        return False
    if mae_rise > MAE_RISE_LIMIT:
        logging.error(f"REGRESSION: MAE rose ${mae_rise:.2f} (limit ${MAE_RISE_LIMIT})")
        return False
    return True


def save_artifacts(model, le, metrics):
    (BASE / "models").mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    logging.info(f"Saved model artifacts. R²={metrics['r2']}  MAE=${metrics['mae']}")


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Retrain Miami rent model")
    parser.add_argument(
        "--source",
        choices=["existing", "synthetic", "hud", "rentcast", "zillow"],
        default="existing",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.info(
        f"=== retrain.py started | source={args.source} dry_run={args.dry_run} ==="
    )

    old_metrics = load_previous_metrics()
    df = fetch_data(args.source)
    logging.info(f"Training on {len(df)} rows")

    model, le, new_metrics = train(df)
    logging.info(f"New metrics: R²={new_metrics['r2']}  MAE=${new_metrics['mae']}")

    if args.dry_run:
        logging.info("Dry run — not saving artifacts")
        return

    if old_metrics and not regression_check(old_metrics, new_metrics):
        logging.error("Aborting: regression check failed. Previous model preserved.")
        return

    backup_models()
    save_artifacts(model, le, new_metrics)
    logging.info("=== retrain.py complete ===")


if __name__ == "__main__":
    main()
