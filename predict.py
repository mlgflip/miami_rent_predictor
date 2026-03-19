"""
predict.py — importable prediction module.

Functions:
    predict_rent(zip_code, bedrooms, bathrooms, sqft, year_built, amenities_score=5) -> dict
    compare_zips(zip_codes, bedrooms, bathrooms, sqft, year_built, amenities_score) -> DataFrame
"""
import pickle
from pathlib import Path

import pandas as pd

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "rent_model.pkl"
ENCODER_PATH = BASE / "models" / "zip_encoder.pkl"
ZIP_LOOKUP_PATH = BASE / "data" / "zip_lookup.csv"

_model = None
_encoder = None
_zip_lookup = None


def _load():
    global _model, _encoder, _zip_lookup
    if _model is None:
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
        with open(ENCODER_PATH, "rb") as f:
            _encoder = pickle.load(f)
        _zip_lookup = pd.read_csv(ZIP_LOOKUP_PATH, dtype={"zip_code": str})
        _zip_lookup = _zip_lookup.set_index("zip_code")


def predict_rent(
    zip_code: str,
    bedrooms: int,
    bathrooms: int,
    sqft: int,
    year_built: int,
    amenities_score: int = 5,
) -> dict:
    """Return predicted rent dict for a single property."""
    _load()
    zip_code = str(zip_code)

    if zip_code not in _zip_lookup.index:
        raise ValueError(f"Unknown zip code: {zip_code}")

    lookup = _zip_lookup.loc[zip_code]
    zip_encoded = int(_encoder.transform([zip_code])[0])

    features = pd.DataFrame([{
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft": sqft,
        "year_built": year_built,
        "amenities_score": amenities_score,
        "median_income": lookup["median_income"],
        "pop_density": lookup["pop_density"],
        "walk_score": lookup["walk_score"],
        "zip_encoded": zip_encoded,
    }])

    predicted = float(_model.predict(features)[0])
    return {
        "predicted_rent": round(predicted, 2),
        "range_low": round(predicted * 0.92, 2),
        "range_high": round(predicted * 1.08, 2),
        "walk_score": int(lookup["walk_score"]),
        "median_income": int(lookup["median_income"]),
    }


def compare_zips(
    zip_codes: list,
    bedrooms: int,
    bathrooms: int,
    sqft: int,
    year_built: int,
    amenities_score: int = 5,
) -> pd.DataFrame:
    """Return DataFrame of predictions for multiple zips, sorted by predicted rent."""
    rows = []
    for z in zip_codes:
        try:
            result = predict_rent(z, bedrooms, bathrooms, sqft, year_built, amenities_score)
            result["zip_code"] = z
            rows.append(result)
        except ValueError:
            pass
    df = pd.DataFrame(rows)
    return df.sort_values("predicted_rent").reset_index(drop=True)
