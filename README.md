# 🏖️ Miami Rent Predictor

Predict monthly rent for any Miami-Dade ZIP code using a trained GradientBoostingRegressor (R² = 0.9783, MAE = $122.53/mo).

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Already done) Generate training data
python data/generate_data.py

# 3. (Already done) Train the model
python train.py

# 4. Launch the app
streamlit run app.py
```

App runs at http://localhost:8501.

## Library Usage

```python
from predict import predict_rent, compare_zips

# Single prediction
result = predict_rent(
    zip_code="33149",   # Key Biscayne
    bedrooms=2,
    bathrooms=2,
    sqft=1200,
    year_built=2005,
    amenities_score=7,
)
# → {"predicted_rent": 5113.37, "range_low": 4704.30, "range_high": 5522.44,
#    "walk_score": 70, "median_income": 95000}

# Compare multiple ZIPs
df = compare_zips(
    zip_codes=["33149", "33139", "33147"],
    bedrooms=2,
    bathrooms=2,
    sqft=1200,
    year_built=2005,
    amenities_score=7,
)
# Returns a DataFrame sorted ascending by predicted_rent:
#   zip_code  predicted_rent  range_low  range_high  walk_score  median_income
# 0    33147         2146.49    1974.77     2318.21          55          28000
# 1    33139         4854.20    4465.86     5242.54          95          72000
# 2    33149         5113.37    4704.30     5522.44          70          95000
```

## Retrain the Model

```bash
# Retrain on existing data (default)
python retrain.py

# Regenerate synthetic data first, then retrain
python retrain.py --source synthetic

# Dry run — evaluate only, don't overwrite model
python retrain.py --dry-run
```

Logs are written to `logs/retrain.log`.

Monthly cron (add with `crontab -e`):

```cron
0 2 1 * * cd /path/to/miami_rent_predictor && python retrain.py >> logs/retrain.log 2>&1
```

Regression guard: retraining aborts automatically if R² drops > 0.05 or MAE rises > $200 vs. the previous run. Backups are saved to `models/backups/` before overwriting.

## Project Structure

```
miami_rent_predictor/
├── predict.py          # importable prediction module
├── app.py              # Streamlit web app
├── train.py            # standalone model trainer
├── retrain.py          # CLI retraining script (cron-ready)
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── generate_data.py    # run-once data generator
│   ├── miami_rent_data.csv # 1,520 rows, 38 ZIP codes
│   └── zip_lookup.csv      # ZIP-level demographics
└── models/
    ├── rent_model.pkl       # trained GradientBoostingRegressor
    ├── zip_encoder.pkl      # LabelEncoder for ZIP codes
    └── metrics.json         # R² and MAE from last training run
```

## Deploy to Streamlit Cloud

1. Push this repo to GitHub (ensure `models/rent_model.pkl` and `models/zip_encoder.pkl` are committed — they are **not** in `.gitignore`).

2. Go to [https://share.streamlit.io](https://share.streamlit.io) → **New app**.

3. Connect your GitHub account → select the `miami_rent_predictor` repository → branch `main` → set **Main file path** to `app.py`.

4. Click **Deploy**. No secrets or environment variables are required.

The app will be live at `https://<your-username>-miami-rent-predictor-app-<hash>.streamlit.app`.
