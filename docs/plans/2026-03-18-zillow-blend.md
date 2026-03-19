# Zillow ZORI Blend Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace hardcoded base rents in generate_data.py with real Zillow ZORI values per ZIP so the model's rent anchors reflect actual Miami-Dade market data.

**Architecture:** fetch_zillow.py downloads the free Zillow ZORI ZIP-level CSV, extracts the most recent month's rent for our 38 Miami ZIPs (falling back to hardcoded values for any missing ZIPs), and writes zillow_base_rents.csv. generate_data.py is modified to read that file when present. retrain.py --source zillow orchestrates the full pipeline.

**Tech Stack:** pandas, requests, Python stdlib (pathlib, logging)

---

### Task 1: Create data/fetch_zillow.py

**Files:**
- Create: `data/fetch_zillow.py`
- Output: `data/zillow_base_rents.csv`

The Zillow ZORI ZIP-level CSV is at this public URL (no API key needed):
`https://files.zillowstatic.com/research/public_csvs/zori/Zip_zori_uc_sfrcondomfr_sm_month.csv`

Format: wide CSV, one row per ZIP. Columns:
- `RegionName` — ZIP code (as integer, e.g. 33101)
- `CountyName` — e.g. "Miami-Dade County"
- Date columns like `2015-01-31`, `2015-02-28`, ... `2024-11-30`
- Latest month = last column in the DataFrame

Our 38 Miami ZIP codes (as integers for matching):
33101, 33109, 33131, 33132, 33133, 33134, 33135, 33136, 33137, 33138,
33139, 33140, 33141, 33142, 33143, 33144, 33145, 33146, 33147, 33149,
33150, 33155, 33156, 33157, 33158, 33160, 33161, 33162, 33165, 33166,
33167, 33168, 33169, 33170, 33172, 33174, 33176, 33180

Hardcoded fallback rents (used when a ZIP is missing from ZORI):
```python
FALLBACK_RENTS = {
    "33101": 3200, "33109": 3800, "33131": 3900, "33132": 2900,
    "33133": 3400, "33134": 3100, "33135": 1800, "33136": 1600,
    "33137": 2600, "33138": 2400, "33139": 4000, "33140": 3600,
    "33141": 2800, "33142": 1500, "33143": 2700, "33144": 1900,
    "33145": 2100, "33146": 2900, "33147": 1300, "33149": 4200,
    "33150": 1700, "33155": 2000, "33156": 2800, "33157": 2300,
    "33158": 2100, "33160": 1900, "33161": 1800, "33162": 1900,
    "33165": 1800, "33166": 2000, "33167": 1400, "33168": 1600,
    "33169": 1400, "33170": 1500, "33172": 2400, "33174": 1900,
    "33176": 2200, "33180": 2700,
}
```

**Step 1: Write data/fetch_zillow.py**

```python
"""
fetch_zillow.py — downloads Zillow ZORI ZIP-level rent data for Miami-Dade ZIPs.

Output: data/zillow_base_rents.csv (zip_code, zori_rent, source)
  source = "zori" if from Zillow, "fallback" if hardcoded

Usage:
    python data/fetch_zillow.py
"""
import logging
import sys
from pathlib import Path

import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

ZORI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zori/"
    "Zip_zori_uc_sfrcondomfr_sm_month.csv"
)

MIAMI_ZIPS = [
    33101, 33109, 33131, 33132, 33133, 33134, 33135, 33136, 33137, 33138,
    33139, 33140, 33141, 33142, 33143, 33144, 33145, 33146, 33147, 33149,
    33150, 33155, 33156, 33157, 33158, 33160, 33161, 33162, 33165, 33166,
    33167, 33168, 33169, 33170, 33172, 33174, 33176, 33180,
]

FALLBACK_RENTS = {
    "33101": 3200, "33109": 3800, "33131": 3900, "33132": 2900,
    "33133": 3400, "33134": 3100, "33135": 1800, "33136": 1600,
    "33137": 2600, "33138": 2400, "33139": 4000, "33140": 3600,
    "33141": 2800, "33142": 1500, "33143": 2700, "33144": 1900,
    "33145": 2100, "33146": 2900, "33147": 1300, "33149": 4200,
    "33150": 1700, "33155": 2000, "33156": 2800, "33157": 2300,
    "33158": 2100, "33160": 1900, "33161": 1800, "33162": 1900,
    "33165": 1800, "33166": 2000, "33167": 1400, "33168": 1600,
    "33169": 1400, "33170": 1500, "33172": 2400, "33174": 1900,
    "33176": 2200, "33180": 2700,
}

OUT_PATH = Path(__file__).parent / "zillow_base_rents.csv"


def download_zori() -> pd.DataFrame:
    logging.info(f"Downloading ZORI data from Zillow...")
    resp = requests.get(ZORI_URL, timeout=30)
    resp.raise_for_status()
    from io import StringIO
    df = pd.read_csv(StringIO(resp.text))
    logging.info(f"Downloaded {len(df)} rows, {len(df.columns)} columns")
    return df


def extract_miami_rents(df: pd.DataFrame) -> dict:
    """Return {zip_str: rent} for Miami ZIPs found in ZORI data."""
    # RegionName is the ZIP code column
    df = df[df["RegionName"].isin(MIAMI_ZIPS)].copy()
    logging.info(f"Found {len(df)} Miami ZIPs in ZORI data")

    if len(df) == 0:
        raise ValueError("No Miami ZIPs matched in ZORI data — aborting")

    # Latest month is the last date column (columns after 'CountyName')
    date_cols = [c for c in df.columns if c[0].isdigit()]
    latest_col = date_cols[-1]
    logging.info(f"Using latest ZORI month: {latest_col}")

    result = {}
    for _, row in df.iterrows():
        z = str(int(row["RegionName"]))
        rent = row[latest_col]
        if pd.isna(rent) or rent < 500 or rent > 10000:
            logging.warning(f"ZIP {z}: ZORI value {rent} out of range, using fallback")
            continue
        result[z] = round(float(rent))
    return result


def build_base_rents(zori_rents: dict) -> pd.DataFrame:
    rows = []
    for z in [str(z) for z in MIAMI_ZIPS]:
        if z in zori_rents:
            rows.append({"zip_code": z, "zori_rent": zori_rents[z], "source": "zori"})
        else:
            logging.warning(f"ZIP {z}: not in ZORI, using hardcoded fallback ${FALLBACK_RENTS[z]}")
            rows.append({"zip_code": z, "zori_rent": FALLBACK_RENTS[z], "source": "fallback"})
    return pd.DataFrame(rows)


def main():
    try:
        zori_df = download_zori()
        zori_rents = extract_miami_rents(zori_df)
    except Exception as e:
        logging.error(f"Failed to fetch ZORI data: {e}")
        sys.exit(1)

    result_df = build_base_rents(zori_rents)
    zori_count = (result_df["source"] == "zori").sum()
    fallback_count = (result_df["source"] == "fallback").sum()

    result_df.to_csv(OUT_PATH, index=False)
    logging.info(
        f"Saved {OUT_PATH} — {zori_count} ZORI, {fallback_count} fallback"
    )
    logging.info(
        f"Rent range: ${result_df['zori_rent'].min()} – ${result_df['zori_rent'].max()}"
    )


if __name__ == "__main__":
    main()
```

**Step 2: Run it**

```bash
cd /Users/felipegonzalez/Desktop/claude/miami_rent_predictor
python3 data/fetch_zillow.py
```

Expected output:
```
INFO  Downloading ZORI data from Zillow...
INFO  Downloaded NNN rows, NNN columns
INFO  Found N Miami ZIPs in ZORI data
INFO  Using latest ZORI month: 2024-XX-XX
INFO  Saved data/zillow_base_rents.csv — N ZORI, N fallback
INFO  Rent range: $XXXX – $XXXX
```

**Step 3: Verify output**

```bash
python3 -c "
import pandas as pd
df = pd.read_csv('data/zillow_base_rents.csv')
print(df)
assert len(df) == 38, f'Expected 38 rows, got {len(df)}'
assert set(df.columns) == {'zip_code', 'zori_rent', 'source'}
assert df['zori_rent'].min() > 500
assert df['zori_rent'].max() < 10000
zori_count = (df['source'] == 'zori').sum()
print(f'ZORI matches: {zori_count}/38')
print('OK')
"
```

**Step 4: Commit**

```bash
git add data/fetch_zillow.py data/zillow_base_rents.csv
git commit -m "feat: add fetch_zillow.py to download ZORI base rents per ZIP"
```

---

### Task 2: Modify data/generate_data.py to read zillow_base_rents.csv

**Files:**
- Modify: `data/generate_data.py`

Current generate_data.py has a hardcoded ZIP_DATA list with base rents.
We need to make it optionally read from zillow_base_rents.csv when that file exists.

Only two changes needed:
1. Add a `load_base_rents()` function that reads zillow_base_rents.csv if present
2. Replace the hardcoded `base_rent` lookup with the loaded value

**Step 1: Read generate_data.py to find the exact lines to change**

```bash
cat -n data/generate_data.py
```

Look for the loop that starts with:
```python
for zip_code, neighborhood, base_rent, median_income, pop_density, walk_score in ZIP_DATA:
```

**Step 2: Add load_base_rents() and modify the loop**

Add this function near the top of generate_data.py (after imports):

```python
def load_base_rents() -> dict:
    """Load ZORI base rents if available, else return empty dict (uses ZIP_DATA fallback)."""
    zori_path = Path(__file__).parent / "zillow_base_rents.csv"
    if not zori_path.exists():
        return {}
    df = pd.read_csv(zori_path, dtype={"zip_code": str})
    result = dict(zip(df["zip_code"], df["zori_rent"]))
    source_counts = df["source"].value_counts().to_dict()
    print(f"Loaded ZORI base rents: {source_counts}")
    return result
```

Then at the start of the main data generation (before the ZIP_DATA loop), add:

```python
zori_rents = load_base_rents()
```

And inside the loop, replace `base_rent` with:
```python
base_rent = zori_rents.get(str(zip_code), base_rent)
```

So the loop line becomes:
```python
for zip_code, neighborhood, hardcoded_rent, median_income, pop_density, walk_score in ZIP_DATA:
    base_rent = zori_rents.get(str(zip_code), hardcoded_rent)
```

**Step 3: Run generate_data.py to verify it uses ZORI values**

```bash
python3 data/generate_data.py
```

Expected: prints "Loaded ZORI base rents: {'zori': N, 'fallback': N}", saves 1520 rows.

**Step 4: Verify rents reflect ZORI (not just hardcoded)**

```bash
python3 -c "
import pandas as pd
df = pd.read_csv('data/miami_rent_data.csv')
zori = pd.read_csv('data/zillow_base_rents.csv', dtype={'zip_code': str})
# Check a ZIP that was matched from ZORI — its median rent should be near ZORI value
for _, row in zori[zori['source']=='zori'].head(3).iterrows():
    z = row['zip_code']
    median = df[df['zip_code']==int(z)]['monthly_rent'].median()
    print(f'ZIP {z}: ZORI={row[\"zori_rent\"]}  data_median={median:.0f}')
"
```

Expected: data_median should be within ~$500 of ZORI value for each ZIP.

**Step 5: Commit**

```bash
git add data/generate_data.py data/miami_rent_data.csv
git commit -m "feat: generate_data.py uses ZORI base rents when zillow_base_rents.csv exists"
```

---

### Task 3: Wire --source zillow in retrain.py

**Files:**
- Modify: `retrain.py`

Current `fetch_data()` function has this stub:
```python
if source in ("hud", "rentcast", "zillow"):
    logging.warning(f"Source '{source}' not yet implemented — falling back to existing data")
    return pd.read_csv(DATA_PATH)
```

Replace just the `zillow` branch with the real implementation.

**Step 1: Read retrain.py to find fetch_data()**

```bash
grep -n "zillow\|fetch_data\|hud\|rentcast" retrain.py
```

**Step 2: Replace the zillow stub**

Change:
```python
if source in ("hud", "rentcast", "zillow"):
    logging.warning(
        f"Source '{source}' not yet implemented — falling back to existing data"
    )
    return pd.read_csv(DATA_PATH)
```

To:
```python
if source == "zillow":
    logging.info("Fetching Zillow ZORI data...")
    result = subprocess.run(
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
```

**Step 3: Test dry-run**

```bash
python3 retrain.py --source zillow --dry-run
```

Expected: fetches ZORI, regenerates data, trains, logs metrics, does NOT save (dry run).

**Step 4: Test live retrain**

```bash
python3 retrain.py --source zillow
```

Expected: full pipeline runs, new model saved, backup created in models/backups/.

**Step 5: Verify model metrics improved or stayed stable**

```bash
cat models/metrics.json
```

Expected: R² still > 0.90, MAE still reasonable.

**Step 6: Commit**

```bash
git add retrain.py
git commit -m "feat: implement --source zillow using ZORI base rents"
```

---

### Task 4: Push to GitHub

**Step 1: Push**

```bash
git push origin main
```

Expected: all new commits pushed to github.com/mlgflip/miami_rent_predictor

**Step 2: Verify**

```bash
git log --oneline -5
```

---

### Summary Checklist

- [ ] Task 1: data/fetch_zillow.py — downloads ZORI, writes zillow_base_rents.csv
- [ ] Task 2: data/generate_data.py — reads zillow_base_rents.csv when present
- [ ] Task 3: retrain.py — --source zillow wired up end-to-end
- [ ] Task 4: Push to GitHub
