# Zillow ZORI Blend Design

**Goal:** Replace hardcoded base rents in generate_data.py with real Zillow ZORI values per ZIP, making model rent anchors reflect actual market data while keeping synthetic feature variation.

**Approach:** Option A — ZORI replaces base rents. Download ZORI CSV, extract latest month per ZIP, regenerate training data using real anchors, retrain.

---

## Architecture

```
Zillow ZORI CSV (public URL, free, no API key)
        ↓
data/fetch_zillow.py   — download, filter Miami ZIPs, extract latest month
        ↓
data/zillow_base_rents.csv   — zip_code, zori_rent (38 rows, fallback for missing)
        ↓
data/generate_data.py  — modified: reads zillow_base_rents.csv if present
        ↓
data/miami_rent_data.csv   — regenerated with real ZORI anchors
        ↓
retrain.py --source zillow  — orchestrates the full pipeline
```

## Components

**data/fetch_zillow.py** (new)
- Downloads ZORI ZIP-level CSV from Zillow public static URL
- Filters for 38 Miami-Dade ZIP codes
- Extracts most recent month column as base rent
- Falls back to hardcoded value for ZIPs missing from ZORI
- Saves data/zillow_base_rents.csv

**data/generate_data.py** (modified)
- Reads data/zillow_base_rents.csv if it exists, else uses hardcoded ZIP_DATA
- Feature generation (beds, sqft, year, noise) unchanged
- 40 rows per ZIP, 1520 total — unchanged

**retrain.py** (modified)
- --source zillow path: run fetch_zillow.py → generate_data.py → train
- Logs ZIP match count vs fallback count

## Error Handling

| Scenario | Behavior |
|---|---|
| Zillow URL unreachable | Abort with clear error |
| ZIP not in ZORI | Log warning, use hardcoded fallback |
| ZORI value out of range (<500 or >10000) | Log warning, use hardcoded fallback |
| 0 Miami ZIPs matched | Abort, do not regenerate |
