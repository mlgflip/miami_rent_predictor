"""
fetch_zillow.py — downloads Zillow ZORI ZIP-level rent data for Miami-Dade ZIPs.

Output: data/zillow_base_rents.csv (zip_code, zori_rent, source)
  source = "zori" if from Zillow, "fallback" if hardcoded

Usage:
    python data/fetch_zillow.py
"""
import logging
import sys
from io import StringIO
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
    logging.info("Downloading ZORI data from Zillow...")
    resp = requests.get(ZORI_URL, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    logging.info(f"Downloaded {len(df)} rows, {len(df.columns)} columns")
    return df


def extract_miami_rents(df: pd.DataFrame) -> dict:
    """Return {zip_str: rent} for Miami ZIPs found in ZORI data."""
    df = df[df["RegionName"].isin(MIAMI_ZIPS)].copy()
    logging.info(f"Found {len(df)} Miami ZIPs in ZORI data")

    if len(df) == 0:
        raise ValueError("No Miami ZIPs matched in ZORI data — aborting")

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
            logging.warning(
                f"ZIP {z}: not in ZORI, using hardcoded fallback ${FALLBACK_RENTS[z]}"
            )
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
