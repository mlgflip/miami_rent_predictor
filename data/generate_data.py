from pathlib import Path

import numpy as np
import pandas as pd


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

# Seed for reproducibility
np.random.seed(42)

# ZIP code table: zip_code, neighborhood, base_rent, median_income, pop_density, walk_score
ZIP_DATA = [
    (33101, "Miami Downtown",     3200, 62000, 14000, 88),
    (33109, "Miami Beach",        3800, 75000, 11000, 91),
    (33131, "Brickell",           3900, 80000, 15000, 89),
    (33132, "Arts District",      2900, 58000, 12000, 82),
    (33133, "Coconut Grove",      3400, 78000,  8000, 72),
    (33134, "Coral Gables",       3100, 82000,  7500, 68),
    (33135, "Little Havana",      1800, 38000, 16000, 79),
    (33136, "Overtown",           1600, 32000, 14500, 71),
    (33137, "Upper East Side",    2600, 55000, 10000, 74),
    (33138, "MiMo District",      2400, 52000,  9000, 70),
    (33139, "South Beach",        4000, 72000, 18000, 95),
    (33140, "Mid Beach",          3600, 68000, 12000, 88),
    (33141, "North Beach",        2800, 58000, 11000, 82),
    (33142, "Liberty City",       1500, 30000, 15000, 62),
    (33143, "South Miami",        2700, 65000,  6000, 65),
    (33144, "Westchester",        1900, 48000,  9000, 58),
    (33145, "Shenandoah",         2100, 45000, 12000, 75),
    (33146, "Coral Gables South", 2900, 76000,  5500, 60),
    (33147, "Liberty City North", 1300, 28000, 14000, 55),
    (33149, "Key Biscayne",       4200, 95000,  4000, 70),
    (33150, "El Portal",          1700, 35000, 11000, 60),
    (33155, "Bird Road",          2000, 50000,  8500, 62),
    (33156, "Pinecrest",          2800, 85000,  4500, 52),
    (33157, "Palmetto Bay",       2300, 72000,  5000, 48),
    (33158, "Cutler Bay",         2100, 68000,  4200, 44),
    (33160, "North Miami Beach",  1900, 44000, 10000, 65),
    (33161, "North Miami",        1800, 42000, 10500, 63),
    (33162, "Ives Estates",       1900, 46000,  8000, 58),
    (33165, "Westwood Lake",      1800, 47000,  7000, 55),
    (33166, "Miami Springs",      2000, 52000,  6500, 60),
    (33167, "Brownsville",        1400, 30000, 13000, 57),
    (33168, "Norland",            1600, 35000, 11000, 58),
    (33169, "Opa-locka",          1400, 28000, 12000, 54),
    (33170, "Homestead",          1500, 36000,  3000, 42),
    (33172, "Doral",              2400, 62000,  9000, 55),
    (33174, "Tamiami",            1900, 48000,  8500, 56),
    (33176, "Kendall",            2200, 60000,  5500, 50),
    (33180, "Aventura",           2700, 65000,  9500, 72),
]

ROWS_PER_ZIP = 40

zori_rents = load_base_rents()

records = []

for zip_code, neighborhood, hardcoded_rent, median_income, pop_density, walk_score in ZIP_DATA:
    base_rent = zori_rents.get(str(zip_code), hardcoded_rent)
    for _ in range(ROWS_PER_ZIP):
        beds = np.random.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1])
        baths = min(beds + np.random.choice([0, 1], p=[0.6, 0.4]), 4)
        sqft = int(np.clip(np.random.normal(500 + beds * 350, 150), 400, 3500))
        year_built = int(np.random.choice(range(1950, 2025)))
        amenities = int(np.random.choice(range(1, 11)))

        rent = (
            base_rent
            + (beds - 1) * 350
            + (baths - 1) * 150
            + (sqft - 900) * 0.4
            + (year_built - 1985) * 8
            + (amenities - 5) * 60
            + np.random.normal(0, 120)
        )
        rent = max(800, round(rent, -1))

        records.append({
            "zip_code": zip_code,
            "neighborhood": neighborhood,
            "bedrooms": beds,
            "bathrooms": baths,
            "sqft": sqft,
            "year_built": year_built,
            "amenities_score": amenities,
            "median_income": median_income,
            "pop_density": pop_density,
            "walk_score": walk_score,
            "monthly_rent": int(rent),
        })

df = pd.DataFrame(records)

# Verify shape
assert df.shape == (1520, 11), f"Expected (1520, 11), got {df.shape}"

# Save main dataset
df.to_csv("/Users/felipegonzalez/Desktop/claude/miami_rent_predictor/data/miami_rent_data.csv", index=False)
print(f"miami_rent_data.csv saved — shape: {df.shape}")
print("First 3 rows:")
print(df.head(3).to_string())

# Build zip_lookup
zip_lookup = pd.DataFrame(
    [(z, mi, pd_, ws) for z, _, _, mi, pd_, ws in ZIP_DATA],
    columns=["zip_code", "median_income", "pop_density", "walk_score"],
)

assert zip_lookup.shape == (38, 4), f"Expected (38, 4), got {zip_lookup.shape}"

zip_lookup.to_csv("/Users/felipegonzalez/Desktop/claude/miami_rent_predictor/data/zip_lookup.csv", index=False)
print(f"\nzip_lookup.csv saved — shape: {zip_lookup.shape}")
print("First 3 rows:")
print(zip_lookup.head(3).to_string())
