import pandas as pd
import numpy as np


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]

    # Osnovna provjera ciljnog stupca
    if "priceUSD" not in df.columns:
        raise ValueError("Nedostaje kolona 'priceUSD' u skupu podataka.")

    # Pretvaranje numeričkih kolona u brojeve gdje je potrebno
    numeric_candidates = ["priceUSD", "year", "mileage(kilometers)", "volume(cm3)"]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Uklanjanje redova bez cijene, godine ili kilometraže
    required_cols = [c for c in ["priceUSD", "year", "mileage(kilometers)"] if c in df.columns]
    df = df.dropna(subset=required_cols)

    # Uklanjanje nerealnih / ekstremnih vrijednosti
    df = df[(df["priceUSD"] >= 200) & (df["priceUSD"] <= 250000)]
    df = df[(df["year"] >= 1950) & (df["year"] <= 2026)]

    if "mileage(kilometers)" in df.columns:
        df = df[(df["mileage(kilometers)"] >= 0) & (df["mileage(kilometers)"] <= 1500000)]

    if "volume(cm3)" in df.columns:
        df.loc[(df["volume(cm3)"] < 400) | (df["volume(cm3)"] > 9000), "volume(cm3)"] = np.nan

    # Standardizacija tekstualnih / kategorijskih kolona
    cat_cols = ["make", "model", "condition", "fuel_type", "color", "transmission", "drive_unit", "segment"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .replace({"nan": np.nan, "none": np.nan, "": np.nan})
            )

    df = df.drop_duplicates().reset_index(drop=True)
    return df
