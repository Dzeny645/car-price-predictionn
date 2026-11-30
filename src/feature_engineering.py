import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame, current_year: int = 2026) -> pd.DataFrame:
    df = df.copy()

    if "year" in df.columns:
        df["car_age"] = (current_year - df["year"]).clip(lower=0)
        df["is_newer_car"] = (df["car_age"] <= 5).astype(int)

    if "mileage(kilometers)" in df.columns:
        df["is_high_mileage"] = (df["mileage(kilometers)"] >= 200000).astype(int)
        if "car_age" in df.columns:
            effective_age = df["car_age"].replace(0, 1)
            df["mileage_per_year"] = df["mileage(kilometers)"] / effective_age

    if "volume(cm3)" in df.columns:
        df["engine_volume_liters"] = df["volume(cm3)"] / 1000.0

    if "make" in df.columns and "model" in df.columns:
        make_s = df["make"].fillna("unknown")
        model_s = df["model"].fillna("unknown")
        df["brand_model"] = make_s + "_" + model_s

    return df
