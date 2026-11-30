import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_cleaning import clean_data
from src.feature_engineering import add_features
from src.data_preprocessing import prepare_datasets


def train_and_save_model(
    data_path: str = "data/cars.csv",
    model_path: str = "models/car_price_model.joblib"
):
    raw_df = pd.read_csv(data_path)
    cleaned_df = clean_data(raw_df)
    featured_df = add_features(cleaned_df)

    X, y, preprocessor = prepare_datasets(featured_df, target_col="priceUSD")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            n_jobs=-1,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model je sačuvan u: {model_path}")
    return model, X_test, y_test


if __name__ == "__main__":
    train_and_save_model()
