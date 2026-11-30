import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_cleaning import clean_data
from src.feature_engineering import add_features


def evaluate_model(
    data_path: str = "data/cars.csv",
    model_path: str = "models/car_price_model.joblib"
):
    raw_df = pd.read_csv(data_path)
    cleaned_df = clean_data(raw_df)
    featured_df = add_features(cleaned_df)

    X = featured_df.drop(columns=["priceUSD"])
    y = featured_df["priceUSD"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = joblib.load(model_path)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)

    print("=== Evaluacija finalnog modela ===")
    print(f"MAE  : {mae:.2f} USD (prosječna apsolutna greška)")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f} USD")
    print(f"R2   : {r2:.4f}\n")

    sample_df = pd.DataFrame({
        "stvarna_cena": y_test.values[:10].round(2),
        "predvidjena_cena": preds[:10].round(2),
    })
    sample_df["greska"] = (sample_df["stvarna_cena"] - sample_df["predvidjena_cena"]).abs().round(2)
    print("Primjeri predikcija:")
    print(sample_df.to_string(index=False))


if __name__ == "__main__":
    evaluate_model()
