import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_cleaning import clean_data
from src.feature_engineering import add_features
from src.data_preprocessing import prepare_datasets


def compare_models(data_path: str = "data/cars.csv"):
    raw_df = pd.read_csv(data_path)
    cleaned_df = clean_data(raw_df)
    featured_df = add_features(cleaned_df)

    X, y, preprocessor = prepare_datasets(featured_df, target_col="priceUSD")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=15, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }

    results = []
    for name, reg in candidates.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", reg)
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, preds)

        results.append({
            "Model": name,
            "MAE": round(mae, 2),
            "MSE": round(mse, 2),
            "RMSE": round(rmse, 2),
            "R2": round(r2, 4)
        })

    results_df = pd.DataFrame(results).sort_values(by="MAE", ascending=True)
    print("=== Poređenje regresionih modela ===")
    print(results_df.to_string(index=False))
    return results_df


if __name__ == "__main__":
    compare_models()
